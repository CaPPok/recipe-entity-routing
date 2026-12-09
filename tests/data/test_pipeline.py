import json
from pathlib import Path

import pytest
import torch

from src.data.dedup import group_recipes, text_hash
from src.data.eda import routing
from src.data.encode import Encoder, encoded_sentence, pack_window, project, reconstruct
from src.data.io import IGNORE, TYPE_NAMES, config, read_json, read_jsonl
from src.data.parse import parse_gold, sentences
from src.data.pipeline import assign_split, leakage
from src.data.release import DataRelease, RecipeDataset, check_projection, collate
from src.data.schema import presence, validate_segments
from src.data.sources import acquire, pinned_path

from fixtures import sentence


@pytest.fixture(scope="module")
def cfg():
    return config("configs/data.yaml")


@pytest.fixture(scope="module")
def encoder(cfg):
    return Encoder(cfg)


def test_bad_input_and_missing_revision(cfg):
    with pytest.raises(ValueError, match="full commit"):
        pinned_path("gold", {**cfg["gold"], "revision": "main"})
    for labels, reason in [(None, "missing_or_partial_labels"),
                           ([{"tag": "invented"}], "unknown_label"),
                           ([{"start": 5, "end": 7, "tag": "Food"}], "invalid_offset")]:
        with pytest.raises(ValueError, match=reason):
            parse_gold({"id": "r", "text": "Salt.", "label": labels}, "fixture", 1)


def test_corrupted_source_is_rejected(cfg, tmp_path, monkeypatch):
    import src.data.sources as sources

    bad = tmp_path / "gold.jsonl"
    bad.write_bytes(b'{"id":"corrupted"}\n')
    monkeypatch.setattr(sources, "pinned_path", lambda kind, spec: bad)
    with pytest.raises(ValueError, match="checksum"):
        acquire("gold", cfg["gold"])


def test_empty_partial_and_unicode():
    assert presence([], "complete") == ([0] * 10, [1] * 10)
    assert presence([], "missing") == ([0] * 10, [0] * 10)
    assert presence([{"type": "FOOD"}], "partial")[1] == [1] + [0] * 9
    text = "  salt, salt 😺\r\n½ °C."
    row = sentence(text, ((8,12,"Food"), (16,17,"Quantity"), (18,20,"Tool state")))
    for entity in row["entities"]:
        validate_segments(row["text"], entity["segments"], entity["surfaces"])
    assert row["entities"][0]["surfaces"] == ["salt"]
    for segments, surfaces in [([[8, 7]], None), ([[8,99]], None), ([[8,12]], ["water"])]:
        with pytest.raises(ValueError):
            validate_segments(text, segments, surfaces)


def test_no_gold_boundary_leak():
    raw = {"id": "r", "text": "Let\nrise .\nBake now .\n", "label": []}
    clean = sentences(parse_gold(raw, "fixture", 1))
    labeled = sentences(parse_gold({**raw, "label": [{"start": 0, "end": 8, "tag": "Action by chef"}]},
                                   "fixture", 1))
    assert [row["text"] for row in clean] == [row["text"] for row in labeled] == ["Let\nrise .\n", "Bake now .\n"]


def test_groups_and_split_replay(cfg):
    rows = [{"recipe_id": key, "source_id": "Dish_" + str(i), "text": text, "normalized_hash": text_hash(text),
             "entities": []}
            for i, (key, text) in enumerate(zip("abcd", ("Add red pepper then boil.", "Add red pepper then boil.",
                                                         "Add pepper and stir to finish.", "Serve ice cream.")))]
    reviews = {("b","c"): {"decision":"group", "reviewer":"fixture"},
               ("a","c"): {"decision":"different", "reviewer":"fixture"}}
    groups, audit, excluded = group_recipes(rows, cfg, reviews)
    assert any(row["reason"] == "shared_title" and row["decision"] == "pending" for row in audit)
    assert groups["a"] == groups["b"] == groups["c"] != groups["d"]
    assert excluded == {"b":"a"}
    recipes = [{**row, "group_id": groups[row["recipe_id"]]} for row in rows]
    cuts, _ = assign_split(recipes, 42)
    assert assign_split(recipes[::-1], 42)[0] == cuts
    manifest = [{**row, "split": cuts[row["recipe_id"]]} for row in recipes]
    assert leakage(manifest, cuts)["passed"]
    manifest[1]["split"] = "test" if manifest[0]["split"] != "test" else "val"
    assert leakage(manifest, cuts)["conflicts"]["group_id"] == ["a"]


def test_joint_ka_and_prompt_exclusion(encoder):
    gold = sentence()
    row, errors = encoded_sentence(gold, encoder, True)
    check_projection(gold, row, errors)
    assert row["presence"] == [1,0,0,0,1,0,0,0,0,0]
    piece = row["windows"][0]
    assert piece["joint_labels"] == [9,1,0]
    assert sum(any(tag > 0 for tag in view) for view in piece["ka_labels"]) == 2
    assert piece["ka_labels"][1] == [0,0,0]
    prompt = encoder.tokens("salt is edible").ids
    packed = pack_window(piece, encoder.cls, encoder.sep, prompt, piece["ka_labels"][0])
    official = encoder.tokenizer.encode(gold["text"], "salt is edible")
    assert packed["input_ids"] == official.ids
    assert all(tag == IGNORE for tag, side in zip(packed["labels"], official.sequence_ids) if side != 0)
    multi = sentence("Salt pepper and unpeeled onions.", ((0,4,"Food"), (5,11,"Food"), (16,24,"Food state")))
    align, exceptions = encoded_sentence(multi, encoder, True)
    check_projection(multi, align, exceptions)
    assert align["windows"][0]["joint_labels"][:2] == [1,1]
    assert 18 in align["windows"][0]["joint_labels"]


def test_unrepresentable_spans_remain_in_gold(encoder):
    row = sentence("Add chopped salt.", ((4,16,"Food"), (4,11,"Food state"), (13,16,"Tool")))
    encoded, errors = encoded_sentence(row, encoder, True)
    assert errors["joint"]["e0"] == "overlapping_tokens"
    assert errors["joint"]["e2"] == "partial_token_or_whitespace_edge"
    assert "e0" not in errors["ka"]
    check_projection(row, encoded, errors)
    row["entities"][0]["segments"] = [[4,11],[12,16]]
    assert encoded_sentence(row, encoder, True)[1]["ka"]["e0"] == "multi_segment"


def test_long_windows_have_exactly_one_owner(cfg):
    encoder = Encoder({**cfg, "max_length": 40, "window_overlap": 6})
    text = " ".join(["salt"] * 90)
    offsets, pieces = encoder.content(text)
    owned = [piece["token_start"] + i for piece in pieces for i, yes in enumerate(piece["owned"]) if yes]
    assert owned == list(range(len(offsets)))
    gold = sentence(text, ((0, len(text), "Food"),))
    encoded, issues = encoded_sentence(gold, encoder, True)
    assert issues["joint"] == {"e0": "ownership_boundary"}
    check_projection(gold, encoded, issues)
    assert all(len(window["input_ids"]) <= 40 for window in encoder.inference_windows(text, 5))


def test_routing_and_padded_tensor_contract(encoder):
    stats = routing([0,2,10])
    assert stats["gold_type_queries"] == 12
    assert stats["gold_queries_top1_fallback"] == 13
    assert stats["avoidable_fraction"] == pytest.approx(.6)
    gold = sentence()
    rows = [encoded_sentence(gold, encoder, True)[0],
            encoded_sentence(sentence("Boil water slowly.", ((5,10,"Food"),)), encoder, True)[0]]
    meta = {"cls":encoder.cls, "sep":encoder.sep, "prompts":encoder.prompts}
    dataset = RecipeDataset(rows, meta, "joint")
    batch = collate([dataset[0], dataset[1]], encoder.pad)
    assert batch["input_ids"].dtype == torch.int64
    assert batch["labels"][batch["attention_mask"] == 0].tolist() == [IGNORE]
    assert batch["offsets"].shape[-1] == 2
    router = RecipeDataset(rows, meta, "router")
    batch = collate([router[0], router[1]], encoder.pad)
    assert batch["targets"].shape == (2, len(TYPE_NAMES))
    assert batch["targets"].dtype == torch.float32 and batch["known_mask"].dtype == torch.bool
    gold["presence_mask"] = [0] * 10
    gold["annotation_status"] = "missing"
    gold["entities"] = []
    assert set(encoded_sentence(gold, encoder, True)[0]["windows"][0]["joint_labels"]) == {IGNORE}


def test_local_release_and_gate(cfg, tmp_path):
    latest = Path("data/processed/latest.json")
    if not latest.exists():
        pytest.skip("Build the real release before integration verification")
    manifest = latest.parent / read_json(latest)["release_id"] / "manifest.json"
    release = DataRelease(manifest, cfg)
    assert release.meta["counts"]["train"]["recipes"] == 300
    with pytest.raises(PermissionError):
        release.read("test")
    with pytest.raises(PermissionError):
        release.read("test", lock={"reviewed":True, "release_id":"wrong"})
    # Only structural inspection of model inputs. The held-out gold is untouched.
    input_path = release.path.parent / release.meta["shards"]["test/inputs"]["path"]
    for row in read_jsonl(input_path):
        assert "presence" not in row and "presence_mask" not in row
        assert all("joint_labels" not in piece and "ka_labels" not in piece for piece in row["windows"])
    bad = tmp_path / "manifest.json"
    bad.write_text(json.dumps({**release.meta, "type_sha256":"wrong"}))
    with pytest.raises(ValueError, match="Incompatible"):
        DataRelease(bad, cfg)
