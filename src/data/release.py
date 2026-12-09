"""Immutable split releases and a PyTorch dataset/collator for Member B."""
import importlib.metadata
import platform
import subprocess
from collections import Counter
from pathlib import Path
from tempfile import TemporaryDirectory

from .encode import Encoder, encoded_sentence, pack_window, reconstruct
from .io import (IGNORE, ROOT, TYPES, TYPES_FILE, TYPE_NAMES, file_hash, read_json, read_jsonl,
                 value_hash, write_csv, write_json, write_jsonl)
from .pipeline import AUDIT, INTERIM, PARTITIONS, verified_split

PROCESSED = ROOT / "data/processed"


def check_projection(sentence, row, exceptions):
    expected = {entity["id"]: [entity["type"], *entity["segments"][0]] for entity in sentence["entities"]}
    for view, errors in exceptions.items():
        recovered = []
        for piece in row["windows"]:
            if view == "joint":
                recovered.extend(reconstruct(piece["joint_labels"], piece["offsets"]))
            else:
                for i, labels in enumerate(piece["ka_labels"]):
                    recovered.extend(reconstruct(labels, piece["offsets"], i))
        if sorted(recovered) != sorted(span for key, span in expected.items() if key not in errors):
            raise ValueError(f"{view} round trip mismatch for {row['sentence_id']}")


def current_code():
    paths = sorted((ROOT / "src/data").glob("*.py"))
    return value_hash({path.relative_to(ROOT).as_posix(): file_hash(path) for path in paths})


def build_release(cfg):
    split = verified_split(cfg)
    eda = read_json(ROOT / "outputs/eda/train/summary.json")
    if (eda["split_sha256"] != split["manifest_sha256"] or eda["config_sha256"] != value_hash(cfg)
            or eda.get("train_sha256") != split["sentences_sha256"]["train"]
            or eda.get("type_sha256") != file_hash(TYPES_FILE) or eda.get("split") != "train"):
        raise ValueError("Run the train EDA on the current configuration and split before encoding")
    encoder = Encoder(cfg)
    lineage = {"schema_version": cfg["schema_version"], "source_sha256": cfg["gold"]["sha256"],
               "source_revision": cfg["gold"]["revision"], "split_sha256": split["manifest_sha256"],
               "split_sentences_sha256": split["sentences_sha256"], "type_sha256": file_hash(TYPES_FILE),
               "prompt_sha256": value_hash([row[2] for row in TYPES]), "tokenizer_sha256": cfg["tokenizer"]["sha256"],
               "tokenizer_revision": cfg["tokenizer"]["revision"], "config_sha256": value_hash(cfg),
               "code_sha256": current_code(), "tokenizers_version": importlib.metadata.version("tokenizers")}
    release_id = value_hash(lineage)[:20]
    target = PROCESSED / release_id
    coverage = Counter()
    exception_rows = []
    counts, shards = {}, {}
    PROCESSED.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix=".build-", dir=PROCESSED) as tmp:
        candidate = Path(tmp) / release_id
        for partition in PARTITIONS:
            source = INTERIM / f"{partition}.jsonl"
            rows = list(read_jsonl(source))
            partition_counts = Counter(sentences=len(rows), recipes=split["counts"][partition])
            inputs = []
            supervised = partition != "test"
            for sentence in rows:
                row, exceptions = encoded_sentence(sentence, encoder, supervised)
                inputs.append(row)
                partition_counts["windows"] += len(row["windows"])
                if supervised:
                    check_projection(sentence, row, exceptions)
                    partition_counts["entities"] += len(sentence["entities"])
                    for entity in sentence["entities"]:
                        for view, errors in exceptions.items():
                            reason = errors.get(entity["id"])
                            coverage[partition, view, entity["type"], reason or "exact"] += 1
                            if reason:
                                exception_rows.append({"split": partition, "sentence_id": row["sentence_id"],
                                                       "entity_id": entity["id"], "type": entity["type"],
                                                       "view": view, "reason": reason})
            partition_counts["ka_pairs"] = partition_counts["windows"] * len(TYPES)
            partition_counts["router_examples"] = len(rows)
            counts[partition] = dict(partition_counts)
            for name, data in (("inputs", inputs), ("gold", rows)):
                path = candidate / partition / f"{name}.jsonl"
                write_jsonl(path, data)
                shards[f"{partition}/{name}"] = {"path": path.relative_to(candidate).as_posix(), "sha256": file_hash(path)}
        commit = None
        if (ROOT / ".git").exists():
            try:
                commit = subprocess.check_output(
                    ["git", "rev-parse", "HEAD"], cwd=ROOT, text=True, stderr=subprocess.DEVNULL
                ).strip()
            except (FileNotFoundError, subprocess.CalledProcessError):
                pass  # Source archives still have a content hash.
        write_json(candidate / "manifest.json", {
            **lineage, "release_id": release_id, "base_git_commit": commit,
            "types": list(TYPE_NAMES), "prompts": encoder.prompts, "cls": encoder.cls, "sep": encoder.sep,
            "pad": encoder.pad, "max_length": encoder.max_length, "window_overlap": encoder.overlap,
            "counts": counts, "shards": shards, "projection_exceptions": len(exception_rows),
            "python_version": platform.python_version(),
        })
        if target.exists():
            old = read_json(target / "manifest.json")
            fresh = read_json(candidate / "manifest.json")
            if any(old.get(key) != value for key, value in fresh.items()
                   if key not in {"base_git_commit", "python_version"}):
                raise ValueError(f"Different contents for existing release {release_id}")
            for shard in shards.values():
                if file_hash(target / shard["path"]) != shard["sha256"]:
                    raise ValueError(f"Existing release shard corrupted: {shard['path']}")
        else:
            candidate.rename(target)
    write_csv(AUDIT / "coverage_by_type.csv", ("split","view","type","result","count"), [
        {"split": split_name, "view": view, "type": name, "result": reason, "count": count}
        for (split_name, view, name, reason), count in sorted(coverage.items())])
    write_csv(AUDIT / "projection_exceptions.csv", ("split","sentence_id","entity_id","type","view","reason"), exception_rows)
    write_json(PROCESSED / "latest.json", {"release_id": release_id, "manifest_sha256": file_hash(target / "manifest.json")})
    return target / "manifest.json"


class DataRelease:
    def __init__(self, manifest, cfg):
        self.path = Path(manifest)
        self.meta = read_json(self.path)
        split = verified_split(cfg)
        expected = {
            "schema_version": cfg["schema_version"], "type_sha256": file_hash(TYPES_FILE),
            "types": list(TYPE_NAMES), "prompt_sha256": value_hash([row[2] for row in TYPES]),
            "tokenizer_sha256": cfg["tokenizer"]["sha256"], "split_sha256": split["manifest_sha256"],
            "config_sha256": value_hash(cfg), "code_sha256": current_code(),
        }
        expected.update({
            "source_sha256": cfg["gold"]["sha256"], "source_revision": cfg["gold"]["revision"],
            "split_sentences_sha256": split["sentences_sha256"],
            "tokenizer_revision": cfg["tokenizer"]["revision"],
            "tokenizers_version": importlib.metadata.version("tokenizers"),
            "max_length": cfg["max_length"], "window_overlap": cfg["window_overlap"],
        })
        if any(self.meta.get(key) != value for key, value in expected.items()):
            raise ValueError("Incompatible data release")
        lineage = {key: value for key, value in expected.items()
                   if key not in {"types", "max_length", "window_overlap"}}
        if self.meta.get("release_id") != value_hash(lineage)[:20]:
            raise ValueError("Incompatible release identifier")
        for partition in PARTITIONS:
            for kind in ("inputs", "gold"):
                key = f"{partition}/{kind}"
                if self.meta["shards"][key]["path"] != f"{key}.jsonl":
                    raise ValueError(f"Unexpected shard path for {key}")
        encoder = Encoder(cfg)
        if self.meta["prompts"] != encoder.prompts or [self.meta[key] for key in ("cls","sep","pad")] != [
                encoder.cls, encoder.sep, encoder.pad]:
            raise ValueError("Incompatible prompt tokens or padding")

    def read(self, split, kind="inputs", lock=None):
        if split not in PARTITIONS or kind not in ("inputs", "gold"):
            raise ValueError("Unknown data partition or shard")
        if split == "test":
            if lock is None:
                raise PermissionError("Test requires Member B's reviewed final test lock")
            expected = {"release_id": self.meta["release_id"], "split_sha256": self.meta["split_sha256"],
                        "manifest_sha256": file_hash(self.path)}
            if any(lock.get(key) != value for key, value in expected.items()) or lock.get("reviewed") is not True:
                raise PermissionError("Final test lock does not match this release")
        shard = self.meta["shards"][f"{split}/{kind}"]
        path = self.path.parent / shard["path"]
        if file_hash(path) != shard["sha256"]:
            raise ValueError(f"Data shard checksum mismatch: {split}/{kind}")
        return list(read_jsonl(path))

    def dataset(self, split, view, lock=None):
        return RecipeDataset(self.read(split, lock=lock), self.meta, view)


class RecipeDataset:
    def __init__(self, rows, meta, view):
        if view not in ("joint", "ka", "router"):
            raise ValueError("Choose joint, ka or router")
        self.rows, self.view, self.meta = rows, view, meta
        self.index = (None if view == "router" else
                      [(i, j) for i, row in enumerate(rows) for j, _ in enumerate(row["windows"])])

    def __len__(self):
        if self.view == "router":
            return len(self.rows)
        return len(self.index) * (len(TYPE_NAMES) if self.view == "ka" else 1)

    def __getitem__(self, index):
        if index < 0 or index >= len(self):
            raise IndexError(index)
        cls, sep = (self.meta[key] for key in ("cls", "sep"))
        if self.view == "router":
            row = self.rows[index]
            return {"sentence_id": row["sentence_id"], "recipe_id": row["recipe_id"],
                    "windows": [pack_window(piece, cls, sep) for piece in row["windows"]],
                    **{key: row[key] for key in ("presence", "presence_mask") if key in row}}
        type_id = None
        if self.view == "ka":
            index, type_id = divmod(index, len(TYPE_NAMES))
        i, j = self.index[index]
        row = self.rows[i]
        piece = row["windows"][j]
        prompt = None if type_id is None else self.meta["prompts"][type_id]
        labels = piece.get("joint_labels") if type_id is None else (
            piece["ka_labels"][type_id] if "ka_labels" in piece else None)
        return {"sentence_id": row["sentence_id"], "recipe_id": row["recipe_id"], "window_id": j,
                "sentence_start": row["sentence_start"], **pack_window(piece, cls, sep, prompt, labels),
                **({"type_id": type_id} if type_id is not None else {})}


def collate(examples, pad_id):
    import torch

    router = "windows" in examples[0]
    rows = [piece for row in examples for piece in row["windows"]] if router else examples
    length = max(len(row["input_ids"]) for row in rows)
    pad = {"input_ids": pad_id, "attention_mask": 0, "token_type_ids": 0, "labels": IGNORE,
           "offsets": [-1,-1], "text_mask": False, "ownership_mask": False}
    tensors = {}
    for key, filler in pad.items():
        if key in rows[0]:
            values = [row[key] + [filler] * (length - len(row[key])) for row in rows]
            dtype = torch.bool if isinstance(filler, bool) else torch.int64
            tensors[key] = torch.tensor(values, dtype=dtype)
    for key in ("recipe_id", "sentence_id"):
        tensors[key] = [row[key] for row in examples]
    if router:
        tensors["window_to_sentence"] = torch.tensor(
            [i for i, row in enumerate(examples) for _ in row["windows"]], dtype=torch.int64)
        if "presence" in examples[0]:
            tensors["targets"] = torch.tensor([row["presence"] for row in examples], dtype=torch.float32)
            tensors["known_mask"] = torch.tensor([row["presence_mask"] for row in examples], dtype=torch.bool)
    else:
        for key in ("type_id", "window_id", "sentence_start"):
            if key in rows[0]:
                tensors[key] = torch.tensor([row[key] for row in rows], dtype=torch.int64)
    return tensors


def make_loader(release, split, view, batch_size=8, seed=42, lock=None):
    import torch
    from functools import partial

    return torch.utils.data.DataLoader(release.dataset(split, view, lock), batch_size=batch_size,
        shuffle=split == "train", generator=torch.Generator().manual_seed(seed),
        collate_fn=partial(collate, pad_id=release.meta["pad"]))
