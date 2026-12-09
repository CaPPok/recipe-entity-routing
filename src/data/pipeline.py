"""Inventory, normalized audit, split and lineage for the primary gold release."""
import csv
import json
import random
from collections import Counter
from pathlib import Path

from .dedup import group_recipes, text_hash
from .io import (LABEL_MAP, ROOT, digest, file_hash, read_json, read_jsonl, value_hash,
                 write_csv, write_json, write_jsonl, atomic_write)
from .parse import parse_gold, sentences
from .sources import acquire, source_url

AUDIT = ROOT / "data/audit"
INTERIM = ROOT / "data/interim"
SPLITS = ROOT / "data/splits"
PARTITIONS = ("train", "val", "test")
SILVER_CARD = "https://huggingface.co/datasets/nuhuibrahim/recifine"
ERFG = "https://sites.google.com/view/yy-lab/resource/english-recipe-flowgraph"
REVIEWS = ROOT / "configs/duplicate_reviews.csv"


def audit_code_hash():
    files = ("dedup.py", "io.py", "parse.py", "pipeline.py", "schema.py", "sources.py")
    folder = Path(__file__).resolve().parent
    return value_hash({name: file_hash(folder / name) for name in files})


def audit(cfg, download=False):
    path = acquire("gold", cfg["gold"], download)
    acquire("tokenizer", cfg["tokenizer"], download)
    retrieval = path.with_suffix(".retrieval.json")
    recipes, issues = [], []
    seen = set()
    attrition = Counter()
    flags = Counter()
    schema = Counter()
    raw_spans = 0
    with path.open(encoding="utf-8") as stream:
        for line, raw in enumerate(stream, 1):
            row = None
            try:
                row = json.loads(raw)
                schema[type(row).__name__ + ":" + ",".join(sorted(row) if isinstance(row, dict) else [])] += 1
                if isinstance(row, dict) and isinstance(row.get("label"), list):
                    raw_spans += len(row["label"])
                recipe = parse_gold(row, cfg["gold"]["revision"], line)
                if recipe["recipe_id"] in seen:
                    raise ValueError("duplicate_source_id")
                seen.add(recipe["recipe_id"])
                recipe["raw_hash"] = digest(recipe["text"].encode("utf-8"))
                recipe["normalized_hash"] = text_hash(recipe["text"])
                parsed = sentences(recipe)
                assert "".join(item["text"] for item in parsed) == recipe["text"]
                for entity in recipe["entities"]:
                    surface = entity["surfaces"][0]
                    if surface != surface.strip():
                        flags["whitespace_edge_annotation"] += 1
                recipes.append(recipe)
                attrition["valid"] += 1
            except (ValueError, TypeError) as error:
                attrition["quarantined"] += 1
                issues.append({"line": line, "recipe_id": row.get("id") if isinstance(row, dict) else None,
                               "reason": str(error), "disposition": "excluded", "source": "recifinegold"})
    reviews = {}
    if REVIEWS.exists():
        with REVIEWS.open(encoding="utf-8", newline="") as stream:
            reviews = {(row["left"], row["right"]): row for row in csv.DictReader(stream)}
    groups, pairs, excluded = group_recipes(recipes, cfg, reviews)
    stale = set(reviews) - {(row["left"], row["right"]) for row in pairs}
    if stale:
        raise ValueError(f"stale duplicate reviews: {sorted(stale)}")
    pending = sum(pair["decision"] == "pending" for pair in pairs)
    maintained = []
    for recipe in sorted(recipes, key=lambda item: item["recipe_id"]):
        key = recipe["recipe_id"]
        if key not in excluded:
            maintained.append({**recipe, "group_id": groups[key]})
    write_jsonl(INTERIM / "gold_recipes.jsonl", maintained)
    write_jsonl(AUDIT / "quarantine.jsonl", issues)
    write_json(AUDIT / "label_map.json", LABEL_MAP)
    write_csv(AUDIT / "annotation_audit.csv", ("reason", "count", "unit", "disposition"), [
        *[{"reason": reason, "count": count, "unit": "recipe", "disposition": "quarantined"}
          for reason, count in sorted(Counter(row["reason"] for row in issues).items())],
        *[{"reason": reason, "count": count, "unit": "span", "disposition": "retained_raw"}
          for reason, count in sorted(flags.items())],
    ])
    write_csv(AUDIT / "duplicate_audit.csv", ("left", "right", "score", "reason", "decision", "reviewer", "note"), pairs)
    write_csv(AUDIT / "duplicate_groups.csv", ("recipe_id", "group_id", "representative"), [
        {"recipe_id": key, "group_id": group, "representative": excluded.get(key, key)}
        for key, group in sorted(groups.items())])
    write_csv(AUDIT / "exclusions.csv", ("recipe_id", "source_line", "reason", "representative"), [
        *[{"recipe_id": entry["recipe_id"], "source_line": entry["line"], "reason": entry["reason"]} for entry in issues],
        *[{"recipe_id": key, "reason": "identical_text_and_labels", "representative": keep}
          for key, keep in sorted(excluded.items())],
    ])
    write_json(AUDIT / "dedup_policy.json", {
        "normalization": "Unicode NFKC, casefold, collapse whitespace",
        "matching": "all gold pairs; word/punctuation token shingles (5 or shorter whole recipe), title from source ID",
        "near_review": cfg["near_review"], "near_strong": cfg["near_strong"],
        "decisions": "Exact text+labels collapse. Other candidates require a recorded decision. Linked recipes remain in one split.",
        "candidate_pairs": len(pairs), "pending_pairs": pending,
    })
    counts = {
        "input_rows": sum(attrition.values()), "valid_rows": attrition["valid"], "quarantined": attrition["quarantined"],
        "collapsed": len(excluded), "recipes": len(maintained), "source_spans": raw_spans,
        "spans": sum(len(recipe["entities"]) for recipe in maintained),
        "sentences": sum(len(sentences(recipe)) for recipe in maintained),
        "groups": len({recipe["group_id"] for recipe in maintained}),
    }
    write_json(AUDIT / "source_schema.json", {"gold": {"observed_keys": dict(schema), "source_split": "train",
              "row_unit": "recipe", "fields": {"id": "str", "text": "str", "label": "list[{start:int,end:int,tag:str}]"},
              "coordinates": "zero-based half-open Python str indices into source recipe text",
              "link_fields": [], "counts": counts}})
    inventory = [
        {"source": "ReciFineGold", "role": "primary_human_gold", "status": "audited", "published_rows": 500,
         "revision": cfg["gold"]["revision"], "source_split": "train", "file": path.name, "bytes": path.stat().st_size,
         "sha256": file_hash(path), "retrieval_utc": read_json(retrieval)["utc"] if retrieval.exists() else "",
         "local_rows": counts["input_rows"], "recipes": counts["recipes"], "sentences": counts["sentences"],
         "spans": counts["spans"], "license": "CC BY-NC 4.0 per release card",
         "url": source_url("gold", cfg["gold"]), "notes": "RecipeNLG sample; two annotators; ERFG guidelines; local coursework use."},
        {"source": "ERFG", "role": "excluded", "status": "access_terms_unconfirmed", "published_rows": 300,
         "url": ERFG, "notes": "Author GitHub repo hosts archives without an explicit license; lab page lists an email access workflow."},
        {"source": "ReciFineSilver", "role": "descriptive_only", "status": "see_silver_sample_audit", "published_rows": 2231142,
         "revision": "9e645a9e8fb433c2687970f3b5acd23379d2e2f1", "source_split": "train", "file": "ReciFine.csv",
         "url": SILVER_CARD, "license": "CC BY-NC 4.0 per release card",
         "notes": "Machine-derived surface lists without coordinates; teacher provenance for all rows is unresolved."},
    ]
    fields = ("source","role","status","published_rows","revision","source_split","file","bytes","sha256",
              "retrieval_utc","local_rows","recipes","sentences","spans","license","url","notes")
    write_csv(AUDIT / "dataset_inventory.csv", fields, inventory)
    write_csv(AUDIT / "checkpoint_provenance.csv", ("model", "revision", "lineage", "decision", "source"), [
        {"model": cfg["tokenizer"]["repo"], "revision": cfg["tokenizer"]["revision"],
         "lineage": "General-purpose BERT; BookCorpus and English Wikipedia at pretraining per card",
         "decision": "tokenizer verified; base weights candidate for B", "source": "https://huggingface.co/google-bert/bert-base-uncased"},
        {"model": "Published RecipeBERT/RecipeRoBERTa variants", "lineage": "ERFG and/or ReciFineGold exposure varies by checkpoint",
         "decision": "excluded from primary comparison", "source": "https://aclanthology.org/2026.findings-eacl.210/"},
    ])
    state = {"config_sha256": value_hash(cfg), "raw_sha256": cfg["gold"]["sha256"], "label_map_sha256": value_hash(LABEL_MAP),
             "audit_code_sha256": audit_code_hash(),
             "duplicate_reviews_sha256": file_hash(REVIEWS) if REVIEWS.is_file() else None,
             "recipes_sha256": file_hash(INTERIM / "gold_recipes.jsonl"), "pending_pairs": pending, "counts": counts}
    write_json(INTERIM / "audit_manifest.json", state)
    if pending:
        raise ValueError(f"{pending} duplicate decisions required; inspect {AUDIT / 'duplicate_audit.csv'}")
    if not maintained:
        raise ValueError("No eligible gold recipes")
    return state


def assign_split(recipes, seed):
    groups = {}
    for recipe in sorted(recipes, key=lambda row: row["recipe_id"]):
        groups.setdefault(recipe["group_id"], []).append(recipe)
    n = len(recipes)
    targets = {"train": n - 2 * round(n / 5), "val": round(n / 5), "test": round(n / 5)}
    remaining = targets.copy()
    rng = random.Random(seed)
    ranked = [(group, rng.random(), rows) for group, rows in sorted(groups.items())]
    result = {}
    for _, _, rows in sorted(ranked, key=lambda item: (-len(item[2]), item[1], item[0])):
        split = max(PARTITIONS, key=remaining.__getitem__)
        remaining[split] -= len(rows)
        result.update({recipe["recipe_id"]: split for recipe in rows})
    return result, targets


def leakage(rows, expected_ids):
    conflicts = {}
    for field in ("recipe_id", "group_id", "normalized_hash"):
        membership = {}
        for row in rows:
            membership.setdefault(row[field], set()).add(row["split"])
        conflicts[field] = sorted(key for key, splits in membership.items() if len(splits) > 1)
    observed = [row["recipe_id"] for row in rows]
    passed = len(set(observed)) == len(observed) and set(observed) == set(expected_ids) and not any(conflicts.values())
    return {"passed": passed, "conflicts": conflicts, "rows": len(observed),
            "coverage_complete": set(observed) == set(expected_ids), "unique_ids": len(set(observed))}


def split_gold(cfg):
    audit_state = read_json(INTERIM / "audit_manifest.json")
    path = INTERIM / "gold_recipes.jsonl"
    if (audit_state["pending_pairs"] or not audit_policy_matches(audit_state, cfg)
            or audit_state["recipes_sha256"] != file_hash(path)):
        raise ValueError("Audit not ready or stale; rerun audit")
    recipes = list(read_jsonl(path))
    membership, targets = assign_split(recipes, cfg["split_seed"])
    replay, _ = assign_split(list(reversed(recipes)), cfg["split_seed"])
    if membership != replay:
        raise ValueError("Split assignment depends on input order")
    fields = ("recipe_id", "group_id", "source", "revision", "raw_hash", "normalized_hash", "split")
    rows = [{key: recipe[key] if key != "split" else membership[recipe["recipe_id"]] for key in fields}
            for recipe in recipes]
    report = leakage(rows, membership)
    report["unresolved_candidates"] = audit_state["pending_pairs"]
    report["external_training_recipes"] = 0
    report["recipe_counts"] = dict(Counter(membership.values()))
    report["pairwise_overlap"] = {
        f"{x}/{y}": {field: len({row[field] for row in rows if row["split"] == x}
                                & {row[field] for row in rows if row["split"] == y})
                     for field in ("recipe_id", "group_id", "normalized_hash")}
        for i, x in enumerate(PARTITIONS) for y in PARTITIONS[i + 1:]}
    write_json(AUDIT / "leakage_report.json", report)
    if not report["passed"] or set(membership.values()) != set(PARTITIONS):
        raise ValueError("Recipe grouping, coverage or split size failed")
    path_manifest = SPLITS / "split_manifest.csv"
    write_csv(path_manifest, fields, rows)
    for partition in PARTITIONS:
        ids = [key for key in sorted(membership) if membership[key] == partition]
        atomic_write(SPLITS / f"{partition}.ids", lambda stream: stream.write("".join(f"{key}\n" for key in ids)))
        write_jsonl(INTERIM / f"{partition}.jsonl", (
            {**sentence, "split": partition, "group_id": recipe["group_id"]}
            for recipe in recipes if membership[recipe["recipe_id"]] == partition for sentence in sentences(recipe)))
    state = {"algorithm": "capacity-first, seeded ties among groups of equal size", "seed": cfg["split_seed"],
             "targets": targets, "counts": report["recipe_counts"], "manifest_sha256": file_hash(path_manifest),
             "audit": audit_state, "shuffled_replay_equal": True,
             "ids_sha256": {key: file_hash(SPLITS / f"{key}.ids") for key in PARTITIONS},
             "sentences_sha256": {key: file_hash(INTERIM / f"{key}.jsonl") for key in PARTITIONS}}
    write_json(SPLITS / "split_meta.json", state)
    return state


def audit_policy_matches(state, cfg):
    return (state["config_sha256"] == value_hash(cfg)
            and state.get("audit_code_sha256") == audit_code_hash()
            and state["label_map_sha256"] == value_hash(LABEL_MAP)
            and state["duplicate_reviews_sha256"] == (file_hash(REVIEWS) if REVIEWS.is_file() else None))


def verified_split(cfg):
    state = read_json(SPLITS / "split_meta.json")
    if (state["audit"]["recipes_sha256"] != file_hash(INTERIM / "gold_recipes.jsonl")
            or not audit_policy_matches(state["audit"], cfg)
            or state["audit"] != read_json(INTERIM / "audit_manifest.json")
            or state["manifest_sha256"] != file_hash(SPLITS / "split_manifest.csv")):
        raise ValueError("Stale split configuration or mutated manifest")
    for key in PARTITIONS:
        if (state["ids_sha256"][key] != file_hash(SPLITS / f"{key}.ids")
                or state["sentences_sha256"][key] != file_hash(INTERIM / f"{key}.jsonl")):
            raise ValueError(f"Mutated split artifacts: {key}")
    return state
