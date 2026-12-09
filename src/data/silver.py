"""Bounded Silver diagnostics at recipe level. This module writes no training rows."""
import ast
import csv
import json
import random
import urllib.request
from collections import Counter, defaultdict
from datetime import datetime, timezone
from io import StringIO

from .dedup import normalized, signatures
from .io import ROOT, TYPE_NAMES, digest, file_hash, read_jsonl, write_csv, write_json

REVISION = "9e645a9e8fb433c2687970f3b5acd23379d2e2f1"
URL = f"https://huggingface.co/datasets/nuhuibrahim/recifine/resolve/{REVISION}/ReciFine.csv"
SIZE = 25_165_824
SHA = "0a6b708cfd7c9f70e8d92e9807f62415a7494bfbc519b629c7674fa6ebae73f4"
PATH = ROOT / "data/raw/recifinesilver" / REVISION / "ReciFine.prefix.csv"


def snapshot(download):
    if not PATH.exists() and download:
        request = urllib.request.Request(URL, headers={"Range": f"bytes=0-{SIZE - 1}"})
        with urllib.request.urlopen(request, timeout=60) as response:
            if response.status != 206 or not response.headers.get("Content-Range", "").startswith(
                    f"bytes 0-{SIZE - 1}/"):
                raise ValueError("Silver endpoint did not honor bounded Range")
            data = response.read(SIZE + 1)
        if digest(data) != SHA:
            raise ValueError("Unexpected Silver byte range checksum")
        PATH.parent.mkdir(parents=True, exist_ok=True)
        PATH.write_bytes(data)
        write_json(PATH.with_suffix(".retrieval.json"), {"utc": datetime.now(timezone.utc).isoformat()})
    if not PATH.exists():
        return None
    if file_hash(PATH) != SHA:
        raise ValueError("Silver byte-range checksum changed")
    return PATH


def sample(download=False, seed=42, n=10_000):
    path = snapshot(download)
    if path is None:
        return None, {"status": "skipped_missing_bounded_snapshot", "revision": REVISION, "url": URL}
    raw = path.read_bytes()
    # The final physical line might end in a truncated record. Strict CSV prevents
    # a truncated quoted record from being interpreted as a valid recipe.
    text = raw[:raw.rfind(b"\n") + 1].decode("utf-8")
    csv.field_size_limit(5_000_000)
    reader = csv.DictReader(StringIO(text, newline=""), strict=True)
    if not set(("directions", "title", "link", "source", *TYPE_NAMES)).issubset(reader.fieldnames or ()):
        raise ValueError("Unexpected Silver schema")
    complete = []
    missing = 0
    try:
        for index, row in enumerate(reader):
            if None in row or any(value is None for value in row.values()):
                missing += 1
                continue
            complete.append((index, row))
    except csv.Error as exc:
        if str(exc) != "unexpected end of data" or reader.line_num < len(text.splitlines()) - 2:
            raise
    selected = sorted(random.Random(seed).sample(complete, min(n, len(complete))))
    rows = []
    discarded = Counter()
    for index, row in selected:
        try:
            directions = json.loads(row["directions"])
            labels = {name: ast.literal_eval(row[name]) for name in TYPE_NAMES}
            if not isinstance(directions, list) or not directions or not all(isinstance(x, str) for x in directions):
                raise ValueError("directions")
            if not all(isinstance(items, list) and all(isinstance(x, str) and x.strip() for x in items)
                       for items in labels.values()):
                raise ValueError("machine_labels")
            joined = "\n".join(directions)
            if not joined.strip():
                raise ValueError("empty_recipe")
        except (ValueError, SyntaxError, TypeError) as exc:
            discarded[type(exc).__name__] += 1
            continue
        rows.append({"index": index, "text": joined, "directions": directions, "link": row["link"],
                     "source": row["source"], "labels": labels})
    return rows, {"status": "descriptive_only", "revision": REVISION, "url": URL, "sha256": SHA,
                  "range_bytes": SIZE, "prefix_complete_rows": len(complete), "malformed_prefix_rows": missing,
                  "seed": seed, "selected_rows": len(selected), "valid_sample_rows": len(rows),
                  "unique_links": len({row["link"] for row in rows if row["link"]}),
                  "source_mix": dict(Counter(row["source"] for row in rows)), "malformed_sample_rows": dict(discarded),
                  "annotation_unit": "surface items per recipe; no exact character offsets or mention multiplicity guarantee",
                  "sample_limit": "seeded sample from contiguous byte prefix; source order may bias the sample"}


def overlap(rows, threshold):
    base = ROOT / "data/interim"
    index = defaultdict(list)
    sizes, split_of, normalized_gold = {}, {}, defaultdict(list)
    for split in ("train", "val", "test"):
        chunks = defaultdict(list)
        for sentence in read_jsonl(base / f"{split}.jsonl"):
            chunks[sentence["recipe_id"]].append(sentence["text"])
        for key, text in chunks.items():
            full = "".join(text)
            grams = signatures(full)
            sizes[key] = len(grams)
            split_of[key] = split
            normalized_gold[normalized(full)].append(key)
            for gram in grams:
                index[gram].append(key)
    pairs = []
    for row in rows:
        grams = signatures(row["text"])
        common = Counter(key for gram in grams for key in index.get(gram, ()))
        exact = set(normalized_gold.get(normalized(row["text"]), ()))
        for key in sorted(set(common) | exact):
            union = len(grams) + sizes[key] - common[key]
            score = common[key] / union if union else 0
            if score >= threshold or key in exact:
                pairs.append({"silver_row_index": row["index"], "gold_recipe_id": key,
                              "gold_split": split_of[key], "jaccard": round(score, 6),
                              "match": "exact_normalized" if key in exact else "near_candidate",
                              "disposition": "excluded_from_supervised_release"})
    return pairs


def diagnostics(rows, meta, output, threshold):
    if rows is not None:
        pairs = overlap(rows, threshold)
        meta.update({"overlap_pairs": dict(Counter(row["gold_split"] for row in pairs)),
                     "unique_sample_rows_with_candidates": len({row["silver_row_index"] for row in pairs}),
                     "minimum_near_jaccard": threshold, "eligible_for_training": False})
        write_csv(output / "silver_gold_overlap.csv",
                  ("silver_row_index","gold_recipe_id","gold_split","jaccard","match","disposition"), pairs)
        items = sum(sum(len(items) for items in row["labels"].values()) for row in rows)
        meta["machine_label_items"] = items
    write_json(output / "silver_sample.json", meta)
