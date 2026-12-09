"""Download and inspect the pinned public ERFG archives for descriptive analysis."""
import argparse
import json
import urllib.request
import zipfile
from collections import Counter
from io import BytesIO
from pathlib import Path
from tempfile import NamedTemporaryFile

from src.data.dedup import jaccard, signatures
from src.data.io import ROOT, digest, read_jsonl, write_csv, write_json

REVISION = "6ce54d6cde1d272eb33f218491ab7296c9e776a0"
SOURCE = f"https://raw.githubusercontent.com/yamakata/recipe_dataset/{REVISION}"
RAW = ROOT / "data/raw/erfg" / REVISION
AUDIT = ROOT / "data/audit"
FILES = {
    "README.md": "4b204b525d891c94db54e4123947bdfe1be23dded665cdd5ad84d31e38a27773",
    "r-100.json": "5b7ce1708601cc416015a85d46eb1db91b4d4130ecce407dcd43e44d98d45f70",
    "r-100.zip": "5c770f56e9cbda9e020f87d759fff26af4bb99d5a9e907ade5064d069616d3fa",
    "r-200.json": "7d6ba312c84ce0bf81a920540e518f6509b1dae482c305168cbea22dde4276d8",
    "r-200.zip": "b766ef3f1cb7ade75f4a89bd138d026706af16d110a1f07c1ae293206caf45d1",
}
LABELS = {"F": "FOOD", "T": "TOOL", "D": "DURATION", "Q": "QUANTITY", "Ac": "ACTION_BY_CHEF",
          "Ac2": "ACTION_BY_CHEF_DISCONTINUOUS", "Af": "ACTION_BY_FOOD", "At": "ACTION_BY_TOOL",
          "Sf": "FOOD_STATE", "St": "TOOL_STATE"}


def source_bytes(name, download):
    path = RAW / name
    if path.is_file():
        data = path.read_bytes()
    elif download:
        with urllib.request.urlopen(f"{SOURCE}/{name}", timeout=45) as response:
            data = response.read(1_000_001)
        if digest(data) == FILES[name]:
            RAW.mkdir(parents=True, exist_ok=True)
            with NamedTemporaryFile(dir=RAW, delete=False) as stream:
                scratch = Path(stream.name)
                try:
                    stream.write(data)
                    stream.close()
                    scratch.replace(path)
                finally:
                    scratch.unlink(missing_ok=True)
    else:
        raise FileNotFoundError(f"{path} is missing. Run with --download to fetch the pinned ERFG files.")
    if digest(data) != FILES[name]:
        raise ValueError(f"ERFG checksum mismatch for {name}")
    return data


def audit_erfg(download=False):
    blobs = {name: source_bytes(name, download) for name in FILES}
    summary = {"revision": REVISION, "source": "https://github.com/yamakata/recipe_dataset",
               "raw_files": {name: {"sha256": FILES[name], "bytes": len(content)}
                             for name, content in blobs.items()},
               "role": "local descriptive audit", "training_rows": 0,
               "license": "No explicit license file in the pinned public repository",
               "schema": [".list: step, sentence, token coordinate, token text, POS, BIO tag",
                          ".flow: source coordinate triplet, edge label, target coordinate triplet"]}
    type_rows, issues, recipes = [], [], []
    for subset, expected in (("r-100", 100), ("r-200", 200)):
        stats, tags = Counter(), Counter()
        with zipfile.ZipFile(BytesIO(blobs[f"{subset}.zip"])) as archive:
            paths = [name for name in archive.namelist() if name.startswith(f"{subset}/")]
            lists = sorted(name for name in paths if name.endswith(".list"))
            flows = {name.removesuffix(".flow") for name in paths if name.endswith(".flow")}
            if len(lists) != expected or flows != {name.removesuffix(".list") for name in lists}:
                raise ValueError(f"Unexpected archive structure: {subset}")
            stats.update(recipes=len(lists), list_files=len(lists), flow_files=len(flows),
                         url_metadata_rows=len(json.loads(blobs[f"{subset}.json"])))
            for name in lists:
                token_text, sentences = [], set()
                for line_no, line in enumerate(archive.read(name).decode("utf-8-sig").splitlines(), 1):
                    if not line.strip() or line.lstrip().startswith("#"):
                        continue
                    # ASCII spaces delimit fields. U+2001 can occur inside a token.
                    fields = line.strip().split(" ")
                    if len(fields) != 6 or not all(value.isdecimal() for value in fields[:3]) or not fields[3]:
                        raise ValueError(f"Malformed ERFG token at {name}:{line_no}")
                    if not fields[4] or any(char.isspace() for char in fields[3]):
                        reason = "missing_pos" if not fields[4] else "unicode_space_in_token"
                        stats["nonstandard_list_rows"] += 1
                        issues.append({"subset": subset, "recipe": name, "line": line_no,
                                       "columns": len(fields), "reason": reason})
                    tag = fields[-1]
                    if tag != "O":
                        base, marker = tag.rsplit("-", 1)
                        if base not in LABELS or marker not in ("B", "I"):
                            raise ValueError(f"Unknown ERFG tag {tag!r}")
                        tags[base, marker] += 1
                    stats["valid_token_rows"] += 1
                    sentences.add(tuple(fields[:2]))
                    token_text.append(fields[3])
                stats["observed_sentences"] += len(sentences)
                recipes.append((name, signatures(" ".join(token_text))))
                flow = archive.read(name.removesuffix(".list") + ".flow")
                stats["flow_relation_rows"] += sum(
                    bool(line.strip()) and not line.lstrip().startswith(b"#") for line in flow.splitlines())
        summary[subset] = dict(stats)
        type_rows.extend({"subset": subset, "type": label, "source_tag": base,
                          "begin_tags": tags[base, "B"], "inside_tags": tags[base, "I"]}
                         for base, label in LABELS.items())
    gold = ROOT / "data/interim/gold_recipes.jsonl"
    pairs = []
    if gold.is_file():
        reference = [(row["recipe_id"], signatures(row["text"])) for row in read_jsonl(gold)]
        for name, grams in recipes:
            for key, ref in reference:
                score = jaccard(grams, ref)
                if score >= .70:
                    pairs.append({"erfg_recipe": name, "gold_recipe": key, "jaccard": round(score, 6)})
        summary["gold_screen"] = {"gold_recipes": len(reference), "erfg_recipes": len(recipes),
                                  "near_threshold": .70, "candidate_pairs": len(pairs),
                                  "method": "token 5-gram Jaccard on ERFG token sequence and canonical Gold text"}
    write_csv(AUDIT / "erfg_type_counts.csv", ("subset", "type", "source_tag", "begin_tags", "inside_tags"), type_rows)
    write_csv(AUDIT / "erfg_list_issues.csv", ("subset", "recipe", "line", "columns", "reason"), issues)
    write_csv(AUDIT / "erfg_gold_overlap.csv", ("erfg_recipe", "gold_recipe", "jaccard"), pairs)
    write_json(AUDIT / "erfg_inventory.json", summary)
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--download", action="store_true")
    args = parser.parse_args()
    print(json.dumps(audit_erfg(args.download), indent=2))


if __name__ == "__main__":
    main()
