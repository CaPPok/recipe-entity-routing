"""Validate release integrity and exercise actual CPU data batches without training."""
import argparse
import random
from itertools import islice
from pathlib import Path

import torch

from src.data.encode import Encoder, encoded_sentence
from src.data.io import IGNORE, ROOT, config, file_hash, read_json, write_jsonl, write_json
from src.data.release import DataRelease, check_projection, make_loader


def run(cfg, smoke_size, output_dir=None):
    processed = ROOT / "data/processed"
    latest = read_json(processed / "latest.json")
    manifest = processed / latest["release_id"] / "manifest.json"
    if latest["manifest_sha256"] != file_hash(manifest):
        raise ValueError("Changed release manifest")
    release = DataRelease(manifest, cfg)
    encoder = Encoder(cfg)
    reports = {}
    for view in ("joint", "ka", "router"):
        loader = make_loader(release, "train", view, batch_size=8, seed=42)
        count = 0
        shapes = []
        for batch in islice(loader, smoke_size // 8):
            size = len(batch["sentence_id"])
            assert batch["input_ids"].dtype == torch.int64
            assert batch["offsets"].shape == (*batch["input_ids"].shape, 2)
            assert batch["input_ids"].shape[1] <= cfg["max_length"]
            assert batch["attention_mask"].shape == batch["input_ids"].shape
            if view == "router":
                assert batch["targets"].shape == (size, 10)
                assert batch["known_mask"].all()
            else:
                assert torch.all(batch["labels"][~(batch["text_mask"] & batch["ownership_mask"])] == IGNORE)
            count += size
            shapes.append(list(batch["input_ids"].shape))
        assert count == smoke_size
        reports[view] = {"records_checked": count, "available_records": len(loader.dataset), "batch_shapes": shapes}
    train = release.read("train", "gold")
    review = random.Random(42).sample(train, 10)
    example_log = []
    for row in review:
        encoded, exceptions = encoded_sentence(row, encoder, True)
        check_projection(row, encoded, exceptions)
        sample_entities = [{**entity, "actual_surfaces": [row["text"][start:end] for start, end in entity["segments"]]}
                           for entity in row["entities"]]
        assert all(entity["actual_surfaces"] == entity["surfaces"] for entity in sample_entities)
        example_log.append({"sentence_id": row["sentence_id"], "text": row["text"],
                            "entities": sample_entities, "projection_exceptions": exceptions})
    audit = ROOT / "data/audit" if output_dir is None else Path(output_dir)
    # Keep A's original review and avoid copying recipe text into B's reports.
    if output_dir is None:
        write_jsonl(audit / "train_span_review.jsonl", example_log)
    test_shard = release.meta["shards"]["test/inputs"]
    assert file_hash(manifest.parent / test_shard["path"]) == test_shard["sha256"]
    result = {"release_id": release.meta["release_id"], "manifest_sha256": file_hash(manifest),
              "split_sha256": release.meta["split_sha256"], "views": reports,
              "sample_round_trip_count": len(review), "smoke_size_per_view": smoke_size,
              "test_access": "locked", "torch": torch.__version__}
    write_json(audit / "data_smoke.json", result)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="configs/data.yaml")
    parser.add_argument("--smoke-size", type=int, choices=range(32,129,8), default=64, metavar="32..128 (step 8)")
    parser.add_argument("--output-dir", type=Path, help="Write only a summary here, preserving the original audit")
    args = parser.parse_args()
    print(run(config(args.config), args.smoke_size, args.output_dir))


if __name__ == "__main__":
    main()
