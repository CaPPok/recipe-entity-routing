"""Two checks focused on exact scoring and the real release, without training."""
from src.data.io import TYPE_NAMES, config
from src.data.release import make_loader
from src.evaluation.exact_span import score
from src.inference.decode import SpanCollector, decode_bio
from src.training.runtime import load_data


def test_exact_decisions():
    # Orphan I-CHEF is repaired, and an adjacent I-FOOD starts another entity.
    gold = {"recipe_id": "r", "sentence_id": "s", "text": "Add salt.",
            "entities": [{"type": "ACTION_BY_CHEF", "segments": [[0, 3]]},
                         {"type": "FOOD", "segments": [[4, 8]]}]}
    predicted = decode_bio([(10, 0, 3), (2, 4, 8), (0, 8, 9)])
    for entities, expected in [
        (predicted, (2, 0, 0)), (predicted[:1], (1, 0, 1)),
        (predicted + predicted, (2, 0, 0)), ([], (0, 0, 2)),
        ([predicted[0], dict(predicted[1], type="TOOL")], (1, 1, 1)),
        ([predicted[0], dict(predicted[1], segments=[[4, 7]])], (1, 1, 1)),
    ]:
        m = score([gold], [dict(gold, entities=entities)])["micro"]
        assert (m["tp"], m["fp"], m["fn"]) == expected


def test_validation_bio_round_trip():
    # This is a projection check, never a model score. All eight exceptions stay in gold.
    release, _ = load_data(config("configs/joint.yaml"))
    gold = release.read("val", "gold")
    for view in ("joint", "ka"):
        collector = SpanCollector()
        for batch in make_loader(release, "val", view, batch_size=64):
            collector.add(batch, batch["labels"].clamp_min(0))
        metrics = score(gold, collector.finish())
        m = metrics["micro"]
        assert metrics["sentences"] == 549 and metrics["macro_types"] == len(TYPE_NAMES)
        assert (m["tp"], m["fp"], m["fn"], m["support"]) == (2174, 0, 8, 2182)
