"""Validation only. No unlock path is implemented here."""
from src.data.release import make_loader
from src.evaluation.exact_span import score
from src.inference.joint import predict_batches
from src.models.joint import view_for


def validate(model, cfg, release, bins):
    loader = make_loader(release, "val", view_for(cfg), batch_size=cfg["eval_batch_size"])
    predictions = predict_batches(model, loader, cfg)
    lengths = {(row["recipe_id"], row["sentence_id"]): sum(sum(w["owned"]) for w in row["windows"])
               for row in loader.dataset.rows}
    metrics = score(release.read("val", "gold"), predictions, bins=bins, lengths=lengths)
    if metrics["micro"]["support"] != release.meta["counts"]["val"]["entities"]:
        raise ValueError("Incomplete original validation gold")
    return metrics, predictions
