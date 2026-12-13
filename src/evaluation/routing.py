"""Sentence-type recall counts a given type once per sentence."""
from src.data.io import TYPE_NAMES


def routing_metrics(gold, predictions):
    selected = {(p["recipe_id"], p["sentence_id"]): set(p["selected_type_ids"]) for p in predictions}
    if len(selected) != len(predictions) or selected.keys() != {(r["recipe_id"], r["sentence_id"]) for r in gold}:
        raise ValueError("Expected one selection per gold sentence")
    hits, support = [0] * len(TYPE_NAMES), [0] * len(TYPE_NAMES)
    skipped = empty = empty_queries = 0
    for row in gold:
        chosen = selected[row["recipe_id"], row["sentence_id"]]
        if not chosen.issubset(range(len(TYPE_NAMES))):
            raise ValueError("Unknown selected type")
        ids = [TYPE_NAMES.index(e["type"]) for e in row["entities"]]
        if not ids:
            empty += 1
            empty_queries += len(chosen)
        for i in set(ids):
            hits[i] += int(i in chosen)
            support[i] += 1
        skipped += sum(i not in chosen for i in ids)
    recalls = [h / s if s else None for h, s in zip(hits, support)]
    valid = [r for r in recalls if r is not None]
    return {"micro_recall": sum(hits) / sum(support) if sum(support) else None,
            "macro_recall": sum(valid) / len(valid) if valid else None,
            "per_type": {t: {"recall": recalls[i], "support": support[i]} for i, t in enumerate(TYPE_NAMES)},
            "selected_per_sentence": sum(map(len, selected.values())) / len(gold) if gold else None,
            "selected_per_recipe": sum(map(len, selected.values())) / len({k[0] for k in selected}) if gold else None,
            "skipped_entities": skipped, "empty_sentences": empty, "empty_queries": empty_queries}
