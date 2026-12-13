"""Post-hoc fixed budget and recall-floor controls on validation only."""
from math import ceil

import numpy as np

from src.data.io import TYPE_NAMES
from src.evaluation.selection import filter_ka, quality
from src.evaluation.study import scores


def controlled(gold, predictions, rank, probabilities, bins, lengths, settings):
    # The all-KA stream and router loader are in identical validation order.
    ids = [(r["recipe_id"], r["sentence_id"]) for r in gold]
    if ids != [(r["recipe_id"], r["sentence_id"]) for r in predictions]:
        raise ValueError("Mismatched sentence order")
    target = np.zeros((len(ids), len(TYPE_NAMES)), dtype=bool)
    for i, row in enumerate(gold):
        for ent in row["entities"]:
            target[i, TYPE_NAMES.index(ent["type"])] = True
    controls = []
    for name in ["E3", *probabilities]:
        if name == "E3":
            # A common ordering for every sentence, tied across sentences.
            strength = np.broadcast_to(-np.argsort(rank), target.shape).astype(float)
        else:
            strength = probabilities[name].numpy().astype(float)
        ordering = np.argsort(-strength, axis=1, kind="stable")

        def record(mode, goal, chosen, cutoff=None):
            result = quality(gold, filter_ka(predictions, chosen), bins, lengths)
            controls.append(dict(experiment=name, comparison=mode, target=goal, cutoff=cutoff,
                                 **scores(result)))

        for k in settings["query_budgets"]:
            record("top_k", k, ordering[:, :k].tolist())
        # Argmax is always retained. Pick the highest global cutoff that
        # includes the required number of positive pairs. Keep all ties.
        forced = np.zeros_like(target)
        forced[np.arange(len(ids)), ordering[:, 0]] = True
        positives = np.sort(strength[target & ~forced])[::-1]
        for floor in settings["recall_floors"]:
            need = ceil(floor * int(target.sum())) - int((target & forced).sum())
            threshold = float(positives[need-1]) if need > 0 else None
            keep = forced if threshold is None else forced | (strength >= threshold)
            chosen = [np.flatnonzero(row).tolist() for row in keep]
            record("recall_floor", floor, chosen, len(chosen[0]) if name == "E3" else threshold)
            if controls[-1]["presence_recall"] < floor:
                raise RuntimeError("Recall floor not satisfied")
    return controls
