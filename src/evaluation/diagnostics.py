"""Validation diagnostics. No part of this analysis selects checkpoints."""
from collections import Counter, defaultdict

import numpy as np

from src.data.io import TYPE_NAMES
from src.evaluation.exact_span import _index, _spans


def diagnostics(gold, predictions, seed, draws=1000):
    truth = _index(gold)
    recipe_ids = sorted({r for r, _ in truth})
    samples = np.random.default_rng(seed).integers(len(recipe_ids), size=(draws, len(recipe_ids)))
    f1, errors = {}, {}
    for name, rows in predictions.items():
        guesses = _index(rows)
        grouped = defaultdict(lambda: np.zeros(3, dtype=np.int64))
        reasons = Counter()
        for key, row in truth.items():
            actual = _spans(row, row["text"])
            predicted = _spans(guesses[key], row["text"])
            selected = {TYPE_NAMES[j] for j in guesses[key].get("selected_type_ids", range(len(TYPE_NAMES)))}
            grouped[key[0]] += [len(actual & predicted), len(predicted - actual), len(actual - predicted)]
            for label, segments in actual - predicted:
                if label not in selected:
                    reasons["selector_skip"] += 1
                elif any(parts == segments for _, parts in predicted):
                    reasons["wrong_type_same_span"] += 1
                elif any(t == label and a < d and c < b for t, parts in predicted
                         for a, b in parts for c, d in segments):
                    reasons["same_type_boundary_overlap"] += 1
                else:
                    reasons["other_extractor_miss"] += 1
        errors[name] = dict(reasons)
        counts = np.stack([grouped[r] for r in recipe_ids])
        tp, fp, fn = counts[samples].sum(axis=1).T
        f1[name] = 2 * tp / (2 * tp + fp + fn)
    intervals = {}
    for name, base in [("E2", "E1"), ("E5", "E1"), ("E5", "E2"), ("E5", "E4"),
                       ("E5", "E6a"), ("E5", "E6b")]:
        if name not in f1 or base not in f1:
            continue
        intervals[f"{name}-{base}"] = np.percentile(f1[name] - f1[base], [2.5, 97.5]).tolist()
    return {"false_negative_categories": errors, "paired_validation_bootstrap": {
        "unit": "recipe", "recipes": len(recipe_ids), "draws": draws, "seed": seed,
        "micro_f1_delta_95_percentile": intervals}}


def matched_controls(grid, recall_target):
    """Compare nearest grid points, exposing actual cost and recall gaps."""
    rows = []
    for metric, target in (("queries", 5.0), ("presence_recall", recall_target)):
        for name in dict.fromkeys(p["experiment"] for p in grid):
            point = min((p for p in grid if p["experiment"] == name),
                        key=lambda p: (abs(p[metric] - target), p["value"]))
            rows.append(dict(matched_on=metric, target=target, gap=point[metric] - target, **point))
    return rows
