"""One-to-one exact typed span scoring on the original sentence gold."""
from collections import Counter
from statistics import mean

from src.data.io import TYPE_NAMES
from src.data.schema import validate_segments


def counts(tp, fp, fn):
    support = tp + fn
    return {"tp": tp, "fp": fp, "fn": fn, "support": support,
            "precision": tp / (tp + fp) if tp + fp else None,
            "recall": tp / support if support else None,
            "f1": 2 * tp / (2 * tp + fp + fn) if support else None}


def _index(rows):
    by_id = {}
    for row in rows:
        key = row["recipe_id"], row["sentence_id"]
        if key in by_id:
            raise ValueError(f"Duplicate sentence: {key}")
        by_id[key] = row
    return by_id


def _spans(row, text):
    spans = set()
    for e in row["entities"]:
        if e["type"] not in TYPE_NAMES:
            raise ValueError("Unknown entity type")
        validate_segments(text, e["segments"])
        spans.add((e["type"], tuple(map(tuple, e["segments"]))))
    return spans


def _summarize(totals, names=TYPE_NAMES):
    return counts(*(sum(totals[tag, name] for name in names) for tag in ("tp", "fp", "fn")))


def score(gold, predictions, *, bins=None, lengths=None):
    truth, guessed = _index(gold), _index(predictions)
    if truth.keys() != guessed.keys():
        raise ValueError("Predictions must cover exactly the gold sentence IDs")
    totals = Counter()
    groups = {k: Counter() for k in ("rare_present", "long", "many_types", "mixed", "empty", "structural")}
    sizes = Counter()
    for key, row in truth.items():
        target = _spans(row, row["text"])
        pred = _spans(guessed[key], row["text"])
        local = Counter((tag, name) for tag, spans in
                        (("tp", target & pred), ("fp", pred - target), ("fn", target - pred))
                        for name, _ in spans)
        totals.update(local)
        if bins is None:
            continue
        types = {name for name, _ in target}
        segments = sorted(seg for _, parts in target for seg in parts)
        overlap = any(left[1] > right[0] for left, right in zip(segments, segments[1:]))
        flags = {
            "rare_present": types.intersection(bins["rare_types"]),
            "long": lengths[key] > bins["long_sentence_subwords_gt"],
            "many_types": len(types) >= bins["multi_type_min"],
            "mixed": any(t.startswith("ACTION_BY_") for t in types) and types & {"FOOD_STATE", "TOOL_STATE"},
            "empty": not target,
            "structural": overlap or any(len(parts) > 1 for _, parts in target),
        }
        for group, present in flags.items():
            if present:
                sizes[group] += 1
                groups[group].update(local)

    per_type = {name: _summarize(totals, [name]) for name in TYPE_NAMES}
    supported = [v["f1"] for v in per_type.values() if v["support"]]
    result = {"sentences": len(truth), "recipes": len({r for r, _ in truth}),
              "micro": _summarize(totals), "per_type": per_type,
              "macro_f1": mean(supported) if supported else None, "macro_types": len(supported)}
    if bins is not None:
        result["rare_entities"] = _summarize(totals, bins["rare_types"])
        result["subsets"] = {g: {"sentences": sizes[g], **_summarize(v)} for g, v in groups.items()}
    return result
