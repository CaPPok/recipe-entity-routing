"""Deterministic validation cases. Public tables omit recipe text and surfaces."""
from src.data.io import TYPE_NAMES
from src.evaluation.exact_span import _spans


def examples(gold, full, routed):
    seen = set()
    rows, local = [], []
    for index, (g, f, p) in enumerate(zip(gold, full, routed, strict=True)):
        if any((r["recipe_id"], r["sentence_id"]) != (g["recipe_id"], g["sentence_id"]) for r in (f, p)):
            raise ValueError("Example order mismatch")
        text = g["text"]
        truth, e2, e5 = [_spans(item, text) for item in (g, f, p)]
        selected = [TYPE_NAMES[i] for i in p["selected_type_ids"]]

        def save(reason, name, gold_parts, pred_parts, baseline=None):
            label = (reason, name) if reason in ("correct", "router_skip") else reason
            if label in seen:
                return
            seen.add(label)
            row = dict(case=reason, validation_row=index, entity_type=name, gold=gold_parts,
                       predicted=pred_parts, E2_exact=baseline, selected=name in selected)
            rows.append(row)
            local.append(dict(row, text=text, original_annotations=g["entities"], E2=f["entities"],
                              E5=p["entities"], selected_types=selected))

        for name, parts in sorted(truth & e5):
            save("correct", name, parts, parts, (name, parts) in e2)
            if len({x[0] for x in truth & e5}) >= 4 and truth == e5:
                save("multi_type", name, parts, parts, (name, parts) in e2)
        for name, parts in sorted(truth - e5):
            if name not in selected:
                if (name, parts) in e2:
                    save("router_skip", name, parts, None, True)
                continue
            for guess, other in sorted(e5):
                if name == guess and any(a < d and c < b for a,b in parts for c,d in other):
                    save("overlap_boundary", name, parts, other, (name, parts) in e2)
                if parts == other and guess != name:
                    save("wrong_type", name, parts, (guess, other), (name, parts) in e2)
        for name, parts in sorted(e5 - truth):
            if not any(segments == parts for _, segments in truth):
                save("false_positive", name, None, parts)
    return rows, local
