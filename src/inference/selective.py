"""Raw sentence to typed spans. Construct only the selected sentence-type pairs."""
import numpy as np
import torch

from src.data.io import TYPE_NAMES
from src.data.encode import pack_window
from src.data.release import collate
from src.inference.joint import predict_batches
from src.models.router import choose


def inference_batch(rows, pad):
    """Build only inference fields. Keep integer IDs on the host for stitching."""
    width = max(len(row["input_ids"]) for row in rows)
    batch = {key: [r[key] for r in rows] for key in ("recipe_id", "sentence_id", "window_id", "type_id")
             if key in rows[0]}
    for key, fill, dtype in (("input_ids", pad, np.int64), ("token_type_ids", 0, np.int64),
                             ("attention_mask", 0, np.int64), ("text_mask", False, bool),
                             ("ownership_mask", False, bool), ("offsets", [-1, -1], np.int64)):
        values = [r[key] + [fill] * (width - len(r[key])) for r in rows]
        batch[key] = torch.from_numpy(np.asarray(values, dtype=dtype))
    return batch


@torch.inference_mode()
def extract(model, encoder, cfg, sentences, *, router=None, threshold=None, fixed=None,
            max_pairs=80, mark=None, fast=False):
    """sentences is an ordered sequence of (recipe_id, sentence_id, raw_text)."""
    pieces = [encoder.content(text)[1] for _, _, text in sentences]
    if mark:
        mark("tokenization")
    if router is not None:
        examples = [
            {"recipe_id": r, "sentence_id": s,
             "windows": [pack_window(w, encoder.cls, encoder.sep) for w in windows]}
            for (r, s, _), windows in zip(sentences, pieces, strict=True)]
        batch = collate(examples, encoder.pad)
        if mark:
            mark("tensor_transfer")
        logits = router(batch)
        if mark:
            mark("router")
        flags = choose(logits.sigmoid(), threshold).cpu().tolist()
        selected = [[j for j, yes in enumerate(row) if yes] for row in flags]
    elif cfg["experiment"].removesuffix("-smoke") == "E1":
        selected = [[None] for _ in sentences]
    else:
        selected = [sorted(fixed) if fixed is not None else list(range(len(TYPE_NAMES))) for _ in sentences]

    if mark:
        mark("selection")
    rows = []
    for (recipe, sid, _), windows, types in zip(sentences, pieces, selected, strict=True):
        for i, window in enumerate(windows):
            for j in types:
                prompt = encoder.prompts[j] if j is not None else None
                row = pack_window(window, encoder.cls, encoder.sep, prompt)
                row.update(recipe_id=recipe, sentence_id=sid, window_id=i)
                if j is not None:
                    row["type_id"] = j
                rows.append(row)
    counters = {"pairs": len(rows), "selected": sum(len(s) for s in selected if s != [None]),
                "forwards": 0, "router_forwards": int(router is not None),
                "input_tokens": sum(len(row["input_ids"]) for row in rows), "padded_tokens": 0}

    if mark:
        mark("ka_construction")

    def batches():
        prepare = inference_batch if fast else collate
        for i in range(0, len(rows), max_pairs):
            batch = prepare(rows[i:i + max_pairs], encoder.pad)
            counters["forwards"] += 1
            counters["padded_tokens"] += batch["input_ids"].numel()
            yield batch

    output = predict_batches(model, batches(), cfg, mark)
    for pred, types in zip(output, selected, strict=True):
        if types != [None]:
            pred["selected_type_ids"] = types
    if mark:
        mark("decode_merge")
    return output, counters


def passage(model, encoder, cfg, text, **options):
    from src.inference.demonstration import demonstrate
    result = demonstrate(model, encoder, cfg, text, **options)
    return {"text": text, "entities": [e for s in result["sentences"] for e in s["entities"]]}
