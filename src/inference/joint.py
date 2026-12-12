"""Shared model inputs and prediction paths. Only the scorer receives gold."""
import torch

from src.data.parse import sentence_ranges
from src.data.release import collate
from src.inference.decode import SpanCollector


def model_inputs(batch, device):
    return {k: batch[k].to(device) for k in ("input_ids", "attention_mask", "token_type_ids")}


@torch.inference_mode()
def predict_batches(model, batches, cfg):
    model.eval()
    collector = SpanCollector()
    device = cfg["device"]
    with torch.autocast(device, dtype=torch.bfloat16, enabled=cfg["precision"] == "bf16"):
        for batch in batches:
            logits = model(**model_inputs(batch, device)).logits
            if not torch.isfinite(logits).all():
                raise FloatingPointError("Non-finite evaluation logits")
            collector.add(batch, logits.argmax(-1).cpu())
    return collector.finish()


def predict_text(model, encoder, text, cfg):
    rows = []
    for start, end in sentence_ranges(text):
        for i, window in enumerate(encoder.inference_windows(text[start:end])):
            rows.append(dict(window, window_id=i, recipe_id="input", sentence_id=str(start)))
    size = cfg["eval_batch_size"]
    batches = (collate(rows[i:i+size], encoder.pad) for i in range(0, len(rows), size))
    entities = []
    for sentence in predict_batches(model, batches, cfg):
        for entity in sentence["entities"]:
            a, b = entity["segments"][0]
            start = int(sentence["sentence_id"]) + a
            end = int(sentence["sentence_id"]) + b
            entities.append({"type": entity["type"], "start": start, "end": end, "text": text[start:end]})
    return {"text": text, "entities": entities}
