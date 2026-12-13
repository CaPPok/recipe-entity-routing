"""Shared model inputs and prediction paths. Only the scorer receives gold."""
import torch

from src.inference.decode import SpanCollector


def model_inputs(batch, device):
    return {k: batch[k].to(device) for k in ("input_ids", "attention_mask", "token_type_ids")}


@torch.inference_mode()
def predict_batches(model, batches, cfg, mark=None):
    if model.training:
        model.eval()
    collector = SpanCollector()
    device = cfg["device"]
    with torch.autocast(device, dtype=torch.bfloat16, enabled=cfg["precision"] == "bf16"):
        for batch in batches:
            inputs = model_inputs(batch, device)
            if mark:
                mark("tensor_transfer")
            logits = model(**inputs).logits
            if mark:
                mark("bert")
            if not torch.isfinite(logits).all():
                raise FloatingPointError("Non-finite evaluation logits")
            tags = logits.argmax(-1).cpu()
            if mark:
                mark("tensor_transfer")
            collector.add(batch, tags)
            if mark:
                mark("decode_merge")
    result = collector.finish()
    if mark:
        mark("decode_merge")
    return result
