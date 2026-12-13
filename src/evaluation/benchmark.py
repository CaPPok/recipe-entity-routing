"""Measure live raw-text inference, including selection, transfer and decoding."""
import time

import numpy as np
import torch

from src.inference.selective import extract


def benchmark(model, encoder, cfg, texts, options, plan, size, offset=0):
    device = cfg["device"]
    cuda = device == "cuda"

    def sync():
        if cuda:
            torch.cuda.synchronize()

    def one_batch(i):
        start = (offset + i * size) % len(texts)
        batch = [texts[(start + j) % len(texts)] for j in range(size)]
        sync()
        begin = time.perf_counter_ns()
        _, counters = extract(model, encoder, cfg, batch, max_pairs=plan["max_pairs"], **options)
        sync()
        return {"start": start, "ms": (time.perf_counter_ns() - begin) / 1e6, **counters}

    model.eval()
    for i in range(-plan["warmup"], 0):
        one_batch(i)
    if cuda:
        torch.cuda.reset_peak_memory_stats()
    raw = [one_batch(i) for i in range(plan["timed_batches"])]
    return raw, torch.cuda.max_memory_allocated() if cuda else None


def summarize(raw, peak, size, n):
    ms = [b["ms"] for b in raw]
    seen = {(b["start"] + j) % n for b in raw for j in range(size)}
    return {"batch_size": size, "batches": len(ms), "unique_sentences": len(seen),
            "median_ms": float(np.median(ms)), "p95_ms": float(np.percentile(ms, 95)),
            "sentences_per_second": 1000 * size * len(ms) / sum(ms),
            "peak_bytes": peak, "pairs_per_sentence": sum(b["pairs"] for b in raw) / (size * len(ms)),
            "mean_tokens_per_pair": sum(b["input_tokens"] for b in raw) / sum(b["pairs"] for b in raw),
            "padding_fraction": 1 - sum(b["input_tokens"] for b in raw) / sum(b["padded_tokens"] for b in raw),
            "encoder_forwards_per_batch": sum(b["forwards"] for b in raw) / len(ms),
            "router_forwards_per_batch": sum(b["router_forwards"] for b in raw) / len(ms)}
