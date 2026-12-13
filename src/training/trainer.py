"""Train joint or type-specific BIO, select on validation and verify the saved model."""
import math
import random
import time
from itertools import islice

import numpy as np
import torch
from torch.nn import functional as F
from torch.optim import AdamW
from torch.optim.lr_scheduler import LambdaLR

from src.data.io import IGNORE, config, read_json, value_hash, write_csv, write_json, write_jsonl
from src.data.release import make_loader
from src.evaluation.validation import validate
from src.inference.joint import model_inputs
from src.models.joint import build_model, view_for
from src.training.runtime import (load_checkpoint, load_data, restore_best, save_checkpoint,
                                  setup, source_hashes, start_run, verify_run)


def optimizer_for(model, cfg, steps):
    groups = [{"params": [p for p in model.parameters() if (p.ndim > 1) == decay],
               "weight_decay": cfg["weight_decay"] if decay else 0.0} for decay in (True, False)]
    optimizer = AdamW(groups, lr=cfg["lr"])
    warmup = math.ceil(cfg["warmup"] * steps)

    def factor(step):
        if step < warmup:
            return (step + 1) / warmup
        return max(0, steps - step) / max(1, steps - warmup)

    return optimizer, LambdaLR(optimizer, factor)


def train_epoch(model, loader, optimizer, scheduler, cfg):
    model.train()
    device = cfg["device"]
    stream = iter(loader)
    total_loss = torch.zeros((), device=device)
    examples = supervised = updates = 0
    first_grad = None
    while group := list(islice(stream, cfg["accumulation"])):
        examples += sum(len(b["sentence_id"]) for b in group)
        count = sum((b["labels"] != IGNORE).sum().item() for b in group)
        if not count:
            continue
        optimizer.zero_grad(set_to_none=True)
        for batch in group:
            labels = batch["labels"].to(device)
            with torch.autocast(device, dtype=torch.bfloat16, enabled=cfg["precision"] == "bf16"):
                logits = model(**model_inputs(batch, device)).logits
                loss = F.cross_entropy(logits.flatten(0, 1), labels.flatten(),
                                       ignore_index=IGNORE, reduction="sum")
            # Weight by supervised tokens, including the last incomplete accumulation.
            (loss / count).backward()
            total_loss += loss.detach()
        norm = torch.nn.utils.clip_grad_norm_(model.parameters(), cfg["clip"], error_if_nonfinite=True)
        if first_grad is None:
            first_grad = norm.item()
            if first_grad <= 0 or not model.bert.embeddings.word_embeddings.weight.grad.any() or not model.classifier.weight.grad.any():
                raise RuntimeError("Expected nonzero encoder and classifier gradients")
        optimizer.step()
        scheduler.step()
        updates += 1
        supervised += count
    if not updates or not math.isfinite(total_loss.item()):
        raise RuntimeError("No valid optimizer updates")
    return {"loss": total_loss.item() / supervised, "examples": examples,
            "supervised_tokens": supervised, "steps": updates, "first_grad_norm": first_grad}


def replay(run):
    model, cfg, release, bins = restore_best(run)
    metrics, rows = validate(model, cfg, release, bins)
    expected = read_json(run / "metrics_val.json")
    if metrics != expected["metrics"] or value_hash(rows) != expected["prediction_sha256"]:
        raise RuntimeError("Checkpoint replay differs from saved validation predictions")
    return metrics


def train(config_path, seed=None, smoke=False, resume=None):
    cfg = config(config_path)
    if seed is not None:
        cfg["seed"] = seed
    cfg["smoke"] = smoke
    if smoke:
        cfg.update(epochs=1, experiment=cfg["experiment"] + "-smoke")
    if resume:
        cfg = config(resume / "config.yaml")
        if (resume / "completed.json").exists():
            raise ValueError("Completed run is immutable")
    setup(cfg)
    release, bins = load_data(cfg)
    if resume:
        meta = verify_run(resume, cfg, release, bins)
        if meta["code"] != source_hashes():
            raise ValueError("Code changed since checkpoint")
    model, init = build_model(cfg)
    model.to(cfg["device"])
    run = resume or start_run(cfg, release, bins, init)
    if resume and meta["model"] != init:
        raise ValueError("Base weights changed")
    loader = make_loader(release, "train", view_for(cfg), cfg["batch_size"], cfg["seed"])
    if cfg["smoke"]:
        rng = random.Random(cfg["seed"])
        loader.dataset.index = rng.sample(loader.dataset.index, min(128, len(loader.dataset.index)))
    steps = math.ceil(len(loader) / cfg["accumulation"]) * cfg["epochs"]
    optimizer, scheduler = optimizer_for(model, cfg, steps)
    history = []
    best, best_epoch = -1, 0
    if resume:
        state = load_checkpoint(run, "last.pt")
        model.load_state_dict(state["model"])
        optimizer.load_state_dict(state["optimizer"])
        scheduler.load_state_dict(state["scheduler"])
        history, best, best_epoch = state["history"], state["best"], state["best_epoch"]
        random.setstate(state["python_rng"])
        np_state = state["numpy_rng"]
        np.random.set_state((np_state[0], np.array(np_state[1], dtype="uint32"), *np_state[2:]))
        torch.set_rng_state(state["rng"])
        loader.generator.set_state(state["loader_rng"])
        if cfg["device"] == "cuda":
            torch.cuda.set_rng_state_all(state["cuda_rng"])
        del state

    for epoch in range(len(history) + 1, cfg["epochs"] + 1):
        if epoch - 1 - best_epoch >= cfg["patience"]:
            break
        if cfg["device"] == "cuda":
            torch.cuda.reset_peak_memory_stats()
        t0 = time.perf_counter()
        stats = train_epoch(model, loader, optimizer, scheduler, cfg)
        t1 = time.perf_counter()
        metrics, predictions = validate(model, cfg, release, bins)
        micro = metrics["micro"]
        history.append({"epoch": epoch, **stats, "val_precision": micro["precision"],
                        "val_recall": micro["recall"], "val_f1": micro["f1"],
                        "val_macro_f1": metrics["macro_f1"], "train_seconds": t1 - t0,
                        "val_seconds": time.perf_counter() - t1,
                        "peak_bytes": torch.cuda.max_memory_allocated() if cfg["device"] == "cuda" else None})
        print(history[-1], flush=True)
        write_csv(run / "training_history.csv", list(history[-1]), history)
        if micro["f1"] > best:
            best, best_epoch = micro["f1"], epoch
            save_checkpoint(run, "best_model.pt", {"epoch": epoch, "model": model.state_dict(),
                                                    "architecture": model.config.to_dict()})
            write_json(run / "metrics_val.json", {"epoch": epoch, "run_id": run.name, "metrics": metrics,
                                                  "prediction_sha256": value_hash(predictions)})
            write_jsonl(run / "predictions_val.jsonl", (dict(row, run_id=run.name) for row in predictions))
        if not cfg["smoke"]:
            ns = np.random.get_state()
            save_checkpoint(run, "last.pt", {
                "epoch": epoch, "model": model.state_dict(), "optimizer": optimizer.state_dict(),
                "scheduler": scheduler.state_dict(), "history": history, "best": best, "best_epoch": best_epoch,
                "python_rng": random.getstate(), "numpy_rng": (ns[0], ns[1].tolist(), *ns[2:]),
                "rng": torch.get_rng_state(), "loader_rng": loader.generator.get_state(),
                "cuda_rng": torch.cuda.get_rng_state_all() if cfg["device"] == "cuda" else None})
    params = sum(p.numel() for p in model.parameters())
    del model, optimizer, scheduler
    verified = replay(run)
    summary = {"run_id": run.name, "experiment": cfg["experiment"], "seed": cfg["seed"],
               "best_epoch": best_epoch, "val": verified["micro"], "val_macro_f1": verified["macro_f1"],
               "parameters": params, "epochs": len(history), "optimizer_steps": sum(h["steps"] for h in history),
               "checkpoint_replay": "identical", "test_access": "locked"}
    write_json(run / "completed.json", summary)
    print(summary, flush=True)
    return run
