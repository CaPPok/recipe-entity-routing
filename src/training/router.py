"""Train selectors on presence labels only. No extractor or test split is loaded."""
import math
import time
from itertools import islice
from pathlib import Path

import torch

from src.data.io import ROOT, TYPE_NAMES, config, file_hash, read_json, value_hash, write_csv, write_json
from src.data.release import make_loader
from src.models.router import TypeRouter, objective
from src.training.runtime import load_checkpoint, load_data, save_checkpoint, setup, start_run
from src.training.trainer import optimizer_for


def train_priors(release):
    priors = read_json(ROOT / "outputs/eda/train/train_priors.json")
    rows = release.read("train")
    if any(not all(row["presence_mask"]) for row in rows):
        raise ValueError("B0 priors require complete training labels")
    positive = [sum(row["presence"][j] for row in rows) for j in range(len(TYPE_NAMES))]
    rank = sorted(range(len(positive)), key=lambda i: (-positive[i], i))
    weights = [max(1, min(20, (len(rows) - p) / p)) if p else None for p in positive]
    if (priors["positive_sentence_counts"] != positive or priors["total_known_sentences"] != len(rows)
            or priors["frequency_rank_type_ids"] != rank or priors["positive_weight_clipped_1_20"] != weights
            or None in weights):
        raise ValueError("Unverified training priors or zero-support type")
    return rank, weights


def validation_logits(model, batches):
    model.eval()
    with torch.no_grad():
        return torch.cat([model(batch) for batch in batches])


def train_routers(cfg, base, smoke=False):
    release, bins = load_data(base)
    _, weights = train_priors(release)
    device = base["device"]
    val = list(make_loader(release, "val", "router", batch_size=cfg["batch_size"]))
    targets = torch.cat([b["targets"] for b in val]).to(device)
    known = torch.cat([b["known_mask"] for b in val]).to(device)
    runs = {}
    for name, variant in cfg["variants"].items():
        if smoke and name != "E5":
            continue
        params = {**base, **cfg, "experiment": name + ("-smoke" if smoke else ""),
                  "smoke": smoke, "epochs": 1 if smoke else cfg["epochs"], "precision": "fp32",
                  "vocab_size": 30522, "pad_id": release.meta["pad"],
                  "weights": weights if variant["weighted"] else [1] * len(weights),
                  "lambda": cfg["cost"] if variant["penalize"] else 0.0}
        setup(params)
        model = TypeRouter(params, params["vocab_size"], params["pad_id"]).to(device)
        loader = make_loader(release, "train", "router", cfg["batch_size"], cfg["seed"])
        if smoke:
            loader = list(islice(loader, 128 // cfg["batch_size"]))
        opt, sched = optimizer_for(model, cfg, len(loader) * params["epochs"])
        run = start_run(params, release, bins, {"initialization": "random", "architecture": "BiGRU"})
        runs[name] = run
        pos = torch.tensor(params["weights"], dtype=torch.float32, device=device)
        history, best, best_epoch = [], float("inf"), 0
        for epoch in range(1, params["epochs"] + 1):
            model.train()
            if device == "cuda":
                torch.cuda.reset_peak_memory_stats()
            start = time.perf_counter()
            total, seen, steps = 0.0, 0, 0
            for batch in loader:
                if not batch["known_mask"].any():
                    continue
                opt.zero_grad(set_to_none=True)
                loss = objective(model(batch), batch["targets"].to(device), batch["known_mask"].to(device),
                                 pos, params["lambda"])
                loss.backward()
                norm = torch.nn.utils.clip_grad_norm_(model.parameters(), cfg["clip"], error_if_nonfinite=True)
                if not steps:
                    first_grad = norm.item()
                    if not first_grad or not model.gru.weight_ih_l0.grad.any() or not model.head[-1].weight.grad.any():
                        raise RuntimeError("Missing router gradients")
                opt.step()
                sched.step()
                total += loss.item() * len(batch["sentence_id"])
                seen += len(batch["sentence_id"])
                steps += 1
            train_time = time.perf_counter() - start
            logits = validation_logits(model, val)
            val_loss = objective(logits, targets, known, pos, params["lambda"]).item()
            if not seen or not math.isfinite(total + val_loss):
                raise RuntimeError("Invalid router epoch")
            history.append({"epoch": epoch, "train_loss": total / seen, "val_loss": val_loss,
                            "train_seconds": train_time, "steps": steps, "examples": seen,
                            "first_grad_norm": first_grad,
                            "peak_bytes": torch.cuda.max_memory_allocated() if device == "cuda" else None})
            write_csv(run / "training_history.csv", list(history[0]), history)
            if val_loss < best:
                best, best_epoch = val_loss, epoch
                save_checkpoint(run, "best_model.pt", {"epoch": epoch, "model": model.state_dict()})
                best_logits = logits.cpu()
            if epoch - best_epoch >= cfg["patience"]:
                break
        model.load_state_dict(load_checkpoint(run, "best_model.pt")["model"])
        restored = validation_logits(model, val).cpu()
        torch.testing.assert_close(restored, best_logits, rtol=1e-5, atol=1e-6)
        summary = {"experiment": params["experiment"], "run_id": run.name, "seed": cfg["seed"], "best_epoch": best_epoch,
                   "val_objective": best, "epochs": len(history), "parameters": sum(p.numel() for p in model.parameters()),
                   "optimizer_steps": sum(h["steps"] for h in history), "validation_logits_sha256": value_hash(restored.tolist()),
                   "checkpoint_replay": "passed", "test_access": "locked"}
        write_json(run / "completed.json", summary)
        print(summary, flush=True)
        del model, opt, sched
    return runs


def load_router(run, release, seed):
    run = Path(run)
    params = config(run / "config.yaml")
    summary = read_json(run / "completed.json")
    meta = read_json(run / "provenance.json")
    if (params["smoke"] or params["seed"] != seed or params["release_id"] != release.meta["release_id"]
            or params["experiment"] not in ("E4", "E5", "E6a", "E6b")
            or summary["checkpoint_replay"] != "passed"
            or meta["manifest_sha256"] != file_hash(release.path)
            or meta["split_sha256"] != release.meta["split_sha256"] or summary["run_id"] != run.name
            or summary["experiment"] != params["experiment"]):
        raise ValueError("Selector run, seed or release mismatch")
    model = TypeRouter(params, params["vocab_size"], params["pad_id"])
    model.load_state_dict(load_checkpoint(run, "best_model.pt")["model"])
    return model.to(params["device"]).eval()
