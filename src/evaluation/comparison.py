"""Validation-only operating point search and independent repeated timings."""
from src.data.encode import Encoder
from src.data.io import (ROOT, TYPE_NAMES, config, read_json, value_hash, write_csv,
                         write_json, write_jsonl)
from src.data.release import make_loader
from src.evaluation.benchmark import benchmark, summarize
from src.evaluation.diagnostics import diagnostics, matched_controls
from src.evaluation.selection import feasible, quality, sweep
from src.inference.selective import extract
from src.training.router import load_router, train_priors, validation_logits
from src.training.runtime import restore_best, start_run


def baselines(runs, plan):
    models, configs = {}, {}
    for name in ("E1", "E2"):
        path = runs[name]
        model, cfg, release, bins = restore_best(path)
        summary = read_json(path / "completed.json")
        init = read_json(path / "provenance.json")["model"]
        if (cfg["smoke"] or cfg["experiment"] != name or cfg["seed"] != plan["seed"]
                or summary["checkpoint_replay"] != "identical" or summary["run_id"] != path.name
                or init["initialization"] != "pretrained"
                or init["sha256"]["model.safetensors"] != cfg["weights_sha256"]):
            raise ValueError(f"Invalid baseline {name}")
        models[name] = model.cpu().eval().requires_grad_(False)
        configs[name] = cfg
    for key in ("release_id", "revision", "backbone", "weights_sha256", "precision", "device"):
        if configs["E1"][key] != configs["E2"][key]:
            raise ValueError(f"Baseline mismatch on {key}")
    return models, configs, release, bins


def selectors(runs, plan, release):
    rank, weights = train_priors(release)
    routers, probabilities = {}, {}
    batches = list(make_loader(release, "val", "router", plan["batch_size"]))
    for name, flags in plan["variants"].items():
        path = runs[name]
        cfg = config(path / "config.yaml")
        if (any(cfg[k] != v for k, v in plan.items())
                or cfg["weights"] != (weights if flags["weighted"] else [1] * len(weights))
                or cfg["lambda"] != (plan["cost"] if flags["penalize"] else 0.0)):
            raise ValueError(f"Router plan mismatch for {name}")
        model = load_router(path, release, plan["seed"]).requires_grad_(False)
        logits = validation_logits(model, batches)
        if value_hash(logits.tolist()) != read_json(path / "completed.json")["validation_logits_sha256"]:
            raise ValueError(f"Router replay mismatch for {name}")
        probabilities[name] = logits.sigmoid().cpu()
        routers[name] = model.cpu()
    return rank, routers, probabilities


def validation_data(release):
    rows = release.read("val")
    gold = release.read("val", "gold")
    lengths = {(r["recipe_id"], r["sentence_id"]): sum(sum(w["owned"]) for w in r["windows"])
               for r in rows}
    # Raw strings are stored in the validation sidecar. Pass only IDs and text to inference.
    texts = [(r["recipe_id"], r["sentence_id"], r["text"]) for r in gold]
    if list(lengths) != [(r, s) for r, s, _ in texts]:
        raise ValueError("Validation input and gold order differ")
    return texts, gold, lengths


def live_predictions(model, encoder, cfg, texts, options, size, cap):
    rows = []
    for i in range(0, len(texts), size):
        batch, _ = extract(model, encoder, cfg, texts[i:i + size], max_pairs=cap, **options)
        rows.extend(batch)
    return rows


def choose_point(candidates, target_ms):
    passing = [p for p in candidates if p["live_pass"]]
    if not passing:
        raise RuntimeError("Even all-type selection failed the quality guard")
    fast = [p for p in passing if p["median_ms"] <= target_ms]
    if fast:
        return min(fast, key=lambda p: (p["median_ms"], -p["live_f1"], p["live_queries"]))
    return min(passing, key=lambda p: (-p["live_f1"], p["median_ms"], p["live_queries"]))


def compare(runs, plan):
    models, configs, release, bins = baselines(runs, plan)
    cfg = configs["E2"]
    device, timing = cfg["device"], plan["benchmark"]
    rank, routers, probabilities = selectors(runs, plan, release)
    sources = {name: {"run_id": path.name, **read_json(path / "best_model.pt.json")}
               for name, path in runs.items()}
    shared = {k: cfg[k] for k in ("device", "precision", "release_id", "backbone", "revision", "weights_sha256")}
    run = start_run({**shared, **plan, "experiment": "comparison", "smoke": False}, release, bins, sources)
    texts, gold, lengths = validation_data(release)
    encoder = Encoder(config(ROOT / "configs/data.yaml"))
    cap = timing["max_pairs"]
    metrics, predictions, selected = {}, {}, {}
    ka_size = cfg["eval_batch_size"] // len(TYPE_NAMES)
    for name, model in models.items():
        size = configs[name]["eval_batch_size"] if name == "E1" else ka_size
        rows = live_predictions(model.to(device), encoder, configs[name], texts, {}, size, cap)
        standard = [{k: v for k, v in r.items() if k != "selected_type_ids"} for r in rows]
        expected = read_json(runs[name] / "metrics_val.json")
        if value_hash(standard) != expected["prediction_sha256"]:
            raise ValueError(f"Raw text replay differs from {name} checkpoint validation")
        metrics[name] = quality(gold, rows, bins, lengths)
        predictions[name] = rows
        model.cpu()
        print(name, "raw-text replay passed", metrics[name]["micro"], flush=True)

    def options(name, value):
        if name == "E3":
            return {"fixed": rank[:value]}
        if name in routers:
            return {"router": routers[name].to(device), "threshold": value}
        return {}

    grid = sweep(predictions["E2"], gold, bins, lengths, plan, rank, probabilities)
    write_csv(run / "threshold_sweep.csv", list(grid[0]), grid)
    reference = metrics["E2"]
    ka = models["E2"].to(device)
    search_times = []

    def measure(name, value, opts):
        raw, peak = benchmark(ka, encoder, cfg, texts, opts, timing, 1)
        search_times.extend(dict(experiment=name, value=value, **row) for row in raw)
        return summarize(raw, peak, 1, len(texts))["median_ms"]

    ref_ms = measure("E2", None, {})
    target_ms = ref_ms * (1 - plan["target_latency_reduction"])
    live = []
    for name in ("E3", *routers):
        candidates = {}
        for point in grid:
            if point["experiment"] != name or not point["quality_pass"]:
                continue
            value = point["value"]
            opts = options(name, value)
            rows = live_predictions(ka, encoder, cfg, texts, opts, ka_size, cap)
            if (value == 0 or (name == "E3" and value == len(TYPE_NAMES))) and rows != predictions["E2"]:
                raise ValueError(f"{name} all-types execution changed predictions")
            result = quality(gold, rows, bins, lengths)
            ok = feasible(result, reference, plan)
            candidates[value] = (result, rows)
            live.append(dict(point, live_f1=result["micro"]["f1"], live_pass=ok,
                             live_queries=result["routing"]["selected_per_sentence"],
                             live_presence_recall=result["routing"]["micro_recall"],
                             live_rare_recall=result["rare_entities"]["recall"],
                             median_ms=measure(name, value, opts) if ok else None))
        if name in routers:
            routers[name].cpu()
        chosen = choose_point([p for p in live if p["experiment"] == name], target_ms)
        selected[name] = dict(chosen, screening_speed_pass=chosen["median_ms"] <= target_ms)
        metrics[name], predictions[name] = candidates[chosen["value"]]
        print(name, selected[name], flush=True)
        write_csv(run / "live_validation.csv", list(live[0]), live)
        write_csv(run / "selection_times.csv", list(search_times[0]), search_times)
    ka.cpu()
    write_json(run / "selection.json", {"E2_median_ms": ref_ms, "target_ms": target_ms,
                                        "points": selected, "rank": rank})
    write_json(run / "metrics_val.json", metrics)
    controls = matched_controls(grid, plan["min_presence_recall"])
    write_csv(run / "matched_controls.csv", list(controls[0]), controls)
    write_json(run / "diagnostics.json", diagnostics(gold, predictions, plan["seed"]))
    for name, rows in predictions.items():
        write_jsonl(run / f"predictions_{name}_val.jsonl", rows)

    raw_times, peaks = [], {}
    for rep in range(timing["repetitions"]):
        for batch in timing["batches"]:
            order = list(metrics) if rep % 2 == 0 else list(reversed(metrics))
            for name in order:
                base = "E1" if name == "E1" else "E2"
                model = models[base].to(device)
                opts = options(name, selected.get(name, {}).get("value"))
                raw, peak = benchmark(model, encoder, configs[base], texts, opts, timing, batch,
                                      offset=rep * batch * timing["timed_batches"])
                raw_times.extend(dict(experiment=name, batch_size=batch, repetition=rep + 1, **r) for r in raw)
                if peak is not None:
                    peaks[name, batch] = max(peaks.get((name, batch), 0), peak)
                model.cpu()
                if name in routers:
                    routers[name].cpu()
            write_csv(run / "timings.csv", list(raw_times[0]), raw_times)
            print(f"Timing round {rep+1}, batch {batch} complete", flush=True)
    results = []
    for batch in timing["batches"]:
        for name, m in metrics.items():
            raw = [r for r in raw_times if r["experiment"] == name and r["batch_size"] == batch]
            results.append({"experiment": name, "value": selected.get(name, {}).get("value"),
                            **m["micro"], "macro_f1": m["macro_f1"], "rare_recall": m["rare_entities"]["recall"],
                            "presence_recall": m.get("routing", {}).get("micro_recall"),
                            "queries": m.get("routing", {}).get("selected_per_sentence"),
                            **summarize(raw, peaks.get((name, batch)), batch, len(texts))})
    for row in results:
        for base in ("E1", "E2"):
            ref = next(r for r in results if r["experiment"] == base and r["batch_size"] == row["batch_size"])
            row[f"saving_vs_{base}"] = 1 - row["median_ms"] / ref["median_ms"]
            row[f"f1_delta_vs_{base}"] = row["f1"] - ref["f1"]
    write_csv(run / "summary.csv", list(results[0]), results)
    primary = next(r for r in results if r["experiment"] == "E5" and r["batch_size"] == 1)
    summary = {"run_id": run.name, "test_access": "locked", "split": "val", "seed": plan["seed"],
               "prediction_sha256": {k: value_hash(v) for k, v in predictions.items()},
               "grid_points": len(grid), "live_points": len(live), "timed_batches": len(raw_times),
               "E5_quality_pass": feasible(metrics["E5"], reference, plan),
               "E5_speed_pass": primary["saving_vs_E2"] >= plan["target_latency_reduction"]}
    write_json(run / "completed.json", summary)
    print(summary, flush=True)
    return run
