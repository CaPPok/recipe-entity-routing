"""Supplementary fixed-threshold ablation with interleaved validation timings."""
from src.data.encode import Encoder
from src.data.io import ROOT, TYPE_NAMES, config, read_json, value_hash, write_csv, write_json, write_jsonl
from src.evaluation.benchmark import benchmark, summarize
from src.evaluation.comparison import live_predictions, validation_data
from src.evaluation.diagnostics import diagnostics
from src.evaluation.selection import feasible, quality
from src.training.router import load_router
from src.training.runtime import restore_best, start_run


def paired(comparison, threshold):
    record = read_json(comparison / "completed.json")
    plan = config(comparison / "config.yaml")
    if record["split"] != "val" or record["run_id"] != comparison.name or threshold not in plan["thresholds"]:
        raise ValueError("Expected a completed validation comparison and one of its thresholds")
    sources = read_json(comparison / "provenance.json")["model"]

    def checkpoint(name):
        kind = {"E1": "baselines", "E2": "baselines", "E4": "proposed", "E5": "proposed",
                "E6a": "ablations", "E6b": "ablations"}[name]
        path = ROOT / "outputs/experiments" / kind / sources[name]["run_id"]
        if read_json(path / "best_model.pt.json")["sha256"] != sources[name]["sha256"]:
            raise ValueError(f"Different checkpoint for {name}")
        return path

    model, cfg, release, bins = restore_best(checkpoint("E2"))
    model.eval().requires_grad_(False)
    timing = plan["benchmark"]
    run = start_run(dict(plan, mode="paired", parent=comparison.name, threshold=threshold), release, bins, sources)
    texts, gold, lengths = validation_data(release)
    encoder = Encoder(config(ROOT / "configs/data.yaml"))
    metrics, predictions = {}, {}
    options = {"E2": {}}
    for name in ("E2", *plan["variants"]):
        if name != "E2":
            router = load_router(checkpoint(name), release, cfg["seed"]).requires_grad_(False)
            options[name] = {"router": router, "threshold": threshold}
        rows = live_predictions(model, encoder, cfg, texts, options[name],
                                cfg["eval_batch_size"] // len(TYPE_NAMES), timing["max_pairs"])
        if name == "E2" and value_hash(rows) != record["prediction_sha256"]["E2"]:
            raise ValueError("E2 prediction drift")
        predictions[name] = rows
        metrics[name] = quality(gold, rows, bins, lengths)
        write_jsonl(run / f"predictions_{name}_val.jsonl", rows)
    write_json(run / "metrics_val.json", metrics)
    write_json(run / "diagnostics.json", diagnostics(gold, predictions, cfg["seed"]))
    # All routers stay resident to avoid transfer effects. No per-model memory claim here.
    names = ["E2", "E5", "E6b"]
    single = dict(timing, warmup=0, timed_batches=1)
    times, results = [], []
    for size in timing["batches"]:
        for rep in range(timing["repetitions"]):
            for i in range(-timing["warmup"], timing["timed_batches"]):
                offset = (rep * timing["timed_batches"] + i) * size
                shift = (i + rep) % len(names)
                for order, name in enumerate(names[shift:] + names[:shift]):
                    raw, _ = benchmark(model, encoder, cfg, texts, options[name], single, size, offset)
                    if i >= 0:
                        times.append(dict(experiment=name, batch_size=size, repetition=rep + 1,
                                          position=order, **raw[0]))
            write_csv(run / "timings.csv", list(times[0]), times)
            print(f"Interleaved batch {size}, round {rep+1} complete", flush=True)
        for name in names:
            raw = [r for r in times if r["experiment"] == name and r["batch_size"] == size]
            stats = summarize(raw, None, size, len(texts))
            if name == "E2":
                ref_ms = stats["median_ms"]
            m = metrics[name]
            results.append(dict(experiment=name, threshold=None if name == "E2" else threshold,
                                f1=m["micro"]["f1"], macro_f1=m["macro_f1"],
                                presence_recall=m["routing"]["micro_recall"],
                                queries=m["routing"]["selected_per_sentence"],
                                quality_pass=feasible(m, metrics["E2"], plan),
                                saving_vs_E2=1 - stats["median_ms"] / ref_ms, **stats))
    write_csv(run / "summary.csv", list(results[0]), results)
    write_json(run / "completed.json", {"run_id": run.name, "parent": comparison.name, "split": "val",
                                        "test_access": "locked", "mode": "paired", "threshold": threshold,
                                        "timed_batches": len(times), "seed": cfg["seed"]})
    return run
