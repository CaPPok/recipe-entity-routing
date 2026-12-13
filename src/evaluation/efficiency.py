"""Supplementary validation timings. Instrumentation is off for wall-clock runs."""
import time
from collections import Counter

import numpy as np
import torch

from src.data.encode import Encoder
from src.data.io import ROOT, config, read_json, value_hash, write_json
from src.evaluation.benchmark import benchmark, summarize
from src.evaluation.comparison import baselines, live_predictions, selectors, validation_data
from src.evaluation.study import resolve, routing_plan, table
from src.inference.selective import extract
from src.training.runtime import start_run


class Stages:
    """Synchronize at each boundary only in the diagnostic pass."""
    def __init__(self, device, labels):
        self.cuda = device == "cuda"
        self.ms = Counter(dict.fromkeys(labels, 0.0))
        self.start = self.now()

    def now(self):
        if self.cuda:
            torch.cuda.synchronize()
        return time.perf_counter_ns()

    def __call__(self, label):
        end = self.now()
        self.ms[label] += (end - self.start) / 1e6
        self.start = end


def profile(model, enc, cfg, texts, opts, plan, name, size, fast):
    rows = []
    for i in range(-plan["profile_warmup"], plan["profile_batches"]):
        batch = [texts[(size * i + j) % len(texts)] for j in range(size)]
        mark = Stages(cfg["device"], plan["profile_stages"])
        _, count = extract(model, enc, cfg, batch, **opts, fast=fast, mark=mark, max_pairs=plan["max_pairs"])
        if i >= 0:
            rows.append(dict(experiment=name, batch_size=size, fast=fast, iteration=i,
                             total_ms=sum(mark.ms.values()), **mark.ms, **count))
    return rows


def workload(raw, peak, size, n, name, model, router):
    total = Counter()
    for r in raw:
        total.update(r)
    params = lambda net: sum(p.numel() for p in net.parameters()) if net is not None else 0
    return dict(experiment=name, status="ok", **summarize(raw, peak, size, n),
                selected_types=total["selected"] / (size * len(raw)) if name != "E1" else None,
                type_queries=total["selected"] if name != "E1" else 0,
                pairs=total["pairs"], encoder_calls=total["forwards"], router_calls=total["router_forwards"],
                unpadded_tokens=total["input_tokens"], padded_tokens=total["padded_tokens"],
                router_parameters=params(router), parameters=params(model) + params(router))


def run_efficiency(study):
    paths = resolve(study, 42)
    plan = routing_plan(42)
    models, configs, release, bins = baselines(paths, plan)
    _, routers, _ = selectors(paths, plan, release)
    texts, _, _ = validation_data(release)
    enc = Encoder(config(ROOT / "configs/data.yaml"))
    timing = study["benchmark"]
    device = configs["E2"]["device"]
    tau = study["supplementary"]["threshold"]
    run = start_run(dict(timing, experiment="efficiency", seed=42, smoke=False, device=device,
                         precision=configs["E2"]["precision"], threshold=tau, split="val"),
                    release, bins, read_json(ROOT / study["primary"] / "provenance.json")["model"])
    raw, results, stages, errors, replay = [], [], [], [], {}
    methods = ["E1", "E2", "E5", "E6b"]
    for name in methods:
        base = "E1" if name == "E1" else "E2"
        cfg = configs[base]
        model = models[base].to(device)
        router = routers.get(name)
        opts = {"router": router.to(device), "threshold": tau} if router else {}
        # Validate the shared tensor packing change against every original sentence.
        size = 16 if name == "E1" else 8
        live = live_predictions(model, enc, cfg, texts, dict(opts, fast=True), size, 80)
        if name in ("E1", "E2"):
            expected = read_json(ROOT / study["primary"] / "completed.json")["prediction_sha256"][name]
        else:
            expected = value_hash(live_predictions(model, enc, cfg, texts, opts, size, 80))
        if value_hash(live) != expected:
            raise RuntimeError(f"Tensor packing changed predictions for {name}")
        replay[name] = expected
        if name in ("E2", "E5"):
            for size in timing["profile_sizes"]:
                for fast in (False, True):
                    try:
                        stages.extend(profile(model, enc, cfg, texts, opts, timing, name, size, fast))
                    except torch.cuda.OutOfMemoryError:
                        errors.append(dict(phase="profile", experiment=name, batch_size=size, fast=fast))
                        torch.cuda.empty_cache()
            if stages:
                table(run / "stages.csv", stages)
        model.cpu()
        if router:
            router.cpu()
        print(name, "packing replay passed", flush=True)
    by_stage = []
    for name, size, fast in sorted({(r["experiment"], r["batch_size"], r["fast"]) for r in stages}):
        group = [r for r in stages if (r["experiment"], r["batch_size"], r["fast"]) == (name, size, fast)]
        by_stage.append(dict(experiment=name, batch_size=size, fast=fast, samples=len(group),
                             **{k: float(np.median([r[k] for r in group]))
                                for k in [*timing["profile_stages"], "total_ms"]}))
    if by_stage:
        table(run / "stage_medians.csv", by_stage)
    # Two balanced blocks, 50 timed batches each. Reverse order between blocks.
    block = dict(timing, timed_batches=timing["timed_batches"] // 2)
    for j, size in enumerate(timing["batches"]):
        groups = {name: [] for name in methods}
        peaks, failed = {}, set()
        for rep in range(2):
            order = methods if (j + rep) % 2 == 0 else methods[::-1]
            for name in order:
                if name in failed:
                    continue
                base = "E1" if name == "E1" else "E2"
                model, router = models[base], routers.get(name)
                try:
                    opts = {"router": router.to(device), "threshold": tau} if router else {}
                    rows, peak = benchmark(model.to(device), enc, configs[base], texts, dict(opts, fast=True),
                                           block, size, rep * size * block["timed_batches"])
                    groups[name].extend(rows)
                    raw.extend(dict(experiment=name, batch_size=size, block=rep+1, **r) for r in rows)
                    peaks[name] = max(peaks.get(name, 0), peak or 0)
                except torch.cuda.OutOfMemoryError:
                    errors.append(dict(phase="timing", experiment=name, batch_size=size, block=rep+1))
                    failed.add(name)
                finally:
                    model.cpu()
                    if router:
                        router.cpu()
                    torch.cuda.empty_cache()
        for name in methods:
            if name in failed:
                results.append(dict(experiment=name, batch_size=size, status="OOM"))
            else:
                results.append(workload(groups[name], peaks[name], size, len(texts), name,
                                        models["E1" if name == "E1" else "E2"], routers.get(name)))
        if raw:
            table(run / "timings.csv", raw)
        table(run / "summary.csv", results)
        write_json(run / "oom.json", errors)
        print("Batch", size, "complete, OOM", sorted(failed), flush=True)
    write_json(run / "completed.json", dict(run_id=run.name, split="val", test_access="locked",
                                            verified=replay, timings=len(raw), errors=errors))
    return run
