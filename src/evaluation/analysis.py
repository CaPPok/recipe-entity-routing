"""Validation replication, demonstrations and post-hoc controls for the paper."""
from src.data.encode import Encoder
from src.data.io import ROOT, config, read_json, read_jsonl, value_hash, write_json, write_jsonl
from src.evaluation.ablation import controlled
from src.evaluation.comparison import baselines, live_predictions, selectors, validation_data
from src.evaluation.diagnostics import diagnostics
from src.evaluation.examples import examples
from src.evaluation.selection import quality
from src.evaluation.study import resolve, routing_plan, scores, table
from src.inference.demonstration import demonstrate
from src.training.runtime import start_run


def analyze(study, seed):
    paths = resolve(study, seed)
    plan = routing_plan(seed)
    models, configs, release, bins = baselines(paths, plan)
    rank, routers, probabilities = selectors(paths, plan, release)
    texts, gold, lengths = validation_data(release)
    enc = Encoder(config(ROOT / "configs/data.yaml"))
    opts = study["supplementary"]
    tau = opts["threshold"]
    device = configs["E2"]["device"]
    run = start_run(dict(opts, seed=seed, experiment="analysis", smoke=False, device=device,
                         precision=configs["E2"]["precision"], split="val"), release, bins,
                    {n: dict(run_id=p.name, **read_json(p / "best_model.pt.json")) for n,p in paths.items()})
    predictions, metrics, demos = {}, {}, {}
    for name in ("E1", "E2", "E3", *routers):
        base = "E1" if name == "E1" else "E2"
        cfg = configs[base]
        model = models[base].to(device)
        options = {}
        if name == "E3":
            options["fixed"] = rank[:opts["k"]]
        if name in routers:
            options = dict(router=routers[name].to(device), threshold=tau)
        rows = live_predictions(model, enc, cfg, texts, options, 16 if base == "E1" else 8, 80)
        metrics[name] = quality(gold, rows, bins, lengths)
        if name == base:
            plain = [{k:v for k,v in r.items() if k != "selected_type_ids"} for r in rows]
            if value_hash(plain) != read_json(paths[name] / "metrics_val.json")["prediction_sha256"]:
                raise ValueError(f"Baseline validation drift for {name}")
        if seed == 42 and name in routers:
            paired = ROOT / study["paired"]
            if metrics[name] != read_json(paired / "metrics_val.json")[name]:
                raise ValueError(f"Paired validation metric drift for {name}")
            local = paired / f"predictions_{name}_val.jsonl"
            if local.exists() and rows != list(read_jsonl(local)):
                raise ValueError(f"Paired prediction drift for {name}")
        predictions[name] = rows
        if name in ("E1", "E2", "E5"):
            demos[name] = demonstrate(model, enc, cfg, opts["demo"], **options)
        if name == "E5":
            for threshold in (0.05, 0.20, 0.50):
                demos[f"E5_tau_{threshold}"] = demonstrate(model, enc, cfg, opts["demo"],
                                                         router=routers[name], threshold=threshold)
        write_jsonl(run / f"predictions_{name}_val.jsonl", rows)
        if name in routers:
            routers[name].cpu()
        model.cpu()
        print(seed, name, scores(metrics[name]), flush=True)
    controls = controlled(gold, predictions["E2"], rank, probabilities, bins, lengths, opts)
    table(run / "controls.csv", controls)
    write_json(run / "metrics_val.json", metrics)
    write_json(run / "demo.json", demos)
    write_json(run / "diagnostics.json", diagnostics(gold, predictions, seed))
    cases, local = examples(gold, predictions["E2"], predictions["E5"])
    table(run / "examples.csv", cases)
    write_jsonl(run / "predictions_examples.jsonl", local)
    write_json(run / "completed.json", dict(run_id=run.name, split="val", seed=seed, test_access="locked",
                                            prediction_sha256={n:value_hash(r) for n,r in predictions.items()}))
    return run
