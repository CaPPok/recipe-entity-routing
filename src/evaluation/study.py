"""Shared run resolution for post-selection validation and the reviewed campaign."""
from pathlib import Path

from src.data.io import ROOT, config, read_json, write_csv

STUDY = ROOT / "configs/study.yaml"
EXP = ROOT / "outputs/experiments"
FOLDERS = {"E1": "baselines", "E2": "baselines", "E4": "proposed", "E5": "proposed",
           "E6a": "ablations", "E6b": "ablations"}


def resolve(plan, seed):
    paths = {}
    for name, folder in FOLDERS.items():
        pinned = plan["runs"][seed].get(name)
        matches = [p for p in (EXP / folder).glob(f"{name}-s{seed}-*")
                   if (p / "completed.json").is_file() and (not pinned or p.name == pinned)]
        if len(matches) != 1:
            raise ValueError(f"Expected one completed {name} seed {seed}. Pin a run in {STUDY}")
        path = matches[0]
        record = read_json(path / "completed.json")
        if (record["seed"], record["experiment"], record["run_id"]) != (seed, name, path.name):
            raise ValueError(f"Run identity mismatch: {path}")
        if seed == 42 and pinned:
            recorded = read_json(ROOT / plan["primary"] / "provenance.json")["model"][name]
            if (recorded["run_id"] != path.name or
                    recorded["sha256"] != read_json(path / "best_model.pt.json")["sha256"]):
                raise ValueError("Seed 42 checkpoint differs from the original comparison")
        paths[name] = path
    return paths


def table(path, rows):
    if not rows:
        raise ValueError(f"No records for {path}")
    write_csv(Path(path), list(dict.fromkeys(k for row in rows for k in row)), rows)


def scores(metric):
    rare = metric["rare_entities"]
    routing = metric.get("routing", {})
    return {**metric["micro"], "macro_f1": metric["macro_f1"], "rare_recall": rare["recall"],
            "rare_support": rare["support"], "queries": routing.get("selected_per_sentence"),
            "presence_recall": routing.get("micro_recall"), "skipped": routing.get("skipped_entities")}


def routing_plan(seed):
    return dict(config(ROOT / "configs/routing.yaml"), seed=seed)
