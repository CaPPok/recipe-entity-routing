"""Generate validation-only paper tables from immutable training and inference records."""
import csv
import statistics
from pathlib import Path

from src.data.io import ROOT, TYPE_NAMES, config, file_hash, read_json, write_json
from src.evaluation.study import scores, resolve, table, STUDY

TABLES = ROOT / "reports/tables"
FIGS = ROOT / "reports/figures"
TEX = ROOT / "reports/lncs/generated"


def read_csv(path):
    with path.open(encoding="utf-8") as stream:
        return list(csv.DictReader(stream))


def pct(v):
    return "--" if v in ("", None) else f"{100*float(v):.2f}"


def tex_table(name, columns, rows):
    """Tabular only. Captions and labels belong to the manuscript."""
    lines = [r"\begin{tabular}{l"+"r"*(len(columns)-1)+"}", r"\hline"]
    for index,row in enumerate([columns,*rows]):
        if len(row) != len(columns):
            raise ValueError(name)
        lines.append(" & ".join(str(v).replace("_",r"\_") for v in row)+r" \\")
        if index == 0:
            lines.append(r"\hline")
    lines.extend([r"\hline",r"\end{tabular}"])
    (TEX / (name + ".tex")).write_text("\n".join(lines)+"\n", encoding="utf-8")


def build(paths, efficiency):
    from src.evaluation.plots import figures
    study = config(STUDY)
    for directory in (FIGS, TABLES, TEX):
        directory.mkdir(parents=True, exist_ok=True)
    inputs = {}
    for run in [*paths, efficiency]:
        record = read_json(run / "completed.json")
        if record["split"] != "val" or record["run_id"] != run.name or record["test_access"] != "locked":
            raise ValueError(f"Not a complete validation artifact: {run}")
        inputs[run.name] = file_hash(run / "completed.json")
    runs = {read_json(p / "completed.json")["seed"]:p for p in paths}
    if sorted(runs) != study["seeds"] or len(paths) != len(runs):
        raise ValueError("Supply one analysis per registered seed")
    base = ROOT / study["primary"]
    pair = ROOT / study["paired"]
    release = read_json(ROOT / "data/processed/latest.json")
    manifest = ROOT / "data/processed" / release["release_id"] / "manifest.json"
    if file_hash(manifest) != release["manifest_sha256"]:
        raise ValueError("Release drift")
    counts = read_json(manifest)["counts"]
    table(TABLES / "dataset.csv", [dict(split=k,**v) for k,v in counts.items()])
    table(TABLES / "train_types.csv", read_csv(ROOT / "outputs/eda/train/entity_type_counts.csv"))
    architecture, training, main, by_type, hard, controls = [], [], [], [], [], []
    primary = read_json(base / "metrics_val.json")
    for seed, run in sorted(runs.items()):
        sources = resolve(study,seed)
        metrics = read_json(run / "metrics_val.json")
        for name, p in sources.items():
            history = read_csv(p / "training_history.csv")
            cfg = config(p / "config.yaml")
            end = read_json(p / "completed.json")
            digest = read_json(p / "best_model.pt.json")["sha256"]
            if digest != read_json(run / "provenance.json")["model"][name]["sha256"]:
                raise ValueError("Mixed training and analysis records")
            training.append(dict(seed=seed, experiment=name, seed_run=p.name, best=end["best_epoch"],
                                 epochs=len(history), updates=end["optimizer_steps"], lr=cfg["lr"],
                                 batch=cfg["batch_size"], accumulation=cfg.get("accumulation",1),
                                 precision=cfg["precision"], weight_decay=cfg["weight_decay"], clip=cfg["clip"],
                                 warmup=cfg["warmup"], train_s=sum(float(r["train_seconds"]) for r in history),
                                 peak_bytes=max(int(r["peak_bytes"]) for r in history), sha256=digest))
        for n,m in metrics.items():
            if seed == 42:
                params = read_json(sources["E1" if n=="E1" else "E2"] / "completed.json")["parameters"]
                extra = read_json(sources[n] / "completed.json")["parameters"] if n in study["runs"][42] and n not in ("E1","E2") else 0
                architecture.append(dict(experiment=n, extractor="joint BERT" if n=="E1" else "KA BERT",
                                         selector="BiGRU" if extra else ("frequency" if n=="E3" else "none"),
                                         extractor_params=params, router_params=extra, total=params+extra))
                main.append(dict(seed=seed, role="primary", experiment=n, setting=study["test"]["primary"][n],
                                 **scores(primary[n])))
            setting = study["test"]["supplementary"].get(n)
            main.append(dict(seed=seed, role="fixed", experiment=n, setting=setting, **scores(m)))
            for t, d in m["per_type"].items():
                route = m.get("routing",{}).get("per_type",{}).get(t,{})
                by_type.append(dict(seed=seed,experiment=n,type=t,**d,presence=route.get("support"),
                                    presence_recall=route.get("recall")))
            for key,d in m["subsets"].items():
                hard.append(dict(seed=seed, experiment=n, subset=key, **d))
        controls += [dict(seed=seed,**r) for r in read_csv(run / "controls.csv")]
    variability = []
    for name in primary:
        group = [r for r in main if r["role"]=="fixed" and r["experiment"]==name]
        for field in ("f1","macro_f1","rare_recall","queries","presence_recall"):
            values = [r[field] for r in group if r[field] is not None]
            if len(values) > 1:
                variability.append(dict(experiment=name, metric=field, seed42=values[0], seed43=values[1],
                                        mean=statistics.mean(values), sample_sd=statistics.stdev(values)))
    perf = read_csv(efficiency / "summary.csv")
    stage = read_csv(efficiency / "stage_medians.csv")
    examples = read_csv(runs[42] / "examples.csv")
    for key,rows in dict(architecture=architecture,training=training,extraction=main,by_type=by_type,
                         difficult=hard,ablation=controls,variability=variability,errors=examples,
                         efficiency=perf,stages=stage,primary_timing=read_csv(base/"summary.csv"),
                         paired_timing=read_csv(pair/"summary.csv")).items():
        table(TABLES / (key+".csv"),rows)
    paper_tables(main, variability, training, controls, by_type, hard, examples, perf, stage)
    figures(study, perf, stage, by_type)
    write_json(TABLES / "sources.json", dict(split="val", primary=base.name, paired=pair.name,
               analysis={str(k):v.name for k,v in runs.items()}, efficiency=efficiency.name,
               completed_sha256=inputs, release=release,study_sha256=file_hash(STUDY)))


def paper_tables(main, variability, training, controls, by_type, hard, examples, perf, stage):
    fixed = [r for r in main if r["role"]=="fixed" and r["seed"]==42]
    tex_table("quality",["Model","P","R","F1","Macro","Rare R","Types","Type R"],
              [[r["experiment"],*[pct(r[k]) for k in ("precision","recall","f1","macro_f1","rare_recall")],
                f'{r["queries"]:.2f}' if r["queries"] else "--",pct(r["presence_recall"])] for r in fixed])
    tex_table("seeds",["Model","42","43","Mean","SD","Updates 42/43","Epoch 42/43"],
              [[r["experiment"],*[pct(r[k]) for k in ("seed42","seed43","mean","sample_sd")],
                *[" / ".join(str(t[f]) for t in training if t["experiment"]==r["experiment"])
                  or "--" for f in ("updates","best")]] for r in variability if r["metric"]=="f1"])
    control_rows = []
    for n in ("E3","E4","E5","E6a","E6b"):
        subset = [r for r in controls if r["experiment"]==n and r["seed"]==42]
        five = next(r for r in subset if r["comparison"]=="top_k" and r["target"]=="5")
        floor = next(r for r in subset if r["comparison"]=="recall_floor" and r["target"]=="0.98")
        control_rows.append([n,*[pct(five[k]) for k in ("f1","macro_f1","rare_recall","presence_recall")],
                             f'{float(floor["queries"]):.2f}',pct(floor["presence_recall"]),pct(floor["f1"])])
    tex_table("controls",["Model","F1","Macro","Rare R","Type R","Types","Type R","F1"],control_rows)
    tex_table("efficiency",["Batch","Model","Med.","p95","Sent/s","MiB","Calls","Pad. k"],
              [[r["batch_size"],r["experiment"],*[f'{float(r[k]):.1f}' for k in
                ("median_ms","p95_ms","sentences_per_second")],round(float(r["peak_bytes"])/1048576),
                r["encoder_calls"],round(float(r["padded_tokens"])/1000)] if r["status"]=="ok" else
               [r["batch_size"],r["experiment"],"OOM",*(["--"]*5)] for r in perf])
    tex_table("stages",["Batch","Model","Tok","GRU","Sel","Pack","Tensor","BERT","BIO"],
              [[r["batch_size"],r["experiment"],*[f'{float(r[k]):.2f}' for k in
                ("tokenization","router","selection","ka_construction","tensor_transfer","bert","decode_merge")]]
                for r in stage if r["fast"]=="True"])
    def interval(value):
        return "[" + value.strip("(),") + ")" if value else "--"

    tex_table("errors",["Case","Row","Type","Gold","Output"],
              [[r["case"].replace("_"," "),r["validation_row"],
                r["entity_type"].replace("ACTION_BY_CHEF_DISCONTINUOUS","Chef cont.").replace("ACTION_BY_","A."),
                interval(r["gold"]),interval(r["predicted"])] for r in examples
               if r["case"] in ("overlap_boundary","router_skip","false_positive")][:5])
    for source, key, filename in ((by_type,"type","types"),(hard,"subset","hard")):
        rows = []
        for label in dict.fromkeys(r[key] for r in source):
            group = {r["experiment"]:r for r in source if r["seed"]==42 and r[key]==label}
            rows.append([label.replace("ACTION_BY_CHEF_DISCONTINUOUS","CHEF continuation").replace("_"," "),
                         group["E5"]["support"],*[pct(group[n]["f1"]) for n in ("E1","E2","E5")],
                         group["E5"]["fp"]])
        tex_table(filename,["Group","Gold","E1","E2","E5","E5 FP"],rows)
