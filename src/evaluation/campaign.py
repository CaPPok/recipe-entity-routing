"""One reviewed held-out campaign. No threshold search or test-dependent selection."""
import platform
import subprocess
from datetime import datetime, timezone
from importlib.metadata import version

import torch

from src.data.encode import Encoder
from src.data.io import ROOT, config, file_hash, read_json, value_hash, write_json, write_jsonl
from src.evaluation.benchmark import benchmark, summarize
from src.evaluation.comparison import baselines, live_predictions
from src.evaluation.diagnostics import diagnostics
from src.evaluation.selection import quality
from src.evaluation.study import STUDY, resolve, routing_plan, scores, table
from src.models.joint import sha256
from src.training.router import load_router, train_priors
from src.training.runtime import load_data

LOCK = ROOT / "configs/test_lock.json"
REVIEWS = ROOT / "configs/test_reviews.json"
AMENDMENT = ROOT / "configs/test_authorization.json"
DECEMBER_LOCK = "ca7197fca6a3390df89fbf289ae55ffd996bbc7a6ce0535bae95ea12bbf74102"


def now():
    return datetime.now(timezone.utc).isoformat()


def snapshot():
    study = config(STUDY)
    schedule = study["test"]
    if schedule["seeds"] != [42]:
        raise ValueError("This campaign is registered for seed 42 only")
    sources = resolve(study, 42)
    release, bins = load_data(config(sources["E2"] / "config.yaml"))
    rank, _ = train_priors(release)
    selection = ROOT / study["primary"] / "selection.json"
    points = read_json(selection)["points"]
    if any(schedule["primary"][n] != p["value"] for n, p in points.items()):
        raise ValueError("Different primary operating points")
    checkpoints = {}
    for n, path in sources.items():
        cfg = config(path / "config.yaml")
        digest = sha256(path / "best_model.pt")
        meta = read_json(path / "provenance.json")
        if (digest != read_json(path / "best_model.pt.json")["sha256"] or
                meta["manifest_sha256"] != file_hash(release.path) or cfg["seed"] != 42 or
                cfg["experiment"] != n or cfg["smoke"]):
            raise ValueError(f"Invalid checkpoint {path}")
        checkpoints[n] = dict(run=path.name, sha256=digest, config=cfg,
                              completed_sha256=file_hash(path / "completed.json"),
                              provenance_sha256=file_hash(path / "provenance.json"))
    files = [STUDY, selection, ROOT / "configs/routing.yaml", ROOT / "configs/data.yaml",
             ROOT / "configs/types.json", ROOT / "scripts/test_campaign.py",
             ROOT / "outputs/eda/train/train_priors.json", ROOT / "docs/protocol/metric_spec.md"]
    for area in ("data", "inference", "training", "evaluation", "models"):
        files.extend(sorted((ROOT / "src" / area).glob("*.py")))
    return dict(title=study["title"], schedule=schedule, checkpoints=checkpoints, bins=bins,
                release_id=release.meta["release_id"], manifest_sha256=file_hash(release.path),
                split_sha256=release.meta["split_sha256"], tokenizer=release.meta["tokenizer_sha256"],
                prompts=release.meta["prompt_sha256"], type_order=release.meta["types"],
                frequency_rank=rank, fallback="argmax first index", target="exact typed micro F1",
                selection_rules=routing_plan(42), source={p.relative_to(ROOT).as_posix():file_hash(p) for p in files},
                git_head=subprocess.check_output(["git","rev-parse","HEAD"], cwd=ROOT, text=True).strip(),
                python=platform.python_version(), packages={p:version(p) for p in
                    ("torch","numpy","transformers","tokenizers","PyYAML","safetensors")},
                cuda=torch.version.cuda, gpu=torch.cuda.get_device_name(),
                driver=subprocess.check_output(["nvidia-smi","--query-gpu=driver_version",
                                                "--format=csv,noheader"], text=True).strip())


def freeze():
    if LOCK.exists() or REVIEWS.exists():
        raise FileExistsError("Existing lock or review record. Preserve it for review.")
    state = snapshot()
    digest = value_hash(state)
    write_json(LOCK, dict(created=now(), frozen=state, digest=digest))
    write_json(REVIEWS, {role:dict(reviewer="", decision="pending", reviewed_at="", digest=digest)
                         for role in ("A","B")})
    print("Pending A and B review", digest)


def verify(require_reviews=True):
    lock = read_json(LOCK)
    digest = value_hash(lock["frozen"])
    if digest != lock["digest"]:
        raise ValueError("Invalid original lock digest")
    current = snapshot()
    if digest == DECEMBER_LOCK and AMENDMENT.exists():
        # One recorded protocol amendment. All scientific inputs must match the original.
        record = read_json(AMENDMENT)
        when = datetime.fromisoformat(record["recorded_at"])
        if (record["original_digest"] != digest or record["decision"] != "authorize_one_run"
                or record["basis"] != "Member B explicit chat instruction"
                or not datetime.fromisoformat(lock["created"]) <= when <= datetime.now(timezone.utc)
                or record["review_file_sha256"] != file_hash(REVIEWS)
                or record["protocol_diff_sha256"] != file_hash(ROOT / "docs/protocol/authorization.diff")):
            raise PermissionError("Invalid single-campaign amendment")
        expected = dict(lock["frozen"], source=lock["frozen"]["source"].copy())
        for key in ("src/evaluation/campaign.py", "scripts/test_campaign.py"):
            expected["source"][key] = record["source"][key]
        if value_hash(current) != value_hash(expected) or value_hash(current) != record["execution_digest"]:
            raise ValueError("Execution state differs from the amendment")
        return dict(lock, authorization=record)
    if digest != value_hash(current):
        raise ValueError("Lock drift. Test stays closed.")
    if require_reviews:
        reviews = read_json(REVIEWS)
        people = set()
        for role in ("A", "B"):
            entry = reviews[role]
            if (entry["decision"] != "approved" or entry["digest"] != digest or
                    not entry["reviewer"].strip() or not entry["reviewed_at"]):
                raise PermissionError(f"Missing approval from Member {role} for {digest}")
            when = datetime.fromisoformat(entry["reviewed_at"])
            if not when.tzinfo or not datetime.fromisoformat(lock["created"]) <= when <= datetime.now(timezone.utc):
                raise PermissionError("Review must be dated after freeze, including time zone")
            people.add(entry["reviewer"].strip().casefold())
        if len(people) != 2:
            raise PermissionError("Two distinct reviewers required")
    return lock


def execute(rehearse=False):
    lock = verify(require_reviews=not rehearse)
    state = lock["frozen"]
    plan = state["schedule"]
    sources = resolve(config(STUDY), 42)
    models, configs, release, bins = baselines(sources, routing_plan(42))
    device = configs["E2"]["device"]
    routers = {n:load_router(sources[n], release, 42).cpu().requires_grad_(False)
               for n in ("E4","E5","E6a","E6b")}
    encoder = Encoder(config(ROOT / "configs/data.yaml"))
    if rehearse:
        split, permit = "val", None
        out = ROOT / "outputs/experiments/study" / ("rehearsal-" + lock["digest"][:16])
    else:
        # Verification above binds the authorization to this exact configuration.
        split, permit = "test", dict(state, reviewed=True)
        out = ROOT / "outputs/heldout" / lock["digest"]
    out.mkdir(parents=True, exist_ok=False)
    write_json(out / "started.json", dict(start=now(), digest=lock["digest"], split=split,
                                           authorization=lock.get("authorization"),
                                           reviews=None if rehearse else read_json(REVIEWS)))
    inputs = release.read(split, lock=permit)
    gold = release.read(split, "gold", lock=permit)
    if rehearse:
        inputs, gold = inputs[:16], gold[:16]
    lengths = {(r["recipe_id"],r["sentence_id"]):sum(sum(w["owned"]) for w in r["windows"]) for r in inputs}
    texts = [(r["recipe_id"],r["sentence_id"],r["text"]) for r in gold]
    if list(lengths) != [(r,s) for r,s,_ in texts]:
        raise ValueError("Input order mismatch")
    timing = plan["benchmark"]
    tasks = [(role,n,v) for role in ("primary","supplementary") for n,v in plan[role].items()]
    metrics, saved, raw, peaks = {}, {}, [], {}
    for rep in range(1 if rehearse else timing["repetitions"]):
        for role, name, value in (tasks if rep % 2 == 0 else reversed(tasks)):
            label = f"{role}_{name}"
            base = "E1" if name == "E1" else "E2"
            model, cfg = models[base].to(device), configs[base]
            options = {"fast":plan["fast"]}
            if name == "E3":
                options["fixed"] = state["frequency_rank"][:value]
            elif name in routers:
                options.update(router=routers[name].to(device), threshold=value)
            if rep == 0:
                rows = live_predictions(model, encoder, cfg, texts, options, plan["quality_batch"][base],
                                        timing["max_pairs"])
                if role == "primary" and name not in ("E1","E2") and rows != saved["primary_E2"]:
                    raise RuntimeError("All-type equivalence failed")
                saved[label] = rows
                metrics[label] = quality(gold, rows, bins, lengths)
                write_jsonl(out / f"predictions_{label}.jsonl", rows)
            if not rehearse:
                for size in timing["batches"]:
                    stream, peak = benchmark(model, encoder, cfg, texts, options, timing, size,
                                             rep * size * timing["timed_batches"])
                    peaks[label,size] = max(peaks.get((label,size),0),peak)
                    raw.extend(dict(label=label,batch_size=size,round=rep+1,**r) for r in stream)
            model.cpu()
            if name in routers:
                routers[name].cpu()
        if raw:
            table(out/"timings.csv",raw)
    write_json(out/"metrics.json",metrics)
    table(out/"quality.csv",[dict(point=k,**scores(m)) for k,m in metrics.items()])
    if raw:
        table(out/"efficiency.csv",[dict(point=k,**summarize(
            [r for r in raw if r["label"]==k and r["batch_size"]==size],peak,size,len(texts)))
                                    for (k,size),peak in peaks.items()])
    for role in ("primary","supplementary"):
        chosen = {n:saved.get(f"{role}_{n}",saved[f"primary_{n}"]) for n in plan["primary"]}
        write_json(out / f"diagnostics_{role}.json", diagnostics(gold, chosen, 42))
    write_json(out/"completed.json",dict(finished=now(),split=split,points=len(metrics),sentences=len(gold),
                                         timings=len(raw),digest=lock["digest"]))
    print(out)
