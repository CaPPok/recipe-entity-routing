"""Run identity, data acceptance and portable epoch-boundary checkpoints."""
import os
import platform
import random
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import torch
import yaml
from transformers import BertConfig, BertForTokenClassification

from src.data.io import ROOT, config, file_hash, read_json, write_json
from src.data.release import PROCESSED, DataRelease
from src.models.joint import labels_for, sha256


def setup(cfg):
    if cfg["precision"] not in ("fp32", "bf16"):
        raise ValueError("Expected fp32 or bf16")
    if cfg["device"] == "cuda":
        if not torch.cuda.is_available():
            raise RuntimeError("CUDA unavailable")
        if cfg["precision"] == "bf16" and not torch.cuda.is_bf16_supported():
            raise RuntimeError("BF16 unavailable")
    seed = cfg["seed"]
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True


def load_data(cfg):
    data = config(ROOT / "configs/data.yaml")
    latest = read_json(PROCESSED / "latest.json")
    if latest["release_id"] != cfg["release_id"]:
        raise ValueError("Experiment and active release differ")
    path = PROCESSED / latest["release_id"] / "manifest.json"
    if file_hash(path) != latest["manifest_sha256"]:
        raise ValueError("Manifest digest mismatch")
    release = DataRelease(path, data)
    if (release.meta["release_id"] != cfg["release_id"] or cfg["backbone"] != data["tokenizer"]["repo"]
            or cfg["revision"] != data["tokenizer"]["revision"]):
        raise ValueError("Wrong release, backbone or revision")
    bins = read_json(ROOT / "outputs/eda/train/hard_case_definitions.json")
    if bins["split_sha256"] != release.meta["split_sha256"]:
        raise ValueError("Hard cases refer to a different split")
    return release, bins


def source_hashes():
    return {p.relative_to(ROOT).as_posix(): file_hash(p)
            for d in ("src", "scripts") for p in sorted((ROOT / d).rglob("*.py"))}


def start_run(cfg, release, bins, init):
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
    kind = {"E4": "proposed", "E5": "proposed", "E6a": "ablations",
            "efficiency": "study", "analysis": "study",
            "E6b": "ablations", "comparison": "comparison"}.get(cfg["experiment"], "baselines")
    if cfg["smoke"]:
        kind = "smoke"
    run = ROOT / "outputs/experiments" / kind / f"{cfg['experiment']}-s{cfg['seed']}-{stamp}"
    run.mkdir(parents=True)
    (run / "config.yaml").write_text(yaml.safe_dump(cfg), encoding="utf-8")
    git = lambda *args: subprocess.check_output(["git", *args], cwd=ROOT, text=True).strip()
    meta = {"run_id": run.name, "command": sys.argv, "commit": git("rev-parse", "HEAD"),
            "git_status": git("status", "--porcelain"), "code": source_hashes(),
            "release_id": release.meta["release_id"], "manifest_sha256": file_hash(release.path),
            "split_sha256": release.meta["split_sha256"], "bins": bins, "model": init,
            "python": platform.python_version(), "platform": platform.platform(),
            "torch": str(torch.__version__), "cuda": torch.version.cuda,
            "device": torch.cuda.get_device_name() if cfg["device"] == "cuda" else "cpu",
            "deterministic_algorithms": torch.are_deterministic_algorithms_enabled(),
            "cudnn_deterministic": torch.backends.cudnn.deterministic}
    if cfg["device"] == "cuda":
        meta["driver"] = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=driver_version", "--format=csv,noheader"], text=True).strip()
    write_json(run / "provenance.json", meta)
    packages = subprocess.check_output([sys.executable, "-m", "pip", "freeze"], text=True)
    (run / "environment.txt").write_text(packages, encoding="utf-8")
    print(f"RUN {run}", flush=True)
    return run


def save_checkpoint(run, name, payload):
    path = run / name
    tmp = path.with_suffix(".partial")
    torch.save(payload, tmp)
    os.replace(tmp, path)
    write_json(run / (name + ".json"), {"epoch": payload["epoch"], "sha256": sha256(path)})


def load_checkpoint(run, name):
    path = run / name
    if sha256(path) != read_json(run / (name + ".json"))["sha256"]:
        raise ValueError("Checkpoint checksum mismatch")
    return torch.load(path, map_location="cpu", weights_only=True)


def verify_run(run, cfg, release, bins):
    meta = read_json(run / "provenance.json")
    if (cfg != config(run / "config.yaml") or file_hash(release.path) != meta["manifest_sha256"]
            or bins != meta["bins"] or meta["run_id"] != run.name):
        raise ValueError("Run configuration, data or hard cases changed")
    return meta


def restore_best(run):
    cfg = config(run / "config.yaml")
    setup(cfg)
    release, bins = load_data(cfg)
    verify_run(run, cfg, release, bins)
    state = load_checkpoint(run, "best_model.pt")
    architecture = BertConfig.from_dict(state["architecture"])
    if [architecture.id2label[i] for i in range(architecture.num_labels)] != labels_for(cfg):
        raise ValueError("Checkpoint label order mismatch")
    model = BertForTokenClassification(architecture)
    model.load_state_dict(state["model"])
    return model.to(cfg["device"]), cfg, release, bins
