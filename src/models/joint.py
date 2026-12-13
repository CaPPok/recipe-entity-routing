"""Shared pretrained BERT factory for E1 and type-conditioned E2."""
import hashlib
from pathlib import Path

from huggingface_hub import hf_hub_download
from transformers import BertConfig, BertForTokenClassification

from src.data.io import TYPE_NAMES

LABELS = ["O", *(f"{tag}-{name}" for name in TYPE_NAMES for tag in ("B", "I"))]


def view_for(cfg):
    return {"E1": "joint", "E2": "ka"}[cfg["experiment"].removesuffix("-smoke")]


def labels_for(cfg):
    return ["O", "B", "I"] if view_for(cfg) == "ka" else LABELS


def sha256(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def build_model(cfg):
    labels = dict(enumerate(labels_for(cfg)))
    if cfg["smoke"]:
        config = BertConfig(vocab_size=30522, hidden_size=768, num_hidden_layers=12,
                            intermediate_size=3072, num_attention_heads=12, id2label=labels,
                            label2id={v: k for k, v in labels.items()})
        return BertForTokenClassification(config), {"initialization": "random-smoke"}
    options = {"repo_id": cfg["backbone"], "revision": cfg["revision"]}
    files = {}
    for name in ("config.json", "model.safetensors"):
        try:
            path = hf_hub_download(filename=name, local_files_only=True, **options)
        except FileNotFoundError:
            path = hf_hub_download(filename=name, **options)
        files[name] = Path(path)
    hashes = {name: sha256(path) for name, path in files.items()}
    if hashes["model.safetensors"] != cfg["weights_sha256"]:
        raise ValueError("Pretrained weight digest mismatch")
    model, info = BertForTokenClassification.from_pretrained(
        files["config.json"].parent, local_files_only=True, use_safetensors=True,
        id2label=labels, label2id={v: k for k, v in labels.items()}, output_loading_info=True)
    if (set(info["missing_keys"]) != {"classifier.bias", "classifier.weight"}
            or info.get("mismatched_keys") or info.get("error_msgs")):
        raise RuntimeError(f"Unexpected BERT initialization: {info}")
    return model, {"initialization": "pretrained", **options, "sha256": hashes}
