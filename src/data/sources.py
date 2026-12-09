"""Retrieve and verify the two byte-pinned inputs used for the primary release."""
import os
import urllib.request
from datetime import datetime, timezone
from tempfile import NamedTemporaryFile

from .io import ROOT, file_hash, write_json


def pinned_path(kind, spec):
    revision = spec["revision"]
    if len(revision) != 40 or any(char not in "0123456789abcdef" for char in revision):
        raise ValueError(f"{kind} requires a full commit SHA")
    name = "recifinegold" if kind == "gold" else "tokenizer"
    return ROOT / "data/raw" / name / revision / spec["file"]


def source_url(kind, spec):
    prefix = "datasets/" if kind == "gold" else ""
    return f"https://huggingface.co/{prefix}{spec['repo']}/resolve/{spec['revision']}/{spec['file']}"


def acquire(kind, spec, download=False):
    path = pinned_path(kind, spec)
    if not path.exists():
        if not download:
            raise FileNotFoundError(f"{path} missing; run audit_dataset --download or use the README URLs")
        path.parent.mkdir(parents=True, exist_ok=True)
        with NamedTemporaryFile(dir=path.parent, delete=False) as stream:
            scratch = type(path)(stream.name)
            try:
                with urllib.request.urlopen(source_url(kind, spec), timeout=60) as response:
                    stream.write(response.read(5_000_001))
                stream.close()
                if file_hash(scratch) != spec["sha256"]:
                    raise ValueError(f"{kind} download checksum differs from pinned bytes")
                os.replace(scratch, path)
                write_json(path.with_suffix(".retrieval.json"), {"utc": datetime.now(timezone.utc).isoformat()})
            finally:
                scratch.unlink(missing_ok=True)
    if file_hash(path) != spec["sha256"]:
        raise ValueError(f"{kind} checksum differs from pinned bytes: {path}")
    return path
