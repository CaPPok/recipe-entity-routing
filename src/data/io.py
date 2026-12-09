"""Deterministic serialization and local artifact paths."""
import csv
import hashlib
import json
import os
from pathlib import Path
from tempfile import NamedTemporaryFile

import yaml

ROOT = Path(__file__).resolve().parents[2]
TYPES_FILE = ROOT / "configs/types.json"
TYPES = json.loads(TYPES_FILE.read_text(encoding="utf-8"))
TYPE_NAMES = tuple(row[0] for row in TYPES)
LABEL_MAP = {row[1]: row[0] for row in TYPES}
IGNORE = -100


def config(path):
    return yaml.safe_load(Path(path).read_text(encoding="utf-8"))


def digest(data):
    return hashlib.sha256(data).hexdigest()


def file_hash(path):
    return digest(path.read_bytes())


def canonical(value):
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"))


def value_hash(value):
    return digest(canonical(value).encode("utf-8"))


def atomic_write(path, write):
    path.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=path.parent, delete=False, mode="w", encoding="utf-8", newline="") as stream:
        scratch = Path(stream.name)
        try:
            write(stream)
            stream.close()
            os.replace(scratch, path)
        finally:
            scratch.unlink(missing_ok=True)


def write_json(path, value):
    atomic_write(path, lambda stream: stream.write(json.dumps(value, ensure_ascii=False, indent=2, sort_keys=True) + "\n"))


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def write_jsonl(path, rows):
    def write(stream):
        for row in rows:
            stream.write(canonical(row) + "\n")
    atomic_write(path, write)


def read_jsonl(path):
    with path.open(encoding="utf-8") as stream:
        for line in stream:
            yield json.loads(line)


def write_csv(path, fields, rows):
    def write(stream):
        writer = csv.DictWriter(stream, fields, lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    atomic_write(path, write)
