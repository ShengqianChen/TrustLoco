"""Experiment artifacts and source identities."""

import hashlib
import json
from pathlib import Path


def file_hash(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def write_json(path, data):
    def encode(value):
        if isinstance(value, Path):
            return str(value)
        if hasattr(value, "tolist"):
            return value.tolist()
        raise TypeError(f"unsupported configuration value {type(value)}")

    path.write_text(
        json.dumps(data, default=encode, sort_keys=True, allow_nan=False, indent=2) + "\n", encoding="utf-8"
    )


def new_directory(path):
    path.mkdir(exist_ok=True, parents=True)
    if any(path.iterdir()):
        raise FileExistsError(f"Choose an empty output directory. Existing data in {path} will be preserved.")


def record_metrics(path, values, step):
    """Append scalar diagnostics without requiring an external logging service."""
    data = {"iteration": int(step), **{name: float(v) for name, v in values.items()}}
    with path.open("a", encoding="utf-8") as stream:
        stream.write(json.dumps(data, allow_nan=False) + "\n")
