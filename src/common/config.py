"""One YAML config per run (plan 1.1). The config hash goes into every run record."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

import yaml

REPO_ROOT = Path(__file__).resolve().parents[2]


def load_config(path: str | Path) -> dict[str, Any]:
    path = Path(path)
    with path.open() as f:
        cfg = yaml.safe_load(f) or {}
    cfg.setdefault("_config_path", str(path))
    return cfg


def config_hash(cfg: dict[str, Any]) -> str:
    """sha256 of the config with private keys (leading underscore) removed, keys sorted."""
    clean = {k: v for k, v in cfg.items() if not str(k).startswith("_")}
    blob = json.dumps(clean, sort_keys=True, default=str).encode()
    return hashlib.sha256(blob).hexdigest()


def resolve(path: str | Path, base: Path = REPO_ROOT) -> Path:
    path = Path(path).expanduser()
    return path if path.is_absolute() else base / path
