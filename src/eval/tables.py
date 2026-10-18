"""Table generator: tables come only from run records (plan 9.2, 4.3).

`collect` refuses any run whose config hash differs from the frozen ZeroBack-Q config, and
`check_freeze_predates` confirms the freeze tag is older than every test-stream run record.
"""
from __future__ import annotations

import json
import subprocess
from pathlib import Path

import pandas as pd

from common.config import REPO_ROOT


def load_records(runs_dir: Path = REPO_ROOT / "runs") -> list[dict]:
    return [json.loads(p.read_text()) for p in sorted(Path(runs_dir).glob("*/record.json"))]


def collect(records: list[dict], frozen_hash: str | None, experiment_prefix: str) -> pd.DataFrame:
    rows, refused = [], []
    for r in records:
        if not r["id"]["experiment"].startswith(experiment_prefix):
            continue
        if frozen_hash is not None and r["id"].get("condition") == "zbq" \
                and r["config_hash"] != frozen_hash:
            refused.append(r["run_id"])
            continue
        rows.append({**r["id"], **{k: v for k, v in r["metrics"].items()
                                   if isinstance(v, (int, float, str))}})
    if refused:
        raise ValueError(f"{len(refused)} runs do not match the frozen config: {refused[:5]}")
    return pd.DataFrame(rows)


def tag_time(tag: str, root: Path = REPO_ROOT) -> float:
    out = subprocess.run(["git", "log", "-1", "--format=%ct", tag], cwd=root,
                         capture_output=True, text=True, check=True).stdout.strip()
    return float(out)


def check_freeze_predates(records: list[dict], tag: str = "zbq-frozen") -> list[str]:
    """Run IDs of test-stream records that started before the freeze tag (should be empty)."""
    t = tag_time(tag)
    return [r["run_id"] for r in records
            if r.get("config", {}).get("split") == "test" and r["start_time"] < t]
