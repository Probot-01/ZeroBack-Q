"""Run-record schema and writer (plan 1.1 and 9.2).

Every run gets a folder runs/<run_id>/ with record.json, and one row in runs/index.csv.
"""
from __future__ import annotations

import csv
import json
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

from .config import REPO_ROOT, config_hash
from .env import env_lock_hash, git_commit, machine_info

SCHEMA_VERSION = 1

# Fields of the run ID (plan 9.2). "na" where a field does not apply (e.g. data-only runs).
ID_FIELDS = ("experiment", "dataset", "model", "bits", "granularity", "condition",
             "order_seed", "train_seed")

REQUIRED = ("schema_version", "run_id", "id", "git_commit", "config_hash", "env_lock_hash",
            "manifest_version", "bins_tag", "machine", "start_time", "end_time", "status")


@dataclass
class RunRecord:
    id: dict[str, Any]
    config: dict[str, Any]
    manifest_version: str = "none"
    bins_tag: str = "none"
    hardware: dict[str, Any] = field(default_factory=dict)  # clocks, power mode on the Jetson
    metrics: dict[str, Any] = field(default_factory=dict)
    artifacts: dict[str, str] = field(default_factory=dict)  # name -> path relative to run dir
    notes: str = ""
    status: str = "running"
    start_time: float = field(default_factory=time.time)
    end_time: float | None = None

    @property
    def run_id(self) -> str:
        return "__".join(str(self.id.get(k, "na")) for k in ID_FIELDS)

    def to_dict(self) -> dict[str, Any]:
        d = asdict(self)
        d.update(schema_version=SCHEMA_VERSION, run_id=self.run_id, git_commit=git_commit(),
                 config_hash=config_hash(self.config), env_lock_hash=env_lock_hash(),
                 machine=machine_info())
        return d


def validate(d: dict[str, Any]) -> None:
    missing = [k for k in REQUIRED if k not in d]
    if missing:
        raise ValueError(f"run record missing fields: {missing}")
    missing_id = [k for k in ID_FIELDS if k not in d["id"]]
    if missing_id:
        raise ValueError(f"run id missing fields: {missing_id}")


class RunWriter:
    def __init__(self, record: RunRecord, runs_dir: Path = REPO_ROOT / "runs"):
        self.record = record
        self.runs_dir = Path(runs_dir)
        self.dir = self.runs_dir / record.run_id
        self.dir.mkdir(parents=True, exist_ok=True)

    def write(self) -> Path:
        d = self.record.to_dict()
        validate(d)
        tmp = self.dir / "record.json.tmp"
        tmp.write_text(json.dumps(d, indent=2, default=str))
        tmp.replace(self.dir / "record.json")
        return self.dir / "record.json"

    def finish(self, status: str = "done", **metrics: Any) -> Path:
        self.record.metrics.update(metrics)
        self.record.status = status
        self.record.end_time = time.time()
        path = self.write()
        self._index(self.record.to_dict())
        return path

    def _index(self, d: dict[str, Any]) -> None:
        index = self.runs_dir / "index.csv"
        cols = ["run_id", *ID_FIELDS, "status", "git_commit", "config_hash", "bins_tag",
                "start_time", "end_time"]
        new = not index.exists()
        with index.open("a", newline="") as f:
            w = csv.writer(f, lineterminator="\n")
            if new:
                w.writerow(cols)
            w.writerow([d["run_id"], *(d["id"].get(k, "na") for k in ID_FIELDS), d["status"],
                        d["git_commit"], d["config_hash"], d["bins_tag"], d["start_time"],
                        d["end_time"]])
