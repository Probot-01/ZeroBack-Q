"""Plan task 1.5 end to end: train 3 seeds, freeze, score, check adequacy, register hashes.

Per seed the run folder runs/<run_id>/ holds:
  record.json    run record (plan 9.2); metrics carry the validation and test summaries,
                 artifacts carry model.pt and its sha256
  model.pt       frozen FP32 checkpoint (models.save_frozen / models.load_frozen)
  metrics.json   FP32 metrics on validation, test (all and per bin) and, for Sen1Floods11,
                 the Bolivia hold-out (evaluate.py)
  last.pt / history.json (U-Net) or ultralytics/ (YOLOv8): training state for resuming

runs/fp32_checkpoints.json (committed) is the registry later steps read: per dataset the
model in use, whether the D4 backup switch happened, the 3 checkpoints with sha256, and the
adequacy result.
"""
from __future__ import annotations

import json
from pathlib import Path

import pandas as pd

from common.config import REPO_ROOT, config_hash, load_config, resolve
from common.env import git_tag_exists
from common.runrecord import RunRecord, RunWriter

from . import data as tdata
from . import evaluate, models

REGISTRY = "fp32_checkpoints.json"
BINS_TAG = "m1-data-v1"


def load_cfgs(dataset: str, config: str | None = None) -> tuple[dict, dict]:
    cfg = load_config(config or REPO_ROOT / "configs" / "train" / f"{dataset}.yaml")
    data_cfg = load_config(resolve(cfg["data_config"]))
    data_cfg["raw_dir"] = str(resolve(data_cfg["raw_dir"]))
    data_cfg["out_dir"] = str(resolve(data_cfg["out_dir"]))
    if "prepared_dir" in data_cfg:                       # SpaceNet masks
        data_cfg["prepared_dir"] = str(resolve(data_cfg["prepared_dir"]))
    return cfg, data_cfg


def arch_key(cfg: dict, backup: bool) -> str:
    return cfg["model"]["backup" if backup else "arch"]


def run_id_fields(dataset: str, arch: str, seed: int) -> dict:
    return {"experiment": "fp32_train", "dataset": dataset, "model": arch, "bits": "fp32",
            "granularity": "na", "condition": "fp32", "order_seed": "na", "train_seed": seed}


def _manifest_version() -> str:
    from data import manifest
    p = REPO_ROOT / "data" / "manifest.csv"
    return manifest.version(pd.read_csv(p, dtype=str)) if p.exists() else "none"


def eval_roles(cfg: dict) -> list[str]:
    return [cfg["val_role"], "test", *cfg.get("extra_eval_roles", [])]


def fit_seed(dataset: str, cfg: dict, data_cfg: dict, table: pd.DataFrame, seed: int,
             backup: bool, runs_dir: Path, device: str) -> dict:
    arch = arch_key(cfg, backup)
    rec = RunRecord(id=run_id_fields(dataset, arch, seed), config=cfg,
                    manifest_version=_manifest_version(),
                    bins_tag=BINS_TAG if git_tag_exists(BINS_TAG) else "none")
    rw = RunWriter(rec, runs_dir)
    done = rw.dir / "record.json"
    if done.exists() and json.loads(done.read_text()).get("status") == "done" \
            and (rw.dir / "model.pt").exists():
        print(f"{rec.run_id}: already done, skipped", flush=True)
        return json.loads(done.read_text())
    rw.write()
    out_dir = Path(data_cfg["out_dir"])
    norm = tdata.load_json(out_dir / "norm.json") if cfg["task"] == "segment" else None
    if cfg["task"] == "detect":
        from . import det
        data_yaml = tdata.export_yolo(dataset, table, resolve(cfg.get("yolo_dir",
                                      f"cache/yolo/{dataset}")), cfg["val_role"])
        res = det.train_yolo(cfg, data_yaml, rw.dir, seed, arch, device)
        prep = models.preprocess_spec("yolov8", imgsz=cfg["recipe"]["imgsz"])
        meta = {"ultralytics_best": res["ultralytics_best"], "history": res["history_csv"]}
    else:
        from . import seg
        res = seg.train_unet(dataset, cfg, data_cfg, table, norm, rw.dir, seed, arch, device)
        prep = models.preprocess_spec("unet", norm=norm)
        meta = {"best_epoch": res["best_epoch"], "history": "history.json"}
    meta.update(dataset=dataset, seed=seed, arch_key=arch, val_role=cfg["val_role"],
                config_hash=config_hash(cfg), backup=backup)
    digest = models.save_frozen(rw.dir / "model.pt", res["family"], res["arch"], res["model"],
                                prep, meta)
    model, _ = models.load_frozen(rw.dir / "model.pt", digest)
    metrics = evaluate.evaluate(model, res["family"], dataset, table, data_cfg, prep, norm,
                                eval_roles(cfg))
    (rw.dir / "metrics.json").write_text(json.dumps(metrics, indent=1, default=float))
    key = cfg["adequacy"]["metric"]
    summary = {role: m["all"][key] for role, m in metrics.items()}
    rec.artifacts.update(model="model.pt", model_sha256=digest, metrics="metrics.json")
    rw.finish(status="done", **{f"{role}_{key}": v for role, v in summary.items()})
    return json.loads(done.read_text())


def adequacy(cfg: dict, val_scores: dict[int, float]) -> dict:
    """The FP32 adequacy criterion on validation (plan 1.5, D4): every seed reaches the floor
    and the seeds agree within max_seed_spread. Thresholds live in the training config."""
    a = cfg["adequacy"]
    vals = list(val_scores.values())
    spread = max(vals) - min(vals) if vals else float("nan")
    below = [s for s, v in val_scores.items() if not v >= a["floor"]]
    seeds_ok = len(vals) == len(cfg["seeds"])
    passed = seeds_ok and not below and spread <= a["max_seed_spread"]
    return {"metric": a["metric"], "split": cfg["val_role"], "floor": a["floor"],
            "published": a.get("published"), "margin": a.get("margin"), "source": a.get("source"),
            "max_seed_spread": a["max_seed_spread"], "per_seed": val_scores,
            "spread": spread, "seeds_below_floor": below, "all_seeds_present": seeds_ok,
            "passed": bool(passed),
            "action": "keep" if passed else "switch to the D4 backup "
                      f"({cfg['model']['backup']}) with `train.cli fit --backup`"}


def update_registry(runs_dir: Path, dataset: str, entry: dict) -> Path:
    path = Path(runs_dir) / REGISTRY
    reg = json.loads(path.read_text()) if path.exists() else {}
    reg[dataset] = entry
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(reg, indent=1, sort_keys=True, default=float))
    tmp.replace(path)
    return path


def fit(dataset: str, cfg: dict, data_cfg: dict, seeds: list[int] | None = None,
        backup: bool = False, runs_dir: Path = REPO_ROOT / "runs", device: str = "cpu") -> dict:
    seeds = cfg["seeds"] if seeds is None else seeds
    table = tdata.tile_table(dataset, data_cfg)
    records = {s: fit_seed(dataset, cfg, data_cfg, table, s, backup, runs_dir, device)
               for s in seeds}
    return register(dataset, cfg, backup, runs_dir, records)


def register(dataset: str, cfg: dict, backup: bool, runs_dir: Path,
             records: dict[int, dict] | None = None) -> dict:
    """Collect every finished seed of the model in use, apply the criterion, write the registry."""
    arch = arch_key(cfg, backup)
    runs_dir = Path(runs_dir)
    if records is None:
        records = {}
    for s in cfg["seeds"]:
        rid = RunRecord(id=run_id_fields(dataset, arch, s), config={}).run_id
        p = runs_dir / rid / "record.json"
        if s not in records and p.exists():
            records[s] = json.loads(p.read_text())
    key = f"{cfg['val_role']}_{cfg['adequacy']['metric']}"
    done = {s: r for s, r in records.items() if r.get("status") == "done"}
    ad = adequacy(cfg, {s: r["metrics"][key] for s, r in done.items()})
    entry = {"model": arch, "main_model": cfg["model"]["arch"],
             "backup_model": cfg["model"]["backup"], "switched_to_backup": backup,
             "adequacy": ad,
             "checkpoints": {str(s): {"run_id": r["run_id"],
                                      "path": f"runs/{r['run_id']}/model.pt",
                                      "sha256": r["artifacts"]["model_sha256"],
                                      "git_commit": r["git_commit"],
                                      "config_hash": r["config_hash"]}
                             for s, r in sorted(done.items())}}
    if backup:
        prev = _registry(runs_dir).get(dataset, {})
        entry["switch_reason"] = prev.get("adequacy") if not prev.get("switched_to_backup") \
            else prev.get("switch_reason")
    update_registry(runs_dir, dataset, entry)
    return entry


def _registry(runs_dir: Path) -> dict:
    p = Path(runs_dir) / REGISTRY
    return json.loads(p.read_text()) if p.exists() else {}


def checkpoint(dataset: str, seed: int, runs_dir: Path = REPO_ROOT / "runs"):
    """Load the registered FP32 model for (dataset, seed), checking its hash. Later steps
    (quantization, ZeroBack-Q, pilot) use this and nothing else to get a model."""
    e = _registry(runs_dir)[dataset]["checkpoints"][str(seed)]
    path = Path(runs_dir).parent / e["path"] if not Path(e["path"]).is_absolute() else Path(e["path"])
    return models.load_frozen(path, e["sha256"])
