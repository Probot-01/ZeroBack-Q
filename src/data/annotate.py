"""Shift annotation on all splits (plan 1.3). One row per tile in every split.

Writes <out_dir>/<dataset>/annotations.parquet and annotation_report.json. Label-free columns
only are used later for bins and G4 on test; labels are read here only for cloud and water
fractions, which the calibration strata need.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from . import sources
from .shift import flag_aot_fallback


def build_annotations(dataset: str, cfg: dict, progress: bool = True) -> tuple[pd.DataFrame, dict]:
    src = sources.get(dataset)
    idx = src["index"](cfg)
    if idx.empty:
        raise RuntimeError(f"{dataset}: no tiles found under {cfg['raw_dir']}")
    ann = []
    n = len(idx)
    for i, row in enumerate(idx.to_dict("records")):
        ann.append(src["annotate"](row, cfg))
        if progress and (i + 1) % 100 == 0:
            print(f"  {dataset}: annotated {i + 1}/{n}", flush=True)
    a = pd.DataFrame(ann, index=idx.index)
    df = idx.join(a, rsuffix="_ann")
    for col in [c for c in df.columns if c.endswith("_ann")]:
        base = col[:-4]
        df[base] = df[col].combine_first(df[base])
        df = df.drop(columns=col)
    df["split_role"] = df["split"].map(sources.SPLIT_ROLES[dataset])

    report: dict = {"dataset": dataset, "n_tiles": int(n),
                    "per_split": df["split"].value_counts().to_dict()}
    if src["kind"] == "optical":
        flag, fb = flag_aot_fallback(df["aot_mean"].to_numpy(), df["aot_std"].to_numpy())
        df["aot_fallback"] = flag
        df.loc[flag, "aot_status"] = "fallback"
        report["aot_suspect_low"] = flag_aot_low(df, cfg)
        report["aot_fallback_check"] = fb
        report["aot_status"] = df["aot_status"].value_counts().to_dict()
        report["sza_source"] = df["sza_source"].value_counts().to_dict()
    else:
        report["clutter_missing"] = int(df["clutter_cv"].isna().sum())
        side = df["inshore"].map({True: "inshore", False: "offshore"}).fillna("unknown")
        report["inshore_counts"] = pd.crosstab(df["split"], side).to_dict(orient="index")
        report["sensor_known"] = int(df["sensor"].notna().sum())
    return df, report


def flag_aot_low(df: pd.DataFrame, cfg: dict) -> dict:
    """Near-zero AOT (below cfg `aot_min_valid`) is treated like a fallback: it is padding or
    missing data rather than a retrieval, so it stays out of the AOT bins and calibration.
    Sets aot_status = "suspect_low" in place (only on tiles still "ok")."""
    thr = cfg.get("aot_min_valid")
    if thr is None or "aot_mean" not in df:
        return {"threshold": thr, "n_flagged": 0}
    low = df["aot_status"].eq("ok") & (df["aot_mean"] < float(thr))
    df.loc[low, "aot_status"] = "suspect_low"
    n_all = int((df["aot_status"].eq("suspect_low")).sum())
    return {"threshold": float(thr), "n_flagged": n_all,
            "per_split": df.loc[df["aot_status"].eq("suspect_low"), "split"].value_counts().to_dict()}


def save(df: pd.DataFrame, report: dict, out_dir: Path) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    df = df.copy()
    for col in ("boxes", "bbox"):
        if col in df:
            df[col] = df[col].map(lambda v: json.dumps(v) if v is not None else None)
    df.to_parquet(out_dir / "annotations.parquet", index=False)
    (out_dir / "annotation_report.json").write_text(json.dumps(report, indent=2, default=_np))


def load(out_dir: Path) -> pd.DataFrame:
    df = pd.read_parquet(Path(out_dir) / "annotations.parquet")
    for col in ("boxes", "bbox"):
        if col in df:
            df[col] = df[col].map(lambda v: json.loads(v) if isinstance(v, str) else v)
    return df


def _np(o):
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, (np.floating,)):
        return float(o)
    if isinstance(o, np.ndarray):
        return o.tolist()
    return str(o)
