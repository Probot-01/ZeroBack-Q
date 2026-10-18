"""Splits, overlap report and validation stream (plan 1.4a).

- The official splits are kept (P9 reversed 2026-10-18).
- Scene and event overlap between splits is measured and reported as a limitation.
- The validation stream (P20) is carved from training scenes: whole scene units are moved out of
  the training pool, so the stream is kept out of FP32 training and calibration. Units are drawn
  within quartiles of the training shift values so the stream spans the shift range; bins.py
  then checks that it covers every test bin.

Scene unit per dataset (the finest grouping that keeps neighbouring tiles together):
  sen1floods11  clusters of touching chips within one flood event
  cloudsen12    ROI (the five dates of one location)
  hrsid         source image (P#### in the file name)
  ssdd          the image itself (SSDD records no scene)
"""
from __future__ import annotations

import itertools
import json
from pathlib import Path

import numpy as np
import pandas as pd

from common.seeding import rng


# ------------------------------------------------------------------------- scene units
def _touch(a: list[float], b: list[float], tol: float) -> bool:
    return not (a[2] + tol < b[0] or b[2] + tol < a[0] or a[3] + tol < b[1] or b[3] + tol < a[1])


def spatial_clusters(df: pd.DataFrame, tol_deg: float = 1e-4) -> pd.Series:
    """Union-find over chips whose bounding boxes touch (same event only)."""
    parent = list(range(len(df)))

    def find(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    boxes = df["bbox"].tolist()
    groups = df["group"].tolist()
    for i, j in itertools.combinations(range(len(df)), 2):
        if groups[i] == groups[j] and _touch(boxes[i], boxes[j], tol_deg):
            parent[find(i)] = find(j)
    roots = [find(i) for i in range(len(df))]
    ids = {r: k for k, r in enumerate(dict.fromkeys(roots))}
    return pd.Series([f"{groups[i]}_c{ids[r]:03d}" for i, r in enumerate(roots)], index=df.index)


def scene_units(dataset: str, df: pd.DataFrame) -> pd.Series:
    if dataset == "sen1floods11":
        return spatial_clusters(df)
    if dataset in ("cloudsen12", "hrsid"):
        return df["scene_id"].fillna(df["tile_id"])
    return df["tile_id"]


# ----------------------------------------------------------------------- overlap report
def overlap_report(dataset: str, df: pd.DataFrame) -> dict:
    rep: dict = {"dataset": dataset, "pairs": {}}
    splits = sorted(df["split"].unique())
    for a, b in itertools.combinations(splits, 2):
        da, db = df[df["split"] == a], df[df["split"] == b]
        pair = {}
        for col in ("scene_id", "group", "scene_unit"):
            if col not in df or df[col].isna().all():
                pair[col] = "not recorded"
                continue
            sa, sb = set(da[col].dropna()), set(db[col].dropna())
            shared = sa & sb
            pair[col] = {"n_a": len(sa), "n_b": len(sb), "shared": len(shared),
                         f"tiles_in_{b}_with_shared_{col}": int(db[col].isin(shared).sum()),
                         "examples": sorted(shared)[:10]}
        if dataset == "sen1floods11":
            ba, bb = da["bbox"].tolist(), db["bbox"].tolist()
            touching = sum(any(_touch(x, y, 1e-4) for x in ba) for y in bb)
            pair["chips_touching_other_split"] = {f"tiles_in_{b}": int(touching), "of": len(bb)}
        rep["pairs"][f"{a}|{b}"] = pair
    if dataset == "sen1floods11":
        rep["per_event_counts"] = df.groupby(["group", "split"]).size().unstack(fill_value=0) \
            .to_dict(orient="index")
    if dataset == "ssdd":
        rep["note"] = "SSDD records no scene or source image, so scene overlap cannot be measured."
    return rep


# ----------------------------------------------------------------------- validation stream
def primary_shift(kind: str) -> str:
    return "aot_mean" if kind == "optical" else "clutter_cv"


def carve_validation_stream(dataset: str, kind: str, df: pd.DataFrame, fraction: float,
                            seed: int, n_strata: int = 4) -> pd.Series:
    """Boolean Series: True for training tiles moved into the validation stream."""
    train = df[df["split_role"] == "train"].copy()
    shift = primary_shift(kind)
    if "inshore" not in train:
        train["inshore"] = None
    units = train.groupby("scene_unit").agg(shift=(shift, "median"), n=("tile_id", "size"),
                                            inshore=("inshore", "first"))
    # Strata: quartiles of the unit's median shift, within inshore/offshore for SAR.
    outer = (units["inshore"].map({True: "inshore", False: "offshore"}).fillna("unknown")
             if kind == "sar"
             else pd.Series("all", index=units.index))
    keys = []
    for grp, sub in units.groupby(outer):
        ok = sub["shift"].notna()
        q = pd.Series("unknown", index=sub.index, dtype=object)
        if ok.sum() >= n_strata:
            q[ok] = pd.qcut(sub.loc[ok, "shift"].rank(method="first"), n_strata,
                            labels=False).astype(str)
        elif ok.any():
            q[ok] = "0"
        keys.append(str(grp) + ":" + q)
    units["stratum"] = pd.concat(keys)
    g = rng(seed)
    chosen = []
    for _, sub in units.sort_index().groupby("stratum"):
        target = fraction * sub["n"].sum()
        order = g.permutation(sub.index.to_numpy())
        total = 0
        for u in order:
            if total >= target:
                break
            chosen.append(u)
            total += sub.loc[u, "n"]
    return df["scene_unit"].isin(chosen) & (df["split_role"] == "train")


def build_splits(dataset: str, kind: str, df: pd.DataFrame, cfg: dict) -> tuple[pd.DataFrame, dict]:
    df = df.copy()
    df["scene_unit"] = scene_units(dataset, df)
    vs = cfg.get("val_stream", {})
    df["val_stream"] = carve_validation_stream(dataset, kind, df, vs.get("fraction", 0.15),
                                               vs.get("seed", 0))
    df["role"] = df["split_role"]
    df.loc[df["val_stream"], "role"] = "val_stream"
    splits = {
        "dataset": dataset,
        "official_splits": {s: sorted(df.loc[df["split"] == s, "tile_id"]) for s in
                            sorted(df["split"].unique())},
        "roles": {r: sorted(df.loc[df["role"] == r, "tile_id"]) for r in
                  sorted(df["role"].unique())},
        "val_stream_seed": vs.get("seed", 0), "val_stream_fraction": vs.get("fraction", 0.15),
        "scene_unit_rule": scene_units.__doc__ or "",
        "counts": df["role"].value_counts().to_dict(),
    }
    return df, splits


def save(splits: dict, overlap: dict, out_dir: Path) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "splits.json").write_text(json.dumps(splits, indent=1))
    (out_dir / "overlap_report.json").write_text(json.dumps(overlap, indent=2, default=str))
