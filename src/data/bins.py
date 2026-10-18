"""Shift bins (plan 1.4b; P11, D3).

- Equal-count bins with edges set on the test split, label-free, before any evaluation; the
  real value ranges are reported.
- Sentinel-2: 4 AOT bins, plus 4 separate sun-angle bins (not crossed). Tiles with AOT unknown
  or flagged as a Sen2Cor fallback stay out of the AOT bins.
- SAR: 3 clutter bins x inshore/offshore, set within each sensor where the sensor is known.
  SSDD inshore stays one group (too small to split). HRSID may use 4 (config).
- A bin with fewer than `min_count` test tiles is merged into its neighbour and flagged.
- Every tile in every split gets bin labels from the test edges (values outside the test range
  go to the end bins), so the validation stream and calibration set can be checked against them.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd


def equal_count_edges(values: np.ndarray, n_bins: int) -> np.ndarray:
    v = np.sort(np.asarray(values, float)[np.isfinite(values)])
    if len(v) < n_bins:
        raise ValueError(f"{len(v)} values cannot fill {n_bins} bins")
    edges = np.quantile(v, np.linspace(0, 1, n_bins + 1))
    return edges


def assign(values: np.ndarray, edges: np.ndarray) -> np.ndarray:
    """Bin index 0..len(edges)-2 for each value; NaN -> -1. Interior edges are right-closed
    on the left bin (x <= e goes left), matching np.quantile's equal-count split."""
    values = np.asarray(values, float)
    idx = np.searchsorted(edges[1:-1], values, side="left")
    idx = np.where(np.isfinite(values), idx, -1)
    return idx


def merge_thin(edges: np.ndarray, values: np.ndarray, min_count: int) -> tuple[np.ndarray, list]:
    """Merge bins with fewer than min_count values into their smaller neighbour."""
    edges = list(edges)
    merged = []
    while len(edges) > 2:
        counts = np.bincount(assign(values, np.array(edges))[np.isfinite(values)],
                             minlength=len(edges) - 1)
        thin = int(np.argmin(counts))
        if counts[thin] >= min_count:
            break
        if thin == 0:
            drop = 1
        elif thin == len(counts) - 1:
            drop = len(edges) - 2
        else:
            drop = thin if counts[thin - 1] <= counts[thin + 1] else thin + 1
        merged.append({"bin": thin, "count": int(counts[thin]), "dropped_edge": edges[drop]})
        edges.pop(drop)
    return np.array(edges), merged


def _bin_family(name: str, var: str, test_vals: np.ndarray, n_bins: int, min_count: int) -> dict:
    edges = equal_count_edges(test_vals, n_bins)
    edges, merged = merge_thin(edges, test_vals, min_count)
    idx = assign(test_vals, edges)
    counts = np.bincount(idx[idx >= 0], minlength=len(edges) - 1)
    ranges = []
    for b in range(len(edges) - 1):
        vals = test_vals[idx == b]
        ranges.append([float(vals.min()), float(vals.max())] if len(vals) else None)
    return {"name": name, "variable": var, "edges": [float(e) for e in edges],
            "n_bins_requested": n_bins, "n_bins": len(edges) - 1, "test_counts": counts.tolist(),
            "test_ranges": ranges, "merged": merged, "thin_flag": bool(merged)}


def build_bins(dataset: str, kind: str, df: pd.DataFrame, cfg: dict) -> tuple[pd.DataFrame, dict]:
    bcfg = cfg.get("bins", {})
    min_count = bcfg.get("min_count", 10)
    test = df[df["role"] == "test"]
    df = df.copy()
    families = []
    if kind == "optical":
        haze_ok = test["aot_status"].eq("ok")
        if haze_ok.sum() >= bcfg.get("aot_bins", 4):
            fam = _bin_family("aot", "aot_mean", test.loc[haze_ok, "aot_mean"].to_numpy(),
                              bcfg.get("aot_bins", 4), min_count)
            families.append(fam)
            usable = df["aot_status"].eq("ok")
            df["bin_aot"] = np.where(usable, assign(df["aot_mean"].to_numpy(),
                                                    np.array(fam["edges"])), -1)
        else:
            families.append({"name": "aot", "variable": "aot_mean", "status": "not built",
                             "reason": f"{int(haze_ok.sum())} test tiles with AOT ok"})
            df["bin_aot"] = -1
        sza_ok = test["sza"].notna()
        if sza_ok.sum() >= bcfg.get("sza_bins", 4):
            fam = _bin_family("sza", "sza", test.loc[sza_ok, "sza"].to_numpy(),
                              bcfg.get("sza_bins", 4), min_count)
            families.append(fam)
            df["bin_sza"] = assign(df["sza"].to_numpy(), np.array(fam["edges"]))
        else:
            families.append({"name": "sza", "variable": "sza", "status": "not built",
                             "reason": f"{int(sza_ok.sum())} test tiles with sun angle"})
            df["bin_sza"] = -1
    else:
        n_clutter = bcfg.get("clutter_bins", 3)
        unsplit = set(bcfg.get("unsplit_groups", []))  # e.g. ["inshore"] for SSDD
        sensor = df["sensor"].fillna("all") if bcfg.get("within_sensor", True) else "all"
        df["_sensor"] = sensor
        df["_side"] = df["inshore"].map({True: "inshore", False: "offshore"}).fillna("unknown")
        df["bin_clutter"] = "none"
        test = df[df["role"] == "test"]
        for (sen, side), sub in test.groupby(["_sensor", "_side"]):
            name = f"{sen}|{side}"
            mask = (df["_sensor"] == sen) & (df["_side"] == side)
            if side in unsplit or side == "unknown":
                families.append({"name": name, "variable": "clutter_cv", "n_bins": 1,
                                 "test_counts": [len(sub)], "edges": None,
                                 "reason": "kept as one group" if side != "unknown"
                                 else "inshore/offshore not recorded"})
                df.loc[mask, "bin_clutter"] = f"{name}|0"
                continue
            vals = sub["clutter_cv"].to_numpy()
            fam = _bin_family(name, "clutter_cv", vals, n_clutter, min_count)
            families.append(fam)
            b = assign(df.loc[mask, "clutter_cv"].to_numpy(), np.array(fam["edges"]))
            df.loc[mask, "bin_clutter"] = [f"{name}|{i}" if i >= 0 else "none" for i in b]
        df = df.drop(columns=["_sensor", "_side"])

    bins = {"dataset": dataset, "kind": kind, "defined_on": "test (label-free)",
            "min_count": min_count, "families": families}
    bins["coverage"] = coverage(df, kind)
    return df, bins


def coverage(df: pd.DataFrame, kind: str) -> dict:
    """Tiles per bin in each role; validation-stream gaps are flagged (plan 1.4a)."""
    cols = ["bin_aot", "bin_sza"] if kind == "optical" else ["bin_clutter"]
    out = {}
    for c in cols:
        t = df.groupby([c, "role"]).size().unstack(fill_value=0)
        t = t.drop(index=[i for i in t.index if i in (-1, "none")], errors="ignore")
        out[c] = {str(k): v for k, v in t.to_dict(orient="index").items()}
        if "val_stream" in t:
            out[c + "_val_stream_missing"] = [str(i) for i in t.index[t["val_stream"] == 0]]
        else:
            out[c + "_val_stream_missing"] = [str(i) for i in t.index]
    return out


def save(bins: dict, out_dir: Path) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "bins.json").write_text(json.dumps(bins, indent=2, default=float))
