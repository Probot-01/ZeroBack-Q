"""Calibration set for static PTQ (plan 1.4b; P8 refined 2026-10-18, audit decision 1).

Low-shift tiles from the training pool (training split minus the validation stream), drawn
within strata that match the training split's
  cloud fraction        (CloudSEN12)
  water fraction        (Sen1Floods11)
  inshore/offshore mix  (SSDD, HRSID).
Stratum sizes are proportional to the training split's shares (largest remainder). Within each
stratum the tiles with the lowest AOT (optical) or clutter (SAR) are taken, ties broken by
tile_id. Size = min(512, one third of the training pool). The size check uses 128, 256, 512 and
1024, kept only up to what the pool holds. Tile IDs and the composition are written out.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

SIZES = (128, 256, 512, 1024)
N_FRACTION_STRATA = 4


def strata(df: pd.DataFrame, kind: str, stratum_col: str) -> pd.Series:
    if kind == "sar":
        return df["inshore"].map({True: "inshore", False: "offshore"}).fillna("unknown")
    v = df[stratum_col]
    ok = v.notna()
    s = pd.Series("unknown", index=df.index, dtype=object)
    if ok.sum() == 0:
        return s
    # Quantile strata of the training distribution; zero-heavy fractions collapse to fewer.
    q = np.unique(np.quantile(v[ok], np.linspace(0, 1, N_FRACTION_STRATA + 1)))
    if len(q) < 2:
        s[ok] = "q0"
        return s
    idx = np.clip(np.searchsorted(q[1:-1], v[ok], side="right"), 0, len(q) - 2)
    s[ok] = [f"q{i}" for i in idx]
    return s


def _allocate(shares: pd.Series, n: int) -> pd.Series:
    raw = shares / shares.sum() * n
    base = np.floor(raw).astype(int)
    rem = n - base.sum()
    order = (raw - base).sort_values(ascending=False).index[:rem]
    base[order] += 1
    return base


def select(pool: pd.DataFrame, train_strata: pd.Series, pool_strata: pd.Series, shift: str,
           n: int) -> tuple[list[str], dict]:
    alloc = _allocate(train_strata.value_counts(), n)
    chosen, shortfall = [], {}
    for st, k in alloc.items():
        sub = pool[(pool_strata == st) & pool[shift].notna()]
        sub = sub.sort_values([shift, "tile_id"])
        take = sub["tile_id"].iloc[:k].tolist()
        if len(take) < k:
            shortfall[st] = k - len(take)
        chosen += take
    # Fill any shortfall with the lowest-shift remaining tiles of any stratum.
    if shortfall:
        rest = pool[~pool["tile_id"].isin(chosen) & pool[shift].notna()] \
            .sort_values([shift, "tile_id"])
        chosen += rest["tile_id"].iloc[:sum(shortfall.values())].tolist()
    return chosen, {"allocation": alloc.to_dict(), "shortfall_filled_from_other_strata": shortfall}


def composition(df: pd.DataFrame, ids: list[str], shift: str, extra: list[str]) -> dict:
    sub = df[df["tile_id"].isin(ids)]
    out = {"n": len(sub), f"{shift}_min": float(sub[shift].min()) if len(sub) else None,
           f"{shift}_max": float(sub[shift].max()) if len(sub) else None}
    for col in extra:
        if col in sub and sub[col].notna().any():
            if sub[col].dtype.kind in "fc":
                out[col] = {"mean": float(sub[col].mean()), "median": float(sub[col].median())}
            else:
                out[col] = sub[col].astype(str).value_counts().to_dict()
    return out


def build_calibration(dataset: str, kind: str, df: pd.DataFrame, stratum_col: str,
                      cfg: dict) -> dict:
    shift = "aot_mean" if kind == "optical" else "clutter_cv"
    train_all = df[df["split_role"] == "train"]
    pool = df[df["role"] == "train"].copy()
    if kind == "optical":
        pool.loc[pool["aot_status"] != "ok", shift] = np.nan
    t_strata = strata(train_all, kind, stratum_col)
    p_strata = t_strata.loc[pool.index]
    n_main = int(min(cfg.get("calib", {}).get("max_size", 512), len(pool) // 3))
    n_usable = int(pool[shift].notna().sum())
    extra = ["cloud_fraction", "water_fraction", "inshore", "group", "sensor", "sza"]
    out = {"dataset": dataset, "shift": shift, "stratified_by": stratum_col if kind == "optical"
           else "inshore/offshore", "pool": "training split minus validation stream",
           "pool_size": len(pool), "pool_with_shift": n_usable,
           "train_strata_shares": t_strata.value_counts(normalize=True).round(4).to_dict()}
    if n_usable == 0:
        out["status"] = f"not built: no {shift} values in the training pool"
        return out
    ids, info = select(pool, t_strata, p_strata, shift, min(n_main, n_usable))
    out.update(status="ok", size=len(ids), size_rule=f"min(512, pool//3) = {n_main}", ids=ids,
               selection=info, composition=composition(df, ids, shift, extra),
               training_composition=composition(df, train_all["tile_id"].tolist(), shift, extra))
    out["size_check"] = {}
    for m in SIZES:
        if m > n_usable:
            out["size_check"][str(m)] = "not available (pool too small)"
            continue
        ids_m, _ = select(pool, t_strata, p_strata, shift, m)
        out["size_check"][str(m)] = {"ids": ids_m,
                                     "composition": composition(df, ids_m, shift, extra)}
    if t_strata.eq("unknown").all() and kind == "sar":
        out["warning"] = "inshore/offshore not recorded on training; draw is unstratified"
    return out


def save(calib: dict, out_dir: Path) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "calib_ids.json").write_text(json.dumps(calib, indent=1, default=str))
