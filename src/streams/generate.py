"""Stream generator (plan 2.1; proposal Algorithm 2 and 12.4; P19).

Every stream is a list of tile IDs plus metadata, written to streams/<dataset>/<name>.json and
reproducible from its seed. Each tile keeps its own bin label, so tiles in mixed and ramp
streams are scored under their own bin.

Kinds
  per_bin    for each bin: orbit-like order + 4 seeded shuffles (P19), plus the easy-hard-easy
             stress order. Orbit-like = acquisition date then longitude (optical); SAR records
             no time or place, so it becomes a clutter ramp (methodology v2 9.x).
  mixed      all tiles of the split, seeded shuffle across bins (long stream)
  ramp       all tiles sorted by shift severity, clean to worst
  step       clean-bin tiles then worst-bin tiles; the switch index is recorded (E4)
  burst      a stationary bin with short bursts from a burst pool inserted at fixed positions;
             burst pools (cloud edge, sun glint, land clutter) are rule-based and fixed before
             the test (2.1)
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

N_SHUFFLES = 4


def _stream(name: str, kind: str, df: pd.DataFrame, ids: list, seed, bin_col: str, **meta) -> dict:
    lookup = df.set_index("tile_id")
    return {"name": name, "kind": kind, "seed": seed, "tile_ids": list(ids),
            "bins": [lookup.at[i, bin_col] if bin_col in lookup else None for i in ids],
            "length": len(ids), **meta}


def orbit_like(sub: pd.DataFrame, shift: str, kind: str) -> list:
    if kind == "sar" or "date" not in sub or sub["date"].isna().all():
        return sub.sort_values([shift, "tile_id"])["tile_id"].tolist()   # clutter ramp
    return sub.sort_values(["date", "lon", "tile_id"])["tile_id"].tolist()


def stress_order(sub: pd.DataFrame, shift: str) -> list:
    """Easy-hard-easy: lowest shift first, rising to the highest, then falling again."""
    s = sub.sort_values([shift, "tile_id"])["tile_id"].tolist()
    return s[0::2] + s[1::2][::-1]


def per_bin_streams(df: pd.DataFrame, bin_col: str, shift: str, kind: str,
                    seeds=(0, 1, 2, 3)) -> list[dict]:
    out = []
    for b, sub in df[df[bin_col].notna() & (df[bin_col].astype(str) != "-1")
                     & (df[bin_col].astype(str) != "none")].groupby(bin_col):
        out.append(_stream(f"bin{b}_orbit", "per_bin", df, orbit_like(sub, shift, kind), None,
                           bin_col, bin=str(b)))
        ids = sorted(sub["tile_id"])
        for s in seeds:
            perm = np.random.default_rng(s).permutation(ids).tolist()
            out.append(_stream(f"bin{b}_shuffle{s}", "per_bin", df, perm, s, bin_col, bin=str(b)))
        out.append(_stream(f"bin{b}_stress", "per_bin", df, stress_order(sub, shift), None,
                           bin_col, bin=str(b)))
    return out


def mixed_stream(df: pd.DataFrame, bin_col: str, seed: int) -> dict:
    ids = np.random.default_rng(seed).permutation(sorted(df["tile_id"])).tolist()
    return _stream(f"mixed_s{seed}", "mixed", df, ids, seed, bin_col)


def ramp_stream(df: pd.DataFrame, bin_col: str, shift: str) -> dict:
    ids = df[df[shift].notna()].sort_values([shift, "tile_id"])["tile_id"].tolist()
    return _stream("ramp", "ramp", df, ids, None, bin_col)


def step_stream(df: pd.DataFrame, bin_col: str, clean_bin, worst_bin, seed: int) -> dict:
    rng = np.random.default_rng(seed)
    a = rng.permutation(sorted(df.loc[df[bin_col] == clean_bin, "tile_id"])).tolist()
    b = rng.permutation(sorted(df.loc[df[bin_col] == worst_bin, "tile_id"])).tolist()
    return _stream(f"step_s{seed}", "step", df, a + b, seed, bin_col, switch_at=len(a),
                   from_bin=str(clean_bin), to_bin=str(worst_bin))


def burst_stream(df: pd.DataFrame, bin_col: str, base_bin, pool: list, pool_name: str,
                 seed: int, burst_len: int = 5, every: int = 40) -> dict:
    rng = np.random.default_rng(seed)
    base = rng.permutation(sorted(df.loc[df[bin_col] == base_bin, "tile_id"])).tolist()
    pool = [p for p in sorted(pool) if p not in set(base)]
    ids, bursts, k = [], [], 0
    for i, t in enumerate(base):
        ids.append(t)
        if (i + 1) % every == 0 and k + burst_len <= len(pool):
            bursts.append([len(ids), len(ids) + burst_len])
            ids += pool[k:k + burst_len]
            k += burst_len
    return _stream(f"burst_{pool_name}_s{seed}", "burst", df, ids, seed, bin_col,
                   base_bin=str(base_bin), bursts=bursts, pool=pool_name)


# Burst pools, rule-based (2.1). Thresholds are placeholders to be fixed before the test.
def pool_cloud_edge(df: pd.DataFrame, lo: float = 0.2, hi: float = 0.6) -> list:
    return df.loc[df["cloud_fraction"].between(lo, hi), "tile_id"].tolist()


def pool_land_clutter(df: pd.DataFrame) -> list:
    return df.loc[df["inshore"] == True, "tile_id"].tolist()  # noqa: E712


def save(streams: list[dict], out_dir: Path) -> pd.DataFrame:
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    rows = []
    for s in streams:
        blob = json.dumps(s, sort_keys=True, default=str)
        (out_dir / f"{s['name']}.json").write_text(blob)
        rows.append({"name": s["name"], "kind": s["kind"], "seed": s["seed"],
                     "length": s["length"], "sha256": hashlib.sha256(blob.encode()).hexdigest()})
    man = pd.DataFrame(rows)
    man.to_csv(out_dir / "streams_manifest.csv", index=False)
    return man
