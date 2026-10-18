"""Per-band normalisation constants from the training pool only (P10, methodology v2 §4 step 4).

The pool is the training split minus the validation stream. Test bins are never used, because
recomputing constants on shifted data would hide the shift.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd


def compute(rows: list[dict], read_image, valid_fn=None) -> dict:
    """Streaming mean/std per band. read_image(row) -> (C, H, W) array."""
    s = s2 = n = None
    for row in rows:
        x = read_image(row).astype(np.float64)
        x = x.reshape(x.shape[0], -1)
        m = np.ones(x.shape[1], bool) if valid_fn is None else valid_fn(row, x)
        xs = x[:, m]
        if s is None:
            s, s2, n = np.zeros(x.shape[0]), np.zeros(x.shape[0]), 0
        s += xs.sum(1)
        s2 += (xs ** 2).sum(1)
        n += xs.shape[1]
    mean = s / n
    std = np.sqrt(np.maximum(s2 / n - mean ** 2, 0))
    return {"mean": mean.tolist(), "std": std.tolist(), "n_pixels": int(n), "n_tiles": len(rows)}


def save(norm: dict, out_dir: Path) -> None:
    (Path(out_dir) / "norm.json").write_text(json.dumps(norm, indent=1))
