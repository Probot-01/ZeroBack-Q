"""CloudSEN12 high-quality subset, original release (Aybar et al. 2022), HF csaybar/CloudSEN12-high.

raw/cloudsen12/{train,val,test}/
  L1C_B1.dat ... L1C_B12.dat, L1C_B8A.dat   int16 memmap (N, 512, 512), reflectance x 10000
  L2A_AOT.dat                              int16 memmap, AOT x 1000
  LABEL_manual_hq.dat                      int8 memmap: 0 clear, 1 thick cloud, 2 thin cloud,
                                           3 cloud shadow
  metadata.csv                             one row per patch, same order as the memmaps

Only these files are downloaded (storage plan in docs/data/sources_and_storage.md). Patch k of a split is row k of
its metadata.csv. Solar zenith = 90 - s2_view_sun_elevation (checked on download: values must
lie in 0..90).
"""
from __future__ import annotations

import re
from pathlib import Path

import numpy as np
import pandas as pd

from ..shift import aot_over_clear

DATASET = "cloudsen12"
SPLITS = ("train", "val", "test")
L1C_BANDS = ("B1", "B2", "B3", "B4", "B5", "B6", "B7", "B8", "B8A", "B9", "B10", "B11", "B12")
FILES = [f"L1C_{b}.dat" for b in L1C_BANDS] + ["L2A_AOT.dat", "LABEL_manual_hq.dat",
                                                "metadata.csv"]
SIZE = 512
AOT_SCALE = 0.001
CLEAR, THICK, THIN, SHADOW = 0, 1, 2, 3

_mm_cache: dict[tuple[str, str], np.memmap] = {}


def _memmap(root: Path, split: str, name: str, dtype, n: int) -> np.memmap:
    key = (str(root / split), name)
    if key not in _mm_cache:
        _mm_cache[key] = np.memmap(root / split / name, dtype=dtype, mode="r",
                                   shape=(n, SIZE, SIZE))
    return _mm_cache[key]


def processing_baseline(product_id: str | None) -> str | None:
    m = re.search(r"_N(\d{4})_", product_id or "")
    return m.group(1) if m else None


def mgrs_tile(product_id: str | None) -> str | None:
    m = re.search(r"_T(\d{2}[A-Z]{3})_", product_id or "")
    return m.group(1) if m else None


def _centroid(wkt: str) -> tuple[float, float]:
    m = re.match(r"POINT \(([-\d.eE]+) ([-\d.eE]+)\)", str(wkt))
    return (float(m.group(1)), float(m.group(2))) if m else (np.nan, np.nan)


def index(cfg: dict) -> pd.DataFrame:
    root = Path(cfg["raw_dir"])
    rows = []
    for split in SPLITS:
        meta_path = root / split / "metadata.csv"
        if not meta_path.exists():
            continue
        meta = pd.read_csv(meta_path)
        n = len(meta)
        for k, m in enumerate(meta.itertuples(index=False)):
            lon, lat = _centroid(m.proj_centroid)
            rows.append({
                "tile_id": f"{m.roi_id}__{m.s2_id_gee}", "dataset": DATASET, "split": split,
                "scene_id": m.roi_id, "group": mgrs_tile(m.s2_id), "sensor": "Sentinel-2 MSI",
                "sensor_source": "dataset", "date": str(m.s2_date)[:10], "lon": lon, "lat": lat,
                "height": SIZE, "width": SIZE, "split_n": n, "array_index": k,
                "product_id": m.s2_id, "processing_baseline": processing_baseline(m.s2_id),
                "sun_elevation": float(m.s2_view_sun_elevation),
                "cloud_coverage_class": m.cloud_coverage,
            })
    return pd.DataFrame(rows)


def read_image(row, cfg: dict) -> np.ndarray:
    root = Path(cfg["raw_dir"])
    return np.stack([_memmap(root, row["split"], f"L1C_{b}.dat", np.int16, row["split_n"])
                     [row["array_index"]] for b in L1C_BANDS])


def read_label(row, cfg: dict) -> np.ndarray:
    root = Path(cfg["raw_dir"])
    return np.asarray(_memmap(root, row["split"], "LABEL_manual_hq.dat", np.int8,
                              row["split_n"])[row["array_index"]])


def annotate(row, cfg: dict) -> dict:
    root = Path(cfg["raw_dir"])
    label = read_label(row, cfg)
    aot = _memmap(root, row["split"], "L2A_AOT.dat", np.int16, row["split_n"])[row["array_index"]]
    out = aot_over_clear(aot.astype(np.float64) * AOT_SCALE, label == CLEAR)
    sza = 90.0 - row["sun_elevation"]
    out.update(
        sza=sza if 0 <= sza <= 90 else np.nan,
        sza_source="metadata:90-s2_view_sun_elevation" if 0 <= sza <= 90 else "out_of_range",
        cloud_fraction=float(np.isin(label, (THICK, THIN)).mean()),
        thin_cloud_fraction=float((label == THIN).mean()),
        shadow_fraction=float((label == SHADOW).mean()),
    )
    return out
