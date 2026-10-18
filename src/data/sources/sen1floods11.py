"""Sen1Floods11 hand-labelled chips (Bonafilia et al. 2020), v1.1 layout on gs://sen1floods11.

raw/sen1floods11/
  S2Hand/<Event>_<chip>_S2Hand.tif      13-band L1C, TOA x 10000, 512x512, EPSG:4326
  LabelHand/<Event>_<chip>_LabelHand.tif  -1 no data, 0 not water, 1 water
  splits/flood_handlabeled/flood_{train,valid,test,bolivia}_data.csv  (no header)
  Sen1Floods11_Metadata.geojson         per-event dates
  l2a/<tile_id>/{aot.tif,scl.tif,meta.json}   written by data.earthsearch or data.cdse (Collection-1 L2A)

The official splits are train / valid / test, plus the Bolivia event held out as its own split.
AOT, cloud mask (SCL) and solar zenith come from the matching Collection-1 L2A product, which
data.earthsearch (AWS mirror, default) or data.cdse fetches them; until then they are "missing_source".
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from ..shift import aot_over_clear

DATASET = "sen1floods11"
SPLIT_FILES = {"train": "flood_train_data.csv", "valid": "flood_valid_data.csv",
               "test": "flood_test_data.csv", "bolivia": "flood_bolivia_data.csv"}
# Event names in chip IDs vs the metadata "location" field.
EVENT_ALIASES = {"Mekong": "Cambodia"}
BANDS = ("B1", "B2", "B3", "B4", "B5", "B6", "B7", "B8", "B8A", "B9", "B10", "B11", "B12")
# Sen2Cor scene classification: 3 cloud shadow, 8 cloud medium, 9 cloud high, 10 thin cirrus,
# 0 no data, 1 saturated/defective.
SCL_CLOUD = (8, 9, 10)
SCL_EXCLUDE = (0, 1, 3, 8, 9, 10)
AOT_SCALE = 0.001  # L2A AOT quantification value


def _event_dates(root: Path) -> dict[str, str]:
    gj = json.loads((root / "Sen1Floods11_Metadata.geojson").read_text())
    return {f["properties"]["location"]: f["properties"]["s2_date"].replace("/", "-")
            for f in gj["features"]}


def index(cfg: dict) -> pd.DataFrame:
    import rasterio

    root = Path(cfg["raw_dir"])
    dates = _event_dates(root)
    rows = []
    for split, fname in SPLIT_FILES.items():
        path = root / "splits" / "flood_handlabeled" / fname
        if not path.exists():
            continue
        for line in path.read_text().split():
            s1_name = line.split(",")[0]
            tile_id = s1_name.replace("_S1Hand.tif", "")
            event = tile_id.rsplit("_", 1)[0]
            s2 = root / "S2Hand" / f"{tile_id}_S2Hand.tif"
            with rasterio.open(s2) as r:
                b = r.bounds
                h, w = r.height, r.width
            rows.append({
                "tile_id": tile_id, "dataset": DATASET, "split": split,
                "scene_id": event, "group": event, "sensor": "Sentinel-2 MSI",
                "sensor_source": "dataset", "date": dates.get(EVENT_ALIASES.get(event, event)),
                "lon": (b.left + b.right) / 2, "lat": (b.bottom + b.top) / 2,
                "bbox": [b.left, b.bottom, b.right, b.top], "height": h, "width": w,
                "image_path": str(s2),
                "label_path": str(root / "LabelHand" / f"{tile_id}_LabelHand.tif"),
            })
    return pd.DataFrame(rows)


def read_image(row) -> np.ndarray:
    import rasterio
    with rasterio.open(row["image_path"]) as r:
        return r.read()  # (13, H, W)


def read_label(row) -> np.ndarray:
    import rasterio
    with rasterio.open(row["label_path"]) as r:
        return r.read(1)


def annotate(row, cfg: dict) -> dict:
    import rasterio

    label = read_label(row)
    valid = label >= 0
    n_valid = int(valid.sum())
    out = {"water_fraction": float((label == 1).sum() / n_valid) if n_valid else np.nan,
           "invalid_fraction": float(1 - n_valid / label.size)}
    l2a = Path(cfg["raw_dir"]) / "l2a" / row["tile_id"]
    if not (l2a / "meta.json").exists():
        out.update(aot_mean=np.nan, aot_std=np.nan, aot_clear_px=0,
                   aot_status="missing_source", sza=np.nan, sza_source="missing_source",
                   cloud_fraction=np.nan, product_id=None, processing_baseline=None,
                   l2a_nodata_fraction=np.nan, l2a_source=None)
        return out
    meta = json.loads((l2a / "meta.json").read_text())
    with rasterio.open(l2a / "scl.tif") as r:
        scl = r.read(1)
    with rasterio.open(l2a / "aot.tif") as r:
        aot = r.read(1).astype(np.float64) * AOT_SCALE
    clear = ~np.isin(scl, SCL_EXCLUDE)
    out.update(aot_over_clear(aot, clear))
    covered = scl != 0                       # 0 = outside the granule (chips on a granule edge)
    out.update(cloud_fraction=float(np.isin(scl, SCL_CLOUD).sum() / max(covered.sum(), 1)),
               l2a_nodata_fraction=float(1 - covered.mean()), l2a_source=meta.get("source"),
               sza=float(meta["mean_sun_zenith"]), sza_source="l2a_metadata",
               product_id=meta.get("product_id"),
               processing_baseline=meta.get("processing_baseline"))
    return out
