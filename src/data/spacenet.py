"""SpaceNet 2 and 7, labelled training releases only (plan 1.15, Q7). Secondary validation.

SN7 (raw/spacenet/train/<AOI>/images_masked/global_monthly_YYYY_MM_mosaic_<AOI>.tif, labels in
labels_match_pix/): the shift is time. Per AOI, the earliest `early_fraction` of months are
"early" (calibration side) and the rest "late" (stream side), as plan 2.9 describes.

SN2 (raw/spacenet/AOI_<n>_<City>_Train/...): the shift is the city. `calib_cities` are the
calibration side and the other cities the stream side.

The exact fractions and city choice are fixed in Phase 2 (2.9); the defaults here are
placeholders recorded in the config.
"""
from __future__ import annotations

import re
from pathlib import Path

import pandas as pd

_SN7 = re.compile(r"global_monthly_(\d{4})_(\d{2})_mosaic_(.+)\.tif$")
_SN2_CITY = re.compile(r"AOI_\d+_([A-Za-z]+)")


def index_sn7(raw_dir: Path, early_fraction: float = 1 / 3) -> pd.DataFrame:
    rows = []
    for tif in sorted(Path(raw_dir).rglob("images_masked/*.tif")):
        m = _SN7.search(tif.name)
        if not m:
            continue
        aoi = m.group(3)
        label = tif.parent.parent / "labels_match_pix" / tif.name.replace(".tif",
                                                                           "_Buildings.geojson")
        rows.append({"tile_id": f"sn7_{aoi}_{m.group(1)}_{m.group(2)}", "dataset": "spacenet7",
                     "aoi": aoi, "month": f"{m.group(1)}-{m.group(2)}", "image_path": str(tif),
                     "label_path": str(label) if label.exists() else None})
    df = pd.DataFrame(rows)
    if df.empty:
        return df
    rank = df.groupby("aoi")["month"].rank(method="first")
    n = df.groupby("aoi")["month"].transform("size")
    df["side"] = (rank <= (n * early_fraction).round()).map({True: "early", False: "late"})
    df["labelled"] = df["label_path"].notna()
    return df


def index_sn2(raw_dir: Path, calib_cities: tuple[str, ...] = ("Vegas",)) -> pd.DataFrame:
    rows = []
    for tif in sorted(Path(raw_dir).rglob("*.tif")):
        if "SN7" in str(tif) or "images_masked" in str(tif):
            continue
        m = _SN2_CITY.search(str(tif))
        if not m:
            continue
        city = m.group(1)
        rows.append({"tile_id": f"sn2_{tif.stem}", "dataset": "spacenet2", "city": city,
                     "product": tif.parent.name, "image_path": str(tif),
                     "side": "calib" if city in calib_cities else "stream"})
    return pd.DataFrame(rows)
