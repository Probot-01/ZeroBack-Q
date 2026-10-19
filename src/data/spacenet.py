"""SpaceNet 2 and 7, labelled training releases only (plan 1.15, Q7, D6). Secondary validation.

Neither dataset is binned by severity (methodology §3). The shift is the condition the plan
names in 2.9:

  spacenet7  time. Per AOI, the earliest `early_fraction` of its months are the calibration
             side and the later months the stream side.
  spacenet2  city. `calib_cities` are the calibration side and the other cities the stream side.

The public test releases have no labels, so the splits are made inside the labelled training
release ("splits within labelled data", 1.15):

  spacenet7  whole AOIs go to train, val or test (AOIs are separate areas, so no overlap).
  spacenet2  within each city, spatial blocks of `block_deg` degrees go to train, val or test,
             so every city has test tiles and neighbouring chips stay together.

Roles: `train` (FP32 training pool and the only calibration pool, P8/P10), `val` (FP32 model
selection only) and `test`. The Phase 3 evaluation (3.4) reads test tiles only: the stream set
is test tiles on the stream side, the control set is test tiles on the calibration side, so a
quantization gap that grows from control to stream can be put down to the shift.

Masks are written to <prepared_dir>/masks/<tile_id>.png: 0 background, 1 building,
255 no-data (pixels the release masked out), to be ignored in the loss and in mIoU.
"""
from __future__ import annotations

import json
import re
from pathlib import Path

import numpy as np
import pandas as pd

from common.seeding import rng

DATASETS = ("spacenet7", "spacenet2")
IGNORE = 255

_SN7 = re.compile(r"global_monthly_(\d{4})_(\d{2})_mosaic_(.+)\.tif$")
_SN2 = re.compile(r"AOI_\d+_([A-Za-z]+)_img(\d+)\.tif$")

# Folders kept when a tarball is extracted; everything else in it is skipped.
KEEP = {"spacenet7": ("/images_masked/", "/labels_match_pix/"),
        "spacenet2": ("/geojson/buildings/", "/summaryData/")}


def keep_member(dataset: str, name: str, product: str = "RGB-PanSharpen") -> bool:
    keep = KEEP[dataset] + ((f"/{product}/",) if dataset == "spacenet2" else ())
    return any(k in "/" + name for k in keep)


# ----------------------------------------------------------------------------- index
def index_sn7(raw_dir: Path, early_fraction: float = 1 / 3) -> tuple[pd.DataFrame, dict]:
    rows, unlabelled = [], []
    for tif in sorted(Path(raw_dir).rglob("images_masked/*.tif")):
        m = _SN7.search(tif.name)
        if not m:
            continue
        label = tif.parent.parent / "labels_match_pix" / tif.name.replace(".tif",
                                                                           "_Buildings.geojson")
        if not label.exists():
            unlabelled.append(tif.name)
            continue
        aoi = m.group(3)
        rows.append({"tile_id": f"sn7_{aoi}_{m.group(1)}_{m.group(2)}", "dataset": "spacenet7",
                     "aoi": aoi, "condition": f"{m.group(1)}-{m.group(2)}",
                     "image_path": str(tif), "label_path": str(label)})
    df = pd.DataFrame(rows)
    info = {"unlabelled_images_skipped": len(unlabelled), "examples": unlabelled[:10]}
    if df.empty:
        return df, info
    df["month_rank"] = df.groupby("aoi")["condition"].rank(method="first").astype(int)
    df["n_months"] = df.groupby("aoi")["condition"].transform("size")
    n_early = (df["n_months"] * early_fraction).round().clip(lower=1)
    df["side"] = np.where(df["month_rank"] <= n_early, "calib", "stream")
    df["scene_unit"] = df["aoi"]
    return df.reset_index(drop=True), info


def index_sn2(raw_dir: Path, calib_cities, product: str = "RGB-PanSharpen",
              block_deg: float = 0.01) -> tuple[pd.DataFrame, dict]:
    import rasterio

    rows, unlabelled = [], []
    for tif in sorted(Path(raw_dir).rglob(f"{product}/*.tif")):
        m = _SN2.search(tif.name)
        if not m:
            continue
        city, num = m.group(1), m.group(2)
        aoi_dir = tif.parent.parent
        label = aoi_dir / "geojson" / "buildings" / \
            tif.name.replace(f"{product}_", "buildings_").replace(".tif", ".geojson")
        if not label.exists():
            unlabelled.append(tif.name)
            continue
        with rasterio.open(tif) as src:
            b = src.bounds
        rows.append({"tile_id": f"sn2_{city}_img{num}", "dataset": "spacenet2", "city": city,
                     "condition": city, "product": product, "image_path": str(tif),
                     "label_path": str(label), "bbox": [b.left, b.bottom, b.right, b.top]})
    df = pd.DataFrame(rows)
    info = {"unlabelled_images_skipped": len(unlabelled), "examples": unlabelled[:10]}
    if df.empty:
        return df, info
    missing = sorted(set(calib_cities) - set(df["city"]))
    if missing:
        raise ValueError(f"calib_cities {missing} not found; cities present: "
                         f"{sorted(df['city'].unique())}")
    df["side"] = np.where(df["city"].isin(list(calib_cities)), "calib", "stream")
    cx = df["bbox"].map(lambda v: (v[0] + v[2]) / 2)
    cy = df["bbox"].map(lambda v: (v[1] + v[3]) / 2)
    df["scene_unit"] = (df["city"] + "_b" + np.floor(cx / block_deg).astype(int).astype(str) +
                        "_" + np.floor(cy / block_deg).astype(int).astype(str))
    return df.reset_index(drop=True), info


def index(dataset: str, cfg: dict) -> tuple[pd.DataFrame, dict]:
    raw = Path(cfg["raw_dir"])
    if dataset == "spacenet7":
        return index_sn7(raw, cfg.get("early_fraction", 1 / 3))
    return index_sn2(raw, tuple(cfg.get("calib_cities", ["Vegas"])),
                     cfg.get("product", "RGB-PanSharpen"), cfg.get("block_deg", 0.01))


# ------------------------------------------------------------------------ image and mask
def read_image(row: dict) -> np.ndarray:
    """(3, H, W) RGB as float32, values as stored (SN7 uint8, SN2 uint16)."""
    import rasterio

    with rasterio.open(row["image_path"]) as src:
        return src.read([1, 2, 3]).astype(np.float32)


def valid_mask(row: dict) -> np.ndarray:
    """True where the release has data. SN7: alpha band > 0. SN2: any band > 0."""
    import rasterio

    with rasterio.open(row["image_path"]) as src:
        if row["dataset"] == "spacenet7" and src.count >= 4:
            return src.read(4) > 0
        return (src.read() > 0).any(0)


def _shapes(label_path: str) -> list:
    from shapely.geometry import shape
    from shapely import force_2d

    feats = json.loads(Path(label_path).read_text()).get("features", [])
    out = []
    for f in feats:
        g = f.get("geometry")
        if not g:
            continue
        geom = force_2d(shape(g))
        if not geom.is_empty and geom.geom_type in ("Polygon", "MultiPolygon"):
            out.append(geom)
    return out


def rasterize(row: dict) -> tuple[np.ndarray, int]:
    """Building mask {0, 1, 255} in the image grid, and the number of building polygons.

    SN7 labels_match_pix are in pixel coordinates; SN2 geojson is in the image CRS (lon/lat).
    """
    import rasterio
    from rasterio.features import rasterize as rio_rasterize
    from rasterio.transform import Affine

    with rasterio.open(row["image_path"]) as src:
        h, w = src.height, src.width
        transform = Affine.identity() if row["dataset"] == "spacenet7" else src.transform
    geoms = _shapes(row["label_path"])
    mask = np.zeros((h, w), np.uint8)
    if geoms:
        mask = rio_rasterize([(g, 1) for g in geoms], out_shape=(h, w), transform=transform,
                             fill=0, dtype="uint8")
    mask[~valid_mask(row)] = IGNORE
    return mask, len(geoms)


def prepare(dataset: str, cfg: dict, progress: bool = True) -> tuple[pd.DataFrame, dict]:
    """Index the labelled tiles, write masks, and record per-tile label statistics."""
    from PIL import Image

    df, info = index(dataset, cfg)
    if df.empty:
        raise RuntimeError(f"{dataset}: no labelled tiles found under {cfg['raw_dir']}")
    mask_dir = Path(cfg["prepared_dir"]) / "masks"
    mask_dir.mkdir(parents=True, exist_ok=True)
    stats = []
    for i, row in enumerate(df.to_dict("records")):
        path = mask_dir / f"{row['tile_id']}.png"
        mask, n = rasterize(row)
        Image.fromarray(mask).save(path)
        valid = mask != IGNORE
        stats.append({"mask_path": str(path), "height": mask.shape[0], "width": mask.shape[1],
                      "n_buildings": n, "nodata_fraction": float(1 - valid.mean()),
                      "building_fraction": float((mask == 1).sum() / max(valid.sum(), 1))})
        if progress and (i + 1) % 200 == 0:
            print(f"  {dataset}: masks {i + 1}/{len(df)}", flush=True)
    df = df.join(pd.DataFrame(stats, index=df.index))
    report = {"dataset": dataset, "n_tiles": len(df), **info,
              "per_condition": df["condition"].value_counts().sort_index().to_dict(),
              "per_side": df["side"].value_counts().to_dict(),
              "tiles_without_buildings": int((df["n_buildings"] == 0).sum()),
              "nodata_fraction_mean": float(df["nodata_fraction"].mean()),
              "mask_values": {"0": "background", "1": "building", str(IGNORE): "no data"}}
    if dataset == "spacenet7":
        report["n_aoi"] = int(df["aoi"].nunique())
        report["months_per_aoi"] = {"min": int(df["n_months"].min()),
                                    "max": int(df["n_months"].max())}
    return df, report


# ---------------------------------------------------------------------------- splits
def build_splits(dataset: str, df: pd.DataFrame, cfg: dict) -> tuple[pd.DataFrame, dict]:
    """Assign whole scene units (SN7 AOI, SN2 spatial block) to test, val and train."""
    sp = cfg.get("splits", {})
    f_test, f_val, seed = sp.get("test_fraction", 0.2), sp.get("val_fraction", 0.1), \
        sp.get("seed", 0)
    g = rng(seed)
    df = df.copy()
    df["split"] = "train"
    # SN7 is split over all AOIs; SN2 within each city so every city has test tiles.
    groups = df.groupby("city") if dataset == "spacenet2" else [("all", df)]
    for _, sub in groups:
        units = sub.groupby("scene_unit").size().sort_index()
        order = g.permutation(units.index.to_numpy())
        total, n = 0, units.sum()
        for u in order:
            if total < f_test * n - 1e-9:
                df.loc[df["scene_unit"] == u, "split"] = "test"
            elif total < (f_test + f_val) * n - 1e-9:
                df.loc[df["scene_unit"] == u, "split"] = "val"
            else:
                break
            total += units[u]
    df["split_role"] = df["split"]
    df["role"] = df["split"]
    test = df["role"] == "test"
    splits = {
        "dataset": dataset,
        "official_splits": "none: the public test release has no labels, so the labelled "
                           "training release is split here (1.15)",
        "roles": {r: sorted(df.loc[df["role"] == r, "tile_id"]) for r in
                  ("train", "val", "test")},
        "eval_sets": {"stream": sorted(df.loc[test & (df["side"] == "stream"), "tile_id"]),
                      "control": sorted(df.loc[test & (df["side"] == "calib"), "tile_id"])},
        "shift": "month (early months calibrate, later months stream)" if dataset == "spacenet7"
                 else "city (calib_cities calibrate, the other cities stream)",
        "calib_side": cfg.get("calib_cities") if dataset == "spacenet2"
                      else f"earliest {cfg.get('early_fraction', 1 / 3):.4g} of months per AOI",
        "scene_unit_rule": "AOI" if dataset == "spacenet7"
                           else f"{cfg.get('block_deg', 0.01)} degree block within a city",
        "seed": seed, "test_fraction": f_test, "val_fraction": f_val,
        "counts": df["role"].value_counts().to_dict(),
        "counts_by_side": pd.crosstab(df["role"], df["side"]).to_dict(orient="index"),
        "counts_by_condition": pd.crosstab(df["condition"], df["role"]).to_dict(orient="index"),
    }
    if dataset == "spacenet7":
        splits["aois"] = {r: sorted(df.loc[df["role"] == r, "aoi"].unique()) for r in
                          ("train", "val", "test")}
    return df, splits


def overlap_report(dataset: str, df: pd.DataFrame) -> dict:
    rep: dict = {"dataset": dataset, "pairs": {}}
    for a, b in (("train", "val"), ("train", "test"), ("val", "test")):
        sa = set(df.loc[df["role"] == a, "scene_unit"])
        sb = set(df.loc[df["role"] == b, "scene_unit"])
        rep["pairs"][f"{a}|{b}"] = {"shared_scene_units": len(sa & sb)}
    if dataset == "spacenet2":
        rep["test_chips_touching_train"] = _touching(df, "test", "train")
        rep["val_chips_touching_train"] = _touching(df, "val", "train")
        rep["note"] = ("Blocks are split whole, so only chips on a block edge can touch a chip "
                       "of another split.")
    else:
        rep["note"] = "SN7 AOIs are separate areas; whole AOIs are split, so nothing is shared."
    return rep


def _touching(df: pd.DataFrame, a: str, b: str) -> dict:
    """Chips of role a whose footprint touches a chip of role b (grid lookup, same city)."""
    w = df["bbox"].map(lambda v: v[2] - v[0]).median()
    h = df["bbox"].map(lambda v: v[3] - v[1]).median()
    key = lambda r: (r["city"], round(r["bbox"][0] / w), round(r["bbox"][1] / h))
    cells_b = {key(r) for r in df[df["role"] == b].to_dict("records")}
    rows_a = df[df["role"] == a].to_dict("records")
    n = 0
    for r in rows_a:
        c, x, y = key(r)
        if any((c, x + dx, y + dy) in cells_b for dx in (-1, 0, 1) for dy in (-1, 0, 1)):
            n += 1
    return {f"tiles_in_{a}": n, "of": len(rows_a)}


# ----------------------------------------------------------------------- calibration
SIZES = (128, 256, 512, 1024)


def build_calibration(dataset: str, df: pd.DataFrame, cfg: dict) -> dict:
    """Calibration tiles: training pool, calibration side only, seeded draw (P8).

    SpaceNet has no severity value, so the calibration side itself is the low-shift part.
    The draw is one seeded permutation; smaller sizes in the size check are its prefixes.
    """
    c = cfg.get("calib", {})
    pool = df[(df["role"] == "train") & (df["side"] == "calib")].sort_values("tile_id")
    order = rng(c.get("seed", 0)).permutation(pool["tile_id"].to_numpy()).tolist()
    n = min(c.get("max_size", 512), len(order))
    ids = order[:n]

    def comp(sel):
        sub = df[df["tile_id"].isin(sel)]
        out = {"n": len(sub), "per_condition": sub["condition"].value_counts().sort_index()
               .to_dict(), "building_fraction_mean": float(sub["building_fraction"].mean())}
        if dataset == "spacenet7":
            out["n_aoi"] = int(sub["aoi"].nunique())
        return out

    out = {"dataset": dataset, "pool": "training split, calibration side", "pool_size": len(pool),
           "status": "ok" if n else "not built: empty pool", "size": n,
           "size_rule": f"min({c.get('max_size', 512)}, pool size)", "seed": c.get("seed", 0),
           "ids": ids, "composition": comp(ids),
           "training_composition": comp(df.loc[df["role"] == "train", "tile_id"])}
    out["size_check"] = {str(m): ({"ids": order[:m], "composition": comp(order[:m])}
                                  if m <= len(order) else "not available (pool too small)")
                         for m in SIZES}
    return out


def norm_pool(df: pd.DataFrame) -> list[dict]:
    return df[df["role"] == "train"].to_dict("records")


def norm_valid(row: dict, x: np.ndarray) -> np.ndarray:
    return valid_mask(row).reshape(-1)
