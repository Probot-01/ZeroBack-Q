"""Tiny synthetic copies of each dataset's on-disk layout, for tests only."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image

from data.sources import cloudsen12


def speckle(rng, shape, looks, mean=60.0):
    """Gamma speckle: CV = 1/sqrt(looks)."""
    return rng.gamma(looks, mean / looks, size=shape)


def make_cloudsen12(root: Path, n=(40, 8, 24), seed=0) -> None:
    rng = np.random.default_rng(seed)
    for split, k in zip(cloudsen12.SPLITS, n):
        d = root / split
        d.mkdir(parents=True, exist_ok=True)
        shape = (k, cloudsen12.SIZE, cloudsen12.SIZE)
        aot_level = rng.uniform(0.05, 0.6, k)
        for f in cloudsen12.FILES:
            if f == "metadata.csv":
                continue
            dtype = np.int8 if f.startswith("LABEL") else np.int16
            mm = np.memmap(d / f, dtype=dtype, mode="w+", shape=shape)
            if f == "L2A_AOT.dat":
                mm[:] = (aot_level[:, None, None] * 1000).astype(np.int16)
            elif f.startswith("LABEL"):
                lab = np.zeros(shape, np.int8)
                for i in range(k):
                    frac = rng.uniform(0, 0.9)
                    lab[i, : int(frac * cloudsen12.SIZE)] = rng.choice([1, 2])
                mm[:] = lab
            else:
                mm[:] = rng.integers(500, 3000, size=shape, dtype=np.int16)
            mm.flush()
        meta = pd.DataFrame({
            "index": range(k), "roi_id": [f"ROI_{split}_{i // 2:04d}" for i in range(k)],
            "s2_id_gee": [f"2019010{i % 9}T142031_x_T19FDF_{i}" for i in range(k)],
            "s2_id": [f"S2A_MSIL1C_2019010{i % 9}T142031_N0207_R010_T19FDF_20190212T191443"
                      for i in range(k)],
            "s2_date": ["2019-02-12T14:36:26Z"] * k,
            "s2_view_sun_elevation": rng.uniform(20, 70, k),
            "cloud_coverage": ["cloudy"] * k,
            "proj_centroid": ["POINT (-69.78 -49.00)"] * k,
        })
        meta.to_csv(d / "metadata.csv", index=False)


def _write_voc(path: Path, boxes, w, h) -> None:
    objs = "".join(f"<object><name>ship</name><bndbox><xmin>{b[0]}</xmin><ymin>{b[1]}</ymin>"
                   f"<xmax>{b[2]}</xmax><ymax>{b[3]}</ymax></bndbox></object>" for b in boxes)
    path.write_text(f"<annotation><folder>JPEGImages</folder><filename>{path.stem}.jpg</filename>"
                    f"<size><width>{w}</width><height>{h}</height><depth>3</depth></size>"
                    f"<segmented>0</segmented>{objs}</annotation>")


def _ship_image(rng, h, w, looks, inshore):
    img = speckle(rng, (h, w), looks)
    if inshore:  # bright land on the left third
        img[:, : w // 3] = speckle(rng, (h, w // 3), 2, mean=200)
    boxes = []
    for _ in range(rng.integers(1, 4)):
        x, y = rng.integers(w // 3 + 5, w - 20), rng.integers(5, h - 20)
        img[y:y + 10, x:x + 6] = 255
        boxes.append([int(x), int(y), int(x + 6), int(y + 10)])
    return np.clip(img, 0, 255).astype(np.uint8), boxes


def make_ssdd(root: Path, n_train=60, n_test=40, seed=0) -> None:
    rng = np.random.default_rng(seed)
    voc = root / "Official-SSDD-OPEN" / "BBox_SSDD" / "voc_style"
    k = 0
    for split, n in (("train", n_train), ("test", n_test)):
        (voc / f"JPEGImages_{split}").mkdir(parents=True, exist_ok=True)
        (voc / f"Annotations_{split}").mkdir(parents=True, exist_ok=True)
        for side in ("inshore", "offshore"):                 # the release has both splits
            (voc / f"JPEGImages_{split}_{side}").mkdir(parents=True, exist_ok=True)
        for _ in range(n):
            k += 1
            inshore = rng.random() < 0.2
            img, boxes = _ship_image(rng, 160, 200, looks=rng.choice([1, 2, 4, 8, 16]),
                                     inshore=inshore)
            name = f"{k:06d}"
            Image.fromarray(img).save(voc / f"JPEGImages_{split}" / f"{name}.jpg", quality=95)
            _write_voc(voc / f"Annotations_{split}" / f"{name}.xml", boxes, 200, 160)
            side = "inshore" if inshore else "offshore"
            Image.fromarray(img).save(voc / f"JPEGImages_{split}_{side}" / f"{name}.jpg")


def make_hrsid(root: Path, n_train=60, n_test=40, seed=0) -> None:
    rng = np.random.default_rng(seed)
    (root / "JPEGImages").mkdir(parents=True, exist_ok=True)
    (root / "annotations").mkdir(parents=True, exist_ok=True)
    inshore_imgs = []
    aid = 0
    for split, n, js in (("train", n_train, "train2017.json"), ("test", n_test, "test2017.json")):
        coco = {"images": [], "annotations": [], "categories": [{"id": 1, "name": "ship"}]}
        for i in range(n):
            scene = f"P{rng.integers(1, 15):04d}"
            x0 = 0 if split == "train" else 800
            name = f"{scene}_{x0}_{x0 + 800}_{i * 800}_{i * 800 + 800}"
            inshore = rng.random() < 0.2
            img, boxes = _ship_image(rng, 128, 128, looks=rng.choice([1, 2, 4, 8]), inshore=inshore)
            Image.fromarray(img).save(root / "JPEGImages" / f"{name}.jpg", quality=95)
            iid = len(coco["images"]) + (0 if split == "train" else 10000)
            coco["images"].append({"id": iid, "file_name": f"{name}.jpg", "height": 128,
                                   "width": 128})
            for b in boxes:
                aid += 1
                coco["annotations"].append({"id": aid, "image_id": iid, "category_id": 1,
                                            "bbox": [b[0], b[1], b[2] - b[0], b[3] - b[1]]})
            if inshore and split == "test":
                inshore_imgs.append({"id": iid, "file_name": f"{name}.jpg"})
        (root / "annotations" / js).write_text(json.dumps(coco))
    test = json.loads((root / "annotations" / "test2017.json").read_text())
    ins = {im["file_name"] for im in inshore_imgs}
    (root / "annotations" / "inshore_test.json").write_text(json.dumps(
        {"images": inshore_imgs, "annotations": []}))
    (root / "annotations" / "offshore_test.json").write_text(json.dumps(
        {"images": [im for im in test["images"] if im["file_name"] not in ins],
         "annotations": []}))


# ------------------------------------------------------------------------------- SpaceNet
def _write_tif(path: Path, arr, transform, crs) -> None:
    import rasterio

    path.parent.mkdir(parents=True, exist_ok=True)
    with rasterio.open(path, "w", driver="GTiff", height=arr.shape[1], width=arr.shape[2],
                       count=arr.shape[0], dtype=arr.dtype, transform=transform, crs=crs) as dst:
        dst.write(arr)


def _square(x0, y0, x1, y1):
    return {"type": "Polygon", "coordinates": [[[x0, y0], [x1, y0], [x1, y1], [x0, y1],
                                                 [x0, y0]]]}


def make_spacenet7(root: Path, n_aoi=10, n_months=6, size=32, seed=0) -> None:
    """SN7 train layout. Each image has a 10x10-pixel building at (4, 4) and its last 4 rows
    masked (alpha 0). One extra image per release has no label file."""
    from rasterio.transform import Affine

    rng = np.random.default_rng(seed)
    for a in range(n_aoi):
        aoi = f"L15-{a:04d}E-1204N_{a}_{a}_13"
        for k in range(n_months):
            name = f"global_monthly_2018_{k + 1:02d}_mosaic_{aoi}"
            arr = rng.integers(10, 250, (4, size, size)).astype(np.uint8)
            arr[3] = 255
            arr[:, -4:, :] = 0
            _write_tif(root / "train" / aoi / "images_masked" / f"{name}.tif", arr,
                       Affine(4.77, 0, 0, 0, -4.77, 0), "EPSG:3857")
            feats = [{"type": "Feature", "properties": {"Id": 1},
                      "geometry": _square(4, 4, 14, 14)}]
            lab = root / "train" / aoi / "labels_match_pix" / f"{name}_Buildings.geojson"
            lab.parent.mkdir(parents=True, exist_ok=True)
            lab.write_text(json.dumps({"type": "FeatureCollection", "features": feats}))
    extra = root / "train" / f"L15-0000E-1204N_0_0_13" / "images_masked" / \
        "global_monthly_2019_01_mosaic_L15-0000E-1204N_0_0_13.tif"
    _write_tif(extra, np.ones((4, size, size), np.uint8), Affine(4.77, 0, 0, 0, -4.77, 0),
               "EPSG:3857")


SN2_CITIES = {"Vegas": (2, -115.30, 36.20), "Paris": (3, 2.30, 48.85),
              "Khartoum": (5, 32.50, 15.55)}
SN2_STEP = 0.002  # chip width in degrees (about 200 m, as in the release)


def make_spacenet2(root: Path, grid=6, size=20, product="RGB-PanSharpen", seed=0) -> None:
    """SN2 train layout: per city a grid x grid of touching chips. Each chip has a building
    covering its top-left quarter, except chip img1 (empty label file) and the first column
    of each chip set to 0 (no data)."""
    from rasterio.transform import from_origin

    rng = np.random.default_rng(seed)
    px = SN2_STEP / size
    for city, (n, lon0, lat0) in SN2_CITIES.items():
        d = root / f"AOI_{n}_{city}_Train"
        for i in range(grid * grid):
            num = i + 1
            left, top = lon0 + (i % grid) * SN2_STEP, lat0 - (i // grid) * SN2_STEP
            arr = rng.integers(100, 2000, (3, size, size)).astype(np.uint16)
            arr[:, :, 0] = 0
            _write_tif(d / product / f"{product}_AOI_{n}_{city}_img{num}.tif", arr,
                       from_origin(left, top, px, px), "EPSG:4326")
            feats = [] if num == 1 else [{"type": "Feature", "properties": {},
                                          "geometry": _square(left, top - SN2_STEP / 2,
                                                              left + SN2_STEP / 2, top)}]
            lab = d / "geojson" / "buildings" / f"buildings_AOI_{n}_{city}_img{num}.geojson"
            lab.parent.mkdir(parents=True, exist_ok=True)
            lab.write_text(json.dumps({"type": "FeatureCollection", "features": feats}))
