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
        if split == "test":
            for side in ("inshore", "offshore"):
                (voc / f"JPEGImages_test_{side}").mkdir(parents=True, exist_ok=True)
        for _ in range(n):
            k += 1
            inshore = rng.random() < 0.2
            img, boxes = _ship_image(rng, 160, 200, looks=rng.choice([1, 2, 4, 8, 16]),
                                     inshore=inshore)
            name = f"{k:06d}"
            Image.fromarray(img).save(voc / f"JPEGImages_{split}" / f"{name}.jpg", quality=95)
            _write_voc(voc / f"Annotations_{split}" / f"{name}.xml", boxes, 200, 160)
            if split == "test":
                side = "inshore" if inshore else "offshore"
                Image.fromarray(img).save(voc / f"JPEGImages_test_{side}" / f"{name}.jpg")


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
