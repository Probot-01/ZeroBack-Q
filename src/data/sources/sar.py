"""SSDD (official release, Zhang et al. 2021) and HRSID (Wei et al. 2020) ship detection.

Neither dataset can be fetched by script (Google Drive / Baidu only), so the archives are
downloaded by hand and unpacked under raw/<dataset>/ (see docs/data/sources_and_storage.md).

SSDD, raw/ssdd/Official-SSDD-OPEN/BBox_SSDD/voc_style/:
  JPEGImages_{train,test}/, Annotations_{train,test}/ (Pascal VOC XML), and, where present,
  JPEGImages_test_{inshore,offshore}/ or Annotations_test_{inshore,offshore}/ giving the
  inshore/offshore split of the test set.

HRSID, raw/hrsid/:
  JPEGImages/*.jpg (800x800) and annotations/*.json (COCO). train/test come from the json whose
  name contains "train" or "test" (train_test2017.json is ignored). Inshore/offshore come from
  any json or folder whose name contains "inshore" or "offshore" (the separate inshore/offshore
  download). File names are P<source image>_<x0>_<x1>_<y0>_<y1>, so the source image is the
  scene used for overlap checks.

Sensor per image (plan 1.2): see data/sensor_check.py.
"""
from __future__ import annotations

import json
import re
import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np
import pandas as pd

from ..shift import clutter_cv


# ----------------------------------------------------------------------------------- shared
def read_gray(path: str) -> np.ndarray:
    from PIL import Image
    with Image.open(path) as im:
        return np.asarray(im.convert("L"))


def annotate(row, cfg: dict) -> dict:
    img = read_gray(row["image_path"])
    boxes = np.asarray(row["boxes"], float).reshape(-1, 4)
    inshore = None if pd.isna(row.get("inshore")) else bool(row["inshore"])
    out = clutter_cv(img, boxes, inshore, margin=cfg.get("box_margin_px", 4))
    out["n_objects"] = int(len(boxes))
    out["pixel_mean"] = float(img.mean())
    return out


# ------------------------------------------------------------------------------------- SSDD
def _voc_root(root: Path) -> Path:
    for cand in (root / "Official-SSDD-OPEN" / "BBox_SSDD" / "voc_style",
                 root / "BBox_SSDD" / "voc_style", root):
        if (cand / "Annotations_train").exists():
            return cand
    raise FileNotFoundError(f"no SSDD voc_style folder with Annotations_train under {root}")


def parse_voc(path: Path) -> dict:
    tree = ET.parse(path).getroot()
    boxes = []
    for obj in tree.iter("object"):
        bb = obj.find("bndbox")
        if bb is None:
            continue
        boxes.append([float(bb.findtext(k)) for k in ("xmin", "ymin", "xmax", "ymax")])
    extra = {el.tag: (el.text or "").strip() for el in tree
             if el.tag not in ("object", "size") and len(el) == 0}
    size = tree.find("size")
    w = int(size.findtext("width")) if size is not None else None
    h = int(size.findtext("height")) if size is not None else None
    return {"boxes": boxes, "width": w, "height": h, "fields": extra}


def _names_in(d: Path) -> set[str]:
    return {p.stem for p in d.iterdir()} if d.exists() else set()


def index_ssdd(cfg: dict) -> pd.DataFrame:
    voc = _voc_root(Path(cfg["raw_dir"]))
    inshore, offshore = set(), set()
    for split in ("train", "test"):     # the release ships both splits' inshore/offshore folders
        inshore |= _names_in(voc / f"JPEGImages_{split}_inshore") | _names_in(voc / f"Annotations_{split}_inshore")
        offshore |= _names_in(voc / f"JPEGImages_{split}_offshore") | _names_in(voc / f"Annotations_{split}_offshore")
    rows = []
    for split in ("train", "test"):
        for xml in sorted((voc / f"Annotations_{split}").glob("*.xml")):
            a = parse_voc(xml)
            img = voc / f"JPEGImages_{split}" / f"{xml.stem}.jpg"
            flag = True if xml.stem in inshore else False if xml.stem in offshore else None
            rows.append({
                "tile_id": f"ssdd_{xml.stem}", "dataset": "ssdd", "split": split,
                "scene_id": None, "group": None, "sensor": a["fields"].get("sensor"),
                "sensor_source": "annotation" if a["fields"].get("sensor") else None,
                "height": a["height"], "width": a["width"], "image_path": str(img),
                "label_path": str(xml), "boxes": a["boxes"], "inshore": flag,
                "voc_fields": json.dumps(a["fields"], sort_keys=True),
            })
    return pd.DataFrame(rows)


# ------------------------------------------------------------------------------------ HRSID
_HRSID_NAME = re.compile(r"^(P\d+)_(\d+)_(\d+)_(\d+)_(\d+)$")


def _coco_boxes(coco: dict) -> dict[str, dict]:
    by_id = {im["id"]: im for im in coco["images"]}
    out = {Path(im["file_name"]).stem: {"image": im, "boxes": []} for im in coco["images"]}
    for ann in coco.get("annotations", []):
        im = by_id[ann["image_id"]]
        x, y, w, h = ann["bbox"]
        out[Path(im["file_name"]).stem]["boxes"].append([x, y, x + w, y + h])
    return out


def index_hrsid(cfg: dict) -> pd.DataFrame:
    root = Path(cfg["raw_dir"])
    jsons = sorted(root.rglob("*.json"))
    split_of: dict[str, str] = {}
    entries: dict[str, dict] = {}
    inshore, offshore = set(), set()
    for js in jsons:
        name = js.stem.lower()
        coco = json.loads(js.read_text())
        if "images" not in coco:
            continue
        stems = _coco_boxes(coco)
        if "inshore" in name:
            inshore |= set(stems)
        elif "offshore" in name:
            offshore |= set(stems)
        elif "train_test" in name:
            continue
        elif "train" in name or "test" in name:
            split = "train" if "train" in name else "test"
            for s, v in stems.items():
                split_of[s] = split
                entries[s] = v
    for d in root.rglob("*"):
        if d.is_dir() and "inshore" in d.name.lower():
            inshore |= {p.stem for p in d.glob("*.jpg")}
        elif d.is_dir() and "offshore" in d.name.lower():
            offshore |= {p.stem for p in d.glob("*.jpg")}
    images = {p.stem: p for p in root.rglob("*.jpg")
              if "inshore" not in str(p).lower() and "offshore" not in str(p).lower()}
    rows = []
    for stem in sorted(entries):
        im = entries[stem]["image"]
        m = _HRSID_NAME.match(stem)
        rows.append({
            "tile_id": f"hrsid_{stem}", "dataset": "hrsid", "split": split_of[stem],
            "scene_id": m.group(1) if m else None, "group": m.group(1) if m else None,
            "sensor": None, "sensor_source": None,
            "height": im.get("height"), "width": im.get("width"),
            "image_path": str(images.get(stem, "")), "label_path": None,
            "boxes": entries[stem]["boxes"],
            "inshore": True if stem in inshore else False if stem in offshore else None,
        })
    return pd.DataFrame(rows)
