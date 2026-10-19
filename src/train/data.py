"""Training inputs from the M1 data pipeline (plan 1.5).

What training reads from data/<dataset>/:
  splits.json   roles per tile_id: train (the FP32 training pool), official_val, val_stream,
                test, official_holdout. The validation stream is never trained on (P20).
  norm.json     per-band mean/std from the training pool (P10). Used by the U-Net only; YOLOv8
                keeps the Ultralytics fixed /255 input scaling (see models.preprocess_spec).
  tiles.parquet bin labels per tile (bin_aot, bin_sza or bin_clutter) for per-bin metrics.

Image and label paths are rebuilt from the raw folder with the dataset's own indexer, so the
same data/ folder works on any machine. Tiles are joined by tile_id.

SpaceNet 2 and 7 (plan 1.15, trained in 2.9) use roles train/val/test, masks from
<prepared_dir>/masks/<tile_id>.png with 255 as no data (read here as IGNORE_INDEX), RGB input
(3 bands, from norm.json), and the `side` (calib or stream) and `condition` columns of
tiles.parquet as their groups for per-group metrics.
"""
from __future__ import annotations

import json
import os
import shutil
from pathlib import Path

import numpy as np
import pandas as pd

from data import sources, spacenet
from data.sources import cloudsen12, sen1floods11

# Validation role per dataset: the official validation split where one exists, otherwise the
# validation stream (SSDD and HRSID publish no validation split).
VAL_ROLE = {"sen1floods11": "official_val", "cloudsen12": "official_val",
            "ssdd": "val_stream", "hrsid": "val_stream",
            "spacenet7": "val", "spacenet2": "val"}
BIN_COLUMNS = {"optical": ["bin_aot", "bin_sza"], "sar": ["bin_clutter"],
               "spacenet": ["side", "condition"]}


def kind(dataset: str) -> str:
    """Which BIN_COLUMNS group a dataset's per-bin metrics use."""
    return "spacenet" if dataset in spacenet.DATASETS else sources.get(dataset)["kind"]


def load_json(path: Path) -> dict:
    return json.loads(Path(path).read_text())


def tile_table(dataset: str, data_cfg: dict) -> pd.DataFrame:
    """One row per tile: the raw index joined with roles (splits.json) and bins (tiles.parquet)."""
    out_dir = Path(data_cfg["out_dir"])
    if dataset in spacenet.DATASETS:
        return _spacenet_table(dataset, data_cfg)
    idx = sources.get(dataset)["index"](data_cfg)
    splits = load_json(out_dir / "splits.json")
    role = {t: r for r, ids in splits["roles"].items() for t in ids}
    idx["role"] = idx["tile_id"].map(role)
    missing = idx["role"].isna().sum()
    if missing:
        raise ValueError(f"{dataset}: {missing} raw tiles are not in splits.json; rerun "
                         "`data.cli splits` or check raw_dir")
    tiles = out_dir / "tiles.parquet"
    if tiles.exists():
        cols = [c for c in pd.read_parquet(tiles, columns=None).columns if c.startswith("bin_")]
        if cols:
            b = pd.read_parquet(tiles, columns=["tile_id", *cols])
            idx = idx.merge(b, on="tile_id", how="left")
    return idx.reset_index(drop=True)


def _spacenet_table(dataset: str, data_cfg: dict) -> pd.DataFrame:
    """SpaceNet: the raw index (image and label paths on this machine) joined with role, side
    and condition from tiles.parquet; masks are looked up in <prepared_dir>/masks."""
    out_dir = Path(data_cfg["out_dir"])
    idx, _ = spacenet.index(dataset, data_cfg)
    t = pd.read_parquet(out_dir / "tiles.parquet", columns=["tile_id", "role", "side",
                                                             "condition", "height", "width"])
    idx = idx.drop(columns=[c for c in ("side", "condition") if c in idx]).merge(
        t, on="tile_id", how="left")
    missing = idx["role"].isna().sum()
    if missing:
        raise ValueError(f"{dataset}: {missing} raw tiles are not in tiles.parquet; rerun "
                         "`data.cli all` or check raw_dir")
    sp = load_json(out_dir / "splits.json")
    role = {t: r for r, ids in sp["roles"].items() for t in ids}
    if idx["tile_id"].map(role).ne(idx["role"]).any():
        raise ValueError(f"{dataset}: tiles.parquet and splits.json disagree on roles")
    masks = Path(data_cfg["prepared_dir"]) / "masks"
    idx["mask_path"] = [str(masks / f"{t}.png") for t in idx["tile_id"]]
    return idx.reset_index(drop=True)


def roles(df: pd.DataFrame, *names: str) -> pd.DataFrame:
    return df[df["role"].isin(names)].reset_index(drop=True)


# ------------------------------------------------------------------------- segmentation
SEG_CLASSES = {"cloudsen12": 4, "sen1floods11": 2,   # CloudSEN12: clear/thick/thin/shadow
               "spacenet7": 2, "spacenet2": 2}       # SpaceNet: background/building
IGNORE_INDEX = -1                                     # Sen1Floods11 no-data label
SIZE_MULTIPLE = 32   # U-Net input sides must divide by 32 (SN7 has 1023-pixel sides, SN2 650)


def read_seg(dataset: str, row: dict, data_cfg: dict) -> tuple[np.ndarray, np.ndarray]:
    """(bands, H, W) float32 and (H, W) int64 label, -1 = ignore. Bands: 13 L1C reflectance
    x 10000 (CloudSEN12, Sen1Floods11) or 3 RGB as stored (SpaceNet, mask 255 -> -1)."""
    if dataset in spacenet.DATASETS:
        from PIL import Image
        x = spacenet.read_image(row)
        with Image.open(row["mask_path"]) as im:
            y = np.asarray(im, np.int64)
        y = np.where(y == spacenet.IGNORE, IGNORE_INDEX, y)
    elif dataset == "cloudsen12":
        x = cloudsen12.read_image(row, data_cfg)
        y = cloudsen12.read_label(row, data_cfg)
    elif dataset == "sen1floods11":
        x = sen1floods11.read_image(row)
        y = sen1floods11.read_label(row)
    else:
        raise KeyError(dataset)
    return np.asarray(x, np.float32), np.asarray(y, np.int64)


def normalise(x: np.ndarray, norm: dict) -> np.ndarray:
    """Fixed per-band constants from the training pool (P10); NaN pixels become 0 after."""
    mean = np.asarray(norm["mean"], np.float32)[:, None, None]
    std = np.asarray(norm["std"], np.float32)[:, None, None]
    z = (x - mean) / np.maximum(std, 1e-6)
    return np.nan_to_num(z, nan=0.0, posinf=0.0, neginf=0.0).astype(np.float32)


def pad_to_multiple(x: np.ndarray, y: np.ndarray, m: int = SIZE_MULTIPLE):
    """Pad the bottom and right edges up to a multiple of m: x with 0 (the training mean after
    normalise), y with IGNORE_INDEX, so padded pixels count in neither the loss nor mIoU.
    A no-op for CloudSEN12 and Sen1Floods11 (512 x 512)."""
    h, w = y.shape
    ph, pw = -h % m, -w % m
    if not (ph or pw):
        return x, y
    x = np.pad(x, ((0, 0), (0, ph), (0, pw)))
    y = np.pad(y, ((0, ph), (0, pw)), constant_values=IGNORE_INDEX)
    return x, y


def geometric_augment(x: np.ndarray, y: np.ndarray, rng: np.random.Generator):
    """Flips and 90-degree rotations only. No photometric or haze-like change (P12)."""
    if rng.random() < 0.5:
        x, y = x[:, :, ::-1], y[:, ::-1]
    if rng.random() < 0.5:
        x, y = x[:, ::-1, :], y[::-1, :]
    k = int(rng.integers(4))
    if k:
        x, y = np.rot90(x, k, axes=(1, 2)), np.rot90(y, k, axes=(0, 1))
    return np.ascontiguousarray(x), np.ascontiguousarray(y)


class SegTiles:
    """Map-style dataset of (x, y, index). x is normalised, y uses -1 for ignore."""

    def __init__(self, dataset: str, rows: pd.DataFrame, data_cfg: dict, norm: dict,
                 augment: bool = False, seed: int = 0):
        self.dataset, self.rows = dataset, rows.to_dict("records")
        self.data_cfg, self.norm, self.augment, self.seed = data_cfg, norm, augment, seed
        self.epoch = 0

    def __len__(self) -> int:
        return len(self.rows)

    def set_epoch(self, epoch: int) -> None:
        self.epoch = epoch

    def __getitem__(self, i: int):
        import torch
        x, y = read_seg(self.dataset, self.rows[i], self.data_cfg)
        x, y = pad_to_multiple(normalise(x, self.norm), y)
        if self.augment:   # seeded per (seed, epoch, tile) so a resumed run sees the same draws
            x, y = geometric_augment(x, y, np.random.default_rng((self.seed, self.epoch, i)))
        return torch.from_numpy(x), torch.from_numpy(y), i


# ---------------------------------------------------------------------------- detection
def _link_or_copy(src: Path, dst: Path) -> None:
    if dst.exists():
        return
    try:
        os.symlink(src, dst)
    except OSError:           # Windows without symlink rights
        shutil.copy2(src, dst)


def yolo_labels(boxes, w: int, h: int) -> str:
    """Ultralytics label text, one ship class (0): class cx cy w h, normalised to 0..1."""
    lines = []
    for x0, y0, x1, y1 in np.asarray(boxes, float).reshape(-1, 4):
        x0, x1 = np.clip([x0, x1], 0, w)
        y0, y1 = np.clip([y0, y1], 0, h)
        if x1 <= x0 or y1 <= y0:
            continue
        lines.append(f"0 {(x0 + x1) / 2 / w:.6f} {(y0 + y1) / 2 / h:.6f} "
                     f"{(x1 - x0) / w:.6f} {(y1 - y0) / h:.6f}")
    return "\n".join(lines) + ("\n" if lines else "")


def image_size(row: dict) -> tuple[int, int]:
    w, h = row.get("width"), row.get("height")
    if w and h and not (pd.isna(w) or pd.isna(h)):
        return int(w), int(h)
    from PIL import Image
    with Image.open(row["image_path"]) as im:
        return im.size


def export_yolo(dataset: str, df: pd.DataFrame, out: Path, val_role: str) -> Path:
    """Write the Ultralytics layout (images/ linked to raw, labels/ as text) and data.yaml.

    Only the training pool and the validation role are exported; test never enters training.
    """
    import yaml
    out = Path(out)
    for split, role in (("train", "train"), ("val", val_role)):
        (out / "images" / split).mkdir(parents=True, exist_ok=True)
        (out / "labels" / split).mkdir(parents=True, exist_ok=True)
        for row in roles(df, role).to_dict("records"):
            src = Path(row["image_path"])
            stem = row["tile_id"]
            _link_or_copy(src.resolve(), out / "images" / split / f"{stem}{src.suffix}")
            w, h = image_size(row)
            (out / "labels" / split / f"{stem}.txt").write_text(yolo_labels(row["boxes"], w, h))
    data_yaml = out / "data.yaml"
    data_yaml.write_text(yaml.safe_dump({"path": str(out.resolve()), "train": "images/train",
                                         "val": "images/val", "names": {0: "ship"}}))
    return data_yaml
