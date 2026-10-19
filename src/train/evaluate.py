"""FP32 metrics on validation and per shift bin on test (plan 1.5 output), with the project's
own metric code (eval.detection, eval.segmentation) so FP32 and every quantized condition are
scored the same way.

metrics.json layout, per evaluated role:
  {"<role>": {"n_tiles": int, "all": {...metrics...},
              "bins": {"<bin column>": {"<bin label>": {"n_tiles": int, ...metrics...}}}}}
Detection metrics: mAP50, mAP50_95. Segmentation: mIoU, IoU_per_class, and per_tile_mIoU
(tile_id -> mIoU) for the paired bootstrap.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import torch

from eval import detection, segmentation

from . import data as tdata
from . import models


def _bin_groups(rows: pd.DataFrame, kind: str):
    for col in tdata.BIN_COLUMNS[kind]:
        if col not in rows:
            continue
        for label, idx in rows.groupby(rows[col].astype(str)).groups.items():
            if label in ("-1", "none", "nan", "None"):
                continue
            yield col, label, np.asarray(idx)


def eval_detection(model, rows: pd.DataFrame, imgsz: int, batch: int = 16) -> dict:
    rows = rows.reset_index(drop=True)
    images = [models.read_sar_rgb(p) for p in rows["image_path"]]
    preds = models.detect(model, images, imgsz, batch=batch)
    gts = [{"boxes": np.asarray(b, float).reshape(-1, 4),
            "labels": np.zeros(len(np.asarray(b).reshape(-1, 4)), int)} for b in rows["boxes"]]

    def score(ix):
        r = detection.evaluate([preds[i] for i in ix], [gts[i] for i in ix], classes=[0])
        return {"n_tiles": int(len(ix)), "mAP50": r["mAP50"], "mAP50_95": r["mAP50_95"]}

    out = {"n_tiles": len(rows), "all": score(np.arange(len(rows))), "bins": {}}
    for col, label, ix in _bin_groups(rows, "sar"):
        out["bins"].setdefault(col, {})[label] = score(ix)
    return out


def eval_segmentation(model, dataset: str, rows: pd.DataFrame, data_cfg: dict, norm: dict,
                      batch: int = 8) -> dict:
    rows = rows.reset_index(drop=True)
    n_cls = tdata.SEG_CLASSES[dataset]
    ds = tdata.SegTiles(dataset, rows, data_cfg, norm, augment=False)
    loader = torch.utils.data.DataLoader(ds, batch_size=batch, shuffle=False)
    per_tile = []
    for x, y, _ in loader:
        p = models.segment(model, x).numpy()
        for pi, yi in zip(p, y.numpy()):
            cm = segmentation.ConfusionMatrix(n_cls, tdata.IGNORE_INDEX)
            cm.update(pi, yi)
            per_tile.append(cm.m)

    def score(ix):
        cm = segmentation.ConfusionMatrix(n_cls, tdata.IGNORE_INDEX)
        cm.m = np.sum([per_tile[i] for i in ix], axis=0)
        return {"n_tiles": int(len(ix)), **cm.result()}

    out = {"n_tiles": len(rows), "all": score(np.arange(len(rows))), "bins": {},
           "per_tile_mIoU": dict(zip(rows["tile_id"], (_tile_miou(m) for m in per_tile)))}
    for col, label, ix in _bin_groups(rows, tdata.kind(dataset)):
        out["bins"].setdefault(col, {})[label] = score(ix)
    return out


def _tile_miou(m: np.ndarray) -> float:
    tp = np.diag(m).astype(float)
    denom = m.sum(0) + m.sum(1) - tp
    iou = np.where(denom > 0, tp / np.maximum(denom, 1), np.nan)
    return float(np.nanmean(iou)) if np.isfinite(iou).any() else float("nan")


def evaluate(model, family: str, dataset: str, table: pd.DataFrame, data_cfg: dict,
             preprocess: dict, norm: dict | None, roles: list[str]) -> dict:
    res = {}
    for role in roles:
        rows = tdata.roles(table, role)
        if rows.empty:
            continue
        if family == "yolov8":
            res[role] = eval_detection(model, rows, preprocess["imgsz"])
        else:
            res[role] = eval_segmentation(model, dataset, rows, data_cfg, norm)
    return res
