"""Segmentation metrics: mIoU and per-class IoU (proposal 12.1), accumulated over tiles."""
from __future__ import annotations

import numpy as np


class ConfusionMatrix:
    def __init__(self, n_classes: int, ignore_index: int | None = -1):
        self.n = n_classes
        self.ignore = ignore_index
        self.m = np.zeros((n_classes, n_classes), np.int64)

    def update(self, pred: np.ndarray, target: np.ndarray) -> None:
        pred, target = np.asarray(pred).reshape(-1), np.asarray(target).reshape(-1)
        keep = np.ones_like(target, bool) if self.ignore is None else target != self.ignore
        self.m += np.bincount(self.n * target[keep].astype(np.int64) + pred[keep],
                              minlength=self.n * self.n).reshape(self.n, self.n)

    def iou(self) -> np.ndarray:
        tp = np.diag(self.m).astype(float)
        denom = self.m.sum(0) + self.m.sum(1) - tp
        return np.where(denom > 0, tp / np.maximum(denom, 1), np.nan)

    def result(self) -> dict:
        iou = self.iou()
        return {"mIoU": float(np.nanmean(iou)), "IoU_per_class": iou.tolist()}


def tile_iou(pred: np.ndarray, target: np.ndarray, n_classes: int, ignore_index=-1) -> float:
    """mIoU of one tile, the unit the paired bootstrap resamples."""
    cm = ConfusionMatrix(n_classes, ignore_index)
    cm.update(pred, target)
    return cm.result()["mIoU"]
