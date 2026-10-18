"""Detection metrics: mAP@50 and mAP@[0.5:0.95] (proposal 12.1), COCO-style.

Per class: detections from all images sorted by score, greedily matched to the highest-IoU
unmatched ground truth at each IoU threshold, precision made monotone, and AP taken as the
mean precision at 101 recall points (COCO). Boxes are xyxy in pixels.
"""
from __future__ import annotations

import numpy as np

IOU_THRESHOLDS = np.round(np.arange(0.5, 0.96, 0.05), 2)


def box_iou(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    a = np.asarray(a, float).reshape(-1, 4)
    b = np.asarray(b, float).reshape(-1, 4)
    ix0 = np.maximum(a[:, None, 0], b[None, :, 0])
    iy0 = np.maximum(a[:, None, 1], b[None, :, 1])
    ix1 = np.minimum(a[:, None, 2], b[None, :, 2])
    iy1 = np.minimum(a[:, None, 3], b[None, :, 3])
    inter = np.clip(ix1 - ix0, 0, None) * np.clip(iy1 - iy0, 0, None)
    area_a = (a[:, 2] - a[:, 0]) * (a[:, 3] - a[:, 1])
    area_b = (b[:, 2] - b[:, 0]) * (b[:, 3] - b[:, 1])
    union = area_a[:, None] + area_b[None, :] - inter
    return np.where(union > 0, inter / np.maximum(union, 1e-12), 0.0)


def match_image(pred_boxes, pred_scores, gt_boxes, thr: float) -> np.ndarray:
    """True-positive flag per prediction (in input order) at one IoU threshold."""
    order = np.argsort(-np.asarray(pred_scores), kind="stable")
    tp = np.zeros(len(order), bool)
    if len(gt_boxes) == 0 or len(order) == 0:
        return tp
    iou = box_iou(np.asarray(pred_boxes)[order], gt_boxes)
    used = np.zeros(len(gt_boxes), bool)
    for r in range(len(order)):
        cand = np.where(~used, iou[r], -1.0)
        j = int(np.argmax(cand))
        if cand[j] >= thr:
            used[j] = True
            tp[order[r]] = True
    return tp


def average_precision(scores: np.ndarray, tp: np.ndarray, n_gt: int) -> float:
    if n_gt == 0:
        return float("nan")
    if len(scores) == 0:
        return 0.0
    order = np.argsort(-scores, kind="stable")
    tp = tp[order].astype(float)
    ctp, cfp = np.cumsum(tp), np.cumsum(1 - tp)
    recall = ctp / n_gt
    precision = ctp / np.maximum(ctp + cfp, 1e-12)
    precision = np.maximum.accumulate(precision[::-1])[::-1]
    rs = np.linspace(0, 1, 101)
    idx = np.searchsorted(recall, rs, side="left")
    return float(np.mean(np.where(idx < len(precision), precision[np.minimum(idx, len(precision) - 1)], 0.0)))


def evaluate(preds: list[dict], gts: list[dict], classes=None) -> dict:
    """preds[i]: {"boxes": (n,4), "scores": (n,), "labels": (n,)}; gts[i]: {"boxes", "labels"}."""
    if classes is None:
        classes = sorted({int(l) for g in gts for l in np.asarray(g["labels"]).reshape(-1)})
    ap = np.full((len(classes), len(IOU_THRESHOLDS)), np.nan)
    for ci, c in enumerate(classes):
        n_gt = 0
        scores, tps = [], [[] for _ in IOU_THRESHOLDS]
        for p, g in zip(preds, gts):
            pl, gl = np.asarray(p["labels"]).reshape(-1), np.asarray(g["labels"]).reshape(-1)
            pb = np.asarray(p["boxes"]).reshape(-1, 4)[pl == c]
            ps = np.asarray(p["scores"]).reshape(-1)[pl == c]
            gb = np.asarray(g["boxes"]).reshape(-1, 4)[gl == c]
            n_gt += len(gb)
            scores.append(ps)
            for ti, thr in enumerate(IOU_THRESHOLDS):
                tps[ti].append(match_image(pb, ps, gb, thr))
        s = np.concatenate(scores) if scores else np.zeros(0)
        for ti in range(len(IOU_THRESHOLDS)):
            ap[ci, ti] = average_precision(s, np.concatenate(tps[ti]) if tps[ti] else np.zeros(0, bool), n_gt)
    return {"mAP50": float(np.nanmean(ap[:, 0])), "mAP50_95": float(np.nanmean(ap)),
            "AP_per_class_50": dict(zip(map(int, classes), ap[:, 0].tolist()))}
