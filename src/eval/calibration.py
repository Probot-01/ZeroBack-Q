"""Predictive-confidence calibration (proposal 12.3, Eqs. 55-57) and the temperature control.

`confidence` is the predicted probability of the predicted class (segmentation: per pixel;
detection: per detection), `correct` whether that prediction was right (detection: matched to a
ground-truth box at IoU >= 0.5).
"""
from __future__ import annotations

import numpy as np


def _bins(conf: np.ndarray, n_bins: int) -> np.ndarray:
    return np.minimum((conf * n_bins).astype(int), n_bins - 1)


def ece_mce(conf, correct, n_bins: int = 15) -> tuple[float, float]:
    """Eqs. (55)-(56), equal-width confidence bins."""
    conf, correct = np.asarray(conf, float), np.asarray(correct, float)
    b = _bins(conf, n_bins)
    ece, mce, n = 0.0, 0.0, len(conf)
    for m in range(n_bins):
        sel = b == m
        if not sel.any():
            continue
        gap = abs(correct[sel].mean() - conf[sel].mean())
        ece += sel.sum() / n * gap
        mce = max(mce, gap)
    return float(ece), float(mce)


def d_ece(conf, correct, geometry: np.ndarray, n_bins: int = 5) -> float:
    """Detection ECE: bins taken jointly over confidence and box geometry (Kueppers et al.).
    geometry: (n, g) normalised to [0, 1], e.g. cx, cy, w, h relative to the tile."""
    conf, correct = np.asarray(conf, float), np.asarray(correct, float)
    feats = np.column_stack([conf, np.clip(geometry, 0, 1)])
    keys = np.minimum((feats * n_bins).astype(int), n_bins - 1)
    _, inv = np.unique(keys, axis=0, return_inverse=True)
    inv = inv.reshape(-1)
    total = 0.0
    for k in np.unique(inv):
        sel = inv == k
        total += sel.sum() / len(conf) * abs(correct[sel].mean() - conf[sel].mean())
    return float(total)


def brier(prob, onehot) -> float:
    """Eq. (57); for multi-class, summed over classes then averaged over samples."""
    prob, onehot = np.asarray(prob, float), np.asarray(onehot, float)
    d = (prob - onehot) ** 2
    return float(d.sum(axis=-1).mean() if d.ndim > 1 else d.mean())


def nll(prob_true_class, eps: float = 1e-12) -> float:
    return float(-np.log(np.clip(np.asarray(prob_true_class, float), eps, 1)).mean())


def softmax(logits: np.ndarray, t: float = 1.0) -> np.ndarray:
    z = logits / t
    z = z - z.max(axis=-1, keepdims=True)
    e = np.exp(z)
    return e / e.sum(axis=-1, keepdims=True)


def fit_temperature(logits: np.ndarray, labels: np.ndarray, kind: str = "softmax") -> float:
    """Temperature minimising NLL on the clean validation set (control in proposal 12.3)."""
    from scipy.optimize import minimize_scalar

    logits = np.asarray(logits, float)
    labels = np.asarray(labels)

    def loss(log_t):
        t = np.exp(log_t)
        if kind == "softmax":
            p = softmax(logits, t)[np.arange(len(labels)), labels]
        else:
            s = 1 / (1 + np.exp(-logits / t))
            p = np.where(labels == 1, s, 1 - s)
        return nll(p)

    return float(np.exp(minimize_scalar(loss, bounds=(-3, 3), method="bounded").x))
