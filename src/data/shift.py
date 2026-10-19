"""Shift statistics used for annotation (methodology v2 section 4, step 5; plan 1.3).

- AOT: mean of the L2A AOT map over cloud-free pixels.
- Solar zenith angle: from product metadata.
- SAR clutter (D3, option A): coefficient of variation (std / mean) of ship-free sea pixels,
  with ship boxes masked.
"""
from __future__ import annotations

import numpy as np
from scipy import ndimage

AOT_MIN_CLEAR_PX = 100  # fewer clear pixels than this -> AOT "unknown"
CLUTTER_MIN_PX = 1000


def aot_over_clear(aot: np.ndarray, clear: np.ndarray, min_px: int = AOT_MIN_CLEAR_PX) -> dict:
    """aot: float AOT map (already scaled); clear: bool mask of cloud-free valid pixels."""
    clear = clear & np.isfinite(aot)
    n = int(clear.sum())
    if n < min_px:
        return {"aot_mean": np.nan, "aot_std": np.nan, "aot_clear_px": n, "aot_status": "unknown"}
    vals = aot[clear]
    return {"aot_mean": float(vals.mean()), "aot_std": float(vals.std()), "aot_clear_px": n,
            "aot_status": "ok"}


def flag_aot_fallback(aot_mean: np.ndarray, aot_std: np.ndarray, min_share: float = 0.02,
                      flat_std: float = 1e-3, decimals: int = 3) -> tuple[np.ndarray, dict]:
    """Histogram check for repeated fallback values (plan 1.3, risk table 3.5).

    Sen2Cor writes a default AOT when it cannot retrieve one, which gives a spatially flat map
    whose value repeats across many tiles. A tile is flagged when its AOT map is flat
    (std < flat_std) and its rounded mean is a value shared by at least `min_share` of tiles.
    Returns the boolean flag per tile and a report of the repeated values.
    """
    aot_mean = np.asarray(aot_mean, float)
    aot_std = np.asarray(aot_std, float)
    ok = np.isfinite(aot_mean)
    rounded = np.round(aot_mean, decimals)
    vals, counts = np.unique(rounded[ok], return_counts=True)
    n_ok = max(int(ok.sum()), 1)
    repeated = {float(v): int(c) for v, c in zip(vals, counts) if c / n_ok >= min_share and c > 1}
    flat = ok & (aot_std < flat_std)
    flag = flat & np.isin(rounded, list(repeated)) if repeated else np.zeros_like(ok)
    hist, edges = np.histogram(aot_mean[ok], bins=50) if ok.any() else (np.array([]), np.array([]))
    report = {"n_tiles": int(len(aot_mean)), "n_with_aot": int(ok.sum()),
              "n_flat": int(flat.sum()), "repeated_values": repeated,
              "n_flagged": int(np.asarray(flag).sum()),
              "histogram": {"counts": hist.tolist(), "edges": edges.tolist()}}
    return np.asarray(flag, bool), report


def box_mask(shape: tuple[int, int], boxes: np.ndarray, margin: int = 4) -> np.ndarray:
    """True inside any box (x0, y0, x1, y1 in pixels), grown by `margin` pixels."""
    m = np.zeros(shape, bool)
    h, w = shape
    for x0, y0, x1, y1 in np.asarray(boxes, float).reshape(-1, 4):
        xa, ya = max(int(np.floor(x0)) - margin, 0), max(int(np.floor(y0)) - margin, 0)
        xb, yb = min(int(np.ceil(x1)) + margin, w), min(int(np.ceil(y1)) + margin, h)
        if xb > xa and yb > ya:
            m[ya:yb, xa:xb] = True
    return m


def otsu_threshold(img: np.ndarray, nbins: int = 256) -> float:
    vals = img[np.isfinite(img)].ravel()
    hist, edges = np.histogram(vals, bins=nbins)
    centers = (edges[:-1] + edges[1:]) / 2
    w0 = np.cumsum(hist)
    w1 = w0[-1] - w0
    m0 = np.cumsum(hist * centers) / np.maximum(w0, 1)
    mt = (hist * centers).sum()
    m1 = (mt - np.cumsum(hist * centers)) / np.maximum(w1, 1)
    between = w0 * w1 * (m0 - m1) ** 2
    return float(centers[np.argmax(between[:-1])])


def sea_mask_inshore(img: np.ndarray, smooth: int = 7) -> np.ndarray:
    """Label-free sea mask for inshore SAR images: sea is the dark (low-backscatter) class.

    The image is box-smoothed, split by Otsu's threshold, cleaned with a morphological opening,
    and the largest dark connected region is kept. The methodology does not specify how sea is
    separated from land in inshore images; this is the default used here (see docs/data/sources_and_storage.md).
    """
    sm = ndimage.uniform_filter(img.astype(np.float32), size=smooth)
    dark = sm < otsu_threshold(sm)
    dark = ndimage.binary_opening(dark, iterations=2)
    lab, n = ndimage.label(dark)
    if n == 0:
        return dark
    sizes = ndimage.sum(dark, lab, index=np.arange(1, n + 1))
    return lab == (1 + int(np.argmax(sizes)))


def clutter_cv(img: np.ndarray, boxes: np.ndarray, inshore: bool | None, margin: int = 4,
               min_px: int = CLUTTER_MIN_PX) -> dict:
    """D3 clutter proxy: std / mean of ship-free sea pixels."""
    img = img.astype(np.float64)
    if img.ndim == 3:
        img = img.mean(axis=-1)
    keep = ~box_mask(img.shape, boxes, margin)
    sea_method = "all_pixels"
    if inshore:
        keep &= sea_mask_inshore(img)
        sea_method = "otsu_dark_region"
    n = int(keep.sum())
    if n < min_px:
        return {"clutter_cv": np.nan, "clutter_px": n, "sea_method": sea_method}
    v = img[keep]
    mu = v.mean()
    return {"clutter_cv": float(v.std() / mu) if mu > 0 else np.nan, "clutter_px": n,
            "sea_method": sea_method}
