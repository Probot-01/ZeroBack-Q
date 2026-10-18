"""Quantizer-fidelity and cost metrics (proposal 12.2, Eqs. 12, 46, 51-54).

All per-channel functions take a (C, N) array of FP32 activations `a`; per layer they are
aggregated by the caller (mean over channels).
"""
from __future__ import annotations

import numpy as np


def sqnr_db(a: np.ndarray, a_tilde: np.ndarray) -> np.ndarray:
    """Eq. (51) per channel."""
    sig = (a ** 2).mean(axis=-1)
    noise = ((a - a_tilde) ** 2).mean(axis=-1)
    return 10 * np.log10(np.maximum(sig, 1e-30) / np.maximum(noise, 1e-30))


def rce(alpha, beta, alpha_star, beta_star) -> np.ndarray:
    """Eq. (52): range-calibration error against oracle bounds."""
    return (np.abs(alpha - alpha_star) + np.abs(beta - beta_star)) / np.maximum(beta_star - alpha_star, 1e-12)


def clipping_mass(a: np.ndarray, alpha, beta) -> np.ndarray:
    """Eq. (12): fraction of values outside [alpha, beta], per channel."""
    alpha, beta = np.asarray(alpha)[..., None], np.asarray(beta)[..., None]
    return ((a < alpha) | (a > beta)).mean(axis=-1)


def level_use(codes: np.ndarray, bits: int) -> np.ndarray:
    """Eq. (53): share of the 2^b codes that occur, per channel."""
    return np.array([len(np.unique(c)) for c in codes]) / 2 ** bits


def symmetric_kl(a: np.ndarray, a_tilde: np.ndarray, bins: int = 256, eps: float = 1e-10) -> np.ndarray:
    """Eq. (54) on matched histograms (shared edges per channel)."""
    out = []
    for x, y in zip(a, a_tilde):
        lo, hi = min(x.min(), y.min()), max(x.max(), y.max())
        if hi <= lo:
            out.append(0.0)
            continue
        p, _ = np.histogram(x, bins=bins, range=(lo, hi))
        q, _ = np.histogram(y, bins=bins, range=(lo, hi))
        p = p / p.sum() + eps
        q = q / q.sum() + eps
        p, q = p / p.sum(), q / q.sum()
        out.append(0.5 * (np.sum(p * np.log(p / q)) + np.sum(q * np.log(q / p))))
    return np.array(out)


def cosine(a: np.ndarray, a_tilde: np.ndarray) -> np.ndarray:
    num = (a * a_tilde).sum(axis=-1)
    den = np.linalg.norm(a, axis=-1) * np.linalg.norm(a_tilde, axis=-1)
    return num / np.maximum(den, 1e-30)


def state_memory_bytes(channels_per_layer: list[int]) -> int:
    """Eq. (46): 16 fp32 scalars per channel."""
    return 16 * sum(channels_per_layer) * 4


def activation_memory_mb(elements_per_layer: list[int], bits: int) -> float:
    return sum(elements_per_layer) * bits / 8 / 2 ** 20


def compression_ratio(n_params: int, weight_bits: int, fp_bits: int = 32) -> float:
    return fp_bits / weight_bits if n_params else float("nan")
