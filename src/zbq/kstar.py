"""Sigma multiplier k*(b) from the Gaussian distortion model, proposal Eqs. (33)-(34) (A6).

D(k)/sigma^2 = 2[(1 + k^2) Phi(-k) - k phi(k)] + (2k)^2 / (12 (2^b - 1)^2)
Computed numerically, not hard-coded: 3.92 at b = 8 and 2.52 at b = 4.
"""
from __future__ import annotations

from functools import lru_cache

from scipy.optimize import minimize_scalar
from scipy.stats import norm


def distortion(k: float, bits: int) -> float:
    clip = 2.0 * ((1.0 + k * k) * norm.cdf(-k) - k * norm.pdf(k))
    rnd = (2.0 * k) ** 2 / (12.0 * (2 ** bits - 1) ** 2)
    return clip + rnd


@lru_cache(maxsize=None)
def k_star(bits: int) -> float:
    res = minimize_scalar(lambda k: distortion(k, bits), bounds=(0.1, 10.0), method="bounded",
                          options={"xatol": 1e-8})
    return float(res.x)
