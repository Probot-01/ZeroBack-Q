"""Statistics and dynamics (plan 1.8, P22 refined; proposal Eqs. 50, 58 and 12.4).

- recovery ratio rho (Eq. 50); reported only where the FP32-PTQ gap exceeds its CI (P21)
- paired bootstrap CI of a mean difference (images as the unit), 10,000 resamples, fixed seed
- two-level bootstrap for seeds x images: resample seeds, then images within each seed, of the
  mean of per-seed paired differences
- Holm correction for the primary family; Wilcoxon signed-rank
- best-to-worst bin gap, scale CV (Eq. 58), T90, guard and dead-band rates
"""
from __future__ import annotations

import numpy as np
from scipy import stats as sps

N_BOOT = 10_000
BOOT_SEED = 0


def recovery_ratio(zbq: float, ptq: float, fp32: float) -> float:
    """Eq. (50), in percent. Negative means harm."""
    gap = fp32 - ptq
    return float("nan") if gap == 0 else 100.0 * (zbq - ptq) / gap


def paired_bootstrap(a, b, n_boot: int = N_BOOT, seed: int = BOOT_SEED, level: float = 0.95) -> dict:
    """CI of mean(a - b), resampling paired units."""
    d = np.asarray(a, float) - np.asarray(b, float)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(d), size=(n_boot, len(d)))
    boots = d[idx].mean(axis=1)
    lo, hi = np.quantile(boots, [(1 - level) / 2, (1 + level) / 2])
    return {"mean": float(d.mean()), "lo": float(lo), "hi": float(hi), "n": int(len(d)),
            "excludes_zero": bool(lo > 0 or hi < 0)}


def two_level_bootstrap(diffs_by_seed: list, n_boot: int = N_BOOT, seed: int = BOOT_SEED,
                        level: float = 0.95) -> dict:
    """diffs_by_seed[s]: per-image paired differences for training seed s."""
    groups = [np.asarray(g, float) for g in diffs_by_seed]
    rng = np.random.default_rng(seed)
    S = len(groups)
    boots = np.empty(n_boot)
    for i in range(n_boot):
        pick = rng.integers(0, S, size=S)
        boots[i] = np.mean([groups[s][rng.integers(0, len(groups[s]), len(groups[s]))].mean()
                            for s in pick])
    point = float(np.mean([g.mean() for g in groups]))
    lo, hi = np.quantile(boots, [(1 - level) / 2, (1 + level) / 2])
    return {"mean": point, "lo": float(lo), "hi": float(hi), "n_seeds": S,
            "excludes_zero": bool(lo > 0 or hi < 0)}


def ci_of_difference_of_differences(a1, b1, a2, b2, **kw) -> dict:
    """G1 controls: (a2 - b2) - (a1 - b1) with images paired within each bin, bins independent."""
    d1 = np.asarray(a1, float) - np.asarray(b1, float)
    d2 = np.asarray(a2, float) - np.asarray(b2, float)
    rng = np.random.default_rng(kw.get("seed", BOOT_SEED))
    n = kw.get("n_boot", N_BOOT)
    boots = (d2[rng.integers(0, len(d2), (n, len(d2)))].mean(1)
             - d1[rng.integers(0, len(d1), (n, len(d1)))].mean(1))
    lo, hi = np.quantile(boots, [0.025, 0.975])
    return {"mean": float(d2.mean() - d1.mean()), "lo": float(lo), "hi": float(hi),
            "excludes_zero": bool(lo > 0 or hi < 0)}


def holm(pvalues: dict, alpha: float = 0.05) -> dict:
    items = sorted(pvalues.items(), key=lambda kv: kv[1])
    m = len(items)
    out, running = {}, 0.0
    for i, (k, p) in enumerate(items):
        adj = min(1.0, max(running, (m - i) * p))
        running = adj
        out[k] = {"p": p, "p_holm": adj, "reject": adj <= alpha}
    return out


def wilcoxon(a, b) -> float:
    d = np.asarray(a, float) - np.asarray(b, float)
    if np.allclose(d, 0):
        return 1.0
    return float(sps.wilcoxon(d).pvalue)


def best_worst_gap(per_bin: dict) -> dict:
    vals = {k: v for k, v in per_bin.items() if v == v}
    best, worst = max(vals, key=vals.get), min(vals, key=vals.get)
    return {"best": best, "worst": worst, "gap": vals[best] - vals[worst]}


def scale_cv(trace: np.ndarray) -> np.ndarray:
    """Eq. (58): std_t / mean_t of each channel's scale. trace: (T, C)."""
    trace = np.asarray(trace, float)
    return trace.std(axis=0) / np.maximum(trace.mean(axis=0), 1e-30)


def t90(scores: np.ndarray, t_switch: int, steady_window: int = 20) -> int | None:
    """Tiles after `t_switch` until the score first reaches 90% of its steady-state value in
    the new bin (the mean of the last `steady_window` tiles). None if never reached."""
    s = np.asarray(scores, float)
    steady = s[-steady_window:].mean()
    after = s[t_switch:]
    hit = np.where(after >= 0.9 * steady)[0]
    return int(hit[0]) if len(hit) else None


def predicted_t90_moments(eta: float, rho: float = 0.1) -> float:
    """Eq. (23): tiles to close (1 - rho) of a step in the moments."""
    return float(np.log(rho) / np.log(1 - eta))


def drift_guard_floor(ratio: float, delta: float) -> int:
    """Eq. (40): minimum tiles to reach a scale ratio r."""
    return int(np.ceil(np.log(ratio) / np.log1p(delta)))


def event_rates(log: list[dict]) -> dict:
    g = [e["guard"] for e in log if "guard" in e]
    d = [e["dead"] for e in log if "dead" in e]
    return {"guard_rate": float(np.mean(g)) if g else float("nan"),
            "dead_band_rate": float(np.mean(d)) if d else float("nan")}
