"""P^2 quantile estimator (Jain and Chlamtac 1985), proposal Eqs. (24)-(26).

ZeroBack-Q restarts P^2 on every tile (A3) and feeds it the tile's activations in a fixed
element order (row-major over H x W), so a tile's estimate depends only on that tile.

- `P2`: scalar reference implementation, one observation at a time.
- `p2_batched`: the same algorithm run on many channels at once (one row per channel), used by
  the ZeroBack-Q core. It reproduces `P2` exactly on every row (tested).
"""
from __future__ import annotations

import numpy as np


class P2:
    def __init__(self, p: float):
        self.p = p
        self.init: list[float] = []
        self.q = np.zeros(5)
        self.n = np.zeros(5)
        self.np_ = np.array([1, 1 + 2 * p, 1 + 4 * p, 3 + 2 * p, 5])
        self.dn = np.array([0, p / 2, p, (1 + p) / 2, 1])

    def add(self, x: float) -> None:
        if len(self.init) < 5:
            self.init.append(float(x))
            if len(self.init) == 5:
                self.q = np.sort(np.array(self.init))
                self.n = np.arange(1.0, 6.0)
            return
        q, n = self.q, self.n
        if x < q[0]:
            q[0] = x
            k = 0
        elif x >= q[4]:
            q[4] = x
            k = 3
        else:
            k = int(np.searchsorted(q, x, side="right")) - 1
        n[k + 1:] += 1
        self.np_ += self.dn
        for i in (1, 2, 3):
            d = self.np_[i] - n[i]
            if (d >= 1 and n[i + 1] - n[i] > 1) or (d <= -1 and n[i - 1] - n[i] < -1):
                s = 1.0 if d > 0 else -1.0
                qp = q[i] + s / (n[i + 1] - n[i - 1]) * (
                    (n[i] - n[i - 1] + s) * (q[i + 1] - q[i]) / (n[i + 1] - n[i])
                    + (n[i + 1] - n[i] - s) * (q[i] - q[i - 1]) / (n[i] - n[i - 1]))
                if q[i - 1] < qp < q[i + 1]:
                    q[i] = qp
                else:
                    j = i + int(s)
                    q[i] = q[i] + s * (q[j] - q[i]) / (n[j] - n[i])
                n[i] += s

    def value(self) -> float:
        if len(self.init) < 5:
            v = np.sort(np.array(self.init))
            return float(v[min(int(np.ceil(self.p * len(v))) - 1, len(v) - 1)]) if len(v) else np.nan
        return float(self.q[2])


def p2_batched(x: np.ndarray, p: float) -> np.ndarray:
    """P^2 estimate of the p-quantile of each row of x (C, N), rows fed left to right."""
    x = np.asarray(x, np.float64)
    C, N = x.shape
    if N < 5:
        ref = [P2(p) for _ in range(C)]
        for c in range(C):
            for v in x[c]:
                ref[c].add(v)
        return np.array([r.value() for r in ref])
    q = np.sort(x[:, :5], axis=1)
    n = np.tile(np.arange(1.0, 6.0), (C, 1))
    np_ = np.tile(np.array([1, 1 + 2 * p, 1 + 4 * p, 3 + 2 * p, 5]), (C, 1))
    dn = np.array([0, p / 2, p, (1 + p) / 2, 1])
    rows = np.arange(C)
    for t in range(5, N):
        v = x[:, t]
        lo = v < q[:, 0]
        hi = v >= q[:, 4]
        q[lo, 0] = v[lo]
        q[hi, 4] = v[hi]
        # cell k: q[k] <= v < q[k+1], with k = 0 below q0 and k = 3 at or above q4
        k = (v[:, None] >= q[:, 1:4]).sum(axis=1)
        k = np.where(lo, 0, np.where(hi, 3, k))
        n += (np.arange(5)[None, :] > k[:, None])
        np_ += dn
        for i in (1, 2, 3):
            d = np_[:, i] - n[:, i]
            up = (d >= 1) & (n[:, i + 1] - n[:, i] > 1)
            dw = (d <= -1) & (n[:, i - 1] - n[:, i] < -1)
            move = up | dw
            if not move.any():
                continue
            s = np.where(up, 1.0, -1.0)
            qi, qm, qp_ = q[:, i], q[:, i - 1], q[:, i + 1]
            ni, nm, npl = n[:, i], n[:, i - 1], n[:, i + 1]
            with np.errstate(divide="ignore", invalid="ignore"):
                par = qi + s / (npl - nm) * ((ni - nm + s) * (qp_ - qi) / (npl - ni)
                                             + (npl - ni - s) * (qi - qm) / (ni - nm))
                j = i + s.astype(int)
                qj = q[rows, j]
                nj = n[rows, j]
                lin = qi + s * (qj - qi) / (nj - ni)
            ok = (qm < par) & (par < qp_)
            new = np.where(ok, par, lin)
            q[:, i] = np.where(move, new, qi)
            n[:, i] = np.where(move, ni + s, ni)
    return q[:, 2].copy()
