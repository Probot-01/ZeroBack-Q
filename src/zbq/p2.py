"""P^2 quantile estimator (Jain and Chlamtac 1985), proposal Eqs. (24)-(26).

ZeroBack-Q restarts P^2 on every tile (A3) and feeds it the tile's activations in a fixed
element order (row-major over H x W), so a tile's estimate depends only on that tile.

- `P2`: scalar reference implementation, one observation at a time.
- `p2_torch`: the same algorithm on many rows at once as torch tensor code (CPU or GPU). Each
  row is one channel of one stream of one layer, with its own p and its own length, so one
  call can cover every quantizer of a tile, both the p and 1 - p trackers, and all streams.
  P^2 is sequential within a row, so a loop over element positions remains (N steps per
  call, not R x N); each step updates all rows at once, as one fused torch.compile kernel by
  default. It reproduces `P2` exactly on every row in float64 (tested).
- `p2_batched`: numpy-in, numpy-out wrapper around `p2_torch` (the earlier interface).
- `p2_batched_numpy`: the earlier numpy version, kept as a second reference and for timing.
"""
from __future__ import annotations

import math

import numpy as np
import torch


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


def p2_batched_numpy(x: np.ndarray, p: float) -> np.ndarray:
    """Earlier numpy version: P^2 p-quantile of each row of x (C, N), rows fed left to right."""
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


def _p2_step(v: torch.Tensor, act: torch.Tensor, q: torch.Tensor, n: torch.Tensor,
             np_: torch.Tensor, dn: torch.Tensor, cols: torch.Tensor):
    """One P^2 observation v (R,) for every row; rows with act False are left unchanged.
    q, n, np_ are (R, 5); returns their new values."""
    lo = (v < q[:, 0]) & act
    hi = (v >= q[:, 4]) & act
    qs = [torch.where(lo, v, q[:, 0]), q[:, 1], q[:, 2], q[:, 3], torch.where(hi, v, q[:, 4])]
    # cell k: q[k] <= v < q[k+1], with k = 0 below q0 and k = 3 at or above q4
    k = (v >= qs[1]).long() + (v >= qs[2]).long() + (v >= qs[3]).long()
    k = torch.where(lo, torch.zeros_like(k), torch.where(hi, torch.full_like(k, 3), k))
    n = n + ((cols > k[:, None]) & act[:, None]).to(n.dtype)
    np_ = np_ + torch.where(act[:, None], dn, torch.zeros_like(dn))
    ns = [n[:, 0], n[:, 1], n[:, 2], n[:, 3], n[:, 4]]
    for i in (1, 2, 3):
        qi, qm, qp_ = qs[i], qs[i - 1], qs[i + 1]
        ni, nm, npl = ns[i], ns[i - 1], ns[i + 1]
        d = np_[:, i] - ni
        up = (d >= 1) & (npl - ni > 1)
        dw = (d <= -1) & (nm - ni < -1)
        move = (up | dw) & act
        s = torch.where(up, torch.ones_like(d), -torch.ones_like(d))
        par = qi + s / (npl - nm) * ((ni - nm + s) * (qp_ - qi) / (npl - ni)
                                     + (npl - ni - s) * (qi - qm) / (ni - nm))
        qj = torch.where(up, qp_, qm)
        nj = torch.where(up, npl, nm)
        lin = qi + s * (qj - qi) / (nj - ni)
        ok = (qm < par) & (par < qp_)
        qs[i] = torch.where(move, torch.where(ok, par, lin), qi)
        ns[i] = torch.where(move, ni + s, ni)
    return torch.stack(qs, 1), torch.stack(ns, 1), np_


_compiled_step = None


def _step_fn(compile: bool):
    """The step as one fused kernel (torch.compile) or as plain torch ops."""
    global _compiled_step
    if not compile:
        return _p2_step
    if _compiled_step is None:
        # one specialisation per row count (one per model and subsample in a run, more when
        # quantizers are called one by one); raise dynamo's default limit of 8 accordingly
        cfg = torch._dynamo.config
        name = "recompile_limit" if hasattr(cfg, "recompile_limit") else "cache_size_limit"
        setattr(cfg, name, max(getattr(cfg, name), 256))
        _compiled_step = torch.compile(_p2_step, dynamic=False)
    return _compiled_step


def p2_torch(x: torch.Tensor, p: float | torch.Tensor,
             lengths: torch.Tensor | None = None, compile: bool = True) -> torch.Tensor:
    """P^2 estimate of the p-quantile of each row of x (R, N), rows fed left to right.

    p: a float, or a (R,) tensor with each row's own p. lengths: optional (R,) number of
    leading values of each row to use (rows of different layers padded to one width); the
    padding is never read. Runs on x's device in x's dtype (float64 reproduces `P2` exactly).
    Rows with fewer than 5 values use `P2.value`'s rule on the values seen.
    compile: run each step as one fused torch.compile kernel (about 5x faster on CPU, same
    numbers, tested); False runs the same step as plain torch ops.
    """
    R, N = x.shape
    dev, dt = x.device, x.dtype
    pv = (p.to(dev, dt) if isinstance(p, torch.Tensor) else torch.full((R,), p, device=dev, dtype=dt))
    ln = (lengths.to(dev).long() if lengths is not None
          else torch.full((R,), N, device=dev, dtype=torch.long))
    out = torch.full((R,), math.nan, device=dev, dtype=dt)
    if R == 0:
        return out
    short = ln < 5
    w = min(N, 5)
    if w > 0 and bool(short.any()):
        xs = x[short, :w]
        ls = ln[short]
        pad = torch.arange(w, device=dev)[None, :] >= ls[:, None]
        srt = torch.sort(torch.where(pad, torch.full_like(xs, math.inf), xs), dim=1).values
        # index min(ceil(p * len) - 1, len - 1), as in P2.value
        idx = torch.minimum(torch.ceil(pv[short] * ls.to(dt)).long() - 1, ls - 1).clamp_min(0)
        val = srt.gather(1, idx[:, None])[:, 0]
        out[short] = torch.where(ls > 0, val, torch.full_like(val, math.nan))
    full = ~short
    if not bool(full.any()):
        return out
    xf = x[full].contiguous()
    pf = pv[full][:, None]
    q = torch.sort(xf[:, :5], dim=1).values
    n = torch.arange(1.0, 6.0, device=dev, dtype=dt).repeat(xf.shape[0], 1)
    one = torch.ones_like(pf)
    np_ = torch.cat([one, 1 + 2 * pf, 1 + 4 * pf, 3 + 2 * pf, 5 * one], dim=1)
    dn = torch.cat([0 * pf, pf / 2, pf, (1 + pf) / 2, one], dim=1)
    lf = ln[full]
    cols = torch.arange(5, device=dev)[None, :]
    step = _step_fn(compile)
    for t in range(5, N):
        q, n, np_ = step(xf[:, t].contiguous(), lf > t, q, n, np_, dn, cols)
    out[full] = q[:, 2]
    return out


def p2_batched(x: np.ndarray, p: float) -> np.ndarray:
    """P^2 estimate of the p-quantile of each row of x (C, N), rows fed left to right."""
    return p2_torch(torch.from_numpy(np.asarray(x, np.float64)), p).numpy()
