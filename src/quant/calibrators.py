"""Static PTQ calibrators (P3): MSE-optimal clipping (main baseline) and min-max (also reported).

Calibration runs two passes over the calibration tiles: pass 1 records each channel's range,
pass 2 a fixed-range histogram. The MSE calibrator then picks the clipping interval on a grid
that minimises the histogram estimate of E[(fq(a) - a)^2], proposal Eq. (8).

The oracle (proposal 12.2, P18) is the same calibrator, granularity and bit-width fitted on one
bin's tiles: run the same observer on that bin.
"""
from __future__ import annotations

import torch

from .affine import fake_quant, params_from_bounds

N_BINS = 2048
GRID_UNSIGNED = 200        # candidates for beta when alpha = 0
GRID_SIGNED = 40           # candidates per side when the activation is signed


class HistObserver:
    """Per-channel (or per-tensor) range and histogram of a quantizer's input."""

    def __init__(self, per_channel: bool, n_bins: int = N_BINS):
        self.per_channel = per_channel
        self.n_bins = n_bins
        self.lo = self.hi = None
        self.hist = None
        self.phase = "range"

    def _flat(self, x: torch.Tensor) -> torch.Tensor:
        x = x.detach().float()
        if self.per_channel:
            return x.transpose(0, 1).reshape(x.shape[1], -1)
        return x.reshape(1, -1)

    def observe(self, x: torch.Tensor) -> None:
        f = self._flat(x)
        if self.phase == "range":
            lo, hi = f.min(dim=1).values, f.max(dim=1).values
            self.lo = lo if self.lo is None else torch.minimum(self.lo, lo)
            self.hi = hi if self.hi is None else torch.maximum(self.hi, hi)
            return
        C, B = f.shape[0], self.n_bins
        lo, hi = self.lo.to(f.device), self.hi.to(f.device)
        width = (hi - lo).clamp_min(1e-12)
        idx = ((f - lo[:, None]) / width[:, None] * B).long().clamp_(0, B - 1)
        idx += (torch.arange(C, device=f.device) * B)[:, None]
        h = torch.bincount(idx.reshape(-1), minlength=C * B).reshape(C, B).double()
        self.hist = h if self.hist is None else self.hist + h.to(self.hist.device)

    def start_hist(self) -> None:
        self.phase = "hist"

    @property
    def unsigned(self) -> torch.Tensor:
        return self.lo >= 0

    def centers(self) -> torch.Tensor:
        B = self.n_bins
        frac = (torch.arange(B, dtype=torch.float64) + 0.5) / B
        lo, hi = self.lo.double().cpu(), self.hi.double().cpu()
        return lo[:, None] + (hi - lo)[:, None] * frac[None, :]


def minmax_bounds(obs: HistObserver) -> tuple[torch.Tensor, torch.Tensor]:
    alpha = torch.where(obs.unsigned, torch.zeros_like(obs.lo), obs.lo)
    return alpha.float(), obs.hi.float()


def _hist_mse(centers: torch.Tensor, counts: torch.Tensor, alpha: torch.Tensor,
              beta: torch.Tensor, bits: int) -> torch.Tensor:
    """MSE for K candidate intervals on one channel. centers, counts: (B,); alpha, beta: (K,)."""
    s, z = params_from_bounds(alpha, beta, bits)
    a = centers[None, :]
    q = torch.clamp(torch.round(a / s[:, None]) + z[:, None], 0, 2 ** bits - 1)
    err = (s[:, None] * (q - z[:, None]) - a) ** 2
    return (err * counts[None, :]).sum(dim=1) / counts.sum().clamp_min(1)


def candidates(lo: float, hi: float, unsigned: bool) -> tuple[torch.Tensor, torch.Tensor]:
    if unsigned:
        r = torch.linspace(1.0 / GRID_UNSIGNED, 1.0, GRID_UNSIGNED, dtype=torch.float64)
        return torch.zeros_like(r), hi * r
    r = torch.linspace(1.0 / GRID_SIGNED, 1.0, GRID_SIGNED, dtype=torch.float64)
    a = lo * r if lo < 0 else torch.full_like(r, lo)
    b = hi * r if hi > 0 else torch.full_like(r, hi)
    aa, bb = torch.meshgrid(a, b, indexing="ij")
    return aa.reshape(-1), bb.reshape(-1)


def mse_bounds(obs: HistObserver, bits: int, budget: int = 2 ** 24) -> tuple[torch.Tensor, torch.Tensor]:
    """MSE-optimal bounds per channel on the candidate grid. Channels with the same grid size
    are scored together on the histogram's device (the GPU when calibration ran there), in
    float64, in chunks of about `budget` (candidate x bin) values: the same arithmetic as
    `_hist_mse` channel by channel, without a Python loop over thousands of channels."""
    dev = obs.hist.device
    centers, hist = obs.centers().to(dev), obs.hist.double()
    C = hist.shape[0]
    alpha = torch.empty(C, dtype=torch.float64)
    beta = torch.empty(C, dtype=torch.float64)
    cands = [candidates(float(obs.lo[c]), float(obs.hi[c]), bool(obs.unsigned[c])) for c in range(C)]
    by_k: dict[int, list[int]] = {}
    for c, (a, _) in enumerate(cands):
        by_k.setdefault(len(a), []).append(c)
    for k, chans in by_k.items():
        step = max(1, budget // (k * hist.shape[1]))
        for i in range(0, len(chans), step):
            ch = chans[i:i + step]
            a = torch.stack([cands[c][0] for c in ch]).to(dev)
            b = torch.stack([cands[c][1] for c in ch]).to(dev)
            mse = _hist_mse_batch(centers[ch], hist[ch], a, b, bits)
            best = torch.argmin(mse, dim=1).cpu()
            alpha[ch] = a.cpu()[torch.arange(len(ch)), best]
            beta[ch] = b.cpu()[torch.arange(len(ch)), best]
    return alpha.float(), beta.float()


def _hist_mse_batch(centers: torch.Tensor, counts: torch.Tensor, alpha: torch.Tensor,
                    beta: torch.Tensor, bits: int) -> torch.Tensor:
    """`_hist_mse` for several channels at once. centers, counts: (c, B); alpha, beta: (c, K)."""
    s, z = params_from_bounds(alpha, beta, bits)
    a = centers[:, None, :]
    q = torch.clamp(torch.round(a / s[:, :, None]) + z[:, :, None], 0, 2 ** bits - 1)
    err = (s[:, :, None] * (q - z[:, :, None]) - a) ** 2
    return (err * counts[:, None, :]).sum(dim=2) / counts.sum(dim=1, keepdim=True).clamp_min(1)


def brute_force_mse_bounds(x: torch.Tensor, bits: int, unsigned: bool) -> tuple[float, float, float]:
    """Exhaustive search of the same grid on raw values (test reference)."""
    x = x.double().reshape(-1)
    a, b = candidates(float(x.min()), float(x.max()), unsigned)
    best = (None, None, float("inf"))
    for ai, bi in zip(a, b):
        s, z = params_from_bounds(ai.reshape(1), bi.reshape(1), bits)
        mse = float(((fake_quant(x, s, z, bits) - x) ** 2).mean())
        if mse < best[2]:
            best = (float(ai), float(bi), mse)
    return best
