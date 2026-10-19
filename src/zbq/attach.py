"""Attach ZeroBack-Q to every quantizer of a QuantModel (plan 1.12, code side).

Ground stage: one pass over the calibration tiles collects, per quantizer, the per-tile
statistics whose means initialise ZeroBack-Q (Algorithm 1, line 1). The quantizer's signedness
comes from the calibration minimum (unsigned when it is >= 0, so alpha is pinned at 0, Eq. 30).
"""
from __future__ import annotations

import math
from dataclasses import replace

import torch

from quant.qmodel import QuantModel

from .core import ZBQ, ZBQConfig, _flat, flush, tile_quantiles, tile_stats


@torch.no_grad()
def attach(qm: QuantModel, calib_tiles, cfg: ZBQConfig, n_streams: int = 1) -> dict[str, ZBQ]:
    """calib_tiles: iterable of (1, C, H, W) or (B, C, H, W) inputs; each image is one tile."""
    sums: dict[str, dict[str, torch.Tensor]] = {n: {} for n in qm.quantizers()}
    counts = {n: 0 for n in qm.quantizers()}
    allq = torch.ones(1, dtype=torch.bool)
    qs = qm.quantizers()

    def tap(name, x):
        a = qs[name]
        f = _flat(x, a.per_channel)
        m, v, g = tile_stats(f)
        qh, ql = tile_quantiles(f, cfg.p, allq.expand(f.shape[1]), cfg.p2_subsample)
        vals = {"m": m, "v": v, "g": g, "q": qh, "q_lo": ql, "lo": f.amin(dim=-1)}
        acc = sums[name]
        for k, val in vals.items():
            val = val.double()[0].cpu()
            acc[k] = (torch.minimum(acc[k], val) if k == "lo" and k in acc
                      else acc[k] + val if k in acc else val)
        counts[name] += 1

    for a in qm.quantizers().values():
        a.tap = tap
    qm.set_mode("fp32", weights=True)
    for x in calib_tiles:
        for i in range(x.shape[0]):
            qm.model(x[i:i + 1])
    for a in qm.quantizers().values():
        a.tap = None

    out = {}
    for name, a in qm.quantizers().items():
        acc, n = sums[name], counts[name]
        unsigned = acc["lo"] >= 0
        stats = {k: acc[k] / n for k in ("m", "v", "g", "q", "q_lo")}
        stats["q_lo"] = torch.where(unsigned, torch.full_like(stats["q_lo"], -math.inf),
                                    stats["q_lo"])
        c = replace(cfg, bits=a.bits, per_channel=a.per_channel)
        z = ZBQ(c, unsigned, n_streams)
        if c.init == "given":
            z.init_from_calibration(stats, a.scale, a.zero)
        else:
            z.init_from_calibration(stats)
        a.zbq = z
        out[name] = z
    qm.set_mode("zbq", weights=True)
    return out


@torch.no_grad()
def zbq_forward(qm: QuantModel, x: torch.Tensor) -> torch.Tensor:
    """One tile through a model in "zbq" mode with every quantizer's P^2 run as a single call
    after the forward pass (`core.flush`). Same output and same state as `qm(x)`."""
    zs = [a.zbq for a in qm.quantizers().values() if a.zbq is not None]
    for z in zs:
        z.defer = True
    try:
        out = qm(x)
    finally:
        for z in zs:
            z.defer = False
    flush(zs)
    return out
