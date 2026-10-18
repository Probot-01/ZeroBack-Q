"""ZeroBack-Q per-quantizer recalibration, proposal Eqs. (13)-(43) with methodology v2 A1-A6.

One `ZBQ` object sits at one quantizer (the input of one convolution). It holds the running
state for S independent streams at once (stream-parallel batching, plan 6.1): activations
arrive as (S, C, H, W), one tile per stream, and every stream keeps its own state, so
causality holds inside each stream.

Per tile t (per channel, or per tensor in the per-tensor variant):
  1. quantize the tile with the parameters from tiles < t                       A1, Eq. (43)
  2. within-tile m, v, g                                                         Eqs. (13)-(15)
  3. P^2 restarted on this tile: Q_p, and Q_(1-p) on signed quantizers           A3, P6
  4. EMAs of m, v (variance, A5), g, Q_p, Q_(1-p), no bias correction            Eqs. (16)-(19), A2
  5. t <= T0: observe only. Otherwise bounds -> scale with dead band and drift guard; the
     zero-point is recomputed every tile (A4)                                    Eqs. (27)-(38)
The new (scale, zero) are used from tile t + 1. `same_tile=True` (an ablation only) updates
first and quantizes the current tile with the new parameters.

Initial state: the ground calibration statistics (the mean over calibration tiles of each
per-tile statistic). The initial (scale, zero) come from the same rule applied to that state
(`init="rule"`), so with eta = 0 every tile is quantized with exactly the initial parameters.
`init="given"` starts from supplied (scale, zero) instead (e.g. the static MSE ones).
"""
from __future__ import annotations

import math
from dataclasses import asdict, dataclass

import numpy as np
import torch

from quant.affine import EPS_MIN, fake_quant, params_from_bounds, qmax

from .kstar import k_star
from .p2 import p2_batched


@dataclass
class ZBQConfig:
    bits: int = 8
    eta: float = 0.05              # Table 3: 0.05-0.10
    k: float | None = None         # None -> k*(bits) from Eq. (33)
    lam: float = 0.3               # Table 3: 0.2-0.5
    gamma_sat: float = 2.0         # Gamma
    p: float = 0.999
    delta: float = 0.05
    theta: float = 0.01
    t0: int = 20
    eps_min: float = EPS_MIN
    per_channel: bool = True
    p2_subsample: int | None = None   # None: every element (P4); int: fixed strided subsample
    init: str = "rule"             # "rule" (decided by Saad 2026-10-18) or "given"
    # ablation switches (proposal 12.8)
    use_quantile_clamp: bool = True
    use_skew: bool = True
    use_drift_guard: bool = True
    use_dead_band: bool = True
    same_tile: bool = False

    @property
    def k_eff(self) -> float:
        return self.k if self.k is not None else k_star(self.bits)


def _flat(x: torch.Tensor, per_channel: bool) -> torch.Tensor:
    """(S, C, H, W) -> (S, C', N): C' = C per channel, 1 per tensor."""
    S, C = x.shape[:2]
    return x.reshape(S, C, -1) if per_channel else x.reshape(S, 1, -1)


def tile_stats(f: torch.Tensor, eps: float = 1e-12) -> tuple[torch.Tensor, ...]:
    """Eqs. (13)-(15) over the last axis."""
    f = f.double()
    m = f.mean(dim=-1)
    d = f - m[..., None]
    v = (d ** 2).mean(dim=-1)
    g = (d ** 3).mean(dim=-1) / (v ** 1.5 + eps)
    return m, v, g


def subsample_index(n: int, m: int | None) -> np.ndarray | None:
    if m is None or m >= n:
        return None
    return np.linspace(0, n - 1, m).round().astype(np.int64)


def tile_quantiles(f: torch.Tensor, p: float, signed: torch.Tensor, m: int | None):
    """P^2 restarted on the tile, elements in fixed row-major order (optionally subsampled)."""
    S, C, N = f.shape
    idx = subsample_index(N, m)
    a = f.detach().double().cpu().numpy().reshape(S * C, N)
    if idx is not None:
        a = a[:, idx]
    q_hi = torch.from_numpy(p2_batched(a, p)).reshape(S, C)
    q_lo = torch.full_like(q_hi, float("nan"))
    sg = signed.cpu().numpy().reshape(-1)
    if sg.any():
        rows = np.tile(sg, S)
        q_lo.view(-1)[torch.from_numpy(rows)] = torch.from_numpy(p2_batched(a[rows], 1 - p))
    return q_hi.to(f.device), q_lo.to(f.device)


class ZBQ:
    def __init__(self, cfg: ZBQConfig, unsigned: torch.Tensor, n_streams: int = 1):
        self.cfg = cfg
        self.unsigned = unsigned.bool().reshape(-1)       # (C',)
        self.S = n_streams
        self.t = 0
        self.log: list[dict] = []

    # -------------------------------------------------------------------------- state
    def init_from_calibration(self, stats: dict[str, torch.Tensor],
                              scale: torch.Tensor | None = None,
                              zero: torch.Tensor | None = None) -> None:
        """stats: per-channel means over calibration tiles of m, v, g, q, q_lo (C',)."""
        rep = lambda v: v.double().reshape(1, -1).repeat(self.S, 1)  # noqa: E731
        self.mu, self.var, self.gam = rep(stats["m"]), rep(stats["v"]), rep(stats["g"])
        self.q = rep(stats["q"])
        self.q_lo = rep(stats["q_lo"]) if "q_lo" in stats else torch.full_like(self.q, -math.inf)
        if self.cfg.init == "rule":
            alpha, beta = self.bounds()
            self.scale, self.zero = params_from_bounds(alpha, beta, self.cfg.bits,
                                                       self.cfg.eps_min)
        else:
            self.scale = scale.double().reshape(1, -1).repeat(self.S, 1)
            self.zero = zero.double().reshape(1, -1).repeat(self.S, 1)
        self.scale0 = self.scale.clone()

    def state_dict(self) -> dict:
        keys = ("mu", "var", "gam", "q", "q_lo", "scale", "zero", "scale0")
        return {"t": self.t, **{k: getattr(self, k).clone() for k in keys}}

    def load_state_dict(self, d: dict) -> None:
        self.t = d["t"]
        for k, v in d.items():
            if k != "t":
                setattr(self, k, v.clone())

    # ------------------------------------------------------------------------- bounds
    def bounds(self) -> tuple[torch.Tensor, torch.Tensor]:
        """Eqs. (27)-(32) from the current running state."""
        c = self.cfg
        sigma = self.var.clamp_min(0).sqrt()
        g = self.gam.clamp(-c.gamma_sat, c.gamma_sat) if c.use_skew else torch.zeros_like(self.gam)
        lam = c.lam if c.use_skew else 0.0
        k = c.k_eff
        beta = self.mu + k * sigma + lam * g * sigma
        alpha = self.mu - k * sigma + lam * g * sigma
        uns = self.unsigned[None, :].expand_as(alpha)
        alpha = torch.where(uns, torch.zeros_like(alpha), alpha)              # Eq. (30)
        if c.use_quantile_clamp:                                               # Eq. (31)
            beta = torch.minimum(beta, self.q)
            lo = torch.nan_to_num(self.q_lo, nan=-math.inf)
            alpha = torch.where(uns, alpha, torch.maximum(alpha, lo))
        beta = torch.maximum(beta, alpha + c.eps_min)                          # Eq. (32)
        return alpha, beta

    # --------------------------------------------------------------------------- step
    def _update(self, x: torch.Tensor) -> dict:
        c = self.cfg
        f = _flat(x, c.per_channel)
        m, v, g = tile_stats(f)
        signed = ~self.unsigned
        qh, ql = tile_quantiles(f, c.p, signed, c.p2_subsample)
        e = c.eta
        self.mu = (1 - e) * self.mu + e * m                                    # Eq. (16)
        self.var = (1 - e) * self.var + e * v                                  # Eq. (17), A5
        self.gam = (1 - e) * self.gam + e * g                                  # Eq. (18)
        self.q = (1 - e) * self.q + e * qh.double()                            # Eq. (19)
        sg = signed[None, :].expand_as(self.q_lo)
        self.q_lo = torch.where(sg, (1 - e) * self.q_lo + e * torch.nan_to_num(ql.double()),
                                self.q_lo)
        self.t += 1
        ev = {"t": self.t, "guard": 0.0, "dead": 0.0}
        if self.t <= c.t0:                                                     # A2 warm-up
            return ev
        alpha, beta = self.bounds()
        s_cand = (beta - alpha) / qmax(c.bits)                                 # Eq. (35)
        rel = (s_cand - self.scale).abs() / self.scale
        hold = (rel <= c.theta) if c.use_dead_band else torch.zeros_like(rel, dtype=torch.bool)
        if c.use_drift_guard:                                                  # Eq. (36)
            s_new = torch.minimum(torch.maximum(s_cand, (1 - c.delta) * self.scale),
                                  (1 + c.delta) * self.scale)
        else:
            s_new = s_cand
        guarded = (s_new != s_cand) & ~hold
        self.scale = torch.where(hold, self.scale, s_new)                     # Eq. (38)
        self.zero = torch.clamp(torch.round(-alpha / self.scale), 0, qmax(c.bits))  # Eq. (37), A4
        ev.update(guard=float(guarded.double().mean()), dead=float(hold.double().mean()))
        return ev

    def _quant(self, x: torch.Tensor) -> tuple[torch.Tensor, float]:
        c = self.cfg
        S, C = x.shape[:2]
        shape = (S, -1, 1, 1) if c.per_channel else (S, 1, 1, 1)
        s = self.scale.reshape(shape).to(x.dtype)
        z = self.zero.reshape(shape).to(x.dtype)
        code = torch.clamp(torch.round(x / s) + z, 0, qmax(c.bits))
        clip = float(((x < -z * s) | (x > (qmax(c.bits) - z) * s)).double().mean())  # Eq. (12)
        return s * (code - z), clip

    def __call__(self, x: torch.Tensor) -> torch.Tensor:
        """x: (S, C, H, W), one tile per stream. Returns the fake-quantized tile."""
        if x.shape[0] != self.S:
            raise ValueError(f"expected {self.S} streams in the batch, got {x.shape[0]}")
        x = x.detach()
        if self.cfg.same_tile:
            ev = self._update(x)
            out, clip = self._quant(x)
        else:
            out, clip = self._quant(x)                                         # Eq. (41)-(43)
            ev = self._update(x)
        ev["clip_mass"] = clip
        ev["scale_mean"] = float(self.scale.mean())
        self.log.append(ev)
        return out


def calibration_stats(tiles: list[torch.Tensor], per_channel: bool, p: float,
                      unsigned: torch.Tensor, p2_subsample: int | None = None) -> dict:
    """Ground initialisation: mean over calibration tiles of each per-tile statistic."""
    acc: dict[str, list] = {k: [] for k in ("m", "v", "g", "q", "q_lo")}
    for x in tiles:
        f = _flat(x if x.dim() == 4 else x[None], per_channel)
        m, v, g = tile_stats(f)
        qh, ql = tile_quantiles(f, p, ~unsigned.bool().reshape(-1), p2_subsample)
        for k, val in zip(("m", "v", "g", "q", "q_lo"), (m, v, g, qh, ql)):
            acc[k].append(val.double().mean(dim=0))
    out = {k: torch.stack(v).mean(dim=0) for k, v in acc.items()}
    out["q_lo"] = torch.nan_to_num(out["q_lo"], nan=-math.inf)
    return out


def config_dict(cfg: ZBQConfig) -> dict:
    d = asdict(cfg)
    d["k_eff"] = cfg.k_eff
    return d
