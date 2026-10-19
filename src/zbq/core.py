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

Because step 3 only affects tile t + 1, the P^2 work of every quantizer can wait until the
whole forward pass of tile t is done and run as one `p2_torch` call over all layers (`defer`
and `flush`, used by `attach.zbq_forward`). That gives exactly the same numbers as updating at
each quantizer; it does not apply to `same_tile=True`.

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
from .p2 import p2_torch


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


def p2_rows(f: torch.Tensor, p: float, signed: torch.Tensor, m: int | None):
    """The P^2 input of one tile: rows (R, M) in fixed row-major element order (optionally
    subsampled), each row's p (R,), and the (S*C',) mask of rows that also get a 1 - p
    tracker. Rows are the S*C' p-rows first, then the 1 - p rows of signed channels."""
    S, C, N = f.shape
    idx = subsample_index(N, m)
    a = f.detach().double().reshape(S * C, N)
    if idx is not None:
        a = a[:, torch.from_numpy(idx).to(a.device)]
    lo_rows = signed.to(a.device).bool().reshape(-1).repeat(S)
    x = torch.cat([a, a[lo_rows]])
    pv = torch.cat([torch.full((S * C,), p, dtype=a.dtype, device=a.device),
                    torch.full((int(lo_rows.sum()),), 1 - p, dtype=a.dtype, device=a.device)])
    return x, pv, lo_rows


def split_quantiles(r: torch.Tensor, lo_rows: torch.Tensor, S: int, C: int):
    """Inverse of `p2_rows` on the P^2 result r: (Q_p, Q_(1-p)) as (S, C'), NaN where unsigned."""
    q_hi = r[:S * C].reshape(S, C)
    q_lo = torch.full_like(q_hi, float("nan"))
    q_lo.view(-1)[lo_rows] = r[S * C:]
    return q_hi, q_lo


def tile_quantiles(f: torch.Tensor, p: float, signed: torch.Tensor, m: int | None):
    """P^2 restarted on the tile, elements in fixed row-major order (optionally subsampled).
    One `p2_torch` call on f's device gives Q_p and, on signed channels, Q_(1-p)."""
    S, C, _ = f.shape
    x, pv, lo_rows = p2_rows(f, p, signed, m)
    return split_quantiles(p2_torch(x, pv), lo_rows, S, C)


def flush(zbqs) -> None:
    """Finish the deferred updates of every ZBQ with pending P^2 work, in one `p2_torch` call
    (rows of all quantizers padded to one width; each row keeps its own length)."""
    zs = [z for z in zbqs if z._pending is not None]
    if not zs:
        return
    xs = [z._pending["x"] for z in zs]
    width = max(x.shape[1] for x in xs)
    dev = xs[0].device
    big = torch.cat([torch.nn.functional.pad(x, (0, width - x.shape[1])) for x in xs])
    lengths = torch.cat([torch.full((x.shape[0],), x.shape[1], dtype=torch.long, device=dev)
                         for x in xs])
    pv = torch.cat([z._pending["p"] for z in zs])
    r = p2_torch(big, pv, lengths)
    start = 0
    for z, x in zip(zs, xs):
        z._finish(r[start:start + x.shape[0]])
        start += x.shape[0]


class ZBQ:
    def __init__(self, cfg: ZBQConfig, unsigned: torch.Tensor, n_streams: int = 1):
        self.cfg = cfg
        self.unsigned = unsigned.bool().reshape(-1)       # (C',)
        self.S = n_streams
        self.t = 0
        self.log: list[dict] = []
        self.defer = False                 # True: P^2 waits for `flush` (one call per tile)
        self._pending: dict | None = None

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
    def _update(self, x: torch.Tensor, clip: float | None = None) -> dict | None:
        """Steps 2-5 for tile x. With `defer`, stops after preparing the P^2 rows and returns
        None; `flush` then calls `_finish`, which logs the event."""
        c = self.cfg
        f = _flat(x, c.per_channel)
        m, v, g = tile_stats(f)
        xs, pv, lo_rows = p2_rows(f, c.p, ~self.unsigned, c.p2_subsample)
        self._pending = {"m": m, "v": v, "g": g, "x": xs, "p": pv, "lo_rows": lo_rows,
                         "shape": f.shape[:2], "clip": clip}
        if self.defer and not c.same_tile:
            return None
        return self._finish(p2_torch(xs, pv), log=False)

    def _finish(self, r: torch.Tensor, log: bool = True) -> dict:
        c = self.cfg
        pend, self._pending = self._pending, None
        m, v, g = pend["m"], pend["v"], pend["g"]
        qh, ql = split_quantiles(r, pend["lo_rows"], *pend["shape"])
        signed = ~self.unsigned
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
        if self.t > c.t0:                                                      # A2 warm-up
            ev.update(self._rescale())
        if log:
            self._log(ev, pend["clip"])
        return ev

    def _rescale(self) -> dict:
        c = self.cfg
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
        return {"guard": float(guarded.double().mean()), "dead": float(hold.double().mean())}

    def _log(self, ev: dict, clip: float) -> None:
        ev["clip_mass"] = clip
        ev["scale_mean"] = float(self.scale.mean())
        self.log.append(ev)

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
        if self._pending is not None:
            raise RuntimeError("previous tile's P^2 work is still pending: call flush() first")
        if self.cfg.same_tile:
            ev = self._update(x)
            out, clip = self._quant(x)
        else:
            out, clip = self._quant(x)                                         # Eq. (41)-(43)
            ev = self._update(x, clip)
            if ev is None:                                                     # deferred
                return out
        self._log(ev, clip)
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
