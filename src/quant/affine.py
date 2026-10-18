"""Uniform affine quantizer, proposal Eqs. (1)-(4).

Shapes: per-channel parameters are 1-D tensors of length C and broadcast over (N, C, H, W);
per-tensor parameters have length 1. `params_from_bounds` is the single place where bounds
become (scale, zero-point), so static PTQ, the oracle and ZeroBack-Q share it.
"""
from __future__ import annotations

import torch

EPS_MIN = 1e-5  # minimum interval width, Eq. (32); the proposal gives no value


def qmax(bits: int) -> int:
    return 2 ** bits - 1


def params_from_bounds(alpha: torch.Tensor, beta: torch.Tensor, bits: int,
                       eps_min: float = EPS_MIN) -> tuple[torch.Tensor, torch.Tensor]:
    """Eqs. (1)-(2), with the width guard of Eq. (32)."""
    beta = torch.maximum(beta, alpha + eps_min)
    scale = (beta - alpha) / qmax(bits)
    zero = torch.clamp(torch.round(-alpha / scale), 0, qmax(bits))
    return scale, zero


def _view(p: torch.Tensor, x: torch.Tensor) -> torch.Tensor:
    if p.numel() == 1:
        return p.reshape(1)
    shape = [1] * x.dim()
    shape[1] = -1
    return p.reshape(shape)


def quantize(x: torch.Tensor, scale: torch.Tensor, zero: torch.Tensor, bits: int) -> torch.Tensor:
    """Eq. (3): integer codes in [0, 2^b - 1] (returned as float)."""
    return torch.clamp(torch.round(x / _view(scale, x)) + _view(zero, x), 0, qmax(bits))


def dequantize(code: torch.Tensor, scale: torch.Tensor, zero: torch.Tensor) -> torch.Tensor:
    """Eq. (4)."""
    return _view(scale, code) * (code - _view(zero, code))


def fake_quant(x: torch.Tensor, scale: torch.Tensor, zero: torch.Tensor, bits: int) -> torch.Tensor:
    return dequantize(quantize(x, scale, zero, bits), scale, zero)


def clip_bounds(scale: torch.Tensor, zero: torch.Tensor, bits: int) -> tuple[torch.Tensor, torch.Tensor]:
    """The representable interval [alpha, beta] actually used by (scale, zero)."""
    return -zero * scale, (qmax(bits) - zero) * scale


# ------------------------------------------------------------------------------ weights
def weight_params(w: torch.Tensor, bits: int = 8) -> tuple[torch.Tensor, torch.Tensor]:
    """Per-output-channel symmetric weight quantization from max |w| (placement spec)."""
    amax = w.detach().abs().reshape(w.shape[0], -1).amax(dim=1).clamp_min(1e-12)
    half = 2 ** (bits - 1) - 1
    scale = amax / half
    return scale, torch.zeros_like(scale)


def fake_quant_weight(w: torch.Tensor, bits: int = 8) -> torch.Tensor:
    scale, _ = weight_params(w, bits)
    half = 2 ** (bits - 1) - 1
    s = scale.reshape(-1, *([1] * (w.dim() - 1)))
    return torch.clamp(torch.round(w / s), -half, half) * s
