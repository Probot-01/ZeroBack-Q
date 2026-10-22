"""Fake-quant model wrapper and quantizer placement (plan 1.6). See quant/PLACEMENT.md.

`QuantModel(model)` folds BatchNorm into the preceding convolution, then wraps every
nn.Conv2d in a `QConv2d` that fake-quantizes the convolution's input activation (ActQuant) and
its weights (8-bit, per output channel, symmetric). One ActQuant per convolution; it sees the
tensor that actually enters the convolution, so concatenations, residual adds and upsampling
need no quantizer of their own in simulation: their outputs are quantized where they enter the
next convolution, with one shared scale in the per-tensor variant.

Modes for all quantizers (set with `set_mode`):
  "fp32"     no quantization
  "observe"  pass through and feed the HistObserver (static calibration and oracle)
  "static"   fake-quant with fixed (scale, zero) - static PTQ or the oracle
  "zbq"      fake-quant with ZeroBack-Q's per-tile parameters
"""
from __future__ import annotations

import re

import torch
from torch import nn

from .affine import fake_quant, fake_quant_weight, params_from_bounds
from .calibrators import HistObserver, minmax_bounds, mse_bounds


class ActQuant(nn.Module):
    def __init__(self, name: str, channels: int, bits: int, per_channel: bool):
        super().__init__()
        self.name, self.channels, self.bits, self.per_channel = name, channels, bits, per_channel
        self.mode = "fp32"
        n = channels if per_channel else 1
        self.register_buffer("scale", torch.ones(n))
        self.register_buffer("zero", torch.zeros(n))
        self.observer: HistObserver | None = None
        self.zbq = None              # zbq.core.ZBQ, attached by the caller
        self.tap = None              # optional callable(name, x) for fidelity metrics

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.tap is not None:
            self.tap(self.name, x)
        if self.mode == "fp32":
            return x
        if self.mode == "observe":
            self.observer.observe(x)
            return x
        if self.mode == "static":
            return fake_quant(x, self.scale, self.zero, self.bits)
        if self.mode == "zbq":
            return self.zbq(x).to(x.dtype)
        raise ValueError(self.mode)


class QConv2d(nn.Module):
    def __init__(self, conv: nn.Conv2d, name: str, bits: int, per_channel: bool,
                 weight_bits: int = 8):
        super().__init__()
        self.conv = conv
        self.act = ActQuant(name, conv.in_channels, bits, per_channel)
        self.weight_bits = weight_bits
        self.quant_weights = False

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.act(x)
        if not self.quant_weights:
            return self.conv(x)
        w = fake_quant_weight(self.conv.weight, self.weight_bits)
        return self.conv._conv_forward(x, w, self.conv.bias)


# --------------------------------------------------------------------------- BN folding
@torch.no_grad()
def fold_bn(conv: nn.Conv2d, bn: nn.BatchNorm2d) -> nn.Conv2d:
    std = (bn.running_var + bn.eps).sqrt()
    w = conv.weight * (bn.weight / std).reshape(-1, 1, 1, 1)
    b = conv.bias if conv.bias is not None else torch.zeros_like(bn.running_mean)
    b = (b - bn.running_mean) * bn.weight / std + bn.bias
    new = nn.Conv2d(conv.in_channels, conv.out_channels, conv.kernel_size, conv.stride,
                    conv.padding, conv.dilation, conv.groups, True, conv.padding_mode)
    new.weight.copy_(w)
    new.bias = nn.Parameter(b)
    return new.to(conv.weight.device)


_CONV_BN = re.compile(r"^conv(\d*)$")


def fold_all_bn(model: nn.Module) -> int:
    """Fold Conv2d->BatchNorm2d pairs: consecutive children of an nn.Sequential, and sibling
    attributes `conv<k>`/`bn<k>` (k may be empty): Ultralytics `Conv` (.conv/.bn) and the
    torchvision ResNet stem and blocks of the U-Net encoder (.conv1/.bn1, .conv2/.bn2), where
    each BatchNorm directly follows its convolution. Returns the number folded."""
    n = 0
    for mod in list(model.modules()):
        if isinstance(mod, nn.Sequential):
            kids = list(mod._modules.items())
            for (ka, a), (kb, b) in zip(kids, kids[1:]):
                if isinstance(a, nn.Conv2d) and isinstance(b, nn.BatchNorm2d):
                    mod._modules[ka] = fold_bn(a, b)
                    mod._modules[kb] = nn.Identity()
                    n += 1
            continue
        for key, conv in list(mod._modules.items()):
            m = _CONV_BN.match(key)
            bn = mod._modules.get(f"bn{m.group(1)}") if m else None
            if isinstance(conv, nn.Conv2d) and isinstance(bn, nn.BatchNorm2d):
                mod._modules[key] = fold_bn(conv, bn)
                mod._modules[f"bn{m.group(1)}"] = nn.Identity()
                n += 1
    return n


# ------------------------------------------------------------------------------- wrapper
_YOLO_HEAD_LAST = re.compile(r"\.cv[23]\.\d+\.2$")   # final Conv2d of each Detect branch


def default_high_precision(order: list[str], qconvs: dict) -> set[str]:
    """Q4 first and last layers. First: the first convolution run. Last: the final conv of
    every box and class branch of a YOLOv8 Detect head (6 convs) when present, else the last
    convolution run. Convs with fixed weights (the DFL conv) are never chosen as last."""
    if not order:
        return set()
    trainable = [n for n in order if qconvs[n].conv.weight.requires_grad]
    head = {n for n in trainable if _YOLO_HEAD_LAST.search(n)}
    return {order[0]} | (head or ({trainable[-1]} if trainable else set()))


class QuantModel(nn.Module):
    def __init__(self, model: nn.Module, bits: int, per_channel: bool,
                 high_precision: set[str] | None = None, example: torch.Tensor | None = None):
        """bits: activation bit-width (8, or 4 for W8A4). high_precision: names of the
        convolutions kept at 8 bits in INT4 runs (Q4); by default `default_high_precision`
        on the execution order, found by running `example` once."""
        super().__init__()
        self.model = model.eval()
        self.n_folded = fold_all_bn(self.model)
        self.qconvs: dict[str, QConv2d] = {}
        for name, mod in list(self.model.named_modules()):
            for cname, child in list(mod.named_children()):
                if isinstance(child, nn.Conv2d):
                    full = f"{name}.{cname}" if name else cname
                    q = QConv2d(child, full, bits, per_channel)
                    setattr(mod, cname, q)
                    self.qconvs[full] = q
        if high_precision is None and example is not None:
            order = self.execution_order(example)
            high_precision = default_high_precision(order, self.qconvs)
        self.high_precision = high_precision or set()
        for n in self.high_precision:
            self.qconvs[n].act.bits = 8

    @torch.no_grad()
    def execution_order(self, example: torch.Tensor) -> list[str]:
        order: list[str] = []
        hooks = [q.register_forward_pre_hook(lambda m, i, n=n: order.append(n))
                 for n, q in self.qconvs.items()]
        self.model(example)
        for h in hooks:
            h.remove()
        return list(dict.fromkeys(order))

    def quantizers(self) -> dict[str, ActQuant]:
        return {n: q.act for n, q in self.qconvs.items()}

    def set_mode(self, mode: str, weights: bool | None = None) -> None:
        for q in self.qconvs.values():
            q.act.mode = mode
            if weights is not None:
                q.quant_weights = weights

    def forward(self, x):
        return self.model(x)

    # -------------------------------------------------------------------- calibration
    @torch.no_grad()
    def calibrate(self, tiles, method: str = "mse") -> dict[str, tuple]:
        """Static PTQ (or the oracle, on one bin's tiles). Returns {name: (alpha, beta)}."""
        for a in self.quantizers().values():
            a.observer = HistObserver(a.per_channel)
        self.set_mode("observe", weights=True)
        for x in tiles:
            self.model(x)
        for a in self.quantizers().values():
            a.observer.start_hist()
        for x in tiles:
            self.model(x)
        out = {}
        for n, a in self.quantizers().items():
            alpha, beta = (mse_bounds(a.observer, a.bits) if method == "mse"
                           else minmax_bounds(a.observer))
            s, z = params_from_bounds(alpha, beta, a.bits)
            a.scale.copy_(s.to(a.scale.device))
            a.zero.copy_(z.to(a.zero.device))
            out[n] = (alpha, beta)
        self.set_mode("static", weights=True)
        return out

    def get_params(self) -> dict[str, tuple[torch.Tensor, torch.Tensor]]:
        return {n: (a.scale.clone(), a.zero.clone()) for n, a in self.quantizers().items()}

    def set_params(self, params: dict) -> None:
        for n, (s, z) in params.items():
            a = self.quantizers()[n]
            a.scale.copy_(s)
            a.zero.copy_(z)
