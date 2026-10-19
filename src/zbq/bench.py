"""G2 timing: per-tile cost of ZeroBack-Q on YOLOv8n and the ResNet-18 U-Net (untrained weights).

    PYTHONPATH=src python -m zbq.bench [--device cpu|cuda] [--tiles 3] [--sub 256 1024]

Modes per model and subsample:
  numpy    the earlier path: P^2 per quantizer through the numpy loop (p2_batched_numpy)
  torch    P^2 per quantizer through p2_torch
  onecall  zbq_forward: one p2_torch call over all quantizers of the tile
Prints one markdown row per model with seconds per tile (median over tiles after one warm-up).
"""
from __future__ import annotations

import argparse
import statistics
import time

import numpy as np
import torch

from quant.qmodel import QuantModel

from . import core
from .attach import attach, zbq_forward
from .core import ZBQConfig
from .p2 import p2_batched_numpy, p2_torch


def legacy_p2(x: torch.Tensor, p, lengths=None) -> torch.Tensor:
    """The earlier path: numpy P^2, one call per distinct p, on the CPU."""
    a = x.detach().cpu().numpy()
    pv = p.cpu().numpy() if isinstance(p, torch.Tensor) else np.full(len(a), p)
    out = np.empty(len(a))
    for pp in np.unique(pv):
        rows = pv == pp
        out[rows] = p2_batched_numpy(a[rows], float(pp))
    return torch.from_numpy(out).to(x.device)


def models():
    from segmentation_models_pytorch import Unet
    from ultralytics.nn.tasks import DetectionModel
    return {"YOLOv8n": (lambda: DetectionModel("yolov8n.yaml", verbose=False), 3),
            "ResNet-18 U-Net": (lambda: Unet("resnet18", encoder_weights=None, in_channels=13,
                                             classes=2), 13)}


def sync(dev):
    if dev.type == "cuda":
        torch.cuda.synchronize()


@torch.no_grad()
def run(name, make, cin, dev, size, tiles, subs):
    torch.manual_seed(0)
    ex = torch.randn(1, cin, size, size)
    qm = QuantModel(make().eval(), bits=8, per_channel=True, example=ex).to(dev)
    qs = qm.quantizers()
    chans = sum(a.channels for a in qs.values()) if hasattr(next(iter(qs.values())), "channels") \
        else None
    xs = [torch.randn(1, cin, size, size, device=dev) for _ in range(tiles + 1)]
    qm.set_mode("fp32", weights=True)
    t_fp = []
    for x in xs:
        sync(dev); t = time.perf_counter(); qm(x); sync(dev); t_fp.append(time.perf_counter() - t)
    row = {"model": name, "quantizers": len(qs), "channels": chans,
           "fp32": statistics.median(t_fp[1:])}
    for m in subs:
        attach(qm, [xs[0]], ZBQConfig(eta=0.05, t0=0, p2_subsample=m))
        for mode in ("numpy", "torch", "onecall"):
            core.p2_torch = legacy_p2 if mode == "numpy" else p2_torch
            ts = []
            for x in xs:
                sync(dev); t = time.perf_counter()
                zbq_forward(qm, x) if mode == "onecall" else qm(x)
                sync(dev); ts.append(time.perf_counter() - t)
            row[f"{mode}@{m}"] = statistics.median(ts[1:])
    core.p2_torch = p2_torch
    return row


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--tiles", type=int, default=3)
    ap.add_argument("--size", type=int, default=512)
    ap.add_argument("--sub", type=int, nargs="+", default=[256, 1024])
    a = ap.parse_args()
    dev = torch.device(a.device)
    print(f"device={dev} torch={torch.__version__} threads={torch.get_num_threads()}")
    for name, (make, cin) in models().items():
        r = run(name, make, cin, dev, a.size, a.tiles, a.sub)
        print(" | ".join(f"{k}={v:.3f}" if isinstance(v, float) else f"{k}={v}"
                         for k, v in r.items()), flush=True)


if __name__ == "__main__":
    main()
