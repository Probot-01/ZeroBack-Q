"""YOLOv8 FP32 training through Ultralytics (plan 1.5, detection).

The recipe is the Ultralytics default (epochs, image size, optimiser, learning rate, mosaic,
scale, translate, left-right flip), adjusted on the validation split only, with two changes
the methodology fixes:
  - no photometric augmentation (P12): hsv_h = hsv_s = hsv_v = 0, and the Albumentations
    stage (blur, CLAHE, grey) is given an empty list so it does nothing even when installed;
  - the training seed is passed to Ultralytics with deterministic=True.
Ultralytics writes last.pt every epoch; an unfinished run resumes from it. Ultralytics stores
weights in fp16; model.pt holds those weights cast back to fp32, and every condition starts
from that same model.pt.
"""
from __future__ import annotations

from pathlib import Path

from . import models

# Augmentation keys Ultralytics would otherwise apply that change pixel values (P12).
NO_PHOTOMETRIC = {"hsv_h": 0.0, "hsv_s": 0.0, "hsv_v": 0.0, "augmentations": []}


def train_yolo(cfg: dict, data_yaml: Path, run_dir: Path, seed: int, arch_key: str,
               device: str) -> dict:
    from ultralytics import YOLO

    family, arch = models.describe(arch_key, nc=1)
    run_dir = Path(run_dir)
    weights_dir = run_dir / "ultralytics" / "weights"
    if _unfinished(run_dir):
        YOLO(str(weights_dir / "last.pt")).train(resume=True)
    elif not (weights_dir / "best.pt").exists():
        init = arch["weights"] if cfg["model"].get("pretrained", True) else arch["cfg"]
        args = {**cfg["recipe"], **NO_PHOTOMETRIC, "data": str(data_yaml), "seed": seed,
                "deterministic": True, "device": device, "project": str(run_dir),
                "name": "ultralytics", "exist_ok": True, "verbose": False}
        YOLO(init).train(**args)
    best = weights_dir / "best.pt"
    model = models.yolo_from_ultralytics(best)
    return {"model": model, "arch": arch, "family": family, "ultralytics_best": str(best),
            "history_csv": str(run_dir / "ultralytics" / "results.csv")}


def _unfinished(run_dir: Path) -> bool:
    """True while Ultralytics' last.pt still carries an optimiser (it strips it when done)."""
    import torch
    last = run_dir / "ultralytics" / "weights" / "last.pt"
    if not last.exists():
        return False
    return torch.load(last, map_location="cpu", weights_only=False).get("optimizer") is not None
