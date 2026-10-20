"""Models, frozen FP32 checkpoints and the shared inference path (plan 1.5; D4, Q2, Q3).

Main models and D4 backups:
  detection     YOLOv8n, backup YOLOv8s (Ultralytics, COCO-pretrained, 1 class "ship").
                SAR is one channel; Ultralytics reads the grey JPEG as 3 equal channels, so the
                COCO weights load unchanged (methodology section 5).
  segmentation  U-Net with a ResNet-18 encoder, backup ResNet-34 (segmentation-models-pytorch,
                ImageNet encoder). smp widens the first convolution to 13 bands by cycling the
                pretrained RGB filters and scaling them by 3/13.

Frozen checkpoint (model.pt), read by every later step through load_frozen():
  {"format": "zbq-fp32-v1", "family": "yolov8" | "unet", "arch": {...},
   "state_dict": fp32 tensors, "preprocess": {...}, "meta": {...}}
Its sha256 goes into the run record and runs/fp32_checkpoints.json.
"""
from __future__ import annotations

import hashlib
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch import nn

FORMAT = "zbq-fp32-v1"
ARCHS = {"yolov8n": {"family": "yolov8", "cfg": "yolov8n.yaml", "weights": "yolov8n.pt"},
         "yolov8s": {"family": "yolov8", "cfg": "yolov8s.yaml", "weights": "yolov8s.pt"},
         "unet_resnet18": {"family": "unet", "encoder": "resnet18"},
         "unet_resnet34": {"family": "unet", "encoder": "resnet34"}}


def build_unet(encoder: str, in_channels: int, classes: int, pretrained: bool) -> nn.Module:
    import segmentation_models_pytorch as smp
    return smp.Unet(encoder_name=encoder, encoder_weights="imagenet" if pretrained else None,
                    in_channels=in_channels, classes=classes)


def build_yolo(cfg: str, nc: int = 1, cls_width: int | None = None) -> nn.Module:
    """DetectionModel from its yaml. cls_width is the hidden width of the class branch (Detect
    cv3). Built from the yaml it depends on nc (64 for YOLOv8n with 1 class), but a model
    fine-tuned from COCO weights keeps the COCO width (80) and only gets a new last conv: since
    Ultralytics 8.4, DetectionModel.load rebuilds the branch at the source width. Passing the
    width from the checkpoint rebuilds the same layout here."""
    from ultralytics.nn.tasks import DetectionModel
    model = DetectionModel(cfg, ch=3, nc=nc, verbose=False)
    head = model.model[-1]
    if cls_width is None or head.cv3[0][-1].in_channels == cls_width:
        return model
    wide = DetectionModel(cfg, ch=3, nc=cls_width, verbose=False).model[-1]
    for attr in ("cv3", "one2one_cv3"):
        src = getattr(wide, attr, None)
        if src is None or getattr(head, attr, None) is None:
            continue
        for branch in src:
            branch[-1] = nn.Conv2d(branch[-1].in_channels, nc, 1)
        setattr(head, attr, src)
    if head.cv3[0][-1].in_channels != cls_width:
        raise ValueError(f"cannot rebuild a class branch of width {cls_width} from {cfg}")
    return model


def yolo_cls_width(state_dict: dict) -> int | None:
    """Hidden width of the Detect class branch in a YOLOv8 state_dict (cv3.0.2: [nc, width])."""
    keys = [k for k in state_dict if k.endswith(".cv3.0.2.weight") and "one2one" not in k]
    return int(state_dict[keys[0]].shape[1]) if keys else None


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while block := f.read(1 << 20):
            h.update(block)
    return h.hexdigest()


def save_frozen(path: Path, family: str, arch: dict, model: nn.Module, preprocess: dict,
                meta: dict | None = None) -> str:
    """Write model.pt with fp32 weights and return its sha256."""
    sd = {k: v.detach().float().cpu().clone() if v.is_floating_point() else v.detach().cpu().clone()
          for k, v in model.state_dict().items()}
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    torch.save({"format": FORMAT, "family": family, "arch": arch, "state_dict": sd,
                "preprocess": preprocess, "meta": meta or {}}, tmp)
    tmp.replace(path)
    return sha256(path)


def load_frozen(path: Path, expect_sha256: str | None = None) -> tuple[nn.Module, dict]:
    """(model in eval mode, fp32, CPU; checkpoint dict without the weights)."""
    path = Path(path)
    if expect_sha256 and sha256(path) != expect_sha256:
        raise ValueError(f"{path}: sha256 does not match the registry")
    ck = torch.load(path, map_location="cpu", weights_only=False)
    if ck.get("format") != FORMAT:
        raise ValueError(f"{path}: not a {FORMAT} checkpoint")
    a = ck["arch"]
    if ck["family"] == "yolov8":
        model = build_yolo(a["cfg"], a["nc"], yolo_cls_width(ck["state_dict"]))
    elif ck["family"] == "unet":
        model = build_unet(a["encoder"], a["in_channels"], a["classes"], pretrained=False)
    else:
        raise ValueError(ck["family"])
    model.load_state_dict(ck["state_dict"])
    model.float().eval()
    return model, {k: v for k, v in ck.items() if k != "state_dict"}


def yolo_from_ultralytics(weights: Path) -> nn.Module:
    """The trained DetectionModel inside an Ultralytics best.pt, cast to fp32."""
    ck = torch.load(weights, map_location="cpu", weights_only=False)
    m = ck.get("ema") or ck["model"]
    return m.float().eval()


# ------------------------------------------------------------------- preprocessing specs
def preprocess_spec(family: str, *, imgsz: int | None = None, norm: dict | None = None) -> dict:
    if family == "yolov8":
        # Ultralytics' own input path: letterbox to imgsz (pad value 114), BGR->RGB, /255.
        return {"kind": "letterbox_255", "imgsz": int(imgsz), "pad_value": 114,
                "channels": "grey repeated to 3"}
    return {"kind": "band_standardise", "mean": list(norm["mean"]), "std": list(norm["std"]),
            "nan_to": 0.0, "bands": len(norm["mean"])}


# ------------------------------------------------------------------------ inference path
def _zbq_streams(model: nn.Module) -> int | None:
    """Number of streams when `model` is a QuantModel in "zbq" mode, else None."""
    from quant.qmodel import QuantModel
    if not isinstance(model, QuantModel):
        return None
    zs = [a.zbq for a in model.quantizers().values() if a.mode == "zbq" and a.zbq is not None]
    return zs[0].S if zs else None


def forward(model: nn.Module, x: torch.Tensor):
    """model(x), except for a QuantModel in "zbq" mode: there each of the S streams takes one
    tile per step, so x is fed S images at a time, in order, through `zbq.attach.zbq_forward`
    (one batched P^2 call per step). With one stream, image i is tile i of that stream."""
    s = _zbq_streams(model)
    if s is None:
        return model(x)
    from zbq.attach import zbq_forward
    if x.shape[0] % s:
        raise ValueError(f"ZeroBack-Q runs {s} streams; a batch of {x.shape[0]} images does "
                         "not split into whole steps")
    outs = [zbq_forward(model, x[i:i + s]) for i in range(0, x.shape[0], s)]
    if isinstance(outs[0], (list, tuple)):          # YOLOv8 eval output: (pred, feature maps)
        return (torch.cat([o[0] for o in outs]),)
    return torch.cat(outs)


def letterbox(img: np.ndarray, imgsz: int, pad_value: int = 114):
    """Square letterbox as Ultralytics does it. Returns (CHW float tensor 0..1, ratio, (dw, dh))."""
    import cv2
    h, w = img.shape[:2]
    r = min(imgsz / h, imgsz / w)
    nh, nw = int(round(h * r)), int(round(w * r))
    if (nh, nw) != (h, w):
        img = cv2.resize(img, (nw, nh), interpolation=cv2.INTER_LINEAR)
    dh, dw = (imgsz - nh) / 2, (imgsz - nw) / 2
    top, bottom = int(round(dh - 0.1)), int(round(dh + 0.1))
    left, right = int(round(dw - 0.1)), int(round(dw + 0.1))
    img = cv2.copyMakeBorder(img, top, bottom, left, right, cv2.BORDER_CONSTANT,
                             value=(pad_value,) * 3)
    x = torch.from_numpy(np.ascontiguousarray(img.transpose(2, 0, 1))).float() / 255.0
    return x, r, (left, top)


def read_sar_rgb(path: str) -> np.ndarray:
    """Grey SAR JPEG as 3 equal channels (H, W, 3) uint8, as Ultralytics loads it."""
    from PIL import Image
    with Image.open(path) as im:
        g = np.asarray(im.convert("L"))
    return np.repeat(g[:, :, None], 3, axis=2)


@torch.no_grad()
def detect(model: nn.Module, images: list[np.ndarray], imgsz: int, conf: float = 0.001,
           iou: float = 0.7, max_det: int = 300, batch: int = 16) -> list[dict]:
    """Boxes (xyxy, original pixels), scores, labels per image. Works for any nn.Module with the
    DetectionModel interface, including a QuantModel wrapping one. conf/iou/max_det are the
    Ultralytics validation defaults."""
    try:
        from ultralytics.utils.nms import non_max_suppression
    except ImportError:       # Ultralytics releases before utils/nms.py
        from ultralytics.utils.ops import non_max_suppression
    out = []
    for s in range(0, len(images), batch):
        chunk = images[s:s + batch]
        prep = [letterbox(im, imgsz) for im in chunk]
        x = torch.stack([p[0] for p in prep]).to(next(model.parameters()).device)
        y = forward(model, x)
        y = y[0] if isinstance(y, (list, tuple)) else y
        dets = non_max_suppression(y, conf_thres=conf, iou_thres=iou, max_det=max_det)
        for d, (_, r, (pl, pt)), im in zip(dets, prep, chunk):
            d = d.cpu().numpy()
            b = d[:, :4].copy()
            b[:, [0, 2]] = (b[:, [0, 2]] - pl) / r
            b[:, [1, 3]] = (b[:, [1, 3]] - pt) / r
            h, w = im.shape[:2]
            b[:, [0, 2]] = b[:, [0, 2]].clip(0, w)
            b[:, [1, 3]] = b[:, [1, 3]].clip(0, h)
            out.append({"boxes": b, "scores": d[:, 4], "labels": d[:, 5].astype(int)})
    return out


@torch.no_grad()
def segment(model: nn.Module, x: torch.Tensor) -> torch.Tensor:
    """Class map (B, H, W) from normalised (B, bands, H, W) input."""
    return forward(model, x.to(next(model.parameters()).device)).argmax(1).cpu()


def describe(arch_key: str, **extra: Any) -> tuple[str, dict]:
    a = dict(ARCHS[arch_key])
    family = a.pop("family")
    a.update(extra)
    return family, a
