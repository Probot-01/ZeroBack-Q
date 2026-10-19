"""U-Net FP32 training loop (plan 1.5, segmentation).

segmentation-models-pytorch ships models, not a training recipe, so the loop is the plain one
its examples use: Adam, cross-entropy plus Dice, cosine learning-rate decay, best epoch chosen
by validation mIoU. Every number is in configs/train/<dataset>.yaml and is adjusted on the
validation split only. Augmentation is geometric only (P12).

last.pt is written after every epoch (model, optimiser, scheduler, epoch, best weights), so a
lost Colab or Kaggle session resumes from the last finished epoch. The shuffle order and the
augmentation draws depend only on (seed, epoch, tile), so a resumed run repeats them.
"""
from __future__ import annotations

import json
import time
from pathlib import Path

import pandas as pd
import torch
from torch import nn

from common.seeding import set_seed

from . import data as tdata
from . import evaluate, models


def _loss(n_classes: int, recipe: dict):
    import segmentation_models_pytorch as smp
    ce = nn.CrossEntropyLoss(ignore_index=tdata.IGNORE_INDEX)
    dice = smp.losses.DiceLoss(mode="multiclass", ignore_index=tdata.IGNORE_INDEX)
    w = float(recipe.get("dice_weight", 1.0))
    return lambda logits, y: ce(logits, y) + (w * dice(logits, y) if w else 0.0)


def train_unet(dataset: str, cfg: dict, data_cfg: dict, table: pd.DataFrame, norm: dict,
               run_dir: Path, seed: int, arch_key: str, device: str) -> dict:
    """Train one seed. Returns {"model": best nn.Module (eval, fp32), "history": [...],
    "best_epoch": int, "arch": dict}."""
    recipe = cfg["recipe"]
    n_cls = tdata.SEG_CLASSES[dataset]
    bands = len(norm["mean"])          # 13 L1C bands, or 3 RGB for SpaceNet
    family, arch = models.describe(arch_key, in_channels=bands, classes=n_cls)
    set_seed(seed)
    model = models.build_unet(arch["encoder"], bands, n_cls,
                              pretrained=cfg["model"].get("pretrained", True)).to(device)
    opt = torch.optim.Adam(model.parameters(), lr=float(recipe["lr"]),
                           weight_decay=float(recipe.get("weight_decay", 0.0)))
    epochs = int(recipe["epochs"])
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)
    use_amp = bool(recipe.get("amp", False)) and device.startswith("cuda")
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)
    loss_fn = _loss(n_cls, recipe)

    train_rows = tdata.roles(table, "train")
    val_rows = tdata.roles(table, cfg["val_role"])
    ds = tdata.SegTiles(dataset, train_rows, data_cfg, norm, augment=True, seed=seed)
    workers = int(recipe.get("workers", 0))

    last = Path(run_dir) / "last.pt"
    start, best, best_state, history = 0, -1.0, None, []
    if last.exists():
        ck = torch.load(last, map_location=device, weights_only=False)
        model.load_state_dict(ck["model"])
        opt.load_state_dict(ck["opt"])
        sched.load_state_dict(ck["sched"])
        scaler.load_state_dict(ck["scaler"])
        start, best, best_state, history = ck["epoch"] + 1, ck["best"], ck["best_state"], ck["history"]
        print(f"  resumed {run_dir.name} at epoch {start}", flush=True)

    patience = int(recipe.get("patience", epochs))
    for epoch in range(start, epochs):
        if history and epoch - max(h["epoch"] for h in history if h["mIoU"] == best) > patience:
            break
        t0 = time.time()
        ds.set_epoch(epoch)
        g = torch.Generator().manual_seed(seed * 100_003 + epoch)
        loader = torch.utils.data.DataLoader(ds, batch_size=int(recipe["batch"]), shuffle=True,
                                             generator=g, num_workers=workers, drop_last=False)
        model.train()
        total, n = 0.0, 0
        for x, y, _ in loader:
            x, y = x.to(device), y.to(device)
            opt.zero_grad(set_to_none=True)
            with torch.autocast(device_type="cuda", enabled=use_amp):
                loss = loss_fn(model(x), y)
            scaler.scale(loss).backward()
            scaler.step(opt)
            scaler.update()
            total += loss.item() * len(x)
            n += len(x)
        sched.step()
        model.eval()
        val = evaluate.eval_segmentation(model, dataset, val_rows, data_cfg, norm,
                                         batch=int(recipe["batch"]))["all"]["mIoU"]
        history.append({"epoch": epoch, "train_loss": total / max(n, 1), "mIoU": val,
                        "lr": sched.get_last_lr()[0], "seconds": round(time.time() - t0, 1)})
        if val > best:
            best = val
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        tmp = last.with_suffix(".tmp")
        torch.save({"model": model.state_dict(), "opt": opt.state_dict(),
                    "sched": sched.state_dict(), "scaler": scaler.state_dict(), "epoch": epoch,
                    "best": best, "best_state": best_state, "history": history}, tmp)
        tmp.replace(last)
        (Path(run_dir) / "history.json").write_text(json.dumps(history, indent=1))
        print(f"  {run_dir.name} epoch {epoch}: loss {history[-1]['train_loss']:.4f} "
              f"val mIoU {val:.4f}", flush=True)

    model.load_state_dict(best_state)
    model.float().eval()
    best_epoch = max(history, key=lambda h: h["mIoU"])["epoch"]
    return {"model": model.cpu(), "history": history, "best_epoch": best_epoch, "arch": arch,
            "family": family}
