"""FP32 training command line (plan 1.5).

  python -m train.cli fit      --dataset ssdd|hrsid|cloudsen12|sen1floods11 [--seeds 0 1 2]
                               [--device cuda:0] [--backup] [--config FILE]
  python -m train.cli register --dataset D [--backup]   rebuild the registry entry from runs/
  python -m train.cli show                              print runs/fp32_checkpoints.json

`fit` trains each seed (skipping finished ones, resuming unfinished ones), freezes model.pt,
scores validation and test per bin, applies the adequacy criterion and writes the registry.
If the criterion fails, the printed action is `fit --backup`, which trains the D4 backup
(YOLOv8s or the ResNet-34 U-Net) and records the switch with the failed result as its reason.
"""
from __future__ import annotations

import argparse
import json

from common.config import REPO_ROOT

from . import run


def main(argv=None) -> None:
    p = argparse.ArgumentParser(prog="train.cli")
    p.add_argument("command", choices=["fit", "register", "show"])
    p.add_argument("--dataset")
    p.add_argument("--seeds", type=int, nargs="*")
    p.add_argument("--device", default="cuda:0")
    p.add_argument("--backup", action="store_true")
    p.add_argument("--config")
    a = p.parse_args(argv)
    if a.command == "show":
        print((REPO_ROOT / "runs" / run.REGISTRY).read_text())
        return
    cfg, data_cfg = run.load_cfgs(a.dataset, a.config)
    if a.command == "fit":
        entry = run.fit(a.dataset, cfg, data_cfg, a.seeds, a.backup, device=a.device)
    else:
        entry = run.register(a.dataset, cfg, a.backup, REPO_ROOT / "runs")
    print(json.dumps(entry["adequacy"], indent=1, default=float))


if __name__ == "__main__":
    main()
