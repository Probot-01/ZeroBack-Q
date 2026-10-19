"""FP32 training command line (plan 1.5).

  python -m train.cli fit      --dataset ssdd|hrsid|cloudsen12|sen1floods11 [--seeds 0 1 2]
                               [--device cuda:0] [--backup] [--config FILE] [--runs-dir DIR]
  python -m train.cli register --dataset D [--backup]   rebuild the registry entry from runs/
  python -m train.cli show                              print runs/fp32_checkpoints.json

--runs-dir (default runs/ in the repo) puts the run folders, runs/index.csv and the registry
somewhere else, e.g. a mounted Google Drive folder so a lost Colab session keeps them. The
folder should be named `runs`: registry paths are relative to its parent.

`fit` trains each seed (skipping finished ones, resuming unfinished ones), freezes model.pt,
scores validation and test per bin, applies the adequacy criterion and writes the registry.
If the criterion fails, the printed action is `fit --backup`, which trains the D4 backup
(YOLOv8s or the ResNet-34 U-Net) and records the switch with the failed result as its reason.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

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
    p.add_argument("--runs-dir", type=Path, default=REPO_ROOT / "runs")
    a = p.parse_args(argv)
    if a.command == "show":
        print((a.runs_dir / run.REGISTRY).read_text())
        return
    cfg, data_cfg = run.load_cfgs(a.dataset, a.config)
    if a.command == "fit":
        entry = run.fit(a.dataset, cfg, data_cfg, a.seeds, a.backup, a.runs_dir,
                        device=a.device)
    else:
        entry = run.register(a.dataset, cfg, a.backup, a.runs_dir)
    print(json.dumps(entry["adequacy"], indent=1, default=float))


if __name__ == "__main__":
    main()
