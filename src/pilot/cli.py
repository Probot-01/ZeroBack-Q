"""Pilot P0 and G1 (plan 1.10).

  python -m pilot.cli run --dataset hrsid [--seeds 0 1 2] [--device cuda:0] [--runs-dir runs]
      FP32, static PTQ and oracle predictions on test, one run record per condition (GPU);
      every registered seed unless --seeds is given
  python -m pilot.cli g1 --dataset hrsid [--runs-dir runs]
      pilot table, severity plots and the G1 note from those records (CPU)
"""
from __future__ import annotations

import argparse
from pathlib import Path

from common.config import REPO_ROOT

from . import g1, run


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(prog="pilot.cli")
    ap.add_argument("command", choices=["run", "g1"])
    ap.add_argument("--dataset", required=True)
    ap.add_argument("--seeds", type=int, nargs="*")
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--config")
    ap.add_argument("--runs-dir", default=str(REPO_ROOT / "runs"))
    a = ap.parse_args(argv)
    cfg = run.load_cfg(a.config)
    if a.command == "run":
        run.run(a.dataset, cfg, a.seeds, Path(a.runs_dir), a.device)
    else:
        res = g1.analyse(a.dataset, cfg, Path(a.runs_dir))
        print((res["out_dir"] / "g1.md").read_text())


if __name__ == "__main__":
    main()
