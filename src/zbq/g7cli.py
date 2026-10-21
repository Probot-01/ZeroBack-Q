"""ZeroBack-Q on validation streams, G7 and the eta = 0 check (plan 1.12).

  python -m zbq.g7cli run --dataset hrsid [--seeds 0 1 2] [--device cuda:0] [--runs-dir runs]
      static PTQ, eta = 0, ZeroBack-Q per-bin clean streams and the playback stream (GPU);
      every registered seed unless --seeds is given
  python -m zbq.g7cli g7 --dataset hrsid [--runs-dir runs]
      the G7 note, g7.json and playback plots from those records (CPU)
"""
from __future__ import annotations

import argparse
from pathlib import Path

from common.config import REPO_ROOT

from . import validate


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(prog="zbq.g7cli")
    ap.add_argument("command", choices=["run", "g7"])
    ap.add_argument("--dataset", required=True)
    ap.add_argument("--seeds", type=int, nargs="*")
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--config")
    ap.add_argument("--runs-dir", default=str(REPO_ROOT / "runs"))
    a = ap.parse_args(argv)
    cfg = validate.load_cfg(a.config)
    if a.command == "run":
        validate.run(a.dataset, cfg, a.seeds, Path(a.runs_dir), a.device)
    else:
        res = validate.analyse(a.dataset, cfg, Path(a.runs_dir))
        print((res["out_dir"] / "g7.md").read_text())


if __name__ == "__main__":
    main()
