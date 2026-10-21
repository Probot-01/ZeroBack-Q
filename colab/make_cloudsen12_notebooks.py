"""Writes the CloudSEN12 Kaggle notebooks (plan 1.5): four download notebooks, one per part of
the raw data, and the training notebook. Run from the repo root after editing this file:

    python colab/make_cloudsen12_notebooks.py

CloudSEN12 (~71 GB without the L2A_AOT files, which training does not read) is too big for one
Kaggle notebook output (20 GB), so it is fetched from Hugging Face in four parts of <18 GB, each
the output of its own notebook. The training notebook attaches all four outputs, links the
files into raw/cloudsen12 without copying them, and trains with a time limit so every session
saves its output before Kaggle's 12-hour cap; the next session resumes from last.pt.

The notebooks use the code bundle at phase1/kaggle (f1eeb66) unchanged, so CloudSEN12 records
the same code commit and environment lock as the other three datasets.
"""
from __future__ import annotations

import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = "csaybar/CloudSEN12-high"
BANDS = ["B1", "B2", "B3", "B4", "B5", "B6", "B7", "B8", "B8A", "B9", "B10", "B11", "B12"]

# Which raw files each download notebook fetches. Together: every file training reads, once.
PARTS = {
    1: [f"train/L1C_{b}.dat" for b in BANDS[0:4]],
    2: [f"train/L1C_{b}.dat" for b in BANDS[4:8]],
    3: [f"train/L1C_{b}.dat" for b in BANDS[8:12]],
    4: [f"train/L1C_{BANDS[12]}.dat", "train/LABEL_manual_hq.dat", "train/metadata.csv"]
       + [f"{s}/{f}" for s in ("val", "test")
          for f in [f"L1C_{b}.dat" for b in BANDS] + ["LABEL_manual_hq.dat", "metadata.csv"]],
}


def nb(cells: list[tuple[str, str]]) -> dict:
    out = []
    for kind, src in cells:
        cell = {"cell_type": kind, "metadata": {}, "source": src.strip("\n").splitlines(True)}
        if kind == "code":
            cell.update(execution_count=None, outputs=[])
        out.append(cell)
    return {"cells": out, "metadata": {"kernelspec": {"display_name": "Python 3",
                                                      "language": "python", "name": "python3"}},
            "nbformat": 4, "nbformat_minor": 4}


FIND_BUNDLE = '''
import glob, os, subprocess
bundles = glob.glob("/kaggle/input/**/zbq-code.bundle", recursive=True)
assert bundles, "add the Kaggle Dataset holding zbq-code.bundle as an input (Add Input)"
BUNDLE = bundles[0]
'''


def part_notebook(part: int) -> dict:
    files = PARTS[part]
    return nb([
        ("markdown", f'''
# ZeroBack-Q: CloudSEN12 raw data, part {part} of 4

Downloads part {part} of CloudSEN12-high from Hugging Face into this notebook's output, checks
every file's sha256 against `data/manifest.csv`, and keeps nothing else. The training notebook
attaches the outputs of all four part notebooks. Before running: **Settings > Accelerator >
None** (no GPU needed), **Internet on**, and **Add Input** > your private dataset with
`zbq-code.bundle`. Then **Save Version > Save & Run All**. See `colab/README.md` (CloudSEN12).
'''),
        ("code", f'''
PART = {part}
FILES = {json.dumps(files, indent=1)}
'''),
        ("code", FIND_BUNDLE + '''
!rm -rf /tmp/zbq && git clone -q "{BUNDLE}" /tmp/zbq
!git -C /tmp/zbq log --oneline -1
'''),
        ("code", f'''
import hashlib, shutil
import pandas as pd
from pathlib import Path
from huggingface_hub import hf_hub_download

OUT = Path("/kaggle/working/cloudsen12")
m = pd.read_csv("/tmp/zbq/data/manifest.csv")
m = m[m.dataset == "cloudsen12"].assign(relpath=lambda d: d.relpath.str.replace("\\\\", "/"))
want = m.set_index("relpath").loc[FILES]
print(f"part {{PART}}: {{len(FILES)}} files, {{want.bytes.sum() / 1e9:.1f}} GB", flush=True)

def sha256(path, chunk=1 << 24):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while block := f.read(chunk):
            h.update(block)
    return h.hexdigest()

bad = []
for rel, row in want.iterrows():
    dest = OUT / rel
    if not (dest.exists() and dest.stat().st_size == row.bytes):
        hf_hub_download(repo_id="{REPO}", repo_type="dataset", filename=rel,
                        local_dir=str(OUT))
    ok = dest.stat().st_size == row.bytes and sha256(dest) == row.sha256
    print(f"  {{rel}}: {{'ok' if ok else 'DIFFERS FROM THE MANIFEST'}}", flush=True)
    if not ok:
        bad.append(rel)
shutil.rmtree(OUT / ".cache", ignore_errors=True)
assert not bad, f"{{len(bad)}} files differ from data/manifest.csv: {{bad}}; send this output"
print(f"part {{PART}} done: all files match the manifest")
'''),
    ])


def training_notebook() -> dict:
    return nb([
        ("markdown", '''
# ZeroBack-Q FP32 training on Kaggle: CloudSEN12 (plan 1.5)

Trains the ResNet-18 U-Net on CloudSEN12, seeds 0, 1, 2. One seed takes about 9 to 10 hours,
so this runs over several sessions: each session trains until it nears Kaggle's 12-hour cap,
saves everything to the Output tab and stops; run it again (attaching that output) and it
resumes from the last finished epoch. Finished seeds are skipped.

Before running, in the right-hand panel: **Settings > Accelerator > GPU T4 x2**, **Internet
on**, and **Add Input** >
- your private dataset with `zbq-code.bundle`;
- the outputs of the four CloudSEN12 part notebooks (`kaggle_cloudsen12_part1` to `part4`);
- the output of the latest training version: the Sen1Floods11 training notebook for the first
  session, then this notebook's previous version.

Then **Save Version > Save & Run All**. See `colab/README.md` (CloudSEN12).
'''),
        ("code", '''
# Settings
BACKUP = False        # True only if the adequacy check says to switch (D4); ask first
HOURS = 11.25         # stop training after this long, so the output is saved before 12 h
import time
T0 = time.time()
'''),
        ("code", FIND_BUNDLE + '''
INPUT = "/kaggle/input"
WORK = "/kaggle/working/GRSS"          # saved as the notebook's output
os.makedirs(WORK, exist_ok=True)
print("code:", BUNDLE)
!nvidia-smi --query-gpu=name,memory.total --format=csv
'''),
        ("markdown", "Get the code from the bundle (the exact commit the runs record)."),
        ("code", '''
!rm -rf /tmp/zbq && git clone -q "{BUNDLE}" /tmp/zbq
%cd /tmp/zbq
!git log --oneline -1
os.environ["PYTHONPATH"] = "src"
'''),
        ("markdown", "Carry over `runs/` and the environment lock from the attached training "
                     "output, then install the locked packages."),
        ("code", '''
!python colab/session.py restore --drive "{WORK}" --source "{INPUT}"
!python colab/session.py env --drive "{WORK}"
'''),
        ("markdown", "Link the CloudSEN12 files from the four part outputs into "
                     "`raw/cloudsen12` (no copy: 71 GB would not fit the disk), check their "
                     "sizes, then check the tiles per role against `splits.json`. The sha256 "
                     "of every file was checked by the part notebooks."),
        ("code", '''
from pathlib import Path
import pandas as pd

def link_cloudsen12(source=Path("/kaggle/input"), raw=Path("raw/cloudsen12")):
    m = pd.read_csv("data/manifest.csv")
    m = m[m.dataset == "cloudsen12"].assign(relpath=lambda d: d.relpath.str.replace("\\\\", "/"))
    m = m[~m.relpath.str.startswith(".cache/") & ~m.relpath.str.endswith("L2A_AOT.dat")]
    size = dict(zip(m.relpath, m.bytes))
    found = {}
    for p in source.rglob("*"):
        rel = f"{p.parent.name}/{p.name}"
        if rel in size and p.parent.parent.name == "cloudsen12" and p.is_file() \\
                and p.stat().st_size == size[rel]:
            found.setdefault(rel, p)
    missing = sorted(set(size) - set(found))
    if missing:
        raise SystemExit(f"{len(missing)} CloudSEN12 files not found under {source}, e.g. "
                         f"{missing[:4]}: attach the outputs of all four part notebooks")
    for rel, p in found.items():
        dest = raw / rel
        dest.parent.mkdir(parents=True, exist_ok=True)
        if dest.is_symlink() or dest.exists():
            dest.unlink()
        dest.symlink_to(p)
    (raw / ".copied").write_text(f"linked from {source}\\n")   # session.py data: in place
    print(f"linked {len(found)} files ({sum(size.values()) / 1e9:.1f} GB) into {raw}")

link_cloudsen12()
!python colab/session.py data --drive "{WORK}" --source "{INPUT}" --dataset cloudsen12
'''),
        ("markdown", "Train seeds 0, 1, 2 until the time limit, resuming where the last "
                     "session stopped. Run folders, `runs/index.csv` and "
                     "`runs/fp32_checkpoints.json` go to the output."),
        ("code", '''
backup = "--backup" if BACKUP else ""
left = int(HOURS * 3600 - (time.time() - T0))
print(f"training for at most {left / 3600:.1f} h this session", flush=True)
!timeout -s INT -k 300 {left} python -m train.cli fit --dataset cloudsen12 --device cuda:0 --runs-dir "{WORK}/runs" {backup}
'''),
        ("markdown", "Where training stands, and one zip without the resume files to download "
                     "(Output tab)."),
        ("code", '''
import json, zipfile
runs = Path(WORK) / "runs"
for seed in (0, 1, 2):
    d = next(runs.glob(f"fp32_train__cloudsen12__*__{seed}"), None)
    hist = json.loads((d / "history.json").read_text()) if d and (d / "history.json").exists() else []
    rec = json.loads((d / "record.json").read_text()) if d and (d / "record.json").exists() else {}
    if rec.get("status") == "done":
        print(f"seed {seed}: done, {rec['metrics']}")
    elif hist:
        h = hist[-1]
        mean = sum(x["seconds"] for x in hist) / len(hist)
        print(f"seed {seed}: {len(hist)}/50 epochs, val mIoU {h['mIoU']:.4f}, "
              f"{mean:.0f} s per epoch; run this notebook again to continue")
    else:
        print(f"seed {seed}: not started")
reg = runs / "fp32_checkpoints.json"
if reg.exists():
    print(json.dumps(json.loads(reg.read_text()).get("cloudsen12"), indent=1))
with zipfile.ZipFile("/kaggle/working/grss_results.zip", "w", zipfile.ZIP_DEFLATED) as z:
    for f in sorted(Path(WORK).rglob("*")):
        if f.is_file() and f.name != "last.pt":
            z.write(f, Path("GRSS") / f.relative_to(WORK))
print("download /kaggle/working/grss_results.zip from the Output tab")
'''),
    ])


def main() -> None:
    for part in PARTS:
        (HERE / f"kaggle_cloudsen12_part{part}.ipynb").write_text(
            json.dumps(part_notebook(part), indent=1) + "\n")
    (HERE / "kaggle_cloudsen12_training.ipynb").write_text(
        json.dumps(training_notebook(), indent=1) + "\n")


if __name__ == "__main__":
    main()
