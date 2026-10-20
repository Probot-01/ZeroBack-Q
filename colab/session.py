"""Set up a Google Colab session for FP32 training (plan 1.5). Run from the repo root.

  python colab/session.py env      --drive DIR   install packages; freeze the environment once
  python colab/session.py data     --drive DIR --dataset D [--verify]
                                                 put raw/<D> in place and check it against
                                                 data/<D>/splits.json (and data/manifest.csv)
  python colab/session.py cloudsen12 --drive DIR download CloudSEN12-high from Hugging Face
                                                 straight into DIR/raw/cloudsen12 (one time)
  python colab/session.py restore  --drive DIR --source IN
                                                 Kaggle: copy runs/ and env/ from an earlier
                                                 session's output (attached as input) into DIR

On Kaggle, DIR is a folder under /kaggle/working (saved as the notebook's output) and `data
--source /kaggle/input` finds the raw data in the uploaded Kaggle Dataset: <dataset>.zip, or
the folder Kaggle extracted it to, at any depth, with or without backslashes in the names.

DIR is the project folder on the mounted Google Drive, e.g. /content/drive/MyDrive/GRSS:

  DIR/raw/ssdd.zip, hrsid.zip, sen1floods11.zip   raw/<dataset> zipped on the computer
  DIR/raw/cloudsen12/                             written by the `cloudsen12` command (~76 GB)
  DIR/env/requirements-train.lock                 written by the first `env`
  DIR/runs/                                       training output (train.cli --runs-dir)

Environment (plan 1.1, P13). The first `env` installs requirements-data.lock and
requirements-train.in, writes `pip list` to requirements-train.lock, saves it to Drive and
commits it in this clone with a fixed author and date, so every later session that restores
the same lock gets the same commit hash and every run record names it. Later sessions put the
pinned versions of the packages the code uses back in place.

Raw data. A zip is unpacked to the Colab disk (fast reads). A folder is copied to the Colab
disk when it fits, otherwise linked (CloudSEN12 is read from Drive by memmap, as the data
storage plan says). Nothing in the repo is changed: raw/ is outside git.
"""
from __future__ import annotations

import argparse
import os
import shutil
import subprocess
import sys
import zipfile
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))

LOCK = "requirements-train.lock"
# The packages the code imports; these are put back at their locked versions every session.
KEY_PACKAGES = ("torch", "torchvision", "ultralytics", "segmentation-models-pytorch", "onnx",
                "onnxruntime", "timm", "huggingface-hub", "numpy", "pandas", "pillow",
                "pyarrow", "pytest", "pyyaml", "rasterio", "requests", "scipy", "shapely",
                "opencv-python", "opencv-python-headless")
# Fixed commit metadata so the lock commit has the same hash in every session.
LOCK_COMMIT_ENV = {"GIT_AUTHOR_NAME": "zbq-colab", "GIT_AUTHOR_EMAIL": "zbq-colab@localhost",
                   "GIT_COMMITTER_NAME": "zbq-colab",
                   "GIT_COMMITTER_EMAIL": "zbq-colab@localhost",
                   "GIT_AUTHOR_DATE": "2026-10-19T00:00:00+00:00",
                   "GIT_COMMITTER_DATE": "2026-10-19T00:00:00+00:00"}
DATASETS = ("ssdd", "hrsid", "cloudsen12", "sen1floods11")
FREE_MARGIN = 10e9      # leave this much of the Colab disk free after copying raw data


def sh(*cmd, env=None, check=True) -> subprocess.CompletedProcess:
    return subprocess.run(list(cmd), cwd=REPO, check=check, text=True, capture_output=True,
                          env={**os.environ, **(env or {})})


def pip(*args) -> bool:
    r = subprocess.run([sys.executable, "-m", "pip", "install", "-q", *args], cwd=REPO)
    return r.returncode == 0


def norm_name(name: str) -> str:
    return name.lower().replace("_", "-")


def parse_lock(text: str) -> dict[str, str]:
    out = {}
    for line in text.splitlines():
        if "==" in line and not line.startswith("#"):
            name, ver = line.split("==", 1)
            out[norm_name(name.strip())] = ver.strip()
    return out


def freeze() -> str:
    return sh(sys.executable, "-m", "pip", "list", "--format=freeze").stdout


# ---------------------------------------------------------------------------------- env
def commit_lock() -> str:
    """Commit requirements-train.lock (fixed metadata) unless HEAD already has it as is."""
    sh("git", "add", LOCK)
    if sh("git", "diff", "--cached", "--quiet", check=False).returncode != 0:
        sh("git", "commit", "-q", "-m", "Colab training environment (pip list of the session)",
           env=LOCK_COMMIT_ENV)
    return sh("git", "rev-parse", "HEAD").stdout.strip()


def cmd_env(drive: Path) -> None:
    saved = drive / "env" / LOCK
    if saved.exists():
        want = parse_lock(saved.read_text())
        have = parse_lock(freeze())
        pins = [f"{n}=={want[n]}" for n in KEY_PACKAGES if n in want and have.get(n) != want[n]]
        if pins:
            print("restoring locked versions:", " ".join(pins), flush=True)
            if not pip(*pins):
                sys.exit("could not install the locked versions above; send this output")
        diff = sorted(n for n in want if have.get(n) not in (None, want[n]) and n not in
                      {norm_name(k) for k in KEY_PACKAGES})
        if diff:
            print(f"note: {len(diff)} other packages differ from the lock (Colab image "
                  f"changed); not used by the code: {', '.join(diff[:15])}")
        shutil.copy2(saved, REPO / LOCK)
    else:
        print("first session: installing packages", flush=True)
        if not pip("-r", "requirements-data.lock"):
            print("WARNING: the pinned M1 versions do not install on this Python "
                  f"({sys.version.split()[0]}); installing unpinned versions instead")
            names = [l.split("==")[0] for l in (REPO / "requirements-data.lock").read_text()
                     .splitlines() if "==" in l and not l.startswith("#")]
            if not pip(*names):
                sys.exit("package install failed; send this output")
        if not pip("-r", "requirements-train.in"):
            sys.exit("package install failed; send this output")
        (REPO / LOCK).write_text(freeze())
        saved.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(REPO / LOCK, saved)
        print(f"saved {saved}")
    head = commit_lock()
    dirty = sh("git", "status", "--porcelain").stdout.strip()
    import torch
    gpu = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "NO GPU"
    print(f"code commit {head}{' (DIRTY: ' + dirty + ')' if dirty else ''}")
    print(f"torch {torch.__version__}, GPU: {gpu}")
    if not torch.cuda.is_available():
        print("Pick a T4 GPU (Colab: Runtime > Change runtime type; Kaggle: Settings > "
              "Accelerator > GPU T4 x2), then run the notebook again.")


# --------------------------------------------------------------------------------- data
def _extract(zip_path: Path, dataset: str, raw_root: Path) -> Path:
    """Unpack a zip of raw/<dataset> made on Windows. Backslashes in member names are folder
    separators; a top-level <dataset>/ folder inside the zip is accepted or not."""
    dest = raw_root / dataset
    done = dest / ".unzipped"
    if done.exists() and done.read_text() == str(zip_path.stat().st_size):
        print(f"{dest} already unpacked")
        return dest
    if dest.is_symlink():
        dest.unlink()
    elif dest.exists():
        shutil.rmtree(dest)
    with zipfile.ZipFile(zip_path) as z:
        names = [i.filename.replace("\\", "/") for i in z.infolist()]
        strip = all(n.split("/", 1)[0] == dataset for n in names if n)
        for info, name in zip(z.infolist(), names):
            rel = name.split("/", 1)[1] if strip and "/" in name else ("" if strip else name)
            if not rel or rel.endswith("/"):
                continue
            target = (dest / rel).resolve()
            if dest.resolve() not in target.parents:
                raise ValueError(f"unsafe path in zip: {info.filename}")
            target.parent.mkdir(parents=True, exist_ok=True)
            with z.open(info) as src, open(target, "wb") as dst:
                shutil.copyfileobj(src, dst, 1 << 20)
    done.write_text(str(zip_path.stat().st_size))
    print(f"unpacked {zip_path} -> {dest}")
    return dest


def _folder_bytes(path: Path) -> int:
    return sum(p.stat().st_size for p in path.rglob("*") if p.is_file())


def place_raw(drive: Path, dataset: str, raw_root: Path = REPO / "raw") -> Path:
    raw_root.mkdir(exist_ok=True)
    zipped, folder = drive / "raw" / f"{dataset}.zip", drive / "raw" / dataset
    if zipped.exists():
        return _extract(zipped, dataset, raw_root)
    if not folder.is_dir():
        hint = (f"run `python colab/session.py cloudsen12 --drive {drive}` first"
                if dataset == "cloudsen12" else f"upload raw\\{dataset} zipped as {zipped}")
        sys.exit(f"no raw data for {dataset} on Drive: {hint}")
    dest = raw_root / dataset
    if dest.is_symlink() or dest.exists():
        if dest.is_symlink() and dest.resolve() == folder.resolve():
            print(f"{dest} -> {folder} (linked)")
            return dest
        if (dest / ".copied").exists():
            print(f"{dest} already copied")
            return dest
        dest.unlink() if dest.is_symlink() else shutil.rmtree(dest)
    size, free = _folder_bytes(folder), shutil.disk_usage(raw_root).free
    if size + FREE_MARGIN < free:
        print(f"copying {size / 1e9:.1f} GB from Drive to the Colab disk", flush=True)
        shutil.copytree(folder, dest)
        (dest / ".copied").write_text("")
    else:
        print(f"{size / 1e9:.1f} GB does not fit the Colab disk ({free / 1e9:.1f} GB free); "
              "reading it from Drive")
        dest.symlink_to(folder, target_is_directory=True)
    return dest


def _manifest_relpaths(dataset: str) -> list[str]:
    import pandas as pd
    df = pd.read_csv(REPO / "data" / "manifest.csv", dtype=str, usecols=["dataset", "relpath"])
    rels = [r.replace("\\", "/") for r in df.loc[df["dataset"] == dataset, "relpath"]]
    return [r for r in rels if not r.startswith(".cache/")]


def _find_root(files: dict[str, Path], rels: list[str]) -> str | None:
    """The prefix under which the manifest's relpaths sit among `files` (normalised path ->
    file), chosen by majority over a spread sample; None if fewer than a fifth of the sample
    match (a copy without optional extras, e.g. Sen1Floods11 without l2a/, still matches; the
    tiles-per-role check afterwards catches a wrong or incomplete folder)."""
    from collections import Counter
    by_name: dict[str, list[str]] = {}
    for n in files:
        by_name.setdefault(n.rsplit("/", 1)[-1], []).append(n)
    sample = rels[:: max(1, len(rels) // 50)][:50]
    votes = Counter()
    for rel in sample:
        for n in by_name.get(rel.rsplit("/", 1)[-1], []):
            if n == rel or n.endswith("/" + rel):
                votes[n[: len(n) - len(rel)]] += 1
    if not votes:
        return None
    prefix, n = votes.most_common(1)[0]
    return prefix if n >= max(3, 0.2 * len(sample)) else None


def place_raw_from(source: Path, dataset: str, raw_root: Path = REPO / "raw") -> Path:
    """raw/<dataset> from an uploaded Kaggle Dataset: <dataset>.zip anywhere under `source`, or
    the folder it was extracted to (located by the manifest's relpaths). Copied to local disk."""
    raw_root.mkdir(exist_ok=True)
    zips = sorted(source.rglob(f"{dataset}.zip"))
    if zips:
        return _extract(zips[0], dataset, raw_root)
    dest = raw_root / dataset
    if (dest / ".copied").exists():
        print(f"{dest} already copied")
        return dest
    rels = _manifest_relpaths(dataset)
    files = {str(p.relative_to(source)).replace("\\", "/"): p
             for p in source.rglob("*") if p.is_file()}
    prefix = _find_root(files, rels)
    if prefix is None:
        sys.exit(f"no raw data for {dataset} under {source}: add {dataset}.zip (your "
                 f"raw\\{dataset} folder, zipped) to the Kaggle Dataset")
    tops = {r.split("/", 1)[0] for r in rels}
    if dest.exists():
        shutil.rmtree(dest)
    n = 0
    for name, path in files.items():
        if not name.startswith(prefix):
            continue
        rel = name[len(prefix):]
        if rel.split("/", 1)[0] not in tops:
            continue
        target = dest / rel
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(path, target)
        n += 1
    (dest / ".copied").write_text(f"{source / prefix}\n")
    print(f"copied {n} files from {source / prefix} -> {dest}")
    return dest


def _merge_runs_file(src: Path, target: Path) -> None:
    """Two earlier outputs can both hold runs/ (training, and a pilot session that restored an
    older training output), so the registry and the index are merged, not taken from whichever
    input comes first: the index gains the rows of runs it lacks, and the registry takes a
    dataset's entry from the input that registers more seeds when it extends the other one."""
    import csv
    import io
    import json
    if src.name == "index.csv":
        have = {r["run_id"] for r in csv.DictReader(target.open(newline=""))}
        lines = src.read_text().splitlines(keepends=True)
        header = target.read_text().splitlines()[0]
        if not lines or lines[0].rstrip("\r\n") != header:
            print(f"  {src}: index header differs; kept {target}")
            return
        add = [ln for ln, r in zip(lines[1:], csv.DictReader(io.StringIO("".join(lines))))
               if r["run_id"] not in have]
        if add:
            with target.open("a", newline="") as f:
                f.writelines(ln if ln.endswith("\n") else ln + "\n" for ln in add)
        return
    mine, theirs = json.loads(target.read_text()), json.loads(src.read_text())
    changed = False
    for d, entry in theirs.items():
        cur = mine.get(d)
        old_ck = (cur or {}).get("checkpoints", {})
        new_ck = entry.get("checkpoints", {})
        if cur is None or (len(new_ck) > len(old_ck)
                           and all(new_ck.get(s) == c for s, c in old_ck.items())):
            mine[d] = entry
            changed = True
        elif any(new_ck.get(s) not in (None, c) for s, c in old_ck.items()):
            print(f"  {src}: {d} registers different checkpoints; kept {target}")
    if changed:
        target.write_text(json.dumps(mine, indent=1, sort_keys=True, default=float))


def cmd_restore(drive: Path, source: Path) -> None:
    """Copy runs/ and env/ of an earlier session's output into `drive`, keeping files that are
    already there, so training resumes where that session stopped."""
    found = False
    for runs in sorted(p for p in source.rglob("runs") if p.is_dir()):
        if not any(c.name.startswith("fp32_train__") for c in runs.iterdir()):
            continue
        for f in runs.rglob("*"):
            target = drive / "runs" / f.relative_to(runs)
            if not f.is_file():
                continue
            if not target.exists():
                target.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(f, target)
            elif f.parent == runs and f.name in ("fp32_checkpoints.json", "index.csv"):
                _merge_runs_file(f, target)
        print(f"restored {runs} -> {drive / 'runs'}")
        found = True
    for lock in sorted(source.rglob(LOCK)):
        target = drive / "env" / LOCK
        if not target.exists():
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(lock, target)
            print(f"restored {lock} -> {target}")
        found = True
    if not found:
        print("no earlier output found; starting fresh")


def verify_manifest(dataset: str, raw_dir: Path) -> list[str]:
    """data.manifest.verify with the manifest's Windows separators turned into '/'."""
    import pandas as pd
    from common.env import file_sha256
    df = pd.read_csv(REPO / "data" / "manifest.csv", dtype=str)
    bad = []
    rows = df[df["dataset"] == dataset]
    for i, r in enumerate(rows.itertuples(), 1):
        rel = r.relpath.replace("\\", "/")
        if rel.startswith(".cache/"):          # Hugging Face download bookkeeping
            continue
        p = raw_dir / rel
        if not p.exists() or file_sha256(p) != r.sha256:
            bad.append(rel)
        if i % 2000 == 0:
            print(f"  checked {i}/{len(rows)}", flush=True)
    return bad


def check_tiles(dataset: str) -> dict[str, int]:
    """Build the training table exactly as train.cli does and count tiles per role; this fails
    if any raw tile is missing from data/<dataset>/splits.json."""
    import json
    from train import data as tdata, run
    _, data_cfg = run.load_cfgs(dataset)
    table = tdata.tile_table(dataset, data_cfg)
    splits = json.loads((Path(data_cfg["out_dir"]) / "splits.json").read_text())
    want = {r: len(ids) for r, ids in splits["roles"].items()}
    got = table["role"].value_counts().to_dict()
    short = {r: (got.get(r, 0), n) for r, n in want.items() if got.get(r, 0) != n}
    if short:
        sys.exit(f"{dataset}: tiles per role (found, expected) differ: {short}")
    return got


def cmd_data(drive: Path, dataset: str, verify: bool, source: Path | None = None) -> None:
    raw = place_raw_from(source, dataset) if source else place_raw(drive, dataset)
    if verify:
        print(f"checking sha256 against data/manifest.csv", flush=True)
        bad = verify_manifest(dataset, raw)
        if bad:
            sys.exit(f"{len(bad)} files differ from the manifest, e.g. {bad[:5]}")
        print("all files match the manifest")
    print(f"{dataset} ready: tiles per role {check_tiles(dataset)}")


def cmd_cloudsen12(drive: Path) -> None:
    from data.download import download_cloudsen12
    dest = drive / "raw" / "cloudsen12"
    dest.mkdir(parents=True, exist_ok=True)
    free = shutil.disk_usage(dest).free
    print(f"downloading ~76 GB into {dest} (Drive reports {free / 1e9:.0f} GB free); "
          "rerun this cell if the session drops, finished files are kept", flush=True)
    download_cloudsen12(dest)
    print("done")


def main(argv=None) -> None:
    p = argparse.ArgumentParser(prog="colab/session.py")
    p.add_argument("command", choices=["env", "data", "cloudsen12", "restore"])
    p.add_argument("--drive", type=Path, required=True)
    p.add_argument("--source", type=Path,
                   help="Kaggle: the input folder holding the uploaded dataset (data, restore)")
    p.add_argument("--dataset", choices=DATASETS)
    p.add_argument("--verify", action="store_true",
                   help="also check every raw file's sha256 against data/manifest.csv")
    a = p.parse_args(argv)
    if a.command == "env":
        cmd_env(a.drive)
    elif a.command == "data":
        if not a.dataset:
            p.error("--dataset is required")
        cmd_data(a.drive, a.dataset, a.verify, a.source)
    elif a.command == "restore":
        if not a.source:
            p.error("--source is required")
        cmd_restore(a.drive, a.source)
    else:
        cmd_cloudsen12(a.drive)


if __name__ == "__main__":
    main()
