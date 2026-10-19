"""M1 data pipeline command line.

  python -m data.cli download   --dataset sen1floods11|cloudsen12|spacenet7|spacenet2
                                [--delete-tarballs]   (SpaceNet: labelled training releases)
  python -m data.cli register   --dataset ssdd|hrsid --archive FILE
  python -m data.cli fetch-l2a  --dataset sen1floods11          (AWS mirror, no account)
  python -m data.cli fetch-l2a  --dataset sen1floods11 --source cdse   (needs CDSE_USERNAME/PASSWORD)
  python -m data.cli annotate   --dataset D    1.2 manifest + sensor check, 1.3 annotation
  python -m data.cli splits     --dataset D    1.4a splits, overlap report, validation stream
  python -m data.cli bins       --dataset D    1.4b bins, calibration set, G4, normalisation
  python -m data.cli all        --dataset D    annotate, splits, bins

For spacenet7 and spacenet2 (1.15) the same three steps write masks and label statistics,
splits inside the labelled release, and the calibration IDs and normalisation (no bins).
  python -m data.cli tag        --name m1-data-v1   commit data/ and tag it (before any
                                                    quantized evaluation)

Every command writes a run record under runs/.
"""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from common.config import REPO_ROOT, load_config, resolve
from common.env import git_tag_exists
from common.runrecord import RunRecord, RunWriter
from common.seeding import set_seed

from . import annotate as ann
from . import bins as binmod
from . import calibration, download, g4, manifest, normalise, sensor_check, sources, spotcheck
from . import spacenet
from . import splits as splitmod


def _cfg(dataset: str) -> dict:
    cfg = load_config(REPO_ROOT / "configs" / "data" / f"{dataset}.yaml")
    cfg["raw_dir"] = str(resolve(cfg["raw_dir"]))
    cfg["out_dir"] = str(resolve(cfg["out_dir"]))
    if "prepared_dir" in cfg:
        cfg["prepared_dir"] = str(resolve(cfg["prepared_dir"]))
    return cfg


def _record(step: str, dataset: str, cfg: dict) -> RunWriter:
    rid = {"experiment": f"m1_{step}", "dataset": dataset, "model": "na", "bits": "na",
           "granularity": "na", "condition": "na", "order_seed": "na", "train_seed": "na"}
    mpath = REPO_ROOT / "data" / "manifest.csv"
    mv = manifest.version(pd.read_csv(mpath, dtype=str)) if mpath.exists() else "none"
    return RunWriter(RunRecord(id=rid, config=cfg, manifest_version=mv))


def _tiles_path(cfg: dict) -> Path:
    return Path(cfg["out_dir"]) / "tiles.parquet"


def _save_tiles(df: pd.DataFrame, cfg: dict) -> None:
    out = df.copy()
    for col in ("boxes", "bbox"):
        if col in out:
            out[col] = out[col].map(lambda v: json.dumps(v) if v is not None else None)
    out.to_parquet(_tiles_path(cfg), index=False)


def _load_tiles(cfg: dict) -> pd.DataFrame:
    df = pd.read_parquet(_tiles_path(cfg))
    for col in ("boxes", "bbox"):
        if col in df:
            df[col] = df[col].map(lambda v: json.loads(v) if isinstance(v, str) else v)
    return df


def cmd_annotate(dataset: str) -> None:
    cfg = _cfg(dataset)
    rw = _record("annotate", dataset, cfg)
    if dataset in spacenet.DATASETS:
        return _spacenet_annotate(dataset, cfg, rw)
    src = sources.get(dataset)
    out_dir = Path(cfg["out_dir"])
    df, rep = ann.build_annotations(dataset, cfg)
    if src["kind"] == "sar":
        sc = sensor_check.check(dataset, df, Path(cfg["raw_dir"]))
        out_dir.mkdir(parents=True, exist_ok=True)
        (out_dir / "sensor_check.json").write_text(json.dumps(sc, indent=2))
        rep["sensor_recorded_per_image"] = sc["sensor_recorded_per_image"]
    ann.save(df, rep, out_dir)
    _save_tiles(df, cfg)
    m = manifest.build(dataset, Path(cfg["raw_dir"]), df)
    full = manifest.merge_into(REPO_ROOT / "data" / "manifest.csv", m)
    pick = spotcheck.sheet(df, lambda r: src["read_image"](r, cfg), src["kind"],
                           out_dir / "spotcheck.png")
    (out_dir / "spotcheck_ids.json").write_text(json.dumps(pick))
    rw.record.manifest_version = manifest.version(full)
    rw.finish(n_tiles=len(df), n_files=len(m), report=rep)
    print(json.dumps({k: v for k, v in rep.items() if k != "aot_fallback_check"}, indent=1,
                     default=str))


def cmd_splits(dataset: str) -> None:
    cfg = _cfg(dataset)
    rw = _record("splits", dataset, cfg)
    if dataset in spacenet.DATASETS:
        df, sp = spacenet.build_splits(dataset, _load_tiles(cfg), cfg)
        splitmod.save(sp, spacenet.overlap_report(dataset, df), Path(cfg["out_dir"]))
        _save_tiles(df, cfg)
        rw.finish(counts=sp["counts"], counts_by_side=sp["counts_by_side"])
        print(json.dumps(sp["counts_by_side"], indent=1))
        return
    set_seed(cfg.get("val_stream", {}).get("seed", 0))
    kind = sources.get(dataset)["kind"]
    df = _load_tiles(cfg)
    df["scene_unit"] = splitmod.scene_units(dataset, df)
    df, sp = splitmod.build_splits(dataset, kind, df, cfg)
    ov = splitmod.overlap_report(dataset, df)
    splitmod.save(sp, ov, Path(cfg["out_dir"]))
    _save_tiles(df, cfg)
    rw.finish(counts=sp["counts"])
    print(json.dumps(sp["counts"], indent=1))


def cmd_bins(dataset: str) -> None:
    cfg = _cfg(dataset)
    rw = _record("bins", dataset, cfg)
    if dataset in spacenet.DATASETS:
        return _spacenet_calib_norm(dataset, cfg, rw)
    src = sources.get(dataset)
    kind = src["kind"]
    out_dir = Path(cfg["out_dir"])
    df = _load_tiles(cfg)
    low = ann.flag_aot_low(df, cfg) if kind == "optical" else None
    df, bins = binmod.build_bins(dataset, kind, df, cfg)
    if low is not None:
        bins["aot_suspect_low"] = low
    binmod.save(bins, out_dir)
    cal = calibration.build_calibration(dataset, kind, df, src["stratum"], cfg)
    calibration.save(cal, out_dir)
    if kind == "sar":
        (out_dir / "g4_report.json").write_text(json.dumps(g4.report(df), indent=2, default=str))
    pool = df[df["role"] == "train"].to_dict("records")
    def read(r):
        x = src["read_image"](r, cfg)
        return x[None] if x.ndim == 2 else x

    norm = normalise.compute(pool, read)
    norm["pool"] = "training split minus validation stream"
    normalise.save(norm, out_dir)
    _save_tiles(df, cfg)
    rw.finish(bins=[{k: f.get(k) for k in ("name", "n_bins", "test_counts", "edges")}
                    for f in bins["families"]], calib_size=cal.get("size"),
              calib_status=cal.get("status"))
    print(json.dumps(bins["coverage"], indent=1, default=str))
    print("calibration:", cal.get("status"), cal.get("size"))


def _spacenet_annotate(dataset: str, cfg: dict, rw: RunWriter) -> None:
    out_dir = Path(cfg["out_dir"])
    df, rep = spacenet.prepare(dataset, cfg)
    ann.save(df, rep, out_dir)
    _save_tiles(df, cfg)
    m = manifest.build(dataset, Path(cfg["raw_dir"]), df)
    full = manifest.merge_into(REPO_ROOT / "data" / "manifest.csv", m)
    rw.record.manifest_version = manifest.version(full)
    rw.finish(n_tiles=len(df), n_files=len(m), report=rep)
    print(json.dumps(rep, indent=1, default=str))


def _spacenet_calib_norm(dataset: str, cfg: dict, rw: RunWriter) -> None:
    """SpaceNet is not binned by severity: this step writes calib_ids.json and norm.json."""
    out_dir = Path(cfg["out_dir"])
    df = _load_tiles(cfg)
    cal = spacenet.build_calibration(dataset, df, cfg)
    calibration.save(cal, out_dir)
    norm = normalise.compute(spacenet.norm_pool(df), spacenet.read_image, spacenet.norm_valid)
    norm["pool"] = "training split, valid pixels only"
    norm["bands"] = ["red", "green", "blue"]
    normalise.save(norm, out_dir)
    rw.finish(calib_size=cal.get("size"), calib_status=cal.get("status"))
    print("calibration:", cal.get("status"), cal.get("size"))


def cmd_tag(name: str) -> None:
    if git_tag_exists(name):
        sys.exit(f"tag {name} already exists; bins and splits are frozen")
    subprocess.run(["git", "add", "data", "configs"], cwd=REPO_ROOT, check=True)
    subprocess.run(["git", "commit", "-m", f"M1 data artefacts for {name}"], cwd=REPO_ROOT)
    subprocess.run(["git", "tag", "-a", name, "-m", "bins, splits, calibration IDs, analysis plan"
                    " v1, committed before any quantized evaluation"], cwd=REPO_ROOT, check=True)


def main(argv=None) -> None:
    p = argparse.ArgumentParser(prog="data.cli")
    p.add_argument("command", choices=["download", "register", "fetch-l2a", "annotate",
                                       "splits", "bins", "all", "tag"])
    p.add_argument("--dataset")
    p.add_argument("--archive")
    p.add_argument("--which", default="sn7")
    p.add_argument("--name", default="m1-data-v1")
    p.add_argument("--window-days", type=int, default=0)
    p.add_argument("--source", choices=["aws", "cdse"], default="aws")
    p.add_argument("--delete-tarballs", action="store_true",
                   help="SpaceNet: delete each tarball once extracted")
    p.add_argument("--tarballs", action="store_true",
                   help="SpaceNet 2: fetch the full city tarballs (62 GB) instead of PS-RGB + labels")
    p.add_argument("--limit", type=int, help="SpaceNet 2: first N images per city (testing)")
    a = p.parse_args(argv)
    if a.command == "download":
        if a.dataset in ("spacenet", "spacenet7", "spacenet2"):
            name = a.dataset if a.dataset != "spacenet" else \
                {"sn7": "spacenet7", "sn7_sample": "spacenet7", "sn2": "spacenet2"}[a.which]
            which = a.which if a.dataset == "spacenet" else name.replace("spacenet", "sn")
            cfg = _cfg(name)
            if which == "sn2" and not a.tarballs:
                print(download.download_spacenet2_folders(Path(cfg["raw_dir"]), limit=a.limit))
                return
            download.download_spacenet(Path(cfg["raw_dir"]), which,
                                       product=cfg.get("product", "RGB-PanSharpen"),
                                       delete_tarballs=a.delete_tarballs)
        elif a.dataset in ("ssdd", "hrsid"):
            print(download.instructions(a.dataset))
        elif a.dataset == "cloudsen12":
            print("storage estimate:", download.cloudsen12_storage_estimate())
            download.download_cloudsen12(Path(_cfg(a.dataset)["raw_dir"]))
        else:
            download.download_sen1floods11(Path(_cfg(a.dataset)["raw_dir"]))
    elif a.command == "register":
        download.register_archive(Path(a.archive), Path(_cfg(a.dataset)["raw_dir"]))
    elif a.command == "fetch-l2a":
        from . import cdse, earthsearch
        cfg = _cfg("sen1floods11")
        idx = sources.get("sen1floods11")["index"](cfg)
        mod = earthsearch if a.source == "aws" else cdse
        st = mod.fetch_for_tiles(idx.to_dict("records"), Path(cfg["raw_dir"]), a.window_days)
        (Path(cfg["out_dir"]) / "l2a_fetch_status.json").write_text(json.dumps(st, indent=1))
    elif a.command == "tag":
        cmd_tag(a.name)
    else:
        steps = {"annotate": [cmd_annotate], "splits": [cmd_splits], "bins": [cmd_bins],
                 "all": [cmd_annotate, cmd_splits, cmd_bins]}[a.command]
        for step in steps:
            step(a.dataset)


if __name__ == "__main__":
    main()
