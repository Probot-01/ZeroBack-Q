"""Pilot P0 runs (plan 1.10; 1.11 reuses it): predictions on test for FP32, static PTQ and the
per-bin oracle, one run record per condition and training seed.

For each registered FP32 checkpoint (train.run.checkpoint) and each (bits, granularity,
calibrator):
  static  calibrated once on calib_ids.json (the low-shift calibration set), scored on all test
  oracle  for each bin of each bin column, recalibrated on that bin's test tiles and scored on
          them (analysis plan v1: same calibrator, granularity and bit-width as static PTQ)

runs/<run_id>/units.pkl holds what the G1 analysis resamples (images are the unit):
  detect   {"tile_id": [...], "preds": [{"boxes", "scores", "labels"}, ...]}
  segment  {"tile_id": [...], "cm": int64 (n_tiles, C, C)}
Oracle records hold one such block per bin column ({"<column>": {...}}), each tile scored under
its own bin's oracle. Records are resumable: a condition whose record says done is skipped.
"""
from __future__ import annotations

import copy
import json
import pickle
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from common.config import REPO_ROOT, load_config, resolve
from common.env import git_tag_exists
from common.runrecord import RunRecord, RunWriter
from eval import segmentation
from quant.qmodel import QuantModel
from train import data as tdata
from train import models
from train import run as trun

DEFAULT_CONFIG = REPO_ROOT / "configs" / "pilot" / "default.yaml"
BITS_NAME = {8: "int8", 4: "w8a4"}


def load_cfg(path: str | Path | None = None) -> dict:
    return load_config(resolve(path) if path else DEFAULT_CONFIG)


def task(dataset: str) -> str:
    return "detect" if tdata.kind(dataset) == "sar" else "segment"


def run_id_fields(dataset: str, arch: str, seed: int, bits: str, gran: str, cond: str) -> dict:
    return {"experiment": "pilot", "dataset": dataset, "model": arch, "bits": bits,
            "granularity": gran, "condition": cond, "order_seed": "na", "train_seed": seed}


def conditions(cfg: dict) -> list[tuple[int, str, str]]:
    return [(b, g, c) for b in cfg["bits"] for g in cfg["granularity"] for c in cfg["calibrators"]]


def bin_groups(rows: pd.DataFrame, column: str) -> dict[str, np.ndarray]:
    """Row positions per bin label, unbinned tiles (-1, none) left out, as train.evaluate."""
    if column not in rows:
        return {}
    return {str(k): np.asarray(v) for k, v in rows.groupby(rows[column].astype(str)).groups.items()
            if str(k) not in ("-1", "none", "nan", "None")}


class Inputs:
    """Model inputs for a set of tile rows, read lazily batch by batch so a calibration or test
    pass never holds every image in memory. Re-iterable: QuantModel.calibrate reads it twice."""

    def __init__(self, dataset: str, rows: pd.DataFrame, meta: dict, data_cfg: dict,
                 device: str, batch: int):
        self.dataset, self.rows, self.device, self.batch = dataset, rows.reset_index(drop=True), device, batch
        self.data_cfg, self.prep = data_cfg, meta["preprocess"]

    def __len__(self) -> int:
        return len(self.rows)

    def images(self, ix) -> list[np.ndarray]:
        return [models.read_sar_rgb(self.rows.loc[i, "image_path"]) for i in ix]

    def seg_batches(self, ix=None):
        rows = self.rows if ix is None else self.rows.iloc[ix].reset_index(drop=True)
        ds = tdata.SegTiles(self.dataset, rows, self.data_cfg,
                            {"mean": self.prep["mean"], "std": self.prep["std"]}, augment=False)
        yield from torch.utils.data.DataLoader(ds, batch_size=self.batch, shuffle=False)

    def __iter__(self):
        if task(self.dataset) == "detect":
            imgsz = self.prep["imgsz"]
            for s in range(0, len(self.rows), self.batch):
                ims = self.images(range(s, min(s + self.batch, len(self.rows))))
                yield torch.stack([models.letterbox(im, imgsz)[0] for im in ims]).to(self.device)
        else:
            for x, _, _ in self.seg_batches():
                yield x.to(self.device)


def predict(model, inputs: Inputs, ix=None) -> dict:
    """Units for the rows at positions ix (all rows when None), in that order."""
    ix = np.arange(len(inputs)) if ix is None else np.asarray(ix)
    tiles = inputs.rows.loc[ix, "tile_id"].tolist()
    if task(inputs.dataset) == "detect":
        preds = []
        for s in range(0, len(ix), inputs.batch):
            chunk = ix[s:s + inputs.batch]
            preds += models.detect(model, inputs.images(chunk), inputs.prep["imgsz"],
                                   batch=inputs.batch)
        return {"tile_id": tiles, "preds": preds}
    n_cls = tdata.SEG_CLASSES[inputs.dataset]
    cms = []
    for x, y, _ in inputs.seg_batches(ix):
        p = models.segment(model, x).numpy()
        for pi, yi in zip(p, y.numpy()):
            cm = segmentation.ConfusionMatrix(n_cls, tdata.IGNORE_INDEX)
            cm.update(pi, yi)
            cms.append(cm.m.astype(np.int64))
    return {"tile_id": tiles, "cm": np.stack(cms) if cms else np.zeros((0, n_cls, n_cls), np.int64)}


def ground_truth(dataset: str, rows: pd.DataFrame) -> dict:
    """Detection ground truth per test tile, saved once per dataset beside the units."""
    rows = rows.reset_index(drop=True)
    return {"tile_id": rows["tile_id"].tolist(),
            "gts": [{"boxes": np.asarray(b, float).reshape(-1, 4),
                     "labels": np.zeros(len(np.asarray(b).reshape(-1, 4)), int)}
                    for b in rows["boxes"]]}


def _writer(fields: dict, cfg: dict, runs_dir: Path) -> tuple[RunWriter, bool]:
    rec = RunRecord(id=fields, config=cfg, manifest_version=trun._manifest_version(),
                    bins_tag=trun.BINS_TAG if git_tag_exists(trun.BINS_TAG) else "none")
    rw = RunWriter(rec, runs_dir)
    done = rw.dir / "record.json"
    finished = done.exists() and json.loads(done.read_text()).get("status") == "done" \
        and (rw.dir / "units.pkl").exists()
    return rw, finished


def _save(rw: RunWriter, units: dict, **summary) -> None:
    with open(rw.dir / "units.pkl", "wb") as f:
        pickle.dump(units, f, protocol=4)
    rw.record.artifacts.update(units="units.pkl")
    rw.finish(status="done", **summary)


def run_seed(dataset: str, seed: int, cfg: dict, runs_dir: Path, device: str = "cpu",
             data_cfg: dict | None = None) -> list[str]:
    """Every pilot condition for one FP32 checkpoint. Returns the run ids written or found."""
    runs_dir = Path(runs_dir)
    data_cfg = data_cfg or trun.load_cfgs(dataset)[1]
    model, meta = trun.checkpoint(dataset, seed, runs_dir)
    model = model.to(device).eval()
    arch = meta["meta"].get("arch_key", "na")
    table = tdata.tile_table(dataset, data_cfg)
    test = tdata.roles(table, "test")
    calib_ids = json.loads((Path(data_cfg["out_dir"]) / "calib_ids.json").read_text())["ids"]
    calib_rows = table.set_index("tile_id").loc[calib_ids].reset_index()
    rcfg = {**cfg, "dataset": dataset, "train_seed": seed}
    batch = cfg["batch"]
    test_in = Inputs(dataset, test, meta, data_cfg, device, batch)
    calib_in = Inputs(dataset, calib_rows, meta, data_cfg, device, batch)
    columns = [c for c in cfg["bin_columns"][tdata.kind(dataset)] if c in test]
    ids = []

    if task(dataset) == "detect":
        gt = Path(runs_dir) / "pilot_gt" / f"{dataset}.pkl"
        gt.parent.mkdir(parents=True, exist_ok=True)
        if not gt.exists():
            with open(gt, "wb") as f:
                pickle.dump(ground_truth(dataset, test), f, protocol=4)

    rw, done = _writer(run_id_fields(dataset, arch, seed, "fp32", "na", "fp32"), rcfg, runs_dir)
    ids.append(rw.record.run_id)
    if not done:
        rw.write()
        _save(rw, predict(model, test_in), n_tiles=len(test))
        print(f"{rw.record.run_id}: done", flush=True)

    example = next(iter(calib_in))[:1]
    for bits, gran, cal in conditions(cfg):
        per_channel = gran == "per_channel"
        bname = BITS_NAME[bits]
        rw_s, done_s = _writer(run_id_fields(dataset, arch, seed, bname, gran, f"static_{cal}"),
                               rcfg, runs_dir)
        rw_o, done_o = _writer(run_id_fields(dataset, arch, seed, bname, gran, f"oracle_{cal}"),
                               rcfg, runs_dir)
        ids += [rw_s.record.run_id, rw_o.record.run_id]
        if done_s and done_o:
            continue
        qm = QuantModel(copy.deepcopy(model), bits=bits, per_channel=per_channel,
                        example=example).to(device)
        if not done_s:
            rw_s.write()
            qm.calibrate(calib_in, cal)
            _save(rw_s, predict(qm, test_in), n_tiles=len(test), n_calib=len(calib_rows),
                  high_precision=sorted(qm.high_precision))
            print(f"{rw_s.record.run_id}: done", flush=True)
        if not done_o:
            rw_o.write()
            units, n_bins = {}, {}
            for col in columns:
                parts = []
                for label, ix in bin_groups(test, col).items():
                    bin_in = Inputs(dataset, test.iloc[ix], meta, data_cfg, device, batch)
                    qm.calibrate(bin_in, cal)
                    parts.append(predict(qm, test_in, ix))
                units[col] = _concat(parts)
                n_bins[col] = len(parts)
            _save(rw_o, units, n_bins=n_bins)
            print(f"{rw_o.record.run_id}: done", flush=True)
        del qm
        if device.startswith("cuda"):
            torch.cuda.empty_cache()
    return ids


def _concat(parts: list[dict]) -> dict:
    out = {"tile_id": [t for p in parts for t in p["tile_id"]]}
    if parts and "preds" in parts[0]:
        out["preds"] = [x for p in parts for x in p["preds"]]
    elif parts:
        out["cm"] = np.concatenate([p["cm"] for p in parts])
    return out


def registered_seeds(dataset: str, cfg: dict, runs_dir: Path) -> list[int]:
    """Seeds of the config that have a registered FP32 checkpoint (train.run registry)."""
    ck = trun._registry(runs_dir).get(dataset, {}).get("checkpoints", {})
    return [s for s in cfg["seeds"] if str(s) in ck]


def run(dataset: str, cfg: dict, seeds: list[int] | None = None,
        runs_dir: Path = REPO_ROOT / "runs", device: str = "cpu") -> list[str]:
    """Every registered seed by default, so a pilot can start while later seeds still train."""
    seeds = registered_seeds(dataset, cfg, runs_dir) if seeds is None else seeds
    if not seeds:
        raise FileNotFoundError(f"no registered FP32 checkpoint for {dataset} in {runs_dir}")
    ids = []
    for s in seeds:
        ids += run_seed(dataset, s, cfg, runs_dir, device)
    return ids
