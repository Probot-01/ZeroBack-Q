"""Cross-component checks for the Phase 1 branches merged together: M1 data pipeline,
SpaceNet preparation (1.15), FP32 training (1.5), the batched P^2 (G2), the Colab/Kaggle
session tool and the pilot (1.10).

Each piece has its own tests. These check the hand-offs between them, on tiny synthetic
copies and on CPU: the files one piece writes are the files the next one reads, a training
checkpoint runs through the quantization library and ZeroBack-Q via the training inference
path, the batched P^2 gives the same ZeroBack-Q state and outputs as the earlier numpy P^2
inside full models, and run IDs, metrics.json and the runs index agree with each other.
"""
from __future__ import annotations

import copy
import csv
import json
import pickle
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import torch
from PIL import Image

from common.config import REPO_ROOT, load_config
from common.runrecord import ID_FIELDS, RunRecord
from data import annotate as ann
from data import calibration, normalise, sources, spacenet
from data import splits as splitmod
from data.cli import _load_tiles, _save_tiles
from eval import tables
from quant.qmodel import QuantModel
from train import data as tdata
from train import evaluate, models, run
from zbq import core
from zbq.attach import attach, zbq_forward
from zbq.core import ZBQConfig
from zbq.p2 import p2_batched_numpy

import fixtures
from test_train import det_cfg, prepare, seg_cfg

TRAIN_DATASETS = ("ssdd", "hrsid", "cloudsen12", "sen1floods11")


# ------------------------------------------------------------------ helpers and fixtures
def prepare_spacenet(dataset: str, tmp: Path) -> dict:
    """The three `data.cli` steps for SpaceNet (annotate, splits, bins), without run records,
    writing the same files to a temporary data folder."""
    cfg = {"raw_dir": str(tmp / "raw" / dataset), "prepared_dir": str(tmp / "prepared" / dataset),
           "out_dir": str(tmp / "data" / dataset), "early_fraction": 1 / 3,
           "calib_cities": ["Vegas"], "block_deg": 0.004, "product": "RGB-PanSharpen",
           "splits": {"test_fraction": 0.2, "val_fraction": 0.1, "seed": 0},
           "calib": {"max_size": 512, "seed": 0}}
    out = Path(cfg["out_dir"])
    df, rep = spacenet.prepare(dataset, cfg, progress=False)
    ann.save(df, rep, out)
    _save_tiles(df, cfg)
    df, sp = spacenet.build_splits(dataset, _load_tiles(cfg), cfg)
    splitmod.save(sp, spacenet.overlap_report(dataset, df), out)
    _save_tiles(df, cfg)
    df = _load_tiles(cfg)
    calibration.save(spacenet.build_calibration(dataset, df, cfg), out)
    norm = normalise.compute(spacenet.norm_pool(df), spacenet.read_image, spacenet.norm_valid)
    normalise.save(norm, out)
    return cfg


def sn_cfg(dataset: str) -> dict:
    return {**seg_cfg(dataset), "val_role": tdata.VAL_ROLE[dataset]}


@pytest.fixture(scope="module")
def sn2(tmp_path_factory):
    """SpaceNet 2 synthetic copy (20 x 20 chips with no-data edges), prepared and trained."""
    tmp = tmp_path_factory.mktemp("sn2")
    fixtures.make_spacenet2(tmp / "raw" / "spacenet2")
    data_cfg = prepare_spacenet("spacenet2", tmp)
    cfg = sn_cfg("spacenet2")
    entry = run.fit("spacenet2", cfg, data_cfg, runs_dir=tmp / "runs", device="cpu")
    return tmp, cfg, data_cfg, entry


@pytest.fixture(scope="module")
def ssdd(tmp_path_factory):
    tmp = tmp_path_factory.mktemp("ssdd_x")
    fixtures.make_ssdd(tmp / "raw", n_train=40, n_test=24)
    data_cfg = prepare("ssdd", tmp / "raw", tmp / "data",
                       {"bins": {"clutter_bins": 3, "unsplit_groups": ["inshore"],
                                 "min_count": 3}})
    cfg = det_cfg(tmp, seeds=(0,))
    entry = run.fit("ssdd", cfg, data_cfg, runs_dir=tmp / "runs", device="cpu")
    return tmp, cfg, data_cfg, entry


def p2_reference(x: torch.Tensor, p, lengths=None, compile=True) -> torch.Tensor:
    """`p2_torch` rebuilt from the earlier numpy P^2, one row at a time (own p, own length)."""
    a = x.detach().cpu().double().numpy()
    pv = np.broadcast_to(np.asarray(p.cpu() if torch.is_tensor(p) else p, float), (len(a),))
    n = [a.shape[1]] * len(a) if lengths is None else lengths.cpu().tolist()
    out = np.empty(len(a))
    groups: dict[tuple, list[int]] = {}
    for r in range(len(a)):                  # rows sharing (p, length) go in one numpy call
        groups.setdefault((float(pv[r]), int(n[r])), []).append(r)
    for (pr, nr), rows in groups.items():
        out[rows] = p2_batched_numpy(a[rows, :nr], pr)
    return torch.tensor(out, dtype=torch.float64, device=x.device)


def zbq_states(qm: QuantModel) -> dict:
    return {n: (a.zbq.state_dict(), list(a.zbq.log)) for n, a in qm.quantizers().items()}


def assert_same_states(a: dict, b: dict) -> None:
    assert a.keys() == b.keys()
    for n in a:
        (sa, la), (sb, lb) = a[n], b[n]
        for k in sa:
            assert (sa[k] == sb[k]) if k == "t" else torch.equal(sa[k], sb[k]), (n, k)
        assert la == lb, n


# ----------------------------------------------------- M1 / SpaceNet outputs -> training
def test_training_configs_match_data_configs_and_roles():
    """Each configs/train file points at a data config of the same dataset, and its
    validation role is one the data pipeline writes for that dataset."""
    for d in TRAIN_DATASETS:
        cfg = load_config(REPO_ROOT / "configs" / "train" / f"{d}.yaml")
        data_cfg = load_config(REPO_ROOT / cfg["data_config"])
        assert cfg["dataset"] == d and Path(data_cfg["out_dir"]).name == d
        assert cfg["val_role"] == tdata.VAL_ROLE[d]
        written = set(sources.SPLIT_ROLES[d].values()) | {"val_stream"}
        assert {cfg["val_role"], "test", *cfg.get("extra_eval_roles", [])} <= written
        assert cfg["model"]["arch"] in models.ARCHS and cfg["model"]["backup"] in models.ARCHS
        assert tdata.kind(d) == sources.get(d)["kind"]
    for d in spacenet.DATASETS:
        data_cfg = load_config(REPO_ROOT / "configs" / "data" / f"{d}.yaml")
        assert "prepared_dir" in data_cfg and tdata.SEG_CLASSES[d] == 2
        assert tdata.VAL_ROLE[d] == "val"


@pytest.mark.parametrize("d", [*TRAIN_DATASETS, "spacenet7", "spacenet2"])
def test_committed_data_outputs_have_the_roles_training_reads(d):
    """The data/ files in the repo (real runs) carry every role and column training reads."""
    out = REPO_ROOT / "data" / d
    sp = json.loads((out / "splits.json").read_text())
    roles = set(sp["roles"])
    if d in TRAIN_DATASETS:
        cfg = load_config(REPO_ROOT / "configs" / "train" / f"{d}.yaml")
        need = {"train", cfg["val_role"], "test", *cfg.get("extra_eval_roles", [])}
    else:
        need = {"train", tdata.VAL_ROLE[d], "test"}
    assert need <= roles
    ids = [t for r in sp["roles"].values() for t in r]
    assert len(ids) == len(set(ids)), "a tile has two roles"
    tiles = pd.read_parquet(out / "tiles.parquet")
    assert set(tiles["tile_id"]) == set(ids)
    norm = json.loads((out / "norm.json").read_text())
    bands = {"spacenet7": 3, "spacenet2": 3, "ssdd": 1, "hrsid": 1}.get(d, 13)   # SAR norm is unused by YOLOv8
    assert len(norm["mean"]) == len(norm["std"]) == bands
    if d in spacenet.DATASETS:
        assert {"side", "condition", "role"} <= set(tiles.columns)
        role = {t: r for r, l in sp["roles"].items() for t in l}
        assert (tiles["tile_id"].map(role) == tiles["role"]).all()
        test = tiles[tiles["role"] == "test"]
        assert set(sp["eval_sets"]["stream"]) == set(test.loc[test["side"] == "stream", "tile_id"])
        assert set(sp["eval_sets"]["control"]) == set(test.loc[test["side"] == "calib", "tile_id"])
        cal = json.loads((out / "calib_ids.json").read_text())["ids"]
        assert set(cal) <= set(tiles.loc[(tiles["role"] == "train") & (tiles["side"] == "calib"),
                                         "tile_id"])
    else:
        assert any(c.startswith("bin_") for c in tiles.columns)


@pytest.mark.parametrize("d", TRAIN_DATASETS)
def test_committed_bins_calibration_and_metric_groups_agree(d):
    """bins.json, tiles.parquet and calib_ids.json from the real M1 runs fit what training and
    evaluation do with them: the per-bin groups `train.evaluate` forms on test equal the bin
    counts M1 reports, unusable shift values stay out of the bins and the calibration set, and
    the calibration set is drawn from the training pool only."""
    out = REPO_ROOT / "data" / d
    tiles = pd.read_parquet(out / "tiles.parquet")
    bins_json = json.loads((out / "bins.json").read_text())
    kind = tdata.kind(d)
    test = tiles[tiles["role"] == "test"].reset_index(drop=True)
    groups = {}
    for col, label, ix in evaluate._bin_groups(test, kind):
        groups.setdefault(col, {})[label] = len(ix)
    expect = {}
    for f in bins_json["families"]:
        for i, n in enumerate(f["test_counts"]):
            if kind == "sar":
                expect.setdefault("bin_clutter", {})[f"{f['name']}|{i}"] = n
            else:
                expect.setdefault(f"bin_{f['name']}", {})[str(i)] = n
    assert groups == expect
    cal = json.loads((out / "calib_ids.json").read_text())
    assert cal["status"] == "ok" and len(cal["ids"]) == cal["size"] == len(set(cal["ids"]))
    pool = tiles.set_index("tile_id").loc[cal["ids"]]
    assert (pool["role"] == "train").all()
    if kind == "optical":
        # Fallback, suspect_low (aot_min_valid) and missing AOT: never binned, never calibrated.
        bad = test["aot_status"] != "ok"
        assert (test.loc[bad, "bin_aot"].astype(str) == "-1").all()
        assert (test.loc[~bad, "bin_aot"].astype(str) != "-1").all()
        assert (pool["aot_status"] == "ok").all()
        thr = load_config(REPO_ROOT / "configs" / "data" / f"{d}.yaml")["aot_min_valid"]
        ok = tiles["aot_status"] == "ok"
        assert (tiles.loc[ok, "aot_mean"] >= thr).all()
    else:
        # Inshore/offshore is known on every training tile, so the draw is stratified, and
        # every test bin is also present in the validation stream used for model selection.
        assert tiles.loc[tiles["role"] == "train", "inshore"].notna().all()
        assert set(pool["inshore"]) == {True, False}
        vs = set(tiles.loc[tiles["role"] == "val_stream", "bin_clutter"].astype(str))
        assert set(expect["bin_clutter"]) <= vs


def test_aot_min_valid_tiles_leave_training_metric_bins(tmp_path, monkeypatch):
    """On a synthetic CloudSEN12 run through the M1 steps with `aot_min_valid`, flagged tiles
    get no AOT bin, stay out of calibration, and are left out of the per-bin metrics that
    training writes, while still counting in the overall score."""
    from data.sources import cloudsen12
    monkeypatch.setattr(cloudsen12, "SIZE", 32)
    cloudsen12._mm_cache.clear()
    fixtures.make_cloudsen12(tmp_path / "raw", n=(16, 6, 12))
    data_cfg = prepare("cloudsen12", tmp_path / "raw", tmp_path / "data",
                       {"aot_min_valid": 0.25})
    tiles = pd.read_parquet(tmp_path / "data" / "tiles.parquet")
    low = tiles["aot_status"] == "suspect_low"
    assert low.any() and (tiles.loc[low, "aot_mean"] < 0.25).all()
    assert (tiles.loc[low, "bin_aot"].astype(str) == "-1").all()
    cal = json.loads((tmp_path / "data" / "calib_ids.json").read_text())["ids"]
    assert not set(cal) & set(tiles.loc[low, "tile_id"])
    entry = run.fit("cloudsen12", seg_cfg("cloudsen12"), data_cfg, runs_dir=tmp_path / "runs",
                    device="cpu")
    m = json.loads((tmp_path / "runs" / entry["checkpoints"]["0"]["run_id"] / "metrics.json")
                   .read_text())["test"]
    test = tiles[tiles["role"] == "test"]
    assert sum(v["n_tiles"] for v in m["bins"]["bin_aot"].values()) == int((~low[test.index]).sum())
    assert m["n_tiles"] == len(test)
    cloudsen12._mm_cache.clear()


@pytest.mark.parametrize("d", ["ssdd", "cloudsen12"])
def test_training_table_equals_m1_roles_and_bins(d, tmp_path, monkeypatch):
    """tile_table joins exactly the M1 roles (splits.json) and bin labels (tiles.parquet)."""
    if d == "cloudsen12":
        from data.sources import cloudsen12
        monkeypatch.setattr(cloudsen12, "SIZE", 32)
        cloudsen12._mm_cache.clear()
        fixtures.make_cloudsen12(tmp_path / "raw", n=(12, 4, 6))
        data_cfg = prepare(d, tmp_path / "raw", tmp_path / "data")
    else:
        fixtures.make_ssdd(tmp_path / "raw", n_train=30, n_test=12)
        data_cfg = prepare(d, tmp_path / "raw", tmp_path / "data",
                           {"bins": {"clutter_bins": 3, "unsplit_groups": ["inshore"],
                                     "min_count": 3}})
    table = tdata.tile_table(d, data_cfg).set_index("tile_id")
    sp = json.loads((tmp_path / "data" / "splits.json").read_text())
    for role, ids in sp["roles"].items():
        assert set(table.index[table["role"] == role]) == set(ids), role
    tiles = pd.read_parquet(tmp_path / "data" / "tiles.parquet").set_index("tile_id")
    cols = [c for c in tiles.columns if c.startswith("bin_")]
    assert cols and set(cols) <= set(tdata.BIN_COLUMNS[tdata.kind(d)])
    for c in cols:
        assert (table.loc[tiles.index, c].astype(str) == tiles[c].astype(str)).all(), c
    assert tdata.VAL_ROLE[d] in sp["roles"]
    if d == "cloudsen12":
        from data.sources import cloudsen12
        cloudsen12._mm_cache.clear()


def test_spacenet_tiles_read_by_training_with_ignore_index(sn2):
    """SpaceNet masks (255 = no data) reach the loss and the metrics as IGNORE_INDEX, the input
    has the 3 norm.json bands, and odd sizes are padded with ignored pixels only."""
    tmp, _, data_cfg, _ = sn2
    table = tdata.tile_table("spacenet2", data_cfg)
    tiles = pd.read_parquet(Path(data_cfg["out_dir"]) / "tiles.parquet").set_index("tile_id")
    assert (table.set_index("tile_id")["role"] == tiles.loc[table["tile_id"], "role"]).all()
    norm = json.loads((Path(data_cfg["out_dir"]) / "norm.json").read_text())
    ds = tdata.SegTiles("spacenet2", table, data_cfg, norm)
    n_nodata = 0
    for i, row in enumerate(table.to_dict("records")):
        mask = np.asarray(Image.open(row["mask_path"])).astype(np.int64)
        x, y, _ = ds[i]
        h, w = mask.shape
        assert x.shape == (3, 32, 32) and y.shape == (32, 32)
        assert set(np.unique(y.numpy())) <= {tdata.IGNORE_INDEX, 0, 1}
        assert torch.equal(y[:h, :w], torch.from_numpy(np.where(mask == 255, -1, mask)
                                                       .astype(np.int64)))
        assert (y[h:] == -1).all() and (y[:, w:] == -1).all() and (x[:, h:] == 0).all()
        n_nodata += int((mask == 255).sum())
    assert n_nodata > 0, "fixture should have no-data pixels"
    # The metric code ignores exactly those pixels.
    from eval import segmentation
    cm = segmentation.ConfusionMatrix(2, tdata.IGNORE_INDEX)
    for i in range(len(ds)):
        _, y, _ = ds[i]
        cm.update(np.zeros_like(y.numpy()), y.numpy())
    valid = sum(int((np.asarray(Image.open(p)) != 255).sum()) for p in table["mask_path"])
    assert cm.m.sum() == valid


def test_spacenet_fp32_run_scores_stream_and_control_sides(sn2):
    tmp, cfg, data_cfg, entry = sn2
    model, meta = run.checkpoint("spacenet2", 0, tmp / "runs")
    assert meta["arch"] == {"encoder": "resnet18", "in_channels": 3, "classes": 2}
    assert meta["preprocess"]["bands"] == 3
    assert entry["adequacy"]["split"] == "val"
    m = json.loads((tmp / "runs" / entry["checkpoints"]["0"]["run_id"] / "metrics.json")
                   .read_text())
    assert set(m) == {"val", "test"}
    sp = json.loads((Path(data_cfg["out_dir"]) / "splits.json").read_text())
    side = m["test"]["bins"]["side"]
    assert side["stream"]["n_tiles"] == len(sp["eval_sets"]["stream"])
    assert side["calib"]["n_tiles"] == len(sp["eval_sets"]["control"])
    tiles = pd.read_parquet(Path(data_cfg["out_dir"]) / "tiles.parquet")
    test = tiles[tiles["role"] == "test"]
    assert {k: v["n_tiles"] for k, v in m["test"]["bins"]["condition"].items()} == \
        test["condition"].value_counts().to_dict()
    assert set(m["test"]["per_tile_mIoU"]) == set(test["tile_id"])
    assert len(m["test"]["all"]["IoU_per_class"]) == 2


# --------------------------------------- checkpoint -> QuantModel -> ZeroBack-Q, batched P^2
def calib_inputs_seg(data_cfg: dict, dataset: str, n: int = 4) -> list[torch.Tensor]:
    out = Path(data_cfg["out_dir"])
    ids = json.loads((out / "calib_ids.json").read_text())["ids"][:n]
    table = tdata.tile_table(dataset, data_cfg).set_index("tile_id").loc[ids].reset_index()
    norm = json.loads((out / "norm.json").read_text())
    ds = tdata.SegTiles(dataset, table, data_cfg, norm)
    return [ds[i][0][None] for i in range(len(ds))]


def test_unet_checkpoint_runs_zbq_through_segment(sn2, monkeypatch):
    """A registered U-Net checkpoint wraps into QuantModel, ZeroBack-Q attaches with the
    calibration IDs from the data pipeline, and train.models.segment / evaluate run it with
    the batched P^2. Outputs and state equal the per-quantizer path and the numpy P^2."""
    tmp, _, data_cfg, _ = sn2
    model, _ = run.checkpoint("spacenet2", 0, tmp / "runs")
    calib = calib_inputs_seg(data_cfg, "spacenet2")
    qm = QuantModel(model, bits=8, per_channel=True, example=calib[0])
    attach(qm, calib, ZBQConfig(eta=0.1, t0=2))
    old, ref = copy.deepcopy(qm), copy.deepcopy(qm)
    table = tdata.roles(tdata.tile_table("spacenet2", data_cfg), "test")
    norm = json.loads((Path(data_cfg["out_dir"]) / "norm.json").read_text())
    xs = torch.cat([tdata.SegTiles("spacenet2", table, data_cfg, norm)[i][0][None]
                    for i in range(6)])

    new_maps = models.segment(qm, xs)                       # batched P^2, one call per tile
    old_maps = torch.cat([old(xs[i:i + 1]).argmax(1) for i in range(len(xs))])   # per layer
    with monkeypatch.context() as mp:
        mp.setattr(core, "p2_torch", p2_reference)          # earlier numpy P^2
        ref_maps = torch.cat([ref(xs[i:i + 1]).argmax(1) for i in range(len(xs))])
    assert torch.equal(new_maps, old_maps) and torch.equal(new_maps, ref_maps)
    s = zbq_states(qm)
    assert_same_states(s, zbq_states(old))
    assert_same_states(s, zbq_states(ref))
    assert all(st["t"] == len(xs) for st, _ in s.values())
    assert all(a.zbq._pending is None for a in qm.quantizers().values())
    # The FP32 evaluation code runs the quantized model unchanged.
    res = evaluate.eval_segmentation(copy.deepcopy(old), "spacenet2", table, data_cfg, norm,
                                     batch=4)
    assert 0.0 <= res["all"]["mIoU"] <= 1.0 and set(res["bins"]) == {"side", "condition"}


def test_yolo_checkpoint_runs_zbq_through_detect(ssdd, monkeypatch):
    tmp, cfg, data_cfg, _ = ssdd
    model, meta = run.checkpoint("ssdd", 0, tmp / "runs")
    imgsz = meta["preprocess"]["imgsz"]
    table = tdata.tile_table("ssdd", data_cfg).set_index("tile_id")
    cal_ids = json.loads((Path(data_cfg["out_dir"]) / "calib_ids.json").read_text())["ids"][:4]
    calib = [models.letterbox(models.read_sar_rgb(table.loc[t, "image_path"]), imgsz)[0][None]
             for t in cal_ids]
    qm = QuantModel(model, bits=4, per_channel=True, example=calib[0])
    attach(qm, calib, ZBQConfig(bits=4, eta=0.1, t0=2))
    old, ref = copy.deepcopy(qm), copy.deepcopy(qm)
    test = table[table["role"] == "test"].iloc[:5]
    images = [models.read_sar_rgb(p) for p in test["image_path"]]

    new = models.detect(qm, images, imgsz, batch=4)        # 2 chunks: 4 + 1 tiles, in order
    old_out = [models.detect(old, [im], imgsz)[0] for im in images]
    with monkeypatch.context() as mp:
        mp.setattr(core, "p2_torch", p2_reference)
        ref_out = [models.detect(ref, [im], imgsz)[0] for im in images]
    for a, b, c in zip(new, old_out, ref_out):
        for k in ("boxes", "scores", "labels"):
            assert np.array_equal(a[k], b[k]) and np.array_equal(a[k], c[k])
    s = zbq_states(qm)
    assert_same_states(s, zbq_states(old))
    assert_same_states(s, zbq_states(ref))
    # Q4: first conv and the 6 Detect branch outputs at 8 bits, the rest at 4.
    bits = {n: a.zbq.cfg.bits for n, a in qm.quantizers().items()}
    assert {n for n, b in bits.items() if b == 8} == qm.high_precision
    assert set(bits.values()) == {4, 8}


def test_zbq_with_several_streams_takes_whole_steps(sn2):
    tmp, _, data_cfg, _ = sn2
    model, _ = run.checkpoint("spacenet2", 0, tmp / "runs")
    calib = calib_inputs_seg(data_cfg, "spacenet2", 3)
    qm = QuantModel(model, bits=8, per_channel=True, example=calib[0])
    attach(qm, calib, ZBQConfig(eta=0.1, t0=1), n_streams=2)
    x = torch.cat(calib[:2] * 2)
    assert models.segment(qm, x).shape == (4, 32, 32)
    assert all(a.zbq.t == 2 for a in qm.quantizers().values())
    with pytest.raises(ValueError, match="2 streams"):
        models.segment(qm, x[:3])


def test_eta_zero_through_training_path_equals_static_rule(sn2):
    """With eta = 0 ZeroBack-Q keeps its initial parameters, so the training inference path
    gives the same maps as the static model with those parameters (init="rule")."""
    tmp, _, data_cfg, _ = sn2
    model, _ = run.checkpoint("spacenet2", 0, tmp / "runs")
    calib = calib_inputs_seg(data_cfg, "spacenet2")
    qm = QuantModel(model, bits=8, per_channel=True, example=calib[0])
    zs = attach(qm, calib, ZBQConfig(eta=0.0, t0=1))
    st = copy.deepcopy(qm)
    st.set_mode("static", weights=True)
    st.set_params({n: (z.scale.flatten().float(), z.zero.flatten().float())
                   for n, z in zs.items()})
    x = torch.cat(calib)
    static = torch.cat([models.segment(st, x[i:i + 1]) for i in range(len(x))])  # tile by tile
    assert torch.equal(models.segment(qm, x), static)
    assert all(torch.equal(z.scale, z.scale0) for z in zs.values())


# ------------------------------------------------------- run IDs, metrics.json, runs index
def check_runs_dir(runs_dir: Path, dataset: str, cfg: dict) -> None:
    reg = json.loads((runs_dir / run.REGISTRY).read_text())[dataset]
    rows = list(csv.DictReader((runs_dir / "index.csv").open()))
    by_id = {r["run_id"]: r for r in rows}
    key = cfg["adequacy"]["metric"]
    for seed, ck in reg["checkpoints"].items():
        rid = ck["run_id"]
        rec = json.loads((runs_dir / rid / "record.json").read_text())
        assert rec["run_id"] == rid == RunRecord(id=rec["id"], config={}).run_id
        assert rid == "__".join(str(v) for v in run.run_id_fields(dataset, reg["model"],
                                                                  int(seed)).values())
        assert by_id[rid]["status"] == "done"
        assert all(by_id[rid][k] == str(rec["id"][k]) for k in ID_FIELDS)
        assert by_id[rid]["config_hash"] == rec["config_hash"] == ck["config_hash"]
        m = json.loads((runs_dir / rid / "metrics.json").read_text())
        assert set(m) == set(run.eval_roles(cfg))
        for role, mm in m.items():
            assert rec["metrics"][f"{role}_{key}"] == pytest.approx(mm["all"][key])
            assert mm["n_tiles"] == mm["all"]["n_tiles"]
            assert all(v["n_tiles"] <= mm["n_tiles"] for col in mm["bins"].values()
                       for v in col.values())
        assert reg["adequacy"]["per_seed"][seed] == pytest.approx(m[cfg["val_role"]]["all"][key])
    df = tables.collect(tables.load_records(runs_dir), None, "fp32_train")
    assert set(df["train_seed"]) == {int(s) for s in reg["checkpoints"]}
    assert f"{cfg['val_role']}_{key}" in df.columns and "test_" + key in df.columns


def test_run_ids_metrics_and_index_agree_detection(ssdd):
    tmp, cfg, _, _ = ssdd
    check_runs_dir(tmp / "runs", "ssdd", cfg)


def test_run_ids_metrics_and_index_agree_spacenet(sn2):
    tmp, cfg, _, _ = sn2
    check_runs_dir(tmp / "runs", "spacenet2", cfg)


def test_committed_runs_index_and_manifest_merge_cleanly():
    """runs/index.csv and data/manifest.csv were extended by more than one branch."""
    with (REPO_ROOT / "runs" / "index.csv").open() as f:
        r = csv.reader(f)
        header = next(r)
        rows = list(r)
    assert header == ["run_id", *ID_FIELDS, "status", "git_commit", "config_hash", "bins_tag",
                      "start_time", "end_time"]
    for row in rows:
        assert len(row) == len(header)
        assert row[0] == "__".join(row[1:1 + len(ID_FIELDS)])
    m = pd.read_csv(REPO_ROOT / "data" / "manifest.csv", dtype=str)
    assert not m.duplicated(["dataset", "relpath"]).any()
    assert {"sen1floods11", "spacenet7", "spacenet2"} <= set(m["dataset"])


def test_sn2_bucket_download_feeds_prep_and_training(tmp_path, monkeypatch):
    """SpaceNet 2 fetched file by file from the unpacked bucket lands in the tarball layout:
    `spacenet.index_sn2`, the SpaceNet preparation and the training reader see the same tiles,
    labels and masks as from the tarballs, and `--limit` keeps whole image/label pairs."""
    from data import download

    tar = tmp_path / "tar"
    fixtures.make_spacenet2(tar / "raw" / "spacenet2")
    src = {}                                       # bucket key -> fixture file
    for p in (tar / "raw" / "spacenet2").rglob("*"):
        if not p.is_file():
            continue
        aoi = p.relative_to(tar / "raw" / "spacenet2").parts[0].removesuffix("_Train")
        num = p.stem.rsplit("_img", 1)[1]
        if p.suffix == ".tif":
            key = f"spacenet/SN2_buildings/train/{aoi}/PS-RGB/SN2_buildings_train_{aoi}_PS-RGB_img{num}.tif"
        else:
            key = (f"spacenet/SN2_buildings/train/{aoi}/geojson_buildings/"
                   f"SN2_buildings_train_{aoi}_geojson_buildings_img{num}.geojson")
        src[key] = p
    calls = []

    def s3_list(prefix):
        calls.append(prefix)
        return [{"key": k, "bytes": p.stat().st_size, "etag": "x"}
                for k, p in sorted(src.items()) if k.startswith(prefix)]

    def http_get(url, dest):
        dest.parent.mkdir(parents=True, exist_ok=True)
        dest.write_bytes(src[url.removeprefix(download.SPACENET_BASE)].read_bytes())

    monkeypatch.setattr(download, "_s3_list", s3_list)
    monkeypatch.setattr(download, "_http_get", http_get)
    bucket = tmp_path / "bucket"
    st = download.download_spacenet2_folders(bucket / "raw" / "spacenet2", workers=2)
    assert st == {"ok": len(src)}
    assert all("PS-RGB" in c or "geojson_buildings" in c for c in calls)
    again = download.download_spacenet2_folders(bucket / "raw" / "spacenet2", workers=2)
    assert again == {"cached": len(src)}                  # resumable

    a = prepare_spacenet("spacenet2", tar)
    b = prepare_spacenet("spacenet2", bucket)
    ta = pd.read_parquet(Path(a["out_dir"]) / "tiles.parquet").set_index("tile_id")
    tb = pd.read_parquet(Path(b["out_dir"]) / "tiles.parquet").set_index("tile_id")
    cols = ["condition", "side", "role", "scene_unit", "n_buildings", "nodata_fraction",
            "building_fraction", "height", "width"]
    pd.testing.assert_frame_equal(ta.sort_index()[cols], tb.sort_index()[cols])
    for t in ta.index[:6]:
        assert np.array_equal(np.asarray(Image.open(ta.loc[t, "mask_path"])),
                              np.asarray(Image.open(tb.loc[t, "mask_path"])))
    table = tdata.tile_table("spacenet2", b)
    assert set(table["tile_id"]) == set(tb.index)
    assert all(Path(p).is_relative_to(bucket) for p in table["image_path"])
    norm = json.loads((Path(b["out_dir"]) / "norm.json").read_text())
    assert norm == json.loads((Path(a["out_dir"]) / "norm.json").read_text())
    x, y, _ = tdata.SegTiles("spacenet2", table, b, norm)[0]
    assert x.shape[0] == 3 and set(np.unique(y.numpy())) <= {-1, 0, 1}

    lim = tmp_path / "lim" / "raw" / "spacenet2"
    download.download_spacenet2_folders(lim, limit=4, workers=2)
    imgs = sorted(lim.rglob("RGB-PanSharpen/*.tif"))
    labs = sorted(lim.rglob("geojson/buildings/*.geojson"))
    assert len(imgs) == len(labs) == 4 * 3                # 4 per city, 3 fixture cities
    df, info = spacenet.index_sn2(lim, ("Vegas",))
    assert len(df) == 12 and info["unlabelled_images_skipped"] == 0


def test_colab_manifest_check_accepts_what_the_builder_writes(tmp_path, monkeypatch):
    """colab/session.py checks raw data against data/manifest.csv as `data.manifest.build`
    now writes it (forward slashes, no downloader caches), and against the committed file."""
    import importlib.util
    from data import manifest
    spec = importlib.util.spec_from_file_location("colab_session",
                                                  REPO_ROOT / "colab" / "session.py")
    S = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(S)
    raw = tmp_path / "raw" / "cloudsen12"
    (raw / "train").mkdir(parents=True)
    (raw / "train" / "L1C_B1.dat").write_bytes(b"abc")
    (raw / ".cache" / "huggingface").mkdir(parents=True)
    (raw / ".cache" / "huggingface" / "x.metadata").write_bytes(b"c")
    repo = tmp_path / "repo"
    (repo / "data").mkdir(parents=True)
    manifest.build("cloudsen12", raw).to_csv(repo / "data" / "manifest.csv", index=False)
    monkeypatch.setattr(S, "REPO", repo)
    assert S.verify_manifest("cloudsen12", raw) == []
    (raw / "train" / "L1C_B1.dat").write_bytes(b"changed")
    assert S.verify_manifest("cloudsen12", raw) == ["train/L1C_B1.dat"]
    committed = pd.read_csv(REPO_ROOT / "data" / "manifest.csv", dtype=str)
    rel = committed["relpath"].str.replace("\\", "/", regex=False)
    assert not rel.str.startswith(".cache/").any()
    assert set(committed["dataset"]) >= set(S.DATASETS)


def test_coco_width_yolo_checkpoint_through_quant_and_zbq(tmp_path):
    """A YOLOv8n fine-tuned from COCO weights keeps an 80-wide class branch (Ultralytics 8.4).
    Its frozen checkpoint, loaded through run.checkpoint, must give the same outputs as the
    trained model, keep Q4's 8-bit last layers on the 6 Detect branch outputs, and run
    ZeroBack-Q (batched P^2 equal to the per-layer path) through train.models.detect."""
    torch.manual_seed(0)
    trained = models.build_yolo("yolov8n.yaml", 1, cls_width=80).eval()
    assert models.yolo_cls_width(trained.state_dict()) == 80
    family, arch = models.describe("yolov8n", nc=1)
    runs = tmp_path / "runs"
    rid = "fp32_train__ssdd__yolov8n__fp32__na__fp32__na__0"
    digest = models.save_frozen(runs / rid / "model.pt", family, arch, trained,
                                models.preprocess_spec("yolov8", imgsz=64), {})
    run.update_registry(runs, "ssdd", {"checkpoints": {"0": {
        "run_id": rid, "path": f"runs/{rid}/model.pt", "sha256": digest}}})
    model, meta = run.checkpoint("ssdd", 0, runs)
    x = torch.rand(2, 3, 64, 64)
    with torch.no_grad():
        assert torch.equal(model(x)[0], trained(x)[0])
    qm = QuantModel(model, bits=4, per_channel=True, example=x[:1])
    assert qm.high_precision == {"model.0.conv"} | {f"model.22.cv{b}.{i}.2"
                                                    for b in (2, 3) for i in range(3)}
    q = qm.quantizers()
    assert all(q[f"model.22.cv3.{i}.2"].channels == 80 and q[f"model.22.cv3.{i}.2"].bits == 8
               for i in range(3))
    calib = [torch.rand(1, 3, 64, 64) for _ in range(3)]
    attach(qm, calib, ZBQConfig(bits=4, eta=0.1, t0=1))
    old = copy.deepcopy(qm)
    images = [np.full((50, 70, 3), v, np.uint8) for v in (40, 90, 140)]
    new = models.detect(qm, images, meta["preprocess"]["imgsz"], batch=3)
    ref = [models.detect(old, [im], meta["preprocess"]["imgsz"])[0] for im in images]
    for a, b in zip(new, ref):
        assert all(np.array_equal(a[k], b[k]) for k in ("boxes", "scores", "labels"))
    assert_same_states(zbq_states(qm), zbq_states(old))


def _colab_session():
    import importlib.util
    spec = importlib.util.spec_from_file_location("colab_session",
                                                  REPO_ROOT / "colab" / "session.py")
    S = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(S)
    return S


@pytest.mark.parametrize("form", ["zip", "folder", "folder_backslash"])
def test_kaggle_raw_placement_matches_manifest_and_splits(form, tmp_path, monkeypatch):
    """A raw SSDD copy uploaded to Kaggle as a zip, as the folder Kaggle extracts it to, or with
    Windows backslashes kept in the names, is placed byte for byte: every file matches the
    manifest that `data.manifest.build` wrote (with Windows separators, as on Saad's machine),
    and training's tile table finds exactly the M1 roles."""
    import zipfile
    from data import manifest
    S = _colab_session()
    src_raw = tmp_path / "saad" / "raw" / "ssdd"
    fixtures.make_ssdd(src_raw, n_train=20, n_test=8)
    data_cfg = prepare("ssdd", src_raw, tmp_path / "data",
                       {"bins": {"clutter_bins": 3, "unsplit_groups": ["inshore"],
                                 "min_count": 2}})
    m = manifest.build("ssdd", src_raw)
    m["relpath"] = m["relpath"].str.replace("/", "\\")             # as written on Windows
    repo = tmp_path / "repo"
    (repo / "data").mkdir(parents=True)
    m.to_csv(repo / "data" / "manifest.csv", index=False)
    monkeypatch.setattr(S, "REPO", repo)
    files = [p for p in src_raw.rglob("*") if p.is_file()]
    inp = tmp_path / "input" / "grss-data"
    if form == "zip":
        inp.mkdir(parents=True)
        with zipfile.ZipFile(inp / "ssdd.zip", "w") as z:
            for p in files:
                z.write(p, "ssdd\\" + str(p.relative_to(src_raw)).replace("/", "\\"))
    else:
        base = inp / "ssdd" / "ssdd"
        for p in files:
            rel = p.relative_to(src_raw).as_posix()
            dest = base / (rel.replace("/", "\\") if form == "folder_backslash" else rel)
            dest.parent.mkdir(parents=True, exist_ok=True)
            dest.write_bytes(p.read_bytes())
    (tmp_path / "kaggle").mkdir()
    raw = S.place_raw_from(tmp_path / "input", "ssdd", tmp_path / "kaggle" / "raw")
    assert S.verify_manifest("ssdd", raw) == []
    placed = {p.relative_to(raw).as_posix() for p in raw.rglob("*")
              if p.is_file() and p.name not in (".copied", ".unzipped")}  # markers
    assert placed == set(m["relpath"].str.replace("\\", "/"))
    table = tdata.tile_table("ssdd", {**data_cfg, "raw_dir": str(raw)})
    sp = json.loads((tmp_path / "data" / "splits.json").read_text())
    assert {r: set(table.loc[table["role"] == r, "tile_id"]) for r in sp["roles"]} == \
        {r: set(ids) for r, ids in sp["roles"].items()}


def test_kaggle_restore_keeps_run_records_and_checkpoints(ssdd, tmp_path):
    """`restore` from an earlier version's output gives a runs folder that training, the
    registry, the checkpoint loader and the table builder all accept unchanged: finished seeds
    are not retrained and their hashes still verify."""
    import shutil
    S = _colab_session()
    prev_dir, cfg, data_cfg, entry = ssdd
    prev = tmp_path / "input" / "grss-output-v1" / "GRSS"
    shutil.copytree(prev_dir / "runs", prev / "runs")
    work = tmp_path / "working" / "GRSS"
    work.mkdir(parents=True)
    S.cmd_restore(work, tmp_path / "input")
    runs = work / "runs"
    before = {p.relative_to(prev / "runs"): p.read_bytes() for p in (prev / "runs").rglob("*")
              if p.is_file()}
    after = {p.relative_to(runs): p.read_bytes() for p in runs.rglob("*") if p.is_file()}
    assert after == before
    model, meta = run.checkpoint("ssdd", 0, runs)
    assert meta["family"] == "yolov8"
    again = run.fit("ssdd", cfg, data_cfg, runs_dir=runs, device="cpu")
    assert again["checkpoints"] == json.loads(json.dumps(entry["checkpoints"]))
    check_runs_dir(runs, "ssdd", cfg)
    assert (runs / "index.csv").read_bytes() == before[Path("index.csv")]


# ------------------------------------------------------------------- pilot P0 / G1 (1.10)
def _pilot_cfg(**over) -> dict:
    """The committed pilot config, cut to one cheap condition for CPU runs."""
    from pilot import run as prun
    cfg = prun.load_cfg()
    return {**cfg, "seeds": [0, 1, 2], "bits": [8], "granularity": ["per_tensor"],
            "calibrators": ["minmax"], "batch": 4,
            "g1": {**cfg["g1"], "n_boot": 50}, **over}


def test_pilot_config_reads_the_training_bin_columns():
    """The pilot scores the bin columns training evaluates, and judges G1 on one of them, for
    every dataset it (1.10) and E1 (1.11) will run on."""
    from pilot import run as prun
    cfg = prun.load_cfg()
    for kind in ("sar", "optical"):
        assert cfg["bin_columns"][kind] == tdata.BIN_COLUMNS[kind]
        assert cfg["g1_column"][kind] in cfg["bin_columns"][kind]
    for d in TRAIN_DATASETS:
        assert tdata.kind(d) in cfg["bin_columns"]
        assert d in cfg["datasets"] or d in ("ssdd", "sen1floods11")   # E1 reuses the pilot
        assert run.load_cfgs(d)[0]["seeds"] == cfg["seeds"]
    assert set(prun.BITS_NAME) == set(cfg["bits"])


@pytest.mark.parametrize("d", TRAIN_DATASETS)
def test_pilot_bins_are_the_training_bins_ordered_clean_to_worst(d):
    """On the committed M1 outputs: the pilot's test bins are exactly the groups train.evaluate
    scores, and the bin index G1 reads as severity (0 = clean, highest = worst) follows the
    shift variable upwards inside each family, as bins.json defines the edges."""
    from pilot import g1, run as prun
    out = REPO_ROOT / "data" / d
    tiles = pd.read_parquet(out / "tiles.parquet")
    test = tiles[tiles["role"] == "test"].reset_index(drop=True)
    kind = tdata.kind(d)
    ev = {}
    for col, label, ix in evaluate._bin_groups(test, kind):
        ev.setdefault(col, {})[label] = ix.tolist()
    cfg = prun.load_cfg()
    pilot = {c: {k: v.tolist() for k, v in prun.bin_groups(test, c).items()}
             for c in cfg["bin_columns"][kind]}
    assert pilot == ev
    fams = {(("bin_clutter" if kind == "sar" else f"bin_{f['name']}"),
             (f["name"] if kind == "sar" else "all")): f
            for f in json.loads((out / "bins.json").read_text())["families"]}
    for col, groups in pilot.items():
        by_fam: dict[str, dict[int, list]] = {}
        for label, ix in groups.items():
            fam, k = g1.family_of(label)
            by_fam.setdefault(fam, {})[k] = ix
        for fam, bins in by_fam.items():
            f = fams[(col, fam)]
            assert sorted(bins) == list(range(f["n_bins"]))
            v = [test.loc[bins[k], f["variable"]] for k in sorted(bins)]
            for lo, hi in zip(v, v[1:]):
                assert lo.max() <= hi.min()
    # G1 families: HRSID has two full families to pool, SSDD's inshore group is one bin
    gcol = cfg["g1_column"][kind]
    pooled = g1.pooled_bins(prun.bin_groups(test, gcol))
    if d == "hrsid":
        assert set(pooled) == {"pooled|0", "pooled|1", "pooled|2"}
        assert sum(len(v) for v in pooled.values()) == len(test)
    else:
        assert pooled == {}


def _pilot_all_seeds(pcfg: dict, runs: Path, data_cfg: dict) -> list[str]:
    """pilot.run.run (every registered seed) on the synthetic data config."""
    from pilot import run as prun
    return [i for s in prun.registered_seeds("ssdd", pcfg, runs)
            for i in prun.run_seed("ssdd", s, pcfg, runs, data_cfg=data_cfg)]


@pytest.fixture(scope="module")
def ssdd_pilot_x(ssdd, tmp_path_factory):
    """The pilot run on a copy of the integration SSDD training runs."""
    import shutil
    from pilot import run as prun
    tmp, cfg, data_cfg, entry = ssdd
    runs = tmp_path_factory.mktemp("ssdd_pilot_x") / "runs"
    shutil.copytree(tmp / "runs", runs)
    pcfg = _pilot_cfg()
    ids = _pilot_all_seeds(pcfg, runs, data_cfg)
    return runs, pcfg, ids


def test_pilot_fp32_scores_equal_the_training_test_metrics(ssdd, ssdd_pilot_x):
    """The pilot's FP32 predictions, scored by the G1 scorer, give the test mAP50 that FP32
    training wrote to metrics.json, overall and in every bin: both read the same registered
    checkpoint, test tiles, letterbox and bins."""
    from pilot import g1, run as prun
    tmp, cfg, data_cfg, entry = ssdd
    runs, pcfg, ids = ssdd_pilot_x
    fp32 = next(i for i in ids if i.endswith("__fp32__na__fp32__na__0"))
    units = pickle.loads((runs / fp32 / "units.pkl").read_bytes())
    test = tdata.roles(tdata.tile_table("ssdd", data_cfg), "test")
    gts = pickle.loads((runs / "pilot_gt" / "ssdd.pkl").read_bytes())
    assert units["tile_id"] == gts["tile_id"] == test["tile_id"].tolist()
    sc = g1.DetScorer(units["preds"], gts["gts"])
    m = json.loads((runs / entry["checkpoints"]["0"]["run_id"] / "metrics.json").read_text())["test"]
    assert sc.score()["mAP50"] == pytest.approx(m["all"]["mAP50"], abs=1e-9)
    for label, ix in prun.bin_groups(test, "bin_clutter").items():
        assert sc.score(ix)["mAP50"] == pytest.approx(m["bins"]["bin_clutter"][label]["mAP50"], abs=1e-9)
        assert len(ix) == m["bins"]["bin_clutter"][label]["n_tiles"]


def test_pilot_records_sit_beside_training_records(ssdd, ssdd_pilot_x):
    """experiment=pilot run ids follow the shared id layout, land in the same runs index and
    leave the training registry, records and table untouched."""
    from pilot import run as prun
    tmp, cfg, data_cfg, entry = ssdd
    runs, pcfg, ids = ssdd_pilot_x
    rows = {r["run_id"]: r for r in csv.DictReader((runs / "index.csv").open())}
    for i in ids:
        rec = json.loads((runs / i / "record.json").read_text())
        assert rec["run_id"] == i == RunRecord(id=rec["id"], config={}).run_id
        assert list(rec["id"]) == list(ID_FIELDS) and rec["id"]["experiment"] == "pilot"
        assert rows[i]["status"] == "done" and rows[i]["experiment"] == "pilot"
        assert rec["id"]["model"] == entry["model"]
    assert json.loads((runs / run.REGISTRY).read_text()) == json.loads((tmp / "runs" / run.REGISTRY).read_text())
    check_runs_dir(runs, "ssdd", cfg)
    assert len(tables.collect(tables.load_records(runs), None, "pilot")) == len(ids)


def test_pilot_on_cloudsen12_scores_like_training(tmp_path, monkeypatch):
    """Segmentation: the pilot's FP32 confusion matrices give the test mIoU (overall and per
    AOT and sun-angle bin) that training wrote, so the G1 scorer and the training evaluation
    agree on what mIoU is."""
    from data.sources import cloudsen12
    from pilot import g1, run as prun
    monkeypatch.setattr(cloudsen12, "SIZE", 32)
    cloudsen12._mm_cache.clear()
    fixtures.make_cloudsen12(tmp_path / "raw", n=(16, 6, 16))
    data_cfg = prepare("cloudsen12", tmp_path / "raw", tmp_path / "data")
    entry = run.fit("cloudsen12", seg_cfg("cloudsen12"), data_cfg, runs_dir=tmp_path / "runs",
                    device="cpu")
    ids = prun.run_seed("cloudsen12", 0, _pilot_cfg(), tmp_path / "runs", data_cfg=data_cfg)
    units = pickle.loads((tmp_path / "runs" / ids[0] / "units.pkl").read_bytes())
    m = json.loads((tmp_path / "runs" / entry["checkpoints"]["0"]["run_id"] / "metrics.json")
                   .read_text())["test"]
    sc = g1.SegScorer(units["cm"])
    assert sc.score()["mIoU"] == pytest.approx(m["all"]["mIoU"], abs=1e-12)
    test = tdata.roles(tdata.tile_table("cloudsen12", data_cfg), "test")
    for col in ("bin_aot", "bin_sza"):
        for label, ix in prun.bin_groups(test, col).items():
            assert sc.score(ix)["mIoU"] == pytest.approx(m["bins"][col][label]["mIoU"], abs=1e-12)
    cloudsen12._mm_cache.clear()


@pytest.mark.parametrize("names", [("training-v2", "pilot-v1"), ("a-training-v2", "z-pilot-v1")])
def test_kaggle_pilot_session_finds_new_seeds_and_skips_finished_conditions(names, ssdd, tmp_path):
    """The pilot notebook's second session: inputs are a newer training output (seeds 0 and 1)
    and the first pilot session's output (seed 0 scored, with the older registry and index).
    Whichever input `restore` meets first, the pilot sees both checkpoints, scores seed 1, skips
    every seed-0 condition, and the index lists every run."""
    import shutil
    from pilot import run as prun
    S = _colab_session()
    tmp, cfg, data_cfg, entry = ssdd
    pcfg = _pilot_cfg()
    # first pilot session: training v1 output (seed 0) restored, pilot scores seed 0
    inp1 = tmp_path / "in1"
    shutil.copytree(tmp / "runs", inp1 / "training-v1" / "GRSS" / "runs")
    work1 = tmp_path / "w1" / "GRSS"
    work1.mkdir(parents=True)
    S.cmd_restore(work1, inp1)
    ids0 = _pilot_all_seeds(pcfg, work1 / "runs", data_cfg)
    # training meanwhile adds seed 1 on top of v1
    train2 = tmp_path / "in2" / names[0] / "GRSS" / "runs"
    shutil.copytree(tmp / "runs", train2)
    run.fit("ssdd", det_cfg(tmp, seeds=(0, 1)), data_cfg, runs_dir=train2, device="cpu")
    shutil.copytree(work1, tmp_path / "in2" / names[1] / "GRSS")
    work2 = tmp_path / "w2" / "GRSS"
    work2.mkdir(parents=True)
    S.cmd_restore(work2, tmp_path / "in2")
    runs = work2 / "runs"
    assert prun.registered_seeds("ssdd", pcfg, runs) == [0, 1]
    stamp = {i: (runs / i / "units.pkl").stat().st_mtime_ns for i in ids0}
    ids = _pilot_all_seeds(pcfg, runs, data_cfg)
    assert set(ids0) < set(ids) and len(ids) == 2 * len(ids0)
    assert stamp == {i: (runs / i / "units.pkl").stat().st_mtime_ns for i in ids0}
    index = {r["run_id"] for r in csv.DictReader((runs / "index.csv").open())}
    assert set(ids) <= index
    check_runs_dir(runs, "ssdd", det_cfg(tmp, seeds=(0, 1)))


def test_kaggle_notebooks_find_only_their_own_bundle(tmp_path):
    """Training and pilot bundles share one Kaggle Dataset: each Kaggle notebook's bundle
    search (training, CloudSEN12 download and training, pilot), run on an input folder holding
    both, finds only its own file."""
    import glob
    import re
    ds = tmp_path / "input" / "grss-data"
    ds.mkdir(parents=True)
    for name in ("zbq-code.bundle", "zbq-pilot.bundle"):
        (ds / name).write_bytes(b"")
    want = {nb.name: "zbq-pilot.bundle" if "pilot" in nb.name else "zbq-code.bundle"
            for nb in (REPO_ROOT / "colab").glob("kaggle_*.ipynb")}
    assert {"kaggle_training.ipynb", "kaggle_pilot.ipynb"} <= set(want)
    for nb_name, own in want.items():
        nb = json.loads((REPO_ROOT / "colab" / nb_name).read_text())
        code = "".join("".join(c["source"]) for c in nb["cells"] if c["cell_type"] == "code")
        pats = re.findall(r'glob\.glob\("(/kaggle/input/[^"]*\.bundle)"', code)
        assert len(pats) == 1, nb_name
        found = glob.glob(pats[0].replace("/kaggle/input", str(tmp_path / "input")), recursive=True)
        assert [Path(f).name for f in found] == [own]


# --------------------------------------------------------- ZeroBack-Q on validation (G7)
def test_g7_config_agrees_with_the_pilot_and_training():
    """G7 judges clean tiles with the pilot's G1 column and deciding family (Saad's pooled
    choice), on the same seeds, bit-widths and granularities, against the MSE static PTQ that
    the pilot marks primary."""
    from pilot import run as prun
    from zbq import validate as zv
    g7, pilot = zv.load_cfg(), prun.load_cfg()
    assert g7["g1_column"] == pilot["g1_column"]
    assert g7["deciding_family"] == pilot["g1"]["deciding_family"]
    for k in ("seeds", "bits", "granularity", "metric"):
        assert g7[k] == pilot[k], k
    assert g7["calibrator"] in pilot["calibrators"] and g7["calibrator"] == "mse"
    assert set(g7["datasets"]) == set(TRAIN_DATASETS)


@pytest.mark.parametrize("d,label", [("hrsid", "pooled|0"), ("ssdd", "all|offshore|0"),
                                     ("cloudsen12", "0"), ("sen1floods11", "0")])
def test_g7_clean_tiles_on_the_committed_validation_streams(d, label):
    """On the real M1 outputs the clean G7 tiles are the lowest-shift bin of the deciding
    family on the validation stream: never a test, training or calibration tile, all binned,
    and below every other bin of their family on the shift variable."""
    from pilot import g1, run as prun
    from zbq import validate as zv
    cfg = zv.load_cfg()
    tiles = pd.read_parquet(REPO_ROOT / "data" / d / "tiles.parquet")
    val = tiles[tiles["role"] == zv.ROLE].reset_index(drop=True)
    got, ids = zv.clean_tiles(val, d, cfg)
    assert got == label and ids and len(ids) == len(set(ids))
    by_id = tiles.set_index("tile_id")
    assert (by_id.loc[ids, "role"] == zv.ROLE).all()
    cal = set(json.loads((REPO_ROOT / "data" / d / "calib_ids.json").read_text())["ids"])
    assert not cal & set(ids)
    col = cfg["g1_column"][tdata.kind(d)]
    var = zv.SHIFT_VARIABLE[col]
    groups = prun.bin_groups(val, col)
    fam = g1.family_of(label)[0]
    if fam == "pooled":
        groups = g1.pooled_bins(groups)
    others = [l for l in groups if g1.family_of(l)[0] == g1.family_of(label)[0] and l != label]
    assert others
    if fam != "pooled":                 # pooled bins mix families with their own edges
        hi = val.loc[groups[label], var].max()
        assert all(hi <= val.loc[groups[l], var].min() for l in others)
    if d == "sen1floods11":
        assert len(ids) <= cfg["zbq"]["t0"]          # flagged adaptation-limited in g7.md


@pytest.fixture(scope="module")
def ssdd_g7_x(ssdd, ssdd_pilot_x, tmp_path_factory):
    """G7 run on a copy of the integration SSDD runs that already hold the pilot records."""
    import shutil
    from zbq import validate as zv
    tmp, cfg, data_cfg, entry = ssdd
    pruns, pcfg, pids = ssdd_pilot_x
    runs = tmp_path_factory.mktemp("ssdd_g7_x") / "runs"
    shutil.copytree(pruns, runs)
    gcfg = {**zv.load_cfg(), "bits": [8], "granularity": ["per_tensor"], "batch": 4,
            "shuffle_seeds": [0], "zbq": {**zv.load_cfg()["zbq"], "t0": 3, "p2_subsample": 256},
            "g7": {**zv.load_cfg()["g7"], "n_boot": 50}}
    ids = [i for s in zv.registered_seeds("ssdd", gcfg, runs)
           for i in zv.run_seed("ssdd", s, gcfg, runs, data_cfg=data_cfg)]
    return runs, gcfg, ids, pids


def test_g7_never_reads_test_tiles_and_sits_beside_pilot_and_training(ssdd, ssdd_pilot_x, ssdd_g7_x):
    """Every tile in every G7 output (static, eta0, zbq streams, playback, ground truth) is a
    validation-stream tile, never test; G7 records follow the shared id layout and index, and
    leave the training registry, the FP32 records and the pilot's G1 inputs as they were."""
    from pilot import g1
    from zbq import validate as zv
    tmp, cfg, data_cfg, entry = ssdd
    runs, gcfg, ids, pids = ssdd_g7_x
    table = tdata.tile_table("ssdd", data_cfg)
    val = set(tdata.roles(table, zv.ROLE)["tile_id"])
    test = set(tdata.roles(table, "test")["tile_id"])
    seen = set()
    for i in ids:
        u = pickle.loads((runs / i / "units.pkl").read_bytes())
        parts = list(u["streams"].values()) if "streams" in u else [u]
        for part in parts:
            seen |= {t for t in part["tile_id"] if t is not None}
    gt = pickle.loads((runs / "g7_gt" / "ssdd.pkl").read_bytes())
    seen |= set(gt["tile_id"])
    assert seen and seen <= val and not seen & test
    rows = {r["run_id"]: r for r in csv.DictReader((runs / "index.csv").open())}
    for i in ids:
        rec = json.loads((runs / i / "record.json").read_text())
        assert rec["run_id"] == i == RunRecord(id=rec["id"], config={}).run_id
        assert rec["id"]["experiment"] == "g7" and rows[i]["status"] == "done"
    assert {json.loads((runs / i / "record.json").read_text())["id"]["condition"] for i in ids} \
        == {"static", "eta0", "zbq", "playback"}
    eta0 = next(i for i in ids if "__eta0__" in i)
    rec = json.loads((runs / eta0 / "record.json").read_text())
    assert rec["metrics"]["equal"] and rec["metrics"]["params_fixed"]
    check_runs_dir(runs, "ssdd", cfg)
    assert json.loads((runs / run.REGISTRY).read_text()) == json.loads((tmp / "runs" / run.REGISTRY).read_text())
    keys = lambda r: {(s, k) for s, c in g1.load_units("ssdd", r, _pilot_cfg()).items() for k in c}
    assert keys(runs) == keys(ssdd_pilot_x[0])
    res = zv.analyse("ssdd", gcfg, runs, out_dir=runs / "g7_out")
    assert (runs / "g7_out" / "g7.md").exists() and res


# ------------------------------------------------------------------- CloudSEN12 on Kaggle
CS12_CODE = ["src/train/data.py", "src/train/seg.py", "src/train/models.py", "src/train/cli.py",
             "src/train/evaluate.py", "src/data/sources/cloudsen12.py",
             "configs/data/cloudsen12.yaml", "data/cloudsen12"]


def _at(commit: str, path: str) -> str:
    import subprocess
    return subprocess.run(["git", "show", f"{commit}:{path}"], cwd=REPO_ROOT, capture_output=True,
                          text=True, check=True).stdout


def test_cloudsen12_kaggle_runs_the_code_master_tests():
    """The CloudSEN12 notebook clones the training bundle (phase1/kaggle, f1eeb66), not master.
    The code it runs there (data reading, U-Net training, evaluation, session placement, the
    M1 outputs and its manifest rows) is the code master tests, and the training config
    differs only in the adequacy criterion, so CloudSEN12 records the same commit as the other
    three datasets and its results pass the cross-tests above."""
    import ast
    import subprocess
    import yaml
    base = "f1eeb66"
    diff = subprocess.run(["git", "diff", "--stat", base, "HEAD", "--", *CS12_CODE],
                          cwd=REPO_ROOT, capture_output=True, text=True, check=True).stdout
    assert diff == ""
    then, now = (yaml.safe_load(t) for t in (_at(base, "configs/train/cloudsen12.yaml"),
                 (REPO_ROOT / "configs/train/cloudsen12.yaml").read_text()))
    drop = lambda c: {k: v for k, v in c.items() if k != "adequacy"}
    assert drop(then) == drop(now)
    funcs = lambda src: {n.name: ast.dump(n) for n in ast.parse(src).body
                         if isinstance(n, ast.FunctionDef)}
    old, new = funcs(_at(base, "colab/session.py")), funcs((REPO_ROOT / "colab/session.py").read_text())
    for name in ("place_raw_from", "cmd_data", "check_tiles", "cmd_env", "commit_lock",
                 "verify_manifest"):
        assert old[name] == new[name], name
    import io
    rows = lambda t: pd.read_csv(io.StringIO(t), dtype=str).query("dataset == 'cloudsen12'")
    pd.testing.assert_frame_equal(rows(_at(base, "data/manifest.csv")).reset_index(drop=True),
                                  rows((REPO_ROOT / "data/manifest.csv").read_text()).reset_index(drop=True))


def test_cloudsen12_linked_from_part_outputs_trains_like_the_original(tmp_path, monkeypatch):
    """Part notebooks' outputs, linked by the training notebook, give training exactly the
    tiles, roles and pixels the original download gives: M1's splits hold, and an image and
    label read through the links equal the ones read from the original files."""
    import re
    from data import manifest as man
    from data.sources import cloudsen12
    monkeypatch.setattr(cloudsen12, "SIZE", 32)
    cloudsen12._mm_cache.clear()
    orig = tmp_path / "raw0" / "cloudsen12"
    fixtures.make_cloudsen12(orig, n=(16, 6, 16))
    data_cfg = prepare("cloudsen12", orig, tmp_path / "data")
    m = man.build("cloudsen12", orig)
    repo = tmp_path / "repo"
    (repo / "data").mkdir(parents=True)
    m.to_csv(repo / "data" / "manifest.csv", index=False)
    inp = tmp_path / "input"
    keep = [r for r in m["relpath"] if not r.endswith("L2A_AOT.dat")]
    for i, rel in enumerate(keep):                       # spread over four part outputs
        dst = inp / f"cs12-part{i % 4 + 1}" / "GRSS" / "cloudsen12" / rel
        dst.parent.mkdir(parents=True, exist_ok=True)
        dst.write_bytes((orig / rel).read_bytes())
    nb = json.loads((REPO_ROOT / "colab" / "kaggle_cloudsen12_training.ipynb").read_text())
    cell = next("".join(c["source"]) for c in nb["cells"]
                if c["cell_type"] == "code" and "def link_cloudsen12" in "".join(c["source"]))
    src = re.sub(r"\nlink_cloudsen12\(\)\n.*", "\n", cell, flags=re.S)
    monkeypatch.chdir(repo)
    g: dict = {}
    exec(src, g)
    g["link_cloudsen12"](inp, Path("raw/cloudsen12"))
    linked = repo / "raw" / "cloudsen12"
    S = _colab_session()
    monkeypatch.setattr(S, "REPO", repo)
    assert S.place_raw_from(inp, "cloudsen12", repo / "raw") == linked
    a = tdata.tile_table("cloudsen12", data_cfg)
    cloudsen12._mm_cache.clear()
    b = tdata.tile_table("cloudsen12", {**data_cfg, "raw_dir": str(linked)})
    splits = json.loads((Path(data_cfg["out_dir"]) / "splits.json").read_text())
    assert b["role"].value_counts().to_dict() == {r: len(v) for r, v in splits["roles"].items()}
    assert a["tile_id"].tolist() == b["tile_id"].tolist() and (a["role"] == b["role"]).all()
    norm = json.loads((Path(data_cfg["out_dir"]) / "norm.json").read_text())
    for role in ("train", "test"):
        ra = tdata.roles(a, role).head(3)
        rb = tdata.roles(b, role).head(3)
        cloudsen12._mm_cache.clear()
        xa = list(tdata.SegTiles("cloudsen12", ra, data_cfg, norm, augment=False))
        cloudsen12._mm_cache.clear()
        xb = list(tdata.SegTiles("cloudsen12", rb, {**data_cfg, "raw_dir": str(linked)}, norm,
                                 augment=False))
        for (x1, y1, _), (x2, y2, _) in zip(xa, xb):
            assert torch.equal(x1, x2) and torch.equal(y1, y2)
    assert all(p.is_symlink() for p in linked.rglob("*.dat"))
    cloudsen12._mm_cache.clear()


# ------------------------------------------------------------- real FP32 results (Kaggle)
RUNS = REPO_ROOT / "runs"


def _registered(dataset: str) -> dict:
    reg = json.loads((RUNS / run.REGISTRY).read_text()) if (RUNS / run.REGISTRY).exists() else {}
    e = reg.get(dataset, {})
    if not e:
        pytest.skip(f"no {dataset} results in runs/{run.REGISTRY}")
    return e


@pytest.mark.parametrize("d", TRAIN_DATASETS)
def test_committed_fp32_registry_matches_index_code_and_environment(d):
    """The registry and index rows a Kaggle run committed name a code commit that is in
    master's history and its config (master's training config may differ only in the adequacy
    criterion), the environment lock now in the repo, and the frozen M1 bins."""
    import subprocess
    import yaml
    from common.env import env_lock_hash
    from common.runrecord import config_hash
    e = _registered(d)
    all_rows = list(csv.DictReader((RUNS / "index.csv").open()))
    rows = {r["run_id"]: r for r in all_rows}
    trained = [r["run_id"] for r in all_rows if r["experiment"] == "fp32_train"]
    assert len(trained) == len(set(trained)), "an FP32 run is listed twice"
    cfg = run.load_cfgs(d)[0]
    assert set(e["checkpoints"]) == {str(s) for s in cfg["seeds"]}
    assert e["adequacy"]["passed"] and e["model"] == cfg["model"]["arch"]
    assert e["adequacy"]["per_seed"].keys() == e["checkpoints"].keys()
    for seed, ck in e["checkpoints"].items():
        r = rows[ck["run_id"]]
        assert ck["run_id"] == "__".join(str(v) for v in run.run_id_fields(d, e["model"], int(seed)).values())
        assert r["status"] == "done" and r["git_commit"] == ck["git_commit"]
        assert r["bins_tag"] == run.BINS_TAG
        commit = ck["git_commit"].removesuffix("-dirty")
        assert subprocess.run(["git", "merge-base", "--is-ancestor", commit, "HEAD"],
                              cwd=REPO_ROOT).returncode == 0
        # the config at that commit is the one hashed; master may differ only in the adequacy
        # criterion (applied later by `register`), never in what training does
        then = yaml.safe_load(subprocess.run(["git", "show", f"{commit}:configs/train/{d}.yaml"],
                                             cwd=REPO_ROOT, capture_output=True, text=True,
                                             check=True).stdout)
        assert r["config_hash"] == ck["config_hash"] == config_hash(then)
        drop = lambda c: {k: v for k, v in c.items() if k != "adequacy" and not k.startswith("_")}
        assert drop(then) == drop(cfg)
        assert ck["path"] == f"runs/{ck['run_id']}/model.pt"
        rec_path = RUNS / ck["run_id"] / "record.json"
        if rec_path.exists():
            rec = json.loads(rec_path.read_text())
            assert rec["env_lock_hash"] == env_lock_hash()
            assert rec["artifacts"]["model_sha256"] == ck["sha256"]
            assert rec["metrics"][f"{cfg['val_role']}_{e['adequacy']['metric']}"] == \
                pytest.approx(e["adequacy"]["per_seed"][seed])


def _run_dirs(d: str) -> list[Path]:
    e = _registered(d)
    dirs = [RUNS / ck["run_id"] for ck in e["checkpoints"].values()]
    if not all((p / "model.pt").exists() for p in dirs):
        pytest.skip(f"{d} run folders (git-ignored) are not in runs/")
    return dirs


@pytest.mark.parametrize("d", TRAIN_DATASETS)
def test_fp32_metrics_bins_are_the_pilot_bins(d):
    """The bins real FP32 training scored on validation and test are, label for label and tile
    for tile, the bins the pilot will score on the committed M1 outputs."""
    from pilot import run as prun
    dirs = _run_dirs(d)
    cfg = run.load_cfgs(d)[0]
    tiles = pd.read_parquet(REPO_ROOT / "data" / d / "tiles.parquet")
    for p in dirs:
        m = json.loads((p / "metrics.json").read_text())
        assert set(m) == set(run.eval_roles(cfg))
        for role in m:
            rows = tiles[tiles["role"] == role].reset_index(drop=True)
            assert m[role]["n_tiles"] == len(rows)
            for col in tdata.BIN_COLUMNS[tdata.kind(d)]:
                want = {k: len(v) for k, v in prun.bin_groups(rows, col).items()}
                got = {k: v["n_tiles"] for k, v in m[role]["bins"].get(col, {}).items()}
                assert got == want, (role, col)


@pytest.mark.parametrize("d", TRAIN_DATASETS)
def test_fp32_checkpoints_load_and_quantize_for_the_pilot(d):
    """Each real checkpoint loads through run.checkpoint with its registered hash, the pilot
    finds every seed, and W8A4 PTQ (8-bit first and last layers) runs on it through the shared
    inference path."""
    from pilot import run as prun
    _run_dirs(d)
    pcfg = prun.load_cfg()
    assert prun.registered_seeds(d, pcfg, RUNS) == pcfg["seeds"]
    model, meta = run.checkpoint(d, 0, RUNS)
    for s in pcfg["seeds"][1:]:
        assert run.checkpoint(d, s, RUNS)[1]["arch"] == meta["arch"]
    rng = np.random.default_rng(0)
    if meta["family"] == "yolov8":
        assert meta["preprocess"]["kind"] == "letterbox_255"
        imgsz = meta["preprocess"]["imgsz"]
        ims = [rng.integers(0, 255, (imgsz, imgsz, 3), dtype=np.uint8) for _ in range(2)]
        x = torch.stack([models.letterbox(im, imgsz)[0] for im in ims])
        qm = QuantModel(copy.deepcopy(model), bits=4, per_channel=False, example=x[:1])
        assert len(qm.high_precision) == 7
        qm.calibrate([x], "minmax")
        out = models.detect(qm, ims, imgsz)
        assert len(out) == 2 and all(o["boxes"].shape[1] == 4 for o in out)
    else:
        norm = json.loads((REPO_ROOT / "data" / d / "norm.json").read_text())
        assert meta["preprocess"]["mean"] == norm["mean"] and meta["preprocess"]["std"] == norm["std"]
        x = torch.from_numpy(rng.normal(size=(2, len(norm["mean"]), 64, 64)).astype(np.float32))
        qm = QuantModel(copy.deepcopy(model), bits=4, per_channel=False, example=x[:1])
        qm.calibrate([x], "minmax")
        assert models.segment(qm, x).shape == (2, 64, 64)


def test_real_adequacy_configs_through_registry(tmp_path):
    """The committed adequacy blocks (published result, margin, floor, source) go through the
    criterion and the registry as later steps read them, on the role the data pipeline writes."""
    for d in TRAIN_DATASETS:
        cfg, data_cfg = run.load_cfgs(d)
        a = cfg["adequacy"]
        sp = json.loads((Path(data_cfg["out_dir"]) / "splits.json").read_text())
        assert cfg["val_role"] in sp["roles"]
        assert 0 < a["floor"] < a["published"] <= 1
        ok = run.adequacy(cfg, {s: a["floor"] + 0.001 * s for s in cfg["seeds"]})
        low = run.adequacy(cfg, {**{s: a["published"] for s in cfg["seeds"]}, 1: a["floor"] - 1e-6})
        assert ok["passed"] and not low["passed"] and low["seeds_below_floor"] == [1]
        run.update_registry(tmp_path, d, {"model": cfg["model"]["arch"], "adequacy": low,
                                          "switched_to_backup": False, "checkpoints": {}})
        back = json.loads((tmp_path / run.REGISTRY).read_text())[d]["adequacy"]
        assert back["source"] == a["source"] and back["floor"] == a["floor"]
        assert back["published"] == a["published"] and back["split"] == cfg["val_role"]
        assert "--backup" in back["action"]


@pytest.mark.parametrize("d", TRAIN_DATASETS)
def test_real_fp32_results_pass_the_committed_floors(d):
    """Every trained seed's recorded validation score, put through the committed adequacy
    criterion (published - margin, max spread), passes: the floors can replace the placeholder
    without retraining or switching to the backup model."""
    e = _registered(d)
    cfg = run.load_cfgs(d)[0]
    a = cfg["adequacy"]
    assert a["floor"] == pytest.approx(round(a["published"] - a["margin"], 3))
    scores = {int(s): v for s, v in e["adequacy"]["per_seed"].items()}
    res = run.adequacy(cfg, scores)
    assert res["passed"] and res["seeds_below_floor"] == [] and res["action"] == "keep"
    assert res["floor"] == a["floor"] and res["split"] == e["adequacy"]["split"]


@pytest.mark.parametrize("d,want", [("hrsid", "pooled"), ("ssdd", None),
                                    ("cloudsen12", "all"), ("sen1floods11", "all")])
def test_g1_deciding_family_exists_on_the_committed_bins(d, want):
    """Saad's choice (pooled decides HRSID) meets the real M1 bins: G1's family table, built
    from the committed test bins as g1.analyse builds it, has the configured deciding family
    with a worst and a clean bin where it should (HRSID, the optical datasets) and falls back to
    every family where it cannot (SSDD: one unsplit inshore bin, so nothing to pool)."""
    from pilot import g1, run as prun
    cfg = prun.load_cfg()
    kind = tdata.kind(d)
    tiles = pd.read_parquet(REPO_ROOT / "data" / d / "tiles.parquet")
    test = tiles[tiles["role"] == "test"].reset_index(drop=True)
    gcol = cfg["g1_column"][kind]
    bins = prun.bin_groups(test, gcol)
    bins.update(g1.pooled_bins(bins))
    fams: dict[str, dict[int, str]] = {}
    for label in bins:
        fam, b = g1.family_of(label)
        fams.setdefault(fam, {})[b] = label
    got = g1.deciding_family(cfg["g1"]["deciding_family"][kind], fams)
    assert got == want
    if want:
        by_idx = fams[want]
        assert sorted(by_idx) == list(range(len(by_idx))) and len(by_idx) >= 2


# ---------------------------------------------------------- integer agreement (1.9, G13)
@pytest.mark.parametrize("d", TRAIN_DATASETS)
def test_real_checkpoints_fold_every_batchnorm_and_keep_fp32(d):
    """Each registered checkpoint wrapped by QuantModel (the pilot, G7 and the integer path)
    has no BatchNorm left, and the folded model in fp32 mode gives the checkpoint's output."""
    from torch import nn
    dirs = _run_dirs(d)
    model, meta = run.checkpoint(d, 0, RUNS)
    rng = np.random.default_rng(1)
    if meta["family"] == "yolov8":
        x = torch.rand(1, 3, 160, 160)
    else:
        x = torch.from_numpy(rng.normal(size=(1, len(meta["preprocess"]["mean"]), 64, 64))
                             .astype(np.float32))
    with torch.no_grad():
        ref = models.forward(model, x)
        qm = QuantModel(copy.deepcopy(model), bits=8, per_channel=False, example=x)
        assert not any(isinstance(m, nn.BatchNorm2d) for m in qm.modules())
        qm.set_mode("fp32", weights=False)
        got = models.forward(qm, x)
    ref = ref[0] if isinstance(ref, (list, tuple)) else ref
    got = got[0] if isinstance(got, (list, tuple)) else got
    assert torch.allclose(got, ref, rtol=1e-4, atol=1e-3 * float(ref.abs().max()))
    assert len(dirs) == 3


@pytest.mark.parametrize("d", ["hrsid", "sen1floods11"])
def test_real_checkpoint_integer_layers_match_the_simulation(d, tmp_path):
    """On a registered checkpoint (the detector G13 runs on, and a U-Net), INT8 per-tensor
    static PTQ converts to integer kernels whose every convolution, fed the simulation's own
    input, gives the simulation's codes and output within the committed tolerance, and the
    whole integer model tracks the simulation through the shared inference path."""
    pytest.importorskip("onnxruntime")
    from quant import integer
    _run_dirs(d)
    tol = load_config(REPO_ROOT / "configs" / "integer" / "default.yaml")["tolerance"]
    model, meta = run.checkpoint(d, 0, RUNS)
    rng = np.random.default_rng(2)
    if meta["family"] == "yolov8":
        ims = [rng.integers(0, 255, (256, 256, 3), dtype=np.uint8) for _ in range(2)]
        x = torch.stack([models.letterbox(im, 256)[0] for im in ims])
    else:
        x = torch.from_numpy(rng.normal(size=(2, len(meta["preprocess"]["mean"]), 64, 64))
                             .astype(np.float32))
    qm = QuantModel(copy.deepcopy(model), bits=8, per_channel=False, example=x[:1])
    qm.calibrate([x], "minmax")
    res = integer.layer_check(qm, x[:1], integer.layer_sessions(qm))
    assert len(res) == len(qm.qconvs)
    worst = max(r["max_rel_err"] for r in res.values())
    assert all(r["code_flips"] == 0 for r in res.values()) and worst <= tol["layer_rel_err"]
    im = integer.IntegerModel(qm, tmp_path)
    if meta["family"] == "yolov8":
        a, b = models.detect(qm, ims, 256), models.detect(im, ims, 256)
        for p, q in zip(a, b):
            k = min(len(p["scores"]), len(q["scores"]), 20)
            assert np.allclose(p["scores"][:k], q["scores"][:k], atol=0.02)
    else:
        a, b = models.segment(qm, x), models.segment(im, x)
        assert (a == b).float().mean() > 0.99
