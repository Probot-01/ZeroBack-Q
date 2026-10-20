"""Cross-component checks for the Phase 1 branches merged together: M1 data pipeline,
SpaceNet preparation (1.15), FP32 training (1.5) and the batched P^2 (G2).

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
