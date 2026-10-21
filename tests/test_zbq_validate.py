"""ZeroBack-Q on validation streams, G7 and the eta = 0 check (plan 1.12), end to end on
synthetic SSDD and CloudSEN12."""
from __future__ import annotations

import copy
import json
import pickle
from pathlib import Path

import numpy as np
import pytest

from pilot import g1 as pg1
from pilot import run as prun
from quant.qmodel import QuantModel
from train import data as tdata
from train import run
from zbq import validate as V
from zbq.attach import attach

import fixtures
from test_train import det_cfg, prepare, seg_cfg

CFG = {**V.load_cfg(), "seeds": [0], "bits": [8], "granularity": ["per_tensor"], "batch": 4,
       "shuffle_seeds": [0], "zbq": {**V.load_cfg()["zbq"], "t0": 2, "p2_subsample": 256},
       "g7": {"level": 0.95, "n_boot": 200, "boot_seed": 0}}


def test_committed_config_uses_table3_starting_values_and_mse():
    cfg = V.load_cfg()
    z = V.zbq_config(cfg)
    assert (z.eta, z.lam, z.gamma_sat, z.p, z.t0, z.init) == (0.05, 0.3, 2.0, 0.999, 20, "rule")
    assert cfg["calibrator"] == "mse" and cfg["deciding_family"]["sar"] == "pooled"
    assert set(cfg["datasets"]) == {"hrsid", "ssdd", "sen1floods11", "cloudsen12"}


@pytest.fixture(scope="module")
def ssdd_g7(tmp_path_factory):
    tmp = tmp_path_factory.mktemp("g7_ssdd")
    fixtures.make_ssdd(tmp / "raw", n_train=48, n_test=20)
    data_cfg = prepare("ssdd", tmp / "raw", tmp / "data",
                       {"bins": {"clutter_bins": 2, "unsplit_groups": ["inshore"], "min_count": 2},
                        "val_stream": {"fraction": 0.4, "seed": 0}})
    run.fit("ssdd", det_cfg(tmp, seeds=(0,)), data_cfg, runs_dir=tmp / "runs", device="cpu")
    ids = V.run_seed("ssdd", 0, CFG, tmp / "runs", data_cfg=data_cfg)
    return tmp, data_cfg, ids


def _units(tmp, rid):
    return pickle.loads((tmp / "runs" / rid / "units.pkl").read_bytes())


def test_g7_reads_only_validation_tiles_and_resumes(ssdd_g7):
    tmp, data_cfg, ids = ssdd_g7
    recs = {json.loads((tmp / "runs" / i / "record.json").read_text())["id"]["condition"]: i
            for i in ids}
    assert set(recs) == {"static", "eta0", "zbq", "playback"}
    table = tdata.tile_table("ssdd", data_cfg)
    val = set(tdata.roles(table, "val_stream")["tile_id"])
    static = _units(tmp, recs["static"])
    assert static["tile_id"] and set(static["tile_id"]) <= val
    assert set(_units(tmp, recs["playback"])["tile_id"]) == val
    stamp = {i: (tmp / "runs" / i / "units.pkl").stat().st_mtime_ns for i in ids}
    assert V.run_seed("ssdd", 0, CFG, tmp / "runs", data_cfg=data_cfg) == ids
    assert stamp == {i: (tmp / "runs" / i / "units.pkl").stat().st_mtime_ns for i in ids}


def test_clean_tiles_are_bin0_of_the_family_with_a_worst_bin(ssdd_g7):
    tmp, data_cfg, _ = ssdd_g7
    val = tdata.roles(tdata.tile_table("ssdd", data_cfg), "val_stream").reset_index(drop=True)
    label, ids = V.clean_tiles(val, "ssdd", CFG)
    assert label == "all|offshore|0"      # inshore is one unsplit bin, so no pooled bins
    assert set(ids) == set(val.loc[val["bin_clutter"].astype(str) == label, "tile_id"])


def test_eta_zero_from_static_parameters_reproduces_static_ptq(ssdd_g7):
    tmp, _, ids = ssdd_g7
    u = _units(tmp, ids[1])
    assert u["equal"] is True and u["params_fixed"] is True
    static = _units(tmp, ids[0])
    assert u["tile_id"] == static["tile_id"]          # exactness is against one-tile static


def test_streams_are_orderings_of_the_clean_tiles_and_match_one_stream_runs(ssdd_g7):
    """The 5 streams run side by side give, per stream, exactly what one ZeroBack-Q run over
    that order alone gives (stream-parallel batching changes nothing)."""
    tmp, data_cfg, ids = ssdd_g7
    clean = set(_units(tmp, ids[0])["tile_id"])
    streams = _units(tmp, ids[2])["streams"]
    assert len(streams) == 1 + len(CFG["shuffle_seeds"])
    assert all(sorted(s["tile_id"]) == sorted(clean) for s in streams.values())
    assert len({tuple(s["tile_id"]) for s in streams.values()}) == len(streams)
    model, meta = run.checkpoint("ssdd", 0, tmp / "runs")
    table = tdata.tile_table("ssdd", data_cfg)
    calib_ids = json.loads((Path(data_cfg["out_dir"]) / "calib_ids.json").read_text())["ids"]
    calib = prun.Inputs("ssdd", table.set_index("tile_id").loc[calib_ids].reset_index(), meta,
                        data_cfg, "cpu", 4)
    qm = QuantModel(copy.deepcopy(model), bits=8, per_channel=False, example=next(iter(calib))[:1])
    qm.calibrate(calib, "mse")
    attach(qm, calib, V.zbq_config(CFG))
    name, s = list(streams.items())[-1]
    rows = table.set_index("tile_id").loc[s["tile_id"]].reset_index()
    one = prun.predict(qm, prun.Inputs("ssdd", rows, meta, data_cfg, "cpu", 4))
    for a, b in zip(one["preds"], s["preds"]):
        for k in a:
            np.testing.assert_allclose(a[k], b[k], rtol=1e-5, atol=1e-4)
    assert one["tile_id"] == s["tile_id"]


def test_g7_note_and_difference_match_direct_scores(ssdd_g7):
    tmp, _, ids = ssdd_g7
    res = V.analyse("ssdd", CFG, tmp / "runs", out_dir=tmp / "g7")
    (r,) = res["g7"]
    assert (r["bits"], r["granularity"], r["n_seeds"]) == ("int8", "per_tensor", 1)
    assert r["eta0_exact"] and r["lo"] <= r["hi"]
    assert r["no_worse"] == (r["hi"] >= 0)
    static = _units(tmp, ids[0])
    gts = pickle.loads((tmp / "runs" / "g7_gt" / "ssdd.pkl").read_bytes())
    pos = {t: i for i, t in enumerate(gts["tile_id"])}
    order = static["tile_id"]
    g = [gts["gts"][pos[t]] for t in order]
    st = pg1.DetScorer(static["preds"], g).score()["mAP50"]
    zs = [pg1.DetScorer(pg1._align(u, order)["preds"], g).score()["mAP50"]
          for u in _units(tmp, ids[2])["streams"].values()]
    assert r["diff"] == pytest.approx(np.mean(zs) - st)
    md = (tmp / "g7" / "g7.md").read_text()
    assert md.startswith("# G7 note: ssdd") and "eta = 0 exact" in md
    assert (tmp / "g7" / "playback_int8_per_tensor.png").exists()
    pb = _units(tmp, ids[3])
    assert all(len(v) == len(pb["tile_id"]) for v in pb["scale"].values())


def test_g7_on_cloudsen12(tmp_path, monkeypatch):
    from data.sources import cloudsen12
    monkeypatch.setattr(cloudsen12, "SIZE", 32)
    cloudsen12._mm_cache.clear()
    fixtures.make_cloudsen12(tmp_path / "raw", n=(20, 4, 12))
    data_cfg = prepare("cloudsen12", tmp_path / "raw", tmp_path / "data",
                       {"val_stream": {"fraction": 0.5, "seed": 0}})
    run.fit("cloudsen12", seg_cfg("cloudsen12"), data_cfg, runs_dir=tmp_path / "runs", device="cpu")
    cfg = {**CFG, "granularity": ["per_channel"]}
    ids = V.run_seed("cloudsen12", 0, cfg, tmp_path / "runs", data_cfg=data_cfg)
    eta0 = pickle.loads((tmp_path / "runs" / ids[1] / "units.pkl").read_bytes())
    assert eta0["equal"] and eta0["params_fixed"]
    res = V.analyse("cloudsen12", cfg, tmp_path / "runs", out_dir=tmp_path / "g7")
    assert res["g7"][0]["metric"] == "mIoU" and res["g7"][0]["eta0_exact"]
    cloudsen12._mm_cache.clear()
