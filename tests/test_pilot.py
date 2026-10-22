"""Pilot P0 and G1 (plan 1.10) on tiny synthetic copies, CPU only.

Checks the bootstrap scorers against the metric code they stand in for, and the pilot runner
end to end against the pieces it reads: registered checkpoints, calib_ids.json, test bins.
"""
from __future__ import annotations

import copy
import json
import pickle
from pathlib import Path

import numpy as np
import pytest

from common.config import REPO_ROOT
from eval import detection
from pilot import g1, run as prun
from quant.qmodel import QuantModel
from train import data as tdata
from train import models, run

import fixtures
from test_train import det_cfg, prepare, seg_cfg

PILOT_CFG = {"datasets": ["ssdd"], "seeds": [0], "bits": [8, 4], "granularity": ["per_tensor"],
             "calibrators": ["mse"], "batch": 4, "metric": {"detect": "mAP50", "segment": "mIoU"},
             "bin_columns": {"sar": ["bin_clutter"], "optical": ["bin_aot", "bin_sza"]},
             "g1_column": {"sar": "bin_clutter", "optical": "bin_aot"},
             "g1": {"min_share": 0.3, "level": 0.95, "n_boot": 200, "boot_seed": 0,
                    "deciding_family": {"sar": "pooled", "optical": "all"}}}


def random_dets(rng, n_img=12):
    """Ground truth per image plus jittered true boxes and random false ones, random scores."""
    def boxes(n):
        xy = rng.uniform(0, 80, size=(n, 2))
        return np.c_[xy, xy + rng.uniform(5, 20, size=(n, 2))]
    preds, gts = [], []
    for _ in range(n_img):
        gb = boxes(int(rng.integers(0, 4)))
        p = np.r_[gb + rng.normal(0, 2, gb.shape), boxes(int(rng.integers(0, 5)))]
        preds.append({"boxes": p, "scores": rng.uniform(size=len(p)), "labels": np.zeros(len(p), int)})
        gts.append({"boxes": gb, "labels": np.zeros(len(gb), int)})
    return preds, gts


def test_detection_bootstrap_equals_map_of_the_resampled_images():
    rng = np.random.default_rng(0)
    preds, gts = random_dets(rng)
    sc = g1.DetScorer(preds, gts)
    assert sc.boot(np.ones((1, sc.n), int))[0] == pytest.approx(
        detection.evaluate(preds, gts, classes=[0])["mAP50"])
    for _ in range(20):
        draw = rng.integers(0, sc.n, sc.n)
        W = np.bincount(draw, minlength=sc.n)[None]
        ref = detection.evaluate([preds[i] for i in draw], [gts[i] for i in draw], classes=[0])
        assert sc.boot(W)[0] == pytest.approx(ref["mAP50"], abs=1e-12)


def test_segmentation_bootstrap_equals_miou_of_the_resampled_tiles():
    rng = np.random.default_rng(1)
    cm = rng.integers(0, 50, size=(10, 3, 3))
    sc = g1.SegScorer(cm)
    draw = rng.integers(0, 10, 10)
    W = np.bincount(draw, minlength=10)[None]
    assert sc.boot(W)[0] == pytest.approx(g1.SegScorer(cm[draw]).score()["mIoU"])


def test_family_and_bin_index_from_labels():
    assert g1.family_of("all|offshore|2") == ("all|offshore", 2)
    assert g1.family_of("3") == ("all", 3)


def test_deciding_family_is_pooled_for_sar_when_it_has_bins():
    fams = {"pooled": {0: "pooled|0", 2: "pooled|2"}, "all|inshore": {0: "a", 1: "b"},
            "all|offshore": {0: "c"}}
    assert prun.load_cfg()["g1"]["deciding_family"] == {"sar": "pooled", "optical": "all"}
    assert g1.deciding_family("pooled", fams) == "pooled"
    assert g1.deciding_family("all|offshore", fams) is None      # one bin: no worst vs clean
    assert g1.deciding_family("pooled", {"all|offshore": {0: "c", 2: "d"}}) is None
    assert g1.deciding_family(None, fams) is None


def test_pooled_bins_join_the_same_bin_of_every_full_family():
    hrsid = {"all|inshore|0": np.array([0, 1]), "all|inshore|2": np.array([4]),
             "all|inshore|1": np.array([2]), "all|offshore|0": np.array([5]),
             "all|offshore|1": np.array([6]), "all|offshore|2": np.array([3, 7])}
    pooled = g1.pooled_bins(hrsid)
    assert set(pooled) == {"pooled|0", "pooled|1", "pooled|2"}
    assert pooled["pooled|0"].tolist() == [0, 1, 5] and pooled["pooled|2"].tolist() == [3, 4, 7]
    ssdd = {"all|inshore|0": np.array([0]), **{f"all|offshore|{k}": np.array([k + 1]) for k in range(3)}}
    assert g1.pooled_bins(ssdd) == {}                     # unsplit inshore: nothing to pool
    assert g1.pooled_bins({"0": np.array([0]), "1": np.array([1])}) == {}


# ------------------------------------------------------------------- detection end to end
@pytest.fixture(scope="module")
def ssdd_pilot(tmp_path_factory):
    tmp = tmp_path_factory.mktemp("pilot_ssdd")
    fixtures.make_ssdd(tmp / "raw", n_train=40, n_test=30)
    data_cfg = prepare("ssdd", tmp / "raw", tmp / "data",
                       {"bins": {"clutter_bins": 3, "unsplit_groups": ["inshore"], "min_count": 3}})
    run.fit("ssdd", det_cfg(tmp, seeds=(0,)), data_cfg, runs_dir=tmp / "runs", device="cpu")
    ids = prun.run_seed("ssdd", 0, PILOT_CFG, tmp / "runs", data_cfg=data_cfg)
    return tmp, data_cfg, ids


def test_pilot_writes_one_record_per_condition_and_resumes(ssdd_pilot):
    tmp, data_cfg, ids = ssdd_pilot
    assert len(ids) == 1 + 2 * len(prun.conditions(PILOT_CFG)) == len(set(ids))
    recs = [json.loads((tmp / "runs" / i / "record.json").read_text()) for i in ids]
    assert all(r["status"] == "done" and r["id"]["experiment"] == "pilot" for r in recs)
    assert {r["id"]["condition"] for r in recs} == {"fp32", "static_mse", "oracle_mse"}
    assert {r["id"]["bits"] for r in recs} == {"fp32", "int8", "w8a4"}
    stamp = {i: (tmp / "runs" / i / "units.pkl").stat().st_mtime_ns for i in ids}
    assert prun.run_seed("ssdd", 0, PILOT_CFG, tmp / "runs", data_cfg=data_cfg) == ids
    assert stamp == {i: (tmp / "runs" / i / "units.pkl").stat().st_mtime_ns for i in ids}
    index = (tmp / "runs" / "index.csv").read_text()
    assert all(i in index for i in ids)


def test_pilot_static_and_oracle_match_a_direct_quantized_run(ssdd_pilot):
    """Static PTQ is calibrated on calib_ids.json; the oracle on each bin's own test tiles."""
    tmp, data_cfg, ids = ssdd_pilot
    model, meta = run.checkpoint("ssdd", 0, tmp / "runs")
    table = tdata.tile_table("ssdd", data_cfg)
    test = tdata.roles(table, "test")
    calib_ids = json.loads((Path(data_cfg["out_dir"]) / "calib_ids.json").read_text())["ids"]
    calib = prun.Inputs("ssdd", table.set_index("tile_id").loc[calib_ids].reset_index(), meta,
                        data_cfg, "cpu", 4)
    test_in = prun.Inputs("ssdd", test, meta, data_cfg, "cpu", 4)
    qm = QuantModel(copy.deepcopy(model), bits=4, per_channel=False, example=next(iter(calib))[:1])
    qm.calibrate(calib, "mse")
    direct = prun.predict(qm, test_in)
    load = lambda c: pickle.loads((tmp / "runs" / next(i for i in ids if f"__w8a4__per_tensor__{c}__" in i)
                                   / "units.pkl").read_bytes())
    saved = load("static_mse")
    assert saved["tile_id"] == direct["tile_id"]
    for a, b in zip(saved["preds"], direct["preds"]):
        assert np.array_equal(a["boxes"], b["boxes"]) and np.array_equal(a["scores"], b["scores"])
    oracle = load("oracle_mse")["bin_clutter"]
    label, ix = sorted(prun.bin_groups(test, "bin_clutter").items())[-1]
    qm.calibrate(prun.Inputs("ssdd", test.iloc[ix], meta, data_cfg, "cpu", 4), "mse")
    want = prun.predict(qm, test_in, ix)
    pos = {t: k for k, t in enumerate(oracle["tile_id"])}
    for t, p in zip(want["tile_id"], want["preds"]):
        assert np.array_equal(oracle["preds"][pos[t]]["scores"], p["scores"])
    assert sorted(oracle["tile_id"]) == sorted(t for ix in prun.bin_groups(test, "bin_clutter").values()
                                               for t in test.loc[ix, "tile_id"])
    # the bins the oracle was fitted on are the committed test bins
    assert set(prun.bin_groups(test, "bin_clutter")) == {"all|inshore|0", "all|offshore|0",
                                                         "all|offshore|1", "all|offshore|2"}


def test_g1_reads_the_pilot_records_and_judges_the_worst_bin(ssdd_pilot):
    tmp, data_cfg, ids = ssdd_pilot
    res = g1.analyse("ssdd", PILOT_CFG, tmp / "runs", data_cfg=data_cfg, out_dir=tmp / "g1")
    scores = res["scores"]
    fp32 = json.loads((tmp / "runs" / ids[0] / "record.json").read_text())
    assert set(scores["condition"]) == {"fp32", "int8|per_tensor|static_mse", "int8|per_tensor|oracle_mse",
                                        "w8a4|per_tensor|static_mse", "w8a4|per_tensor|oracle_mse"}
    # inshore is one unsplit bin on SSDD, so G1 is judged on the offshore family only
    assert {r["family"] for r in res["g1"]} == {"all|offshore"}
    assert {r["bits"] for r in res["g1"]} == {"int8", "w8a4"}
    for r in res["g1"]:
        assert (r["worst"], r["clean"]) == ("all|offshore|2", "all|offshore|0")
        assert r["gain_worst"]["lo"] <= r["gain_worst"]["point"] <= r["gain_worst"]["hi"] or \
            np.isnan(r["gain_worst"]["point"])
        assert r["go"] == all(r["checks"].values())
        assert r["primary"] == (r["granularity"] == "per_tensor" and r["calibrator"] == "mse")
    # the table's per-bin FP32 score is the metric code's score on that bin
    test = tdata.roles(tdata.tile_table("ssdd", data_cfg), "test")
    units = pickle.loads((tmp / "runs" / ids[0] / "units.pkl").read_bytes())
    gts = prun.ground_truth("ssdd", test)["gts"]
    ix = prun.bin_groups(test, "bin_clutter")["all|offshore|2"]
    want = detection.evaluate([units["preds"][i] for i in ix], [gts[i] for i in ix], classes=[0])
    got = scores[(scores.label == "all|offshore|2") & (scores.condition == "fp32")]["mAP50"].iloc[0]
    assert got == pytest.approx(want["mAP50"])
    assert (tmp / "g1" / "g1.md").read_text().startswith("# G1 note: ssdd")
    assert list((tmp / "g1").glob("severity_*.png"))
    assert fp32["id"]["bits"] == "fp32"


# ---------------------------------------------------------------- segmentation end to end
def test_pilot_and_g1_on_cloudsen12(tmp_path, monkeypatch):
    from data.sources import cloudsen12
    monkeypatch.setattr(cloudsen12, "SIZE", 32)
    cloudsen12._mm_cache.clear()
    fixtures.make_cloudsen12(tmp_path / "raw", n=(16, 6, 16))
    data_cfg = prepare("cloudsen12", tmp_path / "raw", tmp_path / "data")
    run.fit("cloudsen12", seg_cfg("cloudsen12"), data_cfg, runs_dir=tmp_path / "runs", device="cpu")
    cfg = {**PILOT_CFG, "bits": [8], "granularity": ["per_channel"], "calibrators": ["minmax"]}
    ids = prun.run_seed("cloudsen12", 0, cfg, tmp_path / "runs", data_cfg=data_cfg)
    oracle = pickle.loads((tmp_path / "runs" / ids[-1] / "units.pkl").read_bytes())
    assert set(oracle) == {"bin_aot", "bin_sza"}            # one oracle per bin column
    res = g1.analyse("cloudsen12", cfg, tmp_path / "runs", data_cfg=data_cfg, out_dir=tmp_path / "g1")
    assert {r["column"] for r in res["g1"]} == {"bin_aot"}
    assert set(res["table"]["column"]) == {"bin_aot", "bin_sza"}
    test = tdata.roles(tdata.tile_table("cloudsen12", data_cfg), "test")
    fp32 = pickle.loads((tmp_path / "runs" / ids[0] / "units.pkl").read_bytes())
    ix = sorted(prun.bin_groups(test, "bin_aot").items())[0][1]
    want = g1.SegScorer(fp32["cm"][ix]).score()["mIoU"]
    s = res["scores"]
    got = s[(s.column == "bin_aot") & (s.label == sorted(prun.bin_groups(test, "bin_aot"))[0])
            & (s.condition == "fp32")]["mIoU"].iloc[0]
    assert got == pytest.approx(want)
    cloudsen12._mm_cache.clear()


def test_kaggle_pilot_notebook_uses_its_own_bundle():
    """The pilot bundle sits in the same Kaggle Dataset as the training zbq-code.bundle, so the
    notebook must look for its own name and refuse code without src/pilot."""
    nb = json.loads((REPO_ROOT / "colab" / "kaggle_pilot.ipynb").read_text())
    code = "".join("".join(c["source"]) for c in nb["cells"] if c["cell_type"] == "code")
    assert "zbq-pilot.bundle" in code and "zbq-code.bundle" not in code
    assert all(f in code for f in ('"src/pilot"', "src/zbq/validate.py", "src/quant/agreement.py"))
    assert "zbq.g7cli run" in code and "pilot.cli run" in code and "quant.agreement" in code
