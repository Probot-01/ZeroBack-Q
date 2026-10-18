"""Evaluation harness (1.8): each metric against a hand-computed toy example; streams (2.1)."""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from eval import calibration as cal
from eval import detection as det
from eval import fidelity as fid
from eval import stats
from eval.segmentation import ConfusionMatrix
from streams import generate as gen


def test_box_iou():
    assert det.box_iou([[0, 0, 2, 2]], [[1, 1, 3, 3]])[0, 0] == pytest.approx(1 / 7)


def test_ap_toy():
    gt = [{"boxes": [[0, 0, 10, 10]], "labels": [0]}]
    good = [{"boxes": [[0, 0, 10, 10], [50, 50, 60, 60]], "scores": [0.9, 0.8], "labels": [0, 0]}]
    bad = [{"boxes": [[0, 0, 10, 10], [50, 50, 60, 60]], "scores": [0.8, 0.9], "labels": [0, 0]}]
    assert det.evaluate(good, gt)["mAP50"] == pytest.approx(1.0)
    assert det.evaluate(bad, gt)["mAP50"] == pytest.approx(0.5)
    shifted = [{"boxes": [[0, 0, 10, 12]], "scores": [0.9], "labels": [0]}]   # IoU = 0.833
    r = det.evaluate(shifted, gt)
    assert r["mAP50"] == 1.0 and r["mAP50_95"] == pytest.approx(7 / 10)       # 0.50..0.80 hit


def test_miou_toy():
    cm = ConfusionMatrix(2, ignore_index=-1)
    cm.update(np.array([0, 0, 1, 1, 1]), np.array([0, 1, 1, 1, -1]))
    r = cm.result()
    assert r["IoU_per_class"] == pytest.approx([1 / 2, 2 / 3]) and r["mIoU"] == pytest.approx(7 / 12)


def test_fidelity_toys():
    a = np.array([[1.0, 1.0]])
    assert fid.sqnr_db(a, np.array([[1.1, 0.9]]))[0] == pytest.approx(20.0)
    assert fid.rce(np.array([0.0]), np.array([2.0]), np.array([0.0]), np.array([4.0]))[0] == 0.5
    assert fid.clipping_mass(np.array([[-1, 0, 1, 2]]), [0], [1])[0] == 0.5
    assert fid.level_use(np.array([[0, 1, 1, 3]]), 2)[0] == 0.75
    assert fid.symmetric_kl(np.array([[0.0, 1, 2, 3]]), np.array([[0.0, 1, 2, 3]]))[0] == pytest.approx(0)
    assert fid.cosine(a, 2 * a)[0] == pytest.approx(1)
    assert fid.state_memory_bytes([10, 20]) == 16 * 30 * 4


def test_calibration_toys():
    ece, mce = cal.ece_mce([0.9, 0.9, 0.1, 0.1], [1, 0, 0, 0], n_bins=10)
    assert ece == pytest.approx(0.25) and mce == pytest.approx(0.4)
    assert cal.brier([0.9, 0.2], [1, 0]) == pytest.approx((0.01 + 0.04) / 2)
    assert cal.nll([np.e ** -1, np.e ** -1]) == pytest.approx(1)
    assert cal.d_ece([0.9, 0.9], [1, 0], np.array([[0.1, 0.1], [0.1, 0.1]])) == pytest.approx(0.4)


def test_temperature_fit_recovers_t():
    rng = np.random.default_rng(0)
    true = rng.normal(size=(5000, 3)) * 3
    labels = np.array([rng.choice(3, p=p) for p in cal.softmax(true)])
    assert cal.fit_temperature(true * 2, labels) == pytest.approx(2.0, rel=0.1)


def test_stats_toys():
    assert stats.recovery_ratio(0.8, 0.6, 1.0) == pytest.approx(50.0)
    assert stats.recovery_ratio(0.5, 0.6, 1.0) < 0
    h = stats.holm({"a": 0.01, "b": 0.04, "c": 0.03})
    assert h["a"]["p_holm"] == pytest.approx(0.03) and h["c"]["p_holm"] == pytest.approx(0.06)
    rng = np.random.default_rng(0)
    a = rng.normal(1, 1, 200)
    ci = stats.paired_bootstrap(a, np.zeros(200), n_boot=2000)
    assert ci["lo"] < 1 < ci["hi"] and ci["excludes_zero"]
    tl = stats.two_level_bootstrap([a[:60], a[60:130], a[130:]], n_boot=500)
    assert tl["lo"] < tl["mean"] < tl["hi"]
    assert [stats.drift_guard_floor(r, 0.05) for r in (1.25, 1.5, 2, 3)] == [5, 9, 15, 23]
    assert round(stats.predicted_t90_moments(0.1)) == 22 and round(stats.predicted_t90_moments(0.05)) == 45
    assert stats.t90(np.r_[np.zeros(10), np.linspace(0, 1, 10), np.ones(30)], 10) == 9
    assert stats.best_worst_gap({"b0": 0.8, "b1": 0.5})["gap"] == pytest.approx(0.3)


def toy_tiles(n=60):
    rng = np.random.default_rng(0)
    df = pd.DataFrame({"tile_id": [f"t{i:03d}" for i in range(n)],
                       "aot_mean": rng.uniform(0, 1, n),
                       "date": pd.date_range("2020-01-01", periods=n).astype(str),
                       "lon": rng.uniform(-10, 10, n), "cloud_fraction": rng.uniform(0, 1, n)})
    df["bin_aot"] = pd.qcut(df["aot_mean"], 4, labels=False)
    return df


def test_streams_reproducible_and_complete():
    df = toy_tiles()
    s1 = gen.per_bin_streams(df, "bin_aot", "aot_mean", "optical")
    s2 = gen.per_bin_streams(df, "bin_aot", "aot_mean", "optical")
    assert [s["tile_ids"] for s in s1] == [s["tile_ids"] for s in s2]
    assert len(s1) == 4 * 6                               # orbit + 4 shuffles + stress per bin
    stress = next(s for s in s1 if s["name"] == "bin0_stress")
    vals = df.set_index("tile_id").loc[stress["tile_ids"], "aot_mean"].to_numpy()
    peak = int(np.argmax(vals))
    assert np.all(np.diff(vals[:peak + 1]) >= 0) and np.all(np.diff(vals[peak:]) <= 0)
    step = gen.step_stream(df, "bin_aot", 0, 3, seed=1)
    assert set(step["bins"][:step["switch_at"]]) == {0} and set(step["bins"][step["switch_at"]:]) == {3}
    burst = gen.burst_stream(df, "bin_aot", 1, gen.pool_cloud_edge(df), "cloud_edge", 0,
                             burst_len=2, every=5)
    assert burst["bursts"] and len(burst["tile_ids"]) > 15
