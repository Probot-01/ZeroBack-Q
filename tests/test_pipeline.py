"""End-to-end M1 pipeline on synthetic copies of CloudSEN12, SSDD and HRSID."""
from __future__ import annotations

import numpy as np
import pytest

from data import annotate, bins, calibration, g4, sensor_check, sources, splits
from data.sources import cloudsen12

import fixtures


def run(dataset, raw, cfg_extra=None):
    cfg = {"raw_dir": str(raw), "val_stream": {"fraction": 0.2, "seed": 0},
           "bins": {"aot_bins": 4, "sza_bins": 4, "clutter_bins": 3, "min_count": 3},
           "calib": {"max_size": 512}, **(cfg_extra or {})}
    src = sources.get(dataset)
    df, rep = annotate.build_annotations(dataset, cfg, progress=False)
    df, sp = splits.build_splits(dataset, src["kind"], df, cfg)
    ov = splits.overlap_report(dataset, df)
    df, b = bins.build_bins(dataset, src["kind"], df, cfg)
    cal = calibration.build_calibration(dataset, src["kind"], df, src["stratum"], cfg)
    return df, rep, sp, ov, b, cal


@pytest.fixture
def small_cloudsen12(tmp_path, monkeypatch):
    monkeypatch.setattr(cloudsen12, "SIZE", 32)
    cloudsen12._mm_cache.clear()
    fixtures.make_cloudsen12(tmp_path / "cs12")
    yield tmp_path / "cs12"
    cloudsen12._mm_cache.clear()


def test_cloudsen12(small_cloudsen12):
    df, rep, sp, ov, b, cal = run("cloudsen12", small_cloudsen12)
    assert rep["n_tiles"] == 72 and rep["per_split"] == {"train": 40, "test": 24, "val": 8}
    ok = df["aot_status"] == "ok"
    assert ok.sum() > 50 and df.loc[ok, "aot_mean"].between(0.05, 0.6).all()
    assert df["sza"].between(20, 70).all()
    # Validation stream comes from training only, whole ROIs.
    vs = df[df["val_stream"]]
    assert set(vs["split"]) == {"train"} and len(vs) > 0
    assert not set(vs["scene_unit"]) & set(df.loc[df["role"] == "train", "scene_unit"])
    aot = next(f for f in b["families"] if f["name"] == "aot")
    assert aot["n_bins"] == 4 and max(aot["test_counts"]) - min(aot["test_counts"]) <= 1
    # Calibration: training pool only, the lowest AOT within each cloud stratum.
    assert cal["status"] == "ok"
    ids = set(cal["ids"])
    assert ids <= set(df.loc[df["role"] == "train", "tile_id"])
    assert cal["size"] == min(512, (df["role"] == "train").sum() // 3)


def test_ssdd(tmp_path):
    fixtures.make_ssdd(tmp_path / "ssdd")
    df, rep, sp, ov, b, cal = run("ssdd", tmp_path / "ssdd",
                                  {"bins": {"clutter_bins": 3, "unsplit_groups": ["inshore"],
                                            "min_count": 3}})
    test = df[df["split"] == "test"]
    assert test["inshore"].notna().all()           # test inshore/offshore from folders
    assert df.loc[df["split"] == "train", "inshore"].isna().all()  # not recorded on train
    assert df["clutter_cv"].notna().mean() > 0.95
    names = {f["name"]: f for f in b["families"]}
    assert names["all|inshore"]["n_bins"] == 1     # SSDD inshore unsplit
    assert names["all|offshore"]["n_bins"] == 3
    assert "warning" in cal                        # unstratified on SSDD training
    sc = sensor_check.check("ssdd", df, tmp_path / "ssdd")
    assert sc["sensor_recorded_per_image"] == "no"
    rep4 = g4.report(df)
    assert "offshore" in rep4


def test_hrsid(tmp_path):
    fixtures.make_hrsid(tmp_path / "hrsid")
    df, rep, sp, ov, b, cal = run("hrsid", tmp_path / "hrsid")
    assert (df["split"] == "train").sum() == 60 and (df["split"] == "test").sum() == 40
    assert df.loc[df["split"] == "test", "inshore"].notna().all()
    assert df["scene_id"].str.match(r"P\d{4}").all()
    pair = ov["pairs"]["test|train"]["scene_id"]
    assert pair["shared"] > 0                      # synthetic scenes are shared on purpose
    # Clutter CV of gamma speckle falls with the number of looks.
    off = df[(df["inshore"] == False) & df["clutter_cv"].notna()]  # noqa: E712
    assert off["clutter_cv"].between(0.1, 1.5).all()
    assert cal["status"] == "ok"
