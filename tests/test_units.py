"""Unit tests: shift statistics, bins, calibration draw, manifest, run records, resume."""
from __future__ import annotations

import json
import subprocess
import sys
import textwrap
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from common.runrecord import RunRecord, RunWriter, validate
from data import annotate, bins, calibration, manifest
from data.shift import aot_over_clear, box_mask, clutter_cv, flag_aot_fallback, sea_mask_inshore

SRC = Path(__file__).resolve().parents[1] / "src"


# ------------------------------------------------------------------------------- shift
def test_aot_over_clear_uses_clear_pixels_only():
    aot = np.full((50, 50), 0.4)
    aot[:25] = 0.1
    clear = np.zeros((50, 50), bool)
    clear[:25] = True
    r = aot_over_clear(aot, clear)
    assert r["aot_status"] == "ok" and r["aot_mean"] == pytest.approx(0.1)
    assert aot_over_clear(aot, np.zeros_like(clear))["aot_status"] == "unknown"


def test_fallback_flags_flat_repeated_values_only():
    rng = np.random.default_rng(0)
    means = np.r_[np.full(10, 0.2), rng.uniform(0.05, 0.6, 90)]
    stds = np.r_[np.zeros(10), rng.uniform(0.01, 0.05, 90)]
    flag, rep = flag_aot_fallback(means, stds)
    assert flag[:10].all() and not flag[10:].any()
    assert 0.2 in rep["repeated_values"]


@pytest.mark.parametrize("looks", [1, 4, 16])
def test_clutter_cv_matches_speckle_theory(looks):
    rng = np.random.default_rng(1)
    img = rng.gamma(looks, 50 / looks, size=(300, 300))
    boxes = np.array([[100, 100, 120, 130]])
    img[100:130, 100:120] = 1000  # a bright ship that must be masked
    r = clutter_cv(img, boxes, inshore=False)
    assert r["clutter_cv"] == pytest.approx(1 / np.sqrt(looks), rel=0.05)


def test_box_mask_margin_and_bounds():
    m = box_mask((20, 20), np.array([[0, 0, 5, 5], [18, 18, 25, 25]]), margin=2)
    assert m[:7, :7].all() and m[16:, 16:].all() and not m[10, 10]


def test_inshore_sea_mask_finds_dark_sea():
    rng = np.random.default_rng(2)
    img = rng.gamma(4, 20 / 4, size=(200, 200))
    img[:, :80] = rng.gamma(2, 150 / 2, size=(200, 80))  # bright land
    sea = sea_mask_inshore(img)
    assert sea[:, 100:].mean() > 0.95 and sea[:, :70].mean() < 0.05


# -------------------------------------------------------------------------------- bins
def test_equal_count_bins_and_merge():
    v = np.arange(100, dtype=float)
    e = bins.equal_count_edges(v, 4)
    counts = np.bincount(bins.assign(v, e))
    assert counts.tolist() == [25, 25, 25, 25]
    assert bins.assign(np.array([np.nan, -5, 500]), e).tolist() == [-1, 0, 3]
    skew = np.r_[np.zeros(3), np.arange(1, 98)]
    e2, merged = bins.merge_thin(np.array([0, 0.5, 50, 75, 97]), skew, min_count=10)
    assert merged and len(e2) == 4


# ------------------------------------------------------------------------- calibration
def test_calibration_stratified_lowest_shift():
    n = 300
    rng = np.random.default_rng(3)
    df = pd.DataFrame({"tile_id": [f"t{i:03d}" for i in range(n)],
                       "split_role": "train", "role": "train",
                       "aot_status": "ok", "aot_mean": rng.uniform(0, 1, n),
                       "cloud_fraction": np.r_[np.zeros(150), rng.uniform(0.1, 1, 150)]})
    df.loc[:9, "role"] = "val_stream"
    cal = calibration.build_calibration("x", "optical", df, "cloud_fraction",
                                        {"calib": {"max_size": 512}})
    assert cal["size"] == (n - 10) // 3
    sel = df[df["tile_id"].isin(cal["ids"])]
    assert not sel["role"].eq("val_stream").any()
    # Within each stratum, chosen tiles have lower AOT than every unchosen tile.
    st = calibration.strata(df, "optical", "cloud_fraction")
    pool = df["role"] == "train"
    for s in st.unique():
        m = (st == s) & pool
        chosen = df[m & df["tile_id"].isin(cal["ids"])]["aot_mean"]
        rest = df[m & ~df["tile_id"].isin(cal["ids"])]["aot_mean"]
        if len(chosen) and len(rest):
            assert chosen.max() <= rest.min()
    assert cal["size_check"]["128"]["composition"]["n"] == 128
    assert cal["size_check"]["512"] == "not available (pool too small)"


# ---------------------------------------------------------------------------- manifest
def test_manifest_hash_and_verify(tmp_path):
    (tmp_path / "a.bin").write_bytes(b"abc")
    (tmp_path / "sub").mkdir()
    (tmp_path / "sub" / "b.bin").write_bytes(b"xyz")
    m = manifest.build("toy", tmp_path)
    assert len(m) == 2 and m["sha256"].str.len().eq(64).all()
    path = tmp_path / "manifest.csv"
    manifest.merge_into(path, m)
    assert manifest.verify(path, tmp_path, "toy") == []
    v = manifest.version(m)
    (tmp_path / "a.bin").write_bytes(b"abd")
    assert manifest.verify(path, tmp_path, "toy") == ["a.bin"]
    assert manifest.version(manifest.build("toy", tmp_path)) != v


# -------------------------------------------------------------------------- run record
def test_run_record_roundtrip(tmp_path):
    rid = {"experiment": "e", "dataset": "d", "model": "m", "bits": 8, "granularity": "pt",
           "condition": "static", "order_seed": 0, "train_seed": 1}
    w = RunWriter(RunRecord(id=rid, config={"a": 1}), runs_dir=tmp_path)
    w.finish(acc=0.5)
    d = json.loads((w.dir / "record.json").read_text())
    validate(d)
    assert d["metrics"]["acc"] == 0.5 and d["run_id"] == "e__d__m__8__pt__static__0__1"
    assert (tmp_path / "index.csv").read_text().count("\n") == 2


# ------------------------------------------------------------------------------ resume
DUMMY = textwrap.dedent("""
    import sys, numpy as np
    sys.path.insert(0, {src!r})
    from common.snapshot import run_stream

    class EMA:  # a stateful per-tile update, like a running scale estimate
        def __init__(self): self.s = 1.0
        def step(self, x):
            self.s = 0.9 * self.s + 0.1 * float(np.abs(x).max())
            return {{"scale": round(self.s, 12), "q": int(np.round(x / self.s * 127).sum())}}
        def get_state(self): return self.s
        def set_state(self, s): self.s = s

    tiles = [np.random.default_rng(i).normal(0, 1 + i / 50, 64) for i in range(200)]
    kill_at = int(sys.argv[2])
    def on_tile(i):
        if i == kill_at:
            import os; os._exit(9)   # hard kill, no cleanup
    run_stream(tiles, EMA(), sys.argv[1], every=25, on_tile=on_tile)
""")


def test_killed_stream_resumes_to_identical_output(tmp_path):
    script = tmp_path / "dummy.py"
    script.write_text(DUMMY.format(src=str(SRC)))
    ref, res = tmp_path / "ref", tmp_path / "res"
    subprocess.run([sys.executable, script, ref, "-1"], check=True)
    killed = subprocess.run([sys.executable, script, res, "112"])
    assert killed.returncode == 9 and not (res / "DONE").exists()
    subprocess.run([sys.executable, script, res, "-1"], check=True)
    assert (res / "outputs.jsonl").read_bytes() == (ref / "outputs.jsonl").read_bytes()
    assert len((ref / "outputs.jsonl").read_text().splitlines()) == 200


def test_earthsearch_item_choice():
    from data.earthsearch import choose_item

    def item(i, baseline, cover, geom_box):
        return {"id": i, "assets": {}, "geometry": {"type": "Polygon", "coordinates": [[
            (geom_box[0], geom_box[1]), (geom_box[2], geom_box[1]), (geom_box[2], geom_box[3]),
            (geom_box[0], geom_box[3]), (geom_box[0], geom_box[1])]]},
            "properties": {"s2:processing_baseline": baseline, "eo:cloud_cover": cover}}
    chip = [0.1, 0.1, 0.2, 0.2]
    items = [item("old", "04.00", 0, [0, 0, 1, 1]),          # pre-Collection-1: dropped
             item("partial", "05.10", 0, [0.15, 0, 1, 1]),    # does not cover the chip
             item("full_low", "05.00", 5, [0, 0, 1, 1]),
             item("full_high", "05.10", 50, [0, 0, 1, 1])]
    best = choose_item(items, chip)
    assert best["id"] == "full_high" and best["_covers_chip"]
    assert choose_item(items[:1], chip) is None


def test_ssdd_train_inshore_flags_read(tmp_path):
    from fixtures import make_ssdd
    from data.sources.sar import index_ssdd
    make_ssdd(tmp_path)
    idx = index_ssdd({"raw_dir": str(tmp_path)})
    assert idx["inshore"].notna().all()
    assert set(idx.loc[idx.split == "train", "inshore"]) == {True, False}


def test_aot_below_min_valid_is_flagged_and_kept_out_of_bins():
    df = pd.DataFrame({"aot_mean": [0.005, 0.2, 0.3, 0.008], "aot_status": ["ok", "ok", "fallback", "ok"],
                       "split": ["test", "test", "test", "train"]})
    rep = annotate.flag_aot_low(df, {"aot_min_valid": 0.01})
    assert list(df["aot_status"]) == ["suspect_low", "ok", "fallback", "suspect_low"]
    assert rep["n_flagged"] == 2 and rep["per_split"] == {"test": 1, "train": 1}
    assert annotate.flag_aot_low(df.copy(), {})["n_flagged"] == 0   # no threshold: no change


def test_manifest_uses_forward_slashes_and_skips_caches(tmp_path):
    (tmp_path / "a" / "b").mkdir(parents=True)
    (tmp_path / "a" / "b" / "x.tif").write_bytes(b"1")
    (tmp_path / ".cache" / "huggingface").mkdir(parents=True)
    (tmp_path / ".cache" / "huggingface" / "CACHEDIR.TAG").write_bytes(b"2")
    (tmp_path / "download_sn2_PS-RGB.log").write_bytes(b"3")
    df = manifest.build("cloudsen12", tmp_path)
    assert list(df["relpath"]) == ["a/b/x.tif"]


def test_manifest_writes_lf_and_version_ignores_platform(tmp_path, monkeypatch):
    import os
    import pandas as pd
    from data import manifest
    df = pd.DataFrame([{"dataset": "x", "relpath": "a.tif", "sha256": "0"}])
    v = manifest.version(df)
    monkeypatch.setattr(os, "linesep", "\r\n")
    assert manifest.version(df) == v
    p = tmp_path / "manifest.csv"
    manifest.merge_into(p, df)
    assert b"\r" not in p.read_bytes()


def test_committed_manifest_has_lf_line_endings():
    from pathlib import Path
    assert b"\r" not in (Path(__file__).resolve().parents[1] / "data" / "manifest.csv").read_bytes()


def test_committed_manifest_has_no_log_files():
    from pathlib import Path
    m = pd.read_csv(Path(__file__).resolve().parents[1] / "data" / "manifest.csv", dtype=str)
    assert not m["relpath"].str.endswith(".log").any()
