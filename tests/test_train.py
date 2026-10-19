"""FP32 training (plan 1.5) on tiny synthetic copies, CPU only, no pretrained downloads.

Checks the training code against the pieces around it: the M1 outputs it reads (splits.json,
norm.json, tiles.parquet bins), the metric code it scores with, and the quantization library
that will consume its checkpoints.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import torch
import yaml

from data import annotate, bins, calibration, normalise, sources, splits
from data.cli import _save_tiles
from data.sources import cloudsen12
from train import data as tdata
from train import det, models, run

import fixtures


def prepare(dataset: str, raw: Path, out: Path, extra: dict | None = None) -> dict:
    """The M1 steps (as `data.cli` runs them) that write splits.json, tiles.parquet (with
    bins), calib_ids.json and norm.json."""
    cfg = {"raw_dir": str(raw), "out_dir": str(out), "val_stream": {"fraction": 0.2, "seed": 0},
           "bins": {"aot_bins": 4, "sza_bins": 4, "clutter_bins": 3, "min_count": 3},
           "calib": {"max_size": 512}, **(extra or {})}
    src = sources.get(dataset)
    df, _ = annotate.build_annotations(dataset, cfg, progress=False)
    df, sp = splits.build_splits(dataset, src["kind"], df, cfg)
    splits.save(sp, splits.overlap_report(dataset, df), out)
    if src["kind"] == "optical":
        annotate.flag_aot_low(df, cfg)
    df, _ = bins.build_bins(dataset, src["kind"], df, cfg)
    calibration.save(calibration.build_calibration(dataset, src["kind"], df, src["stratum"],
                                                   cfg), out)
    _save_tiles(df, cfg)

    def read(r):
        x = src["read_image"](r, cfg)
        return x[None] if x.ndim == 2 else x

    normalise.save(normalise.compute(df[df["role"] == "train"].to_dict("records"), read), out)
    return cfg


def det_cfg(tmp: Path, seeds=(0, 1)) -> dict:
    return {"dataset": "ssdd", "task": "detect", "seeds": list(seeds), "val_role": "val_stream",
            "model": {"arch": "yolov8n", "backup": "yolov8s", "pretrained": False},
            "recipe": {"epochs": 1, "imgsz": 64, "batch": 8, "workers": 0, "plots": False,
                       "amp": False, "val": True},
            "yolo_dir": str(tmp / "yolo"),
            "adequacy": {"metric": "mAP50", "floor": 0.0, "max_seed_spread": 1.0}}


def seg_cfg(dataset: str, seeds=(0,), extra_roles=()) -> dict:
    return {"dataset": dataset, "task": "segment", "seeds": list(seeds),
            "val_role": "official_val", "extra_eval_roles": list(extra_roles),
            "model": {"arch": "unet_resnet18", "backup": "unet_resnet34", "pretrained": False},
            "recipe": {"epochs": 2, "batch": 4, "lr": 1e-3, "dice_weight": 1.0, "workers": 0},
            "adequacy": {"metric": "mIoU", "floor": 0.0, "max_seed_spread": 1.0}}


# ------------------------------------------------------------------------- unit checks
def test_adequacy_criterion():
    cfg = {"seeds": [0, 1, 2], "val_role": "val_stream", "model": {"backup": "yolov8s"},
           "adequacy": {"metric": "mAP50", "floor": 0.8, "max_seed_spread": 0.03}}
    assert run.adequacy(cfg, {0: 0.85, 1: 0.86, 2: 0.84})["passed"]
    low = run.adequacy(cfg, {0: 0.85, 1: 0.79, 2: 0.84})
    assert not low["passed"] and low["seeds_below_floor"] == [1] and "yolov8s" in low["action"]
    assert not run.adequacy(cfg, {0: 0.95, 1: 0.85, 2: 0.9})["passed"]   # seeds disagree
    assert not run.adequacy(cfg, {0: 0.85, 1: 0.86})["passed"]           # a seed is missing
    assert not run.adequacy(cfg, {0: float("nan"), 1: 0.9, 2: 0.9})["passed"]


def test_geometric_augmentation_keeps_pixel_values():
    rng = np.random.default_rng(0)
    x = rng.normal(size=(13, 8, 8)).astype(np.float32)
    y = rng.integers(-1, 2, size=(8, 8))
    for s in range(20):
        xa, ya = tdata.geometric_augment(x, y, np.random.default_rng(s))
        assert np.array_equal(np.sort(xa.ravel()), np.sort(x.ravel()))   # P12: no photometric
        assert np.array_equal(np.sort(ya.ravel()), np.sort(y.ravel()))
        # image and label move together
        flat = lambda a: a.reshape(a.shape[0], -1) if a.ndim == 3 else a.reshape(1, -1)
        assert {tuple(c) for c in np.c_[flat(xa).T[:, :1], flat(ya).T]} == \
               {tuple(c) for c in np.c_[flat(x).T[:, :1], flat(y).T]}


def test_yolo_labels_round_trip():
    txt = tdata.yolo_labels([[10, 20, 30, 60], [0, 0, 0, 5]], w=100, h=200)
    rows = [list(map(float, l.split())) for l in txt.strip().splitlines()]
    assert len(rows) == 1                                   # degenerate box dropped
    c, cx, cy, w, h = rows[0]
    assert c == 0 and (cx * 100 - w * 50, cy * 200 - h * 100) == pytest.approx((10, 20))


def test_unet_first_conv_takes_13_bands_and_quant_library_sees_it():
    from quant.qmodel import QuantModel
    m = models.build_unet("resnet18", 13, 4, pretrained=False)
    assert m.encoder.conv1.in_channels == 13
    qm = QuantModel(m, bits=4, per_channel=True, example=torch.randn(1, 13, 32, 32))
    assert "model.encoder.conv1" in qm.high_precision or "encoder.conv1" in qm.high_precision


# ------------------------------------------------------------------- detection end to end
@pytest.fixture(scope="module")
def ssdd_run(tmp_path_factory):
    tmp = tmp_path_factory.mktemp("ssdd")
    fixtures.make_ssdd(tmp / "raw", n_train=40, n_test=24)
    data_cfg = prepare("ssdd", tmp / "raw", tmp / "data",
                       {"bins": {"clutter_bins": 3, "unsplit_groups": ["inshore"],
                                 "min_count": 3}})
    cfg = det_cfg(tmp)
    entry = run.fit("ssdd", cfg, data_cfg, runs_dir=tmp / "runs", device="cpu")
    return tmp, cfg, data_cfg, entry


def test_yolo_fit_registry_and_checkpoints(ssdd_run):
    tmp, cfg, data_cfg, entry = ssdd_run
    assert entry["model"] == "yolov8n" and not entry["switched_to_backup"]
    assert set(entry["checkpoints"]) == {"0", "1"}
    reg = json.loads((tmp / "runs" / run.REGISTRY).read_text())["ssdd"]
    assert reg == json.loads(json.dumps(entry, default=float))
    for seed, ck in entry["checkpoints"].items():
        rec = json.loads((tmp / "runs" / ck["run_id"] / "record.json").read_text())
        assert rec["status"] == "done" and rec["id"]["train_seed"] == int(seed)
        assert rec["id"]["model"] == "yolov8n" and rec["id"]["bits"] == "fp32"
        assert rec["artifacts"]["model_sha256"] == ck["sha256"] == \
            models.sha256(tmp / "runs" / ck["run_id"] / "model.pt")
        model, meta = run.checkpoint("ssdd", int(seed), tmp / "runs")
        assert meta["family"] == "yolov8" and meta["preprocess"]["imgsz"] == 64
        assert all(p.dtype == torch.float32 for p in model.parameters())
    a = entry["adequacy"]
    assert a["split"] == "val_stream" and set(a["per_seed"]) == {0, 1}


def test_yolo_cls_width_rebuild_matches_a_coco_width_head():
    """A head with the COCO class-branch width (80) and 1 class, as Ultralytics 8.4 leaves it
    after fine-tuning from yolov8n.pt, rebuilds exactly from its state_dict."""
    wide = models.build_yolo("yolov8n.yaml", nc=1, cls_width=80)
    assert wide.model[-1].cv3[0][-1].in_channels == 80
    assert wide.model[-1].cv3[0][-1].out_channels == 1
    sd = wide.state_dict()
    assert models.yolo_cls_width(sd) == 80
    rebuilt = models.build_yolo("yolov8n.yaml", 1, models.yolo_cls_width(sd))
    rebuilt.load_state_dict(sd)                              # strict: every shape matches
    plain = models.build_yolo("yolov8n.yaml", nc=1)
    assert models.yolo_cls_width(plain.state_dict()) == 64   # yaml-built width unchanged


def test_yolo_fit_from_coco_style_weights_freezes_and_reloads(tmp_path, monkeypatch):
    """Colab failure 2026-10-20: training from COCO weights kept an 80-wide class branch and
    load_frozen rebuilt a 64-wide one. A fake 80-class yolov8n.pt (no download) reproduces it."""
    from ultralytics.nn.tasks import DetectionModel
    fake = tmp_path / "yolov8n.pt"
    torch.save({"model": DetectionModel("yolov8n.yaml", nc=80, verbose=False).half(),
                "train_args": {}}, fake)
    monkeypatch.setitem(models.ARCHS, "yolov8n", {**models.ARCHS["yolov8n"], "weights": str(fake)})
    fixtures.make_ssdd(tmp_path / "raw", n_train=24, n_test=12)
    data_cfg = prepare("ssdd", tmp_path / "raw", tmp_path / "data",
                       {"bins": {"clutter_bins": 3, "unsplit_groups": ["inshore"],
                                 "min_count": 2}})
    cfg = det_cfg(tmp_path, seeds=(0,))
    cfg["model"]["pretrained"] = True
    entry = run.fit("ssdd", cfg, data_cfg, runs_dir=tmp_path / "runs", device="cpu")
    model, _ = run.checkpoint("ssdd", 0, tmp_path / "runs")
    assert model.model[-1].cv3[0][-1].in_channels == 80
    best = tmp_path / "runs" / entry["checkpoints"]["0"]["run_id"] / "ultralytics" / "weights" / "best.pt"
    ref = models.yolo_from_ultralytics(best)
    x = torch.rand(1, 3, 64, 64)
    a, b = ref(x), model(x)
    a, b = (a[0], b[0]) if isinstance(a, (tuple, list)) else (a, b)
    assert torch.equal(a, b)


def test_yolo_no_photometric_augmentation(ssdd_run):
    tmp, _, _, entry = ssdd_run
    args = yaml.safe_load((tmp / "runs" / entry["checkpoints"]["0"]["run_id"] / "ultralytics"
                           / "args.yaml").read_text())
    assert args["hsv_h"] == args["hsv_s"] == args["hsv_v"] == 0
    assert args["seed"] == 0 and args["deterministic"] is True


def test_yolo_export_keeps_test_out_of_training(ssdd_run):
    tmp, _, data_cfg, _ = ssdd_run
    sp = json.loads((Path(data_cfg["out_dir"]) / "splits.json").read_text())
    exported = {p.stem: p.parent.name for p in (tmp / "yolo" / "images").rglob("*.jpg")}
    assert set(exported) & set(sp["roles"]["test"]) == set()
    assert {t for t, s in exported.items() if s == "train"} == set(sp["roles"]["train"])
    assert {t for t, s in exported.items() if s == "val"} == set(sp["roles"]["val_stream"])


def test_yolo_metrics_per_bin_match_tiles_parquet(ssdd_run):
    tmp, _, data_cfg, entry = ssdd_run
    m = json.loads((tmp / "runs" / entry["checkpoints"]["0"]["run_id"] / "metrics.json")
                   .read_text())
    assert set(m) == {"val_stream", "test"}
    tiles = pd.read_parquet(Path(data_cfg["out_dir"]) / "tiles.parquet")
    test = tiles[tiles["role"] == "test"]
    expect = test["bin_clutter"][test["bin_clutter"] != "none"].value_counts().to_dict()
    got = {k: v["n_tiles"] for k, v in m["test"]["bins"]["bin_clutter"].items()}
    assert got == expect
    assert m["test"]["n_tiles"] == len(test)
    assert 0.0 <= m["test"]["all"]["mAP50"] <= 1.0


def test_yolo_checkpoint_feeds_quant_library_and_detect(ssdd_run):
    from quant.qmodel import QuantModel
    tmp, _, _, _ = ssdd_run
    model, meta = run.checkpoint("ssdd", 0, tmp / "runs")
    img = np.full((50, 70, 3), 60, np.uint8)
    ref = models.detect(model, [img], meta["preprocess"]["imgsz"])
    qm = QuantModel(model, bits=4, per_channel=True, example=torch.randn(1, 3, 64, 64))
    assert qm.high_precision == {"model.0.conv"} | {f"model.22.cv{b}.{i}.2"
                                                    for b in (2, 3) for i in range(3)}
    out = models.detect(qm, [img], meta["preprocess"]["imgsz"])     # fp mode: same model
    assert out[0]["boxes"].shape[1] == 4 and len(out[0]["scores"]) == len(ref[0]["scores"])
    if len(out[0]["boxes"]):
        assert out[0]["boxes"][:, [0, 2]].max() <= 70 and out[0]["boxes"][:, [1, 3]].max() <= 50


def test_rerun_skips_and_tampered_checkpoint_is_refused(ssdd_run):
    tmp, cfg, data_cfg, entry = ssdd_run
    again = run.fit("ssdd", cfg, data_cfg, runs_dir=tmp / "runs", device="cpu")
    assert again["checkpoints"] == entry["checkpoints"]
    p = tmp / "runs" / entry["checkpoints"]["1"]["run_id"] / "model.pt"
    blob = p.read_bytes()
    try:
        p.write_bytes(blob + b"x")
        with pytest.raises(ValueError, match="sha256"):
            run.checkpoint("ssdd", 1, tmp / "runs")
    finally:
        p.write_bytes(blob)


def test_backup_switch_is_recorded(ssdd_run, monkeypatch):
    tmp, cfg, data_cfg, _ = ssdd_run
    cfg = {**cfg, "adequacy": {**cfg["adequacy"], "floor": 1.01}}       # main model fails
    failed = run.register("ssdd", cfg, False, tmp / "runs")
    assert not failed["adequacy"]["passed"]
    # Stand in for a real backup run: reuse the trained seeds under the backup's run IDs.
    monkeypatch.setattr(run, "arch_key", lambda c, backup: "yolov8n")
    entry = run.register("ssdd", {**cfg, "adequacy": det_cfg(tmp)["adequacy"]}, True,
                         tmp / "runs")
    assert entry["switched_to_backup"] and entry["switch_reason"]["passed"] is False


# ---------------------------------------------------------------- segmentation end to end
@pytest.fixture
def small_cloudsen12(tmp_path, monkeypatch):
    monkeypatch.setattr(cloudsen12, "SIZE", 32)
    cloudsen12._mm_cache.clear()
    fixtures.make_cloudsen12(tmp_path / "raw", n=(16, 6, 8))
    yield tmp_path
    cloudsen12._mm_cache.clear()


def test_unet_cloudsen12_fit_and_interfaces(small_cloudsen12):
    tmp = small_cloudsen12
    data_cfg = prepare("cloudsen12", tmp / "raw", tmp / "data")
    cfg = seg_cfg("cloudsen12")
    entry = run.fit("cloudsen12", cfg, data_cfg, runs_dir=tmp / "runs", device="cpu")
    ck = entry["checkpoints"]["0"]
    rd = tmp / "runs" / ck["run_id"]
    model, meta = run.checkpoint("cloudsen12", 0, tmp / "runs")
    norm = json.loads((tmp / "data" / "norm.json").read_text())
    # The checkpoint carries exactly the training-pool constants from norm.json (P10).
    assert meta["preprocess"]["mean"] == norm["mean"] and len(norm["mean"]) == 13
    assert meta["arch"] == {"encoder": "resnet18", "in_channels": 13, "classes": 4}
    hist = json.loads((rd / "history.json").read_text())
    assert [h["epoch"] for h in hist] == [0, 1]
    m = json.loads((rd / "metrics.json").read_text())
    assert set(m) == {"official_val", "test"}
    assert set(m["test"]["bins"]) == {"bin_aot", "bin_sza"}
    tiles = pd.read_parquet(tmp / "data" / "tiles.parquet")
    t = tiles[tiles["role"] == "test"]
    assert {k: v["n_tiles"] for k, v in m["test"]["bins"]["bin_sza"].items()} == \
        t["bin_sza"].astype(str).value_counts().to_dict()
    assert set(m["test"]["per_tile_mIoU"]) == set(t["tile_id"])
    # Validation never includes training-pool or validation-stream tiles.
    sp = json.loads((tmp / "data" / "splits.json").read_text())
    assert m["official_val"]["n_tiles"] == len(sp["roles"]["official_val"])
    # Resume: an interrupted run (last.pt after epoch 0) finishes to the same history length.
    rec = json.loads((rd / "record.json").read_text())
    rec["status"] = "running"
    (rd / "record.json").write_text(json.dumps(rec))
    last = torch.load(rd / "last.pt", weights_only=False)
    last["epoch"], last["history"] = 0, last["history"][:1]
    torch.save(last, rd / "last.pt")
    again = run.fit("cloudsen12", cfg, data_cfg, runs_dir=tmp / "runs", device="cpu")
    assert len(json.loads((rd / "history.json").read_text())) == 2
    assert again["checkpoints"]["0"]["sha256"]


def make_sen1floods11(root: Path, seed: int = 0) -> None:
    """Tiny Sen1Floods11 layout: 13-band S2Hand tifs, LabelHand with -1/0/1, split csvs."""
    import rasterio
    from rasterio.transform import from_origin
    rng = np.random.default_rng(seed)
    for d in ("S2Hand", "LabelHand", "splits/flood_handlabeled"):
        (root / d).mkdir(parents=True, exist_ok=True)
    events = {"train": ["Ghana", "USA"], "valid": ["Ghana", "USA"], "test": ["Ghana", "USA"],
              "bolivia": ["Bolivia"]}
    feats = []
    k = 0
    for split, evs in events.items():
        lines = []
        for i in range(8 if split == "train" else 4):
            k += 1
            ev = evs[i % len(evs)]
            tid = f"{ev}_{k:06d}"
            tr = from_origin(k * 0.01, 0.0, 1e-4, 1e-4)
            x = rng.integers(200, 3000, size=(13, 32, 32)).astype(np.float32)
            y = np.zeros((32, 32), np.int16)
            y[:, : rng.integers(4, 28)] = 1
            y[0, 0] = -1
            x[:, y == 1] *= 0.3
            for path, arr, dt in ((root / "S2Hand" / f"{tid}_S2Hand.tif", x, "float32"),
                                  (root / "LabelHand" / f"{tid}_LabelHand.tif", y[None], "int16")):
                with rasterio.open(path, "w", driver="GTiff", height=32, width=32,
                                   count=arr.shape[0], dtype=dt, crs="EPSG:4326",
                                   transform=tr) as w:
                    w.write(arr)
            lines.append(f"{tid}_S1Hand.tif,{tid}_LabelHand.tif")
        (root / "splits/flood_handlabeled" / tdata_split_file(split)).write_text("\n".join(lines))
    for ev in ("Ghana", "USA", "Bolivia"):
        feats.append({"type": "Feature", "geometry": None,
                      "properties": {"location": ev, "s2_date": "2018/09/18"}})
    (root / "Sen1Floods11_Metadata.geojson").write_text(json.dumps(
        {"type": "FeatureCollection", "features": feats}))


def tdata_split_file(split: str) -> str:
    from data.sources import sen1floods11
    return sen1floods11.SPLIT_FILES[split]


def test_unet_sen1floods11_ignores_nodata_and_scores_holdout(tmp_path):
    make_sen1floods11(tmp_path / "raw")
    data_cfg = prepare("sen1floods11", tmp_path / "raw", tmp_path / "data",
                       {"bins": {"aot_bins": 4, "sza_bins": 4, "min_count": 1}})
    table = tdata.tile_table("sen1floods11", data_cfg)
    assert set(table["role"]) >= {"train", "official_val", "test", "official_holdout"}
    ds = tdata.SegTiles("sen1floods11", tdata.roles(table, "train"), data_cfg,
                        json.loads((tmp_path / "data" / "norm.json").read_text()))
    x, y, _ = ds[0]
    assert x.shape == (13, 32, 32) and x.dtype == torch.float32 and y.min() == -1
    cfg = seg_cfg("sen1floods11", extra_roles=["official_holdout"])
    entry = run.fit("sen1floods11", cfg, data_cfg, runs_dir=tmp_path / "runs", device="cpu")
    m = json.loads((tmp_path / "runs" / entry["checkpoints"]["0"]["run_id"] / "metrics.json")
                   .read_text())
    assert set(m) == {"official_val", "test", "official_holdout"}
    assert len(m["test"]["all"]["IoU_per_class"]) == 2


def test_adequacy_floors_are_published_minus_margin():
    for d in ("ssdd", "hrsid", "cloudsen12", "sen1floods11"):
        cfg, _ = run.load_cfgs(d)
        a = cfg["adequacy"]
        assert a["floor"] == pytest.approx(a["published"] - a["margin"], abs=5e-4), d
        assert a["source"] and a["metric"] == ("mAP50" if cfg["task"] == "detect" else "mIoU")
        assert run.adequacy(cfg, {s: a["floor"] for s in cfg["seeds"]})["published"] == a["published"]
