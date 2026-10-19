"""SpaceNet 2 and 7 preparation (plan 1.15) on synthetic copies of the labelled releases."""
from __future__ import annotations

import json
import tarfile

import numpy as np
import pandas as pd
import pytest
from PIL import Image

from data import download, normalise, spacenet

import fixtures


def cfg_for(dataset, tmp_path, **extra):
    cfg = {"raw_dir": str(tmp_path / "raw" / dataset), "prepared_dir": str(tmp_path / "prep"),
           "early_fraction": 1 / 3, "calib_cities": ["Vegas"], "block_deg": 0.004,
           "splits": {"test_fraction": 0.2, "val_fraction": 0.1, "seed": 0},
           "calib": {"max_size": 512, "seed": 0}}
    cfg.update(extra)
    return cfg


def pipeline(dataset, cfg):
    df, rep = spacenet.prepare(dataset, cfg, progress=False)
    df, sp = spacenet.build_splits(dataset, df, cfg)
    return df, rep, sp, spacenet.overlap_report(dataset, df), \
        spacenet.build_calibration(dataset, df, cfg)


@pytest.fixture
def sn7(tmp_path):
    fixtures.make_spacenet7(tmp_path / "raw" / "spacenet7")
    return cfg_for("spacenet7", tmp_path)


@pytest.fixture
def sn2(tmp_path):
    fixtures.make_spacenet2(tmp_path / "raw" / "spacenet2")
    return cfg_for("spacenet2", tmp_path)


def test_sn7_index_masks_and_sides(sn7):
    df, rep, sp, ov, cal = pipeline("spacenet7", sn7)
    assert rep["n_tiles"] == 60 and rep["unlabelled_images_skipped"] == 1
    # Earliest third of each AOI's six months is the calibration side.
    assert (df.groupby("aoi")["side"].apply(lambda s: (s == "calib").sum()) == 2).all()
    early = df[df["side"] == "calib"]["condition"].unique()
    assert set(early) == {"2018-01", "2018-02"}
    m = np.array(Image.open(df["mask_path"].iloc[0]))
    assert m.shape == (32, 32) and set(np.unique(m)) == {0, 1, 255}
    assert (m[4:14, 4:14] == 1).all() and (m == 1).sum() == 100      # pixel-coordinate labels
    assert (m[-4:] == 255).all()                                      # alpha 0 -> no data
    assert df["building_fraction"].iloc[0] == pytest.approx(100 / (28 * 32))


def test_sn7_splits_whole_aois(sn7):
    df, rep, sp, ov, cal = pipeline("spacenet7", sn7)
    assert sp["counts"] == {"train": 42, "test": 12, "val": 6}
    assert df.groupby("aoi")["role"].nunique().max() == 1
    assert all(v["shared_scene_units"] == 0 for v in ov["pairs"].values())
    test = df[df["role"] == "test"]
    assert set(sp["eval_sets"]["stream"]) == set(test.loc[test["side"] == "stream", "tile_id"])
    assert set(sp["eval_sets"]["control"]) == set(test.loc[test["side"] == "calib", "tile_id"])
    # Calibration: training pool, early months only.
    pool = df[(df["role"] == "train") & (df["side"] == "calib")]
    assert cal["status"] == "ok" and set(cal["ids"]) == set(pool["tile_id"])
    assert cal["size_check"]["512"] == "not available (pool too small)"


def test_sn2_index_masks_and_city_sides(sn2):
    df, rep, sp, ov, cal = pipeline("spacenet2", sn2)
    assert rep["n_tiles"] == 108 and rep["tiles_without_buildings"] == 3
    assert set(df.loc[df["side"] == "calib", "city"]) == {"Vegas"}
    row = df[df["tile_id"] == "sn2_Paris_img2"].iloc[0]
    m = np.array(Image.open(row["mask_path"]))
    assert (m[:, 0] == 255).all()                                     # zero pixels -> no data
    assert (m[:10, 1:10] == 1).all() and (m[10:, 1:] == 0).all() and (m[:, 10:] == 0).all()


def test_sn2_splits_within_each_city(sn2):
    df, rep, sp, ov, cal = pipeline("spacenet2", sn2)
    assert (pd.crosstab(df["city"], df["role"]) > 0).all().all()     # every city in every role
    assert df.groupby("scene_unit")["role"].nunique().max() == 1      # blocks kept whole
    assert all(v["shared_scene_units"] == 0 for v in ov["pairs"].values())
    assert ov["test_chips_touching_train"]["of"] == (df["role"] == "test").sum()
    stream = df[df["tile_id"].isin(sp["eval_sets"]["stream"])]
    control = df[df["tile_id"].isin(sp["eval_sets"]["control"])]
    assert set(stream["city"]) == {"Paris", "Khartoum"} and set(control["city"]) == {"Vegas"}
    assert set(stream["role"]) == set(control["role"]) == {"test"}
    assert set(cal["ids"]) <= set(df.loc[(df["role"] == "train") & (df["city"] == "Vegas"),
                                         "tile_id"])


def test_splits_and_calibration_are_seeded(sn2):
    a = pipeline("spacenet2", sn2)
    b = pipeline("spacenet2", sn2)
    assert a[2]["roles"] == b[2]["roles"] and a[4]["ids"] == b[4]["ids"]
    other = dict(sn2, splits=dict(sn2["splits"], seed=1))
    assert pipeline("spacenet2", other)[2]["roles"] != a[2]["roles"]


def test_calibration_draws_are_nested(sn2):
    df, *_ = pipeline("spacenet2", sn2)
    cal = spacenet.build_calibration("spacenet2", df, dict(sn2, calib={"max_size": 10,
                                                                       "seed": 0}))
    small = spacenet.build_calibration("spacenet2", df, dict(sn2, calib={"max_size": 4,
                                                                         "seed": 0}))
    # One seeded permutation: a smaller size is a prefix of the larger draw.
    assert cal["size"] == 10 and small["ids"] == cal["ids"][:4]


def test_norm_uses_training_valid_pixels_only(sn2):
    df, *_ = pipeline("spacenet2", sn2)
    norm = normalise.compute(spacenet.norm_pool(df), spacenet.read_image, spacenet.norm_valid)
    assert norm["n_tiles"] == (df["role"] == "train").sum()
    assert norm["n_pixels"] == norm["n_tiles"] * 20 * 19                # first column excluded
    assert all(100 <= m <= 2000 for m in norm["mean"])


def test_sn2_unknown_calib_city_fails(tmp_path):
    fixtures.make_spacenet2(tmp_path / "raw" / "spacenet2", grid=2)
    with pytest.raises(ValueError, match="Lagos"):
        spacenet.index("spacenet2", cfg_for("spacenet2", tmp_path, calib_cities=["Lagos"]))


def test_download_extracts_only_needed_folders(tmp_path, monkeypatch):
    src = tmp_path / "src"
    fixtures.make_spacenet2(src, grid=1)
    (src / "AOI_2_Vegas_Train" / "MUL").mkdir()
    (src / "AOI_2_Vegas_Train" / "MUL" / "MUL_AOI_2_Vegas_img1.tif").write_bytes(b"x")
    tarball = tmp_path / "SN2_buildings_train_AOI_2_Vegas.tar.gz"
    with tarfile.open(tarball, "w:gz") as t:
        t.add(src / "AOI_2_Vegas_Train", arcname="AOI_2_Vegas_Train")
    monkeypatch.setattr(download, "SPACENET_KEYS", {"sn2": [f"x/{tarball.name}"]})
    monkeypatch.setattr(download, "_http_get_resume",
                        lambda url, dest: dest.write_bytes(tarball.read_bytes()))
    raw = tmp_path / "raw" / "spacenet2"
    download.download_spacenet(raw, "sn2", tarball_dir=tmp_path / "tb", delete_tarballs=True)
    got = sorted(p.relative_to(raw).as_posix() for p in raw.rglob("*") if p.is_file())
    assert got == ["AOI_2_Vegas_Train/RGB-PanSharpen/RGB-PanSharpen_AOI_2_Vegas_img1.tif",
                   "AOI_2_Vegas_Train/geojson/buildings/buildings_AOI_2_Vegas_img1.geojson",
                   "_archives.jsonl"]
    rec = json.loads((raw / "_archives.jsonl").read_text())
    assert rec["archive"] == tarball.name and len(rec["sha256"]) == 64
    assert not (tmp_path / "tb" / tarball.name).exists()


def test_sn2_bucket_keys_map_to_tarball_layout(tmp_path):
    from data.download import sn2_local_path
    k = "spacenet/SN2_buildings/train/AOI_5_Khartoum/PS-RGB/SN2_buildings_train_AOI_5_Khartoum_PS-RGB_img12.tif"
    assert sn2_local_path(tmp_path, k) == \
        tmp_path / "AOI_5_Khartoum_Train/RGB-PanSharpen/RGB-PanSharpen_AOI_5_Khartoum_img12.tif"
    k = ("spacenet/SN2_buildings/train/AOI_2_Vegas/geojson_buildings/"
         "SN2_buildings_train_AOI_2_Vegas_geojson_buildings_img3.geojson")
    assert sn2_local_path(tmp_path, k) == \
        tmp_path / "AOI_2_Vegas_Train/geojson/buildings/buildings_AOI_2_Vegas_img3.geojson"
