"""colab/session.py: raw data placement, manifest check and the fixed lock commit."""
from __future__ import annotations

import hashlib
import importlib.util
import subprocess
import zipfile
from pathlib import Path

import pandas as pd
import pytest

from common.config import REPO_ROOT


def _session():
    spec = importlib.util.spec_from_file_location("colab_session",
                                                  REPO_ROOT / "colab" / "session.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


S = _session()


def _zip(path: Path, members: dict[str, bytes]) -> Path:
    with zipfile.ZipFile(path, "w") as z:
        for name, data in members.items():
            z.writestr(name, data)
    return path


@pytest.mark.parametrize("prefix", ["ssdd\\", "ssdd/", ""])
def test_extract_windows_zip(tmp_path, prefix):
    drive = tmp_path / "drive"
    (drive / "raw").mkdir(parents=True)
    _zip(drive / "raw" / "ssdd.zip", {f"{prefix}Official-SSDD-OPEN\\a\\x.jpg": b"x",
                                      f"{prefix}top.txt": b"t"})
    raw = S.place_raw(drive, "ssdd", tmp_path / "raw")
    assert (raw / "Official-SSDD-OPEN" / "a" / "x.jpg").read_bytes() == b"x"
    assert (raw / "top.txt").read_bytes() == b"t"
    assert S.place_raw(drive, "ssdd", tmp_path / "raw") == raw      # second call is a no-op


def test_extract_rejects_escaping_paths(tmp_path):
    drive = tmp_path / "drive"
    (drive / "raw").mkdir(parents=True)
    _zip(drive / "raw" / "hrsid.zip", {"../evil.txt": b"x"})
    with pytest.raises(ValueError):
        S.place_raw(drive, "hrsid", tmp_path / "raw")


def test_folder_copied_when_it_fits_else_linked(tmp_path, monkeypatch):
    drive = tmp_path / "drive"
    (drive / "raw" / "cloudsen12" / "test").mkdir(parents=True)
    (drive / "raw" / "cloudsen12" / "test" / "metadata.csv").write_text("a\n")
    monkeypatch.setattr(S, "FREE_MARGIN", 1e18)               # nothing fits
    raw = S.place_raw(drive, "cloudsen12", tmp_path / "raw")
    assert raw.is_symlink() and (raw / "test" / "metadata.csv").exists()
    monkeypatch.setattr(S, "FREE_MARGIN", 0)
    raw.unlink()
    raw = S.place_raw(drive, "cloudsen12", tmp_path / "raw")
    assert not raw.is_symlink() and (raw / ".copied").exists()


def test_verify_manifest_reads_windows_relpaths(tmp_path, monkeypatch):
    repo = tmp_path / "repo"
    (repo / "data").mkdir(parents=True)
    raw = tmp_path / "raw"
    (raw / "train").mkdir(parents=True)
    (raw / "train" / "L1C_B1.dat").write_bytes(b"abc")
    (raw / "train" / "bad.dat").write_bytes(b"changed")
    sha = hashlib.sha256(b"abc").hexdigest()
    pd.DataFrame({"dataset": ["cloudsen12"] * 3,
                  "relpath": ["train\\L1C_B1.dat", "train\\bad.dat",
                              ".cache\\huggingface\\x.metadata"],
                  "sha256": [sha, sha, "ignored"]}).to_csv(repo / "data" / "manifest.csv",
                                                           index=False)
    monkeypatch.setattr(S, "REPO", repo)
    assert S.verify_manifest("cloudsen12", raw) == ["train/bad.dat"]


def test_lock_commit_has_the_same_hash_every_session(tmp_path, monkeypatch):
    heads = []
    for name in ("a", "b"):
        repo = tmp_path / name
        repo.mkdir()
        g = lambda *c: subprocess.run(["git", *c], cwd=repo, check=True, capture_output=True,
                                      env={**S.LOCK_COMMIT_ENV, "HOME": str(tmp_path)})
        g("init", "-q")
        (repo / "x.txt").write_text("code")
        g("add", "x.txt")
        g("commit", "-q", "-m", "base")
        (repo / S.LOCK).write_text("torch==2.9.0\n")
        monkeypatch.setattr(S, "REPO", repo)
        heads.append(S.commit_lock())
        assert S.commit_lock() == heads[-1]                     # nothing new to commit
    assert heads[0] == heads[1]


def test_parse_lock():
    assert S.parse_lock("# c\nTorch==2.9.0\nsegmentation_models_pytorch==0.5.0\n") == {
        "torch": "2.9.0", "segmentation-models-pytorch": "0.5.0"}


def test_cli_runs_dir_keeps_everything_outside_the_repo(tmp_path):
    """train.cli fit/show --runs-dir (Drive on Colab): run folders, index.csv and the registry
    land there, the repo's runs/ is untouched, and checkpoints load from there."""
    import json
    import yaml
    from test_train import make_sen1floods11, prepare, seg_cfg
    from train import cli, run

    before = sorted(p.name for p in (REPO_ROOT / "runs").iterdir())
    make_sen1floods11(tmp_path / "raw")
    data_cfg = prepare("sen1floods11", tmp_path / "raw", tmp_path / "data",
                       {"bins": {"aot_bins": 4, "sza_bins": 4, "min_count": 1}})
    (tmp_path / "data.yaml").write_text(yaml.safe_dump(data_cfg))
    cfg = seg_cfg("sen1floods11")
    cfg["data_config"] = str(tmp_path / "data.yaml")
    (tmp_path / "train.yaml").write_text(yaml.safe_dump(cfg))
    runs = tmp_path / "drive" / "runs"
    args = ["--dataset", "sen1floods11", "--config", str(tmp_path / "train.yaml"),
            "--device", "cpu", "--runs-dir", str(runs)]
    cli.main(["fit", *args])
    reg = json.loads((runs / run.REGISTRY).read_text())["sen1floods11"]
    rid = reg["checkpoints"]["0"]["run_id"]
    assert (runs / rid / "model.pt").exists() and (runs / "index.csv").exists()
    assert sorted(p.name for p in (REPO_ROOT / "runs").iterdir()) == before
    model, _ = run.checkpoint("sen1floods11", 0, runs)
    assert not model.training
    cli.main(["fit", *args])                                   # resumed session: skipped
    assert json.loads((runs / run.REGISTRY).read_text())["sen1floods11"] == reg
    cli.main(["register", *args])
    cli.main(["show", "--runs-dir", str(runs)])
