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


# ------------------------------------------------------------------------------- Kaggle
def _fake_manifest(tmp_path, monkeypatch, dataset, rels):
    repo = tmp_path / "repo"
    (repo / "data").mkdir(parents=True)
    pd.DataFrame({"dataset": dataset, "relpath": rels, "sha256": "x"}).to_csv(
        repo / "data" / "manifest.csv", index=False)
    monkeypatch.setattr(S, "REPO", repo)


RELS = ["Official-SSDD-OPEN\\a\\x.jpg", "Official-SSDD-OPEN\\b\\y.xml", "top.txt"]


def test_kaggle_zip_found_at_any_depth(tmp_path, monkeypatch):
    _fake_manifest(tmp_path, monkeypatch, "ssdd", RELS)
    src = tmp_path / "input" / "my-grss" / "nested"
    src.mkdir(parents=True)
    _zip(src / "ssdd.zip", {"ssdd\\Official-SSDD-OPEN\\a\\x.jpg": b"x", "ssdd\\top.txt": b"t"})
    raw = S.place_raw_from(tmp_path / "input", "ssdd", tmp_path / "raw")
    assert (raw / "Official-SSDD-OPEN" / "a" / "x.jpg").read_bytes() == b"x"


@pytest.mark.parametrize("sep", ["/", "\\"])
def test_kaggle_extracted_folder_located_by_manifest(tmp_path, monkeypatch, sep):
    """Kaggle unpacks uploaded zips: ssdd.zip -> ssdd/ssdd/..., possibly keeping Windows
    backslashes in file names. Other datasets and the bundle next to it are left out."""
    _fake_manifest(tmp_path, monkeypatch, "ssdd", RELS)
    base = tmp_path / "input" / "grss" / "ssdd" / "ssdd"
    for rel, data in zip(RELS, [b"x", b"y", b"t"]):
        p = base / rel.replace("\\", sep) if sep == "/" else base / rel
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_bytes(data)
    (tmp_path / "input" / "grss" / "zbq-code.bundle").write_bytes(b"b")
    other = tmp_path / "input" / "grss" / "hrsid" / "hrsid" / "img.jpg"
    other.parent.mkdir(parents=True)
    other.write_bytes(b"h")
    raw = S.place_raw_from(tmp_path / "input", "ssdd", tmp_path / "raw")
    assert (raw / "Official-SSDD-OPEN" / "b" / "y.xml").read_bytes() == b"y"
    assert (raw / "top.txt").read_bytes() == b"t"
    names = {p.name for p in raw.rglob("*") if p.is_file()}
    assert names == {"x.jpg", "y.xml", "top.txt", ".copied"}
    assert S.place_raw_from(tmp_path / "input", "ssdd", tmp_path / "raw") == raw


def test_kaggle_missing_dataset_says_what_to_upload(tmp_path, monkeypatch):
    _fake_manifest(tmp_path, monkeypatch, "ssdd", RELS)
    (tmp_path / "input").mkdir()
    with pytest.raises(SystemExit, match="ssdd.zip"):
        S.place_raw_from(tmp_path / "input", "ssdd", tmp_path / "raw")


def test_restore_copies_earlier_output_without_overwriting(tmp_path):
    prev = tmp_path / "input" / "prev-version" / "GRSS"
    run = prev / "runs" / "fp32_train__hrsid__yolov8n__fp32__na__fp32__na__1"
    (run / "ultralytics" / "weights").mkdir(parents=True)
    (run / "ultralytics" / "weights" / "last.pt").write_bytes(b"old")
    (prev / "runs" / "index.csv").write_text("a\n")
    (prev / "env").mkdir()
    (prev / "env" / S.LOCK).write_text("torch==1\n")
    work = tmp_path / "work"
    (work / "env").mkdir(parents=True)
    (work / "env" / S.LOCK).write_text("torch==2\n")              # already there: kept
    S.cmd_restore(work, tmp_path / "input")
    assert (work / "runs" / run.name / "ultralytics" / "weights" / "last.pt").read_bytes() == b"old"
    assert (work / "runs" / "index.csv").exists()
    assert (work / "env" / S.LOCK).read_text() == "torch==2\n"
