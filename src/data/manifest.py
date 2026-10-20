"""manifest.csv: every raw file with sha256, source, product ID, processing baseline and date
(plan 1.2). The manifest version (a hash of its rows) goes into every run record.
"""
from __future__ import annotations

import hashlib
from pathlib import Path

import pandas as pd

from common.env import file_sha256

SOURCES = {
    "sen1floods11": "gs://sen1floods11/v1.1",
    "cloudsen12": "hf://datasets/csaybar/CloudSEN12-high",
    "ssdd": "Official-SSDD (Google Drive, manual)",
    "hrsid": "HRSID (Google Drive, manual)",
    "spacenet": "s3://spacenet-dataset/spacenet",
    "spacenet7": "s3://spacenet-dataset/spacenet/SN7_buildings (train, labelled)",
    "spacenet2": "s3://spacenet-dataset/spacenet/SN2_buildings (train, labelled)",
}
COLUMNS = ["dataset", "relpath", "bytes", "sha256", "source", "tile_id", "product_id",
           "processing_baseline", "date"]


def build(dataset: str, raw_dir: Path, annotations: pd.DataFrame | None = None) -> pd.DataFrame:
    raw_dir = Path(raw_dir)
    by_path: dict[str, dict] = {}
    if annotations is not None:
        for r in annotations.to_dict("records"):
            for col in ("image_path", "label_path"):
                p = r.get(col)
                if isinstance(p, str) and p:
                    by_path[str(Path(p).resolve())] = r
    rows = []
    for p in sorted(raw_dir.rglob("*")):
        if not p.is_file() or p.name.endswith((".part", ".tmp")) or p.name == "dl.log":
            continue
        if ".cache" in p.relative_to(raw_dir).parts:      # downloader caches are not data
            continue
        r = by_path.get(str(p.resolve()), {})
        rows.append({"dataset": dataset, "relpath": p.relative_to(raw_dir).as_posix(),
                     "bytes": p.stat().st_size, "sha256": file_sha256(p),
                     "source": SOURCES.get(dataset, ""), "tile_id": r.get("tile_id"),
                     "product_id": r.get("product_id"),
                     "processing_baseline": r.get("processing_baseline"), "date": r.get("date")})
    return pd.DataFrame(rows, columns=COLUMNS)


def version(df: pd.DataFrame) -> str:
    blob = df.sort_values(["dataset", "relpath"])[["dataset", "relpath", "sha256"]] \
        .to_csv(index=False, lineterminator="\n").encode()
    return hashlib.sha256(blob).hexdigest()[:12]


def merge_into(path: Path, df: pd.DataFrame) -> pd.DataFrame:
    """Replace this dataset's rows in the shared manifest.csv, keep the others."""
    path = Path(path)
    if path.exists():
        old = pd.read_csv(path, dtype=str)
        old = old[old["dataset"] != df["dataset"].iloc[0]] if len(df) else old
        df = pd.concat([old, df.astype(str)], ignore_index=True)
    df = df.sort_values(["dataset", "relpath"]).reset_index(drop=True)
    df.to_csv(path, index=False, lineterminator="\n")
    return df


def verify(path: Path, raw_root: Path, dataset: str) -> list[str]:
    """Return relpaths whose current sha256 differs from the manifest (or that are missing)."""
    df = pd.read_csv(path, dtype=str)
    bad = []
    for r in df[df["dataset"] == dataset].itertuples():
        p = Path(raw_root) / r.relpath
        if not p.exists() or file_sha256(p) != r.sha256:
            bad.append(r.relpath)
    return bad
