"""Dataset download (plan 1.2 and 1.15). Data goes under raw/ (outside git).

Scripted:   Sen1Floods11 (public GCS bucket), CloudSEN12-high (Hugging Face), SpaceNet 2 and 7
            (public S3, labelled training releases only, Q7).
By hand:    SSDD and HRSID are on Google Drive / Baidu only; `instructions()` prints the links,
            and `register_archive()` checks and unpacks an archive you downloaded.
"""
from __future__ import annotations

import json
import re
import shutil
import subprocess
import tarfile
import zipfile
from pathlib import Path

import requests

from .sources import cloudsen12

# --------------------------------------------------------------------------- Sen1Floods11
S1F_BUCKET = "sen1floods11"
S1F_PREFIXES = ["v1.1/data/flood_events/HandLabeled/S2Hand/",
                "v1.1/data/flood_events/HandLabeled/LabelHand/",
                "v1.1/splits/flood_handlabeled/",
                "v1.1/Sen1Floods11_Metadata.geojson"]


def _gcs_list(bucket: str, prefix: str) -> list[dict]:
    items, token = [], None
    while True:
        params = {"prefix": prefix, "maxResults": 1000}
        if token:
            params["pageToken"] = token
        r = requests.get(f"https://storage.googleapis.com/storage/v1/b/{bucket}/o",
                         params=params, timeout=60)
        r.raise_for_status()
        j = r.json()
        items += j.get("items", [])
        token = j.get("nextPageToken")
        if not token:
            return items


def _http_get(url: str, dest: Path, chunk: int = 1 << 20) -> None:
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_suffix(dest.suffix + ".part")
    with requests.get(url, stream=True, timeout=120) as r:
        r.raise_for_status()
        with open(tmp, "wb") as f:
            for block in r.iter_content(chunk):
                f.write(block)
    tmp.replace(dest)


def download_sen1floods11(raw_dir: Path) -> None:
    raw_dir = Path(raw_dir)
    raw_dir.mkdir(parents=True, exist_ok=True)
    if shutil.which("gsutil"):
        for p in S1F_PREFIXES:
            src = f"gs://{S1F_BUCKET}/{p.rstrip('/')}"
            dst = raw_dir / ("splits" if "splits" in p else "")
            dst.mkdir(parents=True, exist_ok=True)
            subprocess.run(["gsutil", "-m", "-q", "cp", "-r", "-n", src, str(dst)], check=True)
        return
    for p in S1F_PREFIXES:
        for it in _gcs_list(S1F_BUCKET, p):
            name = it["name"]
            rel = name.split("HandLabeled/")[-1] if "HandLabeled/" in name else \
                "splits/" + name.split("splits/")[-1] if "splits/" in name else Path(name).name
            dest = raw_dir / rel
            if dest.exists() and dest.stat().st_size == int(it["size"]):
                continue
            _http_get(it["mediaLink"], dest)


# ----------------------------------------------------------------------------- CloudSEN12
CS12_REPO = "csaybar/CloudSEN12-high"
CS12_PATCHES = {"train": 8490, "val": 535, "test": 975}


def cloudsen12_storage_estimate() -> dict:
    per_patch = {f: (512 * 512 * (1 if f.startswith("LABEL") else 2)) for f in cloudsen12.FILES
                 if f.endswith(".dat")}
    est = {s: n * sum(per_patch.values()) for s, n in CS12_PATCHES.items()}
    est["total_GB"] = round(sum(est.values()) / 1e9, 1)
    return est


def download_cloudsen12(raw_dir: Path, splits=("train", "val", "test"), files=None) -> None:
    from huggingface_hub import hf_hub_download
    files = files or cloudsen12.FILES
    for split in splits:
        for f in files:
            hf_hub_download(repo_id=CS12_REPO, repo_type="dataset", filename=f"{split}/{f}",
                            local_dir=str(raw_dir))


# ------------------------------------------------------------------------------- SpaceNet
SPACENET_BASE = "https://spacenet-dataset.s3.amazonaws.com/"
# Labelled releases only (Q7). The *_Test_public tarballs have no labels and are not used.
SPACENET_KEYS = {
    "sn7": ["spacenet/SN7_buildings/tarballs/SN7_buildings_train.tar.gz"],
    "sn7_sample": ["spacenet/SN7_buildings/tarballs/SN7_buildings_train_sample.tar.gz"],
    "sn2": [f"spacenet/SN2_buildings/tarballs/SN2_buildings_train_{aoi}.tar.gz"
            for aoi in ("AOI_2_Vegas", "AOI_3_Paris", "AOI_4_Shanghai", "AOI_5_Khartoum")],
}


def _http_get_resume(url: str, dest: Path, chunk: int = 1 << 20, retries: int = 8) -> None:
    """Like _http_get, but continues a partial .part file after a dropped connection."""
    import time

    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_suffix(dest.suffix + ".part")
    total = int(requests.head(url, timeout=60).headers["Content-Length"])
    for attempt in range(retries):
        have = tmp.stat().st_size if tmp.exists() else 0
        if have >= total:
            break
        try:
            with requests.get(url, stream=True, timeout=120,
                              headers={"Range": f"bytes={have}-"} if have else {}) as r:
                r.raise_for_status()
                if have and r.status_code != 206:
                    have = 0  # server ignored the range; start again
                with open(tmp, "ab" if have else "wb") as f:
                    for block in r.iter_content(chunk):
                        f.write(block)
        except (requests.ConnectionError, requests.Timeout, requests.exceptions.ChunkedEncodingError) as e:
            print(f"  {dest.name}: connection dropped at {have / 1e9:.2f} GB ({e}); retrying")
            time.sleep(min(60, 2 ** attempt))
    if tmp.stat().st_size != total:
        raise RuntimeError(f"{dest.name}: got {tmp.stat().st_size} of {total} bytes")
    tmp.replace(dest)


def download_spacenet(raw_dir: Path, which: str = "sn7", extract: bool = True,
                      product: str = "RGB-PanSharpen", tarball_dir: Path | None = None,
                      delete_tarballs: bool = False) -> list[Path]:
    """Fetch the labelled training tarballs and extract only what the pipeline reads.

    Tarballs go to `tarball_dir` (default: next to raw_dir), outside the dataset folder, so the
    manifest covers the extracted files; each tarball's sha256 goes into
    raw_dir/_archives.jsonl. Kept from each tarball: SN7 images_masked and labels_match_pix;
    SN2 the chosen product folder, geojson/buildings and summaryData.
    """
    from common.env import file_sha256
    from . import spacenet

    raw_dir = Path(raw_dir)
    dataset = "spacenet7" if which.startswith("sn7") else "spacenet2"
    tarball_dir = Path(tarball_dir) if tarball_dir else raw_dir.parent / "spacenet_tarballs"
    raw_dir.mkdir(parents=True, exist_ok=True)
    tarball_dir.mkdir(parents=True, exist_ok=True)
    out = []
    for key in SPACENET_KEYS[which]:
        dest = tarball_dir / Path(key).name
        if not dest.exists():
            print(f"downloading {dest.name}")
            _http_get_resume(SPACENET_BASE + key, dest)
        if extract:
            print(f"extracting {dest.name}")
            with tarfile.open(dest) as t:
                for m in t:
                    if m.isfile() and spacenet.keep_member(dataset, m.name, product):
                        t.extract(m, raw_dir, filter="data")
            (raw_dir / "_archives.jsonl").open("a").write(json.dumps(
                {"archive": dest.name, "url": SPACENET_BASE + key, "bytes": dest.stat().st_size,
                 "sha256": file_sha256(dest)}) + "\n")
            if delete_tarballs:
                dest.unlink()
        out.append(dest)
    return out


SN2_AOIS = ("AOI_2_Vegas", "AOI_3_Paris", "AOI_4_Shanghai", "AOI_5_Khartoum")
# The bucket also keeps SN2 unpacked, one folder per product, so only the model input (PS-RGB,
# the tarballs' RGB-PanSharpen) and the labels are fetched: ~27 GB instead of 62 GB of tarballs.
SN2_FOLDERS = {"PS-RGB": "RGB-PanSharpen", "geojson_buildings": "geojson/buildings"}


def _s3_list(prefix: str) -> list[dict]:
    """Every object under a prefix of the public SpaceNet bucket (ListObjectsV2, paginated)."""
    import xml.etree.ElementTree as ET

    ns = {"s": "http://s3.amazonaws.com/doc/2006-03-01/"}
    out, token = [], None
    while True:
        params = {"list-type": "2", "prefix": prefix}
        if token:
            params["continuation-token"] = token
        r = requests.get(SPACENET_BASE, params=params, timeout=60)
        r.raise_for_status()
        root = ET.fromstring(r.content)
        out += [{"key": c.find("s:Key", ns).text, "bytes": int(c.find("s:Size", ns).text),
                 "etag": c.find("s:ETag", ns).text.strip('"')} for c in root.findall("s:Contents", ns)]
        if root.find("s:IsTruncated", ns).text != "true":
            return out
        token = root.find("s:NextContinuationToken", ns).text


def sn2_local_path(raw_dir: Path, key: str) -> Path:
    """Unpacked bucket key -> the path the tarball would have extracted it to (index_sn2 layout).
    .../AOI_5_Khartoum/PS-RGB/SN2_buildings_train_AOI_5_Khartoum_PS-RGB_img1.tif ->
    AOI_5_Khartoum_Train/RGB-PanSharpen/RGB-PanSharpen_AOI_5_Khartoum_img1.tif"""
    aoi, folder, name = key.split("/")[-3:]
    stem = name.replace(f"SN2_buildings_train_{aoi}_{folder}_", "")
    sub = SN2_FOLDERS[folder]
    return Path(raw_dir) / f"{aoi}_Train" / sub / f"{sub.split('/')[-1]}_{aoi}_{stem}"


def download_spacenet2_folders(raw_dir: Path, limit: int | None = None, workers: int = 16) -> dict:
    """Fetch PS-RGB images and building labels for the four SN2 cities, file by file.

    Resumable: a file already present with the listed size is skipped. Every key, size and ETag
    goes to raw_dir/_listing.jsonl. `limit` keeps the first N images per city (for testing)."""
    from concurrent.futures import ThreadPoolExecutor

    raw_dir = Path(raw_dir)
    raw_dir.mkdir(parents=True, exist_ok=True)
    todo = []
    for aoi in SN2_AOIS:
        objs = {f: _s3_list(f"spacenet/SN2_buildings/train/{aoi}/{f}/") for f in SN2_FOLDERS}
        if limit:
            nums = {re.search(r"_img(\d+)\.", o["key"]).group(1) for o in objs["PS-RGB"][:limit]}
            objs = {f: [o for o in v if re.search(r"_img(\d+)\.", o["key"]).group(1) in nums]
                    for f, v in objs.items()}
        for v in objs.values():
            todo += v
        print(f"{aoi}: {len(objs['PS-RGB'])} images, {len(objs['geojson_buildings'])} labels, "
              f"{sum(o['bytes'] for v in objs.values() for o in v) / 1e9:.1f} GB")
    with (raw_dir / "_listing.jsonl").open("w") as f:
        for o in todo:
            f.write(json.dumps({**o, "path": str(sn2_local_path(raw_dir, o["key"]).relative_to(raw_dir))}) + "\n")

    def fetch(o):
        dest = sn2_local_path(raw_dir, o["key"])
        if dest.exists() and dest.stat().st_size == o["bytes"]:
            return "cached"
        for attempt in range(6):
            try:
                _http_get(SPACENET_BASE + o["key"], dest)
                if dest.stat().st_size == o["bytes"]:
                    return "ok"
            except requests.RequestException:
                pass
        return "failed"

    from collections import Counter
    status = Counter()
    total = sum(o["bytes"] for o in todo)
    done = 0
    with ThreadPoolExecutor(workers) as ex:
        for i, (o, st) in enumerate(zip(todo, ex.map(fetch, todo)), 1):
            status[st] += 1
            done += o["bytes"]
            if i % 200 == 0 or i == len(todo):
                print(f"{i}/{len(todo)} files, {done / 1e9:.1f}/{total / 1e9:.1f} GB, {dict(status)}",
                      flush=True)
    return dict(status)


# --------------------------------------------------------------------------- SSDD, HRSID
MANUAL = {
    "ssdd": ("Official SSDD release (Zhang et al., Remote Sens. 2021)",
             ["https://drive.google.com/file/d/1glNJUGotrbEyk43twwB9556AdngJsynZ/view",
              "https://pan.baidu.com/s/1Lpg28ZvMSgNXq00abHMZ5Q (password 2021)"]),
    "hrsid": ("HRSID JPG release plus the inshore/offshore annotations (Wei et al., 2020)",
              ["https://drive.google.com/open?id=1BZTU8Gyg20wqHXtBPFzRazn_lEdvhsbE  (JPG)",
               "https://drive.google.com/file/d/1NY3ovgc-woDlNoQdyqzRB3t9McOBH5Ms/view  "
               "(inshore/offshore)"]),
}


def instructions(dataset: str) -> str:
    title, links = MANUAL[dataset]
    return (f"{title} cannot be fetched by script. Download:\n  " + "\n  ".join(links) +
            f"\nthen run: python -m data.cli register --dataset {dataset} --archive <file>")


def register_archive(archive: Path, raw_dir: Path) -> Path:
    archive, raw_dir = Path(archive), Path(raw_dir)
    raw_dir.mkdir(parents=True, exist_ok=True)
    if zipfile.is_zipfile(archive):
        with zipfile.ZipFile(archive) as z:
            z.extractall(raw_dir)
    elif tarfile.is_tarfile(archive):
        with tarfile.open(archive) as t:
            t.extractall(raw_dir, filter="data")
    else:
        raise ValueError(f"{archive}: not a zip or tar archive (unpack .rar by hand)")
    from common.env import file_sha256
    (raw_dir / "_archives.jsonl").open("a").write(json.dumps(
        {"archive": archive.name, "bytes": archive.stat().st_size,
         "sha256": file_sha256(archive)}) + "\n")
    return raw_dir
