"""Same job as data.cdse, but from the public AWS mirror of ESA's Sentinel-2 Collection-1 L2A
(Element 84 Earth Search, collection `sentinel-2-c1-l2a`). No account needed.

The products are ESA's own L2A granules (same AOT, SCL and MTD_TL as on Copernicus), stored as
cloud-optimised GeoTIFFs, so only the chip window is read. Product choice follows data.cdse:
Collection 1 (baseline >= 05.00), full chip coverage first, then highest baseline, then
lowest cloud cover. Writes raw/sen1floods11/l2a/<tile_id>/{aot.tif, scl.tif, meta.json},
the same files data.cdse writes, with `"source": "earth-search"` in meta.json.

Not run in the build container (the AWS hosts were not reachable from it).
"""
from __future__ import annotations

import json
import tempfile
from datetime import date, timedelta
from pathlib import Path

import requests
from requests.adapters import HTTPAdapter
from shapely.geometry import box, shape

from .cdse import MIN_BASELINE, mean_sun_zenith, resample_to_chip

STAC = "https://earth-search.aws.element84.com/v1/search"
COLLECTION = "sentinel-2-c1-l2a"


def search_l2a(http: requests.Session, bbox: list[float], day: str, window_days: int = 0) -> list[dict]:
    d0 = date.fromisoformat(day) - timedelta(days=window_days)
    d1 = date.fromisoformat(day) + timedelta(days=window_days)
    body = {"collections": [COLLECTION], "bbox": bbox, "limit": 50,
            "datetime": f"{d0}T00:00:00Z/{d1}T23:59:59Z"}
    r = http.post(STAC, json=body, timeout=120)
    r.raise_for_status()
    return r.json().get("features", [])


def _asset(item: dict, *names: str) -> str:
    for n in names:
        if n in item["assets"]:
            return item["assets"][n]["href"]
    raise KeyError(f"{item['id']}: none of {names} in {sorted(item['assets'])}")


def choose_item(items: list[dict], bbox: list[float]) -> dict | None:
    cands = []
    for it in items:
        pr = it["properties"]
        try:
            baseline = float(pr.get("s2:processing_baseline") or 0)
        except ValueError:
            baseline = 0.0
        if baseline < MIN_BASELINE:
            continue
        full = shape(it["geometry"]).contains(box(*bbox))
        cands.append((not full, -baseline, float(pr.get("eo:cloud_cover", 100)), it["id"], it))
    if not cands:
        return None
    cands.sort(key=lambda c: c[:4])
    best = cands[0][-1]
    best["_covers_chip"] = not cands[0][0]
    return best


def fetch_for_tiles(index_rows: list[dict], raw_dir: Path, window_days: int = 0,
                    http: requests.Session | None = None) -> list[dict]:
    if http is None:
        http = requests.Session()
        http.mount("https://", HTTPAdapter(max_retries=requests.adapters.Retry(
            total=5, backoff_factor=2, status_forcelist=[429, 500, 502, 503, 504],
            allowed_methods=None)))
    status = []
    for row in index_rows:
        out = Path(raw_dir) / "l2a" / row["tile_id"]
        if (out / "meta.json").exists():
            status.append({"tile_id": row["tile_id"], "status": "cached",
                           **json.loads((out / "meta.json").read_text())})
            continue
        try:
            status.append(_fetch_one(http, row, out, window_days))
        except Exception as e:  # network errors etc.: record and move on, rerun retries it
            status.append({"tile_id": row["tile_id"], "status": "failed", "error": repr(e)})
    return status


def _fetch_one(http: requests.Session, row: dict, out: Path, window_days: int) -> dict:
    items = search_l2a(http, row["bbox"], row["date"], window_days)
    best = choose_item(items, row["bbox"])
    if best is None:
        return {"tile_id": row["tile_id"], "status": "no_collection1_l2a",
                "n_found": len(items)}
    out.mkdir(parents=True, exist_ok=True)
    resample_to_chip("/vsicurl/" + _asset(best, "aot", "AOT"), row["image_path"],
                     out / "aot.tif", nearest=False)
    resample_to_chip("/vsicurl/" + _asset(best, "scl", "SCL"), row["image_path"],
                     out / "scl.tif", nearest=True)
    with tempfile.TemporaryDirectory() as tmp:
        mtd = Path(tmp) / "MTD_TL.xml"
        mtd.write_bytes(http.get(_asset(best, "granule_metadata"), timeout=120).content)
        sza = mean_sun_zenith(mtd)
    pr = best["properties"]
    meta = {"product_id": pr.get("s2:product_uri", best["id"]).removesuffix(".SAFE"),
            "processing_baseline": pr.get("s2:processing_baseline"),
            "covers_chip": best["_covers_chip"], "mean_sun_zenith": sza,
            "sensing_start": pr.get("datetime"), "source": "earth-search"}
    (out / "meta.json").write_text(json.dumps(meta, indent=2))
    return {"tile_id": row["tile_id"], "status": "ok", **meta}
