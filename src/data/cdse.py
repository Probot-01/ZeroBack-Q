"""Fetch AOT, scene classification and solar zenith for Sen1Floods11 chips from the matching
Collection-1 Sentinel-2 L2A product on the Copernicus Data Space Ecosystem (plan 1.3, 1.4 note).

For each chip: search S2MSI2A products that contain the chip on the event's S2 date, keep
Collection-1 products (processing baseline >= 05.00), prefer the one with the highest baseline,
download only AOT_20m.jp2, SCL_20m.jp2 and MTD_TL.xml through the OData node API, and resample
AOT (bilinear) and SCL (nearest) onto the chip's 512x512 EPSG:4326 grid.

Writes raw/sen1floods11/l2a/<tile_id>/{aot.tif, scl.tif, meta.json}.
Needs a free CDSE account: set CDSE_USERNAME and CDSE_PASSWORD.

Not run in the build container (the Copernicus hosts were not reachable from it).
"""
from __future__ import annotations

import json
import os
import re
import tempfile
import time
import xml.etree.ElementTree as ET
from datetime import date, timedelta
from pathlib import Path

import numpy as np
import requests
from requests.adapters import HTTPAdapter, Retry

TOKEN_URL = ("https://identity.dataspace.copernicus.eu/auth/realms/CDSE/protocol/"
             "openid-connect/token")
CATALOGUE = "https://catalogue.dataspace.copernicus.eu/odata/v1/Products"
ZIPPER = "https://zipper.dataspace.copernicus.eu/odata/v1/Products"
MIN_BASELINE = 5.0  # Collection-1 reprocessing


class Session:
    def __init__(self, username: str | None = None, password: str | None = None):
        self.username = username or os.environ["CDSE_USERNAME"]
        self.password = password or os.environ["CDSE_PASSWORD"]
        self.http = requests.Session()
        # the catalogue rate-limits hard (429); back off and retry
        self.http.mount("https://", HTTPAdapter(max_retries=Retry(
            total=8, backoff_factor=5, status_forcelist=[429, 500, 502, 503, 504],
            allowed_methods=None)))
        self._token, self._expiry = None, 0.0

    def token(self) -> str:
        if self._token is None or time.time() > self._expiry - 60:
            r = self.http.post(TOKEN_URL, data={"grant_type": "password", "client_id": "cdse-public",
                                                "username": self.username,
                                                "password": self.password}, timeout=60)
            r.raise_for_status()
            j = r.json()
            self._token, self._expiry = j["access_token"], time.time() + j["expires_in"]
        return self._token

    def get(self, url: str, **kw) -> requests.Response:
        r = self.http.get(url, headers={"Authorization": f"Bearer {self.token()}"},
                          timeout=kw.pop("timeout", 120), **kw)
        r.raise_for_status()
        return r


def _attr(product: dict, name: str):
    for a in product.get("Attributes", []):
        if a.get("Name") == name:
            return a.get("Value")
    return None


def search_l2a(http: requests.Session, bbox: list[float], day: str, window_days: int = 0) -> list[dict]:
    lo, la, ro, ta = bbox
    poly = f"POLYGON(({lo} {la},{ro} {la},{ro} {ta},{lo} {ta},{lo} {la}))"
    d0 = date.fromisoformat(day) - timedelta(days=window_days)
    d1 = date.fromisoformat(day) + timedelta(days=window_days + 1)
    flt = ("Collection/Name eq 'SENTINEL-2' and "
           "Attributes/OData.CSC.StringAttribute/any(att:att/Name eq 'productType' and "
           "att/OData.CSC.StringAttribute/Value eq 'S2MSI2A') and "
           f"OData.CSC.Intersects(area=geography'SRID=4326;{poly}') and "
           f"ContentDate/Start ge {d0}T00:00:00.000Z and ContentDate/Start lt {d1}T00:00:00.000Z")
    r = http.get(CATALOGUE, params={"$filter": flt, "$expand": "Attributes", "$top": 50},
                 timeout=120)
    r.raise_for_status()
    return r.json().get("value", [])


def _contains(footprint_wkt: str, bbox: list[float]) -> bool:
    from shapely import wkt
    from shapely.geometry import box
    geom = wkt.loads(re.sub(r"^geography'SRID=4326;|'$", "", footprint_wkt))
    return geom.contains(box(*bbox))


def choose_product(products: list[dict], bbox: list[float]) -> dict | None:
    cands = []
    for p in products:
        try:
            baseline = float(_attr(p, "processorVersion") or 0)
        except ValueError:
            baseline = 0.0
        if baseline < MIN_BASELINE:
            continue
        full = _contains(p["Footprint"], bbox) if p.get("Footprint") else False
        cloud = float(_attr(p, "cloudCover") or 100)
        cands.append((not full, -baseline, cloud, p["Name"], p))
    if not cands:
        return None
    cands.sort(key=lambda c: c[:4])
    best = cands[0][-1]
    best["_covers_chip"] = not cands[0][0]
    return best


def _nodes(sess: Session, path: str) -> list[str]:
    return [n["Name"] for n in sess.get(f"{ZIPPER}{path}/Nodes").json()["result"]]


def fetch_granule_files(sess: Session, product: dict, out: Path) -> dict[str, Path]:
    pid, name = product["Id"], product["Name"]
    base = f"({pid})/Nodes({name})/Nodes(GRANULE)"
    granule = _nodes(sess, base)[0]
    gpath = f"{base}/Nodes({granule})"
    r20 = f"{gpath}/Nodes(IMG_DATA)/Nodes(R20m)"
    files = {}
    for fname in _nodes(sess, r20):
        for key in ("AOT_20m", "SCL_20m"):
            if fname.endswith(f"{key}.jp2"):
                files[key] = f"{r20}/Nodes({fname})"
    files["MTD_TL"] = f"{gpath}/Nodes(MTD_TL.xml)"
    local = {}
    for key, path in files.items():
        dest = out / Path(path.split("Nodes(")[-1].rstrip(")")).name
        dest.write_bytes(sess.get(f"{ZIPPER}{path}/$value").content)
        local[key] = dest
    return local


def mean_sun_zenith(mtd_tl: Path) -> float:
    root = ET.parse(mtd_tl).getroot()
    for el in root.iter():
        if el.tag.endswith("Mean_Sun_Angle"):
            return float(el.find("ZENITH_ANGLE").text)
    raise ValueError(f"no Mean_Sun_Angle in {mtd_tl}")


def resample_to_chip(src_path: Path, chip_path: str, dest: Path, nearest: bool) -> None:
    import rasterio
    from rasterio.warp import Resampling, reproject
    with rasterio.open(chip_path) as chip:
        prof = chip.profile.copy()
        out = np.zeros((chip.height, chip.width), np.uint16 if not nearest else np.uint8)
        with rasterio.open(src_path) as src:
            reproject(source=rasterio.band(src, 1), destination=out, dst_transform=chip.transform,
                      dst_crs=chip.crs,
                      resampling=Resampling.nearest if nearest else Resampling.bilinear)
    prof.update(count=1, dtype=out.dtype, nodata=0)
    with rasterio.open(dest, "w", **prof) as d:
        d.write(out, 1)


def fetch_for_tiles(index_rows: list[dict], raw_dir: Path, window_days: int = 0,
                    sess: Session | None = None) -> list[dict]:
    """Fetch L2A layers for each chip; returns one status dict per chip."""
    sess = sess or Session()
    status = []
    for row in index_rows:
        out = Path(raw_dir) / "l2a" / row["tile_id"]
        if (out / "meta.json").exists():
            status.append({"tile_id": row["tile_id"], "status": "cached",
                           **json.loads((out / "meta.json").read_text())})
            continue
        try:
            status.append(_fetch_one(sess, row, out, window_days))
        except Exception as e:  # network errors etc.: record and move on, rerun retries it
            status.append({"tile_id": row["tile_id"], "status": "failed", "error": repr(e)})
    return status


def _fetch_one(sess: Session, row: dict, out: Path, window_days: int) -> dict:
    prods = search_l2a(sess.http, row["bbox"], row["date"], window_days)
    best = choose_product(prods, row["bbox"])
    if best is None:
        return {"tile_id": row["tile_id"], "status": "no_collection1_l2a",
                "n_found": len(prods)}
    out.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory() as tmp:
        files = fetch_granule_files(sess, best, Path(tmp))
        resample_to_chip(files["AOT_20m"], row["image_path"], out / "aot.tif", nearest=False)
        resample_to_chip(files["SCL_20m"], row["image_path"], out / "scl.tif", nearest=True)
        sza = mean_sun_zenith(files["MTD_TL"])
    meta = {"product_id": best["Name"].removesuffix(".SAFE"),
            "processing_baseline": _attr(best, "processorVersion"),
            "covers_chip": best["_covers_chip"], "mean_sun_zenith": sza,
            "sensing_start": best.get("ContentDate", {}).get("Start"), "source": "cdse"}
    (out / "meta.json").write_text(json.dumps(meta, indent=2))
    return {"tile_id": row["tile_id"], "status": "ok", **meta}
