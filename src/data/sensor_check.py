"""Does SSDD / HRSID record the sensor per image? (plan 1.2, methodology v2 section 4)

Looks through every field of the annotation files for sensor-like keys (sensor, satellite,
platform, mission, source, resolution, spacing, polarisation). The answer is yes only if a
sensor field is filled for every image. If not, it reports whether pixel spacing is recorded,
which the methodology names as the fallback for inferring the sensor.
"""
from __future__ import annotations

import json
import re
from collections import Counter
from pathlib import Path

import pandas as pd

SENSOR_KEYS = re.compile(r"sensor|satellite|platform|mission|source|database", re.I)
SPACING_KEYS = re.compile(r"resolution|spacing|pixel|gsd", re.I)
POL_KEYS = re.compile(r"polari[sz]ation|pol\b", re.I)


def _scan_keys(records: list[dict]) -> dict:
    keys = Counter()
    values: dict[str, Counter] = {}
    for rec in records:
        for k, v in rec.items():
            if v in (None, "", "Unknown", "unknown"):
                continue
            keys[k] += 1
            values.setdefault(k, Counter())[str(v)[:40]] += 1
    return {"keys": dict(keys), "examples": {k: dict(c.most_common(5)) for k, c in values.items()}}


def check(dataset: str, index: pd.DataFrame, raw_dir: Path) -> dict:
    n = len(index)
    if dataset == "ssdd":
        records = [json.loads(s) for s in index["voc_fields"]]
    elif dataset == "hrsid":
        records = []
        for js in sorted(Path(raw_dir).rglob("*.json")):
            coco = json.loads(js.read_text())
            records += [{k: v for k, v in im.items() if k not in ("id", "file_name")}
                        for im in coco.get("images", [])]
            if coco.get("info"):
                records.append({f"info.{k}": v for k, v in coco["info"].items()})
    else:
        raise ValueError(dataset)
    scan = _scan_keys(records)
    sensor_keys = [k for k in scan["keys"] if SENSOR_KEYS.search(k)]
    spacing_keys = [k for k in scan["keys"] if SPACING_KEYS.search(k)]
    full = [k for k in sensor_keys if scan["keys"][k] >= n]
    return {
        "dataset": dataset, "n_images": n,
        "sensor_recorded_per_image": "yes" if full else "no",
        "sensor_fields": {k: scan["keys"][k] for k in sensor_keys},
        "pixel_spacing_fields": {k: scan["keys"][k] for k in spacing_keys},
        "polarisation_fields": [k for k in scan["keys"] if POL_KEYS.search(k)],
        "all_fields": scan["keys"], "examples": scan["examples"],
        "next_step": ("within-sensor bins" if full else
                      "infer sensor from pixel spacing" if spacing_keys else
                      "bin per dataset and report the clutter-sensor confound (methodology v2 §4)"),
    }
