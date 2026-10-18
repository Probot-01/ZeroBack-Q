"""Dataset registry: each dataset gives an index (one row per tile) and a per-tile annotator."""
from __future__ import annotations

from . import cloudsen12, sar, sen1floods11

# kind: "optical" (AOT + sun-angle bins) or "sar" (clutter x inshore/offshore bins)
REGISTRY = {
    "sen1floods11": {"kind": "optical", "index": sen1floods11.index,
                     "annotate": sen1floods11.annotate, "stratum": "water_fraction",
                     "read_image": lambda row, cfg: sen1floods11.read_image(row)},
    "cloudsen12": {"kind": "optical", "index": cloudsen12.index,
                   "annotate": cloudsen12.annotate, "stratum": "cloud_fraction",
                   "read_image": cloudsen12.read_image},
    "ssdd": {"kind": "sar", "index": sar.index_ssdd, "annotate": sar.annotate,
             "stratum": "inshore", "read_image": lambda row, cfg: sar.read_gray(row["image_path"])},
    "hrsid": {"kind": "sar", "index": sar.index_hrsid, "annotate": sar.annotate,
              "stratum": "inshore", "read_image": lambda row, cfg: sar.read_gray(row["image_path"])},
}

# Official split names per dataset, mapped to the roles the plan uses.
SPLIT_ROLES = {
    "sen1floods11": {"train": "train", "valid": "official_val", "test": "test",
                     "bolivia": "official_holdout"},
    "cloudsen12": {"train": "train", "val": "official_val", "test": "test"},
    "ssdd": {"train": "train", "test": "test"},
    "hrsid": {"train": "train", "test": "test"},
}


def get(name: str) -> dict:
    if name not in REGISTRY:
        raise KeyError(f"unknown dataset {name!r}; choose from {sorted(REGISTRY)}")
    return REGISTRY[name]
