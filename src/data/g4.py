"""G4: do the clutter bins track sea state, or mostly the sensor? (methodology v2 §9.1)

Label-free, on test images, before any evaluation. Reports how much of the clutter variance is
explained by the sensor (when recorded) and by image-format proxies for the sensor (image size,
mean brightness), and the sensor or size mix of each clutter bin. The keep / switch decision
(keep D3, or option B or C) is yours; this only provides the numbers.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy import stats


def eta_squared(values: pd.Series, groups: pd.Series) -> float:
    ok = values.notna() & groups.notna()
    v, g = values[ok], groups[ok]
    if g.nunique() < 2:
        return float("nan")
    grand = v.mean()
    between = sum(len(s) * (s.mean() - grand) ** 2 for _, s in v.groupby(g))
    total = ((v - grand) ** 2).sum()
    return float(between / total) if total > 0 else float("nan")


def report(df: pd.DataFrame) -> dict:
    test = df[df["role"] == "test"].copy()
    test["image_size"] = test["height"].astype(str) + "x" + test["width"].astype(str)
    out: dict = {"n_test": len(test), "decision": "pending (yours, before any evaluation)"}
    for side, sub in test.groupby(test["inshore"].map({True: "inshore", False: "offshore"})
                                  .fillna("unknown")):
        r = {"n": len(sub)}
        if sub["sensor"].notna().any():
            r["eta2_sensor"] = eta_squared(sub["clutter_cv"], sub["sensor"])
            kw = stats.kruskal(*[s.dropna() for _, s in sub.groupby("sensor")["clutter_cv"]]) \
                if sub["sensor"].nunique() > 1 else None
            r["kruskal_sensor_p"] = float(kw.pvalue) if kw else None
        r["eta2_image_size"] = eta_squared(sub["clutter_cv"], sub["image_size"])
        r["n_image_sizes"] = int(sub["image_size"].nunique())
        rho = stats.spearmanr(sub["clutter_cv"], sub["pixel_mean"], nan_policy="omit")
        r["spearman_clutter_vs_brightness"] = float(rho.statistic)
        if "bin_clutter" in sub:
            col = "sensor" if sub["sensor"].notna().any() else "image_size"
            r[f"bin_mix_by_{col}"] = pd.crosstab(sub["bin_clutter"], sub[col]) \
                .to_dict(orient="index")
        out[side] = r
    return out
