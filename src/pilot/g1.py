"""Pilot table and gate G1 (plan 1.10, analysis plan v1), from the units pilot.run writes.

Scores: mAP50 (detection) or mIoU (segmentation) per bin, for FP32, static PTQ and the oracle.
  gap(bin)  = FP32 - static PTQ        gain(bin) = oracle - static PTQ
G1, per bit-width (and here per granularity, calibrator and SAR family), all in the worst-shift
bin w against the clean bin c:
  1. gain(w) has a CI excluding 0 and closes >= min_share of gap(w)
  2. gap growth gap(w) - gap(c) has a CI excluding 0
  3. shift-attributable gain gain(w) - gain(c) has a CI excluding 0
CIs: seeds combined as the mean of per-seed differences, two-level bootstrap (seeds, then
images within each bin), 10,000 resamples, fixed seed. Detection resamples images and recomputes
mAP (predictions fixed), so no per-image score is needed. Images are paired across conditions
within a bin; bins are resampled independently. One set of draws serves every condition and
contrast, so each contrast is a linear combination of per-(condition, bin) bootstrap values.
"""
from __future__ import annotations

import json
import pickle
from pathlib import Path

import numpy as np
import pandas as pd

from common.config import REPO_ROOT
from eval import detection

from . import run as prun

CHUNK = 1024


# ------------------------------------------------------------------------------ scorers
class DetScorer:
    """mAP50 of any multiset of images (weights = how often each image is drawn). Matching is
    per image, so each detection's TP flag is fixed and only the weights change.

    AP only needs precision and recall at the true positives: recall changes only there, and a
    false positive never has higher precision than the true positive before it. So for every TP
    k (in global score order) F[i, k] counts image i's false positives ranked above it and
    T[i, k] its true positives up to it; a weight row w gives cumulative TP and FP as w @ T and
    w @ F, which is exact and fast for 10,000 resamples."""

    def __init__(self, preds: list[dict], gts: list[dict]):
        self.preds, self.gts = preds, gts
        self.n = len(preds)
        img, sc, tp = [], [], []
        self.n_gt = np.zeros(self.n)
        for i, (p, g) in enumerate(zip(preds, gts)):
            keep = np.asarray(p["labels"]).reshape(-1) == 0
            s = np.asarray(p["scores"]).reshape(-1)[keep]
            b = np.asarray(p["boxes"]).reshape(-1, 4)[keep]
            gb = np.asarray(g["boxes"]).reshape(-1, 4)
            self.n_gt[i] = len(gb)
            img.append(np.full(len(s), i))
            sc.append(s)
            tp.append(detection.match_image(b, s, gb, 0.5))
        sc = np.concatenate(sc) if sc else np.zeros(0)
        order = np.argsort(-sc, kind="stable")
        img = np.concatenate(img).astype(int)[order] if img else np.zeros(0, int)
        is_tp = np.concatenate(tp)[order] if tp else np.zeros(0, bool)
        pos = np.arange(len(img))
        tp_pos = pos[is_tp]
        self.F = np.zeros((self.n, len(tp_pos)))
        self.T = np.zeros((self.n, len(tp_pos)))
        for i in range(self.n):
            mine = img == i
            self.F[i] = np.searchsorted(pos[mine & ~is_tp], tp_pos)
            self.T[i] = np.searchsorted(pos[mine & is_tp], tp_pos, side="right")

    def score(self, ix=None) -> dict:
        ix = np.arange(self.n) if ix is None else np.asarray(ix)
        r = detection.evaluate([self.preds[i] for i in ix], [self.gts[i] for i in ix], classes=[0])
        return {"mAP50": r["mAP50"], "mAP50_95": r["mAP50_95"], "n_tiles": int(len(ix))}

    def boot(self, W: np.ndarray) -> np.ndarray:
        """mAP50 for each row of W (B, n) of image weights."""
        W = np.asarray(W, float)
        ngt = W @ self.n_gt
        out = np.where(ngt > 0, 0.0, np.nan)
        if self.T.shape[1] == 0:
            return out
        rs = np.linspace(0, 1, 101)
        for s in range(0, len(W), CHUNK):
            ctp, cfp = W[s:s + CHUNK] @ self.T, W[s:s + CHUNK] @ self.F
            prec = ctp / np.maximum(ctp + cfp, 1e-12)
            prec = np.maximum.accumulate(prec[:, ::-1], 1)[:, ::-1]
            rec = ctp / np.maximum(ngt[s:s + CHUNK], 1e-12)[:, None]
            for r in range(len(ctp)):
                if ngt[s + r] == 0:
                    continue
                idx = np.searchsorted(rec[r], rs, side="left")
                out[s + r] = np.mean(np.where(idx < prec.shape[1],
                                              prec[r, np.minimum(idx, prec.shape[1] - 1)], 0.0))
        return out


class SegScorer:
    """mIoU of the summed confusion matrices of any multiset of tiles."""

    def __init__(self, cm: np.ndarray):
        self.cm = np.asarray(cm, np.int64)
        self.n = len(self.cm)

    @staticmethod
    def _miou(m: np.ndarray) -> np.ndarray:
        tp = np.diagonal(m, axis1=-2, axis2=-1).astype(float)
        denom = m.sum(-2) + m.sum(-1) - tp
        iou = np.where(denom > 0, tp / np.maximum(denom, 1), np.nan)
        with np.errstate(all="ignore"):
            return np.nanmean(iou, -1)

    def score(self, ix=None) -> dict:
        ix = np.arange(self.n) if ix is None else np.asarray(ix)
        return {"mIoU": float(self._miou(self.cm[ix].sum(0))), "n_tiles": int(len(ix))}

    def boot(self, W: np.ndarray) -> np.ndarray:
        C = self.cm.shape[-1]
        flat = self.cm.reshape(self.n, -1).astype(float)
        return self._miou((W.astype(float) @ flat).reshape(len(W), C, C))


# ------------------------------------------------------------------------------ loading
def _load(path: Path):
    with open(path, "rb") as f:
        return pickle.load(f)


def _align(units: dict, order: list[str]) -> dict:
    """Reorder units to the test tile order; tiles absent from units (unbinned) become None."""
    pos = {t: i for i, t in enumerate(units["tile_id"])}
    key = "preds" if "preds" in units else "cm"
    vals = units[key]
    return {"tile_id": order, key: [vals[pos[t]] if t in pos else None for t in order]}


def load_units(dataset: str, runs_dir: Path, cfg: dict) -> dict:
    """{seed: {condition key: units aligned to the FP32 tile order}} for every finished record.
    Condition keys: "fp32", "<bits>|<gran>|static_<cal>", "<bits>|<gran>|oracle_<cal>|<column>"."""
    runs_dir = Path(runs_dir)
    out: dict[int, dict] = {}
    for rec_path in sorted(runs_dir.glob("pilot__*/record.json")):
        rec = json.loads(rec_path.read_text())
        i = rec["id"]
        if i["dataset"] != dataset or rec.get("status") != "done":
            continue
        units = _load(rec_path.parent / rec["artifacts"]["units"])
        out.setdefault(int(i["train_seed"]), {})[(i["bits"], i["granularity"], i["condition"])] = units
    aligned: dict[int, dict] = {}
    for seed, conds in out.items():
        if ("fp32", "na", "fp32") not in conds:
            continue
        order = conds[("fp32", "na", "fp32")]["tile_id"]
        a = {"fp32": _align(conds[("fp32", "na", "fp32")], order)}
        for (bits, gran, cond), u in conds.items():
            if cond.startswith("static_"):
                a[f"{bits}|{gran}|{cond}"] = _align(u, order)
            elif cond.startswith("oracle_"):
                for col, uc in u.items():
                    a[f"{bits}|{gran}|{cond}|{col}"] = _align(uc, order)
        aligned[seed] = a
    return aligned


def test_bins(dataset: str, data_cfg: dict, order: list[str], columns: list[str]) -> dict:
    """{column: {label: positions in `order`}} from the committed bins (tiles.parquet)."""
    from train import data as tdata
    table = tdata.tile_table(dataset, data_cfg).set_index("tile_id").loc[order].reset_index()
    return {c: prun.bin_groups(table, c) for c in columns}


def pooled_bins(groups: dict[str, np.ndarray]) -> dict[str, np.ndarray]:
    """SAR bins come per inshore/offshore family. 'pooled|k' joins bin k of every family that
    has the full number of bins (SSDD's unsplit inshore group is left out), so G1 can also be
    judged on one worst-shift bin per dataset. Each tile keeps its own family bin's oracle."""
    fams: dict[str, dict[int, np.ndarray]] = {}
    for label, ix in groups.items():
        fam, k = family_of(label)
        fams.setdefault(fam, {})[k] = ix
    if len(fams) < 2:
        return {}
    full = max(len(v) for v in fams.values())
    keep = [v for v in fams.values() if len(v) == full]
    if len(keep) < 2:
        return {}
    return {f"pooled|{k}": np.sort(np.concatenate([v[k] for v in keep])) for k in range(full)}


def family_of(label: str) -> tuple[str, int]:
    """'all|offshore|2' -> ('all|offshore', 2); '3' -> ('all', 3)."""
    fam, _, idx = label.rpartition("|")
    return (fam or "all"), int(idx)


def deciding_family(wanted: str | None, fams: dict[str, dict]) -> str | None:
    """The family whose primary rows decide G1, or None when every family decides: the
    configured one if it has a worst and a clean bin (SSDD has no pooled bins, for one)."""
    return wanted if wanted in {f for f, by_idx in fams.items() if len(by_idx) >= 2} else None


# ------------------------------------------------------------------------------ analysis
def analyse(dataset: str, cfg: dict, runs_dir: Path, data_cfg: dict | None = None,
            out_dir: Path | None = None) -> dict:
    from train import data as tdata
    from train import run as trun
    runs_dir = Path(runs_dir)
    data_cfg = data_cfg or trun.load_cfgs(dataset)[1]
    kind = tdata.kind(dataset)
    task = prun.task(dataset)
    metric = cfg["metric"][task]
    units = load_units(dataset, runs_dir, cfg)
    if not units:
        raise FileNotFoundError(f"no finished pilot FP32 records for {dataset} in {runs_dir}")
    seeds = sorted(units)
    order = units[seeds[0]]["fp32"]["tile_id"]
    if any(units[s]["fp32"]["tile_id"] != order for s in seeds):
        raise ValueError("seeds were scored on different test tiles")
    columns = cfg["bin_columns"][kind]
    bins = test_bins(dataset, data_cfg, order, columns)
    for col in columns:
        bins[col].update(pooled_bins(bins[col]))
    gts = _load(runs_dir / "pilot_gt" / f"{dataset}.pkl") if task == "detect" else None
    if gts is not None:
        pos = {t: i for i, t in enumerate(gts["tile_id"])}
        gt_list = [gts["gts"][pos[t]] for t in order]

    def scorer(u: dict, ix) -> object:
        if task == "detect":
            return DetScorer([u["preds"][i] for i in ix], [gt_list[i] for i in ix])
        return SegScorer(np.stack([u["cm"][i] for i in ix]))

    combos = [(prun.BITS_NAME[b], g, c) for b, g, c in prun.conditions(cfg)]
    g1cfg = cfg["g1"]
    B = int(g1cfg["n_boot"])
    rng = np.random.default_rng(int(g1cfg["boot_seed"]))
    S = len(seeds)
    picks = rng.integers(0, S, size=(B, S))           # level 1: seeds with replacement

    rows, boots = [], {}
    for col in columns:
        for label, ix in sorted(bins[col].items()):
            # level 2: one independent image draw per (replicate, seed slot) for this bin,
            # shared by every condition so they stay paired
            draws = [rng.integers(0, len(ix), size=(B, len(ix))) for _ in range(S)]
            W = [np.stack([np.bincount(d, minlength=len(ix)) for d in dj]) for dj in draws]
            conds = {"fp32": "fp32"}
            for bits, gran, cal in combos:
                conds[f"{bits}|{gran}|static_{cal}"] = f"{bits}|{gran}|static_{cal}"
                conds[f"{bits}|{gran}|oracle_{cal}"] = f"{bits}|{gran}|oracle_{cal}|{col}"
            for name, key in conds.items():
                if any(key not in units[s] for s in seeds):
                    continue
                per_seed = {s: scorer(units[s][key], ix) for s in seeds}
                point = {s: per_seed[s].score() for s in seeds}
                vals = np.zeros(B)
                for j in range(S):
                    for si, s in enumerate(seeds):
                        r = np.where(picks[:, j] == si)[0]
                        if len(r):
                            vals[r] += per_seed[s].boot(W[j][r])
                boots[(col, label, name)] = vals / S
                fam, b = family_of(label)
                rows.append({"dataset": dataset, "column": col, "family": fam, "bin": b,
                             "label": label, "condition": name, "n_tiles": len(ix),
                             "n_seeds": S, metric: float(np.mean([p[metric] for p in point.values()])),
                             **({"mAP50_95": float(np.mean([p["mAP50_95"] for p in point.values()]))}
                                if task == "detect" else {}),
                             **{f"{metric}_seed{s}": point[s][metric] for s in seeds}})
    table = pd.DataFrame(rows)

    def val(col, label, name):
        r = table[(table.column == col) & (table.label == label) & (table.condition == name)]
        return float(r[metric].iloc[0]) if len(r) else float("nan")

    def ci(terms):
        """terms: [(coef, col, label, condition)] -> point (mean of per-seed values) and CI."""
        if any((c, l, n) not in boots for _, c, l, n in terms):
            return None
        v = sum(k * boots[(c, l, n)] for k, c, l, n in terms)
        point = sum(k * val(c, l, n) for k, c, l, n in terms)
        lvl = float(g1cfg["level"])
        lo, hi = np.nanquantile(v, [(1 - lvl) / 2, (1 + lvl) / 2])
        return {"point": point, "lo": float(lo), "hi": float(hi),
                "excludes_zero": bool(lo > 0 or hi < 0), "positive": bool(lo > 0)}

    # gaps and gains per bin, added to the table
    extra = []
    for (col, label), grp in table.groupby(["column", "label"]):
        f = val(col, label, "fp32")
        for bits, gran, cal in combos:
            st, orc = val(col, label, f"{bits}|{gran}|static_{cal}"), val(col, label, f"{bits}|{gran}|oracle_{cal}")
            gap, gain = f - st, orc - st
            extra.append({"column": col, "label": label, "bits": bits, "granularity": gran,
                          "calibrator": cal, "fp32": f, "static": st, "oracle": orc, "gap": gap,
                          "gain": gain, "share": gain / gap if gap > 0 else float("nan")})
    summary = pd.DataFrame(extra)
    if len(summary):
        summary.insert(0, "dataset", dataset)
        summary[["family", "bin"]] = summary["label"].apply(lambda l: pd.Series(family_of(l)))

    gcol = cfg["g1_column"][kind]
    g1 = []
    fams = {}
    for label in bins.get(gcol, {}):
        fam, b = family_of(label)
        fams.setdefault(fam, {})[b] = label
    deciding = deciding_family(g1cfg.get("deciding_family", {}).get(kind), fams)
    for fam, by_idx in sorted(fams.items()):
        if len(by_idx) < 2:
            continue
        w, c = by_idx[max(by_idx)], by_idx[min(by_idx)]
        for bits, gran, cal in combos:
            st, orc = f"{bits}|{gran}|static_{cal}", f"{bits}|{gran}|oracle_{cal}"
            gain_w = ci([(1, gcol, w, orc), (-1, gcol, w, st)])
            gap_w = ci([(1, gcol, w, "fp32"), (-1, gcol, w, st)])
            growth = ci([(1, gcol, w, "fp32"), (-1, gcol, w, st), (-1, gcol, c, "fp32"), (1, gcol, c, st)])
            shift_gain = ci([(1, gcol, w, orc), (-1, gcol, w, st), (-1, gcol, c, orc), (1, gcol, c, st)])
            if None in (gain_w, gap_w, growth, shift_gain):
                continue
            share = gain_w["point"] / gap_w["point"] if gap_w["point"] > 0 else float("nan")
            checks = {"gain_ci_excludes_zero": gain_w["positive"],
                      "share_at_least_min": bool(share >= float(g1cfg["min_share"])),
                      "gap_growth_ci_excludes_zero": growth["positive"],
                      "shift_gain_ci_excludes_zero": shift_gain["positive"]}
            g1.append({"dataset": dataset, "column": gcol, "family": fam, "worst": w, "clean": c,
                       "bits": bits, "granularity": gran, "calibrator": cal, "metric": metric,
                       "n_seeds": S, "seeds": seeds, "gain_worst": gain_w, "gap_worst": gap_w,
                       "share": share, "gap_growth": growth, "shift_gain": shift_gain,
                       "checks": checks, "go": bool(all(checks.values())),
                       "primary": gran == "per_tensor" and cal == "mse"
                       and deciding in (None, fam),
                       "provisional": S < len(cfg["seeds"])})

    out_dir = Path(out_dir or runs_dir / "pilot_g1" / dataset)
    out_dir.mkdir(parents=True, exist_ok=True)
    table.to_csv(out_dir / "pilot_scores.csv", index=False, lineterminator="\n")
    summary.to_csv(out_dir / "pilot_table.csv", index=False, lineterminator="\n")
    (out_dir / "g1.json").write_text(json.dumps(g1, indent=1, default=float))
    (out_dir / "g1.md").write_text(note(dataset, g1, metric))
    plot(summary, out_dir, metric)
    return {"scores": table, "table": summary, "g1": g1, "out_dir": out_dir}


def note(dataset: str, g1: list[dict], metric: str) -> str:
    lines = [f"# G1 note: {dataset}", "",
             f"Score: {metric}. Worst-shift bin against the clean bin; CIs are 95% two-level "
             "bootstrap (seeds, then images). Go needs all four checks. Primary rows (*): "
             "per-tensor (the deployable granularity) with the MSE calibrator (the main static "
             "baseline), in the deciding family (pooled for SAR when it exists); the rest "
             "are reported alongside.", "",
             "| family | bits | granularity | calibrator | gap(worst) | gain(worst) [CI] | share "
             "| gap growth [CI] | shift gain [CI] | go |", "|" + "---|" * 10]
    f = lambda d: f"{d['point']:+.4f} [{d['lo']:+.4f}, {d['hi']:+.4f}]"
    for r in sorted(g1, key=lambda r: (not r["primary"], r["family"], r["bits"])):
        lines.append(f"| {r['family']}{' *' if r['primary'] else ''} | {r['bits']} | {r['granularity']} | {r['calibrator']} | "
                     f"{r['gap_worst']['point']:+.4f} | {f(r['gain_worst'])} | {r['share']:.2f} | "
                     f"{f(r['gap_growth'])} | {f(r['shift_gain'])} | "
                     f"{'GO' if r['go'] else 'no-go'}{' (provisional)' if r['provisional'] else ''} |")
    if g1 and g1[0]["provisional"]:
        lines += ["", f"Provisional: {g1[0]['n_seeds']} of the planned seeds scored."]
    return "\n".join(lines) + "\n"


def plot(summary: pd.DataFrame, out_dir: Path, metric: str) -> None:
    """Accuracy against severity: FP32, static PTQ and oracle per bin column and family."""
    if summary.empty:
        return
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    for (col, fam, bits, gran, cal), g in summary.groupby(
            ["column", "family", "bits", "granularity", "calibrator"]):
        g = g.sort_values("bin")
        fig, ax = plt.subplots(figsize=(4.5, 3.2))
        for name, style in (("fp32", "k-o"), ("static", "C3-s"), ("oracle", "C0-^")):
            ax.plot(g["bin"], g[name], style, label=name)
        ax.set_xlabel(f"{col} (0 = clean)")
        ax.set_ylabel(metric)
        ax.set_xticks(g["bin"])
        ax.set_title(f"{fam} {bits} {gran} {cal}", fontsize=9)
        ax.legend(fontsize=8)
        fig.tight_layout()
        safe = f"{col}_{fam}_{bits}_{gran}_{cal}".replace("|", "-")
        fig.savefig(out_dir / f"severity_{safe}.png", dpi=120)
        plt.close(fig)
