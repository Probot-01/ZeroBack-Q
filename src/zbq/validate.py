"""ZeroBack-Q on validation streams: gate G7 and the eta = 0 check (plan 1.12).

Validation streams only (role val_stream, never trained on, P20). For each registered FP32
checkpoint and each (bits, granularity), with the static MSE PTQ calibrated on calib_ids.json:

  static   static PTQ scored on the clean validation tiles
  eta0     ZeroBack-Q with eta = 0 (init "rule", as decided 2026-10-18) over the clean tiles
           in orbit-like order. Must equal static PTQ with ZeroBack-Q's launch parameters, tile
           for tile, and never move them: the methodology's "eta = 0 reproduces static PTQ
           exactly". (Started from the MSE parameters instead, the drift guard would walk them
           toward the rule's after the warm-up, even at eta = 0.)
  zbq      ZeroBack-Q (Table 3 settings, init "rule") on the per-bin clean streams: the
           orbit-like order and 4 seeded shuffles (Algorithm 2, P19), run as 5 streams side by
           side from the same ground state
  playback ZeroBack-Q on one long stream of every validation tile (seeded order): per-tile
           scale trajectories for the demo, scored per tile

Clean tiles = bin 0 of the G1 column on the validation stream in the deciding family (pooled
for SAR where it exists), as for G1. G7 asks whether ZeroBack-Q is no worse than static PTQ on
clean tiles: the CI of zbq - static (orderings averaged per seed; seeds, then images, as the
analysis plan) must not lie wholly below 0.

runs/<run_id>/units.pkl, as pilot.run:
  static, eta0  {"tile_id", "preds" | "cm"} (+ "equal", "params_fixed" for eta0)
  zbq           {"streams": {name: {"tile_id", "preds" | "cm"}}}
  playback      {"tile_id", "bin", "preds" | "cm", "scale": {quantizer: [mean scale per tile]}}
"""
from __future__ import annotations

import copy
import json
from dataclasses import fields
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from common.config import REPO_ROOT, load_config, resolve
from pilot import g1 as pg1
from pilot import run as prun
from quant.qmodel import QuantModel
from streams import generate as sg
from train import data as tdata
from train import run as trun

from .attach import attach
from .core import ZBQConfig

DEFAULT_CONFIG = REPO_ROOT / "configs" / "g7" / "default.yaml"
ROLE = "val_stream"


def load_cfg(path: str | Path | None = None) -> dict:
    return load_config(resolve(path) if path else DEFAULT_CONFIG)


def zbq_config(cfg: dict, **over) -> ZBQConfig:
    names = {f.name for f in fields(ZBQConfig)}
    return ZBQConfig(**{k: v for k, v in {**cfg["zbq"], **over}.items() if k in names})


def run_id_fields(dataset: str, arch: str, seed: int, bits: str, gran: str, cond: str) -> dict:
    return {**prun.run_id_fields(dataset, arch, seed, bits, gran, cond), "experiment": "g7"}


def clean_tiles(val: pd.DataFrame, dataset: str, cfg: dict) -> tuple[str, list[str]]:
    """(label, tile ids) of the clean validation bin in the deciding family."""
    kind = tdata.kind(dataset)
    groups = prun.bin_groups(val, cfg["g1_column"][kind])
    groups.update(pg1.pooled_bins(groups))
    fams: dict[str, dict] = {}
    for label in groups:
        fam, b = pg1.family_of(label)
        fams.setdefault(fam, {})[b] = label
    fam = pg1.deciding_family(cfg["deciding_family"].get(kind), fams)
    if fam is None:                    # no deciding family: every family with a clean/worst pair
        labels = [by[0] for by in fams.values() if len(by) >= 2 and 0 in by]
    else:
        labels = [fams[fam][min(fams[fam])]]
    ix = np.sort(np.concatenate([groups[l] for l in labels])) if labels else np.zeros(0, int)
    return "+".join(labels), val["tile_id"].iloc[ix].tolist()


# The variable each G1 bin column is built from (data/bins.py).
SHIFT_VARIABLE = {"bin_clutter": "clutter_cv", "bin_aot": "aot_mean", "bin_sza": "sza"}


def clean_streams(val: pd.DataFrame, ids: list[str], dataset: str, cfg: dict,
                  shift: str) -> list[dict]:
    """Orbit-like order plus the seeded shuffles of the clean tiles (per-bin streams). SAR has
    no time or place, so its orbit-like order is a ramp of the shift variable (generate.py)."""
    kind = tdata.kind(dataset)
    sub = val[val["tile_id"].isin(ids)].copy()
    if shift not in sub:
        tiles = pd.read_parquet(Path(cfg["_out_dir"]) / "tiles.parquet", columns=["tile_id", shift])
        sub = sub.merge(tiles, on="tile_id", how="left")
    sub["_clean"] = "clean"
    out = [s for s in sg.per_bin_streams(sub, "_clean", shift, kind, seeds=cfg["shuffle_seeds"])
           if s["kind"] == "per_bin" and "stress" not in s["name"]]
    return out


def _rows(val: pd.DataFrame, ids: list[str]) -> pd.DataFrame:
    return val.set_index("tile_id").loc[ids].reset_index()


def _deinterleave(units: dict, n: int) -> list[dict]:
    key = "preds" if "preds" in units else "cm"
    return [{"tile_id": units["tile_id"][k::n], key: units[key][k::n]} for k in range(n)]


def _scales(qm: QuantModel) -> dict:
    return {n: float(a.zbq.scale.mean()) for n, a in qm.quantizers().items() if a.zbq is not None}


def run_seed(dataset: str, seed: int, cfg: dict, runs_dir: Path, device: str = "cpu",
             data_cfg: dict | None = None) -> list[str]:
    runs_dir = Path(runs_dir)
    data_cfg = data_cfg or trun.load_cfgs(dataset)[1]
    model, meta = trun.checkpoint(dataset, seed, runs_dir)
    model = model.to(device).eval()
    arch = meta["meta"].get("arch_key", "na")
    table = tdata.tile_table(dataset, data_cfg)
    val = tdata.roles(table, ROLE).reset_index(drop=True)
    calib_ids = json.loads((Path(data_cfg["out_dir"]) / "calib_ids.json").read_text())["ids"]
    calib_rows = table.set_index("tile_id").loc[calib_ids].reset_index()
    label, ids = clean_tiles(val, dataset, cfg)
    if not ids:
        raise ValueError(f"{dataset}: no clean validation tiles")
    streams = clean_streams(val, ids, dataset, {**cfg, "_out_dir": data_cfg["out_dir"]},
                            SHIFT_VARIABLE[cfg["g1_column"][tdata.kind(dataset)]])
    S = len(streams)
    batch = cfg["batch"]
    rcfg = {**cfg, "dataset": dataset, "train_seed": seed, "clean_label": label}
    calib_in = prun.Inputs(dataset, calib_rows, meta, data_cfg, device, batch)
    clean_in = prun.Inputs(dataset, _rows(val, ids), meta, data_cfg, device, batch)
    example = next(iter(calib_in))[:1]
    task = prun.task(dataset)
    if task == "detect":
        gt = runs_dir / "g7_gt" / f"{dataset}.pkl"
        gt.parent.mkdir(parents=True, exist_ok=True)
        if not gt.exists():
            import pickle
            with open(gt, "wb") as f:
                pickle.dump(prun.ground_truth(dataset, val), f, protocol=4)
    out = []
    for bits in cfg["bits"]:
        for gran in cfg["granularity"]:
            bname = prun.BITS_NAME[bits]
            w = {c: prun._writer(run_id_fields(dataset, arch, seed, bname, gran, c), rcfg, runs_dir)
                 for c in ("static", "eta0", "zbq", "playback")}
            out += [rw.record.run_id for rw, _ in w.values()]
            if all(done for _, done in w.values()):
                continue
            qm = QuantModel(copy.deepcopy(model), bits=bits, per_channel=gran == "per_channel",
                            example=example).to(device)
            qm.calibrate(calib_in, cfg["calibrator"])
            static_params = {n: (a.scale.clone(), a.zero.clone())
                             for n, a in qm.quantizers().items()}
            static = prun.predict(qm, clean_in)
            rw, done = w["static"]
            if not done:
                rw.write()
                prun._save(rw, static, n_tiles=len(ids), clean_label=label)

            rw, done = w["eta0"]
            if not done:
                rw.write()
                # ZeroBack-Q's launch parameters come from its own rule (init "rule"), so the
                # reference is static PTQ with those parameters. One tile per forward on both
                # sides: batching alone moves float results.
                orbit = prun.Inputs(dataset, _rows(val, streams[0]["tile_ids"]), meta, data_cfg,
                                    device, 1)
                zs = attach(qm, calib_in, zbq_config(cfg, eta=0.0))
                launch = {n: (z.scale.flatten().float(), z.zero.flatten().float())
                          for n, z in zs.items()}
                zbq_state = {n: a.zbq for n, a in qm.quantizers().items()}
                qm.set_params(launch)
                qm.set_mode("static", weights=True)
                ref = prun.predict(qm, orbit)
                for n, a in qm.quantizers().items():
                    a.zbq = zbq_state[n]
                qm.set_mode("zbq", weights=True)
                u = prun.predict(qm, orbit)
                fixed = all(torch.equal(a.zbq.scale, a.zbq.scale0)
                            for a in qm.quantizers().values())
                key = "preds" if task == "detect" else "cm"
                equal = _units_equal(u[key], ref[key]) and u["tile_id"] == ref["tile_id"]
                u = pg1._align(u, static["tile_id"])
                prun._save(rw, {**u, "equal": equal, "params_fixed": fixed},
                           equal=equal, params_fixed=fixed, n_tiles=len(ids))
                _restore_static(qm, static_params)

            rw, done = w["zbq"]
            if not done:
                rw.write()
                attach(qm, calib_in, zbq_config(cfg), n_streams=S)
                L = streams[0]["length"]
                inter = [s["tile_ids"][i] for i in range(L) for s in streams]
                inp = prun.Inputs(dataset, _rows(val, inter), meta, data_cfg, device, batch * S)
                parts = _deinterleave(prun.predict(qm, inp), S)
                prun._save(rw, {"streams": {s["name"]: p for s, p in zip(streams, parts)}},
                           n_streams=S, stream_length=L, n_tiles=len(ids),
                           events=int(sum(len(a.zbq.log) for a in qm.quantizers().values())))
                _restore_static(qm, static_params)

            rw, done = w["playback"]
            if not done:
                rw.write()
                mixed = sg.mixed_stream(val, cfg["g1_column"][tdata.kind(dataset)],
                                        int(cfg["mixed_seed"]))
                attach(qm, calib_in, zbq_config(cfg))
                rows = _rows(val, mixed["tile_ids"])
                units, scales = {"tile_id": [], "bin": [str(b) for b in mixed["bins"]]}, {}
                key = None
                for i in range(len(rows)):
                    inp = prun.Inputs(dataset, rows.iloc[i:i + 1], meta, data_cfg, device, 1)
                    u = prun.predict(qm, inp)
                    key = "preds" if "preds" in u else "cm"
                    units["tile_id"] += u["tile_id"]
                    units.setdefault(key, []).extend(list(u[key]))
                    for n, v in _scales(qm).items():
                        scales.setdefault(n, []).append(v)
                if key == "cm":
                    units["cm"] = np.stack(units["cm"])
                units["scale"] = scales
                prun._save(rw, units, n_tiles=len(rows))
                _restore_static(qm, static_params)
            del qm
            if device.startswith("cuda"):
                torch.cuda.empty_cache()
    return out


def _restore_static(qm: QuantModel, params: dict) -> None:
    for a in qm.quantizers().values():
        a.zbq = None
    qm.set_params(params)
    qm.set_mode("static", weights=True)


def _units_equal(a: list, b: list) -> bool:
    if len(a) != len(b):
        return False
    for x, y in zip(a, b):
        if isinstance(x, dict):
            if any(not np.array_equal(np.asarray(x[k]), np.asarray(y[k])) for k in x):
                return False
        elif not np.array_equal(np.asarray(x), np.asarray(y)):
            return False
    return True


def registered_seeds(dataset: str, cfg: dict, runs_dir: Path) -> list[int]:
    return prun.registered_seeds(dataset, cfg, runs_dir)


def run(dataset: str, cfg: dict, seeds: list[int] | None = None,
        runs_dir: Path = REPO_ROOT / "runs", device: str = "cpu") -> list[str]:
    seeds = registered_seeds(dataset, cfg, runs_dir) if seeds is None else seeds
    if not seeds:
        raise FileNotFoundError(f"no registered FP32 checkpoint for {dataset} in {runs_dir}")
    ids = []
    for s in seeds:
        ids += run_seed(dataset, s, cfg, runs_dir, device)
    return ids


# ------------------------------------------------------------------------------ analysis
def load_records(dataset: str, runs_dir: Path) -> dict:
    """{(bits, granularity): {seed: {condition: units}}} for every finished g7 record."""
    out: dict = {}
    for rec_path in sorted(Path(runs_dir).glob("g7__*/record.json")):
        rec = json.loads(rec_path.read_text())
        i = rec["id"]
        if i["dataset"] != dataset or rec.get("status") != "done":
            continue
        u = pg1._load(rec_path.parent / rec["artifacts"]["units"])
        out.setdefault((i["bits"], i["granularity"]), {}).setdefault(
            int(i["train_seed"]), {})[i["condition"]] = (u, rec)
    return out


def analyse(dataset: str, cfg: dict, runs_dir: Path, out_dir: Path | None = None) -> dict:
    runs_dir = Path(runs_dir)
    task = prun.task(dataset)
    metric = cfg["metric"][task]
    recs = load_records(dataset, runs_dir)
    if not recs:
        raise FileNotFoundError(f"no finished g7 records for {dataset} in {runs_dir}")
    gts = pg1._load(runs_dir / "g7_gt" / f"{dataset}.pkl") if task == "detect" else None
    gpos = {t: i for i, t in enumerate(gts["tile_id"])} if gts else {}
    gcfg = cfg["g7"]
    B, lvl = int(gcfg["n_boot"]), float(gcfg["level"])
    t0 = int(cfg["zbq"].get("t0", 20))
    rows, playback = [], {}
    for (bits, gran), by_seed in sorted(recs.items()):
        seeds = sorted(s for s, c in by_seed.items() if {"static", "zbq"} <= set(c))
        if not seeds:
            continue
        order = by_seed[seeds[0]]["static"][0]["tile_id"]
        n = len(order)

        def scorer(u):
            u = pg1._align(u, order)
            if task == "detect":
                return pg1.DetScorer(u["preds"], [gts["gts"][gpos[t]] for t in order])
            return pg1.SegScorer(np.stack(u["cm"]))

        rng = np.random.default_rng(int(gcfg["boot_seed"]))
        S = len(seeds)
        picks = rng.integers(0, S, size=(B, S))
        W = [np.stack([np.bincount(d, minlength=n) for d in rng.integers(0, n, size=(B, n))])
             for _ in range(S)]
        vals, points, eta0 = np.zeros(B), [], []
        n_streams = length = None
        for si, s in enumerate(seeds):
            c = by_seed[s]
            st = scorer(c["static"][0])
            zs = [scorer(u) for u in c["zbq"][0]["streams"].values()]
            n_streams, length = len(zs), c["zbq"][1].get("stream_length")
            points.append(np.mean([z.score()[metric] for z in zs]) - st.score()[metric])
            for j in range(S):
                r = np.where(picks[:, j] == si)[0]
                if len(r):
                    vals[r] += np.mean([z.boot(W[j][r]) for z in zs], axis=0) - st.boot(W[j][r])
            if "eta0" in c:
                eta0.append(bool(c["eta0"][0]["equal"]) and bool(c["eta0"][0]["params_fixed"]))
            if "playback" in c and s == seeds[0]:
                playback[(bits, gran)] = c["playback"][0]
        vals /= S
        lo, hi = np.nanquantile(vals, [(1 - lvl) / 2, (1 + lvl) / 2])
        rows.append({"dataset": dataset, "bits": bits, "granularity": gran, "metric": metric,
                     "n_seeds": S, "seeds": seeds, "n_clean_tiles": n, "n_streams": n_streams,
                     "stream_length": length, "diff": float(np.mean(points)),
                     "lo": float(lo), "hi": float(hi), "no_worse": bool(hi >= 0),
                     "eta0_exact": bool(eta0) and all(eta0), "eta0_seeds": len(eta0),
                     "adaptation_limited": bool(length is not None and length <= t0),
                     "provisional": S < len(cfg["seeds"])})
    out_dir = Path(out_dir or runs_dir / "g7" / dataset)
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "g7.json").write_text(json.dumps(rows, indent=1, default=float))
    (out_dir / "g7.md").write_text(note(dataset, rows))
    for (bits, gran), u in playback.items():
        plot_playback(u, out_dir / f"playback_{bits}_{gran}.png", f"{dataset} {bits} {gran}")
    return {"g7": rows, "out_dir": out_dir}


def note(dataset: str, rows: list[dict]) -> str:
    passed = bool(rows) and all(r["no_worse"] and r["eta0_exact"] for r in rows)
    lines = [f"# G7 note: {dataset}", "",
             f"G7 {'passes' if passed else 'does not pass'}: ZeroBack-Q against static MSE PTQ on "
             "the clean validation tiles (orderings averaged per seed; 95% CI from a two-level "
             "bootstrap, seeds then images). No worse = the CI does not lie wholly below 0. "
             "eta = 0 exact = ZeroBack-Q at eta = 0 gives the same output as static PTQ with "
             "its launch parameters on every tile and never moves them.", "",
             "| bits | granularity | clean tiles | streams x length | ZBQ - static [CI] | no worse "
             "| eta = 0 exact |", "|" + "---|" * 7]
    for r in rows:
        flag = " (adaptation-limited)" if r["adaptation_limited"] else ""
        lines.append(f"| {r['bits']} | {r['granularity']} | {r['n_clean_tiles']} | "
                     f"{r['n_streams']} x {r['stream_length']}{flag} | {r['diff']:+.4f} "
                     f"[{r['lo']:+.4f}, {r['hi']:+.4f}] | {'yes' if r['no_worse'] else 'NO'} | "
                     f"{'yes' if r['eta0_exact'] else 'NO'} |")
    if any(r["adaptation_limited"] for r in rows):
        lines += ["", "Adaptation-limited: the clean stream is no longer than the warm-up T0, so "
                  "ZeroBack-Q never rescales on it and G7 is met trivially there."]
    if any(r["provisional"] for r in rows):
        lines += ["", "Provisional: fewer seeds than planned."]
    return "\n".join(lines) + "\n"


def plot_playback(u: dict, path: Path, title: str) -> None:
    """Scale relative to its first value, per quantizer, along the playback stream, with the
    tile's bin as a strip below. Three quantizers: first, middle and last."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    names = list(u["scale"])
    if not names:
        return
    pick = [names[0], names[len(names) // 2], names[-1]]
    fig, (ax, axb) = plt.subplots(2, 1, figsize=(8, 4), sharex=True,
                                  gridspec_kw={"height_ratios": [4, 1]})
    for n in pick:
        v = np.asarray(u["scale"][n])
        ax.plot(v / v[0], label=n, linewidth=1)
    ax.set_ylabel("scale / first")
    ax.legend(fontsize=7)
    ax.set_title(f"ZeroBack-Q playback: {title}")
    bins = u["bin"]
    labels = sorted(set(bins))
    axb.scatter(range(len(bins)), [labels.index(b) for b in bins], s=2)
    axb.set_yticks(range(len(labels)), labels, fontsize=6)
    axb.set_xlabel("tile in stream")
    fig.tight_layout()
    fig.savefig(path, dpi=110)
    plt.close(fig)
