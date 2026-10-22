"""Fake-quant vs integer agreement on a fixed tile sample (plan 1.9, P17, gate G13).

  python -m quant.agreement --dataset hrsid [--seed 0] [--device cuda:0] [--runs-dir runs]

Static PTQ (INT8 per-tensor, calibrated on calib_ids.json) runs twice on the same fixed sample
of validation tiles: in the simulation (QuantModel, on --device) and on integer kernels in ONNX
Runtime (quant.integer, CPU). Three comparisons:

  layers   each convolution alone, fed the simulation's own input: QuantizeLinear codes vs the
           simulation's codes, and the integer convolution's output vs the simulation's
  codes    end to end: the codes each convolution receives on the two paths (a code on a
           rounding boundary may flip and the flip propagates; reported, not judged)
  metric   mAP50 (detection) or mIoU (segmentation) of the two paths on the sample

G13 holds when every layer agrees within tolerance.layer_rel_err with no code flips and the
metric difference is within tolerance.metric. Writes runs/integer/<dataset>/agreement.md,
agreement.json and layers.csv, plus a run record with both paths' predictions.
"""
from __future__ import annotations

import argparse
import copy
import json
import pickle
from pathlib import Path

import numpy as np
import pandas as pd

from common.config import REPO_ROOT, load_config, resolve
from pilot import g1 as pg1
from pilot import run as prun
from train import data as tdata
from train import run as trun

from . import integer
from .qmodel import QuantModel

DEFAULT_CONFIG = REPO_ROOT / "configs" / "integer" / "default.yaml"


def load_cfg(path: str | Path | None = None) -> dict:
    return load_config(resolve(path) if path else DEFAULT_CONFIG)


def sample_rows(table: pd.DataFrame, cfg: dict) -> pd.DataFrame:
    """The fixed tile sample: n_tiles drawn without replacement, seeded, from one role."""
    s = cfg["sample"]
    pool = tdata.roles(table, s["role"]).sort_values("tile_id").reset_index(drop=True)
    n = min(int(s["n_tiles"]), len(pool))
    ix = np.sort(np.random.default_rng(s["seed"]).choice(len(pool), n, replace=False))
    return pool.iloc[ix].reset_index(drop=True)


def score(dataset: str, units: dict, rows: pd.DataFrame) -> tuple[str, float]:
    if prun.task(dataset) == "detect":
        gts = prun.ground_truth(dataset, rows)["gts"]
        return "mAP50", float(pg1.DetScorer(units["preds"], gts).score()["mAP50"])
    return "mIoU", float(pg1.SegScorer(units["cm"]).score()["mIoU"])


def run(dataset: str, cfg: dict, runs_dir: Path, seed: int | None = None, device: str = "cpu",
        data_cfg: dict | None = None, out_dir: Path | None = None) -> dict:
    runs_dir = Path(runs_dir)
    seed = cfg["seed"] if seed is None else seed
    data_cfg = data_cfg or trun.load_cfgs(dataset)[1]
    out_dir = Path(out_dir or runs_dir / "integer" / dataset)
    out_dir.mkdir(parents=True, exist_ok=True)
    model, meta = trun.checkpoint(dataset, seed, runs_dir)
    model = model.to(device).eval()
    arch = meta["meta"].get("arch_key", "na")
    table = tdata.tile_table(dataset, data_cfg)
    calib_ids = json.loads((Path(data_cfg["out_dir"]) / "calib_ids.json").read_text())["ids"]
    calib_rows = table.set_index("tile_id").loc[calib_ids].reset_index()
    rows = sample_rows(table, cfg)
    calib_in = prun.Inputs(dataset, calib_rows, meta, data_cfg, device, 16)
    sim_in = prun.Inputs(dataset, rows, meta, data_cfg, device, 1)
    int_in = prun.Inputs(dataset, rows, meta, data_cfg, "cpu", 1)

    qm = QuantModel(copy.deepcopy(model), bits=8, per_channel=False,
                    example=next(iter(calib_in))[:1]).to(device)
    qm.calibrate(calib_in, cfg["calibrator"])
    im = integer.IntegerModel(qm, out_dir / "onnx", threads=cfg.get("threads"))

    rcfg = {**cfg, "dataset": dataset, "train_seed": seed}
    fields = {**prun.run_id_fields(dataset, arch, seed, "int8", "per_tensor",
                                   f"static_{cfg['calibrator']}"), "experiment": "integer"}
    rw, _ = prun._writer(fields, rcfg, runs_dir)
    rw.write()
    sim = prun.predict(qm, sim_in)
    intg = prun.predict(im, int_in)

    # per-layer check and end-to-end codes on the first layer_tiles tiles
    sessions = integer.layer_sessions(qm)
    coded = integer.IntegerModel(qm, out_dir / "onnx_codes", codes=True)
    layers: dict[str, dict] = {}
    for k, x in enumerate(sim_in):
        if k >= cfg["layer_tiles"]:
            break
        lc = integer.layer_check(qm, x, sessions)
        _, sim_codes = integer.torch_codes(qm, x)
        coded(x.cpu())
        for n, r in lc.items():
            e2e = integer.code_flips(sim_codes[n], coded.last_codes[n])
            acc = layers.setdefault(n, {"elements": 0, "code_flips": 0, "max_code_diff": 0,
                                        "max_rel_err": 0.0, "e2e_elements": 0, "e2e_flips": 0,
                                        "e2e_max_code_diff": 0})
            acc["elements"] += r["elements"]
            acc["code_flips"] += r["code_flips"]
            acc["max_code_diff"] = max(acc["max_code_diff"], r["max_code_diff"])
            acc["max_rel_err"] = max(acc["max_rel_err"], r["max_rel_err"])
            acc["e2e_elements"] += e2e[0]
            acc["e2e_flips"] += e2e[1]
            acc["e2e_max_code_diff"] = max(acc["e2e_max_code_diff"], e2e[2])

    order = qm.execution_order(next(iter(sim_in)))
    table_l = pd.DataFrame([{"layer": n, **layers[n]} for n in order if n in layers])
    table_l["e2e_flip_rate"] = table_l["e2e_flips"] / table_l["e2e_elements"].clip(lower=1)
    table_l.to_csv(out_dir / "layers.csv", index=False)

    metric, m_sim = score(dataset, sim, rows)
    _, m_int = score(dataset, intg, rows)
    tol = cfg["tolerance"]
    layers_ok = bool((table_l["code_flips"] == 0).all()
                     and (table_l["max_rel_err"] <= tol["layer_rel_err"]).all())
    metric_ok = abs(m_int - m_sim) <= tol["metric"]
    res = {"dataset": dataset, "model": arch, "train_seed": seed, "bits": "int8",
           "granularity": "per_tensor", "calibrator": cfg["calibrator"],
           "n_tiles": len(rows), "layer_tiles": int(min(cfg["layer_tiles"], len(rows))),
           "n_layers": len(table_l), "metric": metric, "simulation": m_sim, "integer": m_int,
           "diff": m_int - m_sim, "layer_code_flips": int(table_l["code_flips"].sum()),
           "layer_max_rel_err": float(table_l["max_rel_err"].max()),
           "e2e_flip_rate": float(table_l["e2e_flips"].sum()
                                  / max(table_l["e2e_elements"].sum(), 1)),
           "e2e_max_code_diff": int(table_l["e2e_max_code_diff"].max()),
           "tolerance": tol, "layers_ok": layers_ok, "metric_ok": bool(metric_ok),
           "agree": bool(layers_ok and metric_ok), "device": device, "run_id": rw.record.run_id}
    with open(rw.dir / "units.pkl", "wb") as f:
        pickle.dump({"simulation": sim, "integer": intg}, f, protocol=4)
    rw.record.artifacts.update(units="units.pkl")
    rw.finish(status="done", **{k: res[k] for k in ("metric", "simulation", "integer", "agree")})
    (out_dir / "agreement.json").write_text(json.dumps(res, indent=2))
    (out_dir / "agreement.md").write_text(note(res, table_l))
    res["out_dir"] = out_dir
    return res


def note(r: dict, layers: pd.DataFrame) -> str:
    verdict = "agree (G13 met)" if r["agree"] else "DO NOT agree (G13: fix the simulation first)"
    worst = layers.sort_values("e2e_flip_rate", ascending=False).head(5)
    lines = [
        f"# Integer agreement note: {r['dataset']}",
        "",
        f"Static PTQ ({r['calibrator']}, INT8 per-tensor), {r['model']} seed {r['train_seed']}, "
        f"{r['n_tiles']} validation tiles. Simulation on {r['device']}, integer path in ONNX "
        f"Runtime (CPU).",
        "",
        f"**Verdict: the two paths {verdict}.**",
        "",
        "| Check | Result | Tolerance | Met |",
        "|---|---|---|---|",
        f"| Each convolution alone ({r['n_layers']} layers, {r['layer_tiles']} tiles): code flips "
        f"| {r['layer_code_flips']} | 0 | {'yes' if r['layer_code_flips'] == 0 else 'no'} |",
        f"| Each convolution alone: max relative output error | {r['layer_max_rel_err']:.2e} "
        f"| {r['tolerance']['layer_rel_err']:.0e} "
        f"| {'yes' if r['layer_max_rel_err'] <= r['tolerance']['layer_rel_err'] else 'no'} |",
        f"| {r['metric']} simulation / integer | {r['simulation']:.4f} / {r['integer']:.4f} "
        f"(diff {r['diff']:+.4f}) | ±{r['tolerance']['metric']} "
        f"| {'yes' if r['metric_ok'] else 'no'} |",
        "",
        f"End to end, {r['e2e_flip_rate']:.2%} of the codes entering the convolutions differ "
        f"(largest difference {r['e2e_max_code_diff']}). These start as single codes on a rounding "
        "boundary (float sums in a different order) and grow through the network; they are "
        "reported, not judged. Layers with the most:",
        "",
        "| Layer | Flip rate | Largest difference |",
        "|---|---|---|",
        *[f"| {w.layer} | {w.e2e_flip_rate:.2%} | {w.e2e_max_code_diff} |"
          for w in worst.itertuples()],
        "",
        "Every layer: layers.csv.",
    ]
    return "\n".join(lines) + "\n"


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(prog="quant.agreement")
    ap.add_argument("--dataset")
    ap.add_argument("--seed", type=int)
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--config")
    ap.add_argument("--runs-dir", default=str(REPO_ROOT / "runs"))
    a = ap.parse_args(argv)
    cfg = load_cfg(a.config)
    res = run(a.dataset or cfg["dataset"], cfg, Path(a.runs_dir), a.seed, a.device)
    print((res["out_dir"] / "agreement.md").read_text())


if __name__ == "__main__":
    main()
