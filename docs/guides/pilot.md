# Running the pilot (plan 1.10, gate G1)

The pilot asks whether static PTQ loses accuracy as haze or clutter grows, and whether better
ranges could win it back. For one dataset it scores, on every test bin:

- FP32 (the registered checkpoints, `runs/fp32_checkpoints.json`)
- static PTQ, calibrated on `data/<dataset>/calib_ids.json`, with the MSE and min-max calibrators
- the oracle: the same calibrator, granularity and bit-width, fitted on that bin's own tiles

at INT8 and W8A4 (first and last layers at 8 bits), per-tensor and per-channel. Then it applies
G1 as analysis plan v1 states it, separately for INT8 and W8A4.

## On Kaggle

1. Add `zbq-pilot.bundle` (the code with `src/pilot/`) to your private Kaggle Dataset as a new
   file. Keep `zbq-code.bundle` as it is: training uses it.
2. Import `colab/kaggle_pilot.ipynb`. Add Input: your dataset, and **Notebook Output** of the
   training notebook version that holds the trained checkpoints (its `GRSS/runs`).
   GPU T4 x2, Internet on.
3. Set `DATASET` (`hrsid` first, then `cloudsen12`) and Save & Run All. `SEEDS = ""` scores
   every seed that is registered; a later run adds the remaining seeds and skips what is done.
4. Download `grss_results.zip` from the Output tab and add it here.

The run itself is `python -m pilot.cli run --dataset hrsid --device cuda:0 --runs-dir <runs>`;
the analysis is `python -m pilot.cli g1 --dataset hrsid --runs-dir <runs>` and needs no GPU.

## What comes out

One run record per seed and condition, `runs/pilot__<dataset>__...`, each with `units.pkl`
(predictions per test tile, or confusion matrices for segmentation), and in
`runs/pilot_g1/<dataset>/`:

| File | What |
|---|---|
| `g1.md` | the G1 note: per bit-width, granularity, calibrator (and SAR family) the four checks and go/no-go |
| `g1.json` | the same with every CI |
| `pilot_table.csv` | FP32, static, oracle, gap, gain and share per bin |
| `pilot_scores.csv` | every score per bin and condition, per seed and averaged |
| `severity_*.png` | accuracy against severity for FP32, static PTQ and the oracle |

G1 compares the worst-shift bin (highest bin index) with the clean bin (index 0) of the G1
column: clutter for SAR, AOT for Sentinel-2 (sun angle is scored and plotted as well). HRSID's
bins are per inshore/offshore family, so G1 is reported for each family and for `pooled`
(bin k of both families together). The pooled result decides HRSID's go/no-go (Saad,
2026-10-21); the families are reported alongside. Primary rows are per-tensor with the MSE
calibrator, in the deciding family; the other granularity and calibrator are reported alongside. With fewer than three seeds the note
marks the result provisional.
