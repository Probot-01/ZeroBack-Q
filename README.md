# ZeroBack-Q research code

Code for the ZeroBack-Q implementation plan (2026-10-18). It covers **M1, the data pipeline**
(plan tasks 1.1 to 1.4b, plus the SpaceNet download from 1.15) and the method code that does
not need the data: the quantization library (1.6), the ZeroBack-Q core (1.7), the evaluation
harness (1.8) and the stream generator (2.1, code only). Task IDs below refer
to the implementation plan; D, P, Q and G IDs refer to methodology v2.

## Layout (plan 9.1)

```
configs/data/<dataset>.yaml   one config per dataset step (raw path, val-stream seed, bins, calibration)
data/manifest.csv             every raw file with sha256, source, product ID, baseline, date (1.2)
data/<dataset>/               annotations.parquet, splits.json, bins.json, calib_ids.json, ...
data/analysis_plan_v1.md      draft; tagged with the bins before any quantized evaluation (1.4b)
src/common/                   configs, seeds, run records, stream snapshots (1.1)
src/data/                     download, loaders, annotation, splits, bins, calibration (1.2-1.4b)
src/quant/                    affine quantizer, MSE/min-max calibrators, BN folding, placement (1.6)
src/zbq/                      ZeroBack-Q: P2, k*, Eqs. 13-38 with A1-A6, attach to a model (1.7)
src/eval/                     mAP, mIoU, fidelity, ECE/D-ECE/Brier/NLL, bootstrap, Holm, T90 (1.8)
src/streams/                  per-bin, mixed, ramp, step and burst streams (2.1)
tests/                        unit tests and an end-to-end run on synthetic copies of each dataset
runs/                         one folder per run with record.json; runs/index.csv lists them
log/                          dated research log
raw/                          downloaded data (outside git)
```

## Running it

```bash
pip install -r requirements-data.lock
export PYTHONPATH=src
python -m pytest                                    # 43 tests

python -m data.cli download --dataset sen1floods11  # ~1 GB, public GCS bucket
python -m data.cli fetch-l2a --dataset sen1floods11 # AOT, SCL, sun zenith from the AWS L2A mirror (no account)
python -m data.cli download --dataset cloudsen12    # ~76 GB, see data/README.md
python -m data.cli download --dataset ssdd          # prints the manual download links
python -m data.cli register --dataset ssdd --archive Official-SSDD-OPEN.zip
python -m data.cli all --dataset sen1floods11       # annotate -> splits -> bins + calibration
python -m data.cli tag --name m1-data-v1            # only once all four datasets are done
```

`all` runs three steps, each writing a run record:

| Step | Plan | Writes to data/<dataset>/ |
|---|---|---|
| `annotate` | 1.2, 1.3 | `annotations.parquet`, `annotation_report.json` (incl. the AOT fallback histogram check), `spotcheck.png` (20 tiles to check by eye), `sensor_check.json` (SAR), rows in `data/manifest.csv` |
| `splits` | 1.4a | `splits.json` (official splits and roles), `overlap_report.json` |
| `bins` | 1.4b | `bins.json` (edges, real ranges, counts, validation-stream coverage), `calib_ids.json` (IDs, composition, size check), `g4_report.json` (SAR), `norm.json` (P10) |

## How each finalised decision is implemented

- **Input (L1, Q2).** Models read the 13 L1C bands. L2A is read only for AOT and the cloud mask.
- **Official splits (P9 reversed).** Kept as published. Sen1Floods11's Bolivia chips are its
  own official hold-out and are kept apart (role `official_holdout`), not merged into test.
- **Validation stream (P20).** Carved from training scenes, whole scene units at a time, drawn
  within quartiles of the training shift values, 15% of training (config). It is excluded from
  the FP32 training pool, the calibration pool and the normalisation constants. Scene units:
  touching chips of one event (Sen1Floods11), ROI (CloudSEN12), source image (HRSID), image
  (SSDD).
- **Annotation (methodology §4 step 5).** AOT = mean of the L2A AOT map over cloud-free pixels;
  fewer than 100 clear pixels gives `unknown`. Solar zenith from product metadata. Cloud and
  water fractions. SAR clutter = std/mean of ship-free sea pixels, ship boxes masked with a
  4-pixel margin. Computed on every split.
- **Bins (P11, D3).** Equal-count edges on test, real ranges recorded. 4 AOT + 4 sun-angle bins
  (separate). SAR: 3 clutter bins x inshore/offshore, within sensor where known, SSDD inshore
  one group. Thin bins (< 10 test tiles) are merged and flagged.
- **Calibration set (P8 refined).** Training pool only; strata match the training split's cloud
  fraction, water fraction or inshore/offshore mix; lowest AOT or clutter within each stratum;
  size min(512, pool/3); size check at 128/256/512/1024 up to what exists.
- **Reproducibility (1.1, 9.2).** Run records carry the git commit, config hash, environment-lock
  hash, manifest version and bins tag. `common.snapshot.run_stream` snapshots stream state every
  N tiles; the test kills a dummy stream halfway and checks the resumed output is byte-identical.

## Choices made where the documents leave a gap

These are defaults, each one line in a config or function, and easy to change:

1. **Sea pixels in inshore SAR images.** D3 says "ship-free sea pixels" but not how land is
   removed. Default: the largest dark region after Otsu thresholding (`shift.sea_mask_inshore`).
   Offshore images use all ship-free pixels.
2. **Validation-stream size**: 15% of training scene units.
3. **Calibration strata for cloud and water fraction**: training-split quartiles.
4. **Sen1Floods11 L2A match**: the Collection-1 product (baseline >= 05.00) on the event's S2
   date that fully covers the chip, highest baseline first.
5. **SpaceNet**: SN7 early third of months per AOI vs the rest; SN2 calibration city Vegas.
   Both are placeholders until 2.9.

## Status

See `log/2026-10-18.md` for what ran in the build container and what did not.
