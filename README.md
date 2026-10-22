# ZeroBack-Q research code

Code for the ZeroBack-Q implementation plan (2026-10-18). It covers **M1, the data pipeline**
(plan tasks 1.1 to 1.4b, plus the SpaceNet download from 1.15) and the method code that does
not need the data: the quantization library (1.6), the ZeroBack-Q core (1.7), the evaluation
harness (1.8) and the stream generator (2.1, code only). Task IDs below refer
to the implementation plan; D, P, Q and G IDs refer to methodology v2.

## Layout

```
README.md                       this file: what the code does and how to run it
pyproject.toml, requirements-*  dependencies (requirements-data.lock pinned; train lock made on Colab)

src/                            the code (put it on PYTHONPATH)
  common/                       configs, seeds, run records, stream snapshots (1.1)
  data/                         download, loaders, annotation, splits, bins, calibration (1.2-1.4b, 1.15)
  quant/                        affine quantizer, MSE/min-max calibrators, BN folding, placement (1.6);
                                integer ONNX path and fake-quant vs integer agreement, G13 (1.9)
  zbq/                          ZeroBack-Q: P2, k*, Eqs. 13-38 with A1-A6, attach to a model (1.7);
                                validation streams, G7 and the eta = 0 check (1.12)
  eval/                         mAP, mIoU, fidelity, ECE/D-ECE/Brier/NLL, bootstrap, Holm, T90 (1.8)
  streams/                      per-bin, mixed, ramp, step and burst streams (2.1)
  train/                        FP32 training, frozen checkpoints, FP32 metrics per bin (1.5)
  pilot/                        pilot P0: FP32, static PTQ and per-bin oracle on test; G1 (1.10)
configs/
  data/<dataset>.yaml           one config per dataset (raw path, val-stream seed, bins, calibration)
  train/<dataset>.yaml          FP32 training: model, backup, seeds, validation role, recipe, adequacy
  pilot/default.yaml            pilot conditions, bin columns and the G1 thresholds
  g7/default.yaml               ZeroBack-Q on validation streams: settings, clean bin, G7 bootstrap
  integer/default.yaml          integer agreement: model, fixed tile sample, tolerances
tests/                          unit, end-to-end (synthetic datasets) and cross-component tests

data/                           pipeline outputs, frozen with tag m1-data-v1 (no raw imagery)
  manifest.csv                  every raw file with sha256, source, product ID, baseline, date (1.2)
  analysis_plan_v1.md           analysis plan, approved and frozen with the bins (1.4b)
  <dataset>/                    annotations.parquet, splits.json, bins.json, calib_ids.json, norm.json, ...
runs/index.csv                  index of runs; each run's folder (record.json) stays out of git

docs/
  proposal/                     research methodology v2 and the implementation plan (Word + PDF)
  notes/                        explainer, deep review, novelty, verification report
  figures/                      figures for the explainer
  data/                         dataset sources and storage plan; M1 output interface
  guides/                       L2A and SpaceNet downloads on your own computer; running the pilot, G7 and
                                the integer agreement check
  log/                          dated research log
scripts/                        compute estimate (1.14) and P2 timing benchmark

raw/, prepared/                 downloaded data and SpaceNet masks (git-ignored, ~100 GB)
```

## Running it

```bash
pip install -r requirements-data.lock
export PYTHONPATH=src
python -m pytest                                    # 251 tests (2 more need a GPU; checks of real FP32 results skip until a dataset is trained)

python -m data.cli download --dataset sen1floods11  # ~1 GB, public GCS bucket
python -m data.cli fetch-l2a --dataset sen1floods11 # AOT, SCL, sun zenith from the AWS L2A mirror (no account)
python -m data.cli download --dataset cloudsen12    # ~76 GB, see docs/data/sources_and_storage.md
python -m data.cli download --dataset ssdd          # prints the manual download links
python -m data.cli register --dataset ssdd --archive Official-SSDD-OPEN.zip
python -m data.cli all --dataset sen1floods11       # annotate -> splits -> bins + calibration
python -m data.cli download --dataset spacenet7     # 9.2 GB; spacenet2 is 61.5 GB
python -m data.cli all --dataset spacenet7          # masks, splits, calibration IDs, norm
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
5. **SpaceNet (1.15)**: SN7 calibration side = the earliest third of each AOI's months; SN2
   calibration city = Vegas (`early_fraction`, `calib_cities` in the configs; 2.9 may change
   them). Splits inside the labelled release: SN7 by whole AOI, SN2 by about 1 km blocks
   within each city; 20% test, 10% val. SN2 input is the RGB-PanSharpen product.

## SpaceNet 2 and 7 (1.15)

Secondary validation (D6), not binned by severity. The shift is the month (SN7) or the city
(SN2), as plan 2.9 sets out. The public test releases have no labels, so `splits` divides the
labelled training release. `all --dataset spacenet7|spacenet2` writes:

| File | Contents |
|---|---|
| `prepared/<dataset>/masks/<tile_id>.png` | uint8 mask in the image grid: 0 background, 1 building, 255 no data (ignore in the loss and in mIoU). Outside git |
| `data/<dataset>/tiles.parquet` | one row per labelled tile: `tile_id`, `dataset`, `image_path`, `label_path`, `mask_path`, `condition` (SN7 month `YYYY-MM`, SN2 city), `side` (`calib` or `stream`), `scene_unit`, `split`, `role` (`train`, `val`, `test`), `height`, `width`, `n_buildings`, `building_fraction`, `nodata_fraction`; SN7 also `aoi`, `month_rank`, `n_months`; SN2 also `city`, `product`, `bbox` |
| `data/<dataset>/annotations.parquet`, `annotation_report.json` | the same rows before splitting, and counts per condition and side |
| `data/<dataset>/splits.json` | `roles` (tile IDs per role), `eval_sets.stream` (test tiles, stream side) and `eval_sets.control` (test tiles, calibration side), counts by role, side and condition |
| `data/<dataset>/overlap_report.json` | scene units shared across splits (0 by construction); SN2 chips touching another split at a block edge |
| `data/<dataset>/calib_ids.json` | calibration IDs: training split, calibration side, seeded draw of min(512, pool); `size_check` at 128/256/512/1024 as prefixes of the same draw |
| `data/<dataset>/norm.json` | RGB mean and std over valid pixels of the training split (P10) |

`role` `val` is only for FP32 model selection. The model input is RGB (bands 1-3; SN7 uint8,
SN2 uint16), read by `data.spacenet.read_image`. SN7 images are about 1024 x 1024 and SN2
chips 650 x 650. To run it on your own computer, see `docs/guides/fetch_spacenet_on_your_computer.md`.

## FP32 training (plan 1.5)

```bash
pip install -r requirements-data.lock -r requirements-train.in   # on the GPU machine
export PYTHONPATH=src
python -m train.cli fit --dataset ssdd --device cuda:0           # seeds 0, 1, 2
python -m train.cli fit --dataset hrsid
python -m train.cli fit --dataset cloudsen12
python -m train.cli fit --dataset sen1floods11
python -m train.cli fit --dataset sen1floods11 --backup          # only if adequacy failed
```

`fit` needs `data/<dataset>/splits.json`, `norm.json` and `tiles.parquet` from M1 and the raw
data under `raw/<dataset>/`. It skips finished seeds and resumes unfinished ones (U-Net from
`last.pt`, YOLOv8 from Ultralytics' `last.pt`), so a lost Colab or Kaggle session loses at
most one epoch.

| Dataset | Model (D4 backup) | Init (Q3) | Validation role | Adequacy metric |
|---|---|---|---|---|
| SSDD, HRSID | YOLOv8n (YOLOv8s) | COCO | `val_stream` (no official val) | mAP50 |
| CloudSEN12 | U-Net ResNet-18 (ResNet-34) | ImageNet, first conv widened to 13 | `official_val` | mIoU, 4 classes |
| Sen1Floods11 | U-Net ResNet-18 (ResNet-34) | ImageNet, first conv widened to 13 | `official_val` | mIoU, 2 classes, -1 ignored |

What other code relies on:

- **Registry** `runs/fp32_checkpoints.json` (committed): per dataset `model`, `main_model`,
  `backup_model`, `switched_to_backup`, `switch_reason`, `adequacy`, and `checkpoints`
  `{"0"|"1"|"2": {run_id, path, sha256, git_commit, config_hash}}`.
- **Loading a model**: `train.run.checkpoint(dataset, seed) -> (nn.Module, meta)` checks the
  sha256 and returns an fp32 model in eval mode on CPU. `meta["preprocess"]` says how to feed
  it, `meta["arch"]` how it was built. Nothing else should load checkpoints.
- **Checkpoint** `runs/<run_id>/model.pt`: `{"format": "zbq-fp32-v1", "family": "yolov8" |
  "unet", "arch", "state_dict", "preprocess", "meta"}`. YOLOv8 rebuilds as an Ultralytics
  `DetectionModel` (1 class), the U-Net as an smp `Unet`; both wrap directly in
  `quant.qmodel.QuantModel`.
- **Inputs**: YOLOv8 takes the grey SAR image repeated to 3 channels, letterboxed to `imgsz`
  (pad 114) and divided by 255, as Ultralytics does (`train.models.detect`). The U-Net takes
  the 13 L1C bands standardised with `norm.json` (`train.data.normalise`), NaN set to 0.
  SpaceNet (trained in 2.9) uses the same code with the 3 RGB bands of its `norm.json`, roles
  `train`/`val`/`test`, and its masks with 255 (no data) read as the ignore label -1. Tiles
  whose sides do not divide by 32 (SN7 has 1023-pixel sides, SN2 is 650 x 650) are padded at
  the bottom and right with 0 in the input and -1 in the label, so the padding counts in
  neither the loss nor mIoU. CloudSEN12 and Sen1Floods11 (512 x 512) are not padded.
- **Inference**: `train.models.detect(model, images, imgsz)` (Ultralytics validation defaults
  conf 0.001, IoU 0.7, 300 boxes; boxes in original pixels) and `train.models.segment(model,
  x)`. Both accept a `QuantModel`, so FP32 and every quantized condition share one path.
  When the `QuantModel` is in ZeroBack-Q mode, images go through `zbq.attach.zbq_forward`
  one step at a time (one tile per stream, in the order given), so the P^2 work of all layers
  runs as one batched call per tile.
- **Run ID**: `fp32_train__<dataset>__<model>__fp32__na__fp32__na__<seed>`.
- **metrics.json** per run: `{role: {n_tiles, all, bins: {bin column: {bin label: metrics}}}}`
  for the validation role, `test` and (Sen1Floods11) `official_holdout`, scored with
  `eval.detection` / `eval.segmentation`. Segmentation adds `per_tile_mIoU` by tile_id.
  SpaceNet's groups are `side` (`calib` = the control set, `stream` = the stream set) and
  `condition` (month or city) instead of severity bins.

`tests/test_integration.py` checks these hand-offs across the data pipeline, SpaceNet,
training and ZeroBack-Q together: training reads exactly the roles and bins the data
pipeline writes, a registered checkpoint runs ZeroBack-Q through `detect` and `segment`, the
batched P^2 gives the same outputs and state as the per-layer path and the earlier numpy P^2
inside the full YOLOv8n and U-Net, and run IDs, `metrics.json`, the registry and
`runs/index.csv` agree. It also checks the committed M1 outputs of all four datasets: the
per-bin groups training scores equal the counts in `bins.json`, tiles with unusable AOT
(including `aot_min_valid`) stay out of the bins and the calibration set, and SAR calibration
is stratified by inshore/offshore.

Choices made where the documents leave a gap (each one config line):

1. **Adequacy criterion.** Every seed reaches a validation floor and the three seeds agree
   within 0.03. Saad chose floors tied to published FP32 results: floor = published - 0.05.
   SSDD mAP50 0.932 (YOLOv8n 0.982) and HRSID 0.861 (YOLOv8n 0.911), both from arXiv
   2410.23073; CloudSEN12 mIoU 0.686 (U-Net, MobileNetV2 encoder, L1C, 0.736, arXiv
   2510.10802); Sen1Floods11 mIoU 0.858 (U-Net, 6 S2 bands, 0.908, arXiv 2309.14500). The
   published numbers are on test with other set-ups (300 epochs, other encoders or bands), so
   the 5-point margin absorbs that; it is one config value (`margin`).
2. **Validation for SSDD and HRSID** is the validation stream, since neither publishes a
   validation split. It is used to pick the best epoch and for the criterion, never trained on.
3. **U-Net recipe.** smp has no recipe of its own, so the loop is the one its examples use:
   Adam 1e-4, cross-entropy + Dice, cosine decay, 50 epochs, batch 8, best epoch by validation
   mIoU, fp32 throughout.
4. **YOLOv8 augmentation.** Ultralytics defaults minus the photometric parts (HSV and the
   Albumentations blur/CLAHE/grey stage), per P12. Mosaic, scale, translate and left-right
   flip stay. Ultralytics keeps mixed precision on (its default) and saves weights in fp16;
   `model.pt` holds them cast to fp32.

## Status

See `docs/log/2026-10-18.md` for what ran in the build container and what did not.
