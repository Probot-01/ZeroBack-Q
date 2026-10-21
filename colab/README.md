# FP32 training on Google Colab (plan 1.5)

`fp32_training.ipynb` trains the FP32 models for one dataset per session on a Colab T4 GPU:
YOLOv8n on SSDD and HRSID, the ResNet-18 U-Net on CloudSEN12 and Sen1Floods11, seeds 0, 1, 2.
It uses the configs in `configs/train/` unchanged and the frozen M1 outputs in `data/`
(tag `m1-data-v1`); it does not rerun the data pipeline.

## What goes on Google Drive

Make a folder `GRSS` in My Drive with:

| Path on Drive | What | Size |
|---|---|---|
| `GRSS/zbq-code.bundle` | the code (git bundle of branch `phase1/colab`) | ~18 MB |
| `GRSS/raw/ssdd.zip` | your `raw\ssdd` folder, zipped (right-click > Send to > Compressed folder) | ~1.1 GB |
| `GRSS/raw/hrsid.zip` | your `raw\hrsid` folder, zipped | ~0.7 GB |
| `GRSS/raw/sen1floods11.zip` | your `raw\sen1floods11` folder, zipped | ~1 GB |
| `GRSS/raw/cloudsen12/` | made by the notebook (Hugging Face download), or your own copy | ~76 GB |

Free Google Drive is 15 GB: enough for the three small datasets (~3 GB), not for CloudSEN12.
CloudSEN12 needs a Google One plan with at least 100 GB; the notebook then downloads it from
Hugging Face inside Colab (no upload from your computer), and `VERIFY = True` checks it
against the sha256 values your own copy gave in `data/manifest.csv`.

The zips are made from the dataset folders inside your `raw` folder, wherever that folder is
on your computer (for example `GRSS\ZeroBack-Q\raw\ssdd`). Zip the dataset folder itself,
not `raw`; the zip can have the `ssdd` folder at its top or just its contents.

The notebook writes `GRSS/env/requirements-train.lock` (first session) and `GRSS/runs/`
(all training output). The zips are unpacked onto the Colab disk each session, which takes a
minute or two; CloudSEN12 is too big for the Colab disk and is read from Drive by memmap.

## Running

1. Open `fp32_training.ipynb` in Colab (File > Upload notebook), Runtime > Change runtime
   type > **T4 GPU**.
2. Set `DATASET` in the first cell, then Runtime > Run all.
3. If the session drops or times out, reconnect and Run all again: finished seeds are skipped
   and an unfinished seed resumes from its last saved epoch.
4. At the end the notebook prints the registry entry with the adequacy check. If it says to
   switch to the D4 backup, set `BACKUP = True` and run again.

T4 memory: YOLOv8n at batch 16 / 640 px and the U-Net at batch 8 / 512 px x 13 bands both fit
in the T4's 16 GB with room to spare, so the recipes in `configs/train/` run as written.

## Bringing the results back

Zip `GRSS/runs` and `GRSS/env/requirements-train.lock` and add them to the project. The
lock gets committed with the same fixed author and date the notebook used, so the commit
hash in every run record exists in the shared repo too.

## What `colab/session.py` does

- `env`: installs `requirements-data.lock` and `requirements-train.in`, saves `pip list` as
  the lock on Drive and commits it in the Colab clone with fixed metadata, so every session
  has the same commit hash. Later sessions put the locked versions of the packages the code
  uses back if the Colab image moved.
- `data`: unpacks or links `raw/<dataset>`, then builds the training table exactly as
  `train.cli` does and stops if the tiles per role differ from `data/<dataset>/splits.json`.
  `--verify` also checks every file's sha256 against `data/manifest.csv`.
- `cloudsen12`: downloads CloudSEN12-high from Hugging Face into `GRSS/raw/cloudsen12`
  (the same release and files as `data.cli download`).

`train.cli --runs-dir` sends the run folders, `runs/index.csv` and the registry to Drive.

## Kaggle instead of Colab

`kaggle_training.ipynb` runs the same steps on Kaggle (free weekly GPU quota, runs in the
background). Kaggle cannot read Google Drive, so the inputs go in a private Kaggle Dataset and
the results come out of the notebook's Output tab.

1. kaggle.com > Datasets > New Dataset, private. Upload `zbq-code.bundle`, `ssdd.zip`,
   `hrsid.zip` and `sen1floods11.zip` (your `raw\<dataset>` folders, zipped). Kaggle may unpack
   the zips; the notebook finds the data either way.
2. kaggle.com > Code > New Notebook > File > Import Notebook > `kaggle_training.ipynb`.
   In the right-hand panel: Add Input > your dataset; Settings > Accelerator > **GPU T4 x2**;
   Settings > Internet **on** (needs a verified phone number).
3. Set `DATASET`, then Save Version > **Save & Run All (Commit)**. It runs without the browser
   open; when it finishes, download `grss_results.zip` from the version's Output tab.
4. Next dataset: change `DATASET` and save a new version. To carry earlier runs over (one
   registry and one environment lock for all datasets), Add Input > Notebook Output > this
   notebook's previous version; the `restore` step copies its `GRSS/runs` and `GRSS/env` in.
   A run cut short at the 12-hour limit resumes the same way.

Use the T4: recent PyTorch builds may not support Kaggle's older P100.

## CloudSEN12 on Kaggle

CloudSEN12 is ~71 GB without the three `L2A_AOT.dat` files, which training does not read (its
AOT bins are already in `data/cloudsen12/tiles.parquet`). That is too big to upload comfortably
and too big for one notebook output (20 GB), so Kaggle downloads it from Hugging Face itself, in
four parts, and nothing is uploaded from your computer. The notebooks are written by
`make_cloudsen12_notebooks.py`; edit that, not the notebooks.

1. **Data, once.** Import `kaggle_cloudsen12_part1.ipynb` as a new notebook. Add Input > your
   private dataset (for `zbq-code.bundle`, which holds the manifest); Accelerator **None**;
   Internet **on**. Save Version > Save & Run All. Repeat with `part2`, `part3` and `part4`,
   each as its own notebook (one notebook's output per part, ~17.8 GB each). Each part checks
   every file's sha256 against `data/manifest.csv` and fails loudly if one differs.
2. **Training.** Import `kaggle_cloudsen12_training.ipynb`. Add Input > your private dataset,
   the outputs of the four part notebooks, and the latest training output (the
   `kaggle_training` version that finished Sen1Floods11, so the environment lock and the other
   runs carry over). Accelerator **GPU T4 x2**, Internet **on**. Save & Run All.
3. One seed is ~9 to 10 h, so each session trains for at most `HOURS` (11.25 h), stops cleanly
   and saves its output; the epoch in progress is lost, the rest resumes from `last.pt`. Run it
   again with Add Input > this notebook's previous version in place of the earlier training
   output. Finished seeds are skipped; the last cell prints each seed's progress and seconds
   per epoch. Three seeds need ~30 GPU-hours: about one week of Kaggle's GPU quota, so expect
   four sessions over one to two weeks.

The files are linked into `raw/cloudsen12`, not copied, and read from the input folder by
memmap during training.
