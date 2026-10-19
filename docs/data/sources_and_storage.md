# Data: sources and storage plan (plan 1.2)

Raw data lives under `raw/<dataset>/`, outside git. Only the manifest, annotations and the
committed JSON files below `data/` are versioned.

| Dataset | Source | Fetch | Files kept | Size |
|---|---|---|---|---|
| Sen1Floods11 | `gs://sen1floods11/v1.1` (public) | scripted | S2Hand (13-band L1C), LabelHand, flood_handlabeled splits, event metadata | ~1 GB |
| Sen1Floods11 L2A | Copernicus Data Space, Collection-1 S2MSI2A | scripted, needs a free CDSE account | per chip: AOT, SCL resampled to the chip, sun zenith | small (not measured) |
| CloudSEN12-high | HF `csaybar/CloudSEN12-high` (original release) | scripted | 13 L1C bands, L2A_AOT, LABEL_manual_hq, metadata.csv per split | **~76 GB** (computed from array shapes) |
| SSDD | Official-SSDD release, Google Drive / Baidu | by hand, then `register` | BBox_SSDD/voc_style | not checked |
| HRSID | Google Drive / Baidu (JPG + inshore/offshore annotations) | by hand, then `register` | JPEGImages, annotations | not checked |
| SpaceNet 7 | `s3://spacenet-dataset` (public) | scripted | SN7_buildings_train (labelled): images_masked, labels_match_pix | 9.2 GB tarball, 8.4 GB kept |
| SpaceNet 2 | `s3://spacenet-dataset` (public) | scripted | SN2_buildings_train_AOI_{2..5} (labelled): RGB-PanSharpen, geojson/buildings, summaryData | 61.5 GB tarballs |

Only labelled releases are used (Q7); the `*_Test_public` tarballs have no labels.

Storage: about 148 GB of downloads in total (CloudSEN12 76, SpaceNet 71, Sen1Floods11 1, plus
SSDD and HRSID), and up to twice the SpaceNet share while its tarballs are being extracted.
The four primary datasets alone need about 80 GB. CloudSEN12 dominates. On Colab or Kaggle, keep CloudSEN12 on a mounted drive
and read it by memmap; nothing is loaded whole.

## Manual downloads

SSDD: https://drive.google.com/file/d/1glNJUGotrbEyk43twwB9556AdngJsynZ/view
(or https://pan.baidu.com/s/1Lpg28ZvMSgNXq00abHMZ5Q, password 2021)

HRSID JPG: https://drive.google.com/open?id=1BZTU8Gyg20wqHXtBPFzRazn_lEdvhsbE
HRSID inshore/offshore: https://drive.google.com/file/d/1NY3ovgc-woDlNoQdyqzRB3t9McOBH5Ms/view

Then `python -m data.cli register --dataset ssdd --archive <file>`; the archive's sha256 goes
into `raw/<dataset>/_archives.jsonl`. Unpack `.rar` files by hand first.

## Things to check when each dataset arrives

- SSDD / HRSID: `sensor_check.json` answers whether the sensor is recorded per image (the open
  M1 question). Also check whether inshore/offshore is recorded for **training** images, not
  just test; without it the calibration draw cannot be stratified and the validation stream
  cannot be assigned to clutter bins.
- CloudSEN12: patches are 509 px inside a 512 array (`proj_shape`); check the padding value in
  `LABEL_manual_hq` and the AOT band. Check `90 - s2_view_sun_elevation` gives sensible zenith
  angles (it did for the three rows read on 2026-10-18).
- Sen1Floods11: `l2a_fetch_status.json` lists chips with no Collection-1 L2A on the S2 date.
