# Prepare SpaceNet 2 and 7 on your computer (plan 1.15)

Both come from the public SpaceNet bucket on AWS. No account is needed. Only the labelled
training releases are fetched (Q7); the public test releases have no labels.

| | Download | Kept after extraction | Tiles |
|---|---|---|---|
| SpaceNet 7 | 9.2 GB, one tarball | about 8.5 GB (`images_masked`, `labels_match_pix`) | 1,423 monthly images, 60 AOIs |
| SpaceNet 2 | 27.1 GB: PS-RGB images + building labels, fetched file by file from the unpacked bucket (the full tarballs are 61.5 GB; `--tarballs` still gets them) | `RGB-PanSharpen`, `geojson/buildings` | 10,592 images, 4 cities |

With `--delete-tarballs`, each tarball is deleted once it is extracted and its sha256 is
recorded, so the peak extra space is one tarball (about 26 GB for Vegas). Without it, the
tarballs stay in `raw/spacenet_tarballs/`. A dropped connection resumes where it stopped.

```bash
# 1. Open a terminal in the code folder (the same one you used for the other datasets)
source .venv/bin/activate                 # Windows: .venv313\Scripts\activate
export PYTHONPATH=src                     # Windows: set PYTHONPATH=src

# 2. SpaceNet 7: download, then masks, splits, calibration IDs and normalisation
python -m data.cli download --dataset spacenet7 --delete-tarballs
python -m data.cli all --dataset spacenet7

# 3. SpaceNet 2: the same
python -m data.cli download --dataset spacenet2 --delete-tarballs
python -m data.cli all --dataset spacenet2

# 4. Run the tests, then zip data/spacenet7, data/spacenet2, data/manifest.csv and
#    runs/index.csv and upload the zip to the project thread
python -m pytest tests/test_spacenet.py
```

What to check:

- SpaceNet 7 was already run in the build container. Your `data/spacenet7/splits.json` should
  match the committed one exactly (41 train, 6 val and 13 test AOIs; 982 / 137 / 304 images).
  If it does not, the downloaded files differ; say so in the thread.
- SpaceNet 2: `annotation_report.json` should list four cities, and `splits.json` should show
  test and val tiles in every city. `overlap_report.json` counts the test chips that touch a
  training chip at a block edge; that number is reported as a limitation.
- The masks are written to `prepared/<dataset>/masks/` (outside git). Phase 2 training (2.9)
  reads them from there, so keep that folder.
- If you already have SpaceNet files from the earlier `--dataset spacenet` command in
  `raw/spacenet/`, move the SN7 folders to `raw/spacenet7/` and the `AOI_*_Train` folders to
  `raw/spacenet2/` instead of downloading again.
