# M1 data outputs: interface for other Phase 1 pieces

One folder per dataset under `data/<dataset>/` (cloudsen12, sen1floods11, ssdd, hrsid).

| File | Content |
|---|---|
| `tiles.parquet` | one row per tile: `tile_id`, `split` (train/val/test as shipped), `role` (train, val_stream, test, official_val, official_holdout), `scene_unit`, shift fields |
| `annotations.parquet` | per-tile labels/boxes index used by training and evaluation |
| `splits.json`, `overlap_report.json` | split sizes; scene overlap between splits |
| `bins.json` | `families[]` with `name`, `edges`, `test_counts`; bins defined on test, equal-count |
| `calib_ids.json` | `ids` of the calibration tiles (training pool only), `size`, `status` |
| `norm.json` | per-band normalisation from training tiles |
| `spotcheck*.{png,json}` | visual check sample |

Shift fields:
- Optical: `aot_mean`, `aot_status` (`ok`, `fallback`, `suspect_low`, `missing`, ...), `sza`.
  Only `aot_status == "ok"` tiles enter AOT bins and the calibration ranking.
  `aot_min_valid: 0.01` in the dataset config flags near-zero AOT as `suspect_low`.
- SAR: `clutter_cv`, `inshore` (bool). Bin families `all|inshore`, `all|offshore`;
  SSDD inshore is one unsplit bin. No per-image sensor in either SAR dataset, so bins are per dataset.

Changes other pieces must know about:
- **SSDD training inshore/offshore now come from the official release folders**
  (`JPEGImages_train_{inshore,offshore}`), not left empty. Train 786 = 154 inshore + 632 offshore;
  val_stream 142; test 232. The calibration set is stratified (51 inshore + 211 offshore).
  `data/ssdd/labels/` holds Saad's hand labels and their comparison (921/928 agree).
- Sen1Floods11 AOT/SZA come from Collection-1 L2A (baseline 05.00), 445/446 chips; Paraguay_34417 has none.
- `data/manifest.csv` has rows for all four datasets (`dataset`, `relpath`, `bytes`, `sha256`, ...).

Sizes: CloudSEN12 7,210 train / 1,280 val_stream / 535 official_val / 975 test;
HRSID 3,048 / 594 / 1,962; SSDD 786 / 142 / 232; Sen1Floods11 test 90 (89 with SZA, 78 AOT-usable).
