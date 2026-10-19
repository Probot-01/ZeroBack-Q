# Analysis plan v1 (approved by Saad 2026-10-19, frozen with tag m1-data-v1)

Tagged together with bins.json, splits.json and calib_ids.json for all four datasets, before
any quantized evaluation (plan 1.4b, 6.2). Everything here is copied from the implementation
plan and methodology v2 as finalised on 2026-10-18; nothing new is decided in this file.

## Oracle
Same calibrator, granularity and bit-width as static PTQ, fitted on that bin's tiles
(proposal 12.2). A reference, not a strict ceiling (P18).

## G1 (pilot go/no-go, 1.10)
Go, judged separately at INT8 and W8A4, when all hold in the worst-shift bin:
1. the oracle gain over static PTQ lies outside its 95% CI and closes at least 30% of the
   FP32-to-PTQ gap;
2. gap growth, gap(worst) - gap(clean), has a paired-bootstrap CI that excludes 0;
3. shift-attributable oracle gain, gain(worst) - gain(clean), lies outside its CI.

## Primary hypothesis family (Holm)
Per dataset: worst-shift bin, per-tensor, at INT8 and W8A4 (8 tests), plus the slope of gain
against severity. Everything else is reported with a 95% CI.

## Seed rule
FP32 training seeds 0, 1, 2. Seeds combined as the mean of per-seed paired differences, with a
two-level bootstrap (seeds, then images), 10,000 resamples, fixed seed. Segmentation primary:
paired bootstrap of the mIoU difference; detection: of the mAP difference.

## Gate-to-split table
| Gate | Data it reads |
|---|---|
| G1 | Test (sets direction, declared in the paper) |
| G2 | None (timing) |
| G3 | Test, by a rule fixed beforehand |
| G4 | Test images, label-free, before any evaluation |
| G5, G6 | Validation only |
| G7 | Validation |
| G8 | Threshold fixed on validation |
| G9 | Assumption checks only, effect sizes hidden |
| G10 | Test, after the freeze |
| G11-G13 | Fixed tile sample |
| G14 | Literature, refreshed before submission |
