# ZeroBack-Q: deep review of the methodology and locked decisions

Date: 2026-10-10. Reviewed: the proposal PDF (all 23 pages), the Research Design and Methodology doc, and every decision locked in the thread (D1–D6, P1–P22).

**Verdict:** The plan is sound overall. I found **7 serious issues**, any of which could break the study or make reviewers reject it, plus 8 weaker spots and 6 small fixes. Most are cheap to fix now and expensive to discover later. Four of them are errors in the proposal's own maths or algorithm.

Labels used below:
- **[Fix]** stays inside the proposal. It is a correction or clarification, so I recommend just doing it.
- **[Ask]** adds something the proposal does not name. Under your rule this needs your OK, or your supervisor's, first.
- **[Verify]** is a fact I'm not certain of. It should be checked before relying on it.

---

## Tier 1: could break the study

### 1. The calibration set must be "clean", which conflicts with P8 [Fix]
- **What the proposal says:** the static calibration is done "once, on the ground, on clean training imagery" (Abstract, Section 4).
- **What we locked:** P8 says 512 tiles drawn *at random* from the training split.
- **The problem:** if the training split already contains hazy or rough-sea tiles, the static baseline is calibrated on the shift itself. Then there is little left for ZeroBack-Q to recover, and the study shows nothing.
- **Fix:** draw the 512 tiles from the *low-shift part* of the training split. For Sentinel-2 that means the lowest-AOT bin and typical sun angles. For SAR it means the low-clutter bin. Keep the 128/256/512/1024 check.

### 2. The model must see L1C (top-of-atmosphere) images, not L2A [Fix]
- L2A is the *atmospherically corrected* product, which means haze has already been mostly removed on the ground. A satellite onboard only has raw, L1-like data.
- If the model's input is L2A, the haze shift largely disappears.
- The proposal names "L1C/L2A", which fits this split: **the model input is L1C, and L2A is used only to read the AOT value for binning.**

### 3. A bug in the proposal's warm-up step (Eq. 20 and Algorithm 1, lines 1 and 11) [Fix]
- Algorithm 1 starts the running averages *from the ground calibration values* (line 1), and then applies "bias correction" (Eq. 20) for the first 20 tiles.
- Bias correction is only valid when the averages start at **zero**. Applied to averages that start at the ground values, it divides by 1−(1−η)^t. On tile 1 with η=0.05, that **multiplies the mean and spread by 20**, which would wreck the first tiles.
- **Fix:** start from the ground values and drop the bias correction. Use the 20-tile warm-up as a "watch but don't apply" period instead. Note this in the proposal-corrections list.

### 4. The P² tail tracker never forgets, which affects P4 [Fix]
- **How P² behaves:** P² (Eq. 24–26) is a running estimator over *all* values it has ever seen. If it is fed every activation (P4) and never reset, it will have seen millions of values after a few tiles. Its markers then barely move, so the tail estimate freezes on the early images.
- **Fix:** restart P² on every tile, so it gives *this tile's* 99.9th percentile. Eq. 19 then averages these per-tile values over time. This is consistent with Eq. 19, where Q̂_p(t) is per tile.
- **Related speed problem:** running P² on every activation is a sequential loop of about 100,000 steps per layer per tile in the early layers. In Python simulation that is far too slow for 5 orderings × all bins × all conditions.
- **Better P4:** use the *same* fixed spatial subsample (for example 1–4k values per channel per tile) in both simulation and on the Jetson. Run full-data P² on a few runs only, to show that the subsample does not change results. Simulation and hardware then also run the same algorithm, which is scientifically cleaner.

### 5. Per-channel activation scales cannot run as true integer maths on TensorRT [Fix and Ask]
This is the biggest hardware risk.

- **Per-channel input scales don't work in integer convolution.** A convolution adds up products *across* input channels. With a different scale on each input channel, that sum can't be done in integers unless the scales are folded into the weights, and the proposal forbids changing weights. The proposal's own Eq. (44) uses a *single* input scale s_x per layer, which is per-tensor.
- **TensorRT** quantizes activations per-tensor (only weights per-channel), and bakes scales in when the engine is built. [Verify] **INT4 activation kernels for convolutions** are, as far as I know, not offered by TensorRT on Jetson.
- **What still works:**
  - Simulation stays per-channel, which is fine in fake-quant.
  - On hardware, run the **per-tensor version of ZeroBack-Q**. The proposal already lists per-tensor vs per-channel as an ablation (Section 12.8), so this is within the proposal. [Ask] I'd promote per-tensor to a *main* condition, because it is the version that can actually fly.
  - For per-tile scale updates, try **ONNX Runtime**, which the proposal names alongside TensorRT. ONNX lets a scale be a runtime input. [Verify] Whether ONNX Runtime still uses fast integer kernels with non-constant scales.
  - Keep the TensorRT feasibility test. Expect INT4 hardware numbers to be "not available", and report that.

### 6. Risk that there is nothing to recover, so run a pilot first [Fix: reorder the plan]
- Per-channel INT8 PTQ is usually very robust. The accuracy drop under haze might come almost entirely from the *model* (FP32 drops too), not from quantization. If the gap between FP32 and PTQ doesn't grow with shift severity, ZeroBack-Q has nothing to fix, and ρ is undefined or noisy.
- **Better order:** before building ZeroBack-Q, run a **pilot gate** on one SAR set (HRSID) and one optical task (cloud):
  1. FP32, static PTQ and **oracle per-bin bounds** (already in our plan), at INT8 and INT4.
  2. **Go** if the FP32-minus-PTQ gap grows with severity *and* oracle bounds close a good share of it.
  3. **No-go** if oracle bounds recover little. Then no quantizer-only method can help, so we refocus. INT4 is the likely target; the proposal itself says INT4 is where it matters most (Section 14.4).
- This costs a few days and protects months of work.

### 7. A missing competitor: per-tile dynamic quantization [Ask, needs supervisor]
- **What dynamic quantization does:** it is a standard, existing technique, for example "dynamic quantization" in ONNX Runtime and PyTorch. It recomputes each layer's activation range *from the current tile* at run time. It is also forward-only and gradient-free.
- **Why it threatens the proposal's claim:** Section 6 claims "No published method recalibrates the quantization interval itself, online … from a single forward pass." A TGRS reviewer will very likely name dynamic quantization against that claim.
- **ZeroBack-Q's real advantages** are stability (drift guard), outlier robustness (quantile clamp), no extra reduction pass before quantizing, and fixed integer kernels.
- **What I suggest:** add dynamic quantization as a baseline, or at least soften the novelty sentence and explain the difference. Our within-tile ablation (P7) is close to it already. This adds something not in the proposal, so it's your and your supervisor's call.

---

## Tier 2: could weaken the results

### 8. SSDD is too small for 6 groups, and streams are too short for the method to adapt (affects P11)
- [Verify] The SSDD test set is roughly 230 images, and only a few dozen are inshore. With 3 clutter × inshore/offshore groups, the inshore groups get about 15 images each.
- **Adaptation time is also long:**
  - The warm-up is 20 tiles, and the averaging window is 1/η ≈ 10–20 tiles.
  - The drift guard needs about 15 tiles to double a scale (Eq. 40: ln2/ln1.05).
  - So in a 40-image stream, most of the stream is spent adapting.
- **Fix:**
  - For SSDD, keep inshore as one group and split only offshore by clutter. HRSID is larger and keeps the full scheme.
  - Report both "whole stream" and "after convergence (after T90)" scores.
  - Lean on longer **mixed and transition streams** (clean → hazy) for the main claim, since that is the actual orbit scenario.

### 9. The SAR clutter proxy may measure the sensor, not the sea (affects D3)
- SSDD and HRSID mix several satellites (Sentinel-1, TerraSAR-X, RadarSat-2, and others), with different resolutions and speckle. Their chips are also contrast-stretched 8-bit images.
- So "coefficient of variation of sea pixels" may sort images *by sensor* more than by sea roughness.
- **Fix:** where the sensor is known [Verify which releases record it], set clutter bins *within each sensor*, or at least report the sensor mix per bin. Option B (weather data) stays the backup.

### 10. The statistics test unit doesn't work with 5 orderings (affects P22)
- A Wilcoxon test across 5 orderings **can never reach p < 0.05** (two-sided, n=5, the smallest possible p is 0.0625).
- Testing per image instead runs into two problems:
  - mAP isn't a per-image score.
  - ZeroBack-Q's predictions depend on earlier images.
- **Fix:**
  - **Detection:** use a paired bootstrap of the mAP *difference*. Resample images, with predictions already fixed from the run, and pool orderings.
  - **Segmentation:** a per-image IoU Wilcoxon is fine.
  - **Orderings:** report the spread, not a test.
  - Keep the Holm correction.

### 11. The dead band can block zero-point updates (proposal Algorithm 1, lines 20–22) [Fix]
- The zero-point is only updated when the *scale* changes by more than θ.
- If the range *slides* without changing width, for example a pure mean shift on a signed layer, the scale stays put and the zero-point is never updated, so the shift is never tracked.
- **Fix:** trigger the update when either the scale or the zero-point changes. This affects signed layers only.

### 12. INT4 may destroy small models even without any shift (affects D4) [Ask]
- [Verify on the pilot] With 4-bit weights *and* 4-bit activations, small detectors like YOLOv8n often collapse to near-zero mAP under plain PTQ. ρ would then measure weight damage that ZeroBack-Q can't touch, since the proposal adapts activations only.
- **Suggestion:** run the INT4 experiments as **8-bit weights + 4-bit activations**, with the first and last layers at 8-bit. This isolates exactly what ZeroBack-Q fixes. The proposal doesn't specify weight bits at INT4, so this needs your OK.

### 13. Sentinel-2 dataset details to check (affects D2) [Verify]
- **Sen1Floods11:** I believe its Sentinel-2 images are L1C only, which is good for the input. The AOT would then have to be fetched from the matching L2A product by tile and date. Check that dates and tile IDs are provided.
- **CloudSEN12:** check whether its L2A data includes the AOT band.
- **Cloudy tiles:** heavily clouded tiles have no clear pixels to measure AOT on. Give them "AOT unknown" and keep them out of the haze bins, but still in the mixed streams.
- **Thin cloud and haze:** in the cloud task, haze and thin cloud partly *are* the labels. Hazy bins are harder for FP32 too. ρ handles this, but say so in the threats.

### 14. Jetson power is above the proposal's 2–5 W envelope (affects D1/GPU and P14)
- [Verify] Jetson boards with TensorRT INT8 support (Orin family) have lowest power modes around 7 W. The older Jetson Nano can run at 5 W but doesn't support INT8 in TensorRT.
- So the proxy cannot hit 2–5 W. Report energy per tile as relative (ZeroBack-Q vs static PTQ on the same board), which the proposal's "proxy" wording allows. Keep this in mind when choosing the board.

### 15. P² accuracy at p=0.999 in deep layers
- A deep layer may have only about 400 positions per channel per tile. The 99.9th percentile of 400 values is basically the maximum, so it's noisy. The proposal already flags this (Section 14.2).
- With per-tensor on hardware (item 5), the problem mostly goes away, because the whole tensor gives many more samples.

---

## Tier 3: small fixes

16. **Std vs variance:** Algorithm 1, line 8 averages the standard deviation, while Eq. 17 averages the variance. Pick Eq. 17 (variance) and correct the algorithm.
17. **Drift guard and the upper bound:** when the drift guard clips the scale, the zero-point uses the new lower bound, so the top of the range may fall below β. Log how often this happens.
18. **"Orbit-like" order isn't possible for SSDD/HRSID**, since they have no time or location metadata. For SAR, P19 becomes a clutter ramp plus 4 shuffles. Sentinel-2 can use acquisition date and track.
19. **Temperature scaling:** fit the temperature on the *clean* validation set, never on test bins. Otherwise the control is unfairly strong.
20. **Missing simple ablation:** "tracked 99.9th percentile only, no moments". At INT8, k=3.9 means the quantile clamp will almost always decide the top of the range. Reviewers will ask whether the moments add anything. [Ask, though it is close to the proposal's own "moments with quantile clamp" ablation.]
21. **SpaceNet needs a defined shift.** Suggested, within the proposal's "seasonal change" wording:
    - **SpaceNet 7:** calibrate on early months and stream later months (seasonal shift).
    - **SpaceNet 2:** calibrate on some cities and stream the others (geographic shift).

---

## Changes to locked decisions

| Decision | Change recommended | Type |
|---|---|---|
| P8 | 512 tiles from the *low-shift* part of the training split | Fix |
| P4 | Restart P² per tile. Same subsample in simulation and on Jetson; full data on a few runs as a check | Fix |
| P7 / Alg. 1 | Drop bias correction (warm-up = watch only); dead band checks scale *or* zero-point; use variance | Fix |
| D2 | Model input L1C; L2A used for AOT only; cloud-covered tiles get AOT "unknown" | Fix |
| P11 | SSDD inshore as one group; report "after convergence" scores too | Fix |
| D3 | Clutter bins within each sensor where possible | Fix |
| P19 | SAR: clutter ramp instead of orbit order | Fix |
| P22 | Paired bootstrap of the mAP difference for detection; no test over the 5 orderings | Fix |
| D1 / P15 | Hardware runs per-tensor ZeroBack-Q; try ONNX Runtime for runtime scales; INT4 hardware likely "not available" | Fix + Verify |
| Plan order | Add the **pilot gate** (item 6) before building the full method | Fix |

## Needs your or your supervisor's OK (outside the proposal)

1. Add per-tile **dynamic quantization** as a baseline, or soften the novelty claim (item 7). **Most important.**
2. Make **per-tensor** a main condition, not just an ablation (item 5).
3. INT4 experiments as **8-bit weights + 4-bit activations** (item 12).
4. Add the **"quantile only"** ablation (item 20).

---

## Addendum (2026-10-10): more errors found in the proposal itself

These are in addition to the algorithm and equation errors above. Those were also sent as a draft message.

1. **k\* at 4 bits is wrong.** Minimising Eq. (33) gives k\* ≈ 3.92 at 8 bits, which is correct, but ≈ 2.52 at 4 bits, not 2.8 (Section 11.5, Table 3). This was checked numerically.
2. **Sentinel-2 L2A has 12 bands, not 13.** Band B10 (cirrus) is dropped in L2A. "13 spectral bands" (Section 13) is only true for L1C.
3. **Algorithm 2 cross-references "Sec. VIII-A" to "VIII-E", which don't exist.** They should point to Sections 12.1–12.5.
4. **Algorithm 2 runs the whole evaluation on the edge board** (lines 1–6, all bins and orderings). This conflicts with INT4 kernels likely being unavailable there and with running simulation first. It should say that accuracy is evaluated in simulation and cost on the board.
5. **Overclaim: "so the loop cannot oscillate"** (Abstract). The drift guard caps the *size* of each step but doesn't prevent back-and-forth changes. Eq. (39) also widens exponentially, so "cannot diverge on any finite tile sequence" holds for any bounded step, and reviewers may call it trivial. Better wording: "bounds the per-tile change, and therefore the amplitude of any oscillation".
6. **Symbol ρ is used twice:** for the gap fraction in Eq. (23) and for the recovery ratio in Eq. (50).
7. **Eq. (21):** "T_eff = 1/η, equivalently η = 1 − exp(−1/T_eff)". These two are only approximately equal when η is small, not exactly equivalent.
8. **T90 is defined on mAP** (Section 12.4), but mAP can't be computed per tile. It needs a sliding window of tiles, and the window size should be stated.
9. **State memory (Eq. 46):** "16 scalars per channel" doesn't count the lower-quantile tracker for signed layers. At tens of thousands of channels, the state is about 1–2 MB, which is a large share of the "few MB" of on-chip memory the proposal assumes. This is worth stating honestly.
10. **Power envelope:** the proposal says the board runs under "two to five watts", but TensorRT-capable Jetson boards with INT8 support likely have minimum power modes around 7 W [Verify].
11. **Missing text:** several paragraphs (Sections 2, 4, 8, 14.4) start mid-sentence, a reformatting loss that is already known.
