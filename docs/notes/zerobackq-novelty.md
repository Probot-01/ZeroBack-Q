# ZeroBack-Q: what is actually novel

Date: 2026-10-18. Based on a re-read of the proposal (Sections 4, 6, 8, 11, 12 and 14.1) and our locked methodology. No literature search has been done for work after 2023, so this ranking assumes no newer paper has done the same thing.

## What the proposal claims (Section 4 and Section 14.1)

1. A distortion model that separates clipping error from rounding error and identifies the frozen clipping range as the main fixable source of loss.
2. The ZeroBack-Q rule: running averages of moments, a P² tail estimate, skew-corrected k-sigma bounds and a drift guard.
3. A cost model: O(C) memory per layer and one forward pass per tile.
4. An evaluation protocol that measures calibration (of the quantizer and of the confidence scores) alongside accuracy, binned by physical shift.
5. An empirical characterisation of how haze and SAR speckle change low-bit dynamic ranges (Section 14.1).
6. A hardware assessment on an edge board (Section 14.1).

## How strong each one is

| # | Novelty | Strength | Why |
|---|---|---|---|
| A | **Measuring the problem**: how haze, sun angle and sea clutter damage low-bit EO models, per layer and per severity bin (claim 5, Objective 2) | **Strong** | None of the 17 references measures this. [4] only says SAR PTQ is sensitive to calibration data. It stands even if ZeroBack-Q only partly works. |
| B | **Recalibrating the quantizer itself, at use time, with no labels**: running averages carried from training [3] into deployment, updated causally between tiles (claim 2) | **Strong as a package, weak piece by piece** | Running averages of ranges [3], P² [16], k-sigma clipping [13] and "adapt statistics, not weights" [5] all exist. What is new is combining them so that they run in orbit with no labels, no extra pass, fixed integer kernels (a table rewrite between tiles, Eq. 45), and a hard bound on each update (drift guard, Eqs. 36–40). |
| C | **Targeting the quantizer, not normalisation layers** | **Medium** | Test-time adaptation methods [5], [6] change normalisation layers, so the clipping mismatch is left as it was. It's a framing point that supports B, not a contribution on its own. |
| D | **Evaluation protocol**: quantizer fidelity, confidence calibration (ECE, D-ECE) and dynamics (T90, order sensitivity) measured together, per physical bin, with oracle-bound and temperature-scaling controls (claim 4) | **Medium** | Each metric is known. Using all of them together for onboard quantization under physical shift is new, and it makes the claims checkable. |
| E | **Distortion model** (claim 1) | **Weak** | Splitting error into clipping and rounding is standard (ACIQ [13]). Only the shift-specific part (moment gap, Eq. 10; excess distortion, Eq. 11) adds anything. |
| F | **Cost model** (claim 3) | **Weak** | Correct, but straightforward. It supports the claims rather than being a contribution. |
| G | **Hardware assessment** (claim 6) | **Weak to medium** | Useful evidence, but only the per-tensor version can run, and INT4 is likely unavailable on the Jetson. |

## Components that are not new on their own

These are building blocks inside the contributions above. Cite them where they're used, and don't present any one of them as new by itself:
- Running averages of activation ranges: Jacob et al. [3], during training.
- Adapting the quantization range at run time: dynamic quantization (PyTorch, ONNX Runtime).
- P² quantile tracking [16], analytic k-sigma clipping [13], and adapting statistics instead of weights [5].

## Framing for the paper

Keep all six contributions the proposal claims. The strength ratings above show where each one needs careful wording, not whether to drop it.
1. **Distortion model** (E): the clipping/rounding split (Eqs. 5–8) and the Gaussian k* (Eq. 33) already exist in ACIQ [13], which the proposal cites. Claim only the shift part as new: the moment gap (Eq. 10), the excess distortion under shift (Eq. 11) and clipping mass as a diagnostic (Eq. 12). Word it as "extends [13] to orbital domain shift".
2. **ZeroBack-Q rule** (B, C): the core novelty is **moving averages used during inference, not only during training**. Jacob et al. [3] track activation ranges with moving averages only while training and then freeze them; ZeroBack-Q keeps them running in orbit, with no labels, causally between tiles, and bounded by the drift guard. Present it as the first label-free, causal, bounded test-time recalibration of the quantizer for onboard use.
3. **Cost model** (F): keep it as stated.
4. **Evaluation protocol** (D): keep it as stated.
5. **Empirical characterisation** (A): the strongest one, so give it the most weight.
6. **Hardware assessment** (G): keep it, and state that it covers the per-tensor version.

## What could weaken this

- **The pilot finds no accuracy loss to recover.** Then B has nothing to show, and A becomes the main result.
- **A 2023–2026 paper already does test-time quantizer adaptation.** The literature search on 2026-10-18 found close work (FORGE, LeanTTA, AQR) but none that rewrites the quantizer's own ranges online for EO data. Keep the wording precise: direct scale and zero-point rewrite, tail-aware bounds, drift guard and dead band, strict next-tile causality, CNNs on EO and SAR data onboard. Details: /mnt/project-files/grss/zerobackq-verification-2026-10-18.md
