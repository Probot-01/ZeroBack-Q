# Fake-quant vs integer agreement (plan 1.9, G13)

Every quantized number in the paper comes from the simulation (fake-quant in PyTorch, P13). This
check makes sure the simulation computes what integer kernels compute, before any result is
reported (P17, gate G13). It runs first on one model in Phase 1 and again on the board.

**What runs.** Static PTQ, INT8 per-tensor (the hardware granularity, Eq. 44), MSE-calibrated on
`calib_ids.json`, for the HRSID YOLOv8n seed 0 checkpoint. It is scored twice on the same fixed
sample of 64 validation tiles (seeded, no test tile):

- in the simulation (`QuantModel`), on the GPU;
- on integer kernels in ONNX Runtime (CPU, `quant/integer.py`): each quantized convolution
  becomes `QuantizeLinear` → `ConvInteger` (uint8 codes × 8-bit weight codes, int32 sums) →
  rescale by s_x · s_w → add the folded bias. Everything outside the convolutions (SiLU,
  concatenation, upsampling, box decoding, NMS) stays FP32 on both paths, as in the placement
  spec.

**Checks and tolerances** (set in `configs/integer/default.yaml` before the run):

| Check | Pass |
|---|---|
| Each convolution alone, fed the simulation's own input | no code differs, and the output differs by at most 1e-4 of its largest value |
| mAP50 on the sample, integer minus simulation | within ±0.005 |

The note also reports how many codes differ end to end. A code that lands exactly on a rounding
boundary can come out one step apart, because the two paths add the same numbers in a different
order. That difference then carries through the later layers. This part is reported but not
judged; the mAP50 check covers its effect.

## On Kaggle

Same notebook as the pilot, `colab/kaggle_pilot.ipynb`, with the newest `zbq-pilot.bundle` in your
dataset and the training notebook's output as input. Set `TASK = "integer"` and
`DATASET = "hrsid"`, then Save & Run All. It needs the HRSID data and seed 0 only. Download
`grss_results.zip` and add it here.

The command is `python -m quant.agreement --dataset hrsid --device cuda:0 --runs-dir <runs>`.

## What comes out

In `runs/integer/hrsid/`: `agreement.md` (the note and verdict), `agreement.json` and
`layers.csv` (every convolution: isolated check and end-to-end code differences). The ONNX
graphs are written to `onnx/` there, and both paths' predictions go into the run record.

## Found while building it

- The U-Net's ResNet encoder keeps its BatchNorms as `.bn1`/`.bn2` beside `.conv1`/`.conv2`.
  BN folding did not catch them: 17 of 30 in ResNet-18 were left unfolded, so their weights were
  quantized before BN, which an integer engine would not do. `fold_all_bn` now folds them, and a
  test checks that every BatchNorm of both U-Nets is folded with FP32 output unchanged. YOLOv8 was
  not affected. No quantized U-Net result had been produced yet.
- Weights go to ONNX Runtime as uint8 with zero point 128, which is exactly the int8 codes. On x86
  CPUs without VNNI, ONNX Runtime's uint8 × int8 kernels can saturate.
