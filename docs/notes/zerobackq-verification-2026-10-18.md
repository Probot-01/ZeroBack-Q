# ZeroBack-Q: verification checks (2026-10-18)

These checks cover the [Verify] items in methodology v2, the hardware facts and a 2021–2026 literature search. Each fact gives its source. Items marked "not found" could not be confirmed from a primary source.

## 1. Datasets

| Dataset | What was checked | Result | Effect on the plan |
|---|---|---|---|
| CloudSEN12 (Aybar et al., Sci. Data 2022) | L1C/L2A, AOT, dates | Both L1C and L2A are included. L2A carries the **AOT** band. Each patch's metadata gives the full S2 product ID (with the MGRS tile), the date and the projection. 49,400 patches (2,000 high-quality ROIs × 5). Classes: clear, thick cloud, thin cloud, shadow. | Fits the plan as is. AOT comes from the dataset itself. Use the original CloudSEN12: CloudSEN12+ (2024) documents only L1C, so its AOT would have to be fetched by product ID. |
| Sen1Floods11 (Bonafilia et al., CVPRW 2020) | Level, dates, IDs | **L1C**, 13 bands. 446 hand-labelled 512×512 chips from **11 flood events**. Dates are given per event and the chips are georeferenced. S2 tile IDs: not found. | AOT can be fetched from L2A by date and location. **New risk:** with only 11 events, AOT bins will be confounded with the event (place and season). Report bin composition per event. |
| SSDD (Zhang et al., Remote Sens. 2021) | Test size, inshore count, sensor | 1,160 images, 928 train / 232 test. Test: **46 inshore, 186 offshore**. Sensors: RadarSat-2, TerraSAR-X, Sentinel-1. Sensor per image: **not found**. | Confirms "inshore as one group" (46 is too few to split three ways). Within-sensor bins may not be possible (see 4). |
| HRSID (Wei et al., IEEE Access 2020) | Size, sensors, splits | 5,604 images of 800×800, 16,951 ships. Sensors: Sentinel-1B, TerraSAR-X, TanDEM-X. 3,642 train / 1,962 test (secondary source). Inshore/offshore labels exist (18.4% inshore). Sensor per image: **not found**. | Inshore/offshore split is available. Same sensor issue as SSDD. |
| SpaceNet 2 (Van Etten et al., arXiv:1807.01232) | Cities, sensor | WorldView-3. Las Vegas, Paris, Shanghai, Khartoum. 302,701 footprints. | The "across cities" split is feasible. |
| SpaceNet 7 (Van Etten et al., CVPR 2021) | Months, sensor | Planet monthly mosaics, about 4 m, RGB. 101 AOIs over 18–26 months (2017–2020). | The "across months" split is feasible. RGB only, so the first layer differs from the Sentinel-2 model. |
| Sentinel-2 | Band counts, AOT | L1C has 13 bands. L2A has 12 (B10 dropped) and includes an AOT map at 10/20/60 m. | Confirms our earlier correction of the proposal's L2A band count. |

## 2. Hardware (TensorRT on Jetson Orin)

| Question | Result | Effect on the plan |
|---|---|---|
| INT4 activations for conv | **No.** TensorRT supports INT4 for weights only (block-quantized GEMM). INT4 activations: "No". | Confirms P15. INT4 runs are simulation only. |
| Runtime activation scales | A scale cannot be an engine input: it must be a build-time constant. A **refittable engine can be given new Q/DQ scales by refit**, but refit needs inference paused and has a cost the docs don't quantify. | New option for P16: refit between tiles. Tiles are processed one after another anyway, so the cost to measure is refit latency per tile. |
| Activation granularity | INT8 activations are **per-tensor only**; weights can be per-channel. | Confirms per-tensor as the deployable version on hardware. |
| ONNX Runtime with a graph-input scale | The CPU QLinearConv kernel reads the scales on every call. Graph fusion can fall back to float when a bias scale isn't constant (from source code, untested). The TensorRT execution provider needs constant scales. | ONNX Runtime CPU is a possible path, but slower than the GPU. |
| Lowest power modes | Orin Nano 7 W; Orin NX 10 W; AGX Orin 15 W. | Confirms the board can't reach the proposal's 2–5 W. Report cost relative to static PTQ, as planned. |

## 3. Literature 2021–2026: the novelty check

| Work | What it adapts | Overlap |
|---|---|---|
| FORGE, arXiv:2609.01683 (2026) | Forward-only per-channel re-normalisation around int8 convs on a microcontroller | Close; mean and variance only; not EO |
| LeanTTA, arXiv:2503.15889 (2025) | Normalisation statistics on quantized models; quantizer fixed | Backprop-free, but stateless and leaves the quantizer untouched |
| ZOA, ACM MM 2025, arXiv:2508.02180 | Extra parameters by zeroth-order optimisation | Quantizer untouched; two passes |
| FOA, ICML 2024, arXiv:2404.01650 | Prompts by CMA-ES | Tested on quantized ViTs; quantizer untouched |
| TTAQ, arXiv:2412.09899 (2024) | BN, with gradients | States that quantizer parameters "cannot be updated"; useful as motivation |
| AQR, WACV 2026, arXiv:2511.03148 | Per-channel quantile alignment, full precision | Similar quantile idea, but no quantizer |
| Du et al., arXiv:2309.02150 (2023) | BN statistics onboard a satellite VPU (FP16) | The only onboard-satellite TTA paper found; not quantized |

**Verdict:**
- No listed paper rewrites the quantizer's own scale, zero-point or clipping bounds online under domain shift.
- No paper found does quantized test-time adaptation for remote sensing.
- ZeroBack-Q's differences to stress: direct scale and zero-point rewrite (Eq. 45); tail-aware bounds (skew term, P² quantile, k-sigma); drift guard and dead band; strict next-tile causality; CNN detectors and segmenters on EO and SAR data, onboard.

## 4. New issues the checks raised

1. **Sensor per image (SSDD, HRSID) not found.** Within-sensor clutter bins need it.
   - Check the annotation files at M1.
   - If sensor isn't recorded, infer it from pixel spacing where possible. Otherwise bin per dataset and report the clutter–sensor confound as a limitation.
2. **Sen1Floods11 event confound.** 11 events means AOT bins mix with place and season. Report bin composition and per-event results.
3. **TensorRT refit path.** Add "refit between tiles" to the P16 spike and measure its latency.

## Sources

- CloudSEN12: https://www.nature.com/articles/s41597-022-01878-2 ; https://huggingface.co/datasets/csaybar/CloudSEN12-high
- CloudSEN12+: https://pmc.ncbi.nlm.nih.gov/articles/PMC11399688
- Sen1Floods11: https://github.com/cloudtostreet/Sen1Floods11 ; https://openaccess.thecvf.com/content_CVPRW_2020/papers/w11/Bonafilia_Sen1Floods11_A_Georeferenced_Dataset_to_Train_and_Test_Deep_Learning_CVPRW_2020_paper.pdf
- SSDD: https://www.mdpi.com/2072-4292/13/18/3690
- HRSID: https://github.com/chaozhong2010/HRSID
- SpaceNet: https://arxiv.org/abs/1807.01232 ; https://openaccess.thecvf.com/content/CVPR2021/papers/Van_Etten_The_Multi-Temporal_Urban_Development_SpaceNet_Dataset_CVPR_2021_paper.pdf
- Sentinel-2: https://sentinels.copernicus.eu/sentinel-data-access/sentinel-products/sentinel-2-data-products/collection-1-level-1c ; https://sentinels.copernicus.eu/-/collection-1-level-2a
- TensorRT: https://docs.nvidia.com/deeplearning/tensorrt/latest/inference-library/quantized-types-schemes.html ; https://docs.nvidia.com/deeplearning/tensorrt/api/c_api/classnvinfer1_1_1_i_quantize_layer.html ; https://docs.nvidia.com/deeplearning/tensorrt/11.4.0/inference-library/refitting-engines.html
- Jetson power modes: https://docs.nvidia.com/jetson/archives/r36.5/DeveloperGuide/SD/PlatformPowerAndPerformance/JetsonOrinNanoSeriesJetsonOrinNxSeriesAndJetsonAgxOrinSeries.html
- ONNX Runtime: https://github.com/microsoft/onnxruntime/blob/main/onnxruntime/core/providers/cpu/quantization/qlinearconv.cc
- FORGE: https://arxiv.org/abs/2609.01683 ; LeanTTA: https://arxiv.org/abs/2503.15889 ; ZOA: https://arxiv.org/abs/2508.02180 ; FOA: https://arxiv.org/abs/2404.01650 ; TTAQ: https://arxiv.org/abs/2412.09899 ; AQR: https://arxiv.org/abs/2511.03148 ; Du et al.: https://arxiv.org/abs/2309.02150
