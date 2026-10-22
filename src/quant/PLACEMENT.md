# Quantizer placement spec (plan 1.6)

Simulation (fake-quant, PyTorch). Applies to YOLOv8n/s and the ResNet-18/34 U-Net alike.

| Item | Rule |
|---|---|
| BatchNorm | Folded into the preceding convolution before calibration (`fold_all_bn`): Conv2d→BatchNorm2d inside an `nn.Sequential`, and sibling `conv<k>`/`bn<k>` attributes: Ultralytics `Conv` (`.conv`/`.bn`) and the ResNet stem and blocks of the U-Net encoder (`.conv1`/`.bn1`, `.conv2`/`.bn2`; before plan 1.9 these 17 of 30 BatchNorms in ResNet-18 stayed unfolded). Every BatchNorm of YOLOv8 and both U-Nets is folded (tested). |
| Activations | One quantizer at the **input of every convolution** (methodology v2 §5, Provisional). Unsigned when the calibration minimum is ≥ 0 (α pinned at 0, Eq. 30), signed otherwise (SiLU; lower-quantile tracker, P6). |
| Weights | 8 bits in every run (INT8 and W8A4, Q5), per output channel, symmetric, scale from max\|w\|. |
| Concatenations (C2f, neck), residual adds, SPPF max-pool, upsampling | No quantizer of their own. Their output is quantized where it enters the next convolution, so the inputs of a concatenation share one scale in the per-tensor variant. Whether integer kernels need extra requantization at the concat is checked in hardware spike A (1.13). |
| Detection head | Each convolution of `cv2`/`cv3` gets an input quantizer like any other. The DFL convolution has fixed weights and is wrapped too. Box decoding and NMS stay in FP32. |
| Segmentation head | The final 3×3 convolution of the U-Net head is quantized like any other. |
| First and last layers | In W8A4 runs the first convolution and the last layers keep 8-bit activations (Q4). For YOLOv8 the last layers are the final convolution of each of the 6 `cv2`/`cv3` branches (the DFL convolution has fixed weights and is not counted). For the U-Net it is the last convolution in execution order. Found by running one example input; it can be overridden by name. |
| Granularity | Per-channel and per-tensor activation scales in simulation; per-tensor only on hardware (Eq. 44). |
| Static calibration | Two passes over the calibration tiles: range, then a 2048-bin histogram. MSE-optimal bounds on a grid (200 upper bounds when unsigned, 40 × 40 when signed); min-max also reported. The oracle is the same procedure on one bin's tiles. |
| ZeroBack-Q | Attached to every activation quantizer (`zbq.attach`). |
