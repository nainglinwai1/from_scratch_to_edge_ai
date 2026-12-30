# Case Study: A Smart Recycling Bin That Learns to See Its Contents

**Week 9 — Compiling for the SG2002 NPU with TPU-MLIR** · **Illustrative composite**

> **Read this first.** This is an original, illustrative composite built from public
> technical facts about the SG2002/CV181x toolchain, not a report of a specific
> deployment. Scenario numbers are illustrative unless marked as the verified Week 9
> TinyCNN benchmark. Hardware and toolchain facts are cited in §7.

## 1. Scenario and constraints

A university pilot installs "smart" recycling bins with a downward-facing camera and
an SG2002-based board: a 1 TOPS (trillion operations per second) NPU rated for INT8
(8-bit integer) arithmetic and 256 MiB of memory shared with Linux (vendor label
"256 MB") [1]. Each dropped item must be classified into six streams: paper,
cardboard, plastic bottle, glass, metal can, or contamination. The bin is offline,
images stay on device, and the enclosure is fanless. A frame arrives every 400 ms;
the team budgets 60 ms for capture, preprocessing, inference, postprocessing, and
display. A CPU baseline on the board took about 1.1 s per frame, so the target is an
INT8 `.cvimodel` on the NPU with at least 93% held-out accuracy and p95 end-to-end
latency under 60 ms.

## 2. Baseline and handoff from training

The team trained a compact CNN in PyTorch: four convolution blocks and a linear head,
about 0.9 million parameters (illustrative), input 96×96 RGB, six logits. On 4,000
held-out in-domain images it reached 94.2% accuracy. Following Week 8, they exported
to ONNX with fixed batch 1, passed `onnx.checker`, and matched ONNX Runtime outputs
to PyTorch within 10⁻⁵. They saved 500 raw camera frames as a calibration set. Their
training preprocessing was resize to 96×96, divide by 255, then
`(p/255 − 0.5) / 0.5`. TPU-MLIR's image node computes `(pixel − mean) × scale` on raw
0..255 pixels [4], so the equivalent recipe is `mean = 0.5 × 255 = 127.5` and
`scale = 1 / (255 × 0.5) = 0.007843137`. That `scale` is a multiplier.

## 3. Compiling the model

**Preprocessing mistake.** The first `model_transform.py` run used `--mean 127.5` but
`--scale 127.5`, confusing the denominator with its reciprocal. The layer comparison
still passed because both ONNX and MLIR saw the same wrongly scaled input. Calibration
then recorded an input range near ±16,000 and a quantization scale around 127 instead
of about 0.0078. The build gates passed, but a smoke test collapsed. The fix was to
derive both numbers from the recipe and verify that the preprocessed test tensor
spans roughly −1..+1. This mirrors the verified Week 9 TinyCNN mistake in which
passing the divisor 78.5655 as `--scale` inflated the input threshold from 2.8214865
to 17,415.73 and the qscale from 0.022216 to 137.13.

**Calibration domain.** The next run calibrated on 400 generic stock photos resized
to 96×96. Compilation succeeded and both gates passed, yet held-out accuracy fell to
88.9% (illustrative), 5.3 percentage points below FP32. Those images had the wrong
lighting, perspective, and object scale. Re-calibrating on 300 frames from real bins
recovered accuracy to 93.6% (illustrative), a 0.6 pp drop from FP32. The verified
TinyCNN experiment shows the same effect: calibrating on 100 random-noise images
passed the gates but dropped 2,000-image accuracy from 97.75% to 97.35%.

**Operator support.** An early graph contained a squeeze-and-excitation block with a
global reduction op. TPU-MLIR left it outside the NPU set, risking CPU fallback and
mid-graph copies that would break the 60 ms budget. Using the supported-operations
appendix [3][4] and the layer list, the team replaced the block with a supported
average-pool path, re-exported, and confirmed all compute layers appeared in the
compiled tensor list. Accuracy changed by about −0.2 pp before quantization
(illustrative).

**INT8 versus BF16.** They compiled both for `--processor cv181x`: INT8 with the
500-image calibration table, and BF16 without one [4]. The INT8 `.cvimodel` was about
0.93 MB and BF16 about 1.83 MB (illustrative). Both met the accuracy target in the
simulator, BF16 slightly closer to FP32 logits. They chose INT8 because the SG2002's
1 TOPS rating is for INT8; BF16 remained an accuracy fallback.

## 4. Validation on the board

They copied the `.cvimodel` to the LicheeRV Nano and wrote a small `cviruntime`
program using `cviruntime.h`: `CVI_NN_RegisterModel`, `CVI_NN_GetInputOutputTensors`,
`CVI_NN_Forward`, and `CVI_NN_CleanupModel` [5]. The host normalized each frame with
`(p/255 − 0.5) / 0.5` and filled the input tensor. Prediction parity with the
simulator on a fixed frame was exact. On board, median inference latency was 28 ms
and p95 was 31 ms (illustrative), leaving room for capture, resize, and display.

## 5. Results (illustrative scenario numbers)

| Item | FP32 baseline (CPU) | BF16 cvimodel | INT8 cvimodel |
|---|---:|---:|---:|
| Size | ~3.6 MB ONNX | ~1.83 MB | ~0.93 MB |
| Held-out accuracy (4,000 images) | 94.2% | 93.7% | 93.6% |
| Inference latency | ~1,100 ms/frame | not measured | 28 ms median, 31 ms p95 on board |
| All compute layers on NPU | — | yes | yes |

> **Verified Week 9 TinyCNN benchmark (measured, not scenario numbers).** 2,000
> MNIST test images, TPU-MLIR v1.28.1 simulator: ONNX FP32 425,503 B → INT8 cvimodel
> 111,984 B (3.80× smaller), accuracy 97.80% → 97.75% (−0.05 pp); BF16 cvimodel
> 217,624 B, 97.75%. Ablation on first 200 images: normalized 99.5% vs raw 94.5%.
> Simulator results only; no on-board latency was measured in Week 9.

## 6. Discussion questions and instructor answers

**Q1. Why did the layer comparison pass despite the wrong `--scale`?**
*Answer:* `model_transform` compares ONNX and MLIR on the same preprocessed input;
both used the wrong `(p − mean) × scale`, so they agreed. The check validates
translation consistency, not the recipe. Inspect `tinycnn_in_f32.npz` or the
calibration table's `input` row.

**Q2. Both calibration runs passed the gates; why did accuracy differ?**
*Answer:* The gates compare one test input with similarity thresholds, not the test
distribution. Stock photos produced unrepresentative activation ranges. In-domain
calibration fixed the thresholds; only a held-out evaluation revealed the gap.

**Q3. Why replace the unsupported block instead of accepting CPU fallback?**
*Answer:* Fallback splits the graph, adds CPU–NPU data transfers, and would likely
exceed the 60 ms p95 budget. The supported-ops list and layer list reveal fallback;
a supported equivalent keeps the graph all-NPU at a small, measured accuracy cost.

**Q4. The board reported 93.4% while the simulator reported 93.6%. Is this a bug?**
*Answer:* Not necessarily: board accuracy uses different camera frames and host
preprocessing. What matters is input parity with the simulator, and reporting board
numbers separately. Week 9 simulator accuracy must never be presented as board
accuracy.

## 7. Sources consulted

All links opened and checked on 2026-12-30. Scenario numbers are illustrative; the
sources support hardware and toolchain facts.

1. Sipeed. *LicheeRV Nano* (Sipeed Wiki). SG2002, 1 TOPS INT8 NPU, 256 MB DDR3.
   https://wiki.sipeed.com/hardware/en/lichee/RV_Nano/1_intro.html. Accessed 2026-12-30.
2. Seeed Studio. *Deploy Monocular Depth Estimation (FastDepth INT8) on reCamera.*
   SG2002/CV181x workflow with `model_transform.py`, `run_calibration.py`,
   `--processor cv181x`, tolerance `0.85,0.45`, `.cvimodel`, `cviruntime`.
   https://wiki.seeedstudio.com/recamera_deploy_monocular_depth/. Accessed 2026-12-30.
3. Sophgo. *TPU-MLIR* (GitHub repository).
   https://github.com/sophgo/tpu-mlir. Accessed 2026-12-30.
4. Sophgo. *TPU-MLIR Appendix.02: CV18xx Guidance.* Preprocessing
   `(x − mean) × scale`, BF16/symmetric INT8, calibration ~100–1,000 images.
   https://github.com/sophgo/tpu-mlir/blob/master/docs/quick_start/source_en/Appx.02_cv18xx_guide.rst.
   Accessed 2026-12-30.
5. Sophgo. *cviruntime C API header (`cviruntime.h`).*
   https://github.com/sophgo/cviruntime/blob/master/include/cviruntime.h. Accessed 2026-12-30.
6. Jacob, B., et al. (2018). *Quantization and Training of Neural Networks for
   Efficient Integer-Arithmetic-Only Inference.* arXiv:1712.05877.
   https://arxiv.org/abs/1712.05877. Accessed 2026-12-30.
