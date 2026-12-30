# Case Study: A Visual Inspection Camera on a 1 TOPS Edge Board

**Week 8 — Model Optimization in Practice** · **Illustrative composite**

> **Read this first.** An original, illustrative composite synthesized from public technical facts about edge AI/NPU deployment, not a report of a specific company's deployment. Scenario numbers are illustrative unless marked as the verified Week 8 TinyCNN benchmark; hardware facts are cited in §7.

## 1. Scenario and constraints

A small manufacturer's conveyor carries metal brackets. A camera flags missing grommets or misaligned clips before packing; a missed defect is a return, a false reject is scrap.

The cell runs offline; customer drawings are confidential, so images stay on site. The target is a LicheeRV Nano-class board with an SG2002-class system on chip (SoC): a 1 TOPS (trillion operations per second) 8-bit integer (INT8) neural processing unit (NPU) and 256 MiB of SiP (system-in-package) memory shared with Linux — vendor spec 2 Gbit, written "256 MB" [1] — in a fanless enclosure. At 30 frames per second (FPS) a frame lasts 33.3 ms: ~25 ms for inference, ~8 ms for capture, preprocessing, non-maximum suppression (NMS), and reject output.

## 2. The baseline problem

The baseline is a 30.0-million-parameter single-stage detector trained in PyTorch at 640×640 RGB. Its FP32 (32-bit floating point) weights alone need 30,000,000 × 4 = 120,000,000 bytes = 120 MB (114.4 MiB), 45% of the 256 MiB before activations, runtime, or Linux.

Compute fails too: the convolutions cost ~47.2 billion floating-point operations (GFLOPs) per frame, so even at the 1 TOPS peak that is 47.2 ms, above the 33.3 ms period; real kernels rarely reach peak. PyTorch cannot drive the NPU, which runs a compiled INT8 `.cvimodel`, not `.pt`. On the board CPU, FP32 exceeded RAM and ran only with swap, at >10 s/frame. Both budgets fail.

## 3. The engineering process

**(a) Measure the baseline.** Parameters (30.0 M), size (120 MB), mAP@0.5 (mean average precision at 0.5 intersection-over-union) on a held-out test set, and latency (warm-up; median/p95). Baseline: 96.80%. Targets: ≤2.00 percentage points (pp) mAP loss, ≥30 FPS median, ≥25 FPS p95, memory headroom.

**(b) Cut resolution, 640→320.** Pixel positions fall 4× (409,600→102,400) and conv FLOPs ~4×. FP32 at 320 scored 95.90% (−0.90 pp); the smallest defect shrank ~10 px→5 px and its recall fell ~2.2 pp, so we stopped.

**(c) Export to ONNX.** Open Neural Network Exchange (ONNX) export in eval mode: fixed 1×3×320×320 input, opset 17, batch 1. Run `onnx.checker`, compare outputs (max absolute difference <1e-5), inspect ops. Keep static shapes and standard convolutions; unusual activations or dynamic reshapes are replaced first, as NPU operator support is narrower [2][3][6].

**(d) Quantize.** 300 training-split calibration images matching the deployment camera, lens, lighting, and preprocessing. Static post-training quantization (PTQ) fixes activation ranges without retraining [4][5]. Weights 120 MB→30 MB (4.0×). Earlier bench images (different lens/lighting) scored 93.10% (−3.70 pp); in-domain images gave 95.40% (−1.40 pp).

**(e) Compile.** TPU-MLIR converts ONNX to MLIR, calibrates with the same 300 images, and compiles for the SG2002/CV181x NPU to an INT8 `.cvimodel` loaded by `cviruntime` [2][3]. Two unmappable ops were replaced with supported equivalents, placing the whole network on the NPU. File ~31.4 MB: 30 MB weights plus scales, biases, metadata.

**(f) Benchmark.** Measure inference latency (median/p95 after warm-up), end-to-end latency, peak memory, and a 30-minute fanless soak. Inference: 22.4 ms median, 25.8 ms p95; ~5 ms measured overhead gives 27.4 ms median (36.5 FPS), 30.8 ms p95 (32.5 FPS), inside 33.3 ms. If accuracy fails: more calibration data, then quantization-aware training (QAT), then adjust resolution. No CPU fallback.

## 4. Results

**Table 1. Illustrative scenario numbers — not measured by the course. Targets: <2 pp, ≥25–30 FPS.**

| Item | Baseline (FP32) | Optimized (INT8) |
|---|---:|---:|
| Input | 640×640 | 320×320 (4× fewer pixel positions) |
| Weight memory | 120 MB (114.4 MiB) | 30 MB (28.6 MiB); ~31.4 MB `.cvimodel` |
| Accuracy (mAP@0.5) | 96.80% | 95.40% (−1.40 pp) |
| Inference latency | Not runnable on NPU; CPU+swap >10 s/frame | 22.4 ms median; 25.8 ms p95 |
| End-to-end throughput | Not viable (<0.1 FPS) | 36.5 FPS median; 32.5 FPS p95 |
| Memory | Exceeded 256 MiB; required swap | ~66 MiB inference process; fits |

INT8 alone was not enough: the 640×640 quantized model ran at ~90 ms/frame (~11 FPS), faster, but still too slow. Resolution cut pixel positions and conv FLOPs ~4×; INT8 cut weight storage 4× and unlocked the NPU.

> **Verified Week 8 benchmark (measured, not scenario numbers).** TinyCNN, 10,000-image MNIST test set, ONNX Runtime 1.20.1 CPU, batch 1, 1,000 timed runs after warm-up. FP32 → static INT8: size 425,503 → 116,881 bytes; accuracy 98.49% → 98.44% (−0.05 pp). Dynamic INT8 (113,843 bytes, 98.48%) was slower than FP32 (0.0592 vs 0.0394 ms); static INT8 was 0.0236 ms. Desktop CPU timings do not predict NPU speed.

## 5. Lessons learned

- **Measure first, on the target.** The baseline (120 MB, 47.2 GFLOPs, seconds/frame) ruled out the plan before tuning.
- **Calibration data must match deployment.** Same camera, lens, lighting, exposure, preprocessing. A mismatched set cost 2.30 pp (3.70 vs 1.40 pp).
- **INT8 speedups depend on hardware.** Dynamic INT8 was slower than FP32 on the desktop CPU; INT8 is native on the NPU. Verify on the board.
- **Resolution is a huge lever with an accuracy risk.** 640→320 cuts pixel positions and conv FLOPs ~4×, but small defects lose pixels; check per-class recall.
- **Operator compatibility matters.** Unsupported ops may fall back to the CPU or block compilation; confirm every layer runs on the NPU.
- **Report accuracy drops honestly.** Give metric, test split, calibration source, hardware/runtime, batch size, and median/p95. "4× smaller" applies to weights; the compiled file is slightly larger.

## 6. Discussion Questions and Instructor Notes

**Q1. The frame lasts 33.3 ms; why is inference budgeted at ~25 ms, and what would you measure?**  
Suggested answer: Capture, resize, normalization, NMS, and reject output also take time, some on the CPU. Timestamp each stage and check p95, including memory copies.

**Q2. Why reduce resolution before quantizing, and what accuracy risk must you check?**  
Suggested answer: Resolution cuts pixel positions, FLOPs, and activation memory ~quadratically; quantization cuts weight memory and enables the NPU. Check per-class recall on the smallest defects; improve optics or tile first.

**Q3. First INT8 run lost 3.70 pp; second lost 1.40 pp. What changed?**  
Suggested answer: The first calibration set did not match the line's camera, lighting, and preprocessing, so activation ranges were wrong. Static PTQ does not retrain; use 100–500 representative training images.

**Q4. A colleague says "INT8 is always faster." How do you respond?**  
Suggested answer: No: on the Week 8 CPU, dynamic INT8 was slower than FP32 (0.0592 vs 0.0394 ms). INT8 is native on SG2002, but at 640×640 it still took ~90 ms/frame.

**Q5. Two operators could not be mapped to the NPU. Why does that matter?**  
Suggested answer: They may run on the CPU or fail to compile; fallback adds latency and memory copies mid-graph, so "it runs" is not "30 FPS". Validate the `.cvimodel`.

## 7. Sources Consulted

All links resolved on 2026-12-30; sources support hardware/toolchain facts, not scenario numbers.

1. Sipeed Wiki. "LicheeRV Nano." SG2002, 1 TOPS INT8 NPU, 2 Gbit (256 MByte) DDR3. https://wiki.sipeed.com/hardware/en/lichee/RV_Nano/1_intro.html. Accessed 2026-12-30.
2. Sophgo. "TPU-MLIR." MLIR compiler, ONNX front end, INT8 calibration. https://github.com/sophgo/tpu-mlir. Accessed 2026-12-30.
3. Seeed Studio. "Deploy Monocular Depth Estimation on reCamera (FastDepth INT8)." SG2002/CV181x pipeline: ONNX → MLIR → calibration → `.cvimodel` → `cviruntime`. https://wiki.seeedstudio.com/recamera_deploy_monocular_depth/. Accessed 2026-12-30.
4. Jacob, B., et al. (2018). "Quantization and Training of Neural Networks for Efficient Integer-Arithmetic-Only Inference." https://arxiv.org/abs/1712.05877. Accessed 2026-12-30.
5. ONNX Runtime. "Quantize ONNX Models." Static calibration, dynamic quantization, quantize–dequantize graphs. https://onnxruntime.ai/docs/performance/model-optimizations/quantization.html. Accessed 2026-12-30.
6. Ultralytics. "Model Deployment Options." Export formats and edge NPUs. https://docs.ultralytics.com/guides/model-deployment-options/. Accessed 2026-12-30.
