# Week 11 — YOLO11n → CV181x/SG2002 deployment notes

This folder separates two kinds of work:

| Status | What it means | Where |
|---|---|---|
| **Host toolchain — run and verified** | TPU-MLIR v1.28.1 compiled the Demo 2 ONNX export to INT8 `.cvimodel` files inside Docker, and the CV181x TPU **simulator** produced outputs we compared with host ONNX Runtime on the 12-image validation split. No LicheeRV Nano hardware was used. | §1–§4, `artifacts/toolchain_results.json` |
| **Board-only — plan and outline** | Running `cviruntime` on the LicheeRV Nano with the camera, measuring latency/FPS/memory/thermal, and tuning on real frames. Not executed here. | §5–§6, `board_app_outline.md` |

> **Read this first.** The host compilation results below are real, but they are
> simulator and compiler outputs on a laptop. They say nothing about on-board
> latency, power, or thermal behaviour; Week 10's measurement workflow applies.

## 1. What was run (host toolchain)

Environment: Docker image `sophgo/tpuc_dev:v3.4`; TPU-MLIR `v1.28.1-20260429`
(`tpu_mlir[onnx]==1.28.1`); target `--processor cv181x`; input `[1, 3, 320, 320]`
RGB float32 scaled to 0–1; calibration from 50 of the 56 synthetic training images;
test image from the validation split. The ONNX model is the one produced by
`week11_demo_2_train_yolo.ipynb` (≈10.50 MB; 10,500,507 bytes at the reference checkout — exact bytes vary by a few dozen with the checkout path embedded in ONNX metadata; output `output0 [1, 6, 2100]`).

| Step | Command / artifact | Verified result |
|---|---|---|
| ONNX → MLIR (output0 graph) | `model_transform.py` | 4.5 s; 240 tensors compared, **240 passed** (0 equal, 31 close, 209 similar); min similarity 0.99999982; npz compare PASSED |
| Calibration (output0 graph) | `run_calibration.py --dataset calib --input_num 50` | table 18,094 B |
| INT8 compile (output0 graph) | `model_deploy.py --quantize INT8 --processor cv181x` | **2,905,168 B** `.cvimodel`; ION memory 4.76 MB; internal compare passed — **but unusable predictions** (see §2) |
| ONNX → MLIR (raw-head graph) | `model_transform.py` after `make_rawheads_onnx.py` | 238 tensors compared, **238 passed** |
| Calibration (raw-head graph) | `run_calibration.py --input_num 50` | table 17,982 B |
| INT8 compile (raw-head graph) | `model_deploy.py --quantize INT8 --processor cv181x` | **2,904,320 B**; ION memory 4.74 MB; compare passed; decoded predictions evaluated in §3 |
| BF16 compile (output0 graph) | `model_deploy.py --quantize BF16 --processor cv181x` | **5,801,384 B**; ION memory 8.05 MB; compare passed; decoded predictions evaluated in §3 |
| `--add_postprocess yolov11` | `model_transform.py --add_postprocess yolov11` then `model_deploy.py` | model_transform inserts `top.YoloDetection`; deploy compiles, but the CV181x simulator **aborts** at runtime (see §4) |

The shipped artifact `artifacts/yolo11n_raw_cv181x_int8.cvimodel` (2,904,320 B) is
the raw-head INT8 model from the table.

## 2. Why the plain `output0` INT8 model is not usable

The Ultralytics export ends with
`Concat(boxes[1,4,2100], Sigmoid(class_logits)[1,2,2100]) → output0` (84 channels
for COCO / 6 channels for 2 classes). In the INT8 compilation, TPU-MLIR's tensor
info shows the class-score tensor (`.../Mul_2_output_0_Muloutput0_Concat_si8`) with
a quantization scale of 2.533, so scores in `[0, 1]` quantize to integer code 0 and
dequantize to **0.0**. The four box channels survive; the two class-score channels
are all zero.

Running the CV181x simulator on all 12 validation images confirmed it: every score
channel was 0, and decoding at `conf=0.25, IoU=0.5` produced **0 detections**
(19 missed objects). The compiler's internal `npz_tool` similarity check still
passed because the four large box channels dominate the cosine similarity; this is
why **you must validate decoded predictions, not only tensor similarity**.

## 3. The working host-toolchain alternatives

### 3a. Raw-head INT8 + CPU postprocessing (recommended for further board work)

`make_rawheads_onnx.py` rewrites the graph to output the two tensors **before** the
final concat:

- `/model.23/Mul_2_output_0` — boxes `[1, 4, 2100]` (`cx, cy, w, h` in input pixels)
- `/model.23/Concat_1_output_0` — class logits `[1, 2, 2100]` (pre-sigmoid)

The CPU then computes `scores = sigmoid(logits)` and runs the same confidence
filter and class-aware NMS as Demo 2/Demo 3. This mirrors the reCamera YOLO11n
guide, which passes raw head tensors to CV181x and postprocesses on the CPU
[2]. On the 12 validation images (19 objects), comparing the simulator's decoded
predictions with host ONNX Runtime at NMS IoU 0.5:

| Operating point | Host ONNX | Raw-head INT8 `.cvimodel` (simulator) |
|---|---|---|
| `conf 0.25` | 29 detections, TP 19 / FP 10 / FN 0 → P 0.655, R 1.000 | 32 detections, TP 19 / FP 13 / FN 0 → P 0.594, R 1.000 |
| `conf 0.60` | 22 detections, TP 18 / FP 4 / FN 1 → P 0.818, R 0.947 | 19 detections, TP 14 / FP 5 / FN 5 → P 0.737, R 0.737 |

Per-image mean absolute differences vs host: boxes 3.50–7.40 px (INT8 box output
step is about 3.2 px because coordinates span roughly ±404), scores 0.0004–0.0023
(a few individual anchors differ by up to ~0.64, which changes ranking near the
threshold). The lesson: **thresholds tuned on FP32 do not automatically transfer to
INT8** — re-sweep `conf` on deployment-domain images after compilation. At
`conf 0.25` recall stayed 1.000; at `conf 0.60` five objects were missed.

### 3b. BF16 output0 model (fallback, not the INT8 path)

The BF16 `.cvimodel` (5,801,384 B; ION 8.05 MB) keeps the original `output0` graph
and preserves the scores: mean absolute difference vs host was 0.70–1.49 px on
boxes and 0.00007–0.00032 on scores. Decoded detections were identical at
`conf 0.25` (29 detections, P 0.655, R 1.000) and `conf 0.75` (17 detections,
P 0.941, R 0.842); at `conf 0.60` the BF16 model produced 21 detections
(P 0.857, R 0.947) vs host 22 (P 0.818, R 0.947). BF16 doubles model size and is
not the SG2002's rated 1 TOPS INT8 datapath; keep it as a fallback if INT8
accuracy is unacceptable, and measure its speed on the board before committing.

## 4. `--add_postprocess yolov11` on CV181x — verified limitation

`model_transform.py --help` (TPU-MLIR v1.28.1) lists
`--add_postprocess {,yolov3,yolov5,yolov7,yolov8,yolov8_seg,yolov11,yolov11_seg,yolov26,ssd,bnr,mmap2rgbmap}`
[1]. We tested it on the custom 2-class model:

- `model_transform.py --add_postprocess yolov11` **accepted** the graph and inserted
  `top.YoloDetection` with hard-coded defaults `class_num = 80`, `keep_topk = 200`,
  `obj_threshold = 0.5`, `nms_threshold = 0.5`, `version = "yolov11"`. For a
  non-COCO class count the MLIR attributes would need editing (as the docs note for
  non-standard parameters).
- `model_deploy.py --processor cv181x` **compiled** it, but running the CV181x
  simulator aborted with:
  `Assertion '_bottoms.size() == 3' failed` in
  `externals/cviruntime/src/common/cpu_function/yolo_detection.cpp:278`.
- TPU-MLIR's *Add post-processing* chapter states that integrated YOLO/SSD
  postprocessing is currently supported on **BM1684X, BM1688, and CV186X** [3];
  the CV18xx lowering source (`lib/Conversion/TopToTpu/CV18xx/YoloDetection.cpp`)
  only distinguishes `yolov3`, `yolov3_spp`, `yolov3_tiny`, and `yolov4`.

**Conclusion:** do not plan on `--add_postprocess yolov11` for the SG2002/CV181x
today. Compile raw detection heads and run confidence filtering, NMS, and coordinate
mapping on the CPU (raw-head path above). Re-check this when the vendor toolchain
version changes; the reCamera guide notes the same CPU-side split [2].

## 5. Board-only deployment plan (not executed here)

Target: LicheeRV Nano (SG2002, 1 TOPS INT8 NPU, 256 MiB shared memory; beta rev
70405 is limited to 0.5 TOPS [4]) with the Week 10 runtime setup.

1. **Collect deployment-domain calibration images.** 100–1,000 frames from the
   actual camera, lens, lighting, and working distance; same resolution
   preprocessing as inference. Our 50 training images are the minimum fallback.
   Never include test images.
2. **Calibrate the camera and preprocessing.** Capture frame → RGB → letterbox to
   320 × 320 (stride 32; keep aspect ratio, pad with 0) → float32 /255 → NCHW.
   TPU-MLIR embeds `(x − mean) × scale` (`mean 0`, `scale 0.0039216`, `pixel_format
   rgb`, `keep_aspect_ratio`). If you instead feed preprocessed float tensors
   directly to the model input, match this contract exactly; TPU-MLIR's optional
   `--fuse_preprocess --quant_input --customization_format RGB_PACKED` path exists
   in vendor examples [2] but was **not** verified in this run.
3. **Compile.** Run `tpu_mlir_yolo11n.sh` inside `sophgo/tpuc_dev:v3.4` with the
   raw-head ONNX, deployment calibration folder, and `--processor cv181x`. Inspect
   the result with `model_tool --info` (expected ~2.9 MB, ION ~4.7 MB for the
   synthetic model).
4. **Validate predictions before benchmarking.** Run the `.cvimodel` simulator (or
   the board) on a held-out set and decode with the exact CPU postprocessing:
   `scores = sigmoid(logits)` → confidence filter → class-aware NMS → map boxes from
   the 320 letterboxed input back to original frame pixels. Compare detections with
   host ONNX; re-sweep `conf`/`IoU` (expect the operating point to shift after
   INT8). Report P/R/F1 or mAP at a stated threshold, not just mAP at 0.001.
5. **Deploy on the board (Week 10 pipeline adapted to YOLO).** Load
   `yolo11n_raw_cv181x_int8.cvimodel` with `cviruntime` (`CVI_NN_RegisterModel`,
   `CVI_NN_GetInputOutputTensors`, `CVI_NN_Forward`, `CVI_NN_CleanupModel` [5]); see
   `board_app_outline.md`. Allocate two output tensors (boxes and logits), run the
   CPU postprocessing, overlay boxes on the preview, and log per-stage timings.
6. **Benchmark on the board.** Warm up ≥ 20 frames; time ≥ 200 frames; report
   median and p95 for: capture, preprocessing, NPU inference, postprocessing, and
   end-to-end frame time; FPS = 1000 / end-to-end median; peak memory (weights +
   ION + buffers + process) vs 256 MiB; 30-minute thermal soak with clock/power
   notes. Also report accuracy on at least 20–30 held-out deployment images and the
   INT8-vs-host accuracy delta (percentage points). These are Week 10/11 measurement
   tasks, not numbers claimed by this module.
7. **Decision gate.** Launch criteria example: recall ≥ 0.90 on the target class at
   the chosen `conf`, P ≥ 0.80, end-to-end ≥ 15 FPS median, no thermal throttling
   below target within 30 min. If missed: raise `conf`/tune NMS for precision, use
   320 → 480 for small objects (costs ~2.25× FLOPs), add real training data, or
   fall back to BF16 only with measured evidence.

## 6. Risks and open items

- **Simulator ≠ board.** Compiler/simulator results validate graphs and rough
  numerical deltas only. On-board latency, memory and thermal behaviour are
  unmeasured.
- **Synthetic domain gap.** 80 synthetic images say nothing about real metal under
  factory lighting. The workflow, not the accuracy, is what transfers.
- **Tiny validation split.** 12 images / 19 objects makes P/R noisy; collect more
  deployment data before trusting a threshold.
- **Operator coverage.** The graph contains Conv, Mul, Sigmoid, Concat, Add,
  Reshape, Split, MaxPool, Transpose, MatMul, Resize, Slice, Softmax, Sub, Div.
  TPU-MLIR compiled all of them for CV181x; re-check on toolchain upgrades.
- **Raw-head interface is export-version specific.** `make_rawheads_onnx.py`
  asserts the tensor names of Ultralytics 8.4.x exports; a different version or
  `nms=True` changes the graph. Keep the exported ONNX and the conversion script
  together.

## 7. Files

| File | Purpose |
|---|---|
| `make_rawheads_onnx.py` | Creates the two-output raw-head ONNX (boxes + pre-sigmoid logits); verified with an ORT self-check |
| `tpu_mlir_yolo11n.sh` | Command template matching the verified host run (raw-head INT8 path) |
| `board_app_outline.md` | Board-only camera → NPU → YOLO postprocess application outline |
| `artifacts/yolo11n_raw_cv181x_int8.cvimodel` | Verified host-toolchain INT8 cvimodel (2,904,320 B; not run on hardware) |
| `artifacts/toolchain_results.json` | Machine-readable record of all verified toolchain and simulator numbers |

## Sources

1. Sophgo. *TPU-MLIR* repository and `model_transform.py --help` (TPU-MLIR v1.28.1-20260429). https://github.com/sophgo/tpu-mlir. Accessed 2026-12-30.
2. Seeed Studio Wiki. *YOLO11n Model Conversion for reCamera*. CV181x raw-head conversion and CPU postprocessing. https://wiki.seeedstudio.com/model_conversion_guide/. Accessed 2026-12-30.
3. Sophgo. *TPU-MLIR Quick Start — Use Tensor Computing Processor for Postprocessing* (`09_add_postprocess.rst`). https://github.com/sophgo/tpu-mlir/blob/master/docs/quick_start/source_en/09_add_postprocess.rst. Accessed 2026-12-30.
4. Sipeed Wiki. *LicheeRV Nano* (SG2002, 1 TOPS INT8 NPU, 256 MiB; beta 0.5 TOPS note). https://wiki.sipeed.com/hardware/en/lichee/RV_Nano/1_intro.html. Accessed 2026-12-30.
5. Sophgo. *cviruntime* (`CVI_NN_*` API). https://github.com/sophgo/cviruntime. Accessed 2026-12-30.
6. Sophgo. *TPU-MLIR Quick Start, Appendix 02: CV18xx Guidance*. https://github.com/sophgo/tpu-mlir/blob/master/docs/quick_start/source_en/Appx.02_cv18xx_guide.rst. Accessed 2026-12-30.
