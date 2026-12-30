# Week 11 · Session 2 — Deployment Sprint: ONNX → TPU-MLIR → NPU Plan

| Field | Value |
|---|---|
| **Module** | Week 11 — Custom Edge Vision App: Data → YOLO → NPU (From Scratch to Edge AI) |
| **Session** | 2 of 2 |
| **Duration** | 105 minutes (fits a 90–120 minute slot) |
| **Audience** | University students and hobbyists who completed Week 10 |
| **Prerequisites** | Session 1 (data → YOLO → fine-tune → metrics); Week 8 ONNX/quantization; Week 9 TPU-MLIR; Week 10 board inference and benchmarking. |
| **Materials** | Session 2 slides; laptop with `requirements.txt`; Demo 2 and Demo 3 notebooks; `demos/artifacts/metrics.json`; `demos/board/` (host-verified toolchain notes, command template, app outline); LicheeRV Nano optional for demonstration/measurement (board steps are planned and clearly labelled). |
| **Learning objectives addressed** | LO5, LO6, LO7, LO8 (LO2–LO4 revisited through the deployment artifacts) |

> **Week 11 takeaway:** A custom edge detector is built in three honest steps — data
> you can trust, metrics you can interpret, and a deployment budget you can defend.

## Session plan

| Time | Section | Content |
|---|---|---|
| 0:00–0:07 | 1. Recap and sprint goals | What Session 1 produced; what "deployed" must mean; host-verified vs board-only. |
| 0:07–0:19 | 2. ONNX export and audit | Static batch-1 opset-17 export; output layout; operator audit; FLOPs; equivalence check. |
| 0:19–0:37 | 3. TPU-MLIR on CV181x | Calibration; INT8 `.cvimodel`; what the lab measured (score collapse, raw heads, BF16, postprocess limitation); prediction validation. |
| 0:37–0:45 | 4. Checkpoint 1 | Shapes, calibration, and debugging (questions + answers). |
| 0:45–0:55 | Break | — |
| 0:55–1:16 | 5. Board pipeline and tuning | Camera → letterbox → NPU → CPU postprocess → display; 640→320; small objects; confidence/NMS sweep; latency/memory budget. |
| 1:16–1:27 | 6. Checkpoint 2 | Thresholds and budget arithmetic (questions + answers). |
| 1:27–1:32 | 7. Benchmarking and reporting | Measurement protocol; accuracy/latency/FPS/memory/thermal; reporting checklist. |
| 1:32–1:37 | 8. Common misconceptions | Corrections and discussion. |
| 1:37–1:45 | 9. Capstone handoff and wrap-up | Week 12 package; summary; exercises; assignment briefing. |

## 1. Recap and sprint goals

Session 1 produced a trustworthy dataset and a fine-tuned detector: 56/12/12
train/val/test images, `yolo11n` trained for 15 epochs in 14.0 s, validation
mAP@0.5 0.854 and mAP@0.5:0.95 0.602, with `scratch` clearly weaker (AP50-95 0.368)
than `dent` (0.836). We also saw that a thresholded operating point (conf 0.25, NMS
IoU 0.5) gives precision 0.655 and recall 1.000 — ten duplicate scratch boxes.

Today's sprint is to turn that model into a deployable package and a defensible
plan. The word **deployed** has a strict meaning in this course:

1. a static ONNX graph whose interface you have audited and matched to PyTorch;
2. an INT8 `.cvimodel` compiled for `cv181x` with a representative calibration set;
3. predictions validated against the host model on held-out images;
4. a camera → NPU → postprocess → output application plan and a benchmark protocol;
5. an honest report separating what was measured (host/compiler/simulator) from what
   is planned or measured on the LicheeRV Nano.

In this build environment we ran the host toolchain and simulator; no LicheeRV Nano
was used. That distinction is part of the lesson, not a footnote.

## 2. ONNX export and audit

### 2.1 Export settings and why

```python
from ultralytics import YOLO

model = YOLO("runs/week11_yolo11n/weights/best.pt")
onnx_path = model.export(
    format="onnx", imgsz=320, opset=17, simplify=True,
    dynamic=False, batch=1,
)
```

- **`dynamic=False`, `batch=1`, fixed `imgsz=320`:** the CV181x compiler allocates
  tensors for static shapes (the CV18xx guide notes dynamic shapes are not
  supported). Batch 1 matches single-camera inference and keeps activations small.
- **`opset=17`:** matches the rest of the course and the installed ONNX 1.17.0;
  record the opset with the model.
- **`simplify=True`:** folds constants and removes unused nodes; in the reference
  export the graph went from 355 to 320 nodes.
- **`nms=None` (default):** the graph ends at raw predictions; confidence filtering
  and NMS run outside. Do not bake NMS into the ONNX graph for this pipeline.

### 2.2 Output layout arithmetic

For a detection export with `nc` classes and square input size `S`, Ultralytics
writes a single output `output0` of shape `[1, 4 + nc, N]` where `N` is the number
of anchors across the three strides (8, 16, 32):

```text
N = (S/8)^2 + (S/16)^2 + (S/32)^2
```

At S = 320: `40² + 20² + 10² = 1600 + 400 + 100 = 2100`. With `nc = 2`:
`4 + 2 = 6` channels → `[1, 6, 2100]`, exactly what Demo 2 audited. At S = 640:
`80² + 40² + 20² = 6400 + 1600 + 400 = 8400`, so `[1, 6, 8400]`. The four box
channels are `cx, cy, w, h` in **input pixels**; the remaining channels are
per-class scores after sigmoid; there is no objectness channel.

### Check your understanding — output size

A 2-class detector is exported at 640 × 640. Write `output0`'s shape and show how
`N` is built from the three strides.

<details><summary>Show answer</summary>

`N = (640/8)^2 + (640/16)^2 + (640/32)^2 = 80² + 40² + 20² = 6400 + 1600 + 400 =
8400`; channels `4 + 2 = 6`; shape `[1, 6, 8400]`. The four box channels are
`cx, cy, w, h` in input pixels; the two class-score channels follow.
</details>

### 2.3 The audit we record

Demo 2's `onnx_audit` produces:

| Property | Reference (320) | Reference (640, temporary) |
|---|---:|---:|
| Bytes | 10,500,507 (10.50 MB)† | 10,576,162† |
| Nodes / initializers | 320 / 195 | 320 |
| Opset / IR | 17 / 8 | 17 / 8 |
| Input | `images [1, 3, 320, 320]` float32 | `[1, 3, 640, 640]` |
| Output | `output0 [1, 6, 2100]` | `[1, 6, 8400]` |
| FLOPs (Conv+MatMul) | 1.5979 GFLOPs | 6.4377 GFLOPs |

†Exact byte counts depend on the checkout path: Ultralytics records the training-data
path in the ONNX metadata, so 10,500,507 / 10,576,162 B are reference-checkout
values and reruns differ by a few dozen bytes. The structural values are canonical.

Operator counts at 320: Conv 88, Mul 79, Sigmoid 78, Concat 21, Add 16, Reshape 11,
Split 10, MaxPool 3, Transpose 3, MatMul 2, Resize 2, Slice 2, Softmax 2, Sub 2,
Div 1. The FLOPs count includes Conv (797,028,800 MACs) and MatMul (1,920,000
MACs), doubled because 1 MAC counts two FLOPs; bias and element-wise ops are
excluded. Cross-check: our measured 640 value 6.4377 GFLOPs is 99.0% of Ultralytics'
published 6.5 GFLOPs for YOLO11n at 640 — trust the order of magnitude, and state
your counting convention.

The ONNX file is 10.50 MB; the raw FP32 weights of 2.6 M parameters would be about
10.4 MB, so the graph overhead is small. The file size barely changes from 320 to
640 (10.50 → 10.58 MB) because weights dominate; the input resolution changes
activations and anchor count, not weights.

### 2.4 Equivalence check

An audit is not complete until the export is shown to compute the same function.
On one preprocessed validation image, Demo 2 compares PyTorch float32 with ONNX
Runtime: max absolute difference **1.2512 × 10⁻³ px** on box coordinates (values
0–320 px) and **2.0862 × 10⁻⁶** on scores; both models decode to one identical
detection at conf 0.25. Box error of a thousandth of a pixel is negligible; scores
agree to float precision. The cause of the small box difference is numerical
reordering/fusion between frameworks, not a wrong export.

## 3. TPU-MLIR on CV181x: what works, what breaks

### 3.1 The standard flow

Week 9 established the three steps; the CV18xx appendix gives the concrete flags:

```bash
model_transform.py --model_name yolo11n_raw \
  --model_def yolo11n_rawheads.onnx \
  --input_shapes "[[1,3,320,320]]" \
  --mean 0.0,0.0,0.0 --scale 0.0039216,0.0039216,0.0039216 \
  --keep_aspect_ratio --pixel_format rgb \
  --test_input image/test.jpg --test_result yolo11n_raw_top.npz \
  --mlir yolo11n_raw.mlir

run_calibration.py yolo11n_raw.mlir --dataset calib --input_num 50 \
  -o yolo11n_raw_cali_table

model_deploy.py --mlir yolo11n_raw.mlir --quantize INT8 \
  --calibration_table yolo11n_raw_cali_table --processor cv181x \
  --test_input yolo11n_raw_in_f32.npz --test_reference yolo11n_raw_top.npz \
  --tolerance 0.85,0.45 --model yolo11n_raw_cv181x_int8.cvimodel
```

Notes on each step:

- **Preprocessing in the graph.** TPU-MLIR computes `(x − mean) × scale`. For
  Ultralytics RGB inputs scaled to 0–1, `mean = 0` and `scale = 0.0039216` (1/255),
  `pixel_format rgb`, `keep_aspect_ratio` letterboxes non-square frames. Our images
  are square 320, so no padding occurs.
- **Calibration.** `run_calibration.py` runs forward passes over image files in a
  folder. The CV18xx guide suggests 100–1,000 images. Calibrate on
  **deployment-domain** images from the training split: same camera, lens, lighting,
  exposure, and preprocessing. Never use test images. We used 50 of our 56 training
  images because the synthetic dataset is tiny; that is a floor, not a target.
- **INT8.** CV18xx uses symmetric INT8; TPU-MLIR computes its own scales from the
  calibration table (Week 8's ORT QDQ scales are not reused). `--tolerance 0.85,0.45`
  sets minimum similarity gates for the test image comparison.
- **Output.** `--model ...cvimodel` is what `cviruntime` loads on the board. Always
  inspect with `model_tool --info` for size and ION memory.

### 3.2 What our host run actually found

The lab run (TPU-MLIR v1.28.1-20260429 in `sophgo/tpuc_dev:v3.4`, `--processor
cv181x`) produced three results worth teaching.

**(a) The plain `output0` INT8 model compiles but detects nothing.** Exporting the
standard graph and compiling INT8 gave a 2,905,168-byte `.cvimodel` that passed the
compiler's internal similarity check. But its class-score channels were all zero:
the final Sigmoid output quantized with a scale of 2.533, mapping every score in
[0, 1] to integer code 0. Decoding 12 validation images at conf 0.25 gave **0
detections** (19 missed objects). The internal `npz_tool` comparison passed because
the four large box channels dominate the cosine similarity. Lesson: **validate
decoded predictions, not only tensor similarity.**

**(b) Raw detection heads work, with an accuracy/threshold shift.** The fix was to
rewrite the ONNX graph to output boxes and **pre-sigmoid** class logits
(`make_rawheads_onnx.py`): `/model.23/Mul_2_output_0 [1,4,2100]` and
`/model.23/Concat_1_output_0 [1,2,2100]`. Compiling those gave a **2,904,320-byte**
INT8 `.cvimodel` (ION 4.74 MB), with sigmoid + filtering + NMS on the CPU. On the
12 validation images vs host ONNX (NMS IoU 0.5):

| Point | Host ONNX | Raw-head INT8 simulator |
|---|---|---|
| conf 0.25 | 29 det, TP 19 / FP 10 / FN 0 → P 0.655, R 1.000 | 32 det, TP 19 / FP 13 / FN 0 → P 0.594, R 1.000 |
| conf 0.60 | 22 det, TP 18 / FP 4 / FN 1 → P 0.818, R 0.947 | 19 det, TP 14 / FP 5 / FN 5 → P 0.737, R 0.737 |

Per-image mean absolute difference was 3.50–7.40 px on boxes (the INT8 box output
step is about 3.2 px because coordinates span about ±404) and 0.0004–0.0023 on
scores, with a few anchors differing by up to ~0.64. Recall stayed 1.000 at conf
0.25 but fell to 0.737 at conf 0.60. **Thresholds tuned on FP32 do not transfer
automatically to INT8.**

**(c) BF16 preserves scores but is not the INT8 path.** Compiling the original
graph with `--quantize BF16` produced a 5,801,384-byte `.cvimodel` (ION 8.05 MB)
with correct scores: detections were identical to host at conf 0.25 (29 det,
P 0.655, R 1.000) and 0.75 (17 det, P 0.941, R 0.842). It is a fallback, not the
1 TOPS INT8 datapath; size doubles and speed must be measured.

### 3.3 `--add_postprocess yolov11` on CV181x

`model_transform.py --help` lists `yolov11` among `--add_postprocess` choices, so it
is tempting to move YOLO decoding and NMS into the NPU graph. We tested it:

- `model_transform --add_postprocess yolov11` accepted our `[1,6,2100]` output and
  inserted `top.YoloDetection`, with hard-coded defaults `class_num = 80`,
  `keep_topk = 200`, `obj_threshold = 0.5`, `nms_threshold = 0.5` (for a custom class
  count the attributes would need editing).
- `model_deploy --processor cv181x` compiled it, but the CV181x simulator aborted at
  runtime: `Assertion '_bottoms.size() == 3' failed` in
  `cviruntime/.../yolo_detection.cpp:278` — it expects YOLOv3/v4-style three inputs.
- TPU-MLIR's *Add post-processing* chapter states integrated YOLO/SSD postprocessing
  is supported on **BM1684X, BM1688, and CV186X**, and the CV18xx lowering source
  only handles `yolov3`, `yolov3_spp`, `yolov3_tiny`, and `yolov4`.

So on CV181x today: compile raw heads and postprocess on the CPU. This matches the
vendor reCamera YOLO11n guide, which passes six raw head tensors and configures
thresholds in the app. Re-check on future toolchain releases.

### Checkpoint 1 — output shapes, calibration, and prediction validation

**1.** A detector has 3 classes and is exported at 480 × 480. What is the ONNX
`output0` shape? Show `N`.

**2.** Why must calibration images come from the training split and match the
deployment camera, and why is 50 images only a minimum?

**3.** A compiled `.cvimodel` passes the compiler's similarity check, but when you
decode validation predictions you get zero boxes. List two likely causes and the
first debugging check for each.

<details><summary>Show answer</summary>

**1.** `N = (480/8)^2 + (480/16)^2 + (480/32)^2 = 60² + 30² + 15² = 3600 + 900 +
225 = 4725`. Channels `4 + 3 = 7`. Shape `[1, 7, 4725]`.

**2.** Static INT8 fixes activation ranges from the calibration sample. Test data
would contaminate the held-out estimate, and a mismatched camera/lighting gives
ranges that clip or coarsen deployment activations. The guide suggests 100–1,000
images; 50 is a fallback for a tiny synthetic dataset and may under-cover rare
conditions.

**3.** Causes include: final sigmoid/score quantization collapsing scores (our
plain-output0 case); wrong preprocessing/scale (0–255 vs 0–1, BGR vs RGB, wrong
letterbox); wrong output reshape/order; or thresholds tuned for host applied to
quantized scores. First checks: print raw output min/max per channel and compare
with host on the same preprocessed image; then decode manually and inspect scores
before NMS.
</details>

## 4. Board pipeline and tuning

### 4.1 The application pipeline

```text
camera frame (e.g. 640x480)
  -> letterbox to 320x320 (stride 32, pad 0), RGB, float32 /255, NCHW
  -> cviruntime: input [1,3,320,320]; outputs boxes [1,4,2100], logits [1,2,2100]
  -> CPU: scores = sigmoid(logits)
          filter scores >= conf; class = argmax
          cx,cy,w,h -> xyxy; class-aware NMS at iou
          un-letterbox boxes to original frame; overlay / alert / log
```

`cviruntime` loads the model with `CVI_NN_RegisterModel`, fetches tensors with
`CVI_NN_GetInputOutputTensors`, runs `CVI_NN_Forward`, and releases with
`CVI_NN_CleanupModel` (Week 10's runner wraps these). Because our verified graph
takes preprocessed float tensors, the board code must match the host preprocessing
exactly. TPU-MLIR's optional fused-preprocess path exists in vendor examples but was
not verified here; do not assume it matches our contract without testing.

### 4.2 Resolution: 640 → 320

Doubling both input dimensions multiplies pixel positions, anchors, convolution
FLOPs, and activation memory by four:

| Quantity | 320 × 320 | 640 × 640 | Ratio |
|---|---:|---:|---:|
| Pixel positions | 102,400 | 409,600 | 4.00 |
| Anchors `N` | 2,100 | 8,400 | 4.00 |
| Measured FLOPs | 1.5979 GFLOPs | 6.4377 GFLOPs | 4.029 |
| ONNX bytes† | 10,500,507 | 10,576,162 | 1.007 |
| Host ORT median (one run) | 6.717 ms | 25.079 ms | 3.734 |
| Host ORT p95 (one run) | 7.004 ms | 26.206 ms | 3.740 |

†Exact ONNX bytes vary by a few dozen with the checkout path (the metadata embeds
the training-data path). The host latencies are one-run observations on the
reference laptop (ONNX Runtime CPU, batch 1, 4 threads, 30 warm-up; 200 timed runs
at 320, 100 at 640); reruns gave median latency ratios of 3.40–3.74. They confirm
the shape of the scaling — ~4× FLOPs and roughly 3.4–3.7× median latency — while
file size barely moves; the portable quantities are the FLOPs ratio (4.029) and the
pixel/anchor ratio (4.00), not the host milliseconds or a 3-decimal latency ratio.
**Stride constraint:** sizes must be multiples of the maximum stride 32. `320 = 32×10`, `480 = 32×15`, `640 = 32×20` are
valid; `300/32 = 9.375` is not, and Ultralytics rounds it to 320 rather than giving
you cheaper 300 arithmetic.

**Small-object risk.** In our dataset, object heights are 9–95 px at 320 (widths
10–110 px); the smallest validation object is 14 px tall. Downsampling to 160 would
make the smallest validation object 7 px, below the finest stride of 8 px, where
recall usually drops. On a real camera, compute the smallest defect in pixels at the
network input before choosing 320; if it is under ~8–10 px, prefer 480/640, closer
optics, or tiling.

### Check your understanding — the smallest object

Our smallest validation object is 14 px tall at 320 × 320 input. What is its height
at 160 × 160, and why is that concerning for the finest detection stride?

<details><summary>Show answer</summary>

At 160 × 160 it is `14 × (160/320) = 7` px tall, below the finest stride of 8 px.
Features at that scale are smaller than one stride-8 cell, so recall for the
smallest objects usually drops sharply; keep 320 (or higher) unless the objects are
larger on the real camera.
</details>

### 4.3 Confidence and NMS thresholds

The exported graph returns 2,100 candidates; thresholds decide what becomes a box.
Demo 3 sweeps validation predictions (12 images, 19 objects) with a transparent
class-aware greedy matcher:

| `conf` | Detections | TP | FP | FN | P | R | F1 |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 0.25 | 29 | 19 | 10 | 0 | 0.655 | 1.000 | 0.792 |
| 0.40 | 27 | 19 | 8 | 0 | 0.704 | 1.000 | 0.826 |
| 0.50 | 24 | 18 | 6 | 1 | 0.750 | 0.947 | 0.837 |
| 0.60 | 22 | 18 | 4 | 1 | 0.818 | 0.947 | 0.878 |
| 0.75 | 17 | 16 | 1 | 3 | 0.941 | 0.842 | 0.889 |

Raising confidence trades recall for precision: at 0.25 all 19 objects are found but
10 duplicate `scratch` boxes are false positives; at 0.75 precision is 0.941 but 3
objects are missed. NMS is the other dial. At conf 0.25, lowering NMS IoU from 0.5
to 0.1 reduced 29 detections to 19 with P 1.000 and R 1.000 on this split, because
our synthetic objects never overlap. In a dense scene (PCBs, crowded shelves), a
0.1 IoU can suppress a real adjacent object; validate the NMS threshold on images
that contain neighbors.

**Recommended starting point from validation:** 320 × 320, `conf = 0.60`,
`IoU = 0.5` (P 0.818, R 0.947, F1 0.878). Treat it as a starting point: re-sweep on
camera frames and after INT8, where our raw-head model's recall at conf 0.60 fell
from 0.947 to 0.737.

### 4.4 Latency and memory budget

The SG2002 NPU is rated 1 TOPS INT8. If one FLOP counts as one operation, that is
1,000 GFLOP/s at 100% utilization. Ideal arithmetic time is:

```text
ideal_ms = GFLOPs / (1000 * utilization) * 1000
```

| Model | 100% | 50% | 25% | 10% | Host ORT median (one run) |
|---|---:|---:|---:|---:|---:|
| 320 (1.5979 GFLOPs) | 1.60 ms | 3.20 ms | 6.39 ms | 15.98 ms | 6.717 ms |
| 640 (6.4377 GFLOPs) | 6.44 ms | 12.88 ms | 25.75 ms | 64.38 ms | 25.079 ms |

At 30 FPS the frame budget is 33.3 ms. Even at 25% utilization, 320 inference
budgets 6.39 ms (19.2% of the frame), leaving room for capture, letterbox, NMS, and
display; 640 budgets 25.75 ms and leaves little. These are **arithmetic budgets, not
board measurements**; real kernels do not reach peak, and postprocessing on the CPU
may dominate if written carelessly.

Memory: known items are INT8 weight payload ~2.60 MB (2,603,636 initializer
elements), FP32 ONNX 10.50 MB, input tensor 307,200 B (320, uint8) or 1,228,800 B
(640), and raw output 50,400 B (320) or 201,600 B (640, float32). The board has
256 MiB shared with Linux; compiled `.cvimodel`, activations, and runtime buffers
must be measured. The host simulator's `model_tool --info` reported ION memory of
4.74 MB for the raw-head INT8 model — useful, but still not a board RSS measurement.

### Checkpoint 2 — thresholds and budget

**1.** At conf 0.50 the detector has 24 detections, TP 18, FP 6, FN 1. Compute P,
R, and F1. If a defect alarm values recall more than precision, would you move to
conf 0.60 or 0.75? Use the table above.

**2.** A model at 320 needs 1.6 GFLOPs and the camera frame period is 33.3 ms. At
12.5% of 1 TOPS utilization, compute the ideal inference time and the fraction of
the frame period. What if you move to 640?

**3.** You lower NMS IoU from 0.5 to 0.1 and validation precision jumps to 1.0.
Give one reason this might not transfer to real PCB images.

<details><summary>Show answer</summary>

**1.** P = 18/24 = 0.750; R = 18/19 = 0.947; F1 = 2 × 0.750 × 0.947 / 1.697 =
0.837. For a recall-first alarm, conf 0.60 keeps recall 0.947 while raising precision
to 0.818; conf 0.75 drops recall to 0.842 (3 misses). Choose 0.60 and confirm on
real frames.

**2.** At 12.5% utilization: 1000 × 0.125 = 125 GFLOP/s. `1.6 / 125 s = 0.0128 s =
12.8 ms` = 38.4% of 33.3 ms. At 640: 6.4 / 125 = 51.2 ms > 33.3 ms, exceeding the
frame budget at that utilization. (Round numbers; exact values 1.5979/6.4377 give
12.78 ms and 51.50 ms.)

**3.** Synthetic objects never overlap, so aggressive NMS removes only duplicates.
Real boards have adjacent components, solder joints, and defects; an IoU of 0.1 can
suppress a genuine neighbor of the same class, lowering recall. Validate NMS on
dense real images.
</details>

## 5. Benchmarking, reporting, and capstone handoff

### 5.1 What to measure on the board

Warm up ≥ 20 frames, then time ≥ 200 frames (or 30 s of video) at batch 1, same
power mode and resolution. Record, with median and p95 per stage:

| Stage | What to log |
|---|---|
| Capture | Timestamp frame received |
| Preprocess | Letterbox, color conversion, normalization, tensor copy |
| NPU inference | Around `CVI_NN_Forward` only |
| Postprocess | Sigmoid, confidence filter, NMS, coordinate mapping, overlay |
| End-to-end | Capture start → output ready; FPS = 1000 / median end-to-end ms |
| Memory | Process RSS + `.cvimodel` weight/ION footprint vs 256 MiB shared |
| Accuracy | P/R/F1 or mAP at stated thresholds on ≥ 20–30 held-out board frames; host-vs-INT8 delta in percentage points |
| Thermal | 30-minute continuous run; clocks, throttling, resets |

Report the resolution, threshold pair, calibration source/count, model bytes, board
revision (beta 70405 is limited to 0.5 TOPS), runtime version, and whether numbers
are host, simulator, or board. Never report host ORT latency as board latency.

### 5.2 Capstone handoff (Week 12)

Your mini-project package (assignment) should contain: the dataset card and labeling
workflow, the validated YOLO dataset, the trained nano model and metrics, the
audited ONNX, the raw-head ONNX and conversion script for deployment, the TPU-MLIR
command plan and calibration set, the `.cvimodel` if compiled, the board app outline
or source, and a report with host vs board results. In Week 12 you will replace the
synthetic data with a real dataset where possible, measure on the LicheeRV Nano,
integrate camera/display, and present. A clean Week 11 package turns Week 12 from a
debugging sprint into a showcase.

### 5.3 Lab time (selected)

- Run `week11_demo_3_edge_tradeoffs.ipynb` if you have not; change one threshold and
  interpret the table.
- Compare your Exercise 2 run with the reference numbers (val mAP@0.5 0.854,
  mAP@0.5:0.95 0.602). Where do they differ, and why?
- Read `demos/board/README.md`, `board_app_outline.md`, and
  `artifacts/toolchain_results.json`; identify which numbers are host toolchain and
  which are missing board measurements.
- Exercise 3: ONNX export/audit and threshold sweep.

## 6. Common misconceptions

| Myth | Reality |
|---|---|
| "Export ONNX and it will run on the NPU unchanged." | CV181x compiles static shapes and INT8 with its own calibration; the plain `output0` INT8 model compiled but produced zero detections because class scores quantized to zero. Validate decoded predictions. |
| "The compiler's similarity check passed, so the model is fine." | The check is dominated by large box channels; it can pass while the two class-score channels are zero. Compare detections on held-out images. |
| "`--add_postprocess yolov11` moves YOLO postprocessing to the NPU." | It is listed for `model_transform`, but TPU-MLIR docs support built-in YOLO postprocess on BM1684X/BM1688/CV186X; on CV181x the runtime expected three YOLOv3/v4-style inputs and aborted. Use raw heads + CPU postprocess. |
| "Calibrate on the test set because it matches deployment." | Calibration must come from the training split and deployment domain; using test contaminates the held-out estimate. 100–1,000 images is typical. |
| "Once thresholds are tuned on FP32, they transfer to INT8." | In our raw-head INT8 run, recall at conf 0.60 dropped from 0.947 to 0.737. Re-sweep on deployment-domain images after compilation. |
| "A 320 model is always better because it is 4× faster." | It is ~4× cheaper, but small objects shrink below detection stride: our smallest validation object 14 px becomes 7 px at 160. Check object size in pixels before lowering resolution. |

## 7. Summary, homework, and preview

Today we exported a static batch-1 ONNX graph and audited it: `images [1,3,320,320]`
→ `output0 [1,6,2100]`, 320 nodes, 10.50 MB ONNX (10,500,507 bytes at the reference
checkout; exact bytes vary slightly with the path embedded in metadata), 1.5979
GFLOPs, with PyTorch ↔ ONNX differences of 1.25 × 10⁻³ px on boxes and 2 × 10⁻⁶ on
scores. We prepared a CV181x TPU-MLIR flow and confronted real compiler findings:
the plain INT8 output collapsed class scores; raw heads with CPU sigmoid/NMS worked
with a threshold shift; BF16 preserved accuracy at double size;
`--add_postprocess yolov11` is not usable on CV181x today. We quantified resolution
(4× pixels/FLOPs, ≈3.4–3.7× host median latency across one-run observations, 3.73×
on the reference run), recommended a starting point (320, conf 0.60, NMS IoU 0.5),
and built a 1 TOPS latency and memory budget.

**Homework before Week 12:**

- Complete **Exercise 2** (train/metrics) and **Exercise 3** (ONNX/trade-offs) if
  not already done.
- Finish the **Custom Edge Vision Mini-Project Package** assignment (20 points):
  task definition, dataset card, Label Studio workflow, validated YOLO dataset,
  trained model + metrics, ONNX audit, deployment/trade-off plan, 400–600 word
  report with "Tools used", self-check.
- Review the quiz objectives (30 points) and the Week 12 capstone brief.

**Next — Week 12 Final Project & Showcase:** bring your package to the capstone
studio; integrate camera, NPU, postprocessing, and output; measure on the LicheeRV
Nano; rehearse the live demo and peer review.
