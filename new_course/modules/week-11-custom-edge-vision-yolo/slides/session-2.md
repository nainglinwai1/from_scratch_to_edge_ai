---
marp: true
theme: week08
paginate: true
size: 16:9
footer: From Scratch to Edge AI · Week 11 · Session 2
---

<!-- _class: lead -->

# From detector to deployment plan

## Week 11 · Session 2 — ONNX → TPU-MLIR → NPU trade-offs

105 minutes · Laptop + optional LicheeRV Nano · Host toolchain verified, board plan labelled

> **Week 11 takeaway:** A custom edge detector is built in three honest steps — data you can trust, metrics you can interpret, and a deployment budget you can defend.

<!--
Speaker notes (0:00–0:01:30). Welcome to the deployment sprint. Session 1 produced a detector; today we make its deployment defensible: static ONNX export and audit, TPU-MLIR CV181x compilation findings, resolution and threshold trade-offs, and a board app and benchmark plan. Read the takeaway twice and remind students we separate host-verified results from board-only steps.
-->

---

## Sprint goals: what “deployed” must mean

1. **Audited ONNX** — static batch 1, opset 17, shapes/ops/FLOPs, equivalence.
2. **Compiled `.cvimodel`** — CV181x INT8, deployment-domain calibration.
3. **Validated predictions** — decoded detections vs host on held-out images.
4. **App & benchmark plan** — camera → NPU → CPU postprocess; median/p95, FPS, memory, thermal.
5. **Honest report** — host, simulator, and board numbers kept separate.

<img src="assets/week11-pipeline.svg" alt="Week 11 pipeline from labelled images to the SG2002 NPU" style="display:block; width:auto; max-width:100%; height:205px; margin:10px auto 0;" />

<!--
Speaker notes (0:01:30–0:03:30). Walk the six-stage diagram. Stages 1–3 were Session 1; today is stages 4–6. Point out the honesty requirement: no LicheeRV Nano was used in the build environment, so board latency is planned, not measured. The compiler and simulator ran on the host and those numbers are real.
-->

---

## Host-verified vs board-only

| Status | What was done | Evidence |
|---|---|---|
| **Host toolchain — verified** | TPU-MLIR v1.28.1 in `sophgo/tpuc_dev:v3.4`, `--processor cv181x`, calibration on 50 training images, INT8/BF16 compile, CV181x simulator on 12 val images | `demos/board/artifacts/toolchain_results.json` |
| **Host laptop — verified** | Training, val/test metrics, ONNX export/audit, PyTorch ↔ ONNX equivalence, ONNX Runtime CPU latency | `demos/artifacts/metrics.json` |
| **Board — NOT run** | `cviruntime` on LicheeRV Nano, camera pipeline, on-device latency/FPS/memory/thermal | Week 12 / board lab |

> Simulator and compiler outputs validate graphs and rough deltas — not board milliseconds.

<!--
Speaker notes (0:03:30–0:05:00). Be explicit: we ran the toolchain and simulator, not the board. Point to the toolchain results file. Ask students why a compiler similarity check is not enough; preview the score-collapse story. Explain that host ONNX Runtime latency is a ratio lesson, not a board prediction.
-->

---

## Session 2 at a glance

**By the end of this session you can:**

- **LO5** — Export static batch-1 ONNX (opset 17, simplify) and audit shapes, operators, FLOPs, equivalence.
- **LO6** — Explain CV181x TPU-MLIR preparation, calibration, INT8 `.cvimodel`, postprocess handling, and prediction validation.
- **LO7** — Quantify 640 → 320 resolution and confidence/NMS threshold trade-offs against a 1 TOPS budget.
- **LO8** — Plan the board app and benchmark protocol, and hand off to Week 12.

**Agenda:** Sprint goals (7) → ONNX export/audit (15) → TPU-MLIR & findings (23) → Checkpoint 1 (8) → **Break at 0:45 (10)** → Board pipeline & tuning (21) → Checkpoint 2 (11) → Benchmarking (5) → Misconceptions (5) → Handoff (8)

<!--
Speaker notes (0:05:00–0:07:00). Walk the four objectives. Point out the break at 0:45, Checkpoint 1 at 0:37, Checkpoint 2 at 1:16. Tell students the lab has an executed ONNX audit, threshold sweep, and compiled cvimodel to inspect; the board app is an outline they will implement in Week 12 or with hardware.
-->

---

## Static ONNX export: settings that matter

```python
model = YOLO("runs/week11_yolo11n/weights/best.pt")
model.export(format="onnx", imgsz=320, opset=17,
             simplify=True, dynamic=False, batch=1)
```

| Setting | Why for this NPU path |
|---|---|
| `dynamic=False`, `batch=1`, `imgsz=320` | CV18xx compiler needs static shapes; single camera; small activations |
| `opset=17` | Course standard; installed ONNX 1.17.0; record it with the model |
| `simplify=True` | Folds constants, removes unused nodes; 355 → 320 nodes here |
| `nms=None` (default) | Raw predictions; filtering and NMS run outside the graph |

> Do not bake NMS into ONNX for this pipeline; CV181x postprocess handling is separate.

<!--
Speaker notes (0:07:00–0:10:00). Explain each flag with its consequence: static shapes because the CV18xx guide says dynamic shapes are unsupported; batch one for a single camera; opset 17 for consistency; simplify trims the graph. Mention `nms=None` keeps the graph simple and lets us control postprocessing on the CPU, which we will see is essential on CV181x.
-->

---

## Output layout: `[1, 4 + nc, N]`

- One output `output0`; channels = four box values + one score per class: **no objectness channel**.
- `N = (S/8)² + (S/16)² + (S/32)²` for strides 8, 16, 32.
- Boxes are `cx, cy, w, h` in **input pixels**; scores are sigmoid probabilities.

| Input `S` | nc | `N` | `output0` |
|---:|---:|---:|---|
| 320 | 2 | 40² + 20² + 10² = **2,100** | `[1, 6, 2100]` |
| 640 | 2 | 80² + 40² + 20² = **8,400** | `[1, 6, 8400]` |
| 320 | 80 (COCO) | 2,100 | `[1, 84, 2100]` |

> `N` is anchors, not objects. Only a few survive confidence filtering and NMS.

<!--
Speaker notes (0:10:00–0:13:00). Do the anchor arithmetic live: 40 squared 1600, 20 squared 400, 10 squared 100, total 2100. Ask what the 84 in a stock YOLO11 export means: four boxes plus eighty COCO classes. Stress that the 2,100 rows are candidates; most scores are near zero. This explains why postprocessing matters and why the output tensor size scales with resolution.
-->

---

## ONNX audit — the reference model

| Property | 320 export | 640 temporary export |
|---|---:|---:|
| File bytes | 10,500,507 B† (10.50 MB) | 10,576,162 B† |
| Nodes / initializers | 320 / 195 | 320 |
| Opset / IR | 17 / 8 | 17 / 8 |
| Input | `images [1,3,320,320]` float32 | `[1,3,640,640]` |
| Output | `output0 [1,6,2100]` | `[1,6,8400]` |
| FLOPs (Conv+MatMul) | **1.5979 GFLOPs** | **6.4377 GFLOPs** |

- Top ops at 320: Conv 88, Mul 79, Sigmoid 78, Concat 21, Add 16, Reshape 11, Split 10, MaxPool 3, … Div 1.
- FLOPs convention: Conv 797,028,800 MACs + MatMul 1,920,000 MACs, ×2 = 1,597,897,600 FLOPs.
- †Exact bytes vary by a few dozen with the checkout folder: ONNX metadata embeds the training-data path.

<!--
Speaker notes (0:13:00–0:16:00). Walk the table. Ask why the file size barely changes from 320 to 640: weights dominate, while output tensor grows from 50,400 to 201,600 bytes. Explain the FLOPs convention: one MAC is two FLOPs; we count Conv and MatMul, not element-wise ops. The 640 value is 99.0 percent of Ultralytics' published 6.5 GFLOPs for YOLO11n. Note that exact byte counts vary by a few dozen with the checkout path because ONNX metadata records the data path; the structural values are canonical.
-->

---

## Equivalence and scaling cross-checks

- PyTorch float32 vs ONNX Runtime on one validation image:
  - max abs difference **1.2512 × 10⁻³ px** on boxes (values 0–320 px);
  - **2.0862 × 10⁻⁶** on scores; decoded detections agree (1 vs 1 at conf 0.25).
- FLOPs scaling 640/320: `6.4377 / 1.5979 = 4.029` (≈ 4×, as pixels demand).
- Host ONNX Runtime CPU (batch 1, 4 threads, 30 warm-up; reference-laptop run):
  - 320: median **6.717 ms**, p95 **7.004 ms** (200 timed runs);
  - 640: median **25.079 ms**, p95 **26.206 ms** (100 timed runs);
  - median ratio **3.734**, p95 ratio **3.740** on this run (≈3.4–3.7 across reruns).

> Host milliseconds and the latency ratio are machine-dependent (observed ≈3.4–3.7×); FLOPs (4.029) and pixel/anchor (4.00) ratios are the portable lesson.

<!--
Speaker notes (0:16:00–0:19:00). Explain why equivalence bounds matter: a thousandth of a pixel on box coordinates is negligible; scores agree to float precision. Then show that 640 costs 4.03 times the arithmetic and about 3.4 to 3.7 times the host median latency (3.73 on this run) — close to the ideal 4×. Warn students not to quote these host times as LicheeRV Nano latency.
-->

---

## TPU-MLIR CV181x flow and preprocessing

```bash
model_transform.py --model_name yolo11n_raw \
  --model_def yolo11n_rawheads.onnx --input_shapes "[[1,3,320,320]]" \
  --mean 0.0,0.0,0.0 --scale 0.0039216,0.0039216,0.0039216 \
  --keep_aspect_ratio --pixel_format rgb \
  --test_input image/test.jpg --test_result yolo11n_raw_top.npz --mlir yolo11n_raw.mlir

run_calibration.py yolo11n_raw.mlir --dataset calib --input_num 50 -o yolo11n_raw_cali_table

model_deploy.py --mlir yolo11n_raw.mlir --quantize INT8 \
  --calibration_table yolo11n_raw_cali_table --processor cv181x \
  --test_input yolo11n_raw_in_f32.npz --test_reference yolo11n_raw_top.npz \
  --tolerance 0.85,0.45 --model yolo11n_raw_cv181x_int8.cvimodel
```

- TPU-MLIR preprocessing is `(x − mean) × scale`: RGB, 0–1 for Ultralytics → mean 0, scale 1/255.
- `keep_aspect_ratio` letterboxes non-square frames; our images are square 320.
- `--tolerance 0.85,0.45` gates the compile-time similarity checks.
- `model_tool --info` reports model size, sections, and ION memory.

<!--
Speaker notes (0:19:00–0:22:00). Walk the three commands, pointing out mean, scale, pixel format, and keep_aspect_ratio. Stress that scale is a multiplier, not a divisor — a mistake from Week 9 — and that 0.0039216 equals one over 255. Explain tolerance only gates the compiler check, not our final judgment. Mention model_tool info for size and ION memory.
-->

---

## Calibration: deployment-domain, training-split only

- Static INT8 fixes activation ranges from forward passes over a small sample.
- **Source:** training split only; **never test**. Use 100–1,000 representative images (CV18xx guide); our 50 of 56 is a floor.
- **Domain:** same camera, lens, lighting, exposure, distance, and preprocessing as deployment.
- **Coverage:** both classes, clean backgrounds, typical defect sizes; record seed/indices.
- Narrow ranges clip; outlier-heavy ranges coarsen ordinary activations.
- TPU-MLIR computes its own symmetric INT8 scales; Week 8 ORT QDQ scales are not reused.

> Calibration is cheap — choose data that looks like the board's camera, not like your laptop's folder.

<!--
Speaker notes (0:22:00–0:25:00). Ask what goes wrong if you calibrate on the test set: the held-out estimate is contaminated. Ask what goes wrong with 20 images: rare activations are missed and ranges clip. Remind students the lab used 50 training images only because the dataset has 56; real projects use hundreds of camera frames. Note TPU-MLIR does its own symmetric quantization.
-->

---

## Lab finding 1: plain `output0` INT8 detects nothing

- Compiled output0 graph: **2,905,168 B**, ION 4.76 MB; internal tensor compare **passed**.
- Tensor info: class-score tensor quantized with scale **2.533** → scores in [0, 1] map to code 0 → **all scores 0.0**.
- Simulator on 12 val images at conf 0.25: **0 detections**, 19 missed objects.
- Why did the check pass? The four large box channels dominate the cosine similarity; the two score channels are zero.
- Lesson: **validate decoded predictions, not only tensor similarity.**

> A `.cvimodel` that loads and passes similarity can still be useless.

<!--
Speaker notes (0:25:00–0:29:00). This is the key cautionary tale. Explain the sigmoid output quantization: a scale of 2.533 means one integer step is larger than the entire score range. The compiler's compare is dominated by box coordinates. Ask students what check would have caught it: decoding predictions against labels. This motivates raw heads and prediction-level validation.
-->

---

## Lab finding 2: raw heads work; thresholds shift

Rewrite graph to boxes + **pre-sigmoid** logits (CPU does sigmoid + NMS):

| Operating point (NMS IoU 0.5) | Host ONNX | Raw-head INT8 simulator |
|---|---|---|
| conf 0.25 | 29 det, TP 19 / FP 10 / FN 0 → P 0.655, R 1.000 | 32 det, TP 19 / FP 13 / FN 0 → P 0.594, R 1.000 |
| conf 0.60 | 22 det, TP 18 / FP 4 / FN 1 → P 0.818, R 0.947 | 19 det, TP 14 / FP 5 / FN 5 → P 0.737, R 0.737 |

- Raw-head INT8 `.cvimodel`: **2,904,320 B**, ION 4.74 MB; box mean abs diff 3.50–7.40 px; score 0.0004–0.0023.
- BF16 fallback: **5,801,384 B**, ION 8.05 MB; detections identical to host at conf 0.25 and 0.75.
- **Recall at conf 0.60 dropped 0.947 → 0.737**: re-sweep thresholds after INT8.

<!--
Speaker notes (0:29:00–0:33:00). Explain raw heads: output boxes and logits separately, apply sigmoid on the CPU. At conf 0.25 recall is preserved but precision drops (more false positives). At conf 0.60 recall collapses to 0.737. BF16 keeps accuracy but doubles size and is not the INT8 path. Emphasize the operational consequence: thresholds are part of the calibration, not a one-time choice on FP32.
-->

---

## Lab finding 3: `--add_postprocess yolov11` on CV181x

- `model_transform.py --help` lists `yolov11`; the transform accepted our graph and inserted `top.YoloDetection` with default `class_num = 80`, `keep_topk = 200`, `obj_threshold = 0.5`, `nms_threshold = 0.5`.
- `model_deploy --processor cv181x` compiled, but the CV181x simulator aborted:
  `Assertion '_bottoms.size() == 3' failed` in `yolo_detection.cpp:278` — expects YOLOv3/v4-style three inputs.
- TPU-MLIR docs: built-in YOLO/SSD postprocessing currently supported on **BM1684X, BM1688, CV186X**.
- CV18xx lowering source handles only `yolov3`, `yolov3_spp`, `yolov3_tiny`, `yolov4`.

> Verified path on CV181x today: compile raw heads; run sigmoid, filtering, NMS, and coordinate mapping on the CPU.

<!--
Speaker notes (0:33:00–0:37:00). Address the temptation directly: the flag exists in help, but exists for BM-series targets. Show the default class_num 80 problem for custom classes and the runtime assertion. Reiterate the raw-head workaround and note the reCamera guide uses the same CPU-side split. Tell students to re-test on future toolchain versions.
-->

---

## Checkpoint 1 — shapes, calibration, debugging

**1.** A 3-class detector is exported at 480 × 480. What is the ONNX output shape? Show `N`.

**2.** Why must calibration images come from the training split and match the deployment camera, and why is 50 images only a minimum?

**3.** A compiled `.cvimodel` passes similarity but decoded predictions are empty. List two likely causes and the first check for each.

> 3 minutes; then compare with a neighbour.

<!--
Speaker notes (0:37:00–0:41:00). Give three minutes. Hints: in part 1 compute 60 squared plus 30 squared plus 15 squared; do not forget the 4 plus 3 channels. In part 3, think back to the two lab findings and to preprocessing. Circulate and listen for "wrong scale" and "scores quantized to zero".
-->

---

## Checkpoint 1 — answers

**1.** `N = 60² + 30² + 15² = 3600 + 900 + 225 = 4725`; channels `4 + 3 = 7` → **`[1, 7, 4725]`**.

**2.** Calibration fixes activation ranges; test data contaminates the holdout, and mismatched camera/lighting clips or coarsens deployment activations. The guide suggests 100–1,000 images; 50 is a fallback for a tiny dataset and may miss rare conditions.

**3.** Likely causes: final score sigmoid quantized to zero (plain output0 case), or preprocessing mismatch (0–255 vs 0–1, BGR vs RGB, wrong letterbox), or wrong output reshape/order. Check raw output channel min/max vs host on the same preprocessed image, then decode manually before NMS.

<!--
Speaker notes (0:41:00–0:45:00). Walk each part. Emphasize the debugging order: inspect raw tensor shapes and ranges first, compare with host on the same input, then decode without NMS and look at scores. This is a reusable debugging habit for any NPU deployment.
-->

---

<!-- _class: lead -->

## Break — 10 minutes

We return at 0:55 with the board pipeline, resolution, thresholds, and the budget.

<!--
Speaker notes (0:45:00–0:55:00). Ten-minute break. Announce return time and that the second half is the tuning/benchmarking block. Do not narrate during the break.
-->

---

## Board app pipeline: camera → NPU → postprocess → display

```text
camera frame (e.g. 640x480)
  -> letterbox to 320x320 (stride 32, pad 0), RGB, float32 /255, NCHW
  -> cviruntime: input [1,3,320,320]; outputs boxes [1,4,2100], logits [1,2,2100]
  -> CPU: scores = sigmoid(logits)
          filter scores >= conf; class = argmax
          cx,cy,w,h -> xyxy; class-aware NMS at iou
          map boxes from 320 letterbox back to frame; overlay / alert / log
```

- `cviruntime`: `CVI_NN_RegisterModel`, `CVI_NN_GetInputOutputTensors`, `CVI_NN_Forward`, `CVI_NN_CleanupModel`.
- Preprocessing must match the host contract (RGB, 0–1, 320 square, NCHW float32).
- Postprocess on the CPU is **outside** the NPU budget — time it.

<!--
Speaker notes (0:55:00–0:59:00). Walk the pipeline boxes. Stress the letterbox: pad and scale must be inverted when mapping boxes back to the 640 by 480 frame, or boxes land in the wrong place. Name the four cviruntime calls from Week 10. Note that CPU postprocessing can dominate total latency on a 1 GHz core if written carelessly.
-->

---

## Resolution: 640 → 320

| Quantity | 320 × 320 | 640 × 640 | Ratio 640/320 |
|---|---:|---:|---:|
| Pixel positions | 102,400 | 409,600 | 4.00 |
| Anchors `N` | 2,100 | 8,400 | 4.00 |
| Measured FLOPs | 1.5979 GFLOPs | 6.4377 GFLOPs | **4.029** |
| ONNX bytes | 10,500,507† | 10,576,162† | 1.007 |
| Host ORT median | 6.717 ms | 25.079 ms | **≈3.4–3.7** |
| Host ORT p95 | 7.004 ms | 26.206 ms | ≈3.4–3.7 |

- Parameters stay ~2.6 M; **file size barely changes**, compute and activations scale ~4×.
- `imgsz` must be a multiple of stride 32: 320, 480, 640 valid; **300 is not** (300/32 = 9.375 → rounded to 320).
- †ONNX bytes vary by a few dozen with the checkout path. Host ms are one-run observations; reference-run ratios were 3.734 (median) and 3.740 (p95).


<!--
Speaker notes (0:59:00–1:03:00). Ask why ONNX bytes barely change: weights dominate; only output tensor grows (50,400 to 201,600 bytes). The table shows pixels, anchors, and FLOPs at 4×, and host median about 3.4–3.7× (3.73 on the reference run). Mention the stride constraint: requesting 300 does not reduce arithmetic; Ultralytics rounds to 320. The scaling chart on the next slide is the core trade-off evidence for choosing 320.
-->

---

## Small-object risk and the smallest defect

- Our dataset objects: width 10–110 px, height 9–95 px at 320; validation min height **14 px** (dataset min 9 px).
- At 160 × 160, the smallest validation object is **7 px** — below the finest stride of 8 px.
- Anchor strides are 8, 16, 32: an object smaller than one cell is hard to assign and localize.
- Check object size in **pixels at the network input**, not in millimetres on the part.
- If small objects dominate: keep 320/480, move the camera closer, or tile the image.

> Resolution is a 4× compute lever with a small-object accuracy risk.

<img src="../demos/artifacts/resolution_scaling.png" alt="Measured 640 over 320 scaling for pixels, anchors, FLOPs, and host latency" style="display:block; width:auto; max-width:100%; height:235px; margin:10px auto 0;" />

<!--
Speaker notes (1:03:00–1:07:00). Use the 14 to 7 px arithmetic and the scaling chart (moved here from the resolution table slide) to connect compute to object size. Ask students to estimate a real defect: if a scratch is 0.5 mm and the camera covers 100 mm across 320 pixels, it is about 1.6 pixels — far too small; adjust optics. This shows why deployment geometry and resolution must be designed together, not chosen by default.
-->

---

## Confidence and NMS thresholds (validation sweep)

| conf (IoU 0.5) | det | TP | FP | FN | P | R | F1 |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 0.25 | 29 | 19 | 10 | 0 | 0.655 | 1.000 | 0.792 |
| 0.40 | 27 | 19 | 8 | 0 | 0.704 | 1.000 | 0.826 |
| 0.50 | 24 | 18 | 6 | 1 | 0.750 | 0.947 | 0.837 |
| 0.60 | 22 | 18 | 4 | 1 | 0.818 | 0.947 | 0.878 |
| 0.75 | 17 | 16 | 1 | 3 | 0.941 | 0.842 | **0.889** |

- NMS IoU at conf 0.25: 0.1 → 19 det (P 1.000, R 1.000); 0.3 → 24 det (P 0.792); 0.5 → 29 det (P 0.655); 0.7 → 51 det (P 0.353, R 0.947).
- Aggressive NMS cleans duplicates here because synthetic objects never overlap — risky for adjacent real defects.


<!--
Speaker notes (1:07:00–1:12:00). Read the table: raising confidence buys precision with recall. At conf 0.60, P 0.818 and R 0.947; at 0.75, precision 0.941 but 3 misses. The NMS sweep shows duplicates disappearing as IoU drops. Recommend starting at 320, conf 0.60, NMS IoU 0.5, then re-tuning on camera frames and after INT8. Ask which error is more costly in inspection.
-->

---

## Latency and memory budget for 1 TOPS

`ideal_ms = GFLOPs / (1000 × utilization) × 1000` (1 TOPS = 1000 GFLOP/s; 30 FPS frame = 33.3 ms):

| Model | 100% | 50% | 25% | 10% | Host ORT median (one run) |
|---|---:|---:|---:|---:|---:|
| 320 (1.5979 GFLOPs) | 1.60 ms | 3.20 ms | 6.39 ms | 15.98 ms | 6.717 ms |
| 640 (6.4377 GFLOPs) | 6.44 ms | 12.88 ms | 25.75 ms | 64.38 ms | 25.079 ms |

- 320 at 25%: 6.39 ms = **19.2%** of the 33.3 ms frame; 640 at 25%: 25.75 ms leaves little.
- Known memory: INT8 weights 2.60 MB; FP32 ONNX 10.50 MB; input 307,200 B (320) / 1,228,800 B (640); output 50,400 / 201,600 B.
- Board: 256 MiB shared with Linux; compiled `.cvimodel`, activations, runtime buffers must be measured.

> Arithmetic budgets are planning tools; only board measurement is evidence.

<!--
Speaker notes (1:12:00–1:16:00). Show the formula with units. Ask: at 25% utilization, does 640 fit a 30 FPS frame? 25.75 ms of 33.3 leaves 7.5 ms for camera, letterbox, NMS, display — tight. At 10% utilization 640 exceeds the frame. Explain the known memory items and what remains unknown; note simulator ION memory was 4.74 MB for raw-head INT8 but is not board RSS.
-->

---

## Checkpoint 2 — thresholds and budget

**1.** At conf 0.50 the detector has 24 detections, TP 18, FP 6, FN 1. Compute P, R, F1. For a recall-first defect alarm, move to conf 0.60 or 0.75? Use the table.

**2.** A model at 320 needs 1.6 GFLOPs; frame period is 33.3 ms. At **12.5%** of 1 TOPS utilization, compute ideal inference time and its fraction of the frame. What about 640?

**3.** Lowering NMS IoU to 0.1 gives precision 1.000 on validation. Why might that fail on real PCBs?

> 5 minutes; show formulas and units.

<!--
Speaker notes (1:16:00–1:22:00). Give five minutes. Hints: 12.5% of 1000 is 125 GFLOP/s; divide; 640 is four times; think about adjacent objects and duplicate-only synthetics. Remind students that the 33.3 ms frame budget includes everything, not just inference.
-->

---

## Checkpoint 2 — answers

**1.** P = 18/24 = **0.750**; R = 18/19 = **0.947**; F1 = 2×0.750×0.947/1.697 = **0.837**. For recall-first, choose **conf 0.60**: recall stays 0.947 while precision rises to 0.818. Conf 0.75 drops recall to 0.842 (3 misses).

**2.** 1000 × 0.125 = 125 GFLOP/s. `1.6 / 125 s = 12.8 ms`; fraction `12.8 / 33.3 = 38.4%`. At 640: `6.4 / 125 s = 51.2 ms` > 33.3 ms — exceeds the frame at that utilization. (Exact: 12.78 ms and 51.50 ms.)

**3.** Synthetic objects never overlap, so low IoU removes only duplicates. Real PCBs have adjacent pads, components, and defects; IoU 0.1 can suppress a genuine same-class neighbor and cut recall. Validate NMS on dense real frames.

<!--
Speaker notes (1:22:00–1:27:00). Walk each part with units. In part 1, highlight the recall-first decision logic. In part 2, point out that 640 at 12.5% fails the frame; utilization assumptions matter. In part 3, connect to dense scenes and threshold/NMS tuning on real data.
-->

---

## Benchmarking and reporting on the board

- Warm up ≥ 20 frames; time ≥ 200 frames (or 30 s), batch 1, same power mode/resolution.
- Report **median and p95** for: capture, preprocess, NPU inference, postprocess, end-to-end.
- `FPS = 1000 / end-to-end median ms`; also report peak memory and a 30-minute thermal run.
- Accuracy on ≥ 20–30 held-out **board** frames: P/R or mAP at stated conf/IoU + INT8 vs host delta (percentage points).
- Record resolution, thresholds, calibration source/count, `.cvimodel` bytes, board revision, runtime version.
- Never mix host, simulator, and board numbers in one column.

> A benchmark is a protocol, a condition list, and a result — not one timer reading.

<!--
Speaker notes (1:27:00–1:32:00). Walk the checklist. Ask why p95 matters for a conveyor: occasional slow frames cause missed boards. Emphasize stage timings: if postprocessing dominates, optimize CPU code before blaming the NPU. Remind students board rev 70405 is 0.5 TOPS; report the revision. Accuracy must be on board frames, not synthetic validation.
-->

---

## Common misconceptions

| Myth | Reality |
|---|---|
| "Export ONNX and it runs on the NPU unchanged." | CV181x compiles static INT8 with its own calibration; plain output0 INT8 gave 0 detections. |
| "Compiler similarity passed, so the model is fine." | Box channels dominate the check; class scores were zero. Compare decoded detections. |
| "`--add_postprocess yolov11` moves YOLO postprocess to the NPU." | Docs list BM1684X/BM1688/CV186X; CV181x runtime aborted expecting YOLOv3/v4 inputs. |
| "Calibrate on test because it matches deployment." | Calibration uses training-split deployment images; test stays held out. |
| "FP32 thresholds transfer to INT8." | Raw-head INT8 recall at conf 0.60 fell 0.947 → 0.737; re-sweep after compile. |
| "320 is always better because it is 4× faster." | Small objects shrink: 14 px → 7 px at 160, below stride 8. |

<!--
Speaker notes (1:32:00–1:37:00). Have students restate each myth before revealing reality. Use the concrete evidence: 0 detections on 12 images, raw-head comparison table, 5.80 MB BF16 vs 2.90 MB INT8, 14 to 7 px. Connect misconceptions to the assignment rubric and the board plan.
-->

---

## Capstone handoff, summary, and homework

- **Package for Week 12:** task definition + dataset card; Label Studio workflow + converter; validated YOLO dataset; trained model + metrics; audited ONNX; raw-head ONNX + conversion script; TPU-MLIR plan + calibration set; app outline; trade-off report.
- **Summary:** ONNX 320: ≈10.50 MB, `[1,6,2100]`, 1.5979 GFLOPs; CV181x INT8 raw-head `.cvimodel` 2,904,320 B; INT8 shifts thresholds; 640 costs 4.03× FLOPs and ≈3.4–3.7× host median.
- **Homework:** finish Exercise 2 and 3; complete the mini-project assignment (20 pts, 400–600 word report, Tools used, self-check); review quiz objectives.
- **Next — Week 12:** integrate camera + NPU + postprocess + display on the LicheeRV Nano, measure on hardware, rehearse the demo.

> **Week 11 takeaway:** data you can trust, metrics you can interpret, and a deployment budget you can defend.

<!--
Speaker notes (1:37:00–1:45:00). Recite the takeaway twice. List the package contents and point to the assignment rubric. Remind students that board execution is optional for the assignment but required for a strong capstone; plan it now. Preview Week 12: board measurement, integration, live demo, peer review. Take questions.
-->
