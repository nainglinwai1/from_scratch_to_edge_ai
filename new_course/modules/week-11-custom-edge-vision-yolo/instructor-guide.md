# Week 11 Instructor Guide — Custom Edge Vision App: Data → YOLO → NPU

**Course:** From Scratch to Edge AI
**Week:** 11 of 12
**Format:** 2 sessions × 105 minutes (planned for 90–120 min slots)
**Audience:** Students who completed Week 10 (Python, CNNs, PyTorch, ONNX/quantization, TPU-MLIR, LicheeRV Nano inference)
**Hardware needed this week:** Laptop with `requirements.txt` (GPU recommended for training; CPU fallback works). A LicheeRV Nano is optional for demonstration; all board steps are marked board-only and were **not** executed in the build environment.
**Primary demo files:** `demos/week11_demo_1_labelstudio_to_yolo.ipynb`, `demos/week11_demo_2_train_yolo.ipynb`, `demos/week11_demo_3_edge_tradeoffs.ipynb`
**Reference run:** `demos/artifacts/metrics.json`, `demos/board/artifacts/toolchain_results.json`

---

## 1. At a glance

| Item | Detail |
|---|---|
| Central task | Build a 2-class edge detector from labelling to an NPU deployment plan |
| Dataset | Synthetic `metal_defects`: 80 images, 320 × 320, classes `dent=0`, `scratch=1`; 56/12/12 train/val/test; 120 objects (60/60) |
| Verified stack | Python 3.12, ultralytics 8.4.265, torch 2.13.0+cu130, torchvision 0.28.0, onnx 1.17.0, onnxruntime 1.20.1, numpy 1.26.4, opencv-python 4.11.0, matplotlib 3.10.9, Pillow 10.2.0; TPU-MLIR v1.28.1-20260429 in `sophgo/tpuc_dev:v3.4` |
| Reference training | `yolo11n.pt` → 15 epochs, 320 px, batch 16, seed 42; 14.0 s on RTX 5070 Ti Laptop GPU; 2,624,080 → 2,605,126 parameters |
| Reference val / test | Val P 0.8479, R 0.9462, mAP@0.5 0.8544, mAP@0.5:0.95 0.6022; test 0.9008 / 1.0000 / 0.9589 / 0.7777 |
| Reference ONNX 320 | ≈10.50 MB (10,500,507 B at the reference checkout; exact bytes vary by a few dozen with the checkout path in ONNX metadata), 320 nodes, `images [1,3,320,320]` → `output0 [1,6,2100]`, 1.5979 GFLOPs; 640: ≈10.58 MB (10,576,162 B), `[1,6,8400]`, 6.4377 GFLOPs |
| Reference host latency | ONNX Runtime CPU, batch 1, 4 threads, one run: 320 median 6.717 ms / p95 7.004 ms; 640 25.079 / 26.206 ms; ratios 3.734 / 3.740 (≈3.4–3.7 across reruns; machine-dependent; FLOPs ratio 4.029 is portable) |
| Threshold sweep | conf 0.25 → 0.75: P 0.655 → 0.941, R 1.000 → 0.842; best F1 0.889 at 0.75; recommended start conf 0.60, NMS IoU 0.5 (P 0.818, R 0.947) |
| Host toolchain (verified) | CV181x INT8 raw-head `.cvimodel` 2,904,320 B (ION 4.74 MB), simulator vs host at conf 0.25: P 0.594 / R 1.000 vs 0.655 / 1.000; plain output0 INT8 gave 0 detections; BF16 5,801,384 B |
| Key tools | Label Studio (documented, not run), Ultralytics YOLO, ONNX/ONNX Runtime, TPU-MLIR, cviruntime (board plan) |
| Assessment evidence | Exercises 1–3, quiz (30 pts), Custom Edge Vision Mini-Project Package (20 pts) |
| Bridge | Week 12 capstone: real data, board measurement, integrated camera app, showcase |

### The one-sentence takeaway

> A custom edge detector is built in three honest steps — data you can trust,
> metrics you can interpret, and a deployment budget you can defend.

Repeat this sentence at the start and end of both sessions. Every formula, demo, and
exercise should connect back to it.

### Honesty rules for this week

- **Label Studio was not installed or run in this build environment.** The JSON file
  in `demos/data/metal_defects/` is a synthetic sample matching Label Studio's
  documented schema. Teach the install/launch/config steps from official docs and
  never imply the UI was used for the shipped sample.
- **No LicheeRV Nano was used.** TPU-MLIR compilation and CV181x simulator results are
  host-toolchain results; board latency, FPS, memory, and thermal behaviour are
  unmeasured. Keep host, simulator, and board claims separate in class and grading.
- **All numeric claims** come from `demos/artifacts/metrics.json` or
  `demos/board/artifacts/toolchain_results.json` unless marked illustrative.

---

## 2. Learning objectives and evidence

| # | Objective | Evidence in module | Instructor checks for |
|---|---|---|---|
| LO1 | Frame a custom edge-vision problem: detection vs classification, operational classes, edge constraints | Lesson 1 §2, class discussion (§3 plan), Quiz A3, Assignment Step 1 / Criterion 1 | Chooses detection for location/count/multiple classes; defines label rules and exclusions; states numeric constraints |
| LO2 | Document a Label Studio image-box workflow and convert percentage rectangles to YOLO normalized `xywh` with class mapping | Lesson 1 §3, Demo 1, Exercise 1, Quiz A1/A2/B1/C1(a–b) | Correct percentage→pixel→center math; top-left vs center; mapping matches `data.yaml`; honest UI disclosure |
| LO3 | Build and validate a YOLO dataset: image-level splits, balance, duplicates, leakage, `data.yaml` | Lesson 1 §3.5–3.6, Demo 1, Exercise 1, Quiz B2 | Splits by image; hash duplicate and leakage checks; class counts per split; omitted `path` understood |
| LO4 | Fine-tune a nano YOLO detector and interpret precision, recall, mAP@0.5, mAP@0.5:0.95, per-class errors, confusion matrix | Lesson 1 §4–5, Demo 2, Exercise 2/3, Quiz A4–A6/B3/C2(a–b) | Exact P/R formula use; threshold contexts; reads background row/column; identifies weaker class with evidence |
| LO5 | Export static batch-1 ONNX (opset 17, simplify) and audit shapes, operators, size, FLOPs, equivalence | Lesson 2 §2, Demo 2, Exercise 3, Quiz A10/B4 | Correct `[1, 4+nc, N]`; `N=2100` at 320; audits checker/shapes/ops/FLOPs; compares PyTorch↔ONNX |
| LO6 | Explain CV181x TPU-MLIR preparation, calibration, INT8 `.cvimodel`, postprocess handling, prediction validation | Lesson 2 §3, Demo 2 artifacts, Exercise 3, Quiz B5 | Calibration from training deployment images; `--processor cv181x`; `--add_postprocess yolov11` caveat; raw-head + CPU postprocess; validates decoded detections |
| LO7 | Quantify 640→320 resolution and confidence/NMS trade-offs with a 1 TOPS budget and recommend a point | Lesson 2 §4, Demo 3, Exercise 3, Quiz A7–A9/C2(c) | 4× pixels/FLOPs; stride 32; small-object risk; P/R/F1 sweep; utilization arithmetic; states thresholds |
| LO8 | Plan and report the board app and benchmark; hand off to Week 12 | Lesson 2 §4–5, Assignment, Demo 3 budget | Camera→NPU→postprocess→display; median/p95, FPS, memory, thermal; accuracy delta; host vs board separation |

A student who only runs the demo notebooks has not met the objectives. Ask them to
explain *why* each step exists and to defend a trade-off with their own numbers.

---

## 3. Session 1 plan (105 minutes) — Data → YOLO

| Time | Section | Content | Instructor action | Materials |
|---|---|---|---|---|
| 0:00–0:07 | 1. Welcome & roadmap | Week 10 → Week 11 pipeline; LOs; takeaway; three honest steps | Read takeaway twice; show deployment pipeline | Slides 1–4 |
| 0:07–0:20 | 2. Problem framing | Detection vs classification; operational classes; SG2002 constraints (1 TOPS, 256 MiB, 320 vs 640, small objects) | Ask students to choose detection vs classification; write class mapping | Slides 5–7 |
| 0:20–0:40 | 3. Data & labeling | Dataset overview; Label Studio install/config per docs; JSON export schema; percentage→pixel→YOLO worked examples; YOLO layout/YAML; splits, duplicates, leakage, balance | Work example 1 arithmetic live; emphasize synthetic sample and honesty note | Slides 8–14; Demo 1 notebook (optional live run) |
| 0:40–0:45 | 4. Checkpoint 1 | Conversion, invalid box, box-level split problems (questions + answers) | 3 min independent + 2 min pair; reveal answers | Slides 15–16 |
| 0:45–0:55 | Break | — | — | — |
| 0:55–1:04 | 5. Fine-tuning | `yolo11n` facts; training call and arguments; run outputs; curves; `best.pt` selected on validation | Explain each hyperparameter; point at the epoch-9 dip | Slides 18–19; training curves |
| 1:04–1:20 | 6. Metrics & results | IoU, P/R, mAP@0.5, mAP@0.5:0.95, summary vs operating-point confidence; reference val/test and per-class; confusion matrix at conf 0.25; small-data pitfalls | Do P/R/F1 arithmetic live; ask which number shows weakness | Slides 20–23; confusion matrix figure |
| 1:20–1:29 | 7. Checkpoint 2 | P/R/F1 arithmetic, mAP means, small-split variance (questions + answers) | 5 min independent; reveal step by step | Slides 24–25 |
| 1:29–1:36 | 8. Misconceptions | Percentages vs pixels; loss vs class map; mAP@0.5 vs 0.5:0.95; splitting; synthetic domain; test tuning | Ask students to restate each myth first | Slide 26 |
| 1:36–1:45 | 9. Wrap-up & homework | Takeaways; Demo 1/Exercise 1; Demo 2 optional; docs reading; Session 2 preview | Assign homework; read takeaway together | Slide 27; `exercises/README.md` |

### Session 1 teaching notes

- **Start with the decision, not the tool.** Ask "does the task need location, count,
  or multiple classes?" before naming YOLO. A class is an operational rule; use the
  "insufficient solder" example (two annotators disagreeing) to show why a vague class
  poisons metrics.
- **Do not skip the coordinate arithmetic.** The first box conversion
  (`41.875% / 0.3125% / 10.0% / 29.0625%` → `(134, 1, 32, 93)` →
  `1 0.468750 0.148438 0.100000 0.290625`) is the single most useful worked example.
  Have students predict the pixel width (32) and center (150, 47.5) before revealing.
- **Label Studio honesty.** Show the install/launch/config steps and XML from the
  official docs, but state plainly that the shipped JSON is synthetic. A student who
  installs and runs it locally should say so; a student who uses the sample must label
  it synthetic. This is graded under Criterion 5 of the assignment.
- **Splits before training.** Ask: "What happens if two frames of the same board land
  in train and validation?" Then show the 1/19 ≈ 5.3 pp resolution: with 19 validation
  objects, metric differences below ~5 points are noise. This prepares them to read
  the test-vs-val gap (mAP@0.5 0.959 vs 0.854) without overclaiming.
- **Separate "summary" from "operating point".** Ultralytics reports summary P/R at
  the F1-optimal confidence and mAP/confusion at the `conf` argument (default 0.001).
  Our operating point at conf 0.25 gives P 0.6552 / R 1.0000 / F1 0.7917 with 10
  duplicate scratch false positives. Both views are correct; they answer different
  questions. This tension drives Session 2's threshold sweep.
- **15 epochs, not 5.** An early test with 5 epochs reached only ~0.35 recall on
  validation; 15 epochs reproduces the reference metrics. If a student reports much
  lower numbers, check epoch count, `imgsz`, and whether the dataset YAML resolved.

---

## 4. Session 2 plan (105 minutes) — Deployment sprint

| Time | Section | Content | Instructor action | Materials |
|---|---|---|---|---|
| 0:00–0:07 | 1. Sprint goals | What "deployed" means; host-verified vs board-only; LOs; agenda | Define status labels; preview the three lab findings | Slides 1–4; pipeline SVG |
| 0:07–0:19 | 2. ONNX export & audit | Static batch-1 settings; `[1,4+nc,N]`; audit table; equivalence; FLOPs/latency scaling | Compute N at 320/480/640; explain MAC×2 and host-vs-board caution | Slides 5–8; `metrics.json` |
| 0:19–0:37 | 3. TPU-MLIR CV181x | Three commands; calibration design; output0 score collapse; raw-head/BF16 comparison; `--add_postprocess yolov11` limitation | Narrate the debugging story: compare passed, predictions empty; show raw-head table | Slides 9–13; `board/README.md`; `toolchain_results.json` |
| 0:37–0:45 | 4. Checkpoint 1 | Output shape for 3 classes at 480; calibration rationale; debugging empty predictions | 3 min independent + 2 min pair; reveal | Slides 14–15 |
| 0:45–0:55 | Break | — | — | — |
| 0:55–1:16 | 5. Board pipeline & tuning | Camera→NPU→CPU postprocess; 640→320 table; small-object risk; conf/NMS sweep; 1 TOPS budget | Compute 6.39 ms/33.3 ms live; discuss recall-first choice; ask about real defect pixel size | Slides 17–21; charts |
| 1:16–1:27 | 6. Checkpoint 2 | P/R/F1 at conf 0.5, recall-first choice; 12.5% budget; NMS transfer risk | 5 min independent; reveal with units | Slides 22–23 |
| 1:27–1:32 | 7. Benchmarking & reporting | Protocol; stage timings; median/p95; FPS; memory; thermal; accuracy on board frames | Contrast host/simulator/board numbers | Slide 24; `board/board_app_outline.md` |
| 1:32–1:37 | 8. Misconceptions | ONNX portability; similarity vs predictions; postprocess flag; calibration; threshold transfer; resolution | Ask for restatements; tie each to evidence | Slide 25 |
| 1:37–1:45 | 9. Handoff & wrap-up | Week 12 package; summary numbers; homework; assignment; quiz | Recite takeaway twice; Q&A | Slide 26; `assignment/assignment.md` |

### Session 2 teaching notes

- **Tell the story, not just the result.** The plain `output0` INT8 compile produced a
  2,905,168 B `.cvimodel` and passed the compiler's similarity check, yet gave **0
  detections** on all 12 validation images because the final sigmoid's class-score
  channels quantized to zero (scale 2.533). This is the week's strongest lesson:
  validate decoded predictions, not only tensor similarity.
- **Why raw heads work.** Rewriting the graph to output boxes `[1,4,2100]` and
  pre-sigmoid logits `[1,2,2100]` produced a 2,904,320 B INT8 `.cvimodel` (ION 4.74 MB,
  shipped under `demos/board/artifacts/`). On validation, conf 0.25 gave P 0.594 /
  R 1.000 vs host 0.655 / 1.000; conf 0.60 gave P 0.737 / R 0.737 vs host 0.818 /
  0.947. The drop at conf 0.60 is the reason to re-sweep thresholds after INT8.
- **Be precise about `--add_postprocess yolov11`.** `model_transform.py --help` lists
  it; the transform accepted our graph and inserted `top.YoloDetection` with default
  `class_num = 80`. The CV181x compile succeeded, but the simulator aborted with
  `_bottoms.size() == 3` (YOLOv3/v4-style inputs). TPU-MLIR's postprocess chapter lists
  BM1684X, BM1688, CV186X; the CV18xx lowering handles only yolov3/v4 variants. Do not
  oversimplify to "the flag is broken": it is real for BM-series targets, just not
  usable on CV181x today.
- **Host latency is a rough ratio lesson.** 320 vs 640 host ORT medians (6.717 vs
  25.079 ms on one reference-laptop run) show ~3.7×; reruns gave 3.40–3.74, so quote
  only ≈3.4–3.7× (~3.5×). The portable quantities are FLOPs (4.029) and pixels
  (4.00). Do not let students quote host milliseconds as LicheeRV Nano latency; the
  simulator is not board hardware either.
- **Make the budget concrete.** 1 TOPS = 1000 GFLOP/s if one FLOP is one operation.
  At 25% utilization, 320 needs 6.39 ms (19.2% of a 33.3 ms frame); 640 needs 25.75 ms
  and leaves ~7.5 ms for capture, letterbox, NMS, and display. At 10% utilization, 640
  exceeds the frame. Remind them these are arithmetic budgets, not benchmarks.
- **Thresholds are a product decision.** At conf 0.25 recall is perfect (19/19) with
  10 duplicate scratch false positives (P 0.655). Raising conf to 0.60 gives P 0.818 /
  R 0.947; 0.75 gives P 0.941 / R 0.842 (3 misses). NMS IoU 0.1 at conf 0.25 gives
  P 1.000 / R 1.000 here only because synthetic objects never overlap; warn about dense
  real scenes.

---

## 5. Core content and worked examples

### 5.1 Key definitions

- **Detection:** predict a variable-length list of `(class, confidence, box)` per
  image; unlike classification, it localizes and counts objects.
- **Bounding box:** axis-aligned rectangle; Label Studio stores top-left `(x, y)` and
  `width`, `height` as percentages of image size; YOLO stores normalized center
  `(cx, cy)` and `(w, h)`.
- **IoU:** intersection area / union area; matching requires the same class and
  IoU ≥ threshold.
- **Precision / recall:** `TP/(TP+FP)` and `TP/(TP+FN)`.
- **AP / mAP:** area under the class precision–recall curve at a given IoU; mAP@0.5
  averages classes at IoU 0.5; mAP@0.5:0.95 averages over IoU 0.50, 0.55, …, 0.95.
- **Confidence threshold:** minimum score for a candidate to survive.
- **NMS IoU threshold:** suppression threshold among overlapping same-class boxes.
- **Calibration set:** representative training-split images used to fix INT8
  activation ranges.
- **ION memory:** CV181x runtime memory reported by `model_tool --info`, distinct
  from process RSS.

### 5.2 Coordinate conversion

```text
pixel_x = x/100 * original_width       pixel_y = y/100 * original_height
pixel_w = width/100 * original_width   pixel_h = height/100 * original_height
cx = (x + width/2)/100                 cy = (y + height/2)/100
w_norm = width/100                     h_norm = height/100
```

Worked example (first sample box): `x=41.875`, `y=0.3125`, `width=10.0`,
`height=29.0625`, image 320×320, `scratch=1`:

- pixels: `(134.0, 1.0, 32.0, 93.0)`; normalized: `cx=0.46875`, `cy=0.1484375`,
  `w=0.1`, `h=0.290625`; row `1 0.468750 0.148438 0.100000 0.290625`; center
  `(150.0, 47.5)`.
- second example (640×480, `x=10`, `y=20`, `w=20`, `h=25`): pixels
  `(64, 96, 128, 120)`; YOLO `cx=0.20`, `cy=0.325`, `w=0.20`, `h=0.25`.

### 5.3 Metrics worked arithmetic (reference run)

- Operating point conf 0.25, NMS IoU 0.5: TP 19, FP 10, FN 0 →
  `P = 19/29 = 0.6552`, `R = 19/19 = 1.0000`, `F1 = 2·0.6552·1/1.6552 = 0.7917`.
- Per-class APs (val): `dent` AP50 1.0000, AP50-95 0.8362; `scratch` AP50 0.7088,
  AP50-95 0.3683. `mAP50 = (1.0000 + 0.7088)/2 = 0.8544`;
  `mAP50-95 = (0.8362 + 0.3683)/2 = 0.60225 → 0.6022`.
- Small-split resolution: 19 val objects → 1/19 = 5.3 pp; 18 test objects → 5.6 pp.
- Toy confusion matrix (Exercise 2): `[[4,0,0],[0,5,1],[1,2,0]]` → dent P 0.8 / R
  1.0; scratch P 0.7143 / R 0.8333; micro TP 9 FP 3 FN 1 → P 0.75 R 0.90 F1 0.8182.

### 5.4 ONNX output and FLOPs

- `N = (S/8)² + (S/16)² + (S/32)²`; at 320 → 2,100; 480 → 4,725; 640 → 8,400.
- Channels `4 + nc` (no objectness); 2 classes → 6; COCO → 84.
- Reference 320: ≈10.50 MB (10,500,507 B at the reference checkout; exact bytes
  vary by a few dozen with the checkout path embedded in ONNX metadata), 320 nodes,
  195 initializers, opset 17, IR 8, `images [1,3,320,320]` → `output0 [1,6,2100]`.
- FLOPs: Conv 797,028,800 MACs + MatMul 1,920,000 MACs = 798,948,800 MACs;
  ×2 = 1,597,897,600 FLOPs = 1.5979 GFLOPs. 640 → 6.4377 GFLOPs, ratio 4.029,
  99.0% of Ultralytics' published 6.5 GFLOPs.
- Equivalence on one val image: max abs diff 1.2512 × 10⁻³ px (boxes),
  2.0862 × 10⁻⁶ (scores); 1 vs 1 decoded detection.

### 5.5 Budget arithmetic

- `ideal_ms = GFLOPs / (1000 × utilization) × 1000` for 1 TOPS = 1000 GFLOP/s.
- 320: 1.60 / 3.20 / 6.39 / 15.98 ms at 100 / 50 / 25 / 10%.
- 640: 6.44 / 12.88 / 25.75 / 64.38 ms.
- 30 FPS frame = 33.3 ms; 320 at 25% = 6.39 ms = 19.2% of frame.
- Memory knowns: INT8 weights 2.60 MB; FP32 ONNX 10.50 MB; input tensors 307,200 B
  (320) / 1,228,800 B (640); output 50,400 / 201,600 B; board 256 MiB shared with Linux.

### 5.6 Board/toolchain findings (host-verified)

| Variant | Size | Result |
|---|---:|---|
| ONNX 320 (reference) | ≈10.50 MB (10,500,507 B at reference checkout) | `[1,6,2100]`, 1.5979 GFLOPs |
| TPU-MLIR transform output0 | — | 4.5 s; 240/240 tensors passed; min similarity 0.99999982 |
| INT8 output0 `.cvimodel` | 2,905,168 B | Compiles; ION 4.76 MB; **class scores 0.0 → 0 detections** on 12 val |
| Raw-head INT8 `.cvimodel` | 2,904,320 B | ION 4.74 MB; conf 0.25 P 0.594 R 1.000; conf 0.60 P 0.737 R 0.737 |
| BF16 output0 `.cvimodel` | 5,801,384 B | ION 8.05 MB; identical detections at conf 0.25 and 0.75 |
| `--add_postprocess yolov11` | — | transform/deploy compile; simulator aborts `_bottoms.size() == 3` |

Calibration: 50 of 56 training images. Preprocessing: RGB, mean 0, scale 0.0039216,
`keep_aspect_ratio`, 320×320. TPU-MLIR docs list built-in YOLO postprocess for
BM1684X/BM1688/CV186X; CV18xx lowering supports yolov3/v4 variants. Shipped artifact:
`demos/board/artifacts/yolo11n_raw_cv181x_int8.cvimodel`.

---

## 6. Demos and lab instructions

### Demos

| Notebook | Run | What to show | Runtime |
|---|---|---|---|
| `demos/week11_demo_1_labelstudio_to_yolo.ipynb` | Any time after install; no GPU/network | Synthetic LS JSON schema, percent→pixel→YOLO conversion, validation report, box preview | 0.7 s |
| `demos/week11_demo_2_train_yolo.ipynb` | Needs network once for `yolo11n.pt`; GPU recommended | Training log/results, val/test metrics, ONNX audit, equivalence, host latency 320/640, confusion matrix | 26.5 s (reference GPU); training 14.0 s |
| `demos/week11_demo_3_edge_tradeoffs.ipynb` | After Demo 2; CPU only | Resolution ratios, conf/NMS sweeps, 1 TOPS budget, recommended point | 1.0 s |

Run order: Demo 1 → 2 → 3. Demo 2 downloads `yolo11n.pt` to `demos/weights/` and
writes `demos/runs/`; those are temporary and not shipped. Demo 3 needs only
`demos/artifacts/metrics.json` and `val_raw_outputs.npz`. The notebooks set
`YOLO_AUTOINSTALL=False` and a local `YOLO_CONFIG_DIR`, and capture Ultralytics
console output so executed notebooks have no absolute paths.

### Lab sequencing

- **After Session 1:** Exercise 1 (Label Studio JSON → YOLO) and Demo 1; students
  can run Demo 2 if they have a GPU/Colab.
- **During Session 2:** Demo 2 audit walkthrough, Demo 3 threshold sweep, and
  Exercise 3 (ONNX export/audit + trade-offs); inspect `demos/board/README.md` and
  `toolchain_results.json` for the compiler results.
- **After Session 2:** Exercise 2 (if not done) and the mini-project assignment.

### Instructor live-demo checklist

1. Before class: `python -m pip install -r requirements.txt`; run Demo 1 once to
   confirm `demos/data/metal_defects/data.yaml` exists; `YOLO_AUTOINSTALL=False`.
2. Show the first label file and `data.yaml` side by side; ask students to verify the
   class mapping.
3. In Demo 2, show `results.csv` and the ONNX audit; do not run 640 export during a
   short class unless time allows (it adds ~1 s export + ~4 s timing).
4. In Demo 3, change one confidence value and ask what happens to precision/recall.
5. Show `board/README.md` §2 (score collapse) and §4 (postprocess limitation); make
   clear these are host/simulator results.

---

## 7. Troubleshooting

| Symptom | Likely cause | Fix |
|---|---|---|
| `ModuleNotFoundError: ultralytics` / `onnxruntime` in Jupyter | Notebook kernel differs from the environment where requirements were installed | Install in the kernel's Python; register kernel (`python -m ipykernel install --user --name w11venv`) |
| Ultralytics tries to install packages / changes NumPy | `YOLO_AUTOINSTALL` not disabled | Set `os.environ["YOLO_AUTOINSTALL"]="False"` before importing ultralytics; install `onnxruntime` manually |
| `Dataset ... images not found` when training | `data.yaml` `path` or cwd mismatch; Ultralytics resolves relative `path` against its datasets dir | Omit `path` (as shipped) so splits resolve relative to the YAML folder; pass `data=str(path/to/data.yaml)` |
| Training metrics collapse / recall ~0.3 | Too few epochs (5) or wrong YAML/class map | Use 15 epochs, imgsz 320, seed 42; inspect `labels/train/*.txt` and `data.yaml` |
| First box conversion wrong | Treated percentages as pixels or used top-left as center | Use `cx=(x+w/2)/100`, `cy=(y+h/2)/100`, `w=width/100`, `h=height/100` |
| Dataset validation flags boundary boxes | Label Studio box at/over 100% | Reject in converter and report task; fix annotation; do not silently clamp |
| ONNX output shape `[1,84,2100]` unexpectedly | Exported stock COCO `yolo11n.pt` (80 classes) instead of fine-tuned model | Use `runs/.../weights/best.pt` for the 2-class `[1,6,2100]` model |
| Ultralytics val summary P differs from operating point P | Summary uses F1-optimal confidence; operating point uses fixed `conf` | State both conventions; compare at matching thresholds |
| `--add_postprocess yolov11` compile fails or runtime abort | Built-in postprocess not supported on CV18xx (docs list BM/CV186X; runtime expects 3 inputs) | Use raw-head export (`board/make_rawheads_onnx.py`) + CPU sigmoid/NMS; re-check on new toolchains |
| Plain INT8 `.cvimodel` gives 0 detections | Final sigmoid scores quantized to zero | Check tensor info; use raw-head graph; validate decoded predictions vs host |
| `model_transform` fails on custom test image | Mean/scale/pixel format mismatch or non-square without letterbox | Use `--mean 0.0 --scale 0.0039216 --pixel_format rgb --keep_aspect_ratio`; square 320 images |
| Demo 2 slow | Running on CPU | 15 epochs on 56 images takes seconds on GPU, minutes on CPU; use Colab GPU if available |
| Notebook outputs contain absolute paths | Local run without log capture / custom environment | Notebooks capture Ultralytics logs; do not print `Path.cwd()` or absolute paths in student submissions |

---

## 8. Assessment summary

| Component | Points | Description | Rubric/Key |
|---|---:|---|---|
| Exercises 1–3 | formative | Conversion, training/metrics, ONNX/trade-offs; student notebooks + solutions | `exercises/README.md` |
| Quiz | 30 | Part A 10 MCQ × 1; Part B 5 short × 2; Part C 2 calculations × 5; 30 min closed-book | `quiz/quiz.md`, `quiz/answer-key.md` |
| Assignment | 20 | Custom Edge Vision Mini-Project Package: framing/dataset card (4), Label Studio workflow & dataset integrity (4), training/validation/error analysis (4), ONNX/audit & deployment plan (4), report/reproducibility/integrity (4) | `assignment/assignment.md`, `assignment/rubric.md` |

**Assessment notes**

- Grade artifacts, not only reports; cross-check `metrics.json` against `results.csv`
  and logs. There is no single correct accuracy; reward honest method and internal
  consistency.
- **Label Studio disclosure:** using the synthetic sample is fine if labelled
  synthetic; claiming UI runs that did not happen is an integrity issue.
- **Board results optional:** a complete plan with exact CV181x commands, calibration
  design, raw-head/CPU postprocess rationale (or another documented valid approach),
  threshold/resolution trade-offs, and benchmark protocol earns full marks. Never
  accept unmeasured board numbers presented as measured.
- **Common grading pitfalls:** swapped class mapping, box-level splitting, calibration
  from test, thresholds tuned on test, `[1,84,2100]` shape reported for a 2-class
  model, `--add_postprocess yolov11` claimed to work on CV181x, and confusion between
  percentage points and percent.
- **Word count:** report 400–600 words excluding tables/headings/code; ±10% acceptable
  when content is complete.

---

## 9. Bridge to Week 12

Week 11 produces the capstone's backbone. In Week 12 students will:

1. Replace or extend the synthetic data with a real 2-class dataset (or justify the
   synthetic one for a proof of concept), and label it in Label Studio.
2. Compile and run the raw-head `.cvimodel` on the LicheeRV Nano with the camera
   pipeline from Week 10 and the CPU postprocessing outlined in
   `demos/board/board_app_outline.md`.
3. Measure on-board accuracy (P/R/mAP at stated thresholds), median/p95 per stage and
   end-to-end, FPS, memory, and a 30-minute thermal run; compare with host/simulator.
4. Integrate output (overlay, alert, log), rehearse the live demo, and present.
5. Reflect on what changed between synthetic validation and real deployment.

Encourage students to bring their Week 11 package and the calibration folder to the
first Week 12 studio; a clean package saves debugging time.

---

## 10. Source list (short)

Full annotated list with access date in `references.md`. Primary sources used here:

1. Ultralytics — Detect, Detection Datasets, Train, Val, Export, ONNX Integration,
   YOLO Performance Metrics, YOLO11, Model Deployment Options, Training Tips (2026).
2. Label Studio — Install, Set up labeling interface, Image bounding box template,
   Export annotations; Label Studio SDK YOLO exporter source (2026).
3. Sophgo — TPU-MLIR repository, Appx.02 CV18xx Guidance, 09 Add postprocessing,
   07 Quantization, cviruntime; TPU-MLIR paper (2022).
4. Sipeed — LicheeRV Nano wiki; Seeed Studio — reCamera YOLO11n model conversion guide.
5. COCO detection evaluation; Redmon et al. YOLO (2016); Lin et al. COCO (2014).
6. OpenCV — `imgproc.hpp` source and `opencv-python` repository.
