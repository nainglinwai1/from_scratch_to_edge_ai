# Week 11 Quiz — Answer Key and Marking Guide

**Course:** From Scratch to Edge AI (12 weeks)
**Week:** 11 of 12
**Total:** 30 points
**Applies to:** `quiz/quiz.md`

This key gives the correct answer, the reasoning to look for, and the learning
objective each item assesses. All arithmetic was verified with Python (exact
fractions are shown where rounding could cause ambiguity).

## Summary table

| Item | Answer | Points | LO |
|---|---|---:|---|
| A1 | B | 1 | LO2 |
| A2 | B | 1 | LO2/LO3 |
| A3 | B | 1 | LO1 |
| A4 | C | 1 | LO4 |
| A5 | A | 1 | LO4 |
| A6 | B | 1 | LO4 |
| A7 | C | 1 | LO5/LO7 |
| A8 | A | 1 | LO7 |
| A9 | B | 1 | LO7 |
| A10 | A | 1 | LO5 |
| B1 | see §B1 | 2 | LO2 |
| B2 | see §B2 | 2 | LO3 |
| B3 | see §B3 | 2 | LO4 |
| B4 | see §B4 | 2 | LO5 |
| B5 | see §B5 | 2 | LO6 |
| C1 | see §C1 | 5 | LO2, LO4 |
| C2 | see §C2 | 5 | LO4, LO7 |
| **Total** | | **30** | |

Coverage: LO1–LO7 are assessed here; LO8 is assessed in depth by the Week 11
assignment, with B5 and C2(c) touching deployment budgeting.

---

## Part A — Multiple choice (10 × 1 = 10 points)

**A1. B.** `cx = (12.5 + 10/2)/100 = 17.5/100 = 0.175`; `cy = (25 + 20/2)/100 =
35/100 = 0.35`; `w = 0.10`; `h = 0.20`. Label Studio coordinates are percentages of
image width/height, so the 640 × 480 pixel dimensions are not used in the normalized
YOLO row. Option C confuses pixel fractions with normalized fractions.

**A2. B.** YOLO detection lines are `class_id x_center y_center width height` with
class IDs starting at 0 and all coordinates normalized to `[0, 1]`. Pixel
coordinates (A, D) and corner format (C) are wrong.

**A3. B.** Detection returns class + confidence + bounding box per object;
classification returns one label/probability per image; C is segmentation.

**A4. C.** IoU 0.45 is below the 0.50 matching threshold, so the prediction is a
false positive and the unmatched ground-truth box is a false negative. Class match
alone is not enough; localization must pass the threshold.

**A5. A.** Precision = 15 / (15 + 5) = 0.75. Recall = 15 / 20 = 0.75. (Distractor C
confuses 20 objects with 20 predictions.)

**A6. B.** mAP@0.5:0.95 averages AP over IoU thresholds 0.50, 0.55, …, 0.95 (ten
thresholds), rewarding tighter boxes; mAP@0.5 uses only IoU ≥ 0.50.

**A7. C.** 320 = 32 × 10. 300/32 = 9.375, 310/32 = 9.6875, 340/32 = 10.625; none is
an integer multiple, so Ultralytics would round them to 320 or 352 rather than run
at the requested size.

**A8. A.** Lowering confidence admits weaker detections: recall usually rises and
precision usually falls. NMS still removes overlapping boxes, but more candidates
survive.

**A9. B.** Lower NMS IoU suppresses more overlapping boxes of the same class; that
removes duplicates but can delete a genuine adjacent object, lowering recall. It does
not change tensor shapes or score ranges.

**A10. A.** Static batch-1 export with a fixed 320 square input, opset 17, and graph
simplification. Dynamic shapes and batch 8 are not used for this CV181x path.

---

## Part B — Short answer (5 × 2 = 10 points)

Award 2 points for a complete answer covering all required parts; 1 point for a
partial answer with one required part missing or vague; 0 for absent/incorrect.
Equivalent wording is acceptable.

### B1 — Label Studio units and YOLO conversion (LO2)

Expected answer:

- `x`, `y`, `width`, `height` are **percentages (0–100) of the overall image width
  and height**, with `(x, y)` at the **top-left** corner of the box.
- Conversion: `cx = (x + width/2)/100`, `cy = (y + height/2)/100`, `w = width/100`,
  `h = height/100`, and the class ID comes from a label-name → integer mapping.
- The mapping must be documented/checked because Label Studio's default YOLO export
  sorts label names alphabetically unless `<Label category="...">` is set; a swapped
  mapping silently trains the wrong classes with no obvious loss anomaly. Checking
  one known box also catches swapped coordinates or a wrong class order.

2 points: all three (units/corner, formula, mapping rationale). 1 point: units and
formula but mapping only mentioned, or missing corner/formula detail.

### B2 — Box-level splitting and leakage (LO3)

Expected answer:

- Splitting boxes independently puts different objects from the **same image** (and
  near-duplicate frames) into train and validation, so validation tests objects the
  model has effectively already seen; metrics are optimistically biased (leakage).
- It also breaks the dataset format: a YOLO label file belongs to an image, and
  splitting a subset of rows changes the task.
- Instead, split **by image** (or by physical unit such as board/serial), deduplicate
  images by hash first, stratify so both classes appear in each split, keep a held-out
  test split untouched, and validate no image stems/hashes overlap splits.

2 points: leakage explained + correct split-by-image procedure with dedup/stratify or
disjointness check. 1 point: mentions leakage but no checking procedure, or vice versa.

### B3 — mAP variants, confusion matrix, confidence (LO4)

Expected answer:

- mAP@0.5 averages AP over classes at IoU ≥ 0.50; mAP@0.5:0.95 averages over IoU
  thresholds 0.50–0.95 in steps of 0.05, so it also rewards tight localization.
- In the confusion matrix, the **background column** counts predictions with no
  matching ground-truth box (false positives at the evaluation threshold); the
  **background row** counts ground-truth objects missed by the detector (false
  negatives). Off-diagonal real-class cells are cross-class confusions.
- At low validation confidence (e.g. 0.001), many weak/duplicate predictions become
  background-column FPs; Ultralytics' summary P/R are computed at the F1-optimal
  confidence (or stated separately), so the two need not match. Confusion-matrix
  matching may also be class-agnostic while summary metrics use class-aware matching.

2 points: explains both mAP metrics and both background interpretations (+ at least
one reason for the P/R difference). 1 point: one metric or one background meaning
missing.

### B4 — ONNX interface and audit (LO5)

Expected answer:

- Input: `images`, shape `[1, 3, 320, 320]`, float32, RGB 0–1. Output: `output0`,
  shape `[1, 6, 2100]` (for 2 classes: `4 + nc = 6`; anchors `40² + 20² + 10² =
  2100`). Rows are `cx, cy, w, h` in input pixels followed by one class score per
  class (no objectness channel).
- Checks (any three): `onnx.checker.check_model` passes; opset is 17 and IR version
  valid; input/output names and shapes match the model card; node/op counts contain
  expected operators (Conv, Mul, Sigmoid, Concat, Add, Reshape, Split, …); file size
  and FLOPs recorded; PyTorch vs ONNX outputs compared (max abs diff small) and
  decoded detections agree; confidence filter + class-aware NMS run outside the
  graph.

2 points: correct shapes/layout + three checks. 1 point: shapes right but checks
weak or channel layout incomplete.

### B5 — TPU-MLIR CV181x flow and postprocess limitation (LO6)

Expected answer:

- Steps: export static batch-1 ONNX (320); `model_transform.py` with
  `--input_shapes [[1,3,320,320]]`, `--mean 0.0`, `--scale 0.0039216`, RGB,
  `--pixel_format rgb`, `--keep_aspect_ratio`; `run_calibration.py` on 100–1,000
  deployment-domain images from the training split (never test); `model_deploy.py
  --quantize INT8 --processor cv181x --calibration_table ... --test_input/--test_reference
  --tolerance 0.85,0.45 --model x.cvimodel`; validate decoded predictions.
- Lab finding: `model_transform --add_postprocess yolov11` is accepted and
  `model_deploy` compiles, but the CV181x simulator aborts expecting three
  YOLOv3/v4-style inputs; TPU-MLIR docs list built-in YOLO postprocessing for
  BM1684X, BM1688, and CV186X. Workaround: export raw heads (boxes + pre-sigmoid
  logits), compile those, and run sigmoid + confidence filter + class-aware NMS +
  coordinate mapping on the CPU; re-tune thresholds after INT8.

2 points: complete flow (processor, calibration, `.cvimodel`) + limitation and
workaround. 1 point: flow without the caveat, or caveat without flow.

---

## Part C — Calculations (2 × 5 = 10 points)

### C1 — Conversion and IoU (LO2, LO4)

**(a) Pixels (1 point).**
`pixel_x = 20.0/100 × 640 = 128`; `pixel_y = 10.0/100 × 480 = 48`;
`pixel_w = 15.0/100 × 640 = 96`; `pixel_h = 25.0/100 × 480 = 120`.
Answer: `(128, 48, 96, 120)` pixels.

**(b) YOLO row (2 points).**
`cx = (20.0 + 7.5)/100 = 0.2750`; `cy = (10.0 + 12.5)/100 = 0.2250`;
`w = 0.1500`; `h = 0.2500`; class `scratch → 1`.
Answer: `1 0.2750 0.2250 0.1500 0.2500`. (1 point for class + cx/cy; 1 point for
w/h; accept exact values or 0.150/0.250.)

**(c) IoU (2 points).**
Intersection: `x1 = max(100, 120) = 120`, `y1 = max(50, 60) = 60`,
`x2 = min(200, 220) = 200`, `y2 = min(150, 160) = 150` → area `80 × 90 = 7,200`.
Box A area `100 × 100 = 10,000`; box B `100 × 100 = 10,000`.
Union `10,000 + 10,000 − 7,200 = 12,800`. `IoU = 7,200 / 12,800 = 0.5625`.
It **is** a TP at IoU 0.50 (0.5625 ≥ 0.50) and **not** a TP at 0.75
(0.5625 < 0.75). (1 point intersection + areas; 1 point union/IoU and both
threshold conclusions.)

### C2 — Metrics, mAP, and budget (LO4, LO7)

**(a) Per-class and micro metrics (2 points).**
`precision = TP/(TP+FP)`, `recall = TP/(TP+FN)`, `F1 = 2PR/(P+R)`.

- `dent`: P = 8/10 = **0.8000**; R = 8/10 = **0.8000**; F1 = **0.8000**.
- `scratch`: P = 6/10 = **0.6000**; R = 6/10 = **0.6000**; F1 = **0.6000**.
- Micro totals: TP = 14, FP = 6, FN = 6 → P = 14/20 = **0.7000**;
  R = 14/20 = **0.7000**; F1 = **0.7000**.

(1 point per-class row; 1 point micro totals.)

**(b) mAP@0.5 (1 point).**
`mAP@0.5 = (0.80 + 0.60) / 2 = 0.70`.

**(c) Resolution and ideal NPU time (2 points).**
- Pixel positions: `(640 × 640) / (320 × 320) = 409,600 / 102,400 = 4.00` (4× fewer).
- FLOPs: `6.4377 / 1.5979 = 4.0289… ≈ 4.03` (≈ 4×).
- Ideal time at 25% of 1 TOPS (1000 GFLOP/s × 0.25 = 250 GFLOP/s):
  `1.5979 / 250 = 0.0063916 s = 6.39 ms` (using `ms = GFLOPs/(1000×util)×1000`).
- Fraction of a 30 FPS frame: `6.39 / 33.33 = 0.1917 ≈ 19.2%` (about one fifth).
- Note this is arithmetic only; preprocessing, NMS, camera, and display are excluded
  and must be measured on the board.

(1 point pixel + FLOPs ratios; 1 point ideal time and frame fraction with units.)

---

## Marking guidance

- **Multiple choice:** 1 point each, no partial credit.
- **Short answer:** use the 2/1/0 rubric in each section; award 2 only when every
  required part is present and technically correct. Minor spelling does not matter;
  wrong units (percent vs normalized, GFLOPs vs MB) do.
- **Calculations:** award method marks even if a final arithmetic slip occurs, but
  deduct the answer mark when units are missing or the result is inconsistent with
  the working. Accept values within rounding (e.g. `4.03` for the FLOPs ratio,
  `6.39` or `6.40 ms` for the ideal time).
- **Common errors to watch:**
  - Using image pixels instead of percentages in A1/C1; using top-left instead of
    center for YOLO (`cx = x/100`).
  - Confusing precision and recall denominators in A5/C2.
  - Treating an IoU below threshold as a TP in A4 or C1(c).
  - Computing ideal NPU time without the utilization factor, or mixing GFLOPs with
    TOPS (1 TOPS = 1000 GFLOP/s).
  - Claiming `--add_postprocess yolov11` works on CV181x; it is accepted by
    `model_transform` but the verified CV181x runtime expects YOLOv3/v4-style inputs.
- **Integrity:** individual, closed-book. Follow the course academic integrity
  policy if answers appear copied or calculator/phone use is observed.
