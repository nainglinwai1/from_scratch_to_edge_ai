# Week 11 Quiz — Custom Edge Vision App: Data → YOLO → NPU

**Course:** From Scratch to Edge AI (12 weeks)
**Week:** 11 of 12
**Time:** 30 minutes
**Total:** 30 points
**Work mode:** Individual, closed-book

**Materials:** This question paper and a basic calculator. No notes, textbooks, or
internet access.

## Instructions

- Answer **all** questions. Part A is worth 10 points, Part B 10 points, and Part C
  10 points.
- **Part A:** Each question has exactly one correct option (A–D). Write the letter of
  the best answer.
- **Part B:** Answer in 2–5 sentences or bullet points. Use course terminology; a
  small table or labeled sketch is acceptable where it helps.
- **Part C:** Show the formula, the substitution, the units, and the final answer.
  Carry full precision until the final rounding step.
- A formula sheet is provided below. No other formulas are required.
- Suggested pace: Part A about 6 minutes, Part B about 14 minutes, Part C about
  10 minutes.

## Learning objectives assessed

- **LO1** — Frame a custom edge-vision problem: choose detection vs classification,
  define classes and label rules, and state edge constraints.
- **LO2** — Set up a Label Studio image-box project from official docs, export JSON,
  and convert percentage `rectanglelabels` to YOLO normalized `xywh` with a documented
  class-index mapping.
- **LO3** — Build and validate a YOLO dataset: split by image, check class balance,
  duplicates, and leakage, write `data.yaml`, and explain small-data pitfalls.
- **LO4** — Fine-tune a nano Ultralytics YOLO detector and interpret precision,
  recall, mAP@0.5, mAP@0.5:0.95, per-class errors, and the confusion matrix.
- **LO5** — Export a trained detector to static batch-1 ONNX (opset 17, simplify) and
  audit its inputs, outputs, operators, size, and FLOPs; verify PyTorch ↔ ONNX
  equivalence.
- **LO6** — Explain TPU-MLIR CV181x/SG2002 preparation: deployment calibration,
  INT8 `.cvimodel` compilation, `--processor cv181x`, YOLO postprocess handling, and
  validating predictions against the host.
- **LO7** — Quantify resolution (640 → 320) and threshold (confidence, NMS IoU)
  trade-offs with precision/recall and a 1 TOPS latency budget, and recommend an
  operating point.
- **LO8** — Plan and report a board deployment (camera → NPU → postprocess → display)
  with an accuracy/latency/FPS/memory/thermal benchmark and a Week 12 handoff.

LO8 is assessed in depth by the Week 11 assignment; B5 and C2 also touch deployment
budgeting.

## Formula sheet (provided)

```text
Label Studio rectangle -> pixels
  pixel_x = (x / 100) * original_width        pixel_y = (y / 100) * original_height
  pixel_w = (width / 100) * original_width    pixel_h = (height / 100) * original_height
  (x, y) is the top-left corner; x, y, width, height are percentages of image size

Label Studio rectangle -> YOLO normalized xywh
  cx = (x + width / 2) / 100        cy = (y + height / 2) / 100
  w_norm = width / 100              h_norm = height / 100
  YOLO line: class_id cx cy w h     (class IDs start at 0; coordinates in [0, 1])

Intersection over Union (IoU)
  IoU = area(intersection) / area(union)
  area(union) = area(A) + area(B) - area(intersection)

Detection metrics
  precision = TP / (TP + FP)        recall = TP / (TP + FN)
  F1 = 2 * precision * recall / (precision + recall)
  mAP@0.5 = mean over classes of AP at IoU >= 0.50
  mAP@0.5:0.95 = mean over classes and IoU thresholds 0.50, 0.55, ..., 0.95

Resolution and latency
  pixel positions ratio (640 -> 320) = (640 / 320)^2 = 4
  conv FLOPs ratio ~ 4 (both input dimensions halve)
  YOLO input size should be a multiple of the maximum stride, 32
  ideal NPU time (ms) = GFLOPs / (1000 * utilization) * 1000    (1 TOPS = 1000 GFLOP/s)
  FPS = 1000 / latency_ms           frame budget at 30 FPS = 1000 / 30 = 33.3 ms
```

## Part A — Multiple choice (10 questions × 1 point = 10 points)

**A1.** A Label Studio rectangle in a 640 × 480 project has `x = 12.5`, `y = 25.0`,
`width = 10.0`, `height = 20.0` (all percentages). What is the corresponding YOLO
label `cx cy w h` (normalized to 0–1)? *(1 point)*

A. `0.125 0.250 0.100 0.200`
B. `0.175 0.350 0.100 0.200`
C. `0.175 0.350 0.640 0.960`
D. `0.225 0.450 0.100 0.200`

**A2.** Which line correctly follows the Ultralytics YOLO detection label format for
an object of class 2? *(1 point)*

A. `2 120 80 60 40` (pixels)
B. `2 0.500 0.400 0.200 0.100` (normalized center and size)
C. `2 0.300 0.200 0.500 0.400` (normalized top-left and bottom-right)
D. `2 80 120 40 60` (normalized pixels)

**A3.** Which task output matches object detection rather than image classification?
*(1 point)*

A. One class label and probability per image.
B. A class label, confidence score, and bounding box for each detected object.
C. One class label per pixel.
D. A fixed-length feature vector for retrieval.

**A4.** A detector's best prediction for an object has IoU 0.45 with the only
ground-truth box. The evaluation uses an IoU threshold of 0.50. How is that
prediction counted? *(1 point)*

A. True positive (TP), because any overlap counts.
B. True positive (TP), because IoU ≥ 0.25.
C. False positive (FP), and the ground-truth object counts as a false negative (FN).
D. True negative (TN), because the classes match.

**A5.** On a validation split, a detector makes 20 predictions. 15 match ground-truth
boxes of the same class at IoU ≥ 0.5; 5 are false positives. There are 20
ground-truth objects in total. What are precision and recall? *(1 point)*

A. precision 0.75, recall 0.75
B. precision 0.75, recall 1.00
C. precision 0.80, recall 0.75
D. precision 0.75, recall 0.80

**A6.** Which statement best describes mAP@0.5:0.95 compared with mAP@0.5?
*(1 point)*

A. It only evaluates the best class and ignores the others.
B. It averages AP over IoU thresholds 0.50, 0.55, …, 0.95, so it rewards tight box
   localization as well as classification.
C. It uses a confidence threshold of 0.95 and is therefore stricter.
D. It is the same metric computed on 95% of the validation images.

**A7.** A YOLO detector is exported with a static input shape. Which `imgsz` is a
valid multiple of the model's maximum stride, 32? *(1 point)*

A. 300
B. 310
C. 320
D. 340

**A8.** You lower the confidence threshold at inference from 0.60 to 0.25 while
keeping NMS unchanged. What is the typical effect? *(1 point)*

A. More detections: recall usually rises, precision usually falls.
B. Fewer detections: precision rises and recall falls.
C. No change, because NMS removes all extra boxes.
D. mAP@0.5 always becomes 1.0.

**A9.** You lower the NMS IoU threshold from 0.5 to 0.1. What is the main risk?
*(1 point)*

A. More duplicate boxes survive.
B. Two real, overlapping objects of the same class can be suppressed, lowering recall.
C. The model output shape changes from `[1, 6, 2100]` to `[1, 84, 8400]`.
D. Confidence scores are no longer in `[0, 1]`.

**A10.** Which ONNX export configuration matches the static batch-1 NPU preparation
used in Week 11? *(1 point)*

A. `format="onnx", imgsz=320, opset=17, simplify=True, dynamic=False, batch=1`
B. `format="onnx", imgsz=320, opset=17, simplify=True, dynamic=True, batch=8`
C. `format="onnx", imgsz=640, opset=11, simplify=False, dynamic=True, batch=1`
D. `format="torchscript", imgsz=320, dynamic=False, batch=1`

## Part B — Short answer (5 questions × 2 points = 10 points)

**B1.** Label Studio stores an image rectangle with fields `x`, `y`, `width`,
`height`, and `rectanglelabels`. Explain (i) what units the four numbers use, (ii)
which corner `(x, y)` marks, and (iii) the formula that converts them to YOLO's
`class cx cy w h`. Why must the class-index mapping be written down and checked?
*(2 points)*

**B2.** A teammate splits a 300-image detection dataset randomly at the **box** level
(each bounding box independently goes to train or validation) and trains a YOLO
detector. Explain two things that can go wrong and how you would build and check the
splits instead. *(2 points)*

**B3.** Explain the difference between mAP@0.5 and mAP@0.5:0.95. In a detection
confusion matrix, what do the `background` row and `background` column represent?
Why can the confusion matrix computed at a low validation confidence differ from the
summary precision/recall row? *(2 points)*

**B4.** A fine-tuned `yolo11n` detector has 2 classes and takes 320 × 320 RGB input.
It is exported to ONNX with `nms=None`. State the expected input and output tensor
names and shapes, explain what the output channels and last dimension contain, and
list three checks you would perform in an ONNX audit. *(2 points)*

**B5.** List the TPU-MLIR steps to compile a YOLO11 ONNX detector for the SG2002/CV181x
NPU, including the processor flag, calibration data source/count, and output file
type. Then explain what the Week 11 lab found about `--add_postprocess yolov11` on
CV181x and the workaround used instead. *(2 points)*

## Part C — Calculations (2 questions × 5 points = 10 points)

**C1.** A 640 × 480 image has one Label Studio rectangle of class `scratch` with
`x = 20.0`, `y = 10.0`, `width = 15.0`, `height = 25.0` (percentages). The class
mapping is `dent → 0`, `scratch → 1`.

(a) Convert the rectangle to pixels: give top-left `x`, `y` and size `w`, `h`.
*(1 point)*

(b) Convert it to a normalized YOLO row `class_id cx cy w h`. Give `cx, cy, w, h`
to four decimals. *(2 points)*

(c) A predicted box at pixel coordinates `[x1, y1, x2, y2] = [100, 50, 200, 150]`
is compared with a ground-truth box `[120, 60, 220, 160]`. Compute the IoU (show
intersection area, each box area, and union area). Is it a true positive at an IoU
threshold of 0.50? At 0.75? *(2 points)*

**C2.** A 2-class detector is evaluated at `conf = 0.5`, `IoU = 0.5`.

| Class | TP | FP | FN |
|---|---:|---:|---:|
| `dent` | 8 | 2 | 2 |
| `scratch` | 6 | 4 | 4 |

(a) Compute precision, recall, and F1 for each class, then the micro-averaged
(overall) precision, recall, and F1 across both classes. Show formulas.
*(2 points)*

(b) The average precision at IoU 0.5 is 0.80 for `dent` and 0.60 for `scratch`. What
is mAP@0.5? *(1 point)*

(c) The detector was exported at 640 × 640 with 6.4377 GFLOPs and at 320 × 320 with
1.5979 GFLOPs. Compute the pixel-position ratio and the FLOPs ratio (640 over 320)
to two decimals. On a 1 TOPS INT8 NPU running at 25% utilization, what is the ideal
arithmetic time in ms for the 320 model? What fraction of a 30 FPS frame budget
(33.3 ms) is that? *(2 points)*

**End of quiz.**
