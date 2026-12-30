---
marp: true
theme: week08
paginate: true
size: 16:9
footer: From Scratch to Edge AI · Week 11 · Session 1
---

<!-- _class: lead -->

# From images to a detector

## Week 11 · Session 1 — Custom Edge Vision App: Data → YOLO → NPU

105 minutes · Laptop (GPU optional) · Label Studio documented, not required to run

YOLO = You Only Look Once (single-stage object detector)

> **Week 11 takeaway:** A custom edge detector is built in three honest steps — data you can trust, metrics you can interpret, and a deployment budget you can defend.

<!--
Speaker notes (0:00–0:01:30). Welcome back. In Week 10 you ran a pre-trained cvimodel on the LicheeRV Nano; this week you build the model yourself, starting from raw images. YOLO stands for You Only Look Once, a single-stage object detector. Read the takeaway twice. Today ends with a fine-tuned YOLO detector and defensible metrics; Session 2 turns it into an ONNX/NPU deployment plan.
-->

---

## Where we are: from a pre-trained model to a custom detector

| Week | What you built | How Week 11 uses it |
|---|---|---|
| 8 | ONNX export, INT8 quantization, fair benchmarks | Static export, calibration, honest metrics |
| 9 | TPU-MLIR to `.cvimodel` for CV181x | Compilation and validation plan |
| 10 | Camera → NPU inference on the board | Runner adapted to YOLO postprocessing |
| **11 (now)** | **Custom detector: data → YOLO → ONNX → NPU plan** | **This week** |
| 12 | Capstone showcase | Your Week 11 package is the starting point |


<!--
Speaker notes (0:01:30–0:03:30). Read the table as a roadmap. Week 8 produced ONNX and calibration discipline, Week 9 compiled, Week 10 ran on the board. Week 11 inserts three new stages before deployment: a task definition and dataset, a labelled YOLO dataset, and a fine-tuned detector whose ONNX export feeds the same compiler path.
-->

---

## Session 1 at a glance

**By the end of this session you can:**

- **LO1** — Frame a custom edge-vision task: detection vs classification, classes, edge constraints.
- **LO2** — Document a Label Studio image-box workflow and convert percentage rectangles to YOLO normalized `xywh`.
- **LO3** — Build and validate a YOLO dataset: splits, duplicates, leakage, class balance, `data.yaml`.
- **LO4** — Fine-tune a nano YOLO detector and interpret precision, recall, mAP@0.5, mAP@0.5:0.95, and per-class errors.

**Agenda:** Welcome (7 min) → Framing (13) → Data & labeling (20) → Checkpoint 1 (5) → **Break at 0:45 (10)** → Fine-tuning (9) → Metrics & results (16) → Checkpoint 2 (9) → Misconceptions (7) → Wrap-up (9)

<!--
Speaker notes (0:03:30–0:05:00). Walk the four objectives; LO5–LO7 are previewed today and taught in Session 2, LO8 is the assignment. Point out the break at 0:45 and the two checkpoints: one on coordinate conversion/splits at 0:40, one on metrics at 1:20. Tell students the demo notebooks are executed and shipped.
-->

---

## Week 11 takeaway: three honest steps

1. **Data you can trust** — clear label rules, correct coordinates, image-level splits, no leakage.
2. **Metrics you can interpret** — precision/recall at a stated threshold, per-class AP, confusion matrix, and small-split honesty.
3. **A deployment budget you can defend** — resolution, thresholds, FLOPs, latency, memory, calibration.

> A high mAP on a leaky dataset or a compiled model nobody validated is not progress.

<img src="../../../shared/diagrams/deployment-pipeline.svg" alt="Edge AI deployment pipeline from PyTorch to LicheeRV Nano" style="display:block; width:auto; max-width:100%; height:230px; margin:10px auto 0;" />

<!--
Speaker notes (0:05:00–0:07:00). Emphasize that each step can fail independently: a swapped class map, a leaked validation set, or an INT8 compile that passes tensor similarity but detects nothing. Ask students to keep a running list of which step each slide belongs to; the diagram shows how these steps sit between Week 8's export and Week 12's capstone. Today focuses on steps 1 and 2 and previews step 3.
-->

---

## Detection vs classification

| | Classification | Detection (this week) |
|---|---|---|
| Output | one class label per image | a list of class + confidence + box |
| Label | one label per image | one box per object |
| Metric | accuracy, F1 | precision, recall, mAP, IoU matching |
| Cost | cheaper | more data, annotation, postprocessing |

- Use detection when you need **where**, **how many**, or **multiple classes in one image**.
- **YOLO** (You Only Look Once) predicts boxes and class scores in **one forward pass**; confidence filtering and NMS run **outside** the network.
- The output is variable-length: an empty image yields zero detections.

<!--
Speaker notes (0:07:00–0:11:00). Ask: "If the task is 'is this board defective?', do we need boxes?" A classifier is simpler. But our task must locate and count two defect types, so detection wins. Stress that YOLO's network does not output final boxes; it outputs thousands of candidates, and postprocessing decides what survives.
-->

---

## Classes are a design decision

- A class is an **operational rule**, not just a word: two annotators must apply it the same way.
- Our synthetic classes: `dent` (18–38 px shaded ellipse) and `scratch` (55–105 px bent bright line).
- Real rules use physical criteria and explicitly exclude non-defects (dust, glare, flux).
- Low annotator agreement → noisy labels → unstable metrics; drop or sharpen the class.

```text
dent    -> 0   (alphabetical: Label Studio default)
scratch -> 1
```

> Write the mapping down; a swapped mapping trains the wrong classes with healthy losses.

<!--
Speaker notes (0:11:00–0:15:00). Give the insufficient-solder example: if two annotators cannot agree on its boundary, fix the rule before adding the class. Point out the alphabetical default from Label Studio's YOLO exporter and how a category attribute can override it. Ask students to state one exclusion rule for "scratch".
-->

---

## Edge constraints come first

- **SG2002:** 1 TOPS INT8 NPU, 256 MiB memory shared with Linux (vendor label "256 MB"); beta PCB rev 70405 limited to 0.5 TOPS.
- **Input size:** 320 × 320 vs 640 × 640 → 4× fewer pixel positions and conv FLOPs.
- **Model size:** `yolo11n` 2.6 M parameters → ~10.5 MB FP32 ONNX, ~2.6 MB INT8 weights.
- **Postprocessing:** 2,100 candidate boxes at 320 for filtering and NMS, on the CPU.
- **Small objects:** a 9 px defect at 320 becomes 4.5 px at 160 — below the finest stride (8 px).

<!--
Speaker notes (0:15:00–0:20:00). Use the board numbers as a budget, not trivia. Ask why 640 is risky: 4× compute and activation memory on a 1 TOPS device. The smallest synthetic object is 9 px tall across the dataset (14 px in validation); at half resolution it falls under the stride-8 grid. Session 2 turns these constraints into numbers.
-->

---

## The dataset we use in class

- **Synthetic** `metal_defects`: 80 JPEG images, 320 × 320, 1–2 rendered defects each, seed 42.
- **Classes:** `dent = 0`, `scratch = 1`; 120 objects total (60 / 60).
- **Split by image:** train 56 images / 83 objects (44 dent, 39 scratch); val 12 / 19 (7, 12); test 12 / 18 (9, 9).
- **Sizes:** box width 10–110 px, height 9–95 px; median area 1,008 px² (1.0% of image).
- **Why synthetic:** tiny, reproducible, licence-free; **not** a substitute for real factory data.

<img src="../demos/artifacts/dataset_preview.png" alt="Eight synthetic metal images with blue and red ground-truth boxes" style="display:block; width:auto; max-width:100%; height:230px; margin:10px auto 0;" />

<!--
Speaker notes (0:20:00–0:23:00). Show the preview: red boxes are dent, blue are scratch. State clearly this is synthetic and domain gap matters. Point out the class counts: validation has 7 dent vs 12 scratch, and only 19 objects — we will revisit how noisy that is. The dataset and split IDs ship in demos/data/metal_defects/.
-->

---

## Label Studio: install, launch, and configure

Official docs: `pip install label-studio`; `label-studio` opens `http://localhost:8080` (port 8080; Python ≥ 3.8; 8 GB RAM min).

```xml
<View>
  <Image name="image" value="$image"/>
  <RectangleLabels name="label" toName="image">
    <Label value="dent" background="#ef4444"/>
    <Label value="scratch" background="#3b82f6"/>
  </RectangleLabels>
</View>
```

- Docker alternative: `docker run -it -p 8080:8080 -v $(pwd)/mydata:/label-studio/data heartexlabs/label-studio:latest`.
- The `name` fields become `from_name` / `to_name` in the JSON export.
- **Not run in this build environment** — install it yourself from the docs.

<!--
Speaker notes (0:23:00–0:26:00). Walk through the install and launch commands, then the XML: Image is the object, RectangleLabels is the control, Label entries define classes. Mention the Docker option and that port 8080 must be free. Be explicit that the course JSON sample is synthetic; the workflow steps come from the official docs, and students should not claim they ran the UI unless they did.
-->

---

## What the JSON export contains

```json
{
  "from_name": "label", "to_name": "image",
  "type": "rectanglelabels",
  "original_width": 320, "original_height": 320,
  "value": {
    "x": 41.875, "y": 0.3125,
    "width": 10.0, "height": 29.0625,
    "rectanglelabels": ["scratch"]
  }
}
```

- **`x`, `y`, `width`, `height` are percentages of image width/height (0–100).**
- `(x, y)` is the **top-left** corner; `rotation` is in degrees (0 here).
- `original_width` / `original_height` let a converter recover pixels per image.
- Default YOLO export sorts labels **alphabetically** unless `category` is set.

<!--
Speaker notes (0:26:00–0:28:00). This is the most common conversion mistake: treating percentages as pixels or as normalized fractions. Point to the numbers 41.875 and 29.0625; ask what 10% of 320 is. Emphasize top-left vs center. The original dimensions sit next to the result so mixed-size projects convert correctly.
-->

---

## Percentage → pixel → YOLO (worked example 1)

```text
pixel_x = x/100 * original_width      pixel_y = y/100 * original_height
pixel_w = width/100 * original_width  pixel_h = height/100 * original_height
cx = (x + width/2) / 100              cy = (y + height/2) / 100
w  = width / 100                      h  = height / 100
```

First box of the sample (`scratch`, ID 1), image 320 × 320:

- LS: `x = 41.875`, `y = 0.3125`, `width = 10.0`, `height = 29.0625`.
- Pixels: `x = 134.0`, `y = 1.0`, `w = 32.0`, `h = 93.0`.
- YOLO: `cx = (41.875 + 5)/100 = 0.46875`; `cy = (0.3125 + 14.53125)/100 = 0.1484375`; `w = 0.100000`; `h = 0.290625`.
- Row: `1 0.468750 0.148438 0.100000 0.290625`; center `(150.0, 47.5)` px.

<!--
Speaker notes (0:28:00–0:32:00). Do the arithmetic live on the board: 41.875/100 × 320 = 134; width 10/100 × 320 = 32; center = 134 + 16 = 150 → 150/320 = 0.46875. Repeat for y: 1 + 46.5 = 47.5 → 47.5/320 = 0.1484375. Stress that cx depends only on percentages, so the image size cancels for normalized coordinates.
-->

---

## Worked example 2 and class mapping

Image 640 × 480; `x = 10.0`, `y = 20.0`, `width = 20.0`, `height = 25.0`:

- Pixels: `x = 0.10 × 640 = 64`, `y = 0.20 × 480 = 96`, `w = 0.20 × 640 = 128`, `h = 0.25 × 480 = 120`.
- YOLO: `cx = (10 + 10)/100 = 0.20`; `cy = (20 + 12.5)/100 = 0.325`; `w = 0.20`, `h = 0.25`.

**Class-ID mapping is part of the contract**

| Label | YOLO ID | Must match |
|---|---:|---|
| `dent` | 0 | `data.yaml names: 0: dent` |
| `scratch` | 1 | labels, training, postprocessing |

Check a known box before training: a swapped map gives normal losses and wrong classes.

<!--
Speaker notes (0:32:00–0:35:00). Show that pixel boxes depend on each image's width and height while the normalized row does not. Then emphasize the class map: Label Studio sorts alphabetically unless told otherwise; our mapping follows that. A quick spot-check of one label against its image catches both swapped coordinates and swapped classes.
-->

---

## YOLO layout, `data.yaml`, and the converter

```text
metal_defects/
├── images/{train,val,test}/0000.jpg ...
├── labels/{train,val,test}/0000.txt ...
└── data.yaml
```

```yaml
train: images/train
val: images/val
test: images/test
names:
  0: dent
  1: scratch
```

- Omitting `path` makes Ultralytics resolve splits **relative to the YAML folder**.
- One `.txt` per image; rows `class cx cy w h` with 6 decimals; empty file for no objects.
- A pure converter (Demo 1) validates ranges, labels, box edges, then writes files.

<!--
Speaker notes (0:35:00–0:37:00). Show the layout and YAML. Mention that the converter is a pure function: parse JSON, validate every field, convert, write. Keeping `names` next to the labels avoids drift. Six decimals are plenty for 320 px images; more precision is harmless.
-->

---

## Splits, duplicates, leakage, and balance

- **Split by image** (or physical unit — board, session, patient), never by box.
- **Deduplicate by hash** before splitting; near-duplicate frames must not straddle splits.
- **Leakage check:** no image stem or hash may appear in more than one split.
- **Balance check:** count objects per class per split; report rare classes.
- **Resolution:** validation has 19 objects → one object changes recall by **1/19 ≈ 5.3 pp**.
- Record the split seed and image IDs; keep test untouched.

<!--
Speaker notes (0:37:00–0:40:00). Ask what goes wrong with a box-level split: the same image is partly trained and partly tested, and the one-file-per-image format breaks. Deduplicate first; then stratify. Point at the 5.3-point granularity: a 0.9474 recall is 18 of 19; one more miss would be 0.895.
-->

---

## Checkpoint 1 — conversion and splits

**1.** A rectangle on an 800 × 600 image has `x = 25.0`, `y = 40.0`, `width = 12.5`, `height = 10.0`, label `dent` (ID 0). Give (a) the pixel top-left box, (b) the normalized YOLO row, (c) the pixel center.

**2.** Another rectangle has `x = 90.0`, `width = 15.0`. Is it valid? What should the converter do?

**3.** A 100-image dataset has 40 defective and 60 clean images. A colleague splits **by bounding box** 80/20. Name two problems and the fix.

> 3 minutes on paper; compare with a neighbour before answers.

<!--
Speaker notes (0:40:00–0:43:00). Give students three minutes. Circulate for two errors: dividing by percentage instead of multiplying, and forgetting that x + width exceeds 100. For question 3, prompt them to think about both leakage and the label-file format. Do not reveal answers yet.
-->

---

## Checkpoint 1 — answers

**1.** (a) `x = 0.25 × 800 = 200`, `y = 0.40 × 600 = 240`, `w = 0.125 × 800 = 100`, `h = 0.10 × 600 = 60`.
(b) `cx = (25 + 6.25)/100 = 0.3125`, `cy = (40 + 5)/100 = 0.45`, `w = 0.125`, `h = 0.10` → `0 0.3125 0.4500 0.1250 0.1000`.
(c) `(0.3125 × 800, 0.45 × 600) = (250, 270)`, matching `(200 + 50, 240 + 30)`.

**2.** `90 + 15 = 105% > 100%`: invalid, extends past the edge. **Reject** and report the task; do not silently clamp.

**3.** Box-level splits leak the same image into train and validation, and break the one-label-file-per-image format; clean images complicate any box split. Fix: deduplicate by hash, split by image, stratify classes, and check stems/hashes are disjoint.

<!--
Speaker notes (0:43:00–0:45:00). Walk through each answer. In part 1, show that the normalized row is independent of the 800×600 size; the pixel center confirms the formula. In part 2, explain why silent clamping hides bad annotations. In part 3, connect back to the one-file-per-image layout.
-->

---

<!-- _class: lead -->

## Break — 10 minutes

We return at 0:55 with fine-tuning, metrics, and Checkpoint 2.

<!--
Speaker notes (0:45:00–0:55:00). Ten-minute break. Announce the return time and that the next block is the training run and its metrics. Do not fill the break with narration.
-->

---

## Fine-tune `yolo11n`

- `yolo11n`: 2.6 M parameters, 6.5 B FLOPs at 640, 39.5 COCO mAP@0.5:0.95 (published).
- Pretrained COCO weights + 56 training images are enough for two simple classes.
- Our run: 15 epochs, `imgsz=320`, `batch=16`, `seed=42`, `workers=0`, GPU.

```python
from ultralytics import YOLO

model = YOLO("yolo11n.pt")
model.train(
    data="data/metal_defects/data.yaml",
    epochs=15, imgsz=320, batch=16, seed=42,
    workers=0, device=0, project="runs", name="week11_yolo11n",
    exist_ok=True, plots=True,
)
```

<!--
Speaker notes (0:55:00–1:00:00). Explain each argument: 15 epochs is enough here (5 was clearly under-trained in an early test), 320 is native, seed 42 for repeatability, workers 0 for notebook safety. Mention the GPU is optional with a CPU fallback. Ask why we start from pretrained weights rather than the YAML architecture.
-->

---

## What the training run writes

- `weights/best.pt` (best validation fitness), `weights/last.pt`, `args.yaml`.
- `results.csv`: one row per epoch — losses, precision, recall, mAP@0.5, mAP@0.5:0.95.
- Plots: curves, confusion matrix, label/prediction batches.
- Reference run: **14.0 s** training (26.5 s notebook), 15 epochs, RTX 5070 Ti Laptop GPU.
- `best.pt` is selected on **validation**, not training loss.

<img src="../demos/artifacts/training_curves.png" alt="Training loss and validation metric curves for the reference run" style="display:block; width:auto; max-width:100%; height:235px; margin:10px auto 0;" />

<!--
Speaker notes (1:00:00–1:04:00). Point at the curves: losses fall steadily; metrics rise after epoch 10 as the head adapts. Note the dip around epoch 9 — validation metrics on 19 objects are noisy. The run writes best.pt using validation fitness; we never choose checkpoints using test.
-->

---

## Validation and what the metrics mean

- **IoU** = intersection area / union area; a match needs the same class and IoU ≥ threshold.
- **Precision** = TP / (TP + FP): of reported boxes, how many are right.
- **Recall** = TP / (TP + FN): of true objects, how many were found.
- **mAP@0.5**: mean over classes of AP at IoU ≥ 0.50.
- **mAP@0.5:0.95**: mean over classes and IoU 0.50, 0.55, …, 0.95 → rewards tight boxes.
- Summary P/R use the F1-optimal confidence; mAP/matrix use the `conf` passed to `val()` (default 0.001).

<!--
Speaker notes (1:04:00–1:08:00). Define each term with formulas. Stress the difference between mAP@0.5 (is it found?) and mAP@0.5:0.95 (is the box tight?). Explain why Ultralytics summary precision (0.848) differs from our operating point at conf 0.25 (0.655): different confidence conventions and matching; always state thresholds.
-->

---

## Reference results

| Split (images / objects) | P | R | mAP@0.5 | mAP@0.5:0.95 |
|---|---:|---:|---:|---:|
| Validation (12 / 19) | 0.8479 | 0.9462 | 0.8544 | 0.6022 |
| Test (12 / 18) | 0.9008 | 1.0000 | 0.9589 | 0.7777 |

Per class, validation:

| Class | P | R | AP@0.5 | AP@0.5:0.95 |
|---|---:|---:|---:|---:|
| `dent` | 0.9680 | 1.0000 | 1.0000 | 0.8362 |
| `scratch` | 0.7278 | 0.8924 | 0.7088 | 0.3683 |

- Check: `(1.0000 + 0.7088)/2 = 0.8544`; `(0.8362 + 0.3683)/2 = 0.60225 → 0.6022`.
- Test looks better than validation; 12-image splits are noisy — not a reason to claim more.

<!--
Speaker notes (1:08:00–1:12:00). Walk the tables. Ask which number tells you the model is weak: scratch AP50-95 0.368. Show the mean arithmetic. Explain the val/test gap: 12 images each, different objects; do not tune on test. Mention 2,605,126 parameters for the 2-class fine-tuned model.
-->

---

## Operating point and confusion matrix (conf 0.25, NMS IoU 0.5)

- TP 19, FP 10, FN 0 → **29 detections**; P = 19/29 = **0.6552**; R = 19/19 = **1.0000**; F1 = **0.7917**.
- All 10 false positives are duplicate `scratch` boxes; `dent` is clean (7/7).
- Rows = truth, columns = prediction; `background` column = false positives; `background` row = misses.

<img src="../demos/artifacts/confusion_matrix.png" alt="Validation confusion matrix at confidence 0.25 and NMS IoU 0.5" style="display:block; width:auto; max-width:100%; height:295px; margin:10px auto 0;" />

<!--
Speaker notes (1:12:00–1:16:00). Compute the numbers live. Show the matrix: the 10 background-column cells are false positives, no misses. Explain why a low-confusion matrix from Ultralytics has a huge background column (conf 0.001 includes thousands of weak predictions). This sets up Session 2's confidence/NMS sweep.
-->

---

## Small-data pitfalls

- **Split noise:** val 19 objects, test 18 → one object = 5.3 / 5.6 percentage points.
- **Pretrained shortcut:** COCO weights help tiny data converge; they do not replace real data.
- **Domain gap:** synthetic brushed metal is not factory lighting, blur, or reflections.
- **Overfitting:** 56 training images; watch validation curves, use early stopping or fewer epochs.
- **Class mapping:** swapped IDs give normal losses and wrong labels.
- **Test hygiene:** choose checkpoints and thresholds on validation; report test once.

<!--
Speaker notes (1:16:00–1:20:00). Relate each pitfall to a concrete number from our run. Ask: "If your val mAP is 0.85 and test is 0.96, did you improve?" Answer: no, it is 12-image variance. Warn against using test repeatedly to pick epochs or thresholds.
-->

---

## Checkpoint 2 — metrics and trade-offs

**1.** A detector on 20 validation objects has TP = 12, FP = 8, FN = 8 at conf 0.5. Compute P, R, F1. Lowering conf adds 4 TP and 6 FP: recompute and describe the direction.

**2.** Per-class AP@0.5 is 0.86 (`dent`) and 0.52 (`scratch`). What is mAP@0.5? If AP50-95 is 0.70 and 0.22, what is mAP@0.5:0.95, and what does the gap mean?

**3.** Why can validation and test mAP differ by 0.10 on 12-image splits, and what would you do?

> 5 minutes; show formulas and one sentence of interpretation each.

<!--
Speaker notes (1:20:00–1:25:00). Give five minutes. Hints: part 1 recompute denominators carefully; part 2 average the per-class APs at each IoU set; part 3 think about sample size and selection. Circulate and check that students write the formulas, not just numbers.
-->

---

## Checkpoint 2 — answers

**1.** P = 12/20 = 0.60; R = 12/20 = 0.60; F1 = 0.60. With +4 TP, +6 FP: TP 16, FP 14, FN 4 → P = 16/30 = **0.533** (down), R = 16/20 = **0.80** (up), F1 = **0.640** (up).

**2.** mAP@0.5 = (0.86 + 0.52)/2 = **0.69**; mAP@0.5:0.95 = (0.70 + 0.22)/2 = **0.46**. The gap says boxes are localized loosely, especially `scratch` (0.22); mAP@0.5 alone hides it.

**3.** With 19/18 objects, one detection moves recall ~5 pp; splits sample different images. Collect more data, cross-validate or use a larger held-out set, report uncertainty, and never tune on test.

<!--
Speaker notes (1:25:00–1:29:00). Walk each part. For part 1, highlight that F1 can rise while precision falls. For part 2, connect to the reference per-class table (scratch AP50-95 0.368). For part 3, reinforce the "test once" rule.
-->

---

## Common misconceptions

| Myth | Reality |
|---|---|
| "Label Studio exports pixels; use them in YOLO." | Values are **percentages** with top-left origin; YOLO wants normalized center `cx cy w h`. |
| "Falling loss means the class map is right." | Swapped classes train fine and predict wrong; check `data.yaml` and a known box. |
| "High mAP@0.5 means ready to ship." | mAP@0.5 is lenient; deployment needs per-class P/R at stated thresholds and mAP@0.5:0.95. |
| "Random image split is fine with multiple frames per scene." | Near-duplicates leak; split by image/physical unit and dedupe first. |
| "80 synthetic images predict factory accuracy." | Pretraining helps convergence; real lighting/defects are a different distribution. |
| "Pick the threshold on test." | Thresholds and checkpoints use validation; test is reported once. |

<!--
Speaker notes (1:29:00–1:36:00). Ask students to restate each myth before revealing reality. Use the concrete examples: 41.875% box, 5-epoch under-training, val 0.854 vs test 0.959, scratch AP50-95 0.368. Emphasize that these are process failures, not just modeling choices.
-->

---

## Key takeaways, homework, and next session

- **Data:** operational class rules; percentage → normalized center; image-level splits; validate ranges, duplicates, leakage.
- **Train:** pretrained `yolo11n`, 15 epochs, 320 px, seed 42 → val mAP@0.5 0.854, mAP@0.5:0.95 0.602 in 14.0 s.
- **Read:** P/R at a stated threshold, per-class AP, confusion matrix, small-split noise.
- **Homework:** Demo 1; Exercise 1 (~20 min); Demo 2 if you have GPU; read Label Studio export + Ultralytics dataset/val + TPU-MLIR CV18xx docs.
- **Next — Session 2:** static ONNX export/audit → TPU-MLIR CV181x calibration and INT8 `.cvimodel` → resolution/threshold trade-offs → board app and benchmark plan.

> **Week 11 takeaway:** data you can trust, metrics you can interpret, and a deployment budget you can defend.

<!--
Speaker notes (1:36:00–1:45:00). Recite the takeaway together. Assign Demo 1 and Exercise 1; preview Session 2: ONNX export at 320, output [1,6,2100], 1.5979 GFLOPs, TPU-MLIR findings, and threshold sweeps. Tell students to bring their conversion questions to Session 2 and to install requirements before the lab.
-->
