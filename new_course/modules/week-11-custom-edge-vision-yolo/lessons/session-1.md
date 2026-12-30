# Week 11 · Session 1 — Custom Edge Vision App: Data → YOLO

| Field | Value |
|---|---|
| **Module** | Week 11 — Custom Edge Vision App: Data → YOLO → NPU (From Scratch to Edge AI) |
| **Session** | 1 of 2 |
| **Duration** | 105 minutes (fits a 90–120 minute slot) |
| **Audience** | University students and hobbyists who completed Week 10 |
| **Prerequisites** | Weeks 1–10, especially CNNs (Week 6), ONNX/quantization (Week 8), TPU-MLIR (Week 9), LicheeRV Nano inference (Week 10); basic Python, NumPy, and PyTorch. |
| **Materials** | Session 1 slides; laptop with `requirements.txt` installed (GPU optional); `demos/data/metal_defects/`; Demo 1 notebook; `labelstudio_export_sample.json`; paper for checkpoints. Label Studio is documented but not required to run. |
| **Learning objectives addressed** | LO1, LO2, LO3, LO4 (LO5–LO7 previewed; LO8 at assignment) |

> **Week 11 takeaway:** A custom edge detector is built in three honest steps — data
> you can trust, metrics you can interpret, and a deployment budget you can defend.

## Session plan

| Time | Section | Content |
|---|---|---|
| 0:00–0:07 | 1. Welcome and roadmap | From Week 10 inference to a custom detector; where YOLO fits in the pipeline. |
| 0:07–0:20 | 2. Problem framing | Detection vs classification; edge constraints; class definitions and label rules. |
| 0:20–0:40 | 3. Data and labeling | Collection; Label Studio setup and RectangleLabels; JSON export; percentage → YOLO conversion; splits, duplicates, leakage, class balance. |
| 0:40–0:45 | 4. Checkpoint 1 | Coordinate conversion and split hygiene (questions + answers). |
| 0:45–0:55 | Break | — |
| 0:55–1:04 | 5. Fine-tuning a nano YOLO | Dataset YAML; `yolo11n`; training arguments; what the run writes. |
| 1:04–1:20 | 6. Reading detection metrics | Precision, recall, mAP@0.5, mAP@0.5:0.95, confusion matrix, per-class errors, small-data pitfalls. |
| 1:20–1:29 | 7. Checkpoint 2 | Metric arithmetic and interpretation (questions + answers). |
| 1:29–1:36 | 8. Common misconceptions | Corrections and discussion. |
| 1:36–1:45 | 9. Wrap-up and homework | Summary; Exercise 1; Demo 1; preview Session 2 deployment sprint. |

## 1. Welcome and roadmap

In Week 10 you ran a pre-trained `.cvimodel` on the LicheeRV Nano: camera frames
went in, an INT8 NPU ran the graph, and you measured latency and FPS. The model was
already built and trained for a fixed task. This week you build the model yourself.

Week 11 has two sessions. Today we start with a problem someone actually has — "flag
two kinds of defect on a metal surface" — and carry it from raw images to a
fine-tuned YOLO (You Only Look Once) detector. Session 2 carries the result to the NPU: ONNX export, a
TPU-MLIR CV181x compilation plan, an INT8 `.cvimodel`, resolution and threshold
trade-offs, and a camera → NPU application plan on the LicheeRV Nano.

| Week | What you built | How Week 11 uses it |
|---|---|---|
| 6 | A CNN classifier for CIFAR-10 | Detection adds *where* and *how many*, not just *which class* |
| 8 | ONNX export and INT8 quantization | Static batch-1 export, calibration discipline, honest metrics |
| 9 | TPU-MLIR compilation to `.cvimodel` | CV181x path, calibration table, compiler/simulator validation |
| 10 | Camera → NPU inference on the board | The runner and benchmark protocol adapted to YOLO postprocessing |
| **11 (now)** | **A custom detector, end to end** | **Data → YOLO → ONNX → NPU plan** |
| 12 | Capstone | Your Week 11 package is the starting point |

The takeaway for the whole week is on the slide: **a custom edge detector is built
in three honest steps — data you can trust, metrics you can interpret, and a
deployment budget you can defend.** Every section today attacks one of those three.

## 2. Problem framing: detection vs classification

### 2.1 What detection adds

A classifier maps one image to one label: `{dent, scratch}`. A detector maps one
image to a **variable-length list** of objects, each with a class, a confidence, and
a bounding box:

```text
[ {class: "scratch", conf: 0.78, box: [x1, y1, x2, y2]},
  {class: "dent",    conf: 0.81, box: [x1, y1, x2, y2]} ]
```

That difference drives everything else. Detection needs box annotations rather than
one label per image; its metrics match predicted boxes to ground-truth boxes by
overlap; and its postprocessing (confidence filtering and non-maximum suppression)
runs outside the neural network. If an application only needs "is there a defect in
this crop?", a classifier is simpler and cheaper. If it needs to **locate, count, or
distinguish classes on the same image**, use a detector.

### 2.2 Classes are a design decision

A class is not just a word; it is an operational rule that two annotators can apply
the same way. In our synthetic dataset the classes are deliberately visual:

- `dent` — a shaded elliptical depression with a lit rim, 18–38 px across;
- `scratch` — a bright, slightly bent line with a dark shadow edge, 55–105 px long.

For a real metal-inspection project you would write rules in physical units: "a
scratch is a linear mark at least 1 mm long", "a dent is a depression visible under
grazing light", and you would list what is *not* a defect (dust, oil, reflections).
The rule decides what gets boxed, and therefore what the model can learn. A class
with low annotator agreement produces noisy labels and unstable metrics.

### 2.3 Edge constraints come first

The LicheeRV Nano's SG2002 has a **1 TOPS INT8 NPU** and **256 MiB of memory shared
with Linux** (vendor label "256 MB"; beta PCB revision 70405 is limited to 0.5 TOPS).
That shapes the problem before any training:

- **Input size.** 320 × 320 instead of 640 × 640 costs four times fewer pixel
  positions and convolution FLOPs. The trade-off is small objects: a defect that is
  9 px tall at 320 becomes 4.5 px at 160, below the finest detection stride of 8 px.
- **Model size.** A nano detector has about 2.6 M parameters: 10.5 MB as FP32 ONNX,
  about 2.6 MB as INT8 weights, plus activations and runtime.
- **Postprocessing budget.** YOLO's confidence filter and NMS run on the CPU. At
  320, the raw output has 2,100 candidate boxes; that is cheap on a laptop and not
  free on a 1 GHz RISC-V core.

We will quantify all three in Session 2. Today's job is to make the data and model
deserve the deployment.

## 3. Data and labeling

### 3.1 The synthetic dataset we use in class

The course ships `demos/data/metal_defects/`: 80 generated 320 × 320 JPEG images of
brushed-metal-like backgrounds with one or two rendered defects. It is synthetic on
purpose — reproducible, tiny (3.9 MB raw plus splits), and free of privacy or licence
problems — but it is **not** a substitute for real factory images. What transfers is
the workflow.

Class IDs follow Label Studio's default alphabetical YOLO export order:
`dent → 0`, `scratch → 1`. There are 120 objects in total (60 of each class). The
split is by image: 56 train images (83 objects: 44 dent, 39 scratch), 12 validation
(19 objects: 7 dent, 12 scratch), and 12 test (18 objects: 9 dent, 9 scratch).

### 3.2 Label Studio: install, launch, and configure

Label Studio is an open-source labeling tool. Per the official documentation:

```bash
python3 -m venv env
source env/bin/activate
python -m pip install label-studio
label-studio
```

It serves a web UI at `http://localhost:8080` (port 8080 must be free). A Docker
option is `docker run -it -p 8080:8080 -v $(pwd)/mydata:/label-studio/data
heartexlabs/label-studio:latest`. The docs list Python ≥ 3.8 for pip installs,
8 GB RAM minimum (16 GB recommended), and a recent Chrome browser.

> **Honesty note.** Label Studio was not installed or run in the build environment
> for these course materials. The JSON file used in Demo 1 is a **synthetic sample
> that follows Label Studio's documented export schema**. In a real project you
> would run the commands above, label images in the UI, and export JSON; the parsing
> and conversion code is identical. Never claim you ran a UI you did not run.

A minimal labeling interface is XML with an Object tag (the image), a Control tag
(the rectangle labels), and a Visual wrapper:

```xml
<View>
  <Image name="image" value="$image"/>
  <RectangleLabels name="label" toName="image">
    <Label value="dent" background="#ef4444"/>
    <Label value="scratch" background="#3b82f6"/>
  </RectangleLabels>
</View>
```

You can paste this under **Settings → Labeling Interface** (or load it from the
command line with `label-studio my_project start --label-config config.xml`). The
`name="label"` and `name="image"` strings become `from_name` and `to_name` in the
export, so keep them consistent with your converter.

### 3.3 What the JSON export contains

Exporting a project to **JSON** yields a list of tasks. Each task has `data` (the
image reference) and `annotations`; inside each annotation, `result` is a list of
regions. For an image rectangle the fields are:

```json
{
  "id": "box_000_0",
  "from_name": "label",
  "to_name": "image",
  "type": "rectanglelabels",
  "original_width": 320,
  "original_height": 320,
  "image_rotation": 0,
  "value": {
    "x": 41.875, "y": 0.3125,
    "width": 10.0, "height": 29.0625,
    "rotation": 0,
    "rectanglelabels": ["scratch"]
  }
}
```

The critical fact: **`x`, `y`, `width`, and `height` are percentages of the image's
overall width and height (0–100)**, and `(x, y)` is the **top-left corner**. They are
not pixels, and they are not centered. Label Studio also writes the original image
dimensions next to the result, so a converter can recover exact pixels per image.

The export formats also include a built-in **YOLO** option for `RectangleLabels`.
Label Studio's converter sorts label names alphabetically unless a `<Label>` sets an
explicit `category` attribute. That default is why our mapping is `dent = 0`,
`scratch = 1`; if you choose a different order, write it down in `data.yaml` and
verify it against a known box.

### 3.4 Worked conversion: percentages → pixels → YOLO

YOLO wants one line per object:

```text
class_id x_center y_center width height
```

with all four coordinates **normalized to [0, 1]** and `(x_center, y_center)` in the
middle of the box. The conversion is:

```text
pixel_x = x / 100 * original_width        pixel_y = y / 100 * original_height
pixel_w = width / 100 * original_width    pixel_h = height / 100 * original_height

cx = (x + width / 2) / 100
cy = (y + height / 2) / 100
w_norm = width / 100
h_norm = height / 100
```

**Example 1 (the first box of our sample).** Image 320 × 320; `x = 41.875`,
`y = 0.3125`, `width = 10.0`, `height = 29.0625`; class `scratch` (ID 1).

- Pixels: `x = 0.41875 × 320 = 134.0`; `y = 0.003125 × 320 = 1.0`;
  `w = 0.10 × 320 = 32.0`; `h = 0.290625 × 320 = 93.0`.
- Center: `cx = (41.875 + 5.0) / 100 = 0.46875`; `cy = (0.3125 + 14.53125) / 100
  = 0.1484375`; `w_norm = 0.100000`; `h_norm = 0.290625`.
- Check: center in pixels is `(0.46875 × 320, 0.1484375 × 320) = (150.0, 47.5)`,
  which equals `(134 + 32/2, 1 + 93/2)`. Exact.

**Example 2 (a 640 × 480 image).** `x = 10.0`, `y = 20.0`, `width = 20.0`,
`height = 25.0`.

- Pixels: `x = 64`, `y = 96`, `w = 128`, `h = 120`.
- YOLO: `cx = (10 + 10)/100 = 0.20`; `cy = (20 + 12.5)/100 = 0.325`;
  `w = 0.20`, `h = 0.25`.

Notice that `cx` and `cy` depend on the percentages only — the image size cancels
out for the normalized row — while pixel boxes depend on the image's own width and
height. This is why a mixed-size Label Studio project still converts correctly, and
why you must not reuse one image's pixel dimensions for another.

A pure function is easy to test. The Demo 1 helper `ls_result_to_yolo` does exactly
the formulas above, and `parse_ls_tasks` validates before converting:

```python
def ls_result_to_yolo(value, class_to_id):
    labels = value.get("rectanglelabels") or []
    if len(labels) != 1:
        raise ValueError(f"expected one label, got {labels!r}")
    name = labels[0]
    x, y, w, h = (float(value[k]) for k in ("x", "y", "width", "height"))
    if w <= 0 or h <= 0:
        raise ValueError("box must have positive size")
    return class_to_id[name], (x + w / 2) / 100, (y + h / 2) / 100, w / 100, h / 100
```

### 3.5 Turning the export into a YOLO dataset

Ultralytics expects parallel folders and a YAML:

```text
metal_defects/
├── images/train/0000.jpg ...     labels/train/0000.txt ...
├── images/val/...                labels/val/...
├── images/test/...               labels/test/...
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

Omitting `path` makes Ultralytics resolve the split folders relative to the YAML
file's own directory (verified in 8.4.265). Every image has a matching `.txt`; a
label row with six decimals like `1 0.468750 0.148438 0.100000 0.290625` is the
converted first box.

### 3.6 Splits, duplicates, leakage, and balance

Three dataset bugs destroy more student projects than any modeling mistake:

1. **Wrong split unit.** Splitting boxes (or frames) independently puts parts of the
   same image, or near-duplicate frames of the same scene, into both train and
   validation. The model is tested on what it trained on; validation metrics are
   optimistically biased. **Split by image** — or by physical unit (board, patient,
   session) for real data — and deduplicate images by hash first.
2. **Leakage.** Any image (or near-duplicate) appearing in more than one split is
   leakage. Check file stems and SHA-256 hashes across splits and record the seed
   and IDs so the split is reproducible.
3. **Class imbalance and empty labels.** Count objects per class per split. If one
   class is rare, an overall average hides it. In our split, validation has 7 `dent`
   and 12 `scratch`; test has 9 and 9. With 19 validation objects, **one object
   moves recall by 1/19 ≈ 5.3 percentage points** — keep that resolution in mind
   when reading metrics later.

The dataset validator used in Demo 1 checks five fields per line, class IDs in
range, normalized coordinates in range, boxes within image edges, image/label
pairing, duplicate hashes, and split leakage. In the reference run all checks pass:
120 boxes, 60 per class, no duplicates, no leakage.

### Check your understanding — first box round trip

A 320 × 320 image has a scratch box at pixel top-left `(134, 1)` with pixel size
`32 × 93`. Without looking at the worked example, write its YOLO label row and its
pixel center.

<details><summary>Show answer</summary>

Normalized: `w = 32/320 = 0.100000`, `h = 93/320 = 0.290625`,
`cx = (134 + 16)/320 = 150/320 = 0.468750`,
`cy = (1 + 46.5)/320 = 47.5/320 = 0.1484375`. Row:
`1 0.468750 0.148438 0.100000 0.290625` (class 1 = `scratch`). Pixel center
`(150.0, 47.5)`.
</details>

### Checkpoint 1 — conversion and splits

**1.** A Label Studio rectangle on a 800 × 600 image has `x = 25.0`, `y = 40.0`,
`width = 12.5`, `height = 10.0`, label `dent` (ID 0). Give (a) the pixel top-left
box, (b) the YOLO normalized row, and (c) the pixel center.

**2.** Another rectangle has `x = 90.0`, `width = 15.0`. Is it valid? What should a
converter do?

**3.** A dataset has 100 images, 40 with defects and 60 clean. A colleague makes a
random 80/20 split *by bounding box*. Name two problems and the fix.

<details><summary>Show answer</summary>

**1.** (a) `x = 0.25 × 800 = 200`, `y = 0.40 × 600 = 240`, `w = 0.125 × 800 = 100`,
`h = 0.10 × 600 = 60`. (b) `cx = (25 + 6.25)/100 = 0.3125`; `cy = (40 + 5)/100 =
0.45`; `w = 0.125`; `h = 0.10`; row `0 0.3125 0.4500 0.1250 0.1000`. (c) pixel
center `(0.3125 × 800, 0.45 × 600) = (250, 270)`, matching `(200 + 50, 240 + 30)`.

**2.** `x + width = 105% > 100%`, so the box extends past the image edge. A converter
should reject it (raise an error and report the task/image) rather than clamp
silently; fix the annotation in the source project.

**3.** Box-level splitting puts boxes from the same image into train and validation
(leakage; validation tests seen images), and it breaks the one-label-file-per-image
YOLO layout. Clean images without boxes also complicate any box-level split. Fix:
deduplicate by hash, assign each image wholly to one split, stratify so both defect
and clean images appear in every split, and check stems/hashes are disjoint.
</details>

## 4. Fine-tuning a nano YOLO detector

### 4.1 Why YOLO11-nano and pretrained weights

`yolo11n` is Ultralytics' smallest YOLO11 detector: the published table lists
2.6 M parameters, 6.5 B FLOPs at 640 × 640, and 39.5 COCO mAP@0.5:0.95 (mean Average Precision). A nano model
is the right first experiment for a 1 TOPS NPU and a classroom GPU. Pretrained COCO
weights already encode edges, textures, and shapes, so 56 training images are enough
to learn two simple synthetic classes; training from random weights on this data
would not converge in 15 epochs.

### 4.2 Training the model

The Demo 2 notebook runs this core call:

```python
from ultralytics import YOLO

model = YOLO("yolo11n.pt")
model.train(
    data="data/metal_defects/data.yaml",
    epochs=15, imgsz=320, batch=16, seed=42,
    workers=0, device=0,           # GPU 0; "cpu" fallback
    project="runs", name="week11_yolo11n",
    exist_ok=True, plots=True,
)
```

Key arguments and why we chose them:

| Argument | Value | Reason |
|---|---|---|
| `epochs` | 15 | Enough for this tiny task; avoids a long classroom wait. In an early test, 5 epochs was clearly under-trained (recall ≈ 0.35). |
| `imgsz` | 320 | Native dataset size; 4× fewer pixels than 640. |
| `batch` | 16 | Fits laptop GPU memory comfortably. |
| `seed` | 42 | Fixes initialization/augmentation randomness for repeatable comparison. |
| `workers` | 0 | In-process data loading, safe in notebooks and containers. |
| `device` | GPU if available else CPU | Same code path; GPU time is seconds vs minutes on CPU. |
| `plots` | True | Saves curves, confusion matrix, and prediction batches (SVG/JPG). |

`model.train` writes a run folder with `weights/best.pt` (best validation fitness),
`weights/last.pt`, `results.csv` (one row per epoch), `args.yaml`, and plots. Two
references: run `model.info()` or the log line for the fused parameter count; and
remember that Ultralytics selects `best.pt` by validation fitness, not by training
loss.

### 4.3 Validation and what the numbers mean

```python
metrics = model.val(data="data/metal_defects/data.yaml", imgsz=320,
                    split="val", batch=8, plots=False)
print(metrics.box.mp, metrics.box.mr, metrics.box.map50, metrics.box.map)
```

- **Precision** = TP / (TP + FP): of the boxes the model reports at a chosen
  confidence, how many match a ground-truth box of the same class at IoU ≥ 0.5.
- **Recall** = TP / (TP + FN): of the ground-truth objects, how many were found.
- **AP@0.5** for a class is the area under the precision–recall curve when a
  detection counts as correct at IoU ≥ 0.5. Ultralytics samples 101 recall points
  from 0 to 1.
- **mAP@0.5** is the mean of per-class AP@0.5.
- **mAP@0.5:0.95** averages AP over IoU thresholds 0.50, 0.55, …, 0.95. It rewards
  tight boxes, not just class-correct detections.
- **IoU** between two boxes is `area(intersection) / area(union)`; at threshold 0.5
  a box with IoU 0.56 is a true positive, while at 0.75 it is not.

The validation summary precision/recall are reported at the confidence that
maximizes F1 for the averaged curve (not at the default 0.25), while mAP and the
confusion matrix use the `conf` passed to `val()` (default 0.001). This is why a
separate operating-point analysis at `conf=0.25` can show different P/R than the
summary row — both are correct but answer different questions.

### 4.4 The reference run

The Demo 2 run on the reference laptop (ultralytics 8.4.265, PyTorch 2.13.0+cu130,
RTX 5070 Ti Laptop GPU) trained 15 epochs in **14.0 s** (notebook wall time 26.5 s).
It started from 2,624,080 parameters (80-class head), ended with 2,605,126
parameters for the 2-class model, and exported to a 10.50 MB ONNX graph (10,500,507
bytes at the reference checkout; ONNX metadata embeds the training-data path, so
exact bytes vary slightly with the checkout folder).

| Split (images / objects) | P | R | mAP@0.5 | mAP@0.5:0.95 |
|---|---:|---:|---:|---:|
| validation (12 / 19) | 0.8479 | 0.9462 | 0.8544 | 0.6022 |
| test (12 / 18) | 0.9008 | 1.0000 | 0.9589 | 0.7777 |

Per class on validation: `dent` P 0.9680, R 1.0000, AP50 1.0000, AP50-95 0.8362;
`scratch` P 0.7278, R 0.8924, AP50 0.7088, AP50-95 0.3683. Test: `dent` P 0.9852,
R 1.0000, AP50 1.0000, AP50-95 0.7753; `scratch` P 0.8164, R 1.0000, AP50 0.9178,
AP50-95 0.7801.

Check the arithmetic of the means: `(1.0000 + 0.7088) / 2 = 0.8544`, matching
mAP@0.5; `(0.8362 + 0.3683) / 2 = 0.60225`, reported as 0.6022 (rounding of the
per-class values). The much lower `scratch` AP50-95 says scratches are found but
localized loosely: thin angled lines are sensitive to a few pixels of box error.

## 5. Reading the results like a deployment engineer

### 5.1 Operating point and confusion matrix

Numbers without thresholds are incomplete. Demo 2 evaluates a deployment-like
operating point with confidence ≥ 0.25 and NMS IoU 0.5, using class-aware greedy
matching:

- TP 19, FP 10, FN 0 on validation;
- Precision = 19 / (19 + 10) = 19/29 = **0.6552**;
- Recall = 19 / 19 = **1.0000**;
- F1 = 2 × 0.6552 × 1.0000 / 1.6552 = **0.7917**;
- 29 detections in total (19 matched + 10 false positives).

All 10 false positives are `scratch` duplicates; `dent` has 7 predictions for 7
objects. The confusion matrix (rows truth, columns prediction, last row/column
background) is:

```text
              predicted
              dent  scratch  background
true dent        7      0          0
true scratch     0     12          0
background       0     10          0
```

The `background` column counts false positives (prediction with no truth); the
`background` row counts missed objects (false negatives). A low-confidence
confusion matrix in Ultralytics also includes many low-score predictions, which is
why its background column is much larger; our operating-point matrix is easier to
read. The duplicate scratches set up Session 2: raising confidence or lowering NMS
IoU trades recall for precision.

### 5.2 Small-data pitfalls

- **Split noise.** Validation and test each have 12 images. Validation has 19
  objects, so one miss is 5.3 percentage points; test has 18 objects, 5.6 points.
  The jump from val mAP@0.5 0.854 to test 0.959 is not evidence that the model
  "generalizes better"; it is small-sample variance. Report both and do not tune on
  test.
- **Pretrained shortcut.** COCO pretraining helps a lot on tiny synthetic data.
  It is not a licence to skip data collection on a real task.
- **Synthetic domain gap.** Our images have clean metals and rendered defects. Real
  factory lighting, blur, scale, and reflections will not match; a model that scores
  0.85 here may score far lower on camera frames until fine-tuned on them.
- **Overfitting after many epochs.** With 56 training images, watch validation
  curves; early stopping (`patience`) or fewer epochs can be better than long
  training.
- **Class mapping errors.** A swapped `data.yaml` mapping gives healthy losses and
  wrong labels. Check one known box, always.

### Checkpoint 2 — metrics and trade-offs

**1.** A detector on a 20-object validation set has TP = 12, FP = 8, FN = 8 at
confidence 0.5. Compute precision, recall, and F1. What happens to each if you
lower confidence and gain 4 TP at the cost of 6 more FP?

**2.** Per-class AP@0.5 is 0.86 (`dent`) and 0.52 (`scratch`). What is mAP@0.5? If
`dent` AP50-95 is 0.70 and `scratch` AP50-95 is 0.22, what is mAP@0.5:0.95, and what
does the gap tell you?

**3.** Why might validation and test mAP differ by 0.10 on 12-image splits, and what
would you do about it?

<details><summary>Show answer</summary>

**1.** Precision = 12/20 = 0.60; recall = 12/20 = 0.60; F1 = 0.60. With 4 more TP
and 6 more FP: TP = 16, FP = 14, FN = 4. Precision = 16/30 = 0.533 (down);
recall = 16/20 = 0.80 (up); F1 = 2 × 0.533 × 0.80 / 1.333 = 0.640 (up slightly).
Lower thresholds buy recall at the cost of precision.

**2.** mAP@0.5 = (0.86 + 0.52)/2 = 0.69. mAP@0.5:0.95 = (0.70 + 0.22)/2 = 0.46.
The large gap (0.69 vs 0.46) and the low `scratch` AP50-95 mean boxes are found at
loose IoU but localized poorly, especially for `scratch`; inspect box tightness and
small-object handling.

**3.** With 19 and 18 objects, one detection changes recall by ~5 percentage points,
and thresholds/checkpoint selection use validation only. Collect more data, use
cross-validation or a larger held-out set, report uncertainty, and never tune on
test.
</details>

### Check your understanding — small-split resolution

Validation recall is 0.9462 on 19 objects. About how many objects were found and
missed, and what is the smallest recall change one object can produce?

<details><summary>Show answer</summary>

`0.9462 × 19 ≈ 17.98`, so 18 of 19 objects were found and 1 was missed. One object
changes validation recall by `1/19 ≈ 5.3` percentage points, so differences smaller
than that are not meaningful on this split.
</details>

## 6. Common misconceptions

| Myth | Reality |
|---|---|
| "Label Studio exports pixel coordinates, so I can use them directly in YOLO." | Rectangle values are **percentages of image width/height** with a top-left origin; YOLO needs normalized **center-based** `cx cy w h`. Convert and validate ranges. |
| "If the loss goes down, the class mapping must be right." | A swapped class mapping (`dent`↔`scratch`) produces perfectly healthy losses and wrong predictions. Check `data.yaml` and one known label file. |
| "mAP@0.5 is high, so the detector is ready." | mAP@0.5 is lenient about localization and averages over classes; a deployment decision needs per-class recall/precision at a stated confidence and NMS IoU, plus mAP@0.5:0.95 for box tightness. |
| "One random image-level split is fine even with multiple frames per scene." | Near-duplicate frames straddling splits leak information; split by image/physical unit and deduplicate first. |
| "With a pretrained model and 80 images, real-world accuracy will be similar." | Pretraining helps convergence; the 0.85 validation mAP is on synthetic twins of the same generator. Real camera lighting, blur, and defects are a different distribution. |
| "Test accuracy tells me which threshold to choose." | Tuning threshold on test contaminates the holdout. Choose thresholds on validation; report test once. |

## 7. Summary, homework, and preview

Today we framed a detection task, documented a Label Studio workflow from official
docs, converted percentage rectangles to normalized YOLO labels with a worked
example, built a split/validation discipline, and fine-tuned `yolo11n`: 15 epochs
in 14.0 s, validation mAP@0.5 0.854, mAP@0.5:0.95 0.602, and a clear per-class
weakness on `scratch`. We also saw why a thresholded operating point (conf 0.25:
P 0.655, R 1.000) differs from the summary row.

**Before Session 2:**

- **Run Demo 1 and Exercise 1** (~20 min): convert the synthetic Label Studio JSON
  to YOLO labels, validate, and answer the coordinate/splitting questions.
- **If you have a GPU or Colab, run Demo 2** (~1 min training): inspect
  `results.csv`, the confusion matrix, and the training curves.
- **Read** the Label Studio export guide, Ultralytics dataset and val pages, and the
  TPU-MLIR CV18xx appendix in `references.md`.
- Confirm your environment: `python -m pip install -r requirements.txt`, and check
  that `YOLO_AUTOINSTALL=False` is set in notebooks before importing Ultralytics.

**Next — Session 2 deployment sprint:** export the detector to static ONNX (opset
17, batch 1, 320), audit shapes/ops/FLOPs, prepare TPU-MLIR calibration and an INT8
CV181x `.cvimodel`, confront what the lab found about YOLO postprocessing on
CV181x, tune resolution and thresholds, and plan the camera → NPU app and benchmark
on the LicheeRV Nano.
