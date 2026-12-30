# Week 11 · Session 1 — Video recording script

## From images to a detector

| Field | Value |
|---|---|
| **Module** | Week 11 — Custom Edge Vision App: Data → YOLO → NPU (From Scratch to Edge AI) |
| **Session** | 1 of 2 — Problem framing, Label Studio, dataset, fine-tuning, metrics |
| **Target runtime** | 105 minutes (fits a 90–120 minute slot) |
| **Slide count** | 27 slides (1–27, deck order) |
| **Slide deck source** | `modules/week-11-custom-edge-vision-yolo/slides/session-1.md` (Marp Markdown; theme `slides/theme.css`) |
| **Exported deck** | `modules/week-11-custom-edge-vision-yolo/slides/export/session-1.html` · `session-1.pptx` |
| **Recording assets** | Slides above; `../../../shared/diagrams/deployment-pipeline.svg`; `demos/artifacts/dataset_preview.png`; `demos/artifacts/training_curves.png`; `demos/artifacts/confusion_matrix.png`; canonical numbers in `demos/artifacts/metrics.json`; Demo 1 notebook (optional screen insert) |
| **Presenter** | Lead instructor, on camera (picture-in-picture) with 1080p slide screen-capture |
| **Format** | Recorded lesson: presenter + slide narration + live annotation + pause-and-attempt activities; no live training; 10-minute break at 0:45 |

**Takeaway sentence (read twice at the open and twice at the close):** “A custom edge detector is built in three honest steps — data you can trust, metrics you can interpret, and a deployment budget you can defend.”

**Production notes**

- Screen-capture at 1080p (1920 × 1080, 30 fps); slide full-frame with presenter picture-in-picture; cursor highlighting on.
- Caption-friendly delivery: short sentences, steady pace, numbers read in groups (“forty-one point eight seven five percent”), explicit units (“pixels”, “percentage points”, “seconds”, “megabytes”).
- Define acronyms on first spoken use: YOLO, NPU, TOPS, INT8, ONNX, mAP, IoU, NMS, TP, FP, FN, LPIPS is not used; YAML, JSON, XML, API.
- Do not read slides verbatim; paraphrase tables and explain why. Point at numbers as you say them.
- Canonical numbers only, matching `demos/artifacts/metrics.json`: 80 images, 56/12/12 splits, 120 objects (60/60), 83/19/18 per split; first box `41.875% / 0.3125% / 10.0% / 29.0625%` → `(134, 1, 32, 93)` → `1 0.468750 0.148438 0.100000 0.290625`; 15 epochs, 320 px, batch 16, seed 42, 14.0 s; 2,624,080 → 2,605,126 parameters; val P 0.8479, R 0.9462, mAP@0.5 0.8544, mAP@0.5:0.95 0.6022; test P 0.9008, R 1.0000, mAP@0.5 0.9589, mAP@0.5:0.95 0.7777; dent AP50-95 0.8362, scratch 0.3683; operating point TP 19, FP 10, FN 0, P 0.6552, R 1.0000, F1 0.7917; 1/19 = 5.3 pp.
- `[PAUSE]` cues are silent holds; keep the slide or a timer card up. The scripted `[SAY]` narration is 2,830 words (about 20 minutes of continuous speech at 140 wpm); the remaining time is for annotation, student work in Checkpoints 1 and 2, answer discussion, the 10-minute break, and transitions — do not pad narration to fill time.
- Label Studio is documented, not run; never imply the UI was used for the shipped sample. All numbers verified on the reference laptop; latency claims absent from this session.

---

## Run of show

| Timestamp range | Slide number(s) | Segment title | Mode |
|---|---|---|---|
| 0:00–0:07 | 1–4 | Welcome, roadmap, takeaway, three honest steps | presenter camera + slide narration |
| 0:07–0:20 | 5–7 | Detection vs classification, classes, edge constraints | slide narration + question |
| 0:20–0:40 | 8–14 | Dataset, Label Studio, JSON export, conversion, splits | slide narration + live arithmetic |
| 0:40–0:45 | 15–16 | Checkpoint 1 and answers | student activity + answer discussion |
| 0:45–0:55 | 17 | Break | break |
| 0:55–1:04 | 18–19 | Fine-tuning `yolo11n` and what the run writes | slide narration |
| 1:04–1:20 | 20–23 | Validation, metrics, reference results, confusion matrix, pitfalls | slide narration + question |
| 1:20–1:29 | 24–25 | Checkpoint 2 and answers | student activity + answer discussion |
| 1:29–1:36 | 26 | Common misconceptions | slide narration + discussion |
| 1:36–1:45 | 27 | Takeaways, homework, preview | presenter camera + slide narration |

**Timing notes.** Timestamps match the deck's speaker notes: welcome 0:00–0:07; framing 0:07–0:20; data and labeling 0:20–0:40; Checkpoint 1 0:40–0:45; break 0:45–0:55; fine-tuning and outputs 0:55–1:04; metrics/results 1:04–1:20; Checkpoint 2 1:20–1:29; misconceptions 1:29–1:36; wrap-up 1:36–1:45. Activity blocks combine independent work, pair discussion, and timed pauses; the `[SAY]` lines total 2,830 words, so the remaining segment time is for `[DO]`, silent pauses, student work, and the break.

---

## Detailed script

**[0:00–0:01:30] Slide 1 — From images to a detector**

[ON SCREEN] Title slide, session line, YOLO expansion, takeaway box.

[SAY] Welcome to Week 11. Last week you ran a model someone else trained on the LicheeRV Nano. Today we build the model ourselves, starting from raw images. Here is our compass for both sessions: “A custom edge detector is built in three honest steps — data you can trust, metrics you can interpret, and a deployment budget you can defend.” Let me say it again. “A custom edge detector is built in three honest steps — data you can trust, metrics you can interpret, and a deployment budget you can defend.” Today ends with a fine-tuned YOLO detector — YOLO stands for You Only Look Once — and metrics you can explain. Session 2 takes it to the NPU.

[DO] Read the takeaway twice; cut to presenter camera.

[TRANSITION] Let's place Week 11 on the road from a pre-trained model to a custom detector.

**[0:01:30–0:03:30] Slide 2 — Where we are: from a pre-trained model to a custom detector**

[ON SCREEN] Weeks 8–12 table; shared deployment pipeline diagram.

[SAY] Read the table as a roadmap. Week 8 gave us ONNX and calibration discipline. Week 9 compiled an ONNX model with TPU-MLIR into a `.cvimodel`. Week 10 ran that file on the board with a camera. Week 11 inserts the custom stages: first a task definition and a labelled dataset, then a fine-tuned YOLO model, then an ONNX export and an NPU plan. Week 12 is your capstone, and your Week 11 package is its starting point. Everything we build today is upstream of the compiler.

[DO] Point Week 8 → Week 9 → Week 10 → Week 11; circle "Custom detector".

[TRANSITION] Here is what you will be able to do by the end of today.

**[0:03:30–0:05:00] Slide 3 — Session 1 at a glance**

[ON SCREEN] LO1–LO4; agenda with break at 0:45.

[SAY] Four outcomes today. You will frame a custom edge-vision task: detection versus classification, operational class rules, and the SG2002 constraints. You will document a Label Studio image-box workflow and convert percentage rectangles into YOLO normalized centre coordinates. You will build and validate a YOLO dataset with image-level splits and leakage checks. And you will fine-tune a nano YOLO detector and interpret precision, recall, mAP at 0.5, mAP from 0.5 to 0.95, and per-class errors. There are two checkpoints: one at 0:40 on conversion and splits, one at 1:20 on metrics. Break is at 0:45.

[DO] Walk objectives; hold on "Break at 0:45".

[TRANSITION] Before any tool, the three honest steps.

**[0:05:00–0:07:00] Slide 4 — Week 11 takeaway: three honest steps**

[ON SCREEN] Three numbered steps; warning quote.

[SAY] Data you can trust: clear label rules, correct coordinates, image-level splits, no leakage. Metrics you can interpret: precision and recall at a stated threshold, per-class average precision, a confusion matrix, and honesty about small splits. A deployment budget you can defend: resolution, thresholds, FLOPs, latency, memory, calibration. The diagram shows where these sit between Week 8's export and Week 12's capstone. Each step fails independently. A swapped class map, a leaked validation image, or an INT8 compile that passes the compiler check yet detects nothing are all real failures we will see today and in Session 2.

[DO] Point at each step; ask students to keep a three-column note page.

[TRANSITION] Step one starts with what a detector actually outputs.

**[0:07:00–0:11:00] Slide 5 — Detection vs classification**

[ON SCREEN] Comparison table; bullets on detection; one-pass note.

[SAY] A classifier returns one label per image. A detector returns a list: class, confidence, and a box for each object. Ask yourself: do I need to locate, count, or distinguish multiple classes in the same image? If yes, you need detection; if the answer is only "is this crop defective?", a classifier is simpler and cheaper. YOLO predicts boxes and class scores in one forward pass, but it does not return final boxes. It returns thousands of candidates; confidence filtering and non-maximum suppression run outside the network. An empty image yields zero detections.

[PAUSE 20 s] Ask students to name one task that needs detection and one that needs only classification.

[DO] Point at the two output columns; write `class, conf, box` on the board.

[TRANSITION] Detection needs boxes, so the class definition must be precise.

**[0:11:00–0:15:00] Slide 6 — Classes are a design decision**

[ON SCREEN] Label-rule bullets; dent/scratch descriptions; mapping table.

[SAY] A class is an operational rule, not just a word. Two annotators must apply it the same way. In our synthetic set, a dent is a shaded ellipse eighteen to thirty-eight pixels across; a scratch is a bright, bent line fifty-five to one hundred five pixels long. On a real line you would write physical rules, such as "a linear mark at least one millimetre long", and list what is not a defect: dust, glare, harmless flux. If annotators disagree on a class boundary, the labels are noisy and the metrics unstable. Label Studio sorts labels alphabetically by default, so dent is zero and scratch is one. Write the mapping down; a swapped map trains the wrong classes with perfectly healthy losses.

[PAUSE 20 s] Ask students to state one exclusion rule for "scratch".

[DO] Write `dent -> 0, scratch -> 1`; underline "alphabetical default".

[TRANSITION] Class rules are the data side. Now the hardware side.

**[0:15:00–0:20:00] Slide 7 — Edge constraints come first**

[ON SCREEN] SG2002 facts; input, model, postprocess, small-object bullets.

[SAY] The SG2002 has a one TOPS INT8 NPU and 256 mebibytes of memory shared with Linux; the vendor writes "256 MB", and beta revision 70405 is limited to 0.5 TOPS. One TOPS sounds large until you divide by four. Going from 640 to 320 input cuts pixel positions and convolution FLOPs by four. A nano detector has 2.6 million parameters: about 10.5 megabytes as FP32 ONNX, about 2.6 megabytes as INT8 weights. At 320, the raw output has two thousand one hundred candidates for the CPU to filter and suppress. And small objects: the smallest defect in our dataset is nine pixels tall at 320; at 160 it would be four and a half pixels, below the finest stride of eight. Keep that number in mind.

[PAUSE 30 s] Students write one reason 640 is risky on this board.

[REVEAL] 4× compute and activations; small objects shrink; shared memory.

[DO] Point to 1 TOPS, 256 MiB, then 9 px → 4.5 px.

[TRANSITION] After the constraints, meet the dataset.

**[0:20:00–0:23:00] Slide 8 — The dataset we use in class**

[ON SCREEN] Dataset bullets; image of eight training images with boxes.

[SAY] Our synthetic dataset has eighty images, 320 by 320, with one or two rendered defects each, generated with seed 42. Classes are dent zero and scratch one, one hundred twenty objects in total, sixty of each. The split is by image: fifty-six training images with eighty-three objects; twelve validation with nineteen; twelve test with eighteen. The validation split has seven dent and twelve scratch, so it is not perfectly balanced. Boxes range from nine to ninety-five pixels tall. This set is tiny, reproducible, and licence-free, but it is synthetic. It is not a substitute for factory images.

[DO] Point at red dent boxes and blue scratch boxes in the preview.

[TRANSITION] How do those boxes get created? Label Studio.

**[0:23:00–0:26:00] Slide 9 — Label Studio: install, launch, and configure**

[ON SCREEN] Install commands; XML config; Docker alternative; honesty note.

[SAY] Label Studio is open source. From the official docs: create a Python environment, `pip install label-studio`, then run `label-studio`. The web UI opens at `localhost:8080`; port 8080 must be free. Python 3.8 or later, at least 8 gigabytes of RAM, 16 recommended. Docker is an alternative: run the `heartexlabs/label-studio` image with port 8080 and a mounted data folder. The labeling interface is XML: an Image object, a RectangleLabels control, and two Label entries. The control names become `from_name` and `to_name` in the export. Important: Label Studio was not run in the build environment for these materials. The JSON sample we use is synthetic and follows the documented schema. If you install and label yourself, great; do not claim you ran a UI you did not run.

[DO] Walk XML line by line; point at the honesty note.

[TRANSITION] Here is what that export looks like.

**[0:26:00–0:28:00] Slide 10 — What the JSON export contains**

[ON SCREEN] JSON snippet; four bullets on units, corner, dimensions, sorting.

[SAY] A rectangle result has `type: rectanglelabels`, `from_name` and `to_name`, `original_width` and `original_height`, and a `value` object. The critical fact: x, y, width, and height are percentages of the image's overall width and height, from zero to one hundred, and x and y mark the top-left corner. They are not pixels. They are not centred. The original dimensions sit next to the result so a converter can recover exact pixels for each image. That matters if your project mixes image sizes. Rotation is in degrees and is zero for our axis-aligned boxes. Default YOLO export sorts labels alphabetically.

[PAUSE 20 s] Students convert 10% of 320 in their heads.

[DO] Circle 41.875 and 29.0625; write "percent, top-left".

[TRANSITION] Let's do the conversion with real numbers.

**[0:28:00–0:32:00] Slide 11 — Percentage → pixel → YOLO (worked example 1)**

[ON SCREEN] Formula block; first box arithmetic; YOLO row.

[SAY] Work this with me. First box of the sample: x is 41.875 percent, y is 0.3125 percent, width ten percent, height 29.0625 percent, image 320 by 320. Multiply by the image dimensions: x is 41.875 over 100 times 320, which is 134. y is 0.003125 times 320, one. Width is 0.1 times 320, thirty-two. Height is 0.290625 times 320, ninety-three. Now YOLO. Centre x is x plus half width, divided by 100: 41.875 plus 5 is 46.875 over 100, 0.46875. Centre y: 0.3125 plus 14.53125 is 14.84375 over 100, 0.1484375. Width 0.1, height 0.290625. Row: class 1, 0.468750, 0.148438, 0.100000, 0.290625. Check the pixel centre: 0.46875 times 320 is 150, which equals 134 plus 16. 0.1484375 times 320 is 47.5, which equals 1 plus 46.5.

[DO] Do each multiplication on the board; circle the check.

[TRANSITION] The same formulas work on any image size.

**[0:32:00–0:35:00] Slide 12 — Worked example 2 and class mapping**

[ON SCREEN] Second example arithmetic; class mapping table.

[SAY] Image 640 by 480. x ten percent, y twenty percent, width twenty percent, height twenty-five percent. Pixels: x 64, y 96, width 128, height 120. YOLO: centre x is ten plus ten over 100, 0.20. Centre y is twenty plus 12.5 over 100, 0.325. Width 0.20, height 0.25. Notice the normalized row did not need the pixel size; the image dimensions cancelled. Now class mapping. Our names file says zero is dent, one is scratch. That must match the labels, the training config, and the postprocessing on the board. Check one known box before training. A swapped map gives normal losses and wrong predictions.

[PAUSE 20 s] Students compute the pixel centre of example 2: 0.2 × 640 = 128, 0.325 × 480 = 156.

[DO] Verify: 64 + 64 = 128; 96 + 60 = 156.

[TRANSITION] The conversion output feeds the standard YOLO layout.

**[0:35:00–0:37:00] Slide 13 — YOLO layout, `data.yaml`, and the converter**

[ON SCREEN] Folder tree; data.yaml; three bullets.

[SAY] Ultralytics expects parallel image and label folders per split, with matching stems. Each image gets one text file; each line is class, centre x, centre y, width, height. The YAML names the train, validation, and test folders and maps class IDs to names. We omit the `path` key on purpose: Ultralytics then resolves the split folders relative to the YAML file's own folder, so the dataset stays portable. The converter is a pure function: parse the JSON, validate ranges and labels, convert, write files. Demo 1 runs it on all eighty tasks and validates the result.

[DO] Point at the tree, the YAML, and one label row.

[TRANSITION] A valid format is necessary but not sufficient. The split matters just as much.

**[0:37:00–0:40:00] Slide 14 — Splits, duplicates, leakage, and balance**

[ON SCREEN] Six bullets on splitting, dedupe, leakage, balance, resolution, seed.

[SAY] Split by image, or by a physical unit such as board or session, never by box. Splitting boxes leaks one image into train and validation and breaks the one-file-per-image layout. Deduplicate by hash first; near-duplicate frames must not straddle splits. Check that no image stem or hash appears in two splits. Count objects per class per split so a rare class cannot hide in the average. Here is the resolution number: validation has nineteen objects, so one object changes recall by one nineteenth, about 5.3 percentage points. Record the split seed and IDs, and keep test untouched.

[PAUSE 25 s] Ask: "If validation recall is 0.9474, how many objects were found?" Answer: 18 of 19.

[DO] Point to 1/19 ≈ 5.3 pp.

[TRANSITION] Time to check this with Checkpoint 1.

**[0:40:00–0:43:00] Slide 15 — Checkpoint 1 — conversion and splits**

[ON SCREEN] Three questions; three-minute timer note.

[SAY] Three minutes on paper. Question one: an 800 by 600 image, x 25 percent, y 40 percent, width 12.5 percent, height ten percent, label dent. Give the pixel box, the normalized YOLO row, and the pixel centre. Question two: x ninety percent, width fifteen percent. Is it valid, and what should the converter do? Question three: a hundred-image dataset, forty defective and sixty clean, split by bounding box eighty-twenty. Name two problems and the fix. Work alone for two minutes, then compare with a neighbour for one.

[PAUSE 2:30] Timer card visible; circulate and watch for percent-vs-pixel errors.

[DO] Do not reveal answers; note common errors to address.

[TRANSITION] Let's check the answers.

**[0:43:00–0:45:00] Slide 16 — Checkpoint 1 — answers**

[ON SCREEN] Answers for all three questions.

[SAY] Question one. Pixels: x is 0.25 times 800, 200; y is 0.4 times 600, 240; width 0.125 times 800, 100; height 0.1 times 600, 60. Normalized: centre x is 25 plus 6.25 over 100, 0.3125; centre y is 40 plus 5 over 100, 0.45; width 0.125; height 0.1. Row zero, 0.3125, 0.45, 0.125, 0.1. Pixel centre: 0.3125 times 800 is 250; 0.45 times 600 is 270, which matches 200 plus 50 and 240 plus 30. Question two: ninety plus fifteen is one hundred five percent, past the edge. Reject it and report the task; clamping silently hides bad annotations. Question three: box-level splitting leaks the same image into both sides and breaks the label format. Deduplicate, split by image, stratify, and check disjointness.

[DO] Walk each part; highlight "reject, don't clamp".

[TRANSITION] We take ten minutes; when we return, the training run.

**[0:45:00–0:55:00] Slide 17 — Break — 10 minutes**

[BREAK — 10 minutes]

[ON SCREEN] Break slide with return time 0:55.

[DO] Keep break timer visible; do not play narration.

**[0:55:00–1:00:00] Slide 18 — Fine-tune `yolo11n`**

[ON SCREEN] YOLO11n facts; training code; hyperparameter bullets.

[SAY] `yolo11n` is the smallest YOLO11 detector: two point six million parameters, six point five billion FLOPs at 640, and 39.5 COCO mAP from 0.5 to 0.95. Pretrained COCO weights already know edges, textures, and shapes, so fifty-six training images are enough to learn two rendered classes. We train for fifteen epochs at 320, batch sixteen, seed forty-two, workers zero, on the GPU. Five epochs was clearly under-trained in early testing, with recall around 0.35. Seed forty-two keeps data order and augmentation repeatable. Workers zero avoids multiprocessing issues in notebooks. The GPU is optional; CPU works but takes minutes.

[PAUSE 20 s] Ask why we do not train from random weights on fifty-six images.

[DO] Point at epochs, imgsz, seed; mention CPU fallback.

[TRANSITION] Here is what the run writes to disk.

**[1:00:00–1:04:00] Slide 19 — What the training run writes**

[ON SCREEN] Output files; timing; training curves image.

[SAY] The run folder has best weights chosen by validation fitness, last weights, the argument file, and a results CSV with one row per epoch: losses, precision, recall, and both mAP values. It also writes curves, a confusion matrix, and batch images. On the reference laptop, training fifteen epochs took 14.0 seconds; the notebook took 26.5 seconds including validation, export, and benchmark. Look at the curves: losses fall, metrics rise after epoch ten as the new head adapts, and there is a dip around epoch nine. With nineteen validation objects, one bad epoch can swing the curve. `best.pt` is chosen on validation, never on test.

[DO] Point at the dip and the rise; explain best.pt selection.

[TRANSITION] What exactly do those validation numbers mean?

**[1:04:00–1:08:00] Slide 20 — Validation and what the metrics mean**

[ON SCREEN] Metric definitions; confidence conventions bullet.

[SAY] Intersection over union is intersection area divided by union area. A detection matches a ground-truth box if the class is the same and IoU is at least the threshold. Precision is true positives over true plus false positives: of the boxes reported, how many are right. Recall is true positives over true plus false negatives: of the real objects, how many were found. mAP at 0.5 is the mean over classes of average precision when matching at IoU 0.5. mAP from 0.5 to 0.95 averages over ten IoU thresholds, so it rewards tight boxes as well as correct classes. One subtlety: Ultralytics summary precision and recall are reported at the F1-optimal confidence, while mAP and its confusion matrix use the confidence passed to validation, default 0.001. That is why a summary precision of 0.848 differs from our operating-point 0.655 at confidence 0.25.

[PAUSE 25 s] Students write definitions of precision and recall without looking.

[DO] Write the three formulas; underline "threshold".

[TRANSITION] Put the definitions to work on the reference run.

**[1:08:00–1:12:00] Slide 21 — Reference results**

[ON SCREEN] Val/test table; per-class validation table; check arithmetic.

[SAY] Reference run: validation precision 0.8479, recall 0.9462, mAP at 0.5 0.8544, mAP 0.5 to 0.95 0.6022. Test: precision 0.9008, recall 1.0000, mAP at 0.5 0.9589, mAP 0.5 to 0.95 0.7777. Per class on validation: dent precision 0.968, recall 1.0, AP at 0.5 1.0, AP 0.5 to 0.95 0.8362. Scratch: precision 0.7278, recall 0.8924, AP at 0.5 0.7088, AP 0.5 to 0.95 0.3683. Check the means: one plus 0.7088 over two is 0.8544; 0.8362 plus 0.3683 over two is 0.60225, reported 0.6022. Which number tells you the model is weak? Scratch AP 0.5 to 0.95, 0.368: scratches are found but localized loosely. Test looks better than validation; twelve-image splits are noisy, not a promotion.

[DO] Point at scratch row; compute the means.

[TRANSITION] Metrics summarize curves. A confusion matrix shows the errors at a threshold.

**[1:12:00–1:16:00] Slide 22 — Operating point and confusion matrix (conf 0.25, NMS IoU 0.5)**

[ON SCREEN] Operating-point arithmetic; confusion matrix figure.

[SAY] At confidence 0.25 and NMS IoU 0.5 we get nineteen true positives, ten false positives, zero false negatives, twenty-nine detections. Precision is nineteen over twenty-nine, 0.6552. Recall is nineteen over nineteen, 1.0. F1 is two times 0.6552 times 1 divided by 1.6552, 0.7917. All ten false positives are duplicate scratch boxes; dent is clean, seven for seven. The matrix rows are truth, columns are prediction. The background column counts false positives with no ground truth; the background row counts missed objects. This matrix has ten in the background column and zero in the background row. Notice the trade-off sitting right there: duplicate scratch boxes. Raise confidence or tighten NMS and those disappear, but recall may drop. That is Session 2's first experiment.

[DO] Point to the ten background-column cells; preview threshold sweep.

[TRANSITION] Before we finish, what can go wrong with data this small?

**[1:16:00–1:20:00] Slide 23 — Small-data pitfalls**

[ON SCREEN] Six pitfalls.

[SAY] Split noise: nineteen validation and eighteen test objects mean one object is 5.3 and 5.6 percentage points. Pretrained shortcut: COCO weights help convergence, not real-world generalization. Domain gap: synthetic brushed metal is not factory lighting, blur, or glare. Overfitting: fifty-six training images; watch validation curves and stop early. Class mapping: swapped IDs produce normal losses and wrong labels. Test hygiene: choose epochs and thresholds on validation and report test once. Each of these can be caught by a check; none is caught by hoping.

[PAUSE 20 s] Ask students to pick the risk most likely in their own project.

[DO] Point at the 5.3 and 5.6 pp numbers.

[TRANSITION] Checkpoint 2 tests the metric arithmetic and interpretation.

**[1:20:00–1:25:00] Slide 24 — Checkpoint 2 — metrics and trade-offs**

[ON SCREEN] Three questions; five-minute timer.

[SAY] Five minutes. Question one: on twenty objects, true positives twelve, false positives eight, false negatives eight at confidence 0.5. Compute precision, recall, F1. Lowering confidence adds four true positives and six false positives; recompute and describe the direction. Question two: per-class AP at 0.5 is 0.86 for dent and 0.52 for scratch. Compute mAP at 0.5. If AP from 0.5 to 0.95 is 0.70 and 0.22, compute mAP from 0.5 to 0.95 and explain the gap. Question three: why can validation and test differ by 0.10 on twelve-image splits, and what would you do about it? Show formulas and one sentence of interpretation each.

[PAUSE 4:00] Timer visible; circulate; remind about denominators.

[DO] Note common errors: mixing GT count with prediction count.

[TRANSITION] Let's work through the answers.

**[1:25:00–1:29:00] Slide 25 — Checkpoint 2 — answers**

[ON SCREEN] Answers for all three.

[SAY] One. Precision twelve over twenty is 0.60; recall twelve over twenty is 0.60; F1 0.60. With four more true positives and six more false positives: true positives sixteen, false positives fourteen, false negatives four. Precision sixteen over thirty is 0.533, down. Recall sixteen over twenty is 0.80, up. F1 is 0.640, up slightly. Two. mAP at 0.5 is 0.86 plus 0.52 over two, 0.69. mAP 0.5 to 0.95 is 0.70 plus 0.22 over two, 0.46. The gap means boxes are localized loosely, especially scratch at 0.22; mAP at 0.5 hides it. Three. With nineteen or eighteen objects, one detection moves recall about five points, and the splits contain different images. Collect more data, cross-validate or use a larger held-out set, report uncertainty, and never tune on test.

[DO] Walk each computation; highlight F1 up while precision down.

[TRANSITION] Let's clear up the myths that cause these mistakes.

**[1:29:00–1:36:00] Slide 26 — Common misconceptions**

[ON SCREEN] Six-row myth/reality table.

[SAY] Label Studio stores percentages, not pixels, with a top-left corner; YOLO needs normalized centre coordinates. Falling loss does not prove the class map is right; swapped classes train fine. High mAP at 0.5 does not mean ready to ship; deployment needs per-class precision and recall at stated thresholds and mAP from 0.5 to 0.95. A random image split is not fine when multiple frames show the same scene; split by image or physical unit and deduplicate. Eighty synthetic images do not predict factory accuracy; pretraining helps convergence, not domain shift. And never pick the threshold on test. Ask students to restate each in their own words before revealing the reality.

[PAUSE 20 s] after each myth; prompt a student to restate it.

[DO] Reveal one row at a time if recording allows; otherwise point and discuss.

[TRANSITION] Let's close with the takeaway and homework.

**[1:36:00–1:45:00] Slide 27 — Key takeaways, homework, and next session**

[ON SCREEN] Four takeaway bullets; homework; next session preview; takeaway box.

[SAY] Data: operational class rules, percentage to normalized centre, image-level splits, and validation checks. Train: pretrained yolo11n, fifteen epochs, 320 pixels, seed forty-two, validation mAP at 0.5 0.854 and from 0.5 to 0.95 0.602 in fourteen seconds. Read: precision and recall at a stated threshold, per-class AP, the confusion matrix, and small-split noise. Homework: run Demo 1 and Exercise 1; if you have a GPU, run Demo 2; read the Label Studio export guide, Ultralytics dataset and validation pages, and the TPU-MLIR CV18xx appendix. Next session: static ONNX export and audit, TPU-MLIR calibration and INT8 compilation, resolution and threshold trade-offs, and the board application and benchmark plan. Here is the takeaway again: “A custom edge detector is built in three honest steps — data you can trust, metrics you can interpret, and a deployment budget you can defend.”

[DO] Read the takeaway twice; cut to presenter camera; hold end card.

[TRANSITION] See you in Session 2.
