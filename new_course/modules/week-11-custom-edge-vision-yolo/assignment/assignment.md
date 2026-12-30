# Week 11 Assignment — Custom Edge Vision Mini-Project Package

**Course:** From Scratch to Edge AI (12 weeks)
**Week:** 11 of 12
**Points:** 20
**Work mode:** Individual
**Estimated time:** 3–4 hours
**Due:** Before Week 12, Session 1 (capstone studio)
**Submission:** One zip containing the `project/` folder

---

## 1. Purpose

This assignment is the bridge between the Week 11 workflow and your Week 12
capstone. You will produce a small, reproducible **Custom Edge Vision Mini-Project
Package** for a 2-class detection task: a task definition and dataset card, a
documented Label Studio annotation workflow, a validated YOLO dataset, a fine-tuned
nano YOLO detector with honest validation metrics, an audited ONNX export, and a
TPU-MLIR/LicheeRV Nano deployment and trade-off plan.

The package does not need a working on-board demo to earn full marks — the required
deployment plan must be specific and grounded in verified commands. If you have
board access, running the compiled `.cvimodel` and adding measured board results is
strong evidence for Criterion 4, but board latency is not required for the 20 points.

You may use the shipped synthetic `metal_defects` dataset (recommended for
reproducibility and time) and **must** disclose whether you used the provided sample
export or ran Label Studio yourself. Do not claim a tool, UI, or board step you did
not actually run.

## 2. Scenario

A small inspection cell wants a camera that flags two defect classes before manual
review. The target board is a LicheeRV Nano (SG2002: 1 TOPS INT8 NPU, 256 MiB memory
shared with Linux — vendor label "256 MB"; beta PCB revision 70405 is limited to
0.5 TOPS). The deployment path is:

```text
Label Studio (RectangleLabels) -> JSON export -> YOLO dataset
  -> yolo11n fine-tune -> validation metrics
  -> static ONNX -> TPU-MLIR calibration -> INT8 .cvimodel -> cviruntime app
```

Your mini-project may use the provided synthetic `dent`/`scratch` metal-defect data
or a small 2-class dataset of your own (≥ 60 images, both classes represented in
every split). It must define the classes operationally (what counts as each defect)
and state the edge constraints (input resolution, latency/FPS target, memory).

## 3. Learning objectives assessed

| LO | How this assignment assesses it |
|---|---|
| **LO1** | `task_definition.md` chooses detection over classification, defines two classes with label rules, and states edge constraints. |
| **LO2** | Annotation workflow documents Label Studio install/launch/config/export per official docs; `convert_to_yolo.py` converts percentage rectangles to normalized YOLO labels with a documented class map. |
| **LO3** | Dataset uses image-level splits, passes range/class/pairing/duplicate/leakage checks, and includes `data.yaml` plus a validation report. |
| **LO4** | Fine-tuned `yolo11n` reports val/test P, R, mAP@0.5, mAP@0.5:0.95, per-class metrics, a confusion matrix at stated thresholds, and error analysis. |
| **LO5** | Static batch-1 ONNX export (opset 17, simplify) with an audit of shapes, ops, size, FLOPs, and PyTorch ↔ ONNX equivalence. |
| **LO6** | Deployment plan gives the CV181x TPU-MLIR commands, calibration design, `.cvimodel` output, YOLO postprocess handling (including the `--add_postprocess yolov11` caveat), and prediction validation. |
| **LO7** | Trade-off analysis quantifies 320 vs 640 resolution, confidence/NMS sweeps, and a 1 TOPS latency/memory budget, and recommends an operating point. |
| **LO8** | Report and plan cover board app outline, benchmark protocol (accuracy delta, median/p95, FPS, memory/thermal), and Week 12 handoff. |

## 4. What you will submit

Create this folder (names matter; the grader opens the files):

```text
project/
├── task_definition.md              # problem, classes + label rules, edge constraints
├── dataset_card.md                 # sources, counts, splits, class balance, limitations
├── annotation/
│   ├── label_studio_config.xml     # Image + RectangleLabels config
│   ├── labelstudio_export.json     # real or clearly-labelled synthetic export
│   ├── labelstudio_notes.md        # install/launch/labeling/export steps + sources
│   └── convert_to_yolo.py          # reproducible converter (or .ipynb)
├── dataset/
│   ├── images/{train,val,test}/...
│   ├── labels/{train,val,test}/...
│   ├── data.yaml
│   ├── split_indices.json          # seed, image ids per split
│   └── validation_report.json      # counts, range/class/pairing/duplicate/leakage checks
├── training/
│   ├── train.py or train.ipynb     # runs top to bottom (executed outputs kept)
│   ├── metrics.json                # training config + val/test + per-class + op point
│   ├── results.csv
│   ├── confusion_matrix.png
│   └── val_predictions.png
├── onnx/
│   ├── model.onnx                  # static batch 1, opset 17 (or documented export script + path)
│   ├── onnx_audit.json             # shapes, ops, nodes, bytes, FLOPs
│   └── equivalence.json            # PyTorch vs ONNX max abs diff + decoded agreement
├── deployment/
│   ├── tpu_mlir_plan.md            # commands, calibration plan, postprocess handling, risks
│   ├── board_app_outline.md        # camera -> NPU -> postprocess -> display + benchmark protocol
│   └── tradeoff_analysis.json      # resolution, threshold sweep, 1 TOPS budget, recommendation
└── report.md                       # 400-600 words + Tools used + self-check
```

If `model.onnx` or a checkpoint is too large to include in your submission, include
the executed export/training script and document the exact command; `onnx_audit.json`
must still contain the measured values from your run.

### Required content by file

| File | Required content |
|---|---|
| `task_definition.md` | Problem statement; why detection (not classification); two classes with operational label rules and 1–2 example sizes; edge constraints (input size, target FPS/latency, board memory); success criteria (e.g. per-class recall and precision targets). |
| `dataset_card.md` | Data source (synthetic generator or collected images, with licence if external); image count; objects per class; split sizes; class balance; image size; known biases/limitations (lighting, backgrounds, class imbalance); split method (by image/unit, seed). |
| `annotation/` | Label Studio install/launch commands and page URL from official docs; project/interface description; XML config; JSON export (raw or clearly labelled synthetic sample); converter producing YOLO lines; note on class-ID mapping (alphabetical default or explicit `category`). If you did not run Label Studio, say so in `labelstudio_notes.md` and in the report. |
| `dataset/` | YOLO layout with paired image/label folders and `data.yaml` (`names` mapping matches converter); 3 splits (train/val/test); `validation_report.json` with per-split objects, per-class counts, range checks, duplicate hashes, and split leakage result. |
| `training/` | `yolo11n` fine-tuned with documented `epochs`, `imgsz`, `batch`, `seed`, `device`; `metrics.json` with val and test P/R/mAP@0.5/mAP@0.5:0.95, per-class metrics, and an operating point (`conf`, `iou`, TP/FP/FN, P/R/F1, confusion matrix); curves/confusion matrix/prediction preview. |
| `onnx/` | Static ONNX export (`format="onnx"`, opset 17, `simplify=True`, `dynamic=False`, `batch=1`, fixed `imgsz`); audit with input/output names and shapes, node/op counts, bytes, FLOPs; equivalence to PyTorch on one input (max abs diff for boxes/scores or decoded boxes match). |
| `deployment/` | Exact CV181x TPU-MLIR commands (`model_transform.py`, `run_calibration.py`, `model_deploy.py --quantize INT8 --processor cv181x --model x.cvimodel`); calibration set design (source, count 100–1,000, preprocessing, never test); how YOLO postprocess is handled (raw heads + CPU decode vs `--add_postprocess yolov11` caveat); board app outline; benchmark protocol (accuracy delta, median/p95, FPS, memory, thermal); trade-off table and recommended `conf`/`iou`/resolution. |
| `report.md` | 400–600 words (excluding tables, headings, code) covering Method, Results, Trade-offs, Risks, Next steps, plus the "Tools used" disclosure and a self-check list. |

## 5. Step-by-step tasks

### Step 1 — Task definition and dataset card (30–40 min)

Write `task_definition.md` and `dataset_card.md`. Define the two classes so another
annotator could apply them: for example, "a scratch is a bright linear mark at least
30 px long; a dent is a shaded circular depression". State what is explicitly *not*
annotated. Report edge constraints numerically (320 or 640 input, target end-to-end
latency or FPS, 256 MiB shared memory).

### Step 2 — Annotation workflow and YOLO conversion (40–60 min)

Create `label_studio_config.xml` with `<Image>` and `<RectangleLabels>` (at least two
`<Label>` entries). Follow the official install/launch docs and record the commands
and URL in `labelstudio_notes.md`, with sources. If you use the provided dataset,
place the provided `labelstudio_export_sample.json` in `annotation/` and label it
**synthetic sample matching Label Studio's JSON schema** — do not claim you ran the
UI. Write `convert_to_yolo.py` implementing:

- percentage → pixel and percentage → normalized YOLO `xywh` conversion;
- label-name → class-ID mapping (document whether alphabetical or explicit);
- range checks (`0 ≤ x,y ≤ 100`, box within image, class known, positive size);
- writing `images/` and `labels/` per split and `data.yaml`.

Run it to create `dataset/` and a `validation_report.json` that checks: five fields
per label line, class IDs in range, normalized coordinates in range, image/label
pairing, SHA-256 duplicate images, and no image stem overlapping splits. Record the
split seed and image IDs in `split_indices.json`.

### Step 3 — Train and validate (40–60 min)

Fine-tune `yolo11n.pt` on your dataset. Use at least 15 epochs at 320 px (more if
your dataset is larger), a fixed seed, and save the run. Build `metrics.json` with:

- training config (base model, epochs, imgsz, batch, seed, device, timing);
- validation and test overall P/R/mAP@0.5/mAP@0.5:0.95, per class;
- an operating point at a stated `conf` and `iou` with TP/FP/FN, P/R/F1, and a 3×3
  confusion matrix (`class 0`, `class 1`, `background`);
- a short error analysis: which class is harder, and whether errors are misses or
  duplicates/localization (mAP@0.5 vs mAP@0.5:0.95 gap).

Do not tune on test. Use validation for checkpoint and threshold decisions; report
test once.

### Step 4 — ONNX export and audit (30–40 min)

Export the trained model with `format="onnx", imgsz=<your size>, opset=17,
simplify=True, dynamic=False, batch=1`. Save `onnx/model.onnx` (or document its
location + export script) and produce:

- `onnx_audit.json`: bytes, opset, IR version, node count, operator counts, input
  and output names/shapes, and FLOPs (Conv+MatMul estimate);
- `equivalence.json`: PyTorch vs ONNX raw output max absolute difference on one
  preprocessed image (report boxes and scores separately), plus whether decoded
  detections agree at a stated `conf`/`iou`;
- the expected output layout for your class count: `[1, 4 + nc, N]`.

### Step 5 — Deployment and trade-off plan (40–60 min)

Write `deployment/tpu_mlir_plan.md` with the exact commands you would run inside
`sophgo/tpuc_dev:v3.4` (TPU-MLIR) for `--processor cv181x`, using `mean 0.0, scale
0.0039216`, `pixel_format rgb`, `keep_aspect_ratio`, `input_shapes
[[1,3,<size>,<size>]]`, calibration folder, `run_calibration.py`, and `model_deploy.py
--quantize INT8 --processor cv181x --calibration_table ... --test_input ...
--test_reference ... --tolerance 0.85,0.45 --model ...cvimodel`. State the
calibration source (deployment-domain training frames, 100–1,000, never test) and
how you will validate decoded predictions vs host. Explain the Week 11 finding on
`--add_postprocess yolov11` (accepted by transform, not usable on CV181x) and your
workaround (raw heads + CPU sigmoid/NMS, or another documented path).

Run or compute the Week 11 trade-off analysis for your model:

- resolution 320 vs 640: pixel ratio, FLOPs ratio (measured or 4× estimate),
  smallest object size in pixels, latency budget at 1 TOPS for 25%/50% utilization;
- confidence sweep over at least four thresholds and one NMS IoU comparison using
  validation predictions, reporting detections, P, R, F1;
- recommendation with justification and risks.

Save numbers in `deployment/tradeoff_analysis.json`. If you have board access, you
may compile and run the `.cvimodel`; add measured board P/R, median/p95 latency,
FPS, memory, and thermal notes (clearly separated from host/simulator numbers).
Board execution is optional.

### Step 6 — App outline, report, and self-check (30–40 min)

`deployment/board_app_outline.md` should sketch camera capture → letterbox 320 →
`cviruntime` inference → CPU postprocess → overlay/alert, name the `CVI_NN_*` calls
you would use, and list the benchmark protocol (warm-up ≥ 20 frames, ≥ 200 timed
frames, median/p95 per stage and end-to-end, FPS, memory, 30-minute thermal run,
accuracy on ≥ 20–30 held-out board frames).

Write `report.md` (400–600 words excluding tables/headings/code) with:

1. **Method** — dataset, annotation workflow, model, export;
2. **Results** — val/test metrics and ONNX audit highlights;
3. **Trade-offs** — resolution, thresholds, INT8/calibration plan;
4. **Risks and threats to validity** — small dataset, synthetic domain, thresholds
   after quantization, host vs board;
5. **Next steps** — what you would do first in Week 12;
6. **Tools used** — list AI assistants, labelling tools, libraries/toolchain versions
   and exactly what each was used for (see §7);
7. **Self-check** — the checklist below with a check for each item.

## 6. Submission and self-check

Submit one zip named `week11_project_<yourname>.zip` containing `project/`. Keep the
folder under ~30 MB; if model files are larger, include scripts and link to a
location approved by your instructor instead, and say so in `report.md`.

Before submitting, confirm:

- [ ] `task_definition.md` defines two classes with rules and numeric edge constraints.
- [ ] `dataset_card.md` states sources, counts, splits, balance, and limitations.
- [ ] Annotation workflow says honestly whether Label Studio was run; the synthetic
      sample (if used) is labelled synthetic; config XML and converter are included.
- [ ] `dataset/` has train/val/test image+label folders, `data.yaml`, and a
      `validation_report.json` passing range, pairing, duplicate, and leakage checks.
- [ ] The split is by image/unit; test was not used for training or threshold tuning.
- [ ] `training/` shows 15+ epochs, val and test metrics, per-class metrics, an
      operating-point confusion matrix, and an error analysis.
- [ ] `onnx/` has a static batch-1 opset-17 export, audit JSON, and equivalence check.
- [ ] `deployment/` has exact cv181x commands, calibration plan, postprocess
      discussion, trade-off numbers, recommendation, and benchmark protocol.
- [ ] `report.md` is 400–600 words, states what was actually run vs planned, and
      includes the "Tools used" disclosure.
- [ ] No absolute paths, secrets, or personal data; no uncredited external images.

## 7. Academic integrity and "Tools used"

- All submitted code, measurements, and prose must be your own. Discussion of
  concepts, code review, and debugging help are allowed; copying another student's
  code, fabricating metrics, or submitting AI-generated work you cannot explain is a
  violation.
- You may use AI assistants as tutors (explaining concepts, reviewing errors,
  generating practice questions) and **must** disclose tool use in the "Tools used"
  section of `report.md`. Example format:

  > **Tools used.** Python 3.12, ultralytics 8.4.265, PyTorch 2.13.0, ONNX 1.17.0,
  > ONNX Runtime 1.20.1, Label Studio 1.x (installed and run locally; or "not used —
  > provided synthetic export"), TPU-MLIR v1.28.1 in Docker (commands planned, not
  > run on hardware), an AI assistant used to explain mAP and review the converter
  > (no code or results copied without verification). I understand and can explain
  > every line of the submitted code.

- External datasets and code must be cited with licence information. The provided
  synthetic dataset is course-generated; you may use it with attribution to the
  course and a note that it is synthetic.
- Instructors may ask you to explain any cell or rerun a measurement live.

## 8. Grading summary

The 20-point rubric is in `assignment/rubric.md`: problem framing & dataset card (4),
Label Studio workflow & dataset integrity (4), training/validation & error analysis
(4), ONNX export/audit & deployment/trade-off plan (4), and report, reproducibility &
integrity (4). There is no single target accuracy; consistent, well-documented,
honest work earns full marks.
