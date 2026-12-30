# Week 11 — Custom Edge Vision App: Data → YOLO → NPU

**Course:** From Scratch to Edge AI (12 weeks)
**Week:** 11 of 12 · **Sessions:** 2 × 105 min (fits 90–120 min slots)
**Audience:** Learners who completed Week 10 (CNNs, PyTorch, ONNX/quantization, TPU-MLIR, LicheeRV Nano inference)
**Language:** English

---

## What this week is about

Week 10 ran a pre-trained `.cvimodel` on the LicheeRV Nano. This week students build
the detector themselves: frame a two-class detection problem, label images with Label
Studio (or use a documented synthetic export), convert percentage rectangles to a
validated YOLO dataset, fine-tune a nano YOLO model, and read its metrics honestly.
Session 2 turns the model into a deployment plan: static ONNX export and audit,
TPU-MLIR CV181x calibration and INT8 compilation, the YOLO postprocessing reality on
CV181x, resolution and threshold trade-offs, and a camera → NPU application and
benchmark protocol for the Week 12 capstone.

> **Takeaway:** A custom edge detector is built in three honest steps — data you can
> trust, metrics you can interpret, and a deployment budget you can defend.

## Learning objectives

By the end of this module, students can:

1. **LO1** — Frame a custom edge-vision problem: choose detection vs classification,
   define operational classes and label rules, and state edge constraints.
2. **LO2** — Set up a Label Studio image-box project from official docs, export JSON,
   and convert percentage `rectanglelabels` to YOLO normalized `xywh` with a documented
   class-index mapping.
3. **LO3** — Build and validate a YOLO dataset: split by image, check class balance,
   duplicates, and leakage, write `data.yaml`, and explain small-data pitfalls.
4. **LO4** — Fine-tune a nano Ultralytics YOLO detector and interpret precision,
   recall, mAP@0.5, mAP@0.5:0.95, per-class errors, and the confusion matrix.
5. **LO5** — Export a trained detector to static batch-1 ONNX (opset 17, simplify) and
   audit its inputs, outputs, operators, size, and FLOPs; verify PyTorch ↔ ONNX
   equivalence.
6. **LO6** — Explain TPU-MLIR CV181x/SG2002 preparation: deployment-domain calibration,
   INT8 `.cvimodel` compilation, `--processor cv181x`, YOLO postprocess handling, and
   validating decoded predictions against the host.
7. **LO7** — Quantify resolution (640 → 320) and threshold (confidence, NMS IoU)
   trade-offs with precision/recall and a 1 TOPS latency/memory budget, and recommend
   an operating point.
8. **LO8** — Plan and report a board deployment (camera → NPU → postprocess → display)
   with an accuracy/latency/FPS/memory/thermal benchmark and a Week 12 handoff.

## Session map

| Session | Focus | Key activities |
|---|---|---|
| **Session 1** | Custom edge vision: data → YOLO | Detection vs classification; operational classes; SG2002 constraints; Label Studio install/config/export per docs; percentage→pixel→YOLO conversion; splits/duplicates/leakage; fine-tune `yolo11n`; precision/recall/mAP/confusion matrix; Checkpoints 1–2 |
| **Session 2** | Deployment sprint: ONNX → TPU-MLIR → NPU plan | Static ONNX export and audit; PyTorch↔ONNX equivalence; CV181x TPU-MLIR calibration and INT8 findings (score collapse, raw heads, BF16, `--add_postprocess yolov11` limitation); 640→320 scaling; confidence/NMS sweep; 1 TOPS latency/memory budget; board app outline, benchmark protocol, capstone handoff; Checkpoints 1–2 |

## Verified reference results

Everything below was executed on the reference laptop (Python 3.12.3, ultralytics
8.4.265, PyTorch 2.13.0+cu130, RTX 5070 Ti Laptop GPU, ONNX 1.17.0, ONNX Runtime
1.20.1) on the **synthetic** `metal_defects` dataset: 80 images, 320 × 320, classes
`dent=0`, `scratch=1`, split 56/12/12 images (83/19/18 objects). Label Studio was
**not** run; the shipped JSON export is a labelled synthetic sample. The host TPU-MLIR
toolchain (v1.28.1-20260429 in `sophgo/tpuc_dev:v3.4`, `--processor cv181x`) and CV181x
simulator were run; **no LicheeRV Nano hardware was used**.

| Model / artifact | Key verified numbers |
|---|---|
| YOLO11n fine-tune (15 epochs, 320 px, batch 16, seed 42) | 14.0 s train (26.5 s notebook); 2,624,080 → 2,605,126 parameters; val P 0.8479, R 0.9462, mAP@0.5 0.8544, mAP@0.5:0.95 0.6022; test P 0.9008, R 1.0000, mAP@0.5 0.9589, mAP@0.5:0.95 0.7777 |
| Per-class val | `dent` AP50-95 0.8362; `scratch` AP50-95 0.3683 (weaker, loose boxes) |
| Operating point conf 0.25, NMS IoU 0.5 | TP 19, FP 10, FN 0; P 0.6552, R 1.0000, F1 0.7917; all 10 FP are duplicate scratch boxes |
| ONNX 320 (opset 17, simplify, static batch 1) | ≈10.50 MB (10,500,507 B at the reference checkout; exact bytes vary by a few dozen with the checkout path embedded in ONNX metadata); 320 nodes; `images [1,3,320,320]` → `output0 [1,6,2100]`; 1.5979 GFLOPs; PyTorch↔ONNX max diff 1.2512 × 10⁻³ px / 2.0862 × 10⁻⁶ scores |
| 640 temporary export | ≈10.58 MB (10,576,162 B at the reference checkout); `[1,6,8400]`; 6.4377 GFLOPs (4.029× 320); host ORT one run: 25.079 ms median vs 6.717 ms at 320 (3.734×; ≈3.4–3.7× across reruns) |
| Threshold sweep (val, IoU 0.5) | conf 0.25 → 0.75: P 0.655 → 0.941, R 1.000 → 0.842; best F1 0.889 at 0.75; recommended start conf 0.60, IoU 0.5 (P 0.818, R 0.947) |
| TPU-MLIR CV181x (host + simulator) | Plain `output0` INT8 2,905,168 B → class scores 0 → 0 detections; raw-head INT8 2,904,320 B (ION 4.74 MB) → conf 0.25 P 0.594 / R 1.000 vs host 0.655 / 1.000; conf 0.60 P 0.737 / R 0.737 vs host 0.818 / 0.947; BF16 5,801,384 B preserves detections; `--add_postprocess yolov11` aborts on CV181x runtime |

Full tables, plots, and machine-readable records are in `demos/README.md`,
`demos/artifacts/`, and `demos/board/`. Board latency, FPS, memory, and thermal
numbers are **not measured**; that is a Week 12 / board-lab task.

## Module contents

| Path | What it is |
|---|---|
| `instructor-guide.md` | Minute-by-minute plans with slide numbers, teaching notes, worked examples, troubleshooting, assessment, Week 12 bridge |
| `lessons/session-1.md`, `lessons/session-2.md` | Complete written lessons with worked arithmetic, code, checkpoints, and misconceptions |
| `scripts/video-session-1.md`, `scripts/video-session-2.md` | Word-for-word recording scripts with timestamps, on-screen cues, and narration word totals |
| `slides/session-1.md`, `slides/session-2.md` | Marp decks (27 and 26 slides); shared theme `theme.css`; original pipeline SVG in `slides/assets/` |
| `slides/export/` | Verified HTML and PPTX exports (Marp CLI 4.2.3) |
| `demos/` | Synthetic dataset generator, 3 executed demo notebooks, support helpers, artifacts, and `board/` deployment notes/scripts/compiled cvimodel |
| `exercises/` | 3 student notebooks (TODOs, zero outputs), 3 fully executed solutions, README with self-checks |
| `examples/real-world-case-study.md` | Original illustrative PCB-inspection case study with discussion and sources |
| `quiz/quiz.md`, `quiz/answer-key.md` | 30-point quiz and annotated key with verified arithmetic and LO map |
| `assignment/assignment.md`, `assignment/rubric.md` | Custom Edge Vision Mini-Project Package (20 points) and rubric |
| `references.md` | 32 annotated, URL-verified sources (accessed 2026-12-30) |

## Setup

```bash
cd modules/week-11-custom-edge-vision-yolo
python -m pip install -r requirements.txt
jupyter lab demos/week11_demo_1_labelstudio_to_yolo.ipynb
```

Tested stack: Python 3.12.3, ultralytics 8.4.265, torch 2.13.0+cu130, torchvision
0.28.0, onnx 1.17.0, onnxruntime 1.20.1 (CPUExecutionProvider), numpy 1.26.4,
opencv-python 4.11.0, matplotlib 3.10.9, Pillow 10.2.0. No GPU is required for
Demos 1 and 3 or the exercises' export/audit; Demo 2 and Exercise 2 train faster with
CUDA and fall back to CPU. First training/export run downloads `yolo11n.pt` (~5.6 MB).
The notebooks set `YOLO_AUTOINSTALL=False` before importing Ultralytics; install
`onnxruntime` explicitly rather than letting Ultralytics auto-install `onnxruntime-gpu`.

Label Studio is **not installed** by `requirements.txt` and is not needed to run the
demos. Install/launch it per the official docs (Lesson 1 §3.2) if you want to label
your own images; the shipped `labelstudio_export_sample.json` is synthetic.

The dataset (`demos/data/metal_defects/`, ~3.9 MB) and demo artifacts are shipped.
Model weights (`weights/yolo11n.pt`, `runs/best.pt`, ONNX) are not shipped; they are
reproduced by Demo 2. `demos/board/artifacts/yolo11n_raw_cv181x_int8.cvimodel`
(2.9 MB) is shipped as evidence of the verified host-toolchain run.

## Assessment

- **Exercises 1–3** (formative): Label Studio JSON → YOLO conversion; training,
  validation, and confusion-matrix arithmetic; ONNX audit and resolution/threshold
  trade-offs. Solutions provided and executed.
- **Quiz** (30 points, 30 min, individual, closed-book): 10 MCQ (1), 5 short answer
  (2), 2 applied calculations (5 each). Answer key includes LO map and marking guide.
- **Assignment** (20 points): Custom Edge Vision Mini-Project Package — task
  definition and dataset card, Label Studio workflow and converted YOLO dataset,
  trained nano YOLO with validation metrics, ONNX export/audit, TPU-MLIR/LicheeRV Nano
  deployment and trade-off plan, 400–600 word report with “Tools used” disclosure
  and self-check.

## Status

Independently reviewed and **approved with minor revisions** (2026-12-30; see `new_course/review/week-11-quality-review.md`); all findings and residual editorial items are closed. Published in the course repository and on the course portal: https://nainglinwai1.github.io/from_scratch_to_edge_ai/
