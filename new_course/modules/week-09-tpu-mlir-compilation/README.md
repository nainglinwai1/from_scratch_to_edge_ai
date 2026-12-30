# Week 9 — Compiling for the SG2002 NPU with TPU-MLIR

**Course:** From Scratch to Edge AI (12 weeks)
**Week:** 9 of 12 · **Sessions:** 2 × 105 min (fits 90–120 min slots)
**Audience:** Learners who completed Week 8 (ONNX export, calibration, quantization)
**Language:** English

---

## What this week is about

Week 8 produced an FP32 ONNX model and a calibration set. This week turns them into
something the SG2002 neural processing unit (NPU) can execute: an INT8 (and BF16)
`.cvimodel` compiled with TPU-MLIR for the `cv181x` target. Students learn why a
high-level graph needs a compiler, how the CV18xx pipeline works, how preprocessing
and symmetric INT8 calibration are configured, how to read the `.mlir`, calibration
table, `tensor_info`, and `.cvimodel`, and how to validate the result honestly.
Session 2 is a hands-on lab that compiles TinyCNN end to end and evaluates it on the
TPU-MLIR simulator. Week 10 runs the same `.cvimodel` on the LicheeRV Nano with
`cviruntime`; on-board latency is not measured here.

> **Takeaway:** A `.cvimodel` comes from a pipeline — lower the graph, calibrate on
> representative images, compile for the target, and validate. The compiler's
> choices, not the ONNX file, decide what runs on the NPU.

## Learning objectives

By the end of this module, students can:

1. **LO1** — Explain why a high-level ONNX/PyTorch graph needs a compiler and how
   operators lower and fuse for the NPU (including CPU-fallback and static-shape
   constraints).
2. **LO2** — Describe the TPU-MLIR CV181x pipeline and the roles of `.mlir`, the
   calibration table, `tensor_info.txt`, and `.cvimodel`.
3. **LO3** — Configure `model_transform.py` preprocessing: input shapes, `--mean`,
   `--scale` as a multiplier, `--pixel_format`, and test input/result; convert a
   normalization recipe into equivalent mean/scale values.
4. **LO4** — Explain symmetric INT8 calibration (image folder, ~100–1,000 images,
   preprocessing from the MLIR, KL/auto-tune thresholds) and read a calibration table.
5. **LO5** — Set up the TPU-MLIR toolchain (Docker + venv) and diagnose common setup
   errors.
6. **LO6** — Compile an ONNX model to INT8 (and BF16) `.cvimodel` for `cv181x` with
   `model_deploy.py`, interpret validation gates/tolerances, and diagnose failures.
7. **LO7** — Interpret compiled artifacts and compare sizes and accuracy across ONNX
   FP32, ORT static INT8, INT8 `.cvimodel`, and BF16 `.cvimodel`.
8. **LO8** — Plan the Week 10 on-board validation with the `cviruntime` C API and
   distinguish compiler/simulator results from on-board measurements.

## Session map

| Session | Focus | Key activities |
|---|---|---|
| **Session 1** | Why an NPU needs a compiler | Graph vs NPU; lowering and fusion; the CV181x pipeline; `model_transform` and preprocessing arithmetic; calibration and symmetric INT8; `model_deploy` gates; artifacts, size accounting, BF16; toolchain traps and failure modes; `cviruntime` preview |
| **Session 2** | Lab: compile TinyCNN and validate | Run or validate the four TPU-MLIR commands; inspect `.mlir`, calibration table, `tensor_info`, and both cvimodels; 2,000-image simulator comparison; preprocessing ablation; failure clinic; Week 10 plan; 20-point assignment briefing |

## Verified reference results

`TinyCNN` (105,866 parameters, MNIST 28×28, 10 classes), compiled with **TPU-MLIR
v1.28.1-20260429** inside **`sophgo/tpuc_dev:v3.4`** on 2026-12-30; independently
rebuilt with matching results. All accuracy numbers are **host-side simulator
results**, not on-board measurements.

| Artifact / result | Value |
|---|---:|
| ONNX FP32 (`tinycnn_fp32.onnx`) | 425,503 B |
| `model_transform.py` layer check | 7/7 PASSED (2 EQUAL, 5 CLOSE); NPZ compare PASSED |
| Preprocessing | `mean 33.3285`, `scale 0.012728233`, `gray`; normalized range −0.4242129 .. 2.8214865 |
| Calibration | 120 raw PNGs, 100 sampled; table 796 B; 8 ops; input threshold 2.8214865 |
| INT8 `.cvimodel` | **111,984 B** (3.80× smaller than FP32 ONNX); gates PASSED (cos 0.999923, euc 0.982147) |
| BF16 `.cvimodel` | **217,624 B** (1.94× larger than INT8; 1.96× smaller than FP32 ONNX); gates PASSED (cos 0.999997, euc 0.995985) |
| ORT static INT8 QDQ (Week 8) | 116,881 B (cvimodel is 4,897 B smaller) |
| Raw INT8 weights | 105,866 B (cvimodel adds 6,118 B overhead) |
| Simulator accuracy, 2,000 MNIST test images | FP32 **97.80%** (1,956/2,000); INT8 **97.75%** (1,955/2,000); BF16 **97.75%** (1,955/2,000) |
| Accuracy deltas | INT8 −0.05 pp (extra error index 950); BF16 −0.05 pp (index 1364) |
| Preprocessing ablation, first 200 (INT8) | normalized **99.5%** (199/200) vs raw **94.5%** (189/200); −5.0 pp |
| Verified failure evidence | wrong scale 17,415.73 / qscale 137.13; wrong processor 111,720 B / `cv183x`; noise calibration 97.35%; uppercase `.JPG` `AssertionError` |

Record: `demos/artifacts/tpu_mlir/tpu_mlir_results.json`; logs in
`demos/artifacts/tpu_mlir/logs/`; rebuild check in
`demos/artifacts/tpu_mlir/rerun_check.json`. No LicheeRV Nano hardware was used.

## Module contents

| Path | What it is |
|---|---|
| `instructor-guide.md` | At-a-glance table, LO→evidence map, minute-by-minute plans with slide numbers, teaching notes, worked examples, troubleshooting |
| `lessons/session-1.md`, `lessons/session-2.md` | Full written lessons with worked arithmetic, checkpoints, misconceptions |
| `scripts/video-session-1.md`, `scripts/video-session-2.md` | Timestamped video scripts matching every slide |
| `slides/session-1.md`, `slides/session-2.md` | Marp decks (26 and 24 slides) with speaker notes; `slides/theme.css`, `slides/README.md` |
| `slides/export/` | Exported HTML and PPTX decks |
| `demos/` | Demo 1 (host artifacts), Demo 2 (lab, optional Docker rebuild), support code, simulator eval script, artifacts, logs, diagnostics |
| `exercises/` | Three student exercise notebooks (zero outputs) + fully executed `solutions/` |
| `examples/real-world-case-study.md` | Original illustrative case study on compiling a vision model for an edge NPU |
| `quiz/quiz.md`, `quiz/answer-key.md` | 30-point quiz and annotated key with LO map and marking guidance |
| `assignment/assignment.md`, `assignment/rubric.md` | 20-point "Compile and validate an INT8 cvimodel package" and rubric |
| `references.md` | Verified, annotated sources (23 entries) |

## Setup

Host lab (demos, exercises, quiz calculations):

```bash
cd modules/week-09-tpu-mlir-compilation
python -m pip install -r requirements.txt
jupyter lab demos/week09_demo_1_onnx_to_mlir_artifacts.ipynb
```

Tested host stack: Python 3.12.3, ONNX 1.17.0, ONNX Runtime 1.20.1, NumPy 1.26.4,
Matplotlib 3.10.9, Pillow 10.2.0. No GPU is required.

Optional TPU-MLIR lab environment: Docker image `sophgo/tpuc_dev:v3.4` with a venv
created inside the container (`tpu_mlir[onnx]==1.28.1` + `psutil` + CPU torch). Demo 2
re-runs the four commands when `W09_TPU_ENV` points to that venv and Docker is
available; otherwise it validates the archived verified run. Avoid
`pip install tpu_mlir[all]` (broken/unnecessary paddle dependencies), activate the
venv before running tools, and use `--network host` if container `pip` DNS fails.
See `demos/README.md` for the exact commands and screenshot-free walkthrough.

## Assessment

- **Exercises (formative):** three notebooks — ONNX audit/preprocessing; calibration,
  tensor info, size/accuracy; commands and fault diagnosis — with solutions.
- **Quiz (30 points, 30 min):** 10 MCQ + 5 short answer + 2 calculations.
- **Assignment (20 points):** "Compile and validate an INT8 cvimodel package" with a
  six-criterion rubric, required "Tools used" disclosure, and self-check.

## Status

Independently reviewed and **approved with minor revisions** (2026-12-30; see `new_course/review/week-09-quality-review.md`); all findings and residual editorial items are closed. Published in the course repository and on the course portal: https://nainglinwai1.github.io/from_scratch_to_edge_ai/
