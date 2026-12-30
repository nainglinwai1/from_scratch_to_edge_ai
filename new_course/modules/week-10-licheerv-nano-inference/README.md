# Week 10 — Running Inference on the LicheeRV Nano

**Course:** From Scratch to Edge AI (12 weeks)
**Week:** 10 of 12 · **Sessions:** 2 × 105 min (fits 90–120 min slots)
**Audience:** Learners who completed Weeks 1–9 (PyTorch, CNNs, ONNX/ORT, TPU-MLIR)
**Language:** English

---

## What this week is about

Week 9 compiled TinyCNN into an INT8 `.cvimodel`; this week proves it on the board. In
Session 1 students bring up the LicheeRV Nano (SG2002: 1 TOPS INT8 NPU, 256 MiB shared
DDR3), load the model with the `cviruntime` C API, verify the preprocessing contract,
compare predictions with the host, and measure latency, memory, and thermal behaviour.
Session 2 connects a camera, audits preprocessing parity end to end, designs
postprocessing and outputs, and builds a latency budget against the frame period with
per-stage profiling and a soak. A LicheeRV Nano is required for the full lab; the host
demos run on any laptop, and the assignment has an instructor-approved host-simulator +
board-plan track (capped at 13/20).

> **Takeaway:** a model only counts as deployed when the board reproduces the host's
> predictions under a documented input contract, and you can show the latency
> distribution, memory, and thermal behaviour of that exact setup.

## Learning objectives

By the end of this module, students can:

1. **LO1** — Identify LicheeRV Nano variants and revision limits (70405 = 0.5 TOPS beta),
   and bring the board up from image to shell.
2. **LO2** — Explain the `cviruntime` lifecycle (`RegisterModel` → `GetInputOutputTensors`
   → `Forward` → `CleanupModel`) and run a small C runner.
3. **LO3** — Verify the TinyCNN input contract and preprocessing parity, and explain
   failure modes.
4. **LO4** — Measure latency with warm-up, repeated runs, and mean/P50/P95/P99; build a
   frame-budget comparison.
5. **LO5** — Record memory, temperature, and soak observations and interpret drift.
6. **LO6** — Describe camera capture options, pixel formats, and colour order on the
   board (including what is unverified on the stock image).
7. **LO7** — Diagnose common bring-up, runtime, camera, power, and benchmark failures.
8. **LO8** — Produce an honest on-device inference and benchmark report with a Tools
   used disclosure.

## Session map

| Session | Focus | Key activities |
|---|---|---|
| **Session 1** | Board bring-up and first NPU inference | Hardware and revision check; image/flashing/serial/network; disable stock demo; transfer `.cvimodel` + inputs; cviruntime lifecycle and tensor contract; runner; verify predictions; latency/memory/thermal protocol |
| **Session 2** | Camera → NPU pipeline and profiling | MIPI CSI and capture paths; pixel formats/colour; preprocessing parity and failure table; postprocessing/outputs; serial vs overlapped budget; per-stage profiling; soak/thermal; pitfalls; Weeks 11–12 bridge |

## Verified reference results

**Host-run (executed in the build environment):**

| Item | Result | Where |
|---|---|---|
| Host Demo 1: 200 held-out MNIST frames, FP32 ONNX Runtime | **199/200 = 99.50%** | `demos/artifacts/demo1_results.json` |
| Camera-path parity vs direct normalization | max abs diff **0.0** (200 frames) | Demo 1 |
| Preprocessing variants: raw / `/255` / 0.5,0.5 / transpose / flip | 98.00 / 96.00 / 74.00 / 10.50 / 40.50% | Demo 1 |
| Host stage timing (simulator, laptop CPU) | total ≈ 0.095 ms P50 — **NOT board latency** | Demo 1 |
| Demo 2 on illustrative log (synthetic, not board) | mean 2.801 ms, P50 2.782, P95 2.963, P99 3.435, FPS 357.0; drift +4.51%; 41.6→57.4 °C | `demos/artifacts/demo2_results.json` |

**Week 9 compiler/simulator references (not board measurements):** INT8 cvimodel
111,984 bytes; BF16 217,624 bytes; FP32 ONNX 425,503 bytes; simulator 97.75% INT8 vs
97.80% FP32 on 2,000 MNIST test images; first 200 images 99.5% normalized vs 94.5% raw.

**Board-only:** `demos/board/cviruntime_runner.c` and the shell harnesses were **not
compiled for or executed on a LicheeRV Nano** in this build environment. No on-device
latency, accuracy, memory, or thermal number is claimed.

**Cited cross-board example:** Seeed reCamera 2002 FastDepth INT8: mean 18.38 ms,
P95 18.46 ms, 54.4 fps; 20 warm-up, 300 runs; 30-minute soak stable (different board).

## Module contents

| Path | What it is |
|---|---|
| `instructor-guide.md` | At-a-glance, LO→evidence map, minute-by-minute plans with slide numbers, teaching notes, demos, troubleshooting, assessment, bridge |
| `lessons/session-1.md`, `lessons/session-2.md` | Full written lessons with worked examples, checkpoints, misconceptions |
| `scripts/video-session-1.md`, `scripts/video-session-2.md` | Timestamped recording scripts covering every slide |
| `slides/session-1.md`, `slides/session-2.md` | Marp decks (27 slides each), theme `week08`, speaker notes |
| `slides/README.md` | View/edit/export instructions and asset table |
| `demos/` | Executed host notebooks, support module, artifacts, board package |
| `exercises/` | Three student notebooks, executed solutions, README |
| `examples/real-world-case-study.md` | Illustrative warehouse-robot tote-vision case study |
| `quiz/quiz.md`, `quiz/answer-key.md` | 30-point quiz and annotated key |
| `assignment/assignment.md`, `assignment/rubric.md` | 20-point inference & benchmark report and rubric |
| `references.md` | 20+ annotated, verified sources (Accessed 2026-12-30) |

## Setup

Host lab only (board needs no pip packages):

```bash
cd modules/week-10-licheerv-nano-inference
python -m pip install -r requirements.txt
jupyter lab demos/week10_demo_1_camera_to_npu_pipeline.ipynb
```

Tested Python 3.12, NumPy 1.26.4, OpenCV 4.6.0, ONNX Runtime 1.20.1, Matplotlib 3.10.9.
For the board lab, follow `demos/board/README.md`; it marks every board-only step and
provides an illustrative log template for log-analysis practice.

## Assessment

- **Exercises:** 3 (preprocessing parity; latency budget; bring-up/troubleshooting),
  with fully executed solutions.
- **Quiz:** 30 points (10 MCQ, 5 short answer, 2 applied/calculation), 30 minutes.
- **Assignment:** *On-device inference and benchmark report* (20 points). Track A uses
  the LicheeRV Nano (full 20); Track B is an instructor-approved host-simulator +
  board-plan track capped at 13/20. Requires 400–600-word report with Tools used
  disclosure, ≥ 300 timed runs, memory/thermal/soak observations, stage timings, and a
  failure log.

## Status

Independently reviewed and **approved** (2026-12-30; see `new_course/review/week-10-quality-review.md`). All review findings are closed. Published in the course repository and on the course portal: https://nainglinwai1.github.io/from_scratch_to_edge_ai/
