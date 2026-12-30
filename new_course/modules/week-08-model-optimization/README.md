# Week 8 — Model Optimization in Practice

**Course:** From Scratch to Edge AI (12 weeks)
**Week:** 8 of 12 · **Sessions:** 2 × 105 min (fits 90–120 min slots)
**Audience:** Learners who completed Weeks 1–7
**Language:** English

---

## What this week is about

Week 7 explained *why* edge AI needs optimization. This week students learn to
**do** it: measure a model's size, compute, accuracy, and latency; export a trained
PyTorch CNN to ONNX; quantize it to INT8 with dynamic and static post-training
quantization; and benchmark the results honestly. The exported **FP32** ONNX model and
calibration images (saved as files) become the inputs for Week 9's TPU-MLIR
compilation to `.cvimodel` for the LicheeRV Nano (SG2002 NPU: 1 TOPS INT8, 256 MiB
memory — vendor spec written "256 MB"); the ORT QDQ scales are not reused by TPU-MLIR.

> **Takeaway:** Optimization is an evidence-based trade-off: measure model size,
> accuracy, and latency before and after every change, and only trust numbers you
> measured fairly.

## Learning objectives

By the end of this module, students can:

1. Calculate parameter memory (FP32/FP16/INT8), model file size, and convolutional
   FLOPs/MACs for a small CNN.
2. Explain latency, throughput (FPS), and the accuracy–latency–size trade-off.
3. Compare pruning, knowledge distillation, input-resolution reduction, and
   quantization by mechanism, benefit, risk, and hardware requirement.
4. Explain affine quantization (scale, zero point), symmetric vs asymmetric,
   per-tensor vs per-channel, and calibration.
5. Differentiate dynamic quantization, static PTQ, and QAT and choose an appropriate
   method for an NPU target.
6. Export a PyTorch classifier to ONNX and verify numerical equivalence with ONNX Runtime.
7. Apply dynamic and static INT8 quantization and benchmark accuracy, size, and
   latency against an FP32 baseline.
8. Produce a reproducible optimization readiness package for the Week 9 pipeline.

## Session map

| Session | Focus | Key activities |
|---|---|---|
| **Session 1** | Thinking like an edge optimizer | Measure before optimizing; optimization toolbox; quantization math and methods; guided checkpoints |
| **Session 2** | Export, quantize, benchmark (lab) | PyTorch → ONNX export & validation; dynamic and static INT8 quantization; full-test accuracy + latency benchmark; assignment briefing |

## Verified reference results

`TinyCNN` (105,866 parameters, MNIST 28×28, 10 classes). Full 10,000-image test set,
ONNX Runtime 1.20.1 CPU (Intel Core Ultra 7 255HX), batch 1, median of 1,000 timed
runs after 100 warm-ups:

| Model | File size | Size vs FP32 | Test accuracy | Median latency |
|---|---:|---:|---:|---:|
| ONNX FP32 | 425,503 B (0.426 MB) | 1.00× | 98.49% | 0.0394 ms |
| ONNX dynamic INT8 | 113,843 B (0.114 MB) | 3.74× smaller | 98.48% | 0.0592 ms |
| ONNX static INT8 (QDQ) | 116,881 B (0.117 MB) | 3.64× smaller | 98.44% | 0.0236 ms |

PyTorch FP32 accuracy on the same test set is also 98.49% (9,849/10,000). Latency
varies by machine; accuracy and file sizes are reproducible from the shipped
checkpoint and scripts (recorded in `demos/artifacts/benchmark_results.json`).

## Module contents

| Path | What it is |
|---|---|
| `instructor-guide.md` | Minute-by-minute plans, teaching notes, worked examples, answers, troubleshooting |
| `lessons/session-1.md`, `lessons/session-2.md` | Complete written lessons for students and instructors |
| `scripts/video-session-1.md`, `scripts/video-session-2.md` | Word-for-word video recording scripts with timestamps and cues |
| `slides/session-1.md`, `slides/session-2.md` | Marp slide decks; shared theme in `slides/theme.css` |
| `demos/` | Runnable demo notebooks, `week08_support.py`, `train_baseline.py`, artifacts |
| `exercises/` | Three student exercises and fully worked solutions |
| `examples/real-world-case-study.md` | Original illustrative edge-optimization case study |
| `quiz/quiz.md`, `quiz/answer-key.md` | 30-point quiz and annotated answer key |
| `assignment/assignment.md`, `assignment/rubric.md` | Optimization Readiness Package + 20-point rubric |
| `references.md` | Annotated, verified sources |

## Setup

```bash
cd modules/week-08-model-optimization
python -m pip install -r requirements.txt
jupyter lab demos/week08_demo_1_export_onnx.ipynb
```

The first demo loads `demos/artifacts/tinycnn_mnist_fp32.pt`; if it is missing,
`demos/train_baseline.py` retrains it (3 epochs, seed 42). MNIST is read from
`W08_MNIST_ROOT` if set, else a sibling `week5/data/MNIST` if present, else
downloaded to `demos/data/`. No GPU is required.

## Assessment

- Three exercises (formative practice; solutions provided)
- Quiz: 10 MCQ + 5 short answer + 2 calculations (30 points)
- Assignment: Optimization Readiness Package (20 points; rubric in `assignment/rubric.md`)

## Status

Pilot module — independently reviewed and **approved** (2026-12-30; see
`new_course/review/week-08-quality-review.md`). All review findings are closed; the
full 12-week course has been produced on this approved template. Published in the
course repository and on the course portal: https://nainglinwai1.github.io/from_scratch_to_edge_ai/.
