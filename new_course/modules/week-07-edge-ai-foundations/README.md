# Week 7 — Edge AI & Hardware Foundations

**Course:** From Scratch to Edge AI (12 weeks)
**Week:** 7 of 12 · **Sessions:** 2 × 105 min (fits 90–120 min slots)
**Audience:** Learners who completed Weeks 1–6 (Python, data analysis, classical ML, neural networks, PyTorch, CNNs)
**Language:** English
**Board needed this week:** No — laptop only. The LicheeRV Nano board work starts in Week 10.

---

## What this week is about

Week 7 is the bridge from "a model that works" to "a model that ships". Session 1 explains why edge AI exists, what constraints embedded hardware imposes, how CPUs, GPUs, and NPUs differ, and what is inside the LicheeRV Nano's SG2002 system-on-chip (SoC). Session 2 turns those ideas into engineering: parameter memory, FLOPs/MACs, latency/FPS, a 256 MiB memory budget, an overview of optimization levers (quantization, pruning, knowledge distillation, input-resolution reduction), the deployment pipeline from PyTorch to `.cvimodel` and `cviruntime`, benchmark planning, and the final-project brief and kit check. No board, ONNX, or toolchain execution is required this week; the labs arrive in Weeks 8–10.

> **Takeaway:** Edge AI trades a network round trip for a local computation budget: know which constraint binds — latency, bandwidth, privacy, power, memory, or compute — and check it with arithmetic.

## Learning objectives

By the end of this module, students can:

1. **LO1** — Compare cloud and edge AI across latency, bandwidth, privacy, and power, using "ultra-low latency" rather than "zero latency".
2. **LO2** — Explain embedded constraints (RAM, storage, power, thermal) and match workloads to CPU, GPU, or NPU architectures.
3. **LO3** — Describe the SG2002 and LicheeRV Nano subsystems (cores, NPU, memory, camera, connectivity, OS, beta revision limit) with correct facts.
4. **LO4** — Calculate parameter memory (FP32/FP16/INT8; bytes, decimal MB, binary MiB) and convolutional MACs/FLOPs.
5. **LO5** — Calculate latency, throughput (FPS), and frame budgets, and interpret median versus p95.
6. **LO6** — Build a memory and compute budget for the 256 MiB board, including reserves and activation estimates, and judge fit.
7. **LO7** — Compare quantization (dynamic, static PTQ, QAT), pruning (structured/unstructured), knowledge distillation, and input-resolution reduction, and choose appropriate levers.
8. **LO8** — Map the deployment pipeline (PyTorch → ONNX → TPU-MLIR CV18xx → `.cvimodel` → `cviruntime`), plan calibration and benchmarking, and diagnose operator-fallback and readiness risks.

## Session map

| Session | Focus | Key activities |
|---|---|---|
| **Session 1** | Why edge AI? Constraints, chips, and the SG2002 | Cloud vs edge and the Three Ls; eight-camera worked example; Checkpoint 1; RAM/storage/power/thermal; CPU/GPU/NPU; Checkpoint 2; SG2002 and LicheeRV Nano; applications and misconceptions |
| **Session 2** | Thinking like an edge engineer | Weight memory and FLOPs/MACs; latency/FPS and median/p95; Checkpoints 3–4; resolution scaling; 120 MiB memory budget; optimization levers; operator fallback; deployment pipeline and TPU-MLIR CV18xx; benchmark planning; capstone brief and kit check; feasibility assignment briefing |

## Verified reference results

All numbers below are produced deterministically (`SEED = 42`) by `demos/week07_support.py` and the two demo notebooks on Python 3.12, NumPy 1.26.4, Matplotlib 3.10.9 (chart only). They are recorded in `demos/artifacts/edge_budget_results.json` and `demos/artifacts/pipeline_readiness.json` and reused in the lessons, slides, scripts, quiz, exercises, and assignment.

### Model budgets (exact arithmetic from model specs)

| Model | Params | FP32 | FP16 | INT8 | MACs | FLOPs | Peak floor at 1 TOPS |
|---|---:|---:|---:|---:|---:|---:|---:|
| TinyCNN (MNIST) | 105,866 | 0.404 MiB | 0.202 MiB | 0.101 MiB | 1,117,056 | 2.234 MFLOPs | 2.234 µs |
| CIFAR10CNN | 666,538 | 2.543 MiB | 1.271 MiB | 0.636 MiB | 29,723,136 | 59.446 MFLOPs | 59.45 µs |
| Detector-D (illustrative 30M) | 30,000,000 | 114.441 MiB | 57.220 MiB | 28.610 MiB | 23,600,000,000 | 47.2 GFLOPs | 47.2 ms |

- Decimal MB values: TinyCNN 0.423 / 0.212 / 0.106 MB; CIFAR10CNN 2.666 / 1.333 / 0.667 MB; Detector-D 120.000 / 60.000 / 30.000 MB.
- **120 MiB working budget:** 256 − 64 OS − 24 runtime − 16 camera/I/O − 32 headroom. Runtime memory = weights + 2 × largest feature map (input + output buffer); TinyCNN's largest map is its first convolution, 16×28×28 = 12,544 elements.
- **Fit:** TinyCNN INT8 0.125 MiB, FP32 0.500; CIFAR10CNN INT8 0.698, FP32 2.793; Detector-D INT8 34.860 (fits), FP32 139.441 (over by 19.441 MiB). Ignoring headroom, Detector-D FP32 leaves 12.559 MiB on the whole board.
- **Latency:** 30 FPS = 33.333 ms period, 8 ms overhead → 25.333 ms inference budget; 24.0/28.0 ms median/p95 → 32.0 ms (31.25 FPS, meets) / 36.0 ms (27.78 FPS, misses).
- **Resolution:** Detector-D 640×640 47.2 GFLOPs → 47.2 ms peak / 188.8 ms at 25% / 94.4 ms at 50%; 320×320 11.8 GFLOPs → 11.8 ms / 47.2 ms / 23.6 ms.
- **Bandwidth:** 1080p30 raw 6,220,800 B/frame → 1.493 Gbit/s per camera (11.944 Gbit/s for 8); JPEG 10:1 622,080 B → 149.299 Mbit/s per camera (1.194 Gbit/s for 8). On 10 Mbit/s: transfer 497.664 ms, round trip 562.664 ms vs 33 ms local (17.05×); raw round trip 5,041.64 ms (152.78×).
- **Energy (illustrative):** 10,000 mAh × 3.7 V = 37 Wh; 3 W continuous = 12.3 h; 10% duty average 0.345 W → 107.2 h (4.47 days).
- **Worksheet:** warehouse 7/10 edge; crop 8/10 edge; clinic 5/10 hybrid; archive 0/10 cloud.

### Pipeline readiness (Demo 2)

- Calibration plan: 300 training-split images, 30 per class, seed 42; 32×32 float32 set 3.686 MB = 3.516 MiB; 640×640 set 1.475 GB = 1,406.250 MiB.
- Operator audit: Profile A 10/10 = 100.00%; Profile B 10/12 = 83.33% (risky `GridSample`, `NonMaxSuppression`); B after fixes 10/10 = 100.00%.
- Fallback cost: +13.0 ms → clean 38.46/33.90 FPS vs fallback 25.64/23.53 FPS (misses 30 FPS).
- Benchmark simulator (synthetic, seed 42): first-10 mean 34.241 ms (29.20 FPS); median 18.042 ms (55.43 FPS); p95 19.490 (51.31); p99 30.161 (33.16); 37/1,000 deadline misses (3.70%); end-to-end median 38.40, p95 36.38, p99 26.20 FPS.
- Readiness gates: A 5/5 READY; B 4/5 NOT READY; B_fixed 5/5 READY.

**Planning estimates vs measurements.** The model arithmetic is exact from the stated specs; the 120 MiB reserves, activation estimate, 8 ms overhead, 18.0/21.5 ms profile, +13.0 ms fallback, benchmark simulator, and energy example are labelled planning/illustrative assumptions. No SG2002 NPU latency, on-board memory, thermal behavior, ONNX export, TPU-MLIR compilation, or `cviruntime` execution is measured in Week 7.

## Module contents

| Path | What it is |
|---|---|
| `instructor-guide.md` | At-a-glance, LO evidence map, minute-by-minute plans with slide numbers, worked examples, troubleshooting, assessment, bridge |
| `lessons/session-1.md`, `lessons/session-2.md` | Full written lessons for students and instructors |
| `scripts/video-session-1.md`, `scripts/video-session-2.md` | Word-for-word recording scripts with timestamps and cues |
| `slides/session-1.md`, `slides/session-2.md` | Marp decks (27 slides each); shared theme in `slides/theme.css` |
| `slides/figures/` | Original Week 7 SVGs plus copies of shared pipeline/workflow diagrams |
| `slides/export/` | Generated HTML and PPTX exports (Marp CLI 4.2.3) |
| `demos/` | Demo 1 (script + notebook), Demo 2 notebook, `week07_support.py`, artifacts, README |
| `exercises/` | Three student notebooks (zero outputs) and fully executed solutions |
| `examples/real-world-case-study.md` | Illustrative solar crop-monitoring camera case study |
| `quiz/quiz.md`, `quiz/answer-key.md` | 30-point quiz and annotated answer key with LO map |
| `assignment/assignment.md`, `assignment/rubric.md` | Edge Deployment Feasibility Brief and 20-point rubric |
| `references.md` | 30 annotated, verified sources (accessed 2026-12-30) |

## Setup

```bash
cd modules/week-07-edge-ai-foundations
python -m pip install -r requirements.txt
jupyter lab demos/week07_demo_1_edge_budget.ipynb
```

Tested stack: Python 3.12, NumPy 1.26.4, Matplotlib 3.10.9 (optional, chart only), Jupyter/notebook/ipykernel. No PyTorch, ONNX, ONNX Runtime, toolchain, board, GPU, or dataset download is required. All demos and solutions run in about 1 second each on a laptop. The notebooks and exercises use relative paths and the `coursevenv` kernel in the course environment.

## Assessment

- **Exercises (formative):** three notebooks — cloud vs edge (25 min), model budget (30 min), deployment pipeline (30 min) — with solutions.
- **Quiz (30 points):** 10 MCQ (1), 5 short answer (2), 2 applied calculations (5); 30 minutes, individual, closed-book, formula sheet included.
- **Assignment (20 points):** Edge Deployment Feasibility Brief — choose a scenario (warehouse safety camera, solar crop camera, or own application), compute budgets, compare cloud vs edge, recommend optimization levers, map the pipeline, identify hardware risks and kit, with a required "Tools used" disclosure.

## Status

Independently reviewed and **approved with minor revisions** (2026-12-30; see `new_course/review/week-07-quality-review.md`); all findings and residual editorial items are closed. Published in the course repository and on the course portal: https://nainglinwai1.github.io/from_scratch_to_edge_ai/
