# Week 12 — Final Project & Showcase

**Course:** From Scratch to Edge AI (12 weeks)
**Week:** 12 of 12 · **Sessions:** 2 × 105 min (fits 90–120 min slots)
**Audience:** Learners who completed Weeks 1–11
**Language:** English

---

## What this week is about

The capstone is the course's last mile: taking the pieces from Weeks 7–11 — edge
constraints, ONNX export and quantization, TPU-MLIR compilation to an INT8
`.cvimodel`, `cviruntime` on the LicheeRV Nano, and the Label Studio/YOLO workflow —
and turning them into one application with evidence. Session 1 is a studio: scope,
integrate the six-stage pipeline, design a fair benchmark, assemble the
documentation package, and rehearse a 5-minute demo with a fallback plan. Session 2
is the showcase: live 5-minute demos with 3-minute Q&A, peer review, rubric-based
assessment, course reflection, and a next-step roadmap.

> **Takeaway:** A capstone is not a model that works once; it is a pipeline you can explain, measure, document, and repeat.

## Learning objectives

By the end of this module, students can:

1. **LO1** — Scope a capstone with measurable requirements, milestones, and a risk register.
2. **LO2** — Integrate and verify the six-stage pipeline (capture → preprocessing parity → model load → inference → postprocess → output/action), including the ONNX → TPU-MLIR → `.cvimodel` → `cviruntime` deployment chain.
3. **LO3** — Design and execute a fair benchmark protocol producing accuracy/mAP, latency mean/P50/P95/P99, FPS, memory, and thermal/soak evidence, with host-simulator, TPU-simulator, and board evidence clearly distinguished.
4. **LO4** — Assemble a reproducible documentation package (README, model card, dataset card, calibration record, conversion log, benchmark report, limitations, Tools used).
5. **LO5** — Rehearse and deliver a 5-minute demo with 3-minute Q&A, using a fallback ladder and a pre-flight checklist.
6. **LO6** — Evaluate limitations, risks, and responsible-use requirements (consent, privacy, license, honest claims).
7. **LO7** — Reflect on the course arc and plan next steps (TinyML/microcontrollers, advanced NPU/RISC-V, MLOps/monitoring, efficient generative AI at the edge).
8. **LO8** — Deliver an assessment-ready capstone portfolio that explicitly separates board-verified from host-simulated evidence.

## Session map

| Session | Focus | Key activities |
|---|---|---|
| **Session 1** | Capstone studio — integrate, measure, document | Scope and requirements; SG2002 budget; integration contract and preprocessing parity; three evidence levels; benchmark protocol and worked example; documentation package; demo rehearsal and fallback; clinic triage; studio sweep |
| **Session 2** | Final showcase — demo, defend, reflect | 5-minute live demos + 3-minute Q&A (two blocks of three slots); peer review; course reflection; next-step roadmap; portfolio/publishing checklist; exit ticket |

## Verified reference results

No board measurements are claimed in this module. The shipped demos are **host
simulations**; the Week 9 numbers are **host compiler / TPU-simulator** results.

**Demo 1 — host-simulated integration pipeline** (Python 3.12, NumPy 1.26.4,
OpenCV 4.6.0, ONNX Runtime 1.20.1, single thread, laptop CPU; input is the synthetic
64×64 frame `sample_frame_7.png`; model is the Week 8 `TinyCNN` FP32 ONNX, 425,503 B):

| Check | Result |
|---|---|
| Integration checks C1–C10 | **10/10 PASS** |
| Pipeline vs float64 reference parity (max abs) | **2.384 × 10⁻⁷** (tolerance 1e-5) |
| Host vs TPU-MLIR mean/scale form (max abs) | **2.384 × 10⁻⁷** |
| Negative control: raw 0–255 pixels vs reference | **236.382** (correctly rejected) |
| Predicted label / confidence / action | class **7** / **0.9722** / `ACCEPT_LABEL` |
| Host latency, 20 warm-up + 100 timed (mean / P50 / P95 / P99) | **0.0230 / 0.0229 / 0.0236 / 0.0261 ms** |
| FPS from mean (host) | about **43,431** (machine-dependent) |

**Demo 2 — benchmark report generator** (reads `illustrative_benchmark_log.csv`,
20 warm-up + 300 timed synthetic samples over a 600 s soak, tagged
`SYNTHETIC-ILLUSTRATIVE`; accuracy rows reproduce the verified Week 9 simulator
subset, 2,000 MNIST test images):

| Metric | Inference latency (ms) | End-to-end latency (ms) |
|---|---:|---:|
| Mean | 19.489 | 24.818 |
| P50 | 19.279 | 24.606 |
| P95 | 19.995 | 25.877 |
| P99 | 25.081 | 30.526 |
| Min / max | 18.262 / 28.842 | 23.378 / 34.002 |
| FPS from mean | 51.31 | 40.29 |

Accuracy: FP32 97.80% (1,956/2,000) vs INT8 `.cvimodel` in the TPU simulator 97.75%
(1,955/2,000) → **−0.05 percentage points**. Memory: 61.1 / 65.3 / 66.9 MiB
(min/mean/max) → **26.1%** of 256 MiB. Thermal: 42.2 → 60.2 °C (**+18.0 °C**), max
60.6 °C, mean 56.3 °C. End-to-end mean and P99 fit the 33.3 ms budget for 30 FPS;
the end-to-end max 34.002 ms exceeds it.

**Week 9 verified reference (host + TPU simulator, not board)** — quoted in the
lessons and slides: TinyCNN FP32 ONNX 425,503 B → INT8 `.cvimodel` **111,984 B**
(BF16 217,624 B); simulator 97.75% vs 97.80% on 2,000 MNIST test images; input int8
1×1×28×28 qscale 0.022216; output fp32 `logits_Gemm_f32` 1×10; mean/scale
`(p − 33.3285) × 0.012728233`.

Reproduce with the commands in `demos/README.md`; machine-dependent latency values
will differ. See `instructor-guide.md` §6 for the demo specification.

## Module contents

| Path | What it is |
|---|---|
| `instructor-guide.md` | At-a-glance, LO→evidence map, minute-by-minute plans with slide numbers, teaching notes, worked examples, demo spec, troubleshooting, assessment summary |
| `lessons/session-1.md`, `lessons/session-2.md` | Complete written lessons with worked arithmetic, code, checkpoints, misconceptions |
| `scripts/video-session-1.md`, `scripts/video-session-2.md` | Word-for-word recording scripts with slide timestamps, pauses, break, and activity cues |
| `slides/session-1.md`, `slides/session-2.md` | Marp decks (24 and 20 slides); shared theme `slides/theme.css`; original diagrams in `slides/assets/` |
| `slides/export/` | Exported HTML (images embedded) and PPTX (speaker notes included) |
| `demos/` | Two executed host notebooks, synthetic asset generator, artifacts, README |
| `exercises/` | Three student notebooks (scoping/risk, benchmark analysis, demo readiness/peer review) + fully executed solutions + README |
| `examples/real-world-case-study.md` | Original illustrative case study: classroom capstone → six-week pilot, with discussion answers and 6 sources |
| `quiz/quiz.md`, `quiz/answer-key.md` | 30-point comprehensive capstone-readiness quiz and annotated key with LO map |
| `assignment/assignment.md`, `assignment/rubric.md` | Capstone Final Submission brief and **50-point rubric** (10 + 20 + 10 + 10) |
| `references.md` | 28 annotated, verified sources |

The course capstone package lives at `new_course/capstone/` (project brief, hardware
BOM, milestones, rubric, templates, demo-day guide, peer-review form, starter code).
It is linked from the assignment and the lessons.

## Setup

```bash
cd modules/week-12-capstone-showcase
python -m pip install -r requirements.txt
jupyter lab demos/week12_demo_1_integration_checklist_and_simulator.ipynb
```

Tested stack: Python 3.12, NumPy 1.26.4, Matplotlib 3.10.9, pandas 3.0.5, ONNX
Runtime 1.20.1, OpenCV 4.6.0; Jupyter kernel `coursevenv`. No GPU or board is needed
for the demos and exercises. The board is needed only for the student's own
board-verified capstone evidence; the `capstone/starter-code/` folder includes a
host simulator and a board-runner skeleton.

## Assessment

- **Exercises:** three formative notebooks (~25 min each) with solutions.
- **Quiz:** 10 MCQ + 5 short answer + 2 applied/calculation = 30 points, 30 minutes, individual, closed-book.
- **Assignment — Capstone Final Submission:** 50 points, matching the course assessment plan:
  - Proposal and checkpoints — 10 points (20%), due end of Week 10
  - Working artifact + on-device benchmark — 20 points (40%), due Week 12 Session 1
  - Technical report — 10 points (20%), due Week 12 Session 1
  - Demo and presentation — 10 points (20%), Week 12 Session 2
- **Peer review:** formative, completed in Session 2.
- The rubric distinguishes board-verified from host-simulated evidence; a
  host-only benchmark cannot reach the top levels of the artifact criterion.

## Status

Independently reviewed and **approved with minor revisions** (2026-12-30; see `new_course/review/week-12-quality-review.md`); all findings and residual editorial items are closed. Published in the course repository and on the course portal: https://nainglinwai1.github.io/from_scratch_to_edge_ai/
