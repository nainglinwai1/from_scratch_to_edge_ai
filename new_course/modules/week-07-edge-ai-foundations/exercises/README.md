# Week 7 Exercises

Three short, formative exercises that practise the arithmetic and planning behind an edge deployment. Each student notebook states its goal, time estimate, what to submit, and a self-check. Student notebooks contain prompts and `TODO` cells with **zero saved outputs**; fully executed solutions live in [`solutions/`](solutions/).

| # | Notebook | Goal | Time | What to submit |
|---|---|---|---|---|
| 1 | `exercise_1_cloud_vs_edge.ipynb` | Compute 1080p frame sizes, raw/JPEG stream rates, transfer times, cloud round trips vs a 33 ms edge path, and a five-criterion cloud-vs-edge worksheet | ~25 min | Completed TODO cells, printed tables, written answers to (a)–(c) |
| 2 | `exercise_2_model_budget.ipynb` | Compute weight memory (FP32/FP16/INT8; bytes, MB, MiB), conv/dense MACs/FLOPs, peak floors, latency/FPS, resolution scaling, and memory fit vs 120 MiB for TinyCNN, CIFAR10CNN, and Detector-D | ~30 min | Completed TODO cells, printed tables, written answers to (a)–(c) |
| 3 | `exercise_3_deployment_pipeline.ipynb` | Order the seven deployment stages, audit operator compatibility, plan a calibration set, quantify CPU fallback, read benchmark statistics, and issue a readiness verdict | ~30 min | Completed TODO cells, printed tables, written diagnosis and go/no-go |

Total: about 85 minutes of guided practice.

Solutions (fully executed):

- `solutions/exercise_1_cloud_vs_edge_solution.ipynb`
- `solutions/exercise_2_model_budget_solution.ipynb`
- `solutions/exercise_3_deployment_pipeline_solution.ipynb`

The solutions mirror the student notebooks with the TODOs filled in and outputs visible. Attempt each exercise before opening its solution.

## Setup

```bash
cd modules/week-07-edge-ai-foundations
python -m pip install -r requirements.txt
```

- Exercises 1–3 need only Python and NumPy; no data download, GPU, checkpoint, toolchain, or board is required.
- Exercises are designed to run from `exercises/` (where the notebook lives). They do not import the demo helper; students implement the functions themselves.
- No absolute paths are used.

## Submission instructions

1. Work in your own copy of each student notebook (keep the original task text).
2. Complete every cell marked `TODO`, run the notebook top to bottom, and save the outputs you want graded in the `.ipynb`.
3. Write answers in the provided markdown cells (replace `*Your answer:* ...` and the placeholders) using full sentences and explicit units (MB vs MiB, ms vs µs, FPS, percentage points).
4. Submit the executed `.ipynb` file(s) as instructed by your instructor (for example `exercise_1_cloud_vs_edge_<yourname>.ipynb`). Do not submit the solution notebooks.
5. Individual work is expected; discussing concepts is fine, but the code and written answers must be your own.

## Self-check — key values

Use the checklist at the end of each notebook; the main checks are:

**Exercise 1 — Cloud vs edge**

- `frame_bytes(1920, 1080, 3)` = 6,220,800 B = 6.221 MB = 5.933 MiB; JPEG 10:1 = 622,080 B.
- Raw 1080p30 = 186.624 MB/s = 1,492.992 Mbit/s per camera (11.944 Gbit/s for 8); JPEG 10:1 = 18.662 MB/s = 149.299 Mbit/s per camera (1.194 Gbit/s for 8); one camera JPEG = 1,612.43 GB/day; eight = 12,899.45 GB/day.
- 10 Mbit/s: JPEG transfer 497.664 ms, round trip 562.664 ms; raw transfer 4,976.640 ms, round trip 5,041.640 ms. 100 Mbit/s: JPEG 114.766 ms, raw 562.664 ms. 1000 Mbit/s: JPEG 69.977 ms, raw 114.766 ms.
- 10 Mbit/s JPEG round trip is 17.05× the 33 ms edge path; raw is 152.78×. Model upload (30 MB): 24.00 s / 2.40 s / 0.24 s at 10/100/1000 Mbit/s.
- Worksheet: warehouse 7 edge; crop 8 edge; clinic 5 hybrid; archive 0 cloud. At 1 Gbit/s, warehouse JPEG round trip = 4.977 + 40 + 25 = 69.977 ms; the B score falls and the recommendation remains local for safety/autonomy.
- Written answers distinguish "ultra-low latency" from "zero latency" and discuss tails/connectivity.

**Exercise 2 — Model budget**

- Weight bytes: TinyCNN FP32 423,464 B / 0.423 MB / 0.404 MiB, INT8 105,866 B / 0.106 MB / 0.101 MiB; CIFAR10CNN FP32 2,666,152 B / 2.666 MB / 2.543 MiB, INT8 666,538 B / 0.667 MB / 0.636 MiB; Detector-D FP32 120,000,000 B / 120.000 MB / 114.441 MiB, INT8 30,000,000 B / 30.000 MB / 28.610 MiB.
- TinyCNN: 105,866 params; conv MACs 1,016,064; linear 100,992; total 1,117,056; FLOPs 2,234,112 = 2.234 MFLOPs; peak 2.234 µs.
- CIFAR10CNN: 666,538 params; conv MACs 29,196,288; linear 526,848; total 29,723,136; FLOPs 59,446,272 = 59.446 MFLOPs; peak 59.45 µs.
- Detector-D: 47.2 GFLOPs; peak 47.2 ms; 50% 94.4 ms; 25% 188.8 ms; 320×320 11.8 GFLOPs / 11.8 ms peak / 47.2 ms at 25% / 23.6 ms at 50%.
- Frame budget: 33.333 ms period, 25.333 ms inference; 24.0/28.0 ms example → 32.0 ms (31.25 FPS, meets) and 36.0 ms (27.78 FPS, misses).
- Fit: TinyCNN INT8 0.125 / FP32 0.500 MiB (largest activation 16×28×28 = 12,544; activations 0.024 / 0.096 MiB); CIFAR10CNN 0.698 / 2.793 MiB; Detector-D INT8 34.860 MiB (fits), FP32 139.441 MiB (over by 19.441 MiB).

**Exercise 3 — Deployment pipeline**

- Order: train → export_onnx → audit_ops → calibrate → compile_tpumlir → run_cviruntime → benchmark.
- Coverage: A 10/10 = 100.00%; B 10/12 = 83.33% (risky `GridSample`, `NonMaxSuppression`); B_fixed 10/10 = 100.00%.
- Calibration: 300@32×32 raw 921,600 B, float32 3,686,400 B = 3.516 MiB; 300@640×640 raw 368,640,000 B, float32 1,474,560,000 B = 1,406.250 MiB; 50 images fails the 100–1,000 check.
- Fallback: +13.0 ms; clean 26.0/29.5 ms end-to-end → 38.46/33.90 FPS; fallback 39.0/42.5 ms → 25.64/23.53 FPS (both miss 30 FPS).
- Benchmark: first-10 mean 29.20 FPS; median 55.43; p95 51.31; p99 33.16; end-to-end median 38.40, p99 26.20; 37/1,000 = 3.70% deadline misses.
- Readiness: A 5/5 READY; B 4/5 NOT READY; B_fixed 5/5 READY.
- Answers explain the dependency order, quantify fallback, distinguish p95 from the spike tail, and give a clear go/no-go with the Week 8 next step (externalize NMS, replace GridSample, re-audit, export ONNX, build 300-image calibration set).

## Notes

- Student notebooks are shipped with zero outputs and `execution_count: null`; they intentionally raise `NotImplementedError` until the `TODO` cells are filled.
- The solutions were executed top to bottom with the `coursevenv` kernel (Python 3.12, NumPy 1.26.4) and contain no errors.
- If a student's numbers differ slightly in the last decimal, check rounding and unit conventions before marking; the tolerances are given in the quiz answer key.
- The exercises are formative; the summative Week 7 assessment is the 30-point quiz and the 20-point Edge Deployment Feasibility Brief.
