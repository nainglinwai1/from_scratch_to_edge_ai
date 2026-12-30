# Week 7 Demos — Edge Budgets and the Deployment Checklist

These demos turn the Week 7 constraints into reproducible numbers:

```
edge budget -> parameter memory (FP32/FP16/INT8) -> conv/dense MACs and FLOPs
  -> latency/FPS and frame budgets -> 256 MiB SG2002 memory budget
  -> bandwidth/transfer and energy arithmetic -> cloud-vs-edge worksheet

pipeline checklist -> operator audit -> calibration plan -> TPU-MLIR command plan
  -> cviruntime skeleton -> benchmark plan and simulator -> readiness verdict
```

Both notebooks run on a laptop in **pure Python + NumPy** (Matplotlib is used only for the Demo 1 chart). No board, dataset, GPU, or toolchain is required. All numbers are deterministic with `SEED = 42` and are recorded in `artifacts/`.

## Files

| File | What it does |
|---|---|
| `week07_support.py` | Shared helper module: model layer specs (TinyCNN, CIFAR10CNN, illustrative Detector-D), weight memory and MAC/FLOP functions, 256 MiB budget helpers, latency/FPS and frame budgets, bandwidth/transfer/energy arithmetic, cloud-vs-edge worksheet, operator audit, calibration plan, benchmark simulator, fallback cost, readiness gates, and JSON writers |
| `week07_demo_1_edge_budget.py` | Script version of Demo 1: computes the full budget report, writes `artifacts/edge_budget_results.json` and `artifacts/memory_budget_chart.png`, and prints a summary table |
| `week07_demo_1_edge_budget.ipynb` | Guided Demo 1 notebook: conventions, model specs, weight/FLOPs tables, latency, resolution, memory fit, bandwidth, energy, worksheet, artifacts, self-check |
| `week07_demo_2_deployment_pipeline_checklist.ipynb` | Guided Demo 2 notebook: pipeline stages, operator audit (Profiles A, B, B_fixed), calibration plan, TPU-MLIR command plan, `cviruntime` skeleton, benchmark simulator, fallback cost, readiness gates, artifacts, self-check |
| `artifacts/edge_budget_results.json` | Machine-readable record of all Demo 1 numbers |
| `artifacts/pipeline_readiness.json` | Machine-readable record of all Demo 2 numbers |
| `artifacts/memory_budget_chart.png` | Two-panel chart: reserves/working budget and model fit vs 120 MiB (Demo 1, Matplotlib) |

## Setup

```bash
cd modules/week-07-edge-ai-foundations
python -m pip install -r requirements.txt
```

Tested stack: Python 3.12, NumPy 1.26.4, Matplotlib 3.10.9, Jupyter/ipykernel. No GPU is required. Install into the same Python environment as the Jupyter kernel you use. For the course environment, the kernel is `coursevenv`.

## How to run

Recommended: open Jupyter Lab from the module root and run top to bottom.

```bash
cd modules/week-07-edge-ai-foundations
jupyter lab demos/week07_demo_1_edge_budget.ipynb
```

Or run the script and the notebooks headlessly:

```bash
python demos/week07_demo_1_edge_budget.py

jupyter nbconvert --to notebook --execute \
  demos/week07_demo_1_edge_budget.ipynb --inplace
jupyter nbconvert --to notebook --execute \
  demos/week07_demo_2_deployment_pipeline_checklist.ipynb --inplace
```

The notebooks also work when opened from the module root: they search the current directory and its `demos/` child for `week07_support.py`. No absolute paths are hard-coded.

## Expected runtime

Measured on the reference laptop (Python 3.12, CPU, NumPy 1.26.4):

| Step | Runtime |
|---|---|
| `demos/week07_demo_1_edge_budget.py` (including chart) | under 1 s |
| Demo 1 notebook (including kernel startup) | about 1 s |
| Demo 2 notebook (including kernel startup) | about 1 s |

## Verified reference results

Demo 1 (all values reproduced in `artifacts/edge_budget_results.json`):

| Model | Params | Weight memory FP32 / FP16 / INT8 | MACs | FLOPs | Peak floor at 1 TOPS |
|---|---:|---|---:|---:|---:|
| TinyCNN | 105,866 | 0.404 / 0.202 / 0.101 MiB | 1,117,056 | 2.234 MFLOPs | 2.234 µs |
| CIFAR10CNN | 666,538 | 2.543 / 1.271 / 0.636 MiB | 29,723,136 | 59.446 MFLOPs | 59.45 µs |
| Detector-D | 30,000,000 | 114.441 / 57.220 / 28.610 MiB | 23,600,000,000 | 47.2 GFLOPs | 47.2 ms |

- **256 MiB budget:** 64 OS + 24 runtime + 16 I/O + 32 headroom = 136 MiB reserved → **120 MiB** working budget.
- **Fit (weights + 2 × largest activation map, i.e. one input and one output buffer):** TinyCNN's largest map is its first convolution, 16×28×28 = 12,544 elements; runtime is 0.125 MiB INT8 (0.500 MiB FP32). CIFAR10CNN INT8 0.698 MiB; Detector-D INT8 34.860 MiB (fits); Detector-D FP32 139.441 MiB (over by 19.441 MiB). Ignoring headroom, Detector-D FP32 leaves 12.559 MiB on the whole board.
- **Latency:** 30 FPS = 33.333 ms period; 8 ms overhead → 25.333 ms inference budget. Example 24.0/28.0 ms median/p95 → 32.0 ms (31.25 FPS, meets) and 36.0 ms (27.78 FPS, misses).
- **Resolution:** 640×640 47.2 GFLOPs → 47.2 ms peak, 188.8 ms at 25%, 94.4 ms at 50%; 320×320 11.8 GFLOPs → 11.8 ms peak, 47.2 ms at 25%, 23.6 ms at 50%.
- **Bandwidth (1080p30, JPEG 10:1):** 6,220,800 B raw / 622,080 B JPEG per frame; 149.299 Mbit/s per camera; 1.194 Gbit/s for 8 cameras; on a 10 Mbit/s link, transfer 497.664 ms and round trip 562.664 ms vs 33 ms local (17.05×); raw round trip 5,041.64 ms (152.78×).
- **Energy (illustrative):** 10,000 mAh at 3.7 V = 37 Wh; 3 W continuous = 12.3 h; 10% duty average 0.345 W → 107.2 h (4.47 days).
- **Worksheet:** warehouse 7/10 edge; crop 8/10 edge; clinic 5/10 hybrid; archive 0/10 cloud.

Demo 2 (all values reproduced in `artifacts/pipeline_readiness.json`):

- **Calibration plan:** 300 training-split images, 30 per class for 10 classes, seed 42; within the 100–1,000 guidance. 32×32 set: 921,600 B raw / 3,686,400 B float32 = 3.516 MiB; 640×640 set: 368,640,000 B raw / 1,474,560,000 B float32 = 1,406.250 MiB.
- **Operator audit:** Profile A (TinyCNN-MNIST) 10/10 = 100.00% NPU-eligible; Profile B (illustrative Detector-320) 10/12 = 83.33% with risky `GridSample` and `NonMaxSuppression`; Profile B after fixes 10/10 = 100.00%.
- **Fallback cost:** clean profile median 18.0 ms / p95 21.5 ms; +13.0 ms fallback (6.0 + 4.0 + 2 × 1.5) → inference 31.0/34.5 ms; end-to-end 39.0/42.5 ms → 25.64/23.53 FPS (clean: 38.46/33.90 FPS).
- **Benchmark simulator (seed 42; synthetic, not SG2002 hardware):** naive first-10 mean 34.241 ms → 29.20 FPS; steady median 18.042 ms → 55.43 FPS; p95 19.490 ms → 51.31 FPS; p99 30.161 ms → 33.16 FPS; 37/1,000 frames exceed 25.333 ms (3.70%); end-to-end (+8 ms) median 26.042 ms (38.40 FPS), p95 27.490 ms (36.38), p99 38.161 ms (26.20).
- **Soak plan:** 30 minutes at 30 FPS = 54,000 frames.
- **Readiness gates:** A 5/5 READY; B 4/5 NOT READY; B_fixed 5/5 READY.

## Artifacts

| File | Size (bytes) | Description |
|---|---:|---|
| `artifacts/edge_budget_results.json` | 14,673 | Demo 1 numbers: models, memory, latency, bandwidth, energy, worksheet |
| `artifacts/memory_budget_chart.png` | 98,015 | Two-panel chart for Demo 1 (Matplotlib) |
| `artifacts/pipeline_readiness.json` | 10,960 | Demo 2 numbers: stages, audit, calibration, simulator, fallback, gates |

Re-running Demo 1 updates the JSON and chart deterministically. Re-running Demo 2 updates the JSON; the simulator is seeded (`SEED = 42`) so the timing statistics are reproducible on NumPy 1.26.4.

## What is a planning estimate and what is measured?

- **Computed exactly from specs:** parameter counts, weight bytes, MACs/FLOPs, peak floors, frame budgets, memory arithmetic, transfer times, energy arithmetic, calibration sizes, operator coverage, readiness gates.
- **Illustrative planning assumptions (not hardware measurements):** 120 MiB working budget reserves; activation estimate (2 × largest feature map); 8 ms capture/pre/post overhead; 33 ms edge local path; the 18.0/21.5 ms NPU profile and +13.0 ms fallback costs; the 300-image calibration design; the benchmark simulator; the 37 Wh / 0.345 W energy example; the illustrative Detector-D spec.
- **Not measured here:** SG2002 NPU latency, on-board memory, thermal behavior, ONNX export, TPU-MLIR compilation, or `cviruntime` execution. Weeks 8–10 measure those. No CPU latency in this module predicts the SG2002 NPU.

## Notes and troubleshooting

- **Matplotlib warning about `Axes3D`**: the environment may print a harmless warning when Matplotlib imports; Demo 1 filters that specific message. The chart works headless with the `Agg` backend.
- **`ModuleNotFoundError: numpy` or `matplotlib` in Jupyter**: the notebook kernel is not the environment where `requirements.txt` was installed. Install into that environment or register it as a kernel.
- **Notebook run from another directory**: the notebook searches the current directory and its `demos/` child. Run from the module root or from `demos/`.
- **Chart skipped**: Matplotlib is optional. If it is not installed, Demo 1 writes the JSON and prints "chart skipped".
- **Do not treat the simulator as a measurement**: the timing distribution in Demo 2 is synthetic and exists to teach the benchmark protocol. Report real board numbers only from Week 10 onward.
- **Determinism**: the simulator uses `numpy.random.default_rng(42)`; exact statistics assume NumPy 1.26.4. Other NumPy versions may produce slightly different synthetic values, but the model, memory, and latency arithmetic is exact.

## Related

- `lessons/session-1.md`, `lessons/session-2.md` — full teaching content
- `exercises/` — three practice notebooks with executed solutions
- `assignment/assignment.md` — Edge Deployment Feasibility Brief
- `references.md` — verified sources for hardware and toolchain facts
