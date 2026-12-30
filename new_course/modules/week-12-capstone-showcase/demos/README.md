# Week 12 Demos — Integration Simulation and Benchmark Reporting

Two executed notebooks support the capstone studio. Both are **host-only**: no
LicheeRV Nano, no `.cvimodel`, and no SG2002 NPU is involved. All synthetic and
simulator values are clearly labelled.

```
Demo 1: synthetic frame -> preprocess -> parity -> ONNX Runtime -> postprocess
        -> output/action -> latency capture -> 10 pass/fail integration checks
Demo 2: illustrative benchmark CSV -> mean/P50/P95/P99, FPS, accuracy delta (pp),
        memory/thermal summary -> Markdown report section + 4-panel chart
```

## Files

| File | What it does |
|---|---|
| `week12_demo_1_integration_checklist_and_simulator.ipynb` | Runs the six-stage integration contract on a laptop with ONNX Runtime (FP32 ONNX stand-in for `.cvimodel` + `cviruntime`), checks numeric preprocessing parity and a negative control, captures latency, prints ten pass/fail checks, writes a JSON run record and a latency chart |
| `week12_demo_2_benchmark_report_generator.ipynb` | Validates a clearly labelled illustrative benchmark log, computes mean/P50/P95/P99, FPS, accuracy delta in percentage points, memory/thermal summaries, and generates a Markdown benchmark report section plus a 2×2 chart |
| `generate_illustrative_assets.py` | Deterministically regenerates the synthetic frame, illustrative log, and accuracy summary (seeds fixed) |
| `artifacts/` | Shipped model, synthetic inputs, illustrative CSVs, and executed demo outputs (see [Artifacts](#artifacts)) |

## Setup

```bash
cd modules/week-12-capstone-showcase
python -m pip install -r requirements.txt
```

Tested stack: Python 3.12, NumPy 1.26.4, Matplotlib 3.10.9, pandas 3.0.5, ONNX
Runtime 1.20.1, OpenCV 4.6.0. Jupyter kernel: `coursevenv`. No GPU required.

Headless execution (optional):

```bash
jupyter nbconvert --to notebook --execute \
  demos/week12_demo_1_integration_checklist_and_simulator.ipynb --inplace
jupyter nbconvert --to notebook --execute \
  demos/week12_demo_2_benchmark_report_generator.ipynb --inplace
```

The notebooks resolve `artifacts/` relative to their own folder and work when run
from `demos/` or from the module root. No absolute paths are stored.

## What is real and what is synthetic

| Content | Source | Evidence label |
|---|---|---|
| `sample_frame_7.png` | Drawn by code (seed 42), 64×64 grayscale digit-7-like stroke | Synthetic sample (not a camera capture) |
| `tinycnn_fp32.onnx` | Copy of the Week 8 reference artifact (425,503 B, input `(1,1,28,28)`, output `(1,10)`) | Host model for simulation |
| Demo 1 timings | Laptop CPU, ONNX Runtime, single thread | `HOST-SIMULATED` (machine-dependent) |
| `illustrative_benchmark_log.csv` | Synthetic 20 warm-up + 300 timed samples over a 600 s soak | `SYNTHETIC-ILLUSTRATIVE` |
| `illustrative_accuracy_summary.csv` | Verified Week 9 host/TPU-simulator subset: 1,956/2,000 and 1,955/2,000 | `VERIFIED-WEEK9-SIMULATOR (not board)` |
| Week 9 facts referenced in prose | `tinycnn_cv181x_int8.cvimodel` 111,984 B; BF16 217,624 B; 97.75% vs 97.80% on 2,000 images (−0.05 pp) | TPU simulator / compiler output, **not board** |

Nothing in this folder is an on-board measurement.

## How to run

Recommended: `jupyter lab` from the module root and run each notebook top to bottom.

1. `demos/week12_demo_1_integration_checklist_and_simulator.ipynb` — about 1–2 s.
2. `demos/week12_demo_2_benchmark_report_generator.ipynb` — about 1–2 s.

If the illustrative CSVs are edited or missing, regenerate them deterministically:

```bash
python demos/generate_illustrative_assets.py
```

## Expected outputs (executed reference run)

### Demo 1

- Synthetic frame: shape `(64, 64)`, dtype `uint8`, drawn label 7; preview displayed.
- Preprocess tensor: `(1, 1, 28, 28)` float32, finite, range about `[-0.36, 2.62]`.
- Parity:
  - pipeline vs float64 reference: **2.384 × 10⁻⁷** (PASS at ≤ 1e-5);
  - host vs TPU-MLIR mean/scale `(p − 33.3285) × 0.012728233`: **2.384 × 10⁻⁷** (PASS);
  - negative control (raw 0–255 pixels): **236.382** (correctly rejected).
- Model: `tinycnn_fp32.onnx` 425,503 bytes; input `'input'` `[1, 1, 28, 28]`; output
  `'logits'` `[1, 10]`; load time about 2.11 ms (host).
- Latency (host, 20 warm-up + 100 timed, single thread, machine-dependent):
  mean **0.0230 ms**, P50 **0.0229 ms**, P95 **0.0236 ms**, P99 **0.0261 ms**,
  FPS from mean about **43,431**.
- Postprocess: label **7**, confidence **0.9722**, action `ACCEPT_LABEL`.
- Integration checks: **10/10 PASS**; run record tagged
  `evidence_type: "host_simulated"`, `not_board_measurement: true`.
- Artifacts written: `artifacts/host_sim_latency_log.csv` (120 rows),
  `artifacts/host_sim_run.json`, `artifacts/host_sim_latency_chart.png`.

Host latency values vary between runs and machines; do not compare them with board
numbers or treat them as canonical.

### Demo 2

- Log: 320 rows × 8 columns; 20 warm-up + 300 timed; evidence label
  `SYNTHETIC-ILLUSTRATIVE`; timed elapsed 2–600 s (10 minutes).
- Warm-up mean (excluded): 19.417 ms.
- Inference latency (ms): mean **19.489**, P50 **19.279**, P95 **19.995**,
  P99 **25.081**, min 18.262, max 28.842; FPS from mean **51.31**.
- End-to-end latency (ms): mean **24.818**, P50 **24.606**, P95 **25.877**,
  P99 **30.526**, min 23.378, max 34.002; FPS from mean **40.29**.
- 3 samples above P99; max 28.842 ms (inference).
- Accuracy: FP32 **97.80%** (1,956/2,000) vs INT8 **97.75%** (1,955/2,000);
  delta **−0.05 percentage points**; relative **−0.05%**; 1 image; 0.05 pp per image.
- Memory: min **61.1** MiB, mean **65.3** MiB, max **66.9** MiB = **26.1%** of 256 MiB.
- Temperature: start **42.2 °C**, end **60.2 °C**, max **60.6 °C**, mean **56.3 °C**,
  rise **+18.0 °C** over 600 s.
- Budget check: end-to-end mean 24.818 ms and P99 30.526 ms fit the 33.3 ms budget
  for 30 FPS; the end-to-end max 34.002 ms exceeds it.
- Artifacts written: `artifacts/benchmark_report_section.md`,
  `artifacts/benchmark_chart.png` (2×2 panels: latency histogram, latency over soak,
  temperature, memory).

## Artifacts

| File | Size (bytes) | Description |
|---|---:|---|
| `artifacts/tinycnn_fp32.onnx` | 425,503 | Week 8 TinyCNN FP32 ONNX (host-simulator stand-in) |
| `artifacts/sample_frame_7.png` | 2,970 | Synthetic 64×64 grayscale frame (seed 42) |
| `artifacts/illustrative_benchmark_log.csv` | 21,943 | 20 warm-up + 300 timed synthetic rows, tagged `SYNTHETIC-ILLUSTRATIVE` |
| `artifacts/illustrative_accuracy_summary.csv` | 401 | Verified Week 9 simulator accuracy rows (2,000 images), tagged not-board |
| `artifacts/host_sim_run.json` | 5,294 | Demo 1 run record, checks, parity, host latency, evidence tag |
| `artifacts/host_sim_latency_log.csv` | 4,360 | Demo 1 per-run host latencies (120 rows) |
| `artifacts/host_sim_latency_chart.png` | 44,047 | Demo 1 latency histogram with P50/P95/P99 |
| `artifacts/benchmark_report_section.md` | 3,122 | Demo 2 generated Markdown report section |
| `artifacts/benchmark_chart.png` | 236,439 | Demo 2 2×2 chart, titled with the synthetic label |

The two executed notebooks are saved with outputs: Demo 1 is about 107 KB and Demo 2
about 351 KB (the chart image is embedded in the notebook output).

## Notes and troubleshooting

- `WARNING:root:...` or a Matplotlib `Unable to import Axes3D` warning may appear in
  other environments; the notebooks filter that specific warning and use the
  `FigureCanvasAgg` object API so saving works headless.
- The TinyCNN model accepts exactly `(1, 1, 28, 28)` float32; feeding `(28, 28)` or a
  batch > 1 raises `INVALID_ARGUMENT`.
- Latency numbers change with CPU, load, and thread settings. The protocol (warm-up,
  n, batch 1, fixed input, thread count) is the reproducible part; report your own
  figures with conditions.
- If `generate_illustrative_assets.py` is rerun, the CSVs and PNG are regenerated
  byte-identically (fixed seeds); re-run Demo 2 afterwards so the generated report
  matches.

## Related

- `lessons/session-1.md` §5–6 — integration contract, parity, benchmark protocol,
  worked example.
- `instructor-guide.md` §6 — demo specification and reference results.
- `exercises/` — Exercise 2 practises the Demo 2 analysis on a different synthetic CSV.
- `capstone/starter-code/` — a runnable host simulator and a board-runner skeleton.
