## Benchmark results (illustrative host profile — not on-device)

> **Evidence labels.** Latency, end-to-end, memory, and thermal values below are from a **synthetic illustrative log** (`illustrative_benchmark_log.csv`, every row tagged `SYNTHETIC-ILLUSTRATIVE`). They are **not** LicheeRV Nano measurements. Accuracy values reproduce the **verified Week 9 host/TPU-simulator subset** (`illustrative_accuracy_summary.csv`, 2,000 MNIST test images, tagged `VERIFIED-WEEK9-SIMULATOR (not board)`). No on-board claim is made.

### Protocol

- **Model:** TinyCNN, 28x28 grayscale MNIST input, batch size 1, one fixed input.
- **Warm-up:** 20 runs, excluded from statistics.
- **Timed samples:** 300 inference samples taken every 2 s across a 10-minute soak (synthetic log).
- **Statistics:** mean, P50, P95, and P99 with linear interpolation; FPS = 1000 / mean latency (ms).
- **Evidence tags:** latency/memory/thermal = `SYNTHETIC-ILLUSTRATIVE`; accuracy = `VERIFIED-WEEK9-SIMULATOR (not board)`.

### Latency and throughput (synthetic, batch 1)

| Metric | Inference latency (ms) | End-to-end latency (ms) |
|---|---:|---:|
| Mean | 19.489 | 24.818 |
| P50 | 19.279 | 24.606 |
| P95 | 19.995 | 25.877 |
| P99 | 25.081 | 30.526 |
| Min | 18.262 | 23.378 |
| Max | 28.842 | 34.002 |
| FPS from mean | 51.31 | 40.29 |

At a 30 FPS target (33.3 ms per frame), the synthetic **mean** inference latency (19.489 ms) and mean end-to-end latency (24.818 ms) are inside the budget; the end-to-end **P99** (30.526 ms) is also below 33.3 ms, but the end-to-end max (34.002 ms) is above it. Averages alone would hide that tail.

### Accuracy (verified Week 9 host/simulator subset — not board)

| Model | Images | Correct | Accuracy | Accuracy delta vs FP32 |
|---|---:|---:|---:|---:|
| TinyCNN FP32 (PyTorch, host) | 2,000 | 1,956 | 97.80% | — |
| TinyCNN INT8 .cvimodel (TPU-MLIR simulator) | 2,000 | 1,955 | 97.75% | -0.05 pp |

The INT8 model differs from FP32 by **-0.05 percentage points** (-0.05% relative), which is one image out of 2,000 (0.05 pp per image). This is the TPU simulator result from Week 9, not an on-board measurement.

### Memory and thermal (synthetic soak, 10 min)

- **Peak RSS:** min 61.1 MiB, mean 65.3 MiB, max 66.9 MiB; the max is 26.1% of 256 MiB (vendor label "256 MB").
- **SoC temperature:** start 42.2 °C, end 60.2 °C, max 60.6 °C, mean 56.3 °C; rise +18.0 °C over the soak.
- In this synthetic profile, temperature rises quickly and then plateaus; memory flattens after the first ~2 minutes. On real hardware, report the measured shape and note any throttling.

### Limitations

1. Latency, end-to-end, memory, and thermal rows are **synthetic** and must not be reported as board evidence.
2. Accuracy comes from a 2,000-image subset in the TPU simulator; on-board accuracy may differ and must be measured.
3. No camera capture, preprocessing, display, or enclosure effects are included in this log.
4. The synthetic soak covers 10 minutes; thermal throttling may appear only in longer runs.
5. Percentiles describe this sample only; report the sample count and protocol with any claim.
