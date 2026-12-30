# Week 10 Quiz — Running Inference on the LicheeRV Nano

**Course:** From Scratch to Edge AI (12 weeks)
**Week:** 10 of 12
**Time:** 30 minutes
**Total:** 30 points
**Work mode:** Individual, closed-book

**Materials:** This question paper and a basic calculator. No notes, textbooks, or
internet access.

## Instructions

- Answer **all** questions. Part A is worth 10 points, Part B 10 points, and Part C
  10 points.
- **Part A:** Each question has exactly one correct option (A–D). Write the letter of
  the best answer.
- **Part B:** Answer in 2–4 sentences or bullet points. Use course terminology; a small
  table or labelled sketch is acceptable where it helps.
- **Part C:** Show the formula, the substitution, the units, and the final answer.
  Carry full precision until the final rounding step; round latencies to 2 decimals,
  FPS to 1 decimal, and percentages to 1 decimal unless told otherwise.
- A formula sheet is provided below. No other formulas are required.
- Suggested pace: Part A about 6 minutes, Part B about 14 minutes, Part C about
  10 minutes.

## Learning objectives assessed

- **LO1** — Identify LicheeRV Nano hardware, variants, and revision limits, and bring
  the board up.
- **LO2** — Explain the `cviruntime` lifecycle and run a C runner.
- **LO3** — Verify the TinyCNN input contract and preprocessing parity.
- **LO4** — Measure latency with warm-up, repeated runs, and mean/P50/P95/P99.
- **LO5** — Record memory and thermal/soak observations.
- **LO6** — Describe camera capture options, pixel formats, and colour order.
- **LO7** — Diagnose common bring-up and runtime failures.
- **LO8** — Produce an on-device inference and benchmark report (assignment; items A7
  and B3 also touch the target-side contract).

---

## Part A — Multiple choice (10 × 1 = 10 points)

**A1.** Which statement matches the LicheeRV Nano / SG2002 specification on the Sipeed wiki?

- A. 1 TOPS INT8 NPU with BF16 support; 256 MiB DDR3; a pin-selectable 1 GHz RISC-V C906 or Arm Cortex-A53 big core and a 700 MHz C906 coprocessor.
- B. 0.5 TOPS FP32 NPU; 512 MiB LPDDR4; a fixed 1 GHz Arm Cortex-A53.
- C. 1 TOPS FP16-only NPU; 128 MiB DDR3; a 1 GHz RISC-V C906 only.
- D. 4 TOPS INT8 NPU; 1 GiB DDR3; dual Arm Cortex-A72 cores.

**A2.** You are about to benchmark a board whose PCB silkscreen reads **70405**. Which
statement is correct?

- A. It is a production 1 TOPS board with fully optimized WiFi; no special note is needed.
- B. It is a beta board limited to 0.5 TOPS NPU operation, and its WiFi was not fully optimized.
- C. It is limited to 0.5 TOPS only when running Debian; the Buildroot image gets 1 TOPS.
- D. It is limited to 0.5 TOPS only when a camera is attached.

**A3.** Which serial-console setting does the Sipeed peripheral wiki document for UART0?

- A. GND, A16 (TX), A17 (RX), 115200 baud.
- B. GND, A16 (RX), A17 (TX), 9600 baud.
- C. USB-C VBUS, D+, D−, 57600 baud.
- D. SPI header pins at 115200 baud.

**A4.** Which sequence matches the `cviruntime` C API lifecycle in `cviruntime.h`?

- A. Register → Forward → GetInputOutputTensors → fill input → Cleanup
- B. Register → GetInputOutputTensors → fill input → Forward → read output → Cleanup
- C. GetInputOutputTensors → Register → Forward → Cleanup → fill input
- D. Register → fill input → Cleanup → Forward → read output

**A5.** A student's runner prints `CVI_NN_RegisterModel failed` with a non-zero error.
Which is the **best first check**?

- A. Recompile the runner with `-O3`.
- B. Check the model path, file name/case, permissions, and file size (111,984 bytes for the INT8 TinyCNN model).
- C. Reduce the camera resolution.
- D. Replace the USB-C cable.

**A6.** Which tensor matches the verified TinyCNN cvimodel input contract?

- A. `float32`, shape `(1, 1, 28, 28)`, values `(p/255 - 0.1307) / 0.3081`.
- B. `uint8`, shape `(28, 28, 1)`, raw 0–255 pixel values.
- C. `float32`, shape `(1, 3, 28, 28)`, values `(p - 0.5) / 0.5`.
- D. `int8`, shape `(1, 1, 28, 28)`, values `p / 255`.

**A7.** In the Week 9 TPU-simulator evaluation on the **first 200** MNIST images, what was
reported for normalized inputs versus raw 0–255 pixels?

- A. 99.5% normalized; 94.5% raw 0–255.
- B. 94.5% normalized; 99.5% raw 0–255.
- C. 97.75% normalized; 97.80% raw 0–255.
- D. 99.5% for both.

**A8.** Which latency-benchmark protocol is the most defensible for a report?

- A. Run once; report the best latency.
- B. Time 300 runs immediately after loading the model, with no warm-up; report the mean only.
- C. Warm up 20 runs, time 300 runs at batch 1, and report mean, P50, P95, and P99 with the board/image/model conditions.
- D. Run batch 32 and divide the total by 32 to get batch-1 latency.

**A9.** A 30-minute soak shows block means of 18.2, 19.1, and 20.6 ms while temperature
rises from 45 °C to 68 °C. What is the best interpretation and report?

- A. Report only the first block; the later blocks are noise.
- B. Average all runs into one mean and omit the temperature.
- C. Report the block drift and temperature change as consistent with thermal throttling, check cooling/demo/power, and rerun cooled.
- D. Conclude that the NPU is broken and replace the board immediately.

**A10.** OpenCV `imread` and `VideoCapture.read` return **BGR** frames. A 3-channel model
was trained on **RGB**. What must you do before preprocessing?

- A. Nothing; BGR and RGB are the same thing.
- B. Convert BGR to RGB with `cv2.cvtColor`.
- C. Convert RGB to BGR, because OpenCV expects RGB.
- D. Convert to YUV NV21 and feed that directly as RGB.

---

## Part B — Short answer (5 × 2 = 10 points)

**B1.** List the first four bring-up steps in a safe order (before benchmarking), and
explain why the revision check comes before any latency measurement.

**B2.** Explain the roles of `CVI_NN_RegisterModel`, `CVI_NN_GetInputOutputTensors`,
`CVI_NN_Forward`, and `CVI_NN_CleanupModel` in one model's lifecycle, including when
memory is allocated and freed.

**B3.** Why must preprocessing parity hold across training/calibration, the compiled
cvimodel, and the board runtime? Give one concrete check you would run before trusting
board predictions.

**B4.** Define mean, P50, P95, and P99 for a latency series, and explain why reporting
only the mean is risky when deciding whether a pipeline fits a frame period.

**B5.** For each scenario, name the likely cause and one check or fix:

- (a) The board reboots during a long NPU benchmark.
- (b) The runner registers the model successfully, but `CVI_NN_Forward` fails while the stock camera demo is running.

---

## Part C — Calculations (2 × 5 = 10 points)

**C1.** A **serial** camera-to-output pipeline has these stage means:

| Stage | Mean (ms) |
|---|---:|
| capture | 11.2 |
| preprocess | 6.4 |
| inference | 9.8 |
| postprocess | 1.1 |
| output | 1.5 |

The camera target is **30 fps**.

**(a)** (2.5 points) Compute the total pipeline latency (mean), the frame period, the
utilisation of the frame period, and the headroom. Show formulas and units.

**(b)** (1 point) Compute the maximum serial throughput in frames per second.

**(c)** (1.5 points) Suppose inference latency doubles and all other stages stay the
same. Compute the new total latency. Does it fit the 30 fps budget? If not, by how many
milliseconds does it overrun, and what is the new maximum serial throughput?

**C2.** A benchmark logs **300** timed runs (after warm-up) with mean **2.90 ms**,
P50 **2.80 ms**, P95 **3.60 ms**, and P99 **4.40 ms**. The camera target is **30 fps**.

**(a)** (1.5 points) Compute FPS from the mean and FPS from P50.

**(b)** (1.5 points) For a 30 fps frame period, compute the percentage of the budget
used by the mean and by P95, and state whether P95 fits.

**(c)** (2 points) Preprocessing takes 6.0 ms and postprocessing takes 1.0 ms, both
serial with inference. Compute the end-to-end mean latency, the end-to-end mean FPS, and
the percentage of the 30 fps frame period used by the end-to-end mean.

---

## Formula sheet (provided)

```text
Frame period
  period_ms = 1000 / target_fps

Throughput at batch 1
  FPS = 1000 / latency_ms

Frame budget
  utilisation_percent = 100 × latency_ms / period_ms
  headroom_ms = period_ms - latency_ms

Serial pipeline
  total_ms = sum(stage_mean_ms)
  max_serial_fps = 1000 / total_ms

Ideal overlapped pipeline
  throughput_fps ≈ 1000 / max(stage_mean_ms)
  single-frame latency remains the sum of stage latencies

Percentiles
  P50 = median; P95 is the value at or below which 95% of runs fall;
  P99 likewise. Linear interpolation between order statistics is acceptable.

TinyCNN normalisation
  x = (p / 255 - 0.1307) / 0.3081      (p in 0..255, float32, CHW)

Round latencies to 2 decimals, FPS to 1 decimal, percentages to 1 decimal.
```

---

*Answer key (separate file): explanations, worked steps, LO map, marking guidance.*
