# Week 10 Quiz — Answer Key and Marking Guidance

**Course:** From Scratch to Edge AI (12 weeks)
**Week:** 10 of 12
**Total:** 30 points
**Quiz duration:** 30 minutes, individual, closed-book

This key gives the expected answer, the reasoning, the learning-objective (LO) map, and
marking guidance. Part A is 1 point per item (no partial credit). Part B is 2 points
per item; award 1 point for a partially correct answer that shows the right concept but
misses one required element. Part C is marked per sub-part as shown; carry marks for
correct method even if an earlier arithmetic slip propagates, and award full marks for
answers rounded as instructed (latencies 2 decimals, FPS 1 decimal, percentages 1
decimal).

---

## Part A — Multiple choice (10 × 1 = 10 points)

| Item | Answer | LO | Why |
|---|---|---|---|
| A1 | **A** | LO1 | Sipeed wiki: SG2002 has a 1 TOPS INT8 NPU with BF16 support, 256 MiB (2 Gbit) DDR3, a pin-selectable 1 GHz C906/A53 big core, and a 700 MHz C906 coprocessor. B, C, and D misstate the NPU, memory, or cores. |
| A2 | **B** | LO1 | Sipeed wiki: beta PCB 70405 is limited to 0.5 TOPS and does not guarantee stability at 1.0 TOPS; beta WiFi was not fully optimized and is slower. |
| A3 | **A** | LO1 | Peripheral wiki: UART0 is GND, A16 (TX), A17 (RX) at 115200 baud. It is also on SBU1/SBU2 of USB-C with an adapter. |
| A4 | **B** | LO2 | `cviruntime.h` lifecycle: RegisterModel → GetInputOutputTensors → fill inputs[0] → Forward → read outputs → CleanupModel. GetInputOutputTensors must precede Forward. |
| A5 | **B** | LO7 | A registration failure usually means the model path, case, permissions, or file contents are wrong. For the Week 9 TinyCNN INT8 model, the file is 111,984 bytes. Recompiling, reducing camera resolution, or swapping the cable does not address the failure. |
| A6 | **A** | LO3 | Verified Week 9 input contract: FP32, `[1, 1, 28, 28]`, `(p/255 - 0.1307)/0.3081`. The model is grayscale; ONNX output is `logits` `[1, 10]`, while the cvimodel runtime output is `logits_Gemm_f32` `[1, 10, 1, 1]` (count 10). |
| A7 | **A** | LO3/LO8 | Week 9 TPU simulator on the first 200 images: 99.5% normalized vs 94.5% raw 0–255. 97.75% vs 97.80% are the 2,000-image results; C swaps the normalization direction; D denies the raw-input drop. |
| A8 | **C** | LO4 | Warm-up ≥ 20, ≥ 300 timed runs, batch 1, report mean/P50/P95/P99 with conditions. A cherry-picks; B omits warm-up and tail; D uses a different batch size. |
| A9 | **C** | LO5 | Rising block means with rising temperature is consistent with thermal throttling. Report drift and temperature, check cooling, stock demo, and power, rerun cooled. Do not discard the tail or average it away. |
| A10 | **B** | LO6 | OpenCV returns BGR; an RGB model needs `cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)` (or `COLOR_BGR2RGB`). Skipping it silently swaps channels. For a grayscale model, `COLOR_BGR2GRAY` is correct for BGR input. |

---

## Part B — Short answer (5 × 2 = 10 points)

### B1. First four bring-up steps and reason for revision check (LO1)

**Expected answer (2 points):**

1. Verify the board revision, variant, and camera SKU.
2. Download and decompress the OS image (`.xz`).
3. Write the image to the microSD card (`dd` / Rufus / Win32 Disk Imager).
4. Power the board and connect the serial console (then log in; network/SSH follows).

**Why revision first:** revision 70405 is limited to 0.5 TOPS and its stability at
1.0 TOPS is not guaranteed; beta WiFi is also slower. You must know which hardware you
measured before interpreting latency or stability, and you must record the revision in
the report. A 1 TOPS revision is expected for production units.

**Marking:** 1.5 points for a safe order (accept image download+decompress combined, and
accept network/SSH as step 4 if power/serial precedes it); 0.5 points for the reason.
Award 1 point if the order is mostly right but one early dependency is inverted, plus
the reason. **No credit for benchmarking before disabling the stock demo** in an answer
that claims a clean latency measurement.

### B2. cviruntime lifecycle and memory (LO2)

**Expected answer (2 points):**

- `CVI_NN_RegisterModel` loads the `.cvimodel`, returns an opaque `CVI_MODEL_HANDLE`,
  and allocates ION memory for weights and command buffers.
- `CVI_NN_GetInputOutputTensors` returns input/output `CVI_TENSOR` arrays and counts,
  allocates the tensor I/O buffers, and must be called before `CVI_NN_Forward`.
- `CVI_NN_Forward` executes the NPU graph using the filled inputs and fills outputs.
- `CVI_NN_CleanupModel` decrements the model reference count and frees the model and
  its resources when it reaches zero.
- Register/fetch once, forward many times, clean up once; do not register per frame.

**Marking:** 0.5 per correct function role (four functions), with the “must precede
Forward” and “free/once” points folded into the relevant roles. 2 points if all four are
correct and the memory allocation/free timing is clear; 1 point if two or three roles
are correct or memory is not mentioned.

### B3. Why preprocessing parity matters and one concrete check (LO3)

**Expected answer (2 points):**

- Training/calibration, the compile-time declaration (TPU-MLIR mean/scale/pixel format),
  and runtime preprocessing must agree on crop/resize, colour, dtype, layout, and
  statistics. If they differ, the NPU still runs and returns logits, but they are the
  wrong logits. For TinyCNN, the contract is `(p/255 - 0.1307)/0.3081`, float32
  `(1,1,28,28)`, grayscale.
- Concrete check: take one known frame, preprocess it on the host and board path, and
  compare the float32 tensors (max abs diff ≤ `1e-6` for an exact path); compare
  logits/top-1 with the host; verify the runner's `INPUT` line (FP32, count 784,
  `[1,1,28,28]`). Alternatively evaluate a held-out subset and compare `correct/total`.
- Supporting number: Week 9 simulator 99.5% normalized vs 94.5% raw on the first 200
  images; Demo 1 host 99.50% correct contract vs 98.00% raw, 96.00% `/255` only, 74.00%
  wrong stats, 10.50% transpose, 40.50% flip.

**Marking:** 1 point for the principle (three places must agree; failure is silent
wrong logits); 1 point for a concrete, executable check with an expected comparison.
Accept either the tensor-parity check or a held-out accuracy check, but prefer an input
or logits comparison before accuracy. A vague “make sure preprocessing is the same”
without a check earns at most 1 point.

### B4. Mean, P50, P95, P99 and risk of mean-only reporting (LO4)

**Expected answer (2 points):**

- **Mean:** arithmetic average of the timed runs; sensitive to outliers.
- **P50:** median; half the runs are at or below it.
- **P95:** value at or below which 95% of runs fall (5% are slower).
- **P99:** value at or below which 99% of runs fall.
- Reporting only the mean hides the slow tail. A pipeline can fit the frame period on
  the mean (for example, 12.4 ms of a 33.33 ms period) while P95/P99 approaches or
  exceeds the period, causing missed deadlines. Mean is also easily inflated by a few
  slow runs.

**Marking:** 1 point for correct definitions of all four (0.25 each); 1 point for a
correct tail/budget argument. **Award 0** for the definitions if P95 is described as
“95% of runs are slower” (the inverse). Accept “P95 is the 95th percentile”.

### B5. Two troubleshooting scenarios (LO7)

**Expected answer (2 points, 1 per scenario):**

- **(a) Reboots during NPU benchmark:** likely under-voltage / inadequate USB-C supply
  or cable. Check: use a stable 5 V USB-C supply and a short good cable; disconnect
  camera/display for isolation; watch for reboots under load. Under-voltage looks like
  a crash, not a slow run.
- **(b) Register works, Forward fails while stock camera demo runs:** likely the stock
  demo or AI stack holds the TPU/ION resources. On LicheeRV Nano, its `/etc/rc.local`
  launches `/opt/stress-test/stress-test-all.sh`; clear `/etc/rc.local`, reboot, and
  rerun (with expected privileges/root). On reCamera the documented stop is
  `sudo /etc/init.d/S93sscma-supervisor stop`. On a quiet system, Forward should
  complete.

**Marking:** each scenario 1 point: 0.5 cause, 0.5 check/fix. Do not accept
“reinstall the OS” alone, or thermal throttling for (a) without noting that reboots are
power, not throttling. For (b), accept the reCamera supervisor command clearly labelled
as a different board/image, or the LicheeRV `rc.local` fix.

---

## Part C — Calculations (2 × 5 = 10 points)

### C1. Serial pipeline budget at 30 fps (LO4)

Stage means: capture 11.2, preprocess 6.4, inference 9.8, postprocess 1.1, output 1.5 ms.

**(a) Total, period, utilisation, headroom (2.5 points).**

```text
total = 11.2 + 6.4 + 9.8 + 1.1 + 1.5 = 30.0 ms
period = 1000 / 30 = 33.333... ms -> 33.33 ms
utilisation = 100 × 30.0 / 33.333... = 90.0%
headroom = 33.333... - 30.0 = 3.333... ms -> 3.33 ms
```

Marking: 0.75 for total with units; 0.5 for period; 0.75 for utilisation; 0.5 for
headroom. Accept exact fractions (`100/3` ms) if rounded consistently.

**(b) Maximum serial throughput (1 point).**

```text
max_serial_fps = 1000 / 30.0 = 33.333... -> 33.3 fps
```

Marking: 0.5 formula, 0.5 result with unit. Accept 33.3 or 33.33.

**(c) Inference doubles (1.5 points).**

```text
new inference = 2 × 9.8 = 19.6 ms
new total = 30.0 + 9.8 = 39.8 ms
overrun = 39.8 - 33.333... = 6.466... ms -> 6.47 ms   (does NOT fit 30 fps)
new max serial fps = 1000 / 39.8 = 25.125... -> 25.1 fps
```

Marking: 0.5 for new total; 0.5 for correct “does not fit” and overrun 6.47 ms (accept
6.47 or 6.5 with working); 0.5 for 25.1 fps. A student who computes only
`1000/39.8 = 25.1` and says it does not fit gets the fit mark if the comparison to
33.33 ms is shown.

### C2. Log summary and end-to-end budget (LO4, LO8)

Given n = 300, mean 2.90 ms, P50 2.80 ms, P95 3.60 ms, P99 4.40 ms; target 30 fps.

**(a) FPS from mean and P50 (1.5 points).**

```text
FPS_mean = 1000 / 2.90 = 344.827... -> 344.8 fps
FPS_P50  = 1000 / 2.80 = 357.142... -> 357.1 fps
```

Marking: 0.75 each. Units required (fps).

**(b) 30 fps budget for mean and P95 (1.5 points).**

```text
period = 1000 / 30 = 33.333... ms
mean utilisation = 100 × 2.90 / 33.333... = 8.7%
P95 utilisation  = 100 × 3.60 / 33.333... = 10.8%
P95 fits: 3.60 ms <= 33.33 ms  -> yes
```

Marking: 0.5 for period; 0.5 for both utilisation values; 0.5 for “P95 fits” with the
comparison. Accept 8.7% and 10.8% (or 8.70/10.80).

**(c) End-to-end with 6.0 ms preprocess + 1.0 ms postprocess (2 points).**

```text
end_to_end_mean = 6.0 + 2.90 + 1.0 = 9.90 ms
end_to_end_fps  = 1000 / 9.90 = 101.010... -> 101.0 fps
utilisation     = 100 × 9.90 / 33.333... = 29.7%
```

Marking: 0.75 for 9.90 ms; 0.5 for 101.0 fps; 0.75 for 29.7%. A student who adds the
mean of the paired stages only to P95 or mixes stages should lose the arithmetic mark
for that sub-part but can keep method marks where the formula is right.

---

## LO → item → points map

| LO | Items | Points |
|---|---|---:|
| LO1 Hardware, variants, revision, bring-up | A1, A2, A3, B1 | 5 |
| LO2 cviruntime lifecycle and runner | A4, B2 | 3 |
| LO3 Preprocessing contract and parity | A6, A7, B3 | 4 |
| LO4 Latency metrics and protocol | A8, B4, C1, C2 | 13 |
| LO5 Memory, thermal, soak | A9 | 1 |
| LO6 Camera capture and colour formats | A10 | 1 |
| LO7 Troubleshooting | A5, B5 | 3 |
| LO8 Benchmark report and target-side contract | A7 (shared), B3 (shared), C2 | — (shared) |

Points sum to 30 across the distinct items: 10 (A) + 10 (B) + 10 (C). A7 and B3 also
support LO8; the Week 10 assignment assesses LO1–LO8 in depth (especially LO5 memory,
thermal and soak observations and LO8 report quality).

## Marking summary

| Part | Items | Points | Marking style |
|---|---|---:|---|
| A | A1–A10 | 10 | 1 point each, correct letter only |
| B | B1–B5 | 10 | 2 points each; award partial per key |
| C | C1–C2 | 10 | per sub-part; method marks for correct formulas |
| **Total** | | **30** | |

Suggested grade bands (for instructor use only): 27–30 excellent; 22–26 proficient;
16–21 developing; below 16 needs review of Session 1 and Session 2 material.

## Common errors to watch for

- **A4/A5 confusion:** thinking `Forward` can run before `GetInputOutputTensors`, or that
  registration failure is a power issue.
- **A7:** quoting the 2,000-image 97.75%/97.80% figures for the first-200 experiment.
- **B4:** inverting P95 (“95% are slower”).
- **C1(b):** reporting milliseconds instead of fps, or using the frame period instead of
  the pipeline total.
- **C1(c):** subtracting 9.8 from 39.8 instead of adding it to 30.0, or saying 39.8 fits
  because 39.8/33.33 rounds to 1.2 (it exceeds the period).
- **C2(c):** adding preprocess/postprocess to FPS instead of ms; dividing 1000 by 9.9
  then treating the result as a percentage.
