# Week 7 Quiz — Answer Key and Marking Guide

**Course:** From Scratch to Edge AI (12 weeks)
**Week:** 7 — Edge AI & Hardware Foundations
**Total:** 30 points (Part A 10 · Part B 10 · Part C 10)
**Time:** 30 minutes · individual, closed-book

This key gives the correct answer, the reasoning, common errors, and a LO→item→points map. All calculations were verified in Python (see `demos/week07_support.py` and the demo/solution notebooks); rounding guidance is included so that equivalent answers receive credit.

---

## Quick answer grid — Part A

| Item | Answer | LO | Points |
|---|---|---|---:|
| A1 | B | LO1 | 1 |
| A2 | B | LO1 | 1 |
| A3 | B | LO1 | 1 |
| A4 | C | LO2 | 1 |
| A5 | B | LO3 | 1 |
| A6 | A | LO4 | 1 |
| A7 | A | LO4 | 1 |
| A8 | B | LO5 | 1 |
| A9 | B | LO7 | 1 |
| A10 | B | LO8 | 1 |

---

## Part A — Multiple choice (10 × 1 = 10 points)

**A1 — B.** Edge AI means inference happens on or near the device. It reduces network dependence and keeps data local, but compute, memory, power, and thermal limits still apply (C is wrong), and processing still takes time (D is wrong). A describes cloud-only processing.

**A2 — B.** One JPEG stream is 149.299 Mbit/s; on a 10 Mbit/s link that is `149.299 / 10 = 14.93×` — about 15× the link. Eight streams need `8 × 149.299 = 1,194.4 Mbit/s = 1.194 Gbit/s`, not 10 Mbit/s. Compression helps (raw would be 11.944 Gbit/s) but does not make the link sufficient; local filtering/edge inference is needed. A and D ignore the arithmetic; C is false.

**A3 — B.** Local processing removes the network round trip, but capture, inference, preprocessing, and post-processing still take time. In the course example, the edge path is 25 ms inference + 8 ms overhead = 33 ms — ultra-low latency, not zero latency. A is the corrected misconception from the draft material; C and D are wrong.

**A4 — C.** A CPU has a few complex cores with branch prediction and caches, suited to sequential control and general-purpose work. An NPU has dense, low-precision multiply–accumulate arrays and local SRAM for tensor operations. A swaps and misstates both; B and D misassign roles.

**A5 — B.** The SG2002 has a 1 TOPS INT8 NPU supporting BF16, 256 MiB DDR3 SiP (2 Gbit; vendor label "256 MB"), a 1 GHz big core that is pin-selectable between RISC-V Xuantie C906 and Arm Cortex-A53, and a separate 700 MHz C906 coprocessor (plus an 8051 low-power core). A is wrong because the Arm option exists; C confuses MiB with GB and TOPS; D is wrong because the big core is selectable, not a simultaneous RISC-V + Arm pair. Note also that beta PCB revision 70405 is limited to 0.5 TOPS.

**A6 — A.** `30,000,000 × 1 byte = 30,000,000 B = 30.000 MB` (decimal) and `30,000,000 / 1,048,576 = 28.610 MiB` (binary). B is the FP32 answer (`× 4`); C ignores the MB/MiB difference; D incorrectly divides by 4.

**A7 — A.** `MACs = H × W × Cout × Cin × Kh × Kw = 14 × 14 × 32 × 16 × 3 × 3 = 903,168`. C is the FLOP count (`× 2`); B is half the MACs; D is the TinyCNN first-convolution count for an unrelated shape.

**A8 — B.** End-to-end latency is inference + 8.0 ms. Median: `24.0 + 8.0 = 32.0 ms → 1000 / 32.0 = 31.25 FPS` (meets 30 FPS). p95: `28.0 + 8.0 = 36.0 ms → 1000 / 36.0 = 27.78 FPS` (misses 30 FPS because the frame period is 33.333 ms). A compares inference-only latency to the frame period and forgets overhead; C adds two latencies that are not additive; D reverses the result.

**A9 — B.** Static post-training quantization fixes weights and activation ranges using a representative calibration sample, producing the fixed-point graph that an INT8 NPU expects. A (dynamic) computes activation ranges per inference and is a CPU baseline; C (unstructured pruning) does not quantize and usually does not speed up dense hardware; D (resolution) reduces work but does not produce INT8.

**A10 — B.** Non-maximum suppression is typically post-processing and should run on the CPU outside the NPU graph. If it remains inside, it may fall back to the CPU, split the NPU graph, add boundary memory copies, and consume the latency budget. A understates the cost; C is an overreaction; D is wrong because removing NMS changes the detection output.

---

## Part B — Short answer (5 × 2 = 10 points)

**B1 — Thermal throttling and soak testing (LO2).**
*Expected answer:* Thermal throttling is the reduction of clock frequency and/or power when the chip reaches a temperature limit, to protect the device. A fanless board can sustain peak performance briefly while the heatsink/PCB is cool, then slow down under continuous load. A sustained soak test (for example, 30 minutes at the target 30 FPS) exposes that decline, along with frame drops, thermal rise, and stability problems that a short burst benchmark misses.
*Marking:* 1 point for a correct definition of throttling; 1 point for why sustained/soak testing is needed (short bursts mislead; sustained FPS/thermal/stability).

**B2 — SG2002 CPU complex and shared memory (LO3).**
*Expected answer:* The CPU complex contains (i) a 1 GHz big core that is pin-selectable as a RISC-V Xuantie C906 or an Arm Cortex-A53, (ii) a 700 MHz C906 coprocessor/minor core, and (iii) an 8051 low-power core. The 256 MiB DDR3 SiP memory is shared with Linux, the runtime, camera buffers, and activations, so the model must fit a realistic working budget (the course allows 120 MiB after reserves); this pushes designers toward INT8 quantization, smaller models, and headroom checks.
*Marking:* 1 point for naming the three classes and the pin-selectable big core; 1 point for a valid shared-memory implication (budget/headroom, not "256 MB is plenty").

**B3 — Weight size is not runtime memory (LO6).**
*Expected answer:* The 0.64 MiB figure is only the INT8 weight storage (0.636 MiB; 0.667 MB) — not the file size, which adds metadata, and not the runtime budget. At inference, memory also holds activation tensors (which grow with input size and batch), runtime/driver buffers, camera/I/O buffers, the operating system, and headroom. Activations can dominate: CIFAR10CNN's INT8 runtime estimate is 0.698 MiB (0.636 weights + 0.062 activations), and Detector-D's FP32 weights alone are 114.441 MiB but activations push the total to 139.441 MiB, over the 120 MiB budget. Answering "does it fit?" needs a peak runtime budget.
*Marking:* 1 point for at least three memory consumers besides weights; 1 point for explaining that activations scale with input and can be large, so a peak budget is needed (accept noting that 0.64 MiB is weights, not runtime). Accept any three of: activations, runtime/driver/app, OS, camera/I/O buffers, headroom, framework overhead.

**B4 — Structured vs unstructured pruning (LO7).**
*Expected answer:* With unstructured pruning, individual low-magnitude weights are removed and the surviving weights are scattered with zeros in between; ordinary dense NPU kernels still perform those zero multiplies, and storage only shrinks if a sparse representation or sparse-aware runtime is used. Structured pruning deletes entire filters or channels, giving smaller dense tensors that standard hardware accelerates, but the coarser removal can hurt accuracy more, so fine-tuning and a held-out accuracy check are usually required.
*Marking:* 1 point for the distinction and why structured pruning is more likely to speed up dense hardware; 1 point for the accuracy risk and need to validate/fine-tune. Accept "pruning can lose accuracy; measure on held-out data."

**B5 — Calibration-set design (LO8).**
*Expected answer:* Calibrating on the test split contaminates the held-out evaluation: the activation ranges are chosen using the data used to report accuracy, so the accuracy estimate is optimistic and the test split is no longer independent. A good calibration set comes from the training split (never test), contains roughly 100–1,000 representative images (the course plan uses 300) stratified across classes and deployment conditions, matches inference preprocessing (resize, normalization, channel order), and records a fixed seed/indices for reproducibility.
*Marking:* 1 point for explaining test-split contamination/leakage; 1 point for at least two good properties (train split, 100–1,000, representative/stratified, preprocessing parity, recorded seed/indices).

---

## Part C — Calculations (2 × 5 = 10 points)

### C1 — CIFAR-10 classifier budget (5 points)

Given: `parameters = 666,538`; `MACs = 29,723,136`.

**(a) Weight memory (2 points).**

```text
FP32: 666,538 × 4 = 2,666,152 bytes
      MB  = 2,666,152 / 1,000,000 = 2.666 MB
      MiB = 2,666,152 / 1,048,576 = 2.543 MiB

INT8: 666,538 × 1 = 666,538 bytes
      MB  = 666,538 / 1,000,000 = 0.667 MB   (0.666538 rounds to 0.667)
      MiB = 666,538 / 1,048,576 = 0.636 MiB  (0.635660 rounds to 0.636)
```

*Marking:* 1 point for FP32 (bytes + both units, 0.5 if one unit wrong); 1 point for INT8 (bytes + both units). Accept 2.666/2.543 and 0.667/0.636 (±0.001 for rounding).

**(b) FLOPs and peak floor (1.5 points).**

```text
FLOPs = 2 × 29,723,136 = 59,446,272 FLOPs = 59.446 MFLOPs
Peak floor at 1 TOPS = 59,446,272 / 10^12 s = 5.9446272 × 10^-5 s
                     = 0.059446 ms = 59.45 µs  (about 0.059 ms)
```

*Marking:* 0.5 for FLOPs; 1.0 for the peak floor with correct unit conversion (accept 59.45 µs, 0.0594 ms, or 59.446 µs). A common error is forgetting the factor of 2 (gives 29.72 µs) or misplacing the milli/micro prefix.

**(c) End-to-end throughput (1.5 points).**

```text
median: 24.0 + 8.0 = 32.0 ms → 1000 / 32.0 = 31.25 FPS  → meets 30 FPS
p95:    28.0 + 8.0 = 36.0 ms → 1000 / 36.0 = 27.78 FPS  → misses 30 FPS
```

*Marking:* 0.5 median FPS; 0.5 p95 FPS; 0.5 verdict (median meets, p95 misses). Deduct 0.5 if the 8 ms overhead is omitted from one or both; do not double-penalize the FPS arithmetic if the verdict follows correctly from the student's numbers.

### C2 — Detector budget, transfer, and pipeline choice (5 points)

Given: `parameters = 30,000,000`; `MACs = 23,600,000,000`; largest activation = 3,276,800 elements; working budget = 120 MiB.

**(a) Weight and runtime memory (2 points).**

```text
Weights FP32: 30,000,000 × 4 = 120,000,000 B = 120.000 MB = 114.441 MiB
Weights INT8: 30,000,000 × 1 =  30,000,000 B =  30.000 MB =  28.610 MiB

INT8 activations: 2 × 3,276,800 × 1 = 6,553,600 B = 6.250 MiB
INT8 runtime:     28.610 + 6.250 = 34.860 MiB  → fits 120 MiB (85.140 MiB headroom)

FP32 activations: 2 × 3,276,800 × 4 = 26,214,400 B = 25.000 MiB
FP32 runtime:     114.441 + 25.000 = 139.441 MiB → does not fit (over by 19.441 MiB)
```

*Marking:* 0.5 for FP32/INT8 weight MB + MiB; 0.5 for INT8 activation 6.25 MiB; 0.5 for INT8 total 34.860 and fits; 0.5 for FP32 activation 25.000 and total 139.441, over budget. Accept "over by 19.44 MiB" and "fits with 85.14 MiB to spare."

**(b) Frame transfer and cloud round trip (1.5 points).**

```text
Raw frame:  640 × 640 × 3 = 1,228,800 B = 1.229 MB
JPEG 10:1:  122,880 B = 0.123 MB

transfer_ms = bytes × 8 / (10 × 10^6) × 1000

Raw:  1,228,800 × 8 / 10^7 × 1000 = 983.040 ms
      round trip = 983.040 + 40 + 25 = 1,048.040 ms
      ratio vs 33 ms = 1048.040 / 33 = 31.76×

JPEG: 122,880 × 8 / 10^7 × 1000 = 98.304 ms
      round trip = 98.304 + 40 + 25 = 163.304 ms
      ratio vs 33 ms = 163.304 / 33 = 4.95×
```

*Marking:* 0.5 frame sizes (raw and JPEG); 0.5 transfer times; 0.5 round trips and ratios. Accept ratios 31.8× and 4.95×; accept 1,048.04 ms / 163.304 ms (round to 3 decimals).

**(c) Method choice and pipeline (1.5 points).**

*Expected answer:* Dynamic quantization is **not** appropriate as the NPU deployment path: it computes activation ranges at runtime, whereas the NPU needs a fixed-point graph with activation ranges fixed ahead of time. Use static post-training quantization (PTQ) with a representative calibration set of about 100–1,000 training images (the course plan uses 300, symmetric INT8, `--processor cv181x`); if accuracy falls too far, use quantization-aware training (QAT).

After a validated ONNX model, the remaining stages are: prepare the calibration image folder → TPU-MLIR compiles the ONNX graph (`model_transform` → MLIR; `run_calibration` → calibration table; `model_deploy --quantize INT8 --processor cv181x`) → produces the `.cvimodel` → `cviruntime` loads and runs it on the SG2002 → benchmark on the target. TPU-MLIR consumes the ONNX model plus calibration data and produces the `.cvimodel`; `cviruntime` executes the `.cvimodel` using the `CVI_NN_*` API.

*Marking:* 0.5 for rejecting dynamic and naming static PTQ (+ calibration/QAT fallback); 0.5 for the TPU-MLIR step with ONNX + calibration → `.cvimodel`; 0.5 for `cviruntime` on the SG2002 and an ordered post-ONNX stage list. Accept "TensorFlow Lite" only if explicitly rejected; `.cvimodel` and CV18xx path are required.

---

## LO → item → points map

| LO | Items (points) | Total |
|---|---|---:|
| LO1 — cloud vs edge, ultra-low latency, bandwidth | A1–A3 (3); C2(b) (1.5) | 4.5 |
| LO2 — embedded constraints and CPU/GPU/NPU | A4 (1); B1 (2) | 3.0 |
| LO3 — SG2002 / LicheeRV Nano architecture | A5 (1); B2 (2) | 3.0 |
| LO4 — parameter memory and conv MACs/FLOPs | A6, A7 (2); C1(a) (2); C1(b) (1.5) | 5.5 |
| LO5 — latency, FPS, frame budget, median/p95 | A8 (1); C1(c) (1.5) | 2.5 |
| LO6 — memory/compute budget and fit | B3 (2); C2(a) (2) | 4.0 |
| LO7 — optimization levers and method choice | A9 (1); B4 (2); C2(c) part (1.0) | 4.0 |
| LO8 — deployment pipeline, calibration, fallback | A10 (1); B5 (2); C2(c) part (0.5) | 3.5 |

*Note:* C1 and C2 are integrated problems; their sub-part marks are assigned to the LO each sub-part primarily assesses (C2(c)'s 1.5 points split 1.0 for method choice and 0.5 for the pipeline stage/artifact/runtime). The column sums to 30 points, and every LO is assessed by at least two items across Parts A–C.

---

## Marking guidance

- **Award method marks.** For Part C, give credit for a correct formula even if a later arithmetic slip changes the final number; penalize the slip once. Carry full precision until the requested rounding.
- **Units are part of the answer.** MB vs MiB, ms vs µs, Mbit/s vs MB/s, FPS vs frame period. A numerically right answer with the wrong unit loses 0.5 on the affected sub-part. Accept "percentage points" where accuracy deltas are discussed; this quiz does not use accuracy-delta arithmetic.
- **Rounding.** Accept answers within ±0.001 on MB/MiB values, ±0.01 on FPS, ±0.5 ms on latencies, and ±0.05 on ratios. `0.667 MB` and `0.636 MiB` (from 0.666538 MB and 0.635660 MiB) are correct; `0.666 MB` may be accepted if the student shows the unrounded value and states the rounding rule.
- **"Zero latency" is never acceptable.** In A3 and any written answer, "ultra-low latency" or an equivalent phrasing ("low local latency; network round trip removed") is required. "Zero latency" receives no credit for that option even if other wording is reasonable.
- **SG2002 facts.** "256 MB" may appear only as the vendor label alongside 256 MiB / 2 Gbit. "Both RISC-V and Arm cores run simultaneously" is incorrect: the 1 GHz big core is pin-selectable, and the 700 MHz C906 coprocessor is separate. Beta PCB revision 70405 is limited to 0.5 TOPS.
- **Part B partial credit.** Mark each 2-point item as two 1-point elements; give 1 point for a partially correct answer that names the mechanism but omits the implication or risk. Do not award 2 points for a list of terms without explanation.
- **Common errors to watch:** using 1000/24 instead of 1000/(24+8); forgetting the 8 ms overhead; dividing parameters by 4 for INT8; using 10^6 for MiB; forgetting the factor of 2 in the activation estimate; multiplying by 8 incorrectly for bits; calling 30 M INT8 weights "120 MB"; thinking dynamic quantization is the NPU path; recommending unstructured pruning for dense NPU speedup; calibrating on the test split.
- **Integrity.** This is an individual, closed-book quiz. Suspected violations follow the course academic integrity policy.
