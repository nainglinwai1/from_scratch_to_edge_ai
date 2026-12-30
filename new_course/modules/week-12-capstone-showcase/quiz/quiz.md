# Week 12 Quiz — Final Project & Showcase

**Course:** From Scratch to Edge AI (12 weeks)
**Week:** 12 of 12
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
- **Part B:** Answer in 2–4 sentences or bullet points. Use course terminology; a
  small table or labeled sketch is acceptable where it helps.
- **Part C:** Show the formula, the substitution, the units, and the final answer.
  Carry full precision until the final rounding step.
- A formula sheet is provided below. No other formulas are required.
- Suggested pace: Part A about 6 minutes, Part B about 12 minutes, Part C about
  12 minutes.

## Learning objectives assessed

- **LO1** — Scope a capstone with measurable requirements, milestones, and a risk
  register.
- **LO2** — Integrate the six-stage pipeline and verify it, including numeric
  preprocessing parity and the deployment chain (ONNX → TPU-MLIR → `.cvimodel` →
  `cviruntime`).
- **LO3** — Design and execute a fair benchmark protocol (accuracy/mAP, latency
  mean/P50/P95/P99, FPS, memory, thermal) and distinguish host, simulator, and board
  evidence.
- **LO4** — Document the project reproducibly (README, model card, dataset card,
  calibration record, conversion log, benchmark report, Tools used).
- **LO5** — Deliver and defend a 5-minute demo with honest evidence.
- **LO6** — Evaluate limitations, risks, and responsible-use requirements.
- **LO7** — Reflect on the course arc and choose a next step.
- **LO8** — Deliver an assessment-ready portfolio with explicit evidence labels.

This quiz samples LO1–LO4, LO6, and LO8 directly. LO5 (demo delivery) and LO7
(reflection) are assessed through the capstone demo, reflection, and peer review;
B3 uses a demo scenario to sample LO8 evidence labelling, not LO5.

## Formula sheet (provided)

```text
Memory and units
  weight_bytes = parameters × bytes_per_parameter   FP32 = 4 B, FP16 = 2 B, INT8 = 1 B
  MB = bytes / 10^6            MiB = bytes / 2^20

Latency and throughput
  FPS = 1000 / mean_latency_ms        (batch 1, one stream)
  frame_budget_ms = 1000 / target_FPS

Accuracy
  accuracy (%) = correct / total × 100
  delta_pp = accuracy_quantized - accuracy_baseline      (percentage points)
  relative_change (%) = delta_pp / accuracy_baseline × 100
  one_image_pp = 100 / total_images

Percentiles
  position = (n - 1) × p / 100        (linear interpolation, NumPy default)
```

---

## Part A — Multiple choice (10 × 1 = 10 points)

**A1.** Which latency protocol gives the most defensible batch-1 board benchmark?

- A. One run, report its latency.
- B. 20 warm-up runs, at least 200 timed runs, batch 1, one fixed input, same device and thread settings; report mean and P50/P95/P99.
- C. Five timed runs; report the fastest.
- D. Batch 32, then divide the total time by 32 and call it batch-1 latency.

**A2.** A model has a mean inference latency of 20.0 ms at batch 1 on one stream. What is its throughput in frames per second?

- A. 20.0 FPS
- B. 50.0 FPS
- C. 200.0 FPS
- D. 0.05 FPS

**A3.** On the same 1,000-image test split, FP32 accuracy is 96.40% and INT8 accuracy is 95.90%. What is the accuracy delta?

- A. −0.50 percentage points
- B. −0.52 percentage points
- C. −0.50%
- D. +0.50 percentage points

**A4.** A held-out test set has 2,500 images. How many percentage points does one image correspond to?

- A. 0.04 pp
- B. 0.25 pp
- C. 0.004 pp
- D. 2.5 pp

**A5.** Which sequence matches the course deployment path for the LicheeRV Nano?

- A. ONNX → TPU-MLIR → PyTorch → `.cvimodel`
- B. PyTorch → ONNX → TPU-MLIR (`--processor cv181x`) → `.cvimodel` → `cviruntime`
- C. PyTorch → `.cvimodel` → ONNX → TPU-MLIR
- D. ONNX → `cviruntime` → TPU-MLIR → `.cvimodel`

**A6.** On the LicheeRV Nano, which artifact does `cviruntime` load for inference?

- A. The FP32 `model.pt` checkpoint
- B. The FP32 `model.onnx` graph directly
- C. The `.cvimodel` compiled for `cv181x`
- D. The `calibration.npz` array

**A7.** A result was measured on a laptop with ONNX Runtime using an FP32 ONNX model, with no board involved. How should it be labelled?

- A. Board-verified
- B. TPU simulator
- C. Host-simulated
- D. On-device

**A8.** You plan to publish a portfolio page containing camera frames of people and
your measured results. What is required first?

- A. Nothing, as long as accuracy is reported.
- B. Consent from people shown, a privacy review, evidence labels on claims, and explicit instructor/Course Director approval.
- C. A higher accuracy than your classmates.
- D. Removing the model card so no limitations are visible.

**A9.** Which set of items belongs in a conversion log?

- A. Only the final test accuracy.
- B. ONNX file hash, TPU-MLIR version and commands, processor and quantization flags, `.cvimodel` size and hash, tensor format/qscale, simulator check.
- C. The student's grade and the peer-review ratings.
- D. The dataset license only.

**A10.** Which success criterion for a capstone is measurable and testable?

- A. "The demo looks impressive."
- B. "At least 90% accuracy on the held-out test set and median end-to-end latency at most 33.3 ms on the board at batch 1."
- C. "The model is small and fast."
- D. "It works on my laptop."

---

## Part B — Short answer (5 × 2 = 10 points)

**B1.** Name four protocol fields that must accompany a latency number in a
benchmark table, and explain in one phrase why each matters.

**B2.** A classmate says: "My preprocessing must be correct because the model still
predicts the right label." Explain why label agreement is insufficient, and describe
the numeric check you would use, including a negative control.

**B3.** In a 5-minute demo, a presenter says: "The board runs at 51 FPS." The figure
51.31 FPS actually came from the synthetic Demo 2 host-profile log; an end-to-end
maximum of 34.002 ms was also recorded. Explain what is wrong with the statement and
write a corrected sentence that follows the evidence rules.

**B4.** State two specific limitations a capstone report should include, and for each
give one mitigation or next measurement.

**B5.** List five of the seven documentation-package artifacts and one essential field
for each.

---

## Part C — Applied / calculation (2 × 5 = 10 points)

**C1.** An illustrative board benchmark log reports 20 warm-up runs and 200 timed
runs at batch 1 on one fixed input. On the same 2,000-image held-out split, the FP32
baseline has 1,882 correct predictions and the INT8 `.cvimodel` has 1,871 correct
predictions. The log also reports:

- inference latency: mean 26.0 ms;
- end-to-end latency: mean 31.0 ms, P99 35.2 ms;
- peak resident set size (RSS): 71.5 MiB;
- SoC temperature: 43.0 °C at the start, 61.5 °C at the end.

**(a)** Compute both accuracies (two decimals), the accuracy delta in percentage
points, the relative change in percent, and the number of images the delta
represents. (2 points)

**(b)** Compute FPS from the mean inference latency and from the mean end-to-end
latency (two decimals). Using a 30 FPS target, state whether the mean end-to-end
latency meets the frame budget and whether the end-to-end P99 does; explain the
difference. (2 points)

**(c)** Express peak RSS as a percentage of the board's 256 MiB (one decimal) and
compute the temperature rise in °C. State the evidence label this log must carry.
(1 point)

---

**C2.** A team proposes a 12-class RGB classifier with 1,250,000 parameters as an
INT8 `.cvimodel` on the LicheeRV Nano (SG2002: 1 TOPS INT8 NPU, 256 MiB shared with
Linux). The input is a 160×160 RGB uint8 frame. They target 30 FPS end-to-end.

**(a)** Compute the theoretical INT8 weight size in bytes and in decimal MB.
(1 point)

**(b)** Compute the size of one 160×160 RGB uint8 input frame in bytes, and its size
as float32. (1 point)

**(c)** They measure a median end-to-end latency of 38.4 ms (P99 55.0 ms). Compute
the FPS implied by the median, state whether the design meets the 30 FPS target, and
name one design change to try plus one risk of that change. (2 points)

**(d)** Their calibration set uses 500 images taken from the **test split**. Explain
the evaluation problem and state the correction. (1 point)

---

*End of quiz. Answer key (separate file): answers, worked steps, LO map, and marking guidance.*
