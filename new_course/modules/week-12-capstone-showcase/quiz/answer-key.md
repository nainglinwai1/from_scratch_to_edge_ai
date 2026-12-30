# Week 12 Quiz — Answer Key

**Course:** From Scratch to Edge AI (12 weeks)
**Week:** 12 of 12
**Total:** 30 points
**Instructor use only.** Do not distribute before the quiz.

All formulas used below appear on the formula sheet in `quiz.md`. The mapping table
at the end lists each item's learning objective(s) and points. Where a sub-part is
worth 0.5, record fractional marks within the item, then report the item total.

## Quick answers — Part A

| Item | A1 | A2 | A3 | A4 | A5 | A6 | A7 | A8 | A9 | A10 |
|---|---|---|---|---|---|---|---|---|---|---|
| Answer | B | B | A | A | B | C | C | B | B | B |

---

## Part A — Answer explanations (10 × 1 point)

### A1 — B (LO3, 1 point)

Twenty warm-up runs bring caches and thread pools to a steady state and are excluded
from statistics; at least 200 timed runs reduce noise and populate the tail; batch 1
makes the number a per-frame latency; one fixed input and constant device/thread
settings make repeated runs comparable. Reporting mean and P50/P95/P99 exposes the
tail. A is a single sample, C cherry-picks the fastest run, and D reports a
throughput-derived average, not batch-1 latency.

### A2 — B (LO3, 1 point)

`FPS = 1000 / mean_latency_ms = 1000 / 20.0 = 50.0 FPS`. A (20) treats latency as
FPS; C (200) divides by 5 instead of 20; D (0.05) inverts the formula incorrectly
(1000/20 already includes the 1000 conversion from ms to s).

### A3 — A (LO3, 1 point)

`delta_pp = 95.90 − 96.40 = −0.50 percentage points` (the quantized model is
0.50 pp lower). Relative change: `−0.50 / 96.40 × 100 = −0.5187% ≈ −0.52%`, so B
mis-states the relative change as percentage points. C uses a percent sign for an
absolute percentage-point difference and also carries the wrong magnitude; D flips
sign and definition.

### A4 — A (LO3, 1 point)

`one_image_pp = 100 / 2,500 = 0.04 pp`. B divides 100 by 400; C drops a factor of 10;
D is 100/40.

### A5 — B (LO2, 1 point)

The course path is PyTorch → FP32 ONNX (opset 17, batch 1) → TPU-MLIR on the
SG2002/CV18xx path with `--processor cv181x` → INT8 `.cvimodel` → `cviruntime`
(`CVI_NN_RegisterModel`, `CVI_NN_GetInputOutputTensors`, `CVI_NN_Forward`,
`CVI_NN_CleanupModel`) on the board. The other sequences reverse or skip stages;
TPU-MLIR consumes ONNX, and `cviruntime` consumes `.cvimodel`.

### A6 — C (LO2, 1 point)

`cviruntime` loads a `.cvimodel` compiled for the target (`cv181x` for SG2002 on the
CV18xx path). PyTorch checkpoints and onnx files are not loaded by `cviruntime` on
the board; `calibration.npz` is an input to the host pipeline (or a simulator
evaluation), not a runtime model.

### A7 — C (LO8, 1 point)

Laptop + ONNX Runtime + FP32 ONNX = host-simulated evidence. It can demonstrate that
stages connect, parity passes, and the timing protocol works, but it says nothing
about the SG2002 NPU, `.cvimodel` loading, or board memory/thermal behaviour. Not
board-verified (A), not the TPU simulator (B), not on-device (D).

### A8 — B (LO6, 1 point)

Publishing requires consent for people shown, privacy review (blur or exclude
unconsented faces/names/IDs), cited and compatible licenses, evidence labels on every
claim, and explicit approval from the instructor or Course Director. Accuracy does
not substitute for consent (A); C is irrelevant; removing limitations (D) violates
honest reporting.

### A9 — B (LO4, 1 point)

A conversion log records provenance and reproducibility: ONNX file hash, TPU-MLIR
version/image, `model_transform` mean/scale, `model_deploy` quantization and
`--processor cv181x`, tolerance, `.cvimodel` bytes and hash, tensor format/qscale
(Week 9 example: input int8 1×1×28×28 qscale 0.022216; output fp32
`logits_Gemm_f32` 1×10), and the simulator check. Accuracy alone (A), grades (C), or
license alone (D) cannot reproduce the conversion.

### A10 — B (LO1, 1 point)

A measurable requirement names the metric, the split, the condition, and the
evidence level: accuracy on the held-out test set plus a latency bound on the board
at batch 1. A, C, and D are subjective or untestable ("looks good", "small and
fast", "works on my laptop").

---

## Part B — Short answer (5 × 2 = 10 points)

### B1 — Benchmark protocol fields (LO3, 2 points)

**Full-credit answer (any four fields with reasons):**

- **Warm-up runs** (e.g., ≥ 20): bring the runtime to a steady state; excluded from statistics.
- **Number of timed runs** (e.g., ≥ 200): determines precision and tail stability; a percentile without n is not evidence.
- **Batch size** (batch 1): makes the latency interpretable as per-frame; larger batches change throughput/latency.
- **Device, runtime, and thread settings:** latency is only comparable under identical conditions (board revision/core, provider, thread counts).
- **Fixed input:** keeps the workload identical across runs.
- **Metric definition:** inference-only vs end-to-end, and the percentile method (linear interpolation).

**Marking.** 2 points: four correct fields with a sensible reason (0.5 each, capped
at 2). 1 point: three fields or four fields without reasons. 0: one or no fields.
Accept "number of runs" and "fixed input" as separate fields; accept "percentile
method" if tied to P95/P99.

### B2 — Preprocessing parity (LO2, 2 points)

**Full-credit answer.** Label agreement is insufficient because an easy sample can
produce the right label even with wrong input scaling: in Demo 1, raw 0–255 pixels
still predicted class 7 on the synthetic frame, and in the Week 9 record raw pixels
scored 94.5% versus 99.5% for normalized inputs on the first 200 images. Instead,
compute the pipeline tensor and an independent reference tensor (for example,
float64 arithmetic) and require `max |pipeline − reference| ≤ 1e-5`. Add a
**negative control**: feed raw 0–255 pixels (or another deliberately wrong
transform) and confirm the numeric difference is large so the check fails — about
236 on the Demo 1 frame versus 2.384 × 10⁻⁷ for the correct pipeline.

**Marking.** 1 point for why labels are insufficient (with a concrete failure mode or
the Week 9/Demo 1 example). 1 point for the numeric tensor comparison and the
negative control. Full credit requires both the tolerance comparison and the
negative control.

### B3 — Demo claim correction (LO8, 2 points)

**What is wrong.** 51.31 FPS comes from mean inference latency 19.489 ms in the
**synthetic Demo 2 host-profile log**, not from the board. Presenting it as a board
result mislabels the evidence level. It also hides the tail: end-to-end mean is
24.818 ms (40.29 FPS), P99 is 30.526 ms, and the maximum is 34.002 ms, which exceeds
the 33.3 ms budget for 30 FPS.

**Corrected sentence (accept equivalent).** "On the synthetic illustrative host
profile, mean inference latency was 19.489 ms (51.31 FPS) and mean end-to-end
latency was 24.818 ms (40.29 FPS); end-to-end P99 was 30.526 ms and the maximum was
34.002 ms, above the 33.3 ms budget for 30 FPS. No on-board latency was measured."

**Marking.** 1 point for identifying the evidence-level error (synthetic/host ≠
board); 1 point for a corrected sentence that labels the source and, optionally,
mentions the tail. Deduct the second point if the correction still calls it a board
result. No credit for "the board is faster/slower" without a source.

### B4 — Limitations and mitigations (LO6, 2 points)

**Full-credit answer (any two specific limitations, each with a mitigation or next
measurement):**

- Small held-out test set (e.g., 200 images) → collect more test data and/or report confidence intervals and per-class results.
- One camera, lens, or lighting condition → collect varied conditions; recalibrate with in-domain images; report separate accuracy by condition.
- Accuracy measured only in the TPU simulator → run the `.cvimodel` on the board through the camera and report board-verified accuracy.
- Short soak (e.g., 10 minutes) → run a longer soak, record temperature and check for throttling.
- Beta PCB revision 70405 at 0.5 TOPS → record revision and core; do not generalize to 1 TOPS boards; repeat if possible.
- Class imbalance or rare failure class → report per-class recall; collect minority examples; adjust threshold with validation data only.

**Marking.** 1 point per limitation that is specific and paired with a mitigation
(0.5 if the limitation is generic, e.g., "accuracy could be better", with no
actionable next step). Maximum 2 points. Two distinct limitations required.

### B5 — Documentation artifacts (LO4, 2 points)

**Full-credit answer (any five artifacts with one essential field each):**

| Artifact | Essential field (examples) |
|---|---|
| `README.md` | Exact run commands; hardware; file map |
| Model card | Intended use; input/output contract; metrics; limitations; version/hash |
| Dataset card | Source; license; consent/privacy; classes; splits |
| Calibration record | Count; split; seed/indices; preprocessing; exact command |
| Conversion log | ONNX hash; TPU-MLIR version/commands; processor flag; `.cvimodel` bytes/hash; tensor info |
| Benchmark report | Protocol; accuracy/latency/memory/thermal tables; limitations; pointer to raw log |
| Tools used | AI assistants, libraries, datasets, external code and what each contributed |

**Marking.** 0.4 points per artifact-and-field pair, five required = 2 points.
Round the item total to the nearest 0.5 after summing; report the item out of 2.
A list of artifacts without fields earns at most 1 point.

---

## Part C — Applied / calculation (2 × 5 = 10 points)

### C1 — Benchmark log analysis (LO3, LO6, 5 points)

**(a) Accuracy (2 points).**

```text
FP32:  1,882 / 2,000 × 100 = 94.10%
INT8:  1,871 / 2,000 × 100 = 93.55%
delta_pp = 93.55 - 94.10 = -0.55 percentage points
relative = (-0.55 / 94.10) × 100 = -0.5845% ≈ -0.58%
images   = 1,882 - 1,871 = 11 images  (also 0.55 × 2,000 / 100 = 11)
```

Marking: 0.5 for each accuracy, 0.5 for the delta in pp, 0.5 for relative change and
image count (both). Accept −0.58% (or −0.5845%). If the sign is wrong, award the
arithmetic mark only if the values are consistent with a stated baseline.

**(b) Throughput and budget (2 points).**

```text
FPS (inference)  = 1000 / 26.0 = 38.4615 ≈ 38.46 FPS
FPS (end-to-end) = 1000 / 31.0 = 32.2581 ≈ 32.26 FPS
30 FPS budget    = 1000 / 30 = 33.333... ms
```

Mean end-to-end 31.0 ms ≤ 33.33 ms → the **mean meets** the 30 FPS budget
(32.26 FPS). P99 end-to-end 35.2 ms > 33.33 ms → the **P99 does not**: 99% of runs
are at or below 35.2 ms, so 1% are slower and miss the deadline. The mean hides this
tail.

Marking: 0.5 per FPS value; 0.5 for the mean verdict; 0.5 for the P99 verdict with
the tail explanation. Accept 33.3 ms as the budget. The key teaching point is that
meeting the budget on the mean does not guarantee meeting it on the tail.

**(c) Memory, thermal, and label (1 point).**

```text
peak RSS share = 71.5 / 256 × 100 = 27.9297% ≈ 27.9%
temperature rise = 61.5 - 43.0 = +18.5 °C
evidence label = BOARD-VERIFIED  (measured on the board; record revision/core/runtime)
```

Marking: 1 point requires the memory percentage, the temperature rise, and the
board-verified label with its condition note. 0.5 if two of the three are correct;
0 if the log is labelled host-simulated or simulator (the stem says it is a board
log).

### C2 — Design, budget, and calibration (LO1, LO2, LO3, LO6, 5 points)

**(a) INT8 weight size (1 point).**

```text
1,250,000 parameters × 1 byte = 1,250,000 bytes
1,250,000 / 1,000,000 = 1.25 MB (decimal)
```

Marking: 1 point for 1,250,000 bytes and 1.25 MB. Accept 1.19 MiB only as an extra
conversion, not as the required decimal MB. 0.5 if bytes are right but MB is wrong.

**(b) Frame size (1 point).**

```text
160 × 160 × 3 = 76,800 values
uint8  : 76,800 × 1 B = 76,800 B
float32: 76,800 × 4 B = 307,200 B
```

Marking: 0.5 for uint8, 0.5 for float32. Accept 0.0768 MB and 0.3072 MB as
equivalent if the byte values are shown.

**(c) Latency verdict and change (2 points).**

```text
FPS = 1000 / 38.4 = 26.0417 ≈ 26.04 FPS
30 FPS budget = 33.33 ms; median 38.4 ms > 33.33 ms -> target NOT met
(P99 55.0 ms is also far above the budget)
```

Acceptable design changes (any one) with a risk: lower input resolution (e.g.,
128×128) to cut activation memory and convolution cost — risk: accuracy loss on
small or low-contrast objects; use a smaller, pruned, or distilled model — risk:
accuracy loss requiring retraining/validation; optimize preprocessing or pipeline
stages — risk: limited savings if inference dominates; move to a lower cadence
while reporting frames processed per second honestly — risk: reduced responsiveness.
Any other specific, plausible change with a named risk is acceptable.

Marking: 1 point for 26.04 FPS and the "does not meet" verdict; 1 point for a
specific change plus a specific risk. A change without a risk, or a risk without a
change, earns 0.5 for that point. "Make it faster" is not a change.

**(d) Calibration from the test split (1 point).**

Using test-split images for calibration leaks evaluation data: the activation
ranges are chosen using the held-out distribution, so the reported test accuracy is
optimistically biased and no longer a clean estimate of generalization. Correction:
draw the calibration set from the **training split** (roughly 100–1,000 images that
match deployment conditions), keep the test split exclusively for the final
measurement, and record the split, seed/indices, and command in the calibration
record.

Marking: 1 point for both the "test data contaminates the held-out evaluation"
explanation and the "calibrate from the training split" correction. 0.5 for one of
the two.

---

## Learning-objective → item → points map

| Item | LO(s) | Points | Notes |
|---|---|---:|---|
| A1 | LO3 | 1 | Latency protocol |
| A2 | LO3 | 1 | FPS math |
| A3 | LO3 | 1 | Accuracy delta in pp |
| A4 | LO3 | 1 | One-image pp scale |
| A5 | LO2 | 1 | Deployment pipeline order |
| A6 | LO2 | 1 | Artifact loaded by `cviruntime` |
| A7 | LO8 | 1 | Evidence label for host-simulated result |
| A8 | LO6 | 1 | Consent, privacy, approval before publishing |
| A9 | LO4 | 1 | Conversion-log contents |
| A10 | LO1 | 1 | Measurable capstone requirement |
| B1 | LO3 | 2 | Protocol fields and rationale |
| B2 | LO2 | 2 | Preprocessing parity and negative control |
| B3 | LO8 | 2 | Demo evidence claim correction (set in a demo scenario) |
| B4 | LO6 | 2 | Limitations with mitigations |
| B5 | LO4 | 2 | Documentation package artifacts |
| C1 | LO3, LO6 | 5 | Accuracy delta, FPS, budget, memory/thermal, evidence label |
| C2 | LO1, LO2, LO3, LO6 | 5 | Budget arithmetic, latency verdict, calibration flaw, design risk |
| **Total** |  | **30** | 10 MCQ × 1 + 5 short × 2 + 2 applied × 5 |

**Coverage note.** LO1–LO4, LO6, and LO8 are sampled directly above. LO5 (demo
delivery) and LO7 (reflection) are assessed through the Session 2 demo and peer
review and the capstone reflection/exit ticket; the assignment rubric also maps
them. B3 uses a demo scenario to sample LO8 (evidence labelling), not LO5. This
matches the module's LO→evidence plan.

## General marking guidance

- **Part A:** 1 point each; no partial credit; no negative marking.
- **Part B:** award per idea as specified. Accept correct examples from the module
  (Demo 1, Demo 2, Week 9) in place of the ones quoted here; reject claims that
  mislabel evidence.
- **Part C:** follow the sub-part allocations. Apply one consistent rounding to two
  decimal places; accept small rounding differences. If a student carries an early
  error through subsequent steps with correct method, award method marks for the
  later sub-parts and deduct once.
- **No ties or ambiguous exact values:** all calculations avoid halfway rounding
  cases. Percentages are stated to two decimals; pp and % are kept distinct.
- **Maximum total:** 30 points. Record the total as an integer; only fractional
  marks are handled inside an item as shown above.
