# Week 8 Quiz — Answer Key

**Course:** From Scratch to Edge AI (12 weeks)
**Week:** 8 of 12
**Total:** 30 points
**Instructor use only.** Do not distribute before the quiz.

All formulas used below appear on the formula sheet in `quiz.md`. The mapping table
at the end lists each item's learning objective(s) and points. Where a sub-part is
worth 0.5 or 0.25, the item total is still an integer; record fractional marks only
within an item, then report the item total.

## Quick answers — Part A

| Item | A1 | A2 | A3 | A4 | A5 | A6 | A7 | A8 | A9 | A10 |
|---|---|---|---|---|---|---|---|---|---|---|
| Answer | C | C | B | C | B | B | B | B | C | B |

---

## Part A — Answer explanations (10 × 1 point)

### A1 — C (LO1, 1 point)

**Working.** INT8 uses 1 byte per parameter:
`666,538 × 1 B = 666,538 B`; `666,538 / 10^6 = 0.666538 MB ≈ 0.67 MB`.

**Distractors.** D (2.67 MB) is the FP32 weight size (`666,538 × 4 = 2,666,152 B`),
the most common slip when the bytes-per-parameter factor is forgotten. B (0.33 MB)
divides the FP32 size by 8, treating an 8-bit type as an 8× reduction from FP32
(or as 4 bits per parameter). A (0.08 MB) divides the FP32 size by 32, i.e. 1 bit per
parameter. FP16 would be 1.33 MB. For reference, 666,538 B is 0.636 MiB; the question
asks for decimal MB.

### A2 — C (LO1, 1 point)

**Working.** One MAC is one multiplication plus one addition, so `1 MAC = 2 FLOPs`.
`442,368 MACs × 2 = 884,736 FLOPs` (≈ 0.88 MFLOPs).

**Distractors.** B (442,368) is the MAC count, forgetting the factor of 2. A (221,184)
is half the FLOP count. D (1,769,472) is twice the correct FLOP count (4 FLOPs per
MAC). (This matches the guide's worked example: 3×3 conv, Cin=3, Cout=16, 32×32
output: 32×32×16×3×3×3 = 442,368 MACs.)

### A3 — B (LO4, 1 point)

**Why B.** Calibration runs the FP32 model on a small set of representative inputs and
records activation statistics (typically min/max or histograms). Static quantization
uses these statistics to compute the activation scale `s` and zero point `z`, which
are then fixed in the quantized graph. Calibration inputs need not be labeled.

**Distractors.** A describes QAT, where quantized arithmetic is used during training.
C describes test-set evaluation, which is a separate held-out step. D describes
hyperparameter tuning, not calibration.

### A4 — C (LO5, 1 point)

**Why C.** QAT inserts fake-quantize/dequantize operations into the forward pass during
training, so the weights adapt to the quantization error they will meet at deployment;
the trained model is then converted to an INT8 graph.

**Distractors.** A is static PTQ (post-training, no retraining). B is dynamic
quantization. D describes pruning followed by quantization, not QAT.

### A5 — B (LO5, 1 point)

**Why B.** In dynamic quantization the weights are quantized ahead of time, while
activation scales are computed at runtime from each input; no calibration dataset is
needed. In static PTQ, activation ranges are estimated in advance from calibration
data (typically 100–500 representative inputs) and fixed in the graph, usually with
QDQ nodes.

**Distractors.** A is false: both methods are post-training and neither retrains the
model. C is false: both quantize weights; static PTQ also quantizes activations with
fixed ranges, and dynamic quantization computes activation scales at runtime. D
reverses the typical use: static PTQ is the standard starting point for INT8 NPUs,
while dynamic quantization is common on CPUs and for linear/transformer-heavy models.

### A6 — B (LO3, 1 point)

**Why B.** Unstructured pruning sets individual weights to zero but leaves the dense
tensor shape and element count unchanged. A dense format stores every element, zeros
included; if a pruning mask is retained, the saved checkpoint can even be slightly
larger. Dense CPU kernels still execute the same multiply–add operations, and
irregular sparsity does not map efficiently onto SIMD/vector hardware. Without a
sparse storage format and sparse-aware kernels or hardware, latency may not improve.

**Distractors.** A is the common misconception: neither file size nor latency halves
automatically. C is false: pruning is not quantization. D is false: dense runtimes do
not skip zero weights without special support, and the parameter tensor's element
count does not change.

**Teaching note.** Structured pruning (removing whole filters/channels) or sparse
formats plus sparse-aware runtimes can give real savings; accuracy should be
re-measured after pruning.

### A7 — B (LO3, 1 point)

**Working.** Halving each spatial dimension multiplies the output area by
`(320/640) × (320/640) = (1/2) × (1/2) = 1/4`. For an unchanged architecture, the
convolutional FLOPs scale with output `H × W`, so they fall by about **4×**.

**Distractors.** A (2×) confuses the linear dimension with area. C (8×) and D (16×)
overstate the reduction. Accuracy risk: small or distant objects may become harder to
recognize at the lower resolution.

### A8 — B (LO6, 1 point)

**Why B.** ONNX is an open, framework-neutral graph format. In this module the
PyTorch model is exported to ONNX (opset 17, batch 1), validated in ONNX Runtime,
quantized with ONNX Runtime, and later compiled by TPU-MLIR to a `.cvimodel` for the
SG2002 NPU.

**Distractors.** A confuses ONNX with a training framework. C confuses the format with
the quantization tooling: ONNX Runtime's `quantize_dynamic` / `quantize_static` perform
the conversion on an ONNX graph, but ONNX itself is not the algorithm. D confuses ONNX
with the NPU instruction set; the board runs `.cvimodel` through `cviruntime`.

### A9 — C (LO7; secondary LO4, LO8; 1 point)

**Why C.** Calibration should estimate activation ranges on inputs from the deployment
distribution. The training split is representative and the test split stays held out
for final evaluation. Evaluation preprocessing (no random crop/flip) must match
inference, and recording indices and seed makes the set reproducible. 200 images is
within the usual 100–500 range.

**Distractors.** A and B use the test split, leaking test information into
quantization and making the reported test accuracy optimistic. D uses
out-of-distribution Gaussian noise, which produces unrealistic activation ranges.

### A10 — B (LO2, 1 point)

**Why B.** Warm-up runs (at least 20; the reference demo uses 100) absorb one-time
costs such as session/kernel initialization, memory allocation, cache population, and
CPU frequency ramp-up. Many timed runs (at least 200; the reference uses 1,000) average
out OS scheduling, other processes, cache state, and frequency/thermal variation.
The median is robust to outliers; p95 reports tail latency that matters for real-time
deadlines. Keep batch size, input, machine, and thread settings fixed.

**Distractors.** A uses batch 64 (a different latency quantity) and a single run.
C includes the first-run overhead, uses only 10 runs, and reports a mean that outliers
can distort. D reports a cherry-picked best case rather than typical and tail
behavior.

---

## Part B — Model answers and grading guidance (5 × 2 points)

### B1 — Raw FP32 PyTorch model on an INT8 NPU (LO6; secondary LO8; 2 points)

**Model answer.**

- **Precision.** The SG2002 NPU's MAC arrays are integer units, and the 1 TOPS figure
  is quoted for INT8 arithmetic. A PyTorch checkpoint contains FP32 weights (4 bytes
  each) and relies on FP32 PyTorch operators. Those operators are not what the NPU
  accelerates; they may be unsupported or fall back to the CPU, losing the accelerator.
  The model must be converted to a fixed-range INT8 graph for the NPU.
- **Memory.** The Week 6 weights are 666,538 × 4 B = 2.67 MB in FP32, versus
  666,538 B ≈ 0.67 MB in INT8 (4× smaller). That is only the weight budget: runtime
  also needs activations and runtime overhead, while 256 MiB is shared with Linux.
  Although 2.67 MB of weights alone would fit, the FP32 format wastes 4× the weight
  memory and bandwidth, and the deployment stack is a lightweight runtime
  (`cviruntime`), not a full PyTorch/Python environment.
- **Toolchain.** A `.pth` file is a PyTorch-serialized checkpoint that needs the model
  class code; it is not a portable computation graph. The deployment path is
  PyTorch → ONNX export (`.eval()`, opset 17, batch 1) → validation with
  `onnx.checker` and ONNX Runtime → quantization/calibration → TPU-MLIR compilation to
  `.cvimodel` → `cviruntime`. The Week 8 artifacts consumed by Week 9 are the exported
  **`model.onnx`** and the **calibration set**. Keeping the graph to NPU-friendly
  operators (Conv, Relu, MaxPool, Flatten, Gemm) reduces the risk of CPU fallback.

**Grading guidance.**

- **2 points:** all three dimensions are addressed correctly. Precision: INT8
  MAC/NPU, 1 TOPS is an INT8 figure, FP32 is not native. Memory: at least the 2.67 MB
  vs 0.67 MB comparison and a mention of the 256 MiB shared budget and/or activations.
  Toolchain: a correct path involving ONNX export, TPU-MLIR/calibration, and the
  `.cvimodel`/`cviruntime` target; names ONNX and calibration as the artifacts passed
  forward.
- **1 point:** two dimensions are correct; or all three are attempted but one is vague
  or contains a misconception (for example, claiming the NPU can run PyTorch directly,
  or that 1 TOPS refers to FP32).
- **0 points:** only generic statements ("the model is not optimized") or major
  misconceptions in all three areas.

**Note.** A student who says "2.67 MB easily fits in 256 MiB, so memory is not the main
blocker for this small model" is making a fair observation, provided they still explain
the 4× INT8 saving, the shared memory budget, and runtime overhead. Do not require
them to claim the model does not fit.

### B2 — Scale and zero point in affine quantization (LO4; 2 points)

**Model answer.**

- The **scale `s`** is the size of one integer step in real units:
  `s = (xmax - xmin) / (qmax - qmin)`. A wider real range gives a larger `s`, hence a
  coarser representation.
- The **zero point `z`** is the integer code that represents real zero:
  `z = round(qmin - xmin / s)`. It shifts the integer grid relative to real values.
- Quantize: `q = clamp(round(x / s) + z, qmin, qmax)`.
  Dequantize: `x_hat = s × (q - z)`.
- **Why the zero point matters for unsigned formats.** Real zero must map to a valid
  integer code so that zero-valued activations, padding, and similar values can be
  represented exactly. In the uint8 `[-2, 6]` example, `z = 64`, so `x = 0` maps to
  `q = 64`; in the lecture's `[-1, 2]` example, `z = 85`. The offset also lets an
  asymmetric real range use the full set of 256 codes instead of spending codes on an
  unneeded negative or positive side. With `z = 0` (symmetric signed), zero still maps
  to 0, but the range must then be symmetric around zero, which increases `s` if the
  data are asymmetric.

**Grading guidance.**

- **2 points:** correct formulas for quantize and dequantize (including `round`,
  `clamp`, and the `(q - z)` term), a correct interpretation of both `s` and `z`, and a
  correct explanation of why the zero point matters for an unsigned format (zero
  representable and/or asymmetric range uses the codes efficiently).
- **1 point:** correct formulas but weak or missing explanation of the roles/why; or
  correct verbal roles without correct formulas; or missing the unsigned-format point.
- **0 points:** wrong formulas, or scale and zero point are confused.

**Accepted variants.** `z = round(-xmin / s) + qmin` is equivalent. An equivalent
quantizer using `q = round((x - xmin) / s)` is acceptable for the unsigned case when
`z = 64`, because `(x - xmin)/s = x/s + 63.75`; the clamped results are identical for
this data.

### B3 — Dynamic PTQ, static PTQ, and QAT (LO5; 2 points)

**Model answer.**

| Method | What is quantized, and when | Calibration data? | Right choice when… |
|---|---|---|---|
| Dynamic PTQ | Weights to INT8 ahead of time; activation scales computed at runtime from each input | No | A low-effort baseline is needed, especially on CPU or for linear/transformer-heavy models |
| Static PTQ | Weights to INT8 ahead of time; activations to INT8 with ranges fixed from calibration | Yes — 100–500 representative inputs | Deploying to an INT8 NPU; small accuracy drop is acceptable |
| QAT | Quantization is simulated with fake-quantize operations during training; both weights and activations are trained to tolerate it | Training data (observers run during training) | Static PTQ's accuracy drop is unacceptable and extra training effort is justified |

For the SG2002, **start with static PTQ** (for example QDQ, QUInt8 activations, QInt8
weights, per-channel weights). The NPU expects fixed INT8 ranges, and static PTQ is
the standard starting point for INT8 NPUs. If the accuracy drop is too large, move to
QAT to recover accuracy. Dynamic quantization is not the first choice for this NPU
because its activation ranges are not fixed ahead of compilation.

**Grading guidance.**

- **2 points:** all three methods are correctly distinguished (what/when, calibration
  need, when to use), and the recommendation is static PTQ first for an INT8 NPU with
  a reason.
- **1 point:** two methods are correct, or all three are named but a key distinction is
  wrong (for example, "dynamic needs calibration" or "static retrains the model"), or
  the NPU recommendation is missing/unjustified.
- **0 points:** methods are conflated or the answer contains major errors.

### B4 — Warm-up, many runs, median, and p95 (LO2; 2 points)

**Model answer.**

- **Warm-up.** Early invocations include one-time costs: session/graph initialization,
  kernel selection or compilation, memory allocation, cache population, and CPU
  frequency ramp-up. Timing after at least 20 warm-up runs (the reference demo uses
  100) measures steady-state inference instead of start-up overhead.
- **Many runs.** Latency varies from run to run because of OS scheduling and other
  processes, CPU frequency/thermal state, cache state, and thread scheduling. A single
  measurement may be unusually lucky or unlucky; at least 200 timed runs (the reference
  uses 1,000) give a more stable estimate.
- **Median and p95.** The median (p50) is a robust typical value that outliers do not
  drag around, unlike a mean. p95 is the 95th percentile: 95% of runs are at or below
  it. It exposes tail latency, which matters when every frame has a deadline. One
  measurement shows neither the typical value nor the tail.

**Grading guidance.**

- **2 points:** explains warm-up costs, gives at least two sources of run-to-run
  variation, justifies many runs, and correctly explains median and p95 (including
  that p95 is a tail percentile, not the maximum or the mean).
- **1 point:** covers warm-up or variability/p95 but not both, or treats p95 as the
  maximum/average, or misses why a single run is untrustworthy.
- **0 points:** says only "to be accurate" with no mechanism, or recommends best-case
  timing.

### B5 — Unstructured pruning: file size and runtime (LO3; 2 points)

**Model answer.**

- **Why the file size is unchanged.** Unstructured pruning sets individual weights to
  zero; the tensor keeps its original dense shape and element count. A dense checkpoint
  still stores every element, most of them zero. In PyTorch, `prune.l1_unstructured`
  also keeps a mask until `prune.remove` is applied, so the saved state can even be
  slightly larger than the original.
- **Why latency is unchanged.** Dense CPU kernels still perform the same multiply–add
  operations, now with zeros. Unstructured, irregular sparsity does not map onto
  SIMD/vector units, so there is no speedup without a sparse storage format and
  sparse-aware kernels or hardware. Accuracy can also change and should be measured.
- **One change that helps.** Use **structured pruning** (remove whole filters/channels)
  so the dense tensors themselves shrink, giving smaller files and fewer FLOPs (often
  with fine-tuning to recover accuracy). Alternatively, store the model in a sparse
  format (for example CSR) and run it on a sparse-aware runtime/hardware. Quantization
  is a complementary lever, not a fix for irregular sparsity.

**Grading guidance.**

- **2 points:** explains both the unchanged-file-size mechanism (dense shape/mask) and
  the unchanged-runtime mechanism (dense kernels multiply zeros; irregular sparsity),
  and names one valid change (structured pruning or sparse format plus sparse-aware
  runtime).
- **1 point:** explains only one of the two mechanisms, or gives both mechanisms but
  no valid change.
- **0 points:** says pruning "does not work" or gives no mechanism.

---

## Part C — Worked solutions and marking (2 × 5 points)

### C1 — Weight sizes and convolution FLOPs (LO1; 5 points)

**Given:** `P = 105,866` parameters.

**(a) Theoretical weight memory (2 points).**

`bytes = parameters × bytes_per_parameter`, with FP32 = 4 B, FP16 = 2 B, INT8 = 1 B.
`MB = bytes / 10^6`, `MiB = bytes / 2^20 = bytes / 1,048,576`.

| Precision | Bytes per parameter | Bytes | Decimal MB | MiB |
|---|---:|---:|---:|---:|
| FP32 | 4 | `105,866 × 4 = 423,464 B` | `423,464 / 10^6 = 0.423464 ≈ 0.423 MB` | `423,464 / 1,048,576 = 0.403847 ≈ 0.404 MiB` |
| FP16 | 2 | `105,866 × 2 = 211,732 B` | `0.211732 ≈ 0.212 MB` | `0.201923 ≈ 0.202 MiB` |
| INT8 | 1 | `105,866 × 1 = 105,866 B` | `0.105866 ≈ 0.106 MB` | `0.100962 ≈ 0.101 MiB` |

**Marking.** 2 points: 1 point for the correct byte counts and decimal MB values for
all three precisions; 1 point for the correct MiB values for all three. Allow one row
to be off by a rounding unit (0.5) before deducting a full point. Deduct the unit
point when MiB is computed with 10^6 (or MB with 2^20).

**(b) FP32 → INT8 ratio (1 point).**

`423,464 / 105,866 = 4.00`, or directly `4 B per parameter / 1 B per parameter = 4×`.
INT8 is 4× smaller than FP32 (a 75% reduction in weight memory).

**Marking.** 1 point for "4×" or "4:1". "75% smaller" alone earns 0.5 because the
question asks for the ratio.

**(c) Convolution MACs and FLOPs (2 points).**

`MACs = H × W × Cout × Cin × Kh × Kw`
`= 14 × 14 × 32 × 16 × 3 × 3`
`= 196 × 32 × 16 × 9`
`= 903,168 MACs`.

`FLOPs = 2 × MACs = 2 × 903,168 = 1,806,336 FLOPs`
`= 1.806336 × 10^6 ≈ 1.81 MFLOPs`.

**Marking.** 2 points: 1 point for `903,168 MACs`; 1 point for `1,806,336 FLOPs`
(≈ 1.81 MFLOPs). If MACs are correct but the factor of 2 is omitted, award the MACs
point only. Bias terms are ignored in these estimates, as stated on the formula sheet.

### C2 — Affine quantization and symmetric signed int8 (LO4; 5 points)

**Given:** `[xmin, xmax] = [-2.0, 6.0]`, `[qmin, qmax] = [0, 255]`.

**(a) Scale and zero point (2 points).**

`s = (xmax - xmin) / (qmax - qmin) = (6.0 - (-2.0)) / (255 - 0) = 8.0 / 255 = 0.031372549... ≈ 0.03137`.

`z = round(qmin - xmin / s) = round(0 - (-2.0) / 0.0313725) = round(63.75) = 64`.

Units: `s` is real units per integer step; `z` is an integer code. With `z = 64`, the
effective real range is `[s(0 - 64), s(255 - 64)] = [-2.00784, 5.99216]`. Real zero maps
exactly to `q = 64`; the 6.0 endpoint is represented by `q = 255` and dequantizes to
5.99216.

**Marking.** 2 points: 1 point for `s = 8/255 ≈ 0.03137` (with the substitution shown);
1 point for `z = 64`. If `z = 63` (truncation instead of rounding) award the `s` point
only. A scale left as `8/255` is acceptable.

**(b) Quantize and dequantize (2 points).**

`q = clamp(round(x / s) + z, 0, 255)`, `x_hat = s × (q - z)`.

Worked row: `x = -1.5` → `x / s = -1.5 / 0.0313725 = -47.8125` → `round = -48` →
`q = -48 + 64 = 16` → `x_hat = 0.0313725 × (16 - 64) = 0.0313725 × (-48) = -1.505882`
→ error `= -1.505882 - (-1.5) = -0.005882`.

| x | `x / s` (working) | q | x_hat | error `x_hat - x` |
|---:|---:|---:|---:|---:|
| -1.5 | -47.8125 | 16 | -1.505882 | -0.005882 |
| 0.0 | 0.0 | 64 | 0.000000 | 0.000000 |
| 2.2 | 70.125 | 134 | 2.196078 | -0.003922 |
| 6.0 | 191.25 | 255 | 5.992157 | -0.007843 |

All four values avoided the rounding tie at `.5`; `round` is unambiguous.
`x = 0` maps exactly to the zero point (`q = 64`), so its error is zero. All errors
have magnitude at or below `s / 2 ≈ 0.0157` (rounding error is at most half a step).

**Marking.** 2 points: 0.5 per row when `q`, `x_hat`, and the error are all correct.
Award 0.25 for a row if `q` is correct but `x_hat` or the error has a minor arithmetic
slip. Award 0 if `q` is wrong. Accept `x_hat` and error rounded to 4–6 decimals.

**(c) Symmetric signed int8 (1 point).**

With `z = 0` and `qmax = 127`:

`s_sym = max(|xmin|, |xmax|) / 127 = max(2.0, 6.0) / 127 = 6 / 127 = 0.0472441`.

Consequences (any two earn credit):

1. **Coarser resolution for this range.** `s_sym` is about 1.51× larger than the
   asymmetric scale (`0.04724` vs `0.03137`), so quantization errors tend to be larger
   for the same data. For example, `x = 2.2` → `x/s = 46.57` → `q = 47` →
   `x_hat = 2.22047`, error `+0.02047`; `x = -1.5` → `q = -32` → `x_hat = -1.51181`,
   error `-0.01181`.
2. **Zero is exact and the positive endpoint is exact.** `x = 0` maps to `q = 0`, and
   `x = 6.0` maps to `q = 127` exactly. The grid covers approximately
   `[-6.047, 6.000]`.
3. **Unused negative codes.** The grid must cover `[-6, 6]`, so codes from `-128` to
   `-43` (about one-third of the 256 codes) represent values below `-2.0` that this
   range never uses.
4. **Operational simplicity.** Symmetric quantization has no zero-point offset and is
   common for weights (often per-channel); unsigned affine is often better for
   asymmetric activation ranges.

**Marking.** 1 point: 0.5 for the correct `s_sym = 6/127 ≈ 0.04724` and `z = 0`; 0.5
for two correct consequences (0.25 each). If only one consequence is given, award 0.75
total. A vague statement that "symmetric is simpler" without a consequence does not
earn the second half.

---

## Item → learning objective → points mapping

| Item | Format | Primary LO | Secondary LO | Points | Topic |
|---|---|---|---|---:|---|
| A1 | MCQ | LO1 | — | 1 | INT8 weight size of the 666,538-parameter CNN |
| A2 | MCQ | LO1 | — | 1 | 1 MAC = 2 FLOPs |
| A3 | MCQ | LO4 | — | 1 | Purpose of calibration data |
| A4 | MCQ | LO5 | — | 1 | QAT definition |
| A5 | MCQ | LO5 | — | 1 | Dynamic vs static PTQ |
| A6 | MCQ | LO3 | — | 1 | Unstructured pruning: effect and limitation |
| A7 | MCQ | LO3 | — | 1 | Resolution 640×640 → 320×320 (4× fewer FLOPs) |
| A8 | MCQ | LO6 | — | 1 | Role of ONNX |
| A9 | MCQ | LO7 | LO4, LO8 | 1 | Valid calibration data choice; reproducibility |
| A10 | MCQ | LO2 | LO7 | 1 | Benchmark protocol: warm-up, runs, median, p95, batch 1 |
| B1 | Short answer | LO6 | LO8 | 2 | Raw FP32 PyTorch model vs 1 TOPS INT8 NPU |
| B2 | Short answer | LO4 | — | 2 | Scale and zero point in affine quantization |
| B3 | Short answer | LO5 | — | 2 | Dynamic PTQ vs static PTQ vs QAT |
| B4 | Short answer | LO2 | — | 2 | Warm-up, many runs, median/p95 |
| B5 | Short answer | LO3 | — | 2 | Unstructured pruning: file size and runtime |
| C1 | Calculation | LO1 | — | 5 | FP32/FP16/INT8 sizes in MB and MiB; conv MACs/FLOPs |
| C2 | Calculation | LO4 | — | 5 | Affine quantization `[-2, 6] → uint8`; symmetric int8 |
| **Total** | | | | **30** | |

**Coverage.** Primary-LO points sum to 30: LO1 = 7 (A1, A2, C1); LO2 = 3 (A10, B4);
LO3 = 4 (A6, A7, B5); LO4 = 8 (A3, B2, C2); LO5 = 4 (A4, A5, B3); LO6 = 3 (A8, B1);
LO7 = 1 (A9). LO8 is assessed directly by the Week 8 assignment, with secondary
evidence in A9 (recorded indices/seed) and B1 (Week 9 artifacts and readiness).

## General grading notes

- Mark the method as well as the final answer: a correct formula with a small
  arithmetic slip should retain the method mark for that part; a correct final number
  with no working may lose a mark where the question says "show your working".
- Accuracy: two decimals; deltas in percentage points (pp). This quiz's calculations
  use integers and exact ratios, so no accuracy rounding is involved.
- Units matter: decimal MB (10^6) and MiB (2^20) are distinct; a missing unit or the
  wrong unit loses the unit mark, not the whole item.
- No negative marking. For MCQ, only the letter counts; a correct letter with an
  incorrect reason still earns the point unless the item asks for reasoning.
