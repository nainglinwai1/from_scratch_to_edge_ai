---
marp: true
theme: week08
paginate: true
size: 16:9
footer: From Scratch to Edge AI · Week 8 · Session 1
---

<!-- _class: lead -->

# Thinking like an edge optimizer

## Week 8 · Session 1 — Model Optimization in Practice

105 minutes · Laptop or Colab · No board needed

> **Week 8 takeaway:** Optimization is an evidence-based trade-off: measure model size, accuracy, and latency before and after every change, and only trust numbers you measured fairly.

<!--
Speaker notes (0:00–0:01:30). Welcome everyone. Week 7 explained why edge AI needs optimization; today we learn how to measure and change a model. State the takeaway sentence and tell students we will repeat it at the end. No board is required today; the lab is Session 2.
-->

---

## Where we are: from theory to a deployable model

| Week | Question | What you build |
|---|---|---|
| 7 | Why optimize? | The memory, compute, and power constraints |
| **8 (now)** | How do we measure and shrink a model? | An ONNX (Open Neural Network Exchange) model, a calibration set, benchmark evidence |
| 9 | How does the NPU (neural processing unit) run it? | TPU-MLIR (the NPU compiler) emits `.cvimodel`, the NPU format |
| 10 | Does it work on the board? | A deployed pipeline on the LicheeRV Nano |
| 12 | Can you ship an application? | An edge vision capstone |

<!--
Speaker notes (0:01:30–0:03:30). Point out the pipeline: Week 7 named the constraints; Week 8 produces the FP32 ONNX model and calibration images; Week 9 compiles; Week 10 runs on the LicheeRV Nano; Week 12 is the capstone. Emphasise that "measure" sits between theory and deployment.
-->

---

## Session 1 at a glance

**By the end of this session you can:**

- **LO1** — Estimate parameter memory (FP32, FP16, INT8) and the arithmetic of a convolution.
- **LO2** — Explain latency, throughput in frames per second (FPS), and the accuracy–latency–size trade-off.
- **LO3** — Compare pruning, knowledge distillation, input-resolution reduction, and quantization.
- **LO4** — Compute affine quantization with scale and zero point, and explain calibration.
- **LO5** — Choose dynamic quantization, static post-training quantization (PTQ), or quantization-aware training (QAT) for an NPU target.

**Agenda:** Welcome & roadmap (7 min) → Measure (20) → Toolbox (20) → Break (10) → Quantization deep dive (28) → Checkpoints & misconceptions (15) → Wrap-up (5) — total 105 minutes

<!--
Speaker notes (0:03:30–0:05:00). Walk through the objectives quickly; they map to the module learning objectives LO1–LO5. Mention the break at roughly 0:47; Checkpoint 1 comes right after FLOPs, and Checkpoint 2 follows the break at 1:25. Tell students the lab in Session 2 turns every calculation into a measurement.
-->

---

## The edge question: what has to fit?

- The LicheeRV Nano's **SG2002 system-on-chip (SoC)** has a **neural processing unit (NPU)** rated **1 TOPS** (trillion operations per second) for INT8 (8-bit integer) arithmetic.
- **256 MiB memory** (the vendor spec writes "256 MB") is shared with Linux — weights, activations, runtime, and the OS all compete for it.
- Week 6 CIFAR-10 CNN: 666,538 parameters → **2.67 MB in FP32** (32-bit float), 1.33 MB in FP16 (16-bit float), 0.67 MB in INT8.
- A 30-million-parameter detector: **120.0 MB in FP32** → 30.0 MB in INT8. In FP32 it would take almost half the board.

> Weights + activations + runtime + Linux must fit together. What can we measure — and what can we change — to make a model fit?

<!--
Speaker notes (0:05:00–0:07:00). Start with the concrete budget. Ask: "The SG2002 has a 1 TOPS INT8 NPU and 256 MiB shared with Linux. Our Week 6 CIFAR-10 CNN is only 2.67 MB in FP32; a 30-million-parameter detector is 120 MB. Why is that a problem?" Let students answer: weights plus activations plus Linux must all fit. Note the vendor writes "256 MB", but the binary unit MiB is what the board actually reports; we say 256 MiB and keep headroom.
-->

---

<!-- _class: dense -->

## Measure first: parameter memory

- **Parameter** — a learnable weight or bias, fixed after training and stored in the model file.
- **Activation** — an intermediate tensor; memory grows with input size and batch size.

```text
weight_bytes = parameter_count × bytes_per_parameter
FP32 = 4 B   FP16 = 2 B   INT8 = 1 B
MB = bytes / 1,000,000      MiB = bytes / 1,048,576
```

| Model | Parameters | FP32 | FP16 | INT8 |
|---|---:|---:|---:|---:|
| TinyCNN (this week) | 105,866 | 423,464 B = 0.423 MB | 211,732 B = 0.212 MB | 105,866 B = 0.106 MB |
| Week 6 CIFAR-10 CNN | 666,538 | 2,666,152 B = 2.67 MB | 1.33 MB | 666,538 B = 0.67 MB |
| 30M-parameter detector | 30,000,000 | 120.0 MB | 60.0 MB | 30.0 MB |

<p class="note">MB is decimal (10<sup>6</sup> B); MiB is binary (2<sup>20</sup> = 1,048,576 B): 120.0 MB = 114.4 MiB. State the unit.</p>

<!--
Speaker notes (0:07:00–0:11:00). Derive the formula live. Ask students to predict TinyCNN's INT8 weight size before revealing the table: 105,866 × 1 byte = 105,866 B ≈ 0.106 MB. Emphasise the difference between a parameter (fixed cost, stored in the file) and an activation (variable cost, allocated at runtime). MB is decimal 10^6 bytes; MiB is binary 2^20 = 1,048,576 bytes. The ratio is 1.048576, so a byte count expressed in MiB is about 4.6% smaller than the same count in MB (a MiB is 4.86% larger than a MB); the 30M detector's 120.0 MB is 114.4 MiB. TinyCNN's FP32 weights are 0.423 MB but 0.404 MiB.
-->

---

## A model file is not the whole memory bill

- The ONNX file stores weights plus graph metadata, names, shapes, and operator fields; it **never** contains activation buffers.
- FP32 file **425,503 B** vs **423,464 B** of raw weights → **+2,039 B (+0.48%)** of graph metadata.
- Activations grow with input and batch: a 224×224 RGB input is 150,528 floats = **602,112 B (≈ 0.60 MB)**; a 16-channel feature map at that size is **3.2 MB (3,211,264 B)**.
- Answer "will it fit?" with a **runtime budget**: weights + activations + runtime overhead + OS.

> Files tell you the download size, not the peak memory.

<!--
Speaker notes (0:11:00–0:13:30). Use the word "activation" carefully: parameter memory is fixed; activation memory grows with batch size and input resolution. The ONNX file does not include runtime activation buffers. Show the arithmetic: 224 × 224 × 3 = 150,528 values; at 4 bytes each that is 602,112 B; 16 channels makes it 16 × 224 × 224 × 4 = 3,211,264 B ≈ 3.2 MB. That can dwarf a 0.4 MB model file. The FP32 file is 425,503 B against 423,464 B of raw weights; the 2,039-byte gap is graph metadata.
-->

---

## Measured ONNX file sizes: why not exactly 4×?

| ONNX file | Bytes | Compared with FP32 |
|---|---:|---:|
| `tinycnn_fp32.onnx` | 425,503 | 1.00× |
| `tinycnn_dynamic_int8.onnx` | 113,843 | 3.74× smaller |
| `tinycnn_static_int8.onnx` | 116,881 | 3.64× smaller |

- Raw INT8 weights are **4× smaller** (105,866 B vs 423,464 B); measured files shrink **3.74×** and **3.64×**.
- Extra bytes: graph metadata plus scales, zero points, and QDQ (QuantizeLinear → DequantizeLinear) nodes.
- Static is **3,038 B (≈ 2.7%) larger** than dynamic — the price of fixed quantization parameters that an NPU compiler can use.
- Reproducible from the shipped checkpoint; latency is not (it depends on the machine).

<!--
Speaker notes (0:13:30–0:16:00). Ask "Would you expect the quantized ONNX file to be exactly one quarter of the FP32 file?" The answer is no: raw weights shrink 4×, but files also carry graph metadata, scales, zero points, and nodes. TinyCNN shrank 3.64× (static) and 3.74× (dynamic). Static is 3,038 bytes larger than dynamic because QDQ adds explicit parameters and nodes. Tell students to report measured size, not the theoretical 4×.
-->

---

## Latency: one timing is not a measurement

- **Latency** — time for one inference at batch 1, in milliseconds. **Throughput (FPS)** — `FPS = 1000 / latency_ms`; 0.0394 ms ≈ 25,400 FPS (pre/post-processing excluded).
- Report the **median** (typical run) and **p95** (95% of runs are at or below it; 5% are slower).
- Warm up (100 runs in the reference), then time 1,000 runs at batch 1; keep machine, runtime, threads, and dtype constant.
- Never compare numbers measured under different conditions.

| Model | Median (ms) | p95 (ms) |
|---|---:|---:|
| ONNX FP32 | 0.0394 | 0.0429 |
| ONNX dynamic INT8 | 0.0592 | 0.0631 |
| ONNX static INT8 (QDQ) | 0.0236 | 0.0248 |

<p class="note">Reference: Intel Core Ultra 7 255HX CPU · ONNX Runtime 1.20.1 · batch 1 · 100 warm-up + 1,000 timed runs. Desktop latency is machine-dependent and does not predict the SG2002 NPU.</p>

<!--
Speaker notes (0:16:00–0:19:00). Define latency and throughput. 1000 / 0.0394 = 25,381, which we round to about 25,400 FPS; this ignores camera capture, preprocessing, and post-processing. Median is the typical run; p95 is the threshold that 95% of runs meet or beat, so 5% are slower. One timing is not a measurement. The reference numbers come from the demo: 100 warm-up runs, 1,000 timed runs, batch 1, fixed input, ONNX Runtime defaults identical for all models. Warn: absolute milliseconds will differ on a student's CPU; only compare numbers measured under the same conditions.
-->

---

## FLOPs and MACs: counting the arithmetic

- **FLOPs** (floating-point operations) count arithmetic; a **MAC** (multiply–accumulate) counts `a × b + c` as one step. **1 MAC = 2 FLOPs**.
- For a convolution with `Cin` input channels, `Cout` output channels, `Kh × Kw` kernel, and `H × W` output:

```text
MACs  = H × W × Cout × Cin × Kh × Kw
FLOPs = 2 × MACs
```

- 3×3, Cin 16, Cout 32, output 14×14 → **903,168 MACs = 1,806,336 FLOPs ≈ 1.81 MFLOPs** (million FLOPs).
- 3×3, Cin 3, Cout 16, output 32×32 → **442,368 MACs = 884,736 FLOPs ≈ 0.88 MFLOPs**.

> Against 1 TOPS, the 1.81 MFLOPs layer is 1.81 µs at peak — a floor, not a prediction. FLOPs compare architectures; they do not predict latency.

<!--
Speaker notes (0:19:00–0:22:00). Work one example on the board: 14 × 14 × 32 × 16 × 3 × 3 = 903,168. H and W are output sizes because the formula counts output positions. Biases add one addition per output — negligible in this estimate, but biases still count toward parameter memory. Some tools call MACs "ops", so state the convention. Compare with 1 TOPS: 1.806 million FLOPs / 10^12 operations per second = 1.81 µs at peak. That is a floor: memory movement, underused units, and overhead add time.
-->

---

## Checkpoint 1 — estimate before you benchmark

**1. Model size.** The Week 6 CIFAR-10 CNN has 666,538 parameters.
(a) Weight bytes in INT8? (b) In MB? (c) How many times smaller than FP32 raw weights? (d) Will the quantized ONNX file be exactly 4× smaller?

**2. Convolution arithmetic.** A 3×3 convolution has 32 input channels, 64 output channels, and an 8×8 output.
(a) MACs per forward pass? (b) FLOPs (1 MAC = 2 FLOPs)? (c) If the output were 4×4, by what factor would the arithmetic change?

> Try it on paper first — check units, then the formula.

<!--
Speaker notes (0:22:00–0:25:00). Give students time on paper. Circulate and listen for unit confusion (bytes vs MB, decimal vs binary) and for the difference between raw-weight ratio and file-size ratio. Do not reveal the answers until most students have attempted both parts.
-->

---

## Checkpoint 1 — answers

**1. Week 6 CIFAR-10 CNN**

- (a) 666,538 bytes. (b) 666,538 / 1,000,000 = 0.667 MB ≈ **0.67 MB** (0.636 MiB). (c) FP32 = 666,538 × 4 = 2,666,152 B = 2.67 MB → **exactly 4× smaller raw weights**.
- (d) No: files also hold graph metadata, scales, zero points, and possibly non-one-byte tensors. TinyCNN shrank 3.74× (dynamic) and 3.64× (static); expect a little under 4× and report the measured size.

**2. 32 → 64 channels, 8×8 output**

- (a) 8 × 8 × 64 × 32 × 3 × 3 = **1,179,648 MACs**. (b) 2 × 1,179,648 = **2,359,296 FLOPs ≈ 2.36 MFLOPs**.
- (c) At 4×4: 4 × 4 × 64 × 32 × 3 × 3 = 294,912 MACs — exactly **one quarter**.

<!--
Speaker notes (0:25:00–0:27:00). Checkpoint 1 answers — 4–5 minutes; match the question slide. Walk through each part. Common pitfall: saying the file will be exactly 4× smaller because weights are 4× smaller; point back to TinyCNN's 3.74× and 3.64×. For part 2c, ask why the arithmetic scales with output area: halving each output dimension quarters H × W. Ask where 0.636 MiB comes from (666,538 / 1,048,576).
-->

---

<!-- _class: dense -->

## The optimization toolbox: four levers, different trade-offs

| Technique | What it changes | Main benefit | Main risk / requirement |
|---|---|---|---|
| Unstructured pruning | Removes individual near-zero weights | Fewer stored parameters (with a sparse format) | Little speedup on dense hardware; needs sparse-aware runtime |
| Structured pruning | Removes whole filters or channels | Real speedup on dense hardware | Larger accuracy loss without fine-tuning |
| Knowledge distillation | Trains a small "student" to mimic a large "teacher" | Better accuracy for a small or fast model | Extra training pipeline; a teacher is needed |
| Input-resolution reduction | Smaller H×W inputs | FLOPs and activation memory drop ~4× when both dimensions halve | Small or distant objects become harder to detect |
| Quantization (INT8) | Lower-precision weights and activations | ~4× smaller weights, INT8 throughput, lower memory traffic | Accuracy drop; calibration effort; operator support; needs INT8 acceleration |

> Change one factor at a time — a common order is distillation → pruning → quantization — so any accuracy change is attributable.

<!--
Speaker notes (0:27:00–0:34:00). Use the trade-off table; give one concrete example per lever. (1) Pruning: removing weights does not speed up dense hardware unless kernels are sparse-aware. (2) Knowledge distillation: a small student learns a large teacher's softened class probabilities; no special hardware at inference. (3) Input resolution: halving both dimensions cuts convolution MACs and activation memory roughly 4×; TinyCNN's flatten-to-Gemm shape would need retraining. (4) Quantization: about 4× smaller weights and integer throughput, but only with the right kernels. Emphasise "change one thing at a time" so a drop is attributable.
-->

---

## Pruning: removing weights is not always a speedup

| | Unstructured pruning | Structured pruning |
|---|---|---|
| Removes | Individual low-magnitude weights | Whole filters or channels |
| Result | Scattered zeros; a dense tensor plus a mask | Smaller dense tensors |
| Speedup | Only with a sparse-aware runtime; dense hardware still multiplies by zero | Real speedup on standard dense hardware |
| Cost | File does not shrink without a sparse format; accuracy loss | Usually needs fine-tuning; larger accuracy loss |

- PyTorch `torch.nn.utils.prune.l1_unstructured` zeroes weights but keeps a dense tensor and a mask (Exercise 3).
- **Deep Compression** (Han et al., 2015): pruning + quantization + lossless Huffman coding shrank AlexNet **240 MB → 6.9 MB (35×)** without accuracy loss — a pipeline, not pruning alone.
- File size only? Quantization. Unstructured pruning only pays off with sparse storage.

<!--
Speaker notes (0:34:00–0:40:00). This is where students often expect magic. Unstructured pruning removes individual low-magnitude weights, leaving scattered zeros; dense hardware still multiplies by zero, and PyTorch keeps a dense tensor plus a mask, so the file does not shrink. That is exactly what Exercise 3 measures. Structured pruning removes whole filters or channels, yielding smaller dense tensors and real speedups, but usually needs fine-tuning. Deep Compression combined pruning, quantization, and Huffman coding to shrink AlexNet 240 MB to 6.9 MB (35×) — a pipeline, not pruning alone.
-->

---

## Quantization: fewer bits, integer datapaths

- **FP32 → FP16 → INT8**: going from 4-byte to 1-byte weights cuts weight storage and memory traffic **4×**; 8-bit integers give 256 levels.
- The SG2002 NPU's multiply–accumulate arrays are **integer units** rated 1 TOPS INT8 — FP32 is not its native mode.
- Benefits: ~4× smaller weights, INT8 MAC throughput, lower memory bandwidth.
- Costs and risks: accuracy loss, calibration effort, and missing INT8 kernels or operator support.
- On this task static INT8 moves 98.49% → 98.44% (−0.05 percentage points, pp); harder tasks can lose more.

> Quantization is one lever among four — but for the SG2002 it is central.

<!--
Speaker notes (0:40:00–0:47:00). Present quantization as one lever among four, not the only tool. FP16 is an intermediate option; INT8 is the target for the SG2002 because its NPU datapath is integer. Risks: accuracy loss, calibration effort, and operator support; this module's MNIST drop is only 0.05 pp, but harder tasks lose more. Connect to the Week 7 theory and the Week 9 compiler.
-->

---

## Affine quantization: scale s and zero point z

```text
s = (xmax - xmin) / (qmax - qmin)        real units per integer step
z = round(qmin - xmin / s)               integer code for real value 0

quantize:   q = clamp(round(x / s) + z, qmin, qmax)
dequantize: x_hat = s × (q - z)
```

- `x` is the real value, `q` the integer code, and `x_hat` the dequantized value; `xmin`/`xmax` are the observed real range, `qmin`/`qmax` the code limits.
- Rounding snaps values to grid points spaced `s` apart → error is at most about `s/2` before clipping.
- `z` shifts the grid: real zero maps to an exact integer code (code 0 need not mean real zero).

> Clipping is worse than rounding: a value of 2.5 outside [-1.0, 2.0] clamps to 255 and returns 2.0.

<!--
Speaker notes (0:57:00–1:02:00). Derive s and z on the board. s is the real value of one integer step; z is the integer code that represents real zero. Quantize: divide by s, round, add z, clamp. Dequantize: subtract z, multiply by s. Rounding error is at most about s/2 before clipping. Clipping is much worse than rounding: anything outside the calibrated range saturates. Ask students what z would be for the example range [-1.0, 2.0] with uint8; hold the answer for the next slides.
-->

---

## The mapping, visually

![Affine quantization mapping from real values [-1.0, 2.0] to uint8 codes [0, 255] with scale 0.0117647 and zero point 85; the example x = 0.55 maps to q = 132 and dequantizes to 0.55294](../../../shared/diagrams/quantization-mapping.svg)

<!--
Speaker notes (1:02:00–1:06:00). Walk through the diagram: the real number line from -1.0 to 2.0 maps onto integer codes 0 to 255; code 85 is real zero. The example x = 0.55 maps to q = round(0.55 / 0.0117647) + 85 = 47 + 85 = 132; dequantize: 0.0117647 × (132 - 85) = 0.55294, an error of +0.00294. The formula card repeats s, z, quantize, and dequantize. Remind students that q = 0 maps to -1.0 and q = 255 maps to 2.0 for this range.
-->

---

<!-- _class: dense -->

## Worked example: unsigned 8-bit on [-1.0, 2.0]

- uint8 (qmin 0, qmax 255), range [-1.0, 2.0] → `s = 3.0 / 255 = 0.0117647`; `z = round(0 − (−1.0) / s) = 85`.

| x | q | x_hat | error |
|---:|---:|---:|---:|
| -0.90 | 8 | -0.90588 | -0.00588 |
| -0.25 | 64 | -0.24706 | +0.00294 |
| 0.55 | 132 | 0.55294 | +0.00294 |
| 1.37 | 201 | 1.36471 | -0.00529 |
| 2.00 | 255 | 2.00000 | 0.00000 |

- Example: `x = -0.25` → `q = 64`, `x_hat = -0.24706`, error `+0.00294`.
- All errors are at or below `s/2 = 0.00588` (the tie at x = -0.90 equals s/2); real zero is code 85 (round-trips exactly); forcing `z = 0` would clip negatives.
- **Tie rule:** x = -0.90 → x/s = -76.5; ties **away from zero** → -77 → q = 8. Python's `round()` (half-to-even) gives q = 9; Exercise 2 implements the tie rule.

<!--
Speaker notes (1:06:00–1:10:30). Work x = -0.25 step by step: -0.25 / 0.0117647 = -21.25, rounds to -21, plus 85 gives q = 64; dequantized: 0.0117647 × (64 - 85) = -0.24706; error +0.00294. All errors are at or below s/2 = 0.00588 — the tie at x = -0.90 reaches exactly s/2. Why does z = 85 exist? For unsigned types, real zero maps to code 85; it round-trips exactly, so padding zeros stay zeros, and [-1.0, 2.0] uses all 256 codes. The tie case at x = -0.90 is important: x/s = -76.5; our course rule rounds ties away from zero to -77, so q = 8. Python's built-in round() uses round-half-to-even and would give -76, q = 9. Exercise 2 implements the tie rule explicitly; the quiz avoids tie values. ONNX Runtime's QuantizeLinear rounds x/s half-to-even, so it returns q = 9 at this exact tie; non-tie values agree.
-->

---

## Worked example: symmetric signed 8-bit on [-0.5, 0.5]

- qmin = -128, qmax = 127, z = 0 → `s = max(|xmin|, |xmax|) / 127 = 0.5 / 127 = 0.00393701`.
- `q = clamp(round(x / s), -128, 127)`; `x_hat = s × q`.

| x | q | x_hat |
|---:|---:|---:|
| -0.31 | -79 | -0.31102 |
| 0.20 | 51 | 0.20079 |
| 0.50 | 127 | 0.50000 |

- -0.5 maps to -127, not -128: dividing by 127 keeps the positive endpoint exact; code -128 stays unused.
- Quantizer and runtime must agree on the convention.
- Trained weights cluster near zero → symmetric (often per-channel); ReLU outputs are non-negative → asymmetric (usually per-tensor).

<!--
Speaker notes (1:10:30–1:14:00). Symmetric quantization sets z = 0, so zero is exact automatically. s = max(|xmin|, |xmax|) / 127 = 0.5 / 127 = 0.00393701. Check examples: -0.31 / s = -78.74 → q = -79 → x_hat = -0.31102; 0.20 / s = 50.8 → q = 51 → x_hat = 0.20079; 0.50 / s = 127 → 0.50000. Note -0.5 maps to -127, not -128: code -128 is unused; the quantizer and runtime must agree. Weights usually use symmetric quantization, often per-channel; post-ReLU activations use asymmetric.
-->

---

## Symmetric vs asymmetric; per-tensor vs per-channel

| Aspect | Symmetric | Asymmetric |
|---|---|---|
| Zero point | Fixed at 0 | Computed; usually nonzero |
| Range | Centered on zero; int8 [-128, 127] | Arbitrary; often uint8 [0, 255] |
| Best for | Data near zero, such as weights (often per-channel) | One-sided data, such as post-ReLU (max(0, x)) activations (usually per-tensor) |

- **Per-tensor** uses one `(s, z)` for the whole tensor; **per-channel** uses one per channel — each output channel of a convolution or row of a weight matrix.
- Ranges [-1, 1] and [-100, 100]: a per-tensor scale from 100 squeezes the first channel into a few codes; per-channel fixes this with a few extra values and more complex kernels.
- Session 2: `per_channel=True` applies to weights; activations stay per-tensor. Confirm your toolchain's support; Week 9 shows TPU-MLIR's expectations.

<!--
Speaker notes (1:14:00–1:17:30). Neither scheme is universally better. Trained weights cluster near zero, so symmetric is natural; ReLU outputs are non-negative, so asymmetric uint8 covers [0, xmax] with 256 codes. For per-tensor vs per-channel, use the two-range example: if one channel spans [-1, 1] and another [-100, 100], a single scale derived from 100 squeezes the first channel into a handful of codes. Per-channel gives each channel its own scale at the cost of more values and more complex kernels. In Session 2, per_channel=True applies to weights; activations stay per-tensor. Week 9 will show what TPU-MLIR expects.
-->

---

## Calibration set: representative, not convenient

- Static quantization fixes activation ranges before deployment by running **forward passes only** over a small sample while recording minima and maxima.
- **Training split only** — never test data; the test set stays held out.
- **100–500 inputs** typical; the demo uses **300 training images with seed 42**.
- Match deployment preprocessing exactly: normalization, resize, channel order, dtype.
- Sample across classes and conditions; avoid one-class or corrupted data. Record seed and indices.
- Narrow ranges clip; outlier-stretched ranges coarsen ordinary values.

> Calibration is cheap — choose deployment-like data.

<!--
Speaker notes (1:17:30–1:21:00). Static quantization needs a calibration set to estimate activation ranges; it runs forward passes only, recording min/max. Rules: draw from the training split, never the test split; 100–500 inputs is typical and the demo uses 300 sampled with random.Random(42).sample(range(60000), 300); preprocessing must match deployment exactly (normalization, resize, channel order, dtype); sample across classes and conditions; record the seed and indices. Narrow ranges clip; outlier-stretched ranges coarsen ordinary values. Ask students what goes wrong if you calibrate on test images: the held-out estimate is contaminated.
-->

---

<!-- _class: dense -->

## Dynamic, static PTQ, or QAT?

| Method | Weights | Activations | Calibration data? | Effort | Typical use |
|---|---|---|---|---|---|
| Dynamic quantization | INT8 ahead of time | Quantized at runtime | No | Low | Quick CPU baseline; linear-heavy models |
| Static PTQ | INT8 ahead of time | INT8; ranges fixed by calibration | Yes (100–500 samples) | Medium | **Standard starting point for INT8 NPUs** |
| QAT | INT8-aware during training | Simulated during training | Training data | High | When PTQ accuracy is unacceptable |

- **Dynamic** computes activation scales at runtime — no calibration, but per-call overhead can outweigh savings on a small CPU model (Session 2).
- **Static PTQ** freezes scales as constants for fixed-point integer kernels; **QAT** simulates quantization in training so weights adapt to rounding error (highest effort, best recovery — still validate on the held-out test).
- For an INT8 NPU: **static PTQ → audit calibration and per-channel weights → QAT** if the drop is unacceptable.

<!--
Speaker notes (1:21:00–1:25:00). Dynamic quantization quantizes weights ahead of time and computes activation scales during every inference. It needs no calibration data, but that per-inference work can outweigh savings on a small CPU model. Static PTQ freezes activation scales from calibration data; that fixed-point graph is what an INT8 NPU expects. QAT simulates quantization during training so weights adapt to rounding error; it costs the most and is used when static PTQ loses too much accuracy. Even with QAT, validate on the held-out test set. For an INT8 NPU, start with static PTQ; audit calibration; try per-channel weights; then QAT. Dynamic is a CPU baseline, not the NPU path.
-->

---

## Checkpoint 2 — math and method choice

**1. Affine math.** Unsigned 8-bit (qmin = 0, qmax = 255), observed real range [-2.0, 6.0].
(a) Compute `s` and `z`. (b) Encode `x = 0.0` and `x = 6.0`: give `q`, `x_hat`, and the error. (c) Is the error on 6.0 within `s/2`?

**2. Method choice.** A detector targets the SG2002 NPU. FP32 reaches **71.2% mean average precision (mAP)**; static PTQ reaches **67.9%**, below the **70%** launch requirement. Dynamic quantization reaches **70.7%** on their CPU. They have 20,000 labeled training images and one GPU-day. What do you recommend, in order?

<!--
Speaker notes (1:25:00–1:31:30). Give students 4 minutes for part 1 and 2 minutes to discuss part 2 with a neighbour. Hints for part 1: compute s first; z = round(0 - (-2.0)/s); check that x = 0 maps to q = z exactly. For part 2, ask which model actually matches the NPU's fixed-point execution model, and what could explain a 3.3-point static PTQ drop before jumping to QAT.
-->

---

## Checkpoint 2 — answers

**1. Affine math**

- `s = (6.0 − (−2.0)) / 255 = 8.0 / 255 = 0.0313725`; `z = round(0 − (−2.0) / s) = round(63.75) = 64`.
- `x = 0.0`: `q = 64`, `x_hat = 0.0`, error `0.0`. `x = 6.0`: `6.0/s = 191.25 → 191`; `q = 255`; `x_hat = 5.99216`; error `-0.00784`.
- `s/2 = 0.01569` → error on 6.0 is within `s/2`; real zero round-trips exactly.

**2. Method choice**

- Do **not** ship dynamic: runtime activation ranges are a CPU baseline, not the NPU's fixed-point execution model.
- **Audit static PTQ first:** training-split calibration, 100–500 representative samples, deployment-matched preprocessing, per-channel weights, held-out accuracy.
- If still below 70%: **QAT** (quantization-aware training) from the FP32 checkpoint; keep the fine-tune short (one GPU-day is tight) and leave margin above 70%.

<!--
Speaker notes (1:31:30–1:35:00). Part 1: s = 8.0 / 255 = 0.0313725; z = round(63.75) = 64; x = 0 maps to q = 64 and x_hat = 0 exactly; x = 6 maps to 191.25 → 191, q = 255, x_hat = 5.99216, error -0.00784, inside s/2 = 0.01569. Part 2: dynamic looks attractive at 70.7%, but it quantizes activations at runtime while the NPU uses fixed scales; do not ship it. Audit the static run first: a 3.3-point drop can come from calibrating on the wrong split, wrong preprocessing, or too few samples. If static still misses 70%, QAT from the FP32 checkpoint is the fallback; leave margin.
-->

---

<!-- _class: dense -->

## Common misconceptions (1 of 2)

| Myth | Reality |
|---|---|
| "Lower precision always means lower latency." | On the reference desktop CPU: FP32 0.0394 ms median, dynamic INT8 **0.0592 ms (slower)**, static INT8 0.0236 ms. Speed depends on efficient INT8 kernels and whether the model is compute- or memory-bound; INT8 pays off on integer datapaths such as the SG2002 NPU. |
| "A smaller file means less runtime memory." | The file holds weights and metadata; runtime memory also includes activations, runtime overhead, and the OS. Activations scale with batch size and resolution and can dominate. |
| "Pruning always shrinks the file and speeds up inference." | Unstructured pruning leaves dense tensors: dense hardware still multiplies by zero, and the file does not shrink without a sparse format. Structured pruning gives dense speedups but usually needs fine-tuning. |

<!--
Speaker notes (1:35:00–1:37:30). Ask students to restate each misconception in their own words before revealing the reality. Use the actual numbers: FP32 0.0394 ms, dynamic 0.0592 ms, static 0.0236 ms. Emphasise that a smaller download does not guarantee lower peak memory, and that Exercise 3 will show a pruned dense file whose disk size does not drop.
-->

---

<!-- _class: dense -->

## Common misconceptions (2 of 2)

| Myth | Reality |
|---|---|
| "Quantization is just coarse rounding that ruins accuracy." | It is a deliberate affine mapping with scale and zero point, often per-channel weights, and calibration for activations. Here static INT8 scores 98.44% against 98.49% for FP32 — 0.05 pp. Harder tasks can lose more, hence measurement and QAT. |
| "Calibrate on the test set, because that is the real data." | The test set must stay held out; using it to choose activation ranges contaminates your accuracy estimate. Calibrate on the training split with deployment-matched preprocessing. |
| "Dynamic quantization is the obvious choice because it needs no calibration data, so ship it to the NPU." | Dynamic is convenient for a CPU baseline, but NPUs expect fixed calibrated scales. Static PTQ — or QAT when accuracy demands — is the path to an INT8 NPU. |

<!--
Speaker notes (1:37:30–1:40:00). Quantization is not careless rounding: it is an affine map with s and z, per-channel weights, and calibration. The MNIST drop is 0.05 pp, but harder tasks can lose more; always measure. Calibrating on test data leaks the evaluation set and makes your accuracy estimate optimistic. Dynamic quantization is a CPU baseline; the NPU path is static PTQ, with QAT as the accuracy fallback.
-->

---

<!-- _class: compact -->

## Key takeaways

- **Estimate first:** weight bytes = parameters × 4 / 2 / 1 for FP32 / FP16 / INT8; MB = 10⁶ B, MiB = 2²⁰ B; file size ≠ runtime memory.
- **Arithmetic:** MACs = H × W × Cout × Cin × Kh × Kw; 1 MAC = 2 FLOPs; FLOPs do not predict latency.
- **Measure fairly:** warm up, run many, report median and p95; FPS = 1000 / latency_ms; keep conditions constant.
- **Four levers:** pruning (unstructured vs structured), distillation, resolution reduction, quantization; change one factor at a time.
- **Affine:** scale `s`, zero point `z`; symmetric (`z = 0`) for weights, asymmetric for activations; per-channel weights; error ≤ ~`s/2` before clipping.
- **For an INT8 NPU:** 100–500 representative training images for calibration; static PTQ first; QAT only if accuracy drops too far.

> **Week 8 takeaway:** Optimization is an evidence-based trade-off: measure model size, accuracy, and latency before and after every change, and only trust numbers you measured fairly.

<!--
Speaker notes (1:40:00–1:42:30). Recite the takeaway sentence together. Ask students to name the right lever for a given failure: model does not fit → quantize and budget activations; latency too high → INT8 where accelerated, then structured pruning; file size only → quantization (unstructured pruning only with sparse storage); small-model accuracy too low → distill; excess sensor resolution → reduce input size and check small objects. This is the bridge to Session 2.
-->

---

## Homework & next session

**Before Session 2**

- **Exercise 1 — Model budget (~20 min):** weight memory (FP32/FP16/INT8) and conv FLOPs/MACs for TinyCNN and the Week 6 CNN; decide what fits the 256 MiB board.
- **Install & verify:** `python -m pip install -r requirements.txt`; check ONNX 1.17.0 and ONNX Runtime 1.20.1.
- **Read:** ONNX Runtime quantization, `torch.onnx.export`, Jacob et al. (2018), Han et al. (2015), Hinton et al. (2015) in `references.md`.

**Next — Session 2 lab**

Export TinyCNN (opset 17) → validate with `onnx.checker` and ONNX Runtime (max abs diff 1.371 × 10⁻⁶) → dynamic + static INT8 with 300 calibration images → full 10,000-image accuracy and median/p95 benchmark.

<!--
Speaker notes (1:42:30–1:45:00). Assign Exercise 1 (about 20 minutes) and ask students to submit notebook cells with units on every number, no MB/MiB mixing, and one MAC = two FLOPs. Ask them to install and verify the Session 2 stack with the command shown; if ModuleNotFoundError: onnxruntime appears, install into the notebook kernel's environment. Ask them to read the annotated references for ONNX Runtime quantization, torch.onnx.export, Jacob et al., Han et al., and Hinton et al. Preview Session 2: export TinyCNN with opset 17, validate with onnx.checker and ONNX Runtime (reference max abs diff 1.371 × 10^-6), quantize with 300 calibration images, and benchmark on the full 10,000-image test set with 100 warm-up runs and 1,000 timed runs.
-->
