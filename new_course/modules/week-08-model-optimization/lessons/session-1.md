# Week 8 · Session 1 — Thinking like an edge optimizer

| Field | Value |
|---|---|
| **Module** | Week 8 — Model Optimization in Practice (From Scratch to Edge AI) |
| **Session** | 1 of 2 |
| **Duration** | 105 minutes (fits a 90–120 minute slot) |
| **Audience** | University students and hobbyists who completed Weeks 1–7 |
| **Prerequisites** | Weeks 1–7; basic CNN familiarity (Weeks 4–6); a laptop or Google Colab. No board needed. |
| **Materials** | Session 1 slides; paper or notes; `demos/week08_support.py` for reference. |
| **Learning objectives addressed** | LO1, LO2, LO3, LO4, LO5 (LO6–LO7 previewed in Session 2) |

> **Week 8 takeaway:** Optimization is an evidence-based trade-off: measure model size, accuracy, and latency before and after every change, and only trust numbers you measured fairly.

## Session plan

| Time | Section | Content |
|---|---|---|
| 0:00–0:07 | 1. Welcome and roadmap | Week 7 → Week 8; the Week 8 → 9 → 10 → 12 pipeline. |
| 0:07–0:27 | 2. Measure before you optimize | Parameters, weight memory, file size versus runtime memory, latency, throughput, FLOPs/MACs; Checkpoint 1. |
| 0:27–0:47 | 3. Optimization toolbox | Pruning, distillation, resolution reduction, quantization overview, when to use each. |
| 0:47–0:57 | Break | — |
| 0:57–1:25 | 4. Quantization deep dive | Affine mapping, `s` and `z`, symmetric/asymmetric, per-tensor/per-channel, calibration, quantization methods. |
| 1:25–1:35 | 5. Guided practice and checkpoints | Checkpoint 2 (affine math and method choice), calibration design. |
| 1:35–1:40 | 6. Common misconceptions | Corrections and discussion. |
| 1:40–1:45 | 7. Wrap-up and homework | Summary, Exercise 1, install `onnx`/`onnxruntime`, Session 2 preview. |

## 1. Welcome and roadmap

Week 7 asked why edge AI needs optimization; today asks how to make a model fit. The LicheeRV Nano's SG2002 system-on-chip (SoC) contains a neural processing unit (NPU) rated at 1 TOPS for INT8 (8-bit integer) arithmetic — a trillion operations per second — and 256 MiB of memory (vendor spec 2 Gbit, labelled "256 MB") that Linux also uses. The Week 6 CIFAR-10 CNN has 666,538 parameters (2.67 MB in FP32, 32-bit floating point); a 30-million-parameter detector needs 120 MB in FP32 or 30 MB in INT8. Weights, activations, and Linux share that memory; the FP32 detector would take almost half the board.

| Week | Question | What you build |
|---|---|---|
| 7 | Why optimize? | The memory, compute, and power constraints. |
| **8 (now)** | How do we measure and shrink a model? | An ONNX (Open Neural Network Exchange) model, a calibration set, benchmark evidence. |
| 9 | How does the NPU run it? | TPU-MLIR (the NPU compiler) emits `.cvimodel`, the NPU format. |
| 10 | Does it work on the board? | A deployed pipeline on the LicheeRV Nano. |
| 12 | Can you ship an application? | An edge vision capstone. |

By the end you can estimate weight bytes, layer arithmetic, and representation effects.

## 2. Measure before you optimize

### 2.1 Parameters and activations

A **parameter** is a learnable weight or bias, fixed after training and stored in the file. An **activation** is an intermediate tensor produced during inference; its size grows with the input shape and batch size. Parameters are a fixed cost and activations a variable one. Runtime memory is weights + activation buffers + runtime overhead + the operating system.

### 2.2 Parameter memory

```text
weight_bytes = parameter_count × bytes_per_parameter
FP32 = 4 bytes   FP16 = 2 bytes (16-bit float)   INT8 = 1 byte
decimal MB  = bytes / 1,000,000     binary MiB = bytes / 1,048,576
```

| Model | Parameters | FP32 | FP16 | INT8 |
|---|---:|---:|---:|---:|
| TinyCNN (this week) | 105,866 | 423,464 B = 0.423 MB | 211,732 B = 0.212 MB | 105,866 B = 0.106 MB |
| Week 6 CIFAR-10 CNN | 666,538 | 2,666,152 B = 2.67 MB | 1.33 MB | 666,538 B = 0.67 MB |
| 30M-parameter detector | 30,000,000 | 120.0 MB | 60.0 MB | 30.0 MB |

**MB versus MiB.** MB is decimal (10^6 bytes); MiB is binary (2^20 = 1,048,576 bytes). The ratio is 1.048576, so a byte count expressed in MiB is about 4.6% smaller than the same count in MB (equivalently, a MiB is 4.86% larger than a MB): TinyCNN's FP32 weights are 0.423 MB but 0.404 MiB, and the 30M detector's 120.0 MB is 114.4 MiB. Boards quote MiB, files use MB; state the unit and keep headroom under 256 MiB (the vendor's "256 MB").

### 2.3 File size versus runtime memory

| ONNX file | Bytes | Compared with FP32 |
|---|---:|---:|
| `tinycnn_fp32.onnx` | 425,503 | 1.00× |
| `tinycnn_dynamic_int8.onnx` | 113,843 | 3.74× smaller |
| `tinycnn_static_int8.onnx` | 116,881 | 3.64× smaller |

The FP32 file is 425,503 bytes against 423,464 bytes of raw weights; the 2,039-byte gap is protobuf graph metadata, names, shapes, and operator fields. Quantized files add scales, zero points, and quantization nodes, so they shrink 3.64× or 3.74×, not exactly 4×. Files never contain activation buffers. A 224×224 RGB input is 150,528 floats (602,112 B, about 0.60 MB); a 16-channel feature map at that size is 3,211,264 B (about 3.2 MB; 16 × 224 × 224 × 4 bytes). Peak activation memory can therefore dwarf the file. Answer "will it fit?" with a runtime budget, not a download size.

### 2.4 Latency, throughput, median, and p95

**Latency** is time per inference, usually milliseconds. **Throughput** at batch 1 is frames per second (FPS): `FPS = 1000 / latency_ms`; the reference median 0.0394 ms gives ≈ 25,400 FPS, excluding preprocessing and post-processing. One timing is not a measurement: run many and report the **median** (typical run) and **p95** (95% of runs are at or below it, so 5% are slower). Warm up first (100 runs in the reference) to skip initialization and frequency ramp, then time many (1,000). Record hardware, runtime version, batch size, and thread settings with every number.

### 2.5 FLOPs and MACs

**FLOPs** (floating-point operations) count arithmetic; **MACs** (multiply–accumulate operations) count `a × b + c` as one step. One MAC is two FLOPs; some tools call MACs "ops", so state the convention. For a convolution with `Cin` input channels, `Cout` output channels, `Kh × Kw` kernel, and `H × W` output:

```text
MACs  = H × W × Cout × Cin × Kh × Kw   (dense convolution, groups = 1)
FLOPs = 2 × MACs
```

For grouped or depthwise convolutions, divide the MACs by `groups`.

- 3×3, Cin 16, Cout 32, 14×14 output: 14 × 14 × 32 × 16 × 3 × 3 = 903,168 MACs = 1,806,336 FLOPs ≈ 1.81 MFLOPs.
- 3×3, Cin 3, Cout 16, 32×32 output: 32 × 32 × 16 × 3 × 3 × 3 = 442,368 MACs = 884,736 FLOPs ≈ 0.88 MFLOPs.

`H` and `W` are output sizes because the formula counts output positions. Biases add one addition per output — negligible here, but still parameters. Against 1 TOPS, the 1.81 MFLOPs layer is 1.81 µs at peak: a floor, not a prediction, since memory movement and underused units add time. FLOPs compare architectures; they do not predict latency.

## 3. The optimization toolbox

| Technique | What it changes | Main benefit | Main risk or cost | Hardware requirement |
|---|---|---|---|---|
| Unstructured pruning | Removes individual near-zero weights | Fewer stored parameters (with a sparse format) | Irregular sparsity; little speedup on dense hardware; accuracy loss | Sparse-aware runtime for real speedup |
| Structured pruning | Removes whole filters or channels | Real speedup on dense hardware | Larger accuracy loss without fine-tuning | Standard dense hardware |
| Knowledge distillation | Trains a small student to mimic a large teacher | Smaller or faster model with better accuracy than training small from scratch | Extra training pipeline; a teacher is needed | None specific |
| Input-resolution reduction | Smaller H×W inputs | FLOPs and activation memory drop quadratically (half the size → roughly 4× less) | Small or distant objects become harder to detect | None; accuracy risk |
| Quantization (INT8) | Lower-precision weights and activations | About 4× smaller weights, INT8 multiply throughput, lower memory bandwidth | Accuracy drop; calibration effort; operator support | INT8 hardware acceleration (NPU or CPU vector units) |

**Pruning.** *Unstructured* pruning removes individual low-magnitude weights, leaving scattered zeros. Sparse formats can exploit them, but dense hardware still multiplies by zero and a dense file does not shrink; PyTorch's `torch.nn.utils.prune.l1_unstructured` (Exercise 3; note `import torch.nn.utils.prune as prune`) zeroes weights while keeping a dense tensor and a mask; call `prune.remove()` to bake the mask into the dense tensor before measuring file size (before removal, PyTorch stores `weight_orig` plus a mask, so the checkpoint is larger). *Structured* pruning removes whole filters or channels, yielding smaller dense tensors and real speedups, at the cost of coarser granularity and usually fine-tuning. Deep Compression (Han et al., 2015) combined pruning, quantization, and Huffman coding to shrink AlexNet from 240 MB to 6.9 MB (35×) without accuracy loss — a pipeline, not pruning alone.

**Knowledge distillation.** A small student learns from a large teacher's softened class probabilities, often plus the true labels. Soft targets convey class relationships that hard labels do not, so the student can beat one trained from scratch. Costs: an extra training pipeline and a teacher; inference needs no special hardware. Hinton, Vinyals, and Dean (2015) introduced the method.

**Input-resolution reduction.** Convolution work scales with output H×W, so halving both dimensions cuts MACs and activation memory roughly 4×: the 903,168-MAC layer becomes 225,792 MACs at 7×7. Small or distant objects may vanish, and a fixed flattened input (TinyCNN's `Flatten` → `Gemm`) needs shape changes or retraining. No new hardware is required.

**Quantization overview.** FP32 → FP16 → INT8 means 4× less weight storage and memory traffic, plus native speed on integer multiply–accumulate units. Risks: accuracy loss, calibration effort, and missing INT8 kernels. This module's MNIST drop is only 98.49% → 98.44%, but harder tasks lose more. For the SG2002, quantization is central because its NPU datapath is integer.

**When to use each.** Model does not fit: quantize and budget for activations. Latency too high: INT8 where accelerated, then structured pruning. File size only: quantization; unstructured pruning only with sparse storage. Small-model accuracy too low: distill. Excess sensor resolution: reduce the input and check small objects. Change one thing at a time — distillation → pruning → quantization is common — so any drop is attributable.

## 4. Quantization deep dive

Quantization maps real values onto integer codes: INT8 gives 256. Symmetric and asymmetric schemes are affine maps built from scale `s` and zero point `z`.

### 4.1 The affine mapping

```text
quantize:   q = clamp(round(x / s) + z, qmin, qmax)
dequantize: x_hat = s × (q - z)

s = (xmax - xmin) / (qmax - qmin)    real units per integer step
z = round(qmin - xmin / s)           integer code for real value 0
```

`x` is real, `q` the code, `x_hat` the dequantized value. Rounding snaps values to grid points spaced `s` apart, so error is at most about `s/2` before clipping.

### 4.2 Worked example: unsigned 8-bit on [-1.0, 2.0]

```text
qmin = 0, qmax = 255, xmin = -1.0, xmax = 2.0
s = (2.0 - (-1.0)) / (255 - 0) = 3.0 / 255 = 0.0117647
z = round(0 - (-1.0) / 0.0117647) = round(85.0) = 85
```

| x | q | x_hat | error |
|---:|---:|---:|---:|
| -0.90 | 8 | -0.90588 | -0.00588 |
| -0.25 | 64 | -0.24706 | +0.00294 |
| 0.55 | 132 | 0.55294 | +0.00294 |
| 1.37 | 201 | 1.36471 | -0.00529 |
| 2.00 | 255 | 2.00000 | 0.00000 |

For `x = -0.25`, `x / s = -21.25` rounds to -21; adding 85 gives `q = 64`; `x_hat = 0.0117647 × (64 - 85) = -0.24706`, error +0.00294. All errors are at or below `s/2 = 0.00588` (the tie at x = -0.90 reaches exactly s/2). A value of 2.5 would clamp to 255 and return 2.0 — clipping is far worse than rounding. At the tie `x = -0.90`, `x / s = -76.5`. In this course `round` means round to the nearest integer with ties away from zero, so -76.5 rounds to -77 and `q = -77 + 85 = 8`. Python's built-in `round()` uses round-half-to-even and would give `q = 9`; Exercise 2 therefore implements the tie rule explicitly. The ONNX `QuantizeLinear` operator rounds `x / s` half-to-even before adding the zero point, so it returns `q = 9` for this exact tie; non-tie values agree, and conventions can differ by one code only at ties.

### 4.3 Why a zero point exists

For unsigned types, code 0 need not be real zero. Here real zero maps to `q = 85`, letting [-1.0, 2.0] use all 256 codes; forcing `z = 0` would limit uint8 to [0, xmax] and clip negatives. With `z = 85`, zero becomes code 85 and dequantizes to exactly 0.0, so zeros stay zeros. Symmetric quantization sets `z = 0`, making zero exact automatically but wasting range on one-sided data.

### 4.4 Worked example: symmetric signed 8-bit on [-0.5, 0.5]

```text
qmin = -128, qmax = 127, z = 0
s = max(|xmin|, |xmax|) / 127 = 0.5 / 127 = 0.00393701
q = clamp(round(x / s), -128, 127);   x_hat = s × q
```

Examples: `x = -0.31 → q = -79 → x_hat = -0.31102`; `x = 0.20 → q = 51 → x_hat = 0.20079`; `x = 0.50 → q = 127 → x_hat = 0.50000`. Here -0.5 maps to -127, not -128: dividing by 127 keeps the positive endpoint exact and leaves code -128 unused. Quantizer and runtime must agree on the convention.

### 4.5 Symmetric versus asymmetric

| Aspect | Symmetric | Asymmetric |
|---|---|---|
| Zero point | Fixed at 0 | Computed; usually nonzero |
| Range | Centered on zero; int8 [-128, 127] | Arbitrary; often uint8 [0, 255] |
| Best for | Data near zero, such as weights (often per-channel) | One-sided data, such as post-ReLU activations (usually per-tensor) |

Neither is universally better: trained weights cluster near zero (symmetric), while ReLU outputs are non-negative, so asymmetric uint8 covers [0, xmax] with 256 codes.

### 4.6 Per-tensor versus per-channel

Per-tensor uses one `(s, z)` per tensor; per-channel uses one per channel — each output channel of a convolution or row of a weight matrix. If two channels have ranges [-1, 1] and [-100, 100], a per-tensor scale from 100 squeezes the first into a few codes; per-channel fixes this with a few extra values and more complex kernels. In Session 2, `per_channel=True` applies to weights; activations stay per-tensor. Confirm your toolchain's support; Week 9 shows TPU-MLIR's expectations.

### 4.7 Calibration set design

Static quantization fixes activation ranges before deployment. A **calibration set** is a small representative sample run through the model — forward passes only — while the tool records activation minima and maxima.

- **Training split only.** Never calibrate on test data; it must stay held out.
- **100–500 inputs** as a starting point; the demo uses 300.
- **Match deployment preprocessing:** normalization, resize, channel order, color format, dtype.
- **Sample across classes and conditions,** not one class, only-clean images, or corrupted examples.
- **Record seed and indices;** the reference uses seed 42.

Narrow ranges clip; outlier-stretched ranges coarsen ordinary values. Calibration is cheap, so choose deployment-like data.

### 4.8 Dynamic quantization, static post-training quantization (PTQ), and quantization-aware training (QAT)

| Method | Weights | Activations | Calibration data? | Effort | Accuracy | Typical use |
|---|---|---|---|---|---|---|
| Dynamic | INT8 ahead of time | Quantized at runtime | No | Low | Close to FP32 for many models | Quick CPU baseline; linear-heavy models |
| Static PTQ | INT8 ahead of time | INT8, fixed by calibration | Yes (100–500 samples) | Medium | Slight drop | **Standard starting point for INT8 NPUs** |
| QAT | INT8-aware during training | Simulated during training | Training data | High | Best recovery | When PTQ accuracy is unacceptable |

**Dynamic** computes activation scales at run time, so it needs no calibration data, but that per-inference work can outweigh savings on a small CPU model (Session 2 shows this). **Static PTQ** freezes scales as constants so an INT8 runtime can use integer kernels directly; that fixed-point graph is what an NPU compiler expects. **QAT** simulates quantization during training with quantize-then-dequantize operations, letting weights adapt to rounding error; it costs the most and is used when static PTQ loses too much accuracy. Even with QAT, validate on the held-out test set.

For an INT8 NPU, start with static PTQ; if the drop is acceptable, stop; otherwise audit calibration, try per-channel weights, then QAT. Dynamic is a CPU baseline, not the NPU path.

## 5. Guided practice and checkpoints

Attempt each question before opening the answer; check units, then the formula.

**Check your understanding 1 (quantitative).** The Week 6 CIFAR-10 CNN has 666,538 parameters. (a) How many bytes do its weights occupy in INT8? (b) Express that in MB. (c) Compare it with the FP32 weight footprint. (d) Would you expect the quantized ONNX file to be exactly one quarter of the FP32 file?

<details>
<summary>Show answer</summary>

(a) 666,538 bytes. (b) 666,538 / 1,000,000 = 0.667 MB, which rounds to 0.67 MB (0.636 MiB). (c) FP32 is 666,538 × 4 = 2,666,152 bytes = 2.67 MB, so raw INT8 weights are exactly 4× smaller. (d) No: files also hold graph metadata, scales, zero points, and possibly non-one-byte tensors. TinyCNN shrank 3.64× (static) and 3.74× (dynamic), not 4×; expect a little under 4× and report the measured size.

</details>

**Check your understanding 2 (quantitative).** A 3×3 convolution has 32 input channels, 64 output channels, and an 8×8 output. (a) How many MACs does one forward pass perform? (b) How many FLOPs is that in this course's convention? (c) If the output were 4×4 instead, by what factor would the arithmetic change?

<details>
<summary>Show answer</summary>

(a) MACs = 8 × 8 × 64 × 32 × 3 × 3 = 1,179,648. (b) FLOPs = 2 × 1,179,648 = 2,359,296, about 2.36 MFLOPs. (c) At 4×4: 4 × 4 × 64 × 32 × 3 × 3 = 294,912 MACs, exactly one quarter.

</details>

**Check your understanding 3 (quantitative).** Using unsigned 8-bit affine quantization (qmin = 0, qmax = 255), the observed real range is [-2.0, 6.0]. (a) Compute `s` and `z`. (b) Encode `x = 0.0` and `x = 6.0`; give `q`, `x_hat`, and the error for each. (c) Is the error on 6.0 within `s/2`?

<details>
<summary>Show answer</summary>

(a) `s = (6.0 − (−2.0)) / 255 = 8.0 / 255 = 0.0313725` (0.031372549 at full precision); `z = round(0 − (−2.0) / 0.0313725) = round(63.75) = 64`. (b) `x = 0.0`: `q = 0 + 64 = 64`, `x_hat = s × 0 = 0.0`, error 0.0. `x = 6.0`: `6.0 / s = 191.25 → 191`, `q = 191 + 64 = 255`, `x_hat = 0.0313725 × 191 = 5.99216`, error −0.00784. (c) Yes: `s/2 = 0.01569`, and 0.00784 is smaller. Real zero round-trips exactly.

</details>

**Check your understanding 4 (method choice).** A team targets the SG2002 NPU with a detector. FP32 reaches 71.2% mean average precision (mAP); static PTQ reaches 67.9%, below the 70% launch requirement. Dynamic quantization reaches 70.7% on their CPU. They have 20,000 labeled training images and one GPU-day. What do you recommend, in order?

<details>
<summary>Show answer</summary>

1. Do not ship the dynamic model: it computes activation ranges at runtime, while the NPU executes fixed-point scales; it is a CPU baseline, not the deployment path. 2. Audit the static run — training-split calibration, 100–500 representative samples, deployment-matched preprocessing, per-channel weights, held-out accuracy; a mistake there can explain the 3.3-point drop. 3. If static still misses 70%, use QAT from the FP32 checkpoint and validate on the held-out test; one GPU-day may be tight, so keep the fine-tune short. 4. Leave margin above 70%, because NPU arithmetic can differ slightly from ONNX Runtime.

</details>

**Check your understanding 5 (diagnosis).** A classmate describes their calibration setup: "I took 100 images from the test set, normalized them with a different library than training, and my reader returned arrays of shape (1, 28, 28). The script complained about the rank, so I added an axis and it ran. Static INT8 accuracy collapsed to near chance." List at least three separate mistakes and describe the corrected procedure.

<details>
<summary>Show answer</summary>

Mistakes: (1) calibrating on test images contaminates the held-out evaluation — use the training split; (2) the reader yielded rank-3 (C, H, W) instead of rank-4 (N, C, H, W) — add the batch axis, but fix the reader; (3) preprocessing differed from training, shifting normalization, resize, or channel order and thus activation ranges; (4) 100 images with no documented sampling strategy may be unrepresentative and is not reproducible. Correct procedure: first run the FP32 ONNX model through the same evaluation code to confirm the pipeline; sample 300 training images with a recorded seed (42 in the reference); preprocess as in training; yield one `(1, 1, 28, 28)` array per call (and provide a `rewind()` reset if you reuse the reader); calibrate; evaluate on the full held-out test set.

</details>

## 6. Common misconceptions

1. **"Lower precision always means lower latency."** On the reference desktop CPU, FP32 was 0.0394 ms median, dynamic INT8 was slower at 0.0592 ms, and static INT8 was faster at 0.0236 ms. Speed depends on efficient INT8 kernels and whether the model is compute- or memory-bound; INT8 pays off on integer datapaths such as the SG2002 NPU.
2. **"A smaller file means less runtime memory."** The file holds weights and metadata; runtime memory also includes activations, runtime overhead, and the operating system; activations scale with batch size and resolution and can dominate.
3. **"Pruning always shrinks the file and speeds up inference."** Unstructured pruning leaves dense tensors: dense hardware still multiplies by zero, and the file does not shrink without a sparse format. Structured pruning gives dense speedups but usually needs fine-tuning.
4. **"Quantization is just coarse rounding that ruins accuracy."** It is a deliberate affine mapping with scale and zero point, often per-channel weights, and calibration for activations. Here static INT8 scored 98.44% against 98.49% for FP32 — 0.05 percentage points. Harder tasks can lose more, hence measurement and QAT.
5. **"Calibrate on the test set, because that is the real data."** The test set must stay held out; using it to choose activation ranges contaminates your accuracy estimate. Calibrate on the training split with deployment-matched preprocessing.
6. **"Dynamic quantization is the obvious choice because it needs no calibration data, so ship it to the NPU."** Dynamic is convenient for a CPU baseline, but NPUs expect fixed calibrated scales. Static PTQ — or QAT when accuracy demands — is the path to an INT8 NPU.

## 7. Summary, homework, and preview

**Summary.** You can estimate weight memory in FP32/FP16/INT8; distinguish MB from MiB; separate file size from runtime memory; compute convolution MACs and FLOPs; convert latency to throughput and explain median and p95; compare four optimization levers; and compute affine quantization with `s` and `z`. You can also explain why static PTQ is the starting point for INT8 NPUs and when QAT is needed.

**Homework.**

- **Exercise 1 — Model budget (about 20 minutes).** For TinyCNN and the Week 6 CNN, calculate weight memory in FP32/FP16/INT8 and convolutional FLOPs/MACs; then judge what fits the 256 MiB LicheeRV Nano (vendor label "256 MB") after activations and Linux. Submit the notebook cells with units and short interpretations. Self-check: units on every number, no MB/MiB mixing, one MAC = two FLOPs.
- **Install and verify the Session 2 stack.** The verified versions are ONNX 1.17.0 and ONNX Runtime 1.20.1.

```bash
cd modules/week-08-model-optimization
python -m pip install -r requirements.txt
python -c "import onnx, onnxruntime; print('onnx', onnx.__version__, '| onnxruntime', onnxruntime.__version__)"
```

If `ModuleNotFoundError: onnxruntime` appears, install into the notebook kernel's environment.

- **Read the references.** In `references.md`, read the annotated entries for ONNX Runtime quantization, PyTorch `torch.onnx.export`, Jacob et al. (2018), Han et al. (2015), and Hinton et al. (2015).

**Preview of Session 2.** In the lab you export TinyCNN to ONNX with `opset_version=17`, validate it with `onnx.checker` and ONNX Runtime (the reference maximum absolute output difference is 1.371 × 10⁻⁶), then quantize it dynamically and statically using 300 calibration images. You evaluate on the full 10,000-image test set and benchmark with 100 warm-up runs and 1,000 timed runs at batch size 1. Reference results: FP32 98.49% at 0.0394 ms median, dynamic INT8 98.48% at 0.0592 ms, static INT8 98.44% at 0.0236 ms.

> **Week 8 takeaway:** Optimization is an evidence-based trade-off: measure model size, accuracy, and latency before and after every change, and only trust numbers you measured fairly.
