# Week 8 Quiz — Model Optimization in Practice

**Course:** From Scratch to Edge AI (12 weeks)
**Week:** 8 of 12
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
- **Part B:** Answer in 2–5 sentences or bullet points. Use course terminology; a
  small table or labeled sketch is acceptable where it helps.
- **Part C:** Show the formula, the substitution, the units, and the final answer.
  Carry full precision until the final rounding step.
- A formula sheet is provided below. No other formulas are required.
- Suggested pace: Part A about 6 minutes, Part B about 14 minutes, Part C about
  10 minutes.

## Learning objectives assessed

- **LO1** — Calculate parameter memory (FP32, FP16, INT8: 32-bit float, 16-bit float,
  8-bit integer), model size, and convolutional floating-point operations (FLOPs) /
  multiply–accumulate operations (MACs) for a small convolutional neural network
  (CNN).
- **LO2** — Explain latency and throughput, and measure latency with warm-up, repeated
  runs, median, and the 95th percentile (p95).
- **LO3** — Compare pruning, knowledge distillation, input-resolution reduction, and
  quantization.
- **LO4** — Explain affine quantization (scale, zero point), symmetric vs asymmetric
  quantization, and calibration.
- **LO5** — Differentiate dynamic post-training quantization (PTQ), static PTQ, and
  quantization-aware training (QAT) and choose one for a neural processing unit (NPU)
  target.
- **LO6** — Export a PyTorch classifier to ONNX (Open Neural Network Exchange) and
  verify numerical equivalence.
- **LO7** — Apply dynamic and static INT8 quantization and benchmark accuracy, size,
  and latency against FP32.
- **LO8** — Produce a reproducible optimization readiness package for Week 9.

LO8 is assessed in depth by the Week 8 assignment; items A9 and B1 also touch
calibration reproducibility and Week 9 readiness.

## Formula sheet (provided)

```text
Precision names
  FP32 = 32-bit floating point, FP16 = 16-bit floating point, INT8 = 8-bit integer

Weight memory
  bytes = parameters × bytes_per_parameter
  FP32 = 4 bytes, FP16 = 2 bytes, INT8 = 1 byte
  MB  = bytes / 10^6          MiB = bytes / 2^20

Convolution
  MACs  = H × W × Cout × Cin × Kh × Kw
  FLOPs = 2 × MACs
  (Bias FLOPs are ignored in these estimates; bias parameters still count.)

Affine quantization
  s     = (xmax - xmin) / (qmax - qmin)
  z     = round(qmin - xmin / s)
  q     = clamp(round(x / s) + z, qmin, qmax)
  x_hat = s × (q - z)

Symmetric signed 8-bit
  s     = max(|xmin|, |xmax|) / 127
  z     = 0
  q     = clamp(round(x / s), -128, 127)
  x_hat = s × q

round(·) rounds to the nearest integer (ties away from zero; quiz values avoid exact ties).
clamp(v, lo, hi) limits v to the interval [lo, hi].
p95 = the 95th percentile of the timed runs.
```

## Part A — Multiple choice (10 questions × 1 point = 10 points)

**A1.** The Week 6 CIFAR-10 CNN has 666,538 parameters.
Ignoring file-format overhead, what is the theoretical weight size in INT8
(1 byte per parameter), in decimal MB (10^6 bytes)? *(1 point)*

A. 0.08 MB
B. 0.33 MB
C. 0.67 MB
D. 2.67 MB

**A2.** A convolution performs 442,368 multiply–accumulate (MAC) operations. Using
the course convention, how many FLOPs (floating-point operations) is that?
*(1 point)*

A. 221,184
B. 442,368
C. 884,736
D. 1,769,472

**A3.** During static INT8 quantization, what is the main purpose of the calibration
dataset? *(1 point)*

A. To retrain the model's weights with integer arithmetic.
B. To observe activations on representative inputs and estimate the ranges used to
   compute scale and zero point.
C. To measure the quantized model's final test accuracy.
D. To choose the learning rate and number of epochs for fine-tuning.

**A4.** Which statement best describes quantization-aware training (QAT)?
*(1 point)*

A. A trained FP32 model is converted to INT8 after observing activation ranges on a
   small sample; no retraining is done.
B. Weights are quantized ahead of time, and activations are quantized at runtime from
   each input.
C. Quantization is simulated during training with fake-quantize operations, so the
   model learns to tolerate low-precision weights and activations.
D. Near-zero weights are removed iteratively, and the sparse model is then converted
   to INT8.

**A5.** Which statement best distinguishes dynamic quantization from static
post-training quantization (PTQ)? *(1 point)*

A. Dynamic quantization retrains the model; static PTQ does not.
B. Dynamic quantization computes activation ranges at runtime without a calibration
   set; static PTQ fixes activation ranges in advance using calibration data.
C. Dynamic quantization quantizes only weights; static PTQ quantizes only activations.
D. Dynamic quantization is designed for INT8 NPUs; static PTQ is only for CPUs.

**A6.** A classmate applies unstructured pruning to 50% of the individual weights in
TinyCNN. Which outcome is most likely on a standard dense CPU runtime? *(1 point)*

A. The file size and latency both fall by about half, because half of the
   multiplications disappear.
B. The pruned weights are stored as zeros in a tensor of unchanged shape, so file size
   is roughly unchanged and dense kernels still do the same arithmetic; latency may
   not improve.
C. The model is automatically converted to INT8, so weight memory falls by 4×.
D. The parameter count halves, and every dense runtime skips the zero weights without
   special support.

**A7.** A vision model takes 640×640 input images. You change the input to 320×320 and
leave the architecture unchanged. By what factor do the FLOPs of the convolutional
layers fall, approximately? *(1 point)*

A. 2×
B. 4×
C. 8×
D. 16×

**A8.** What is the role of ONNX in the Week 8–9 workflow? *(1 point)*

A. A training framework that replaces PyTorch for fine-tuning the classifier.
B. An open graph format for exchanging trained models between frameworks and tools;
   the PyTorch model is exported to ONNX, validated in ONNX Runtime, and later
   compiled by TPU-MLIR.
C. A quantization algorithm that converts FP32 weights and activations to INT8.
D. The instruction set used by the SG2002 NPU to execute the final model.

**A9.** You are building a calibration set for static INT8 quantization of the
CIFAR-10 CNN. Which choice is most appropriate? *(1 point)*

A. 200 images from the CIFAR-10 test split, because they best measure generalization.
B. All 10,000 labeled test images, to cover every class and condition.
C. 200 images sampled from the training split across all 10 classes, preprocessed
   exactly as at inference, with indices and seed recorded.
D. 200 random Gaussian tensors of shape (1, 3, 32, 32), because they cover a wide
   numeric range.

**A10.** Which latency benchmark protocol is most defensible? *(1 point)*

A. Time one run per model immediately after loading, with batch size 64, to finish
   quickly.
B. Warm up at least 20 runs, then time at least 200 runs at batch 1 with the same
   input, machine, and thread settings; report median and p95.
C. Time 10 runs at batch 1 and report the mean, including the first run.
D. Report the lowest latency seen during a day of testing.

## Part B — Short answer (5 questions × 2 points = 10 points)

**B1.** A classmate plans to copy the Week 6 model's PyTorch checkpoint
(`cifar10_cnn.pth`) directly to the LicheeRV Nano and run it on the SG2002's 1 TOPS
(one trillion operations per second) INT8 neural processing unit (NPU). Explain why
the raw FP32 PyTorch model is not directly suitable, addressing (i) precision,
(ii) memory, and (iii) toolchain.
In your toolchain answer, name the Week 8 artifacts that the Week 9 pipeline consumes.
*(2 points)*

**B2.** Explain the roles of the scale `s` and zero point `z` in affine quantization.
Give the formulas that map a real value `x` to an integer code `q` and back to
`x_hat`, and explain why the zero point matters when the integer format is unsigned
(for example, uint8). *(2 points)*

**B3.** Compare dynamic PTQ, static PTQ, and QAT. For each method, state what is
quantized and when, whether calibration data is needed, and one situation in which it
is the right choice. Then state which method you would try first for an INT8 NPU such
as the SG2002, and why. *(2 points)*

**B4.** Why does a trustworthy latency benchmark use warm-up runs and many timed runs,
and report median and p95, instead of a single measurement? Mention at least two
sources of run-to-run variation and explain what p95 tells you that the median does
not. *(2 points)*

**B5.** A student prunes 50% of the individual weights of TinyCNN with unstructured
pruning and finds that the saved checkpoint is about the same size and CPU latency did
not improve. Explain why this can happen, and name one change that would make pruning
reduce file size or latency. *(2 points)*

## Part C — Calculations (2 questions × 5 points = 10 points)

**C1.** TinyCNN has 105,866 parameters.

(a) Ignoring file-format overhead, compute the theoretical weight memory in bytes and
in both decimal MB (10^6 bytes) and MiB (2^20 bytes) for FP32, FP16, and INT8. Give MB
and MiB to three decimal places. *(2 points)*

(b) Compute the FP32 → INT8 size ratio. *(1 point)*

(c) A 3×3 convolution has `Cin = 16`, `Cout = 32`, and produces a 14×14 output. Compute
the number of MACs and FLOPs. Give FLOPs in MFLOPs (10^6 FLOPs), rounded to two
decimal places. *(2 points)*

**C2.** An affine quantizer maps the real range `[xmin, xmax] = [-2.0, 6.0]` to
unsigned 8-bit integers `[qmin, qmax] = [0, 255]`.

(a) Compute the scale `s` and the zero point `z`. Show your working. *(2 points)*

(b) For `x ∈ {-1.5, 0.0, 2.2, 6.0}`, compute the integer code `q`, the dequantized
value `x_hat`, and the error `x_hat - x`. Use round-to-nearest and fill in the table.
*(2 points)*

| x | q | x_hat | x_hat - x |
|---:|---:|---:|---:|
| -1.5 |  |  |  |
| 0.0 |  |  |  |
| 2.2 |  |  |  |
| 6.0 |  |  |  |

(c) The same real range is quantized with symmetric signed int8 (`qmin = -128`,
`qmax = 127`, `z = 0`). State `s`, and explain two consequences of this choice for the
range `[-2.0, 6.0]` compared with the unsigned affine scheme. *(1 point)*

**End of quiz.**
