# Week 9 Quiz — Compiling for the SG2002 NPU with TPU-MLIR

**Course:** From Scratch to Edge AI (12 weeks)
**Week:** 9 of 12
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
- Suggested pace: Part A about 6 minutes, Part B about 12 minutes, Part C about
  12 minutes. All accuracy numbers in this quiz are host-side compiler/simulator
  results, not on-board measurements.

## Learning objectives assessed

- **LO1** — Explain why a high-level ONNX/PyTorch graph needs a compiler and how
  operators lower and fuse for the NPU.
- **LO2** — Describe the TPU-MLIR CV181x pipeline and the roles of the `.mlir`,
  calibration table, `tensor_info`, and `.cvimodel`.
- **LO3** — Configure `model_transform.py` preprocessing and convert a normalization
  recipe to `(pixel − mean) × scale`.
- **LO4** — Explain symmetric INT8 calibration and read a calibration table.
- **LO5** — Set up the toolchain and diagnose common setup errors.
- **LO6** — Compile ONNX to INT8 (and BF16) for `cv181x` and interpret gates.
- **LO7** — Interpret artifacts and compare sizes and accuracy.
- **LO8** — Plan Week 10 `cviruntime` validation and separate simulator from board
  evidence.

LO8 is assessed further by the Week 9 assignment; A9 and B5 also touch the
simulator-versus-board distinction.

## Formula sheet (provided)

```text
TPU-MLIR image preprocessing
  y = (pixel − mean) × scale            scale is a multiplier

Symmetric signed INT8 (TPU-MLIR CV18xx)
  zero point = 0
  qscale = threshold / 127
  q = clamp(round(x / qscale), −128, 127)
  x_hat = q × qscale

Size comparisons
  size ratio = larger_bytes / smaller_bytes
  percentage smaller = (1 − smaller_bytes / larger_bytes) × 100

Accuracy
  accuracy (%) = correct / total × 100
  delta (percentage points, pp) = accuracy_A − accuracy_B
  (1 percentage point = 1% absolute; 1 image in 2,000 = 0.05 pp)

TinyCNN reference values (TPU-MLIR v1.28.1, cv181x, 2,000 MNIST test images)
  ONNX FP32 425,503 B; INT8 cvimodel 111,984 B; BF16 cvimodel 217,624 B
  ORT static INT8 QDQ 116,881 B; raw INT8 weights 105,866 B
  FP32 1,956/2,000; INT8 1,955/2,000; BF16 1,955/2,000
```

## Part A — Multiple choice (10 questions × 1 point = 10 points)

**A1.** Which sequence is the correct Week 9 TPU-MLIR compilation pipeline?
*(1 point)*

A. `model_deploy.py` → `model_transform.py` → `run_calibration.py` → `.cvimodel`
B. `model_transform.py` → `run_calibration.py` → `model_deploy.py` → `.cvimodel`
C. `run_calibration.py` → `model_transform.py` → `model_deploy.py` → `.cvimodel`
D. `model_transform.py` → `model_deploy.py` → `run_calibration.py` → `.cvimodel`

**A2.** Why can the SG2002 NPU not execute a `.onnx` file directly? *(1 point)*

A. ONNX files are encrypted and must be decrypted by the NPU driver.
B. The NPU has a limited hardware operator set, works with quantized tensors and
   static shapes, and runs compiled commands rather than an ONNX/Python
   interpreter; a compiler must lower, fuse, quantize, and schedule the graph.
C. ONNX only supports FP32 while the NPU only supports BF16.
D. The NPU can execute ONNX directly, but only when the batch size is dynamic.

**A3.** Which artifact is the command-buffer layer list that reports each runtime
tensor's shape, qtype, and qscale? *(1 point)*

A. `tinycnn.mlir`
B. `tinycnn_cali_table`
C. `tinycnn_cv181x_int8.cvimodel`
D. `tinycnn_cv181x_int8_tensor_info.txt`

**A4.** Which statement best describes calibration in the Week 9 workflow?
*(1 point)*

A. It retrains the network weights using integer arithmetic.
B. It runs a folder of representative images through the model, using the
   preprocessing stored in the MLIR, to estimate activation ranges and thresholds.
C. It measures the final test accuracy on the 2,000-image test subset.
D. It merges the ONNX model with the calibration images into the cvimodel.

**A5.** TPU-MLIR computes `y = (pixel − mean) × scale` on raw 0..255 pixels. Which
statement is correct? *(1 point)*

A. `scale` is a divisor, so the command computes `(pixel − mean) / scale`.
B. `scale` is a multiplier; the mean is in raw pixel units and the scale combines
   the `/255` conversion and the standard-deviation division.
C. `mean` is always in 0..1 units, so it must be multiplied by 255 before use.
D. The command computes `pixel × mean − scale`.

**A6.** Which `--processor` target is the SG2002/CV18xx path used in this course?
*(1 point)*

A. `bm1684x`
B. `cv183x`
C. `cv181x`
D. `cv180x`

**A7.** The FP32 ONNX file is 425,503 bytes and the INT8 cvimodel is 111,984 bytes.
Approximately how many times smaller is the cvimodel? *(1 point)*

A. 1.94× smaller
B. 1.96× smaller
C. 3.80× smaller
D. 4.00× smaller

**A8.** On the same 2,000 MNIST test images, FP32 PyTorch TinyCNN gets 1,956
correct and the INT8 cvimodel gets 1,955 correct. Which statement is correct?
*(1 point)*

A. FP32 97.80%, INT8 97.75%; INT8 is −0.05 percentage points (pp).
B. FP32 97.80%, INT8 97.75%; INT8 is −5.00 percentage points (pp).
C. FP32 97.80%, INT8 97.75%; INT8 is +0.05 percentage points (pp).
D. FP32 97.80%, INT8 97.75%; the difference is zero.

**A9.** In `model_deploy.py`, the flag `--tolerance 0.85,0.45` is used. What does
this gate check? *(1 point)*

A. Minimum overall test accuracy and maximum allowed accuracy drop.
B. Minimum cosine similarity and minimum Euclidean similarity between compared
   model outputs on the supplied test input.
C. The minimum number of calibration images and the number of tuning iterations.
D. The maximum latency and memory allowed on the LicheeRV Nano board.

**A10.** The TinyCNN calibration table lists an `input` threshold of 2.8214865.
Using TPU-MLIR's symmetric signed INT8 scheme (zero point 0), what is the input
qscale? *(1 point)*

A. 0.012728
B. 0.022216
C. 0.151569
D. 2.8214865

## Part B — Short answer (5 questions × 2 points = 10 points)

**B1.** Explain why a high-level ONNX graph needs a compiler such as TPU-MLIR
before it can run on the SG2002 NPU. Name at least two decisions the compiler makes,
and use TinyCNN's `Relu` and `Flatten` to illustrate lowering/fusion. *(2 points)*

**B2.** Name the four main Week 9 artifacts — `tinycnn.mlir`, the calibration
table, `tensor_info.txt`, and the `.cvimodel` — and state one role of each. Which
one is loaded by `cviruntime` on the LicheeRV Nano? *(2 points)*

**B3.** Describe the calibration step for TPU-MLIR symmetric INT8: what is the
input (image folder or tensor?), what is a typical number of images, where does the
preprocessing come from, and what are the zero point and qscale formula? Why are
Week 8's ONNX Runtime QDQ scales not reused? *(2 points)*

**B4.** A student is setting up TPU-MLIR for the first time. List three common
setup mistakes or environment problems, and give the fix for each. *(2 points)*

**B5.** For Week 10 on the LicheeRV Nano, put the `cviruntime` calls in order:
`CVI_NN_Forward`, `CVI_NN_CleanupModel`, `CVI_NN_RegisterModel`,
`CVI_NN_GetInputOutputTensors`. State the preprocessing contract for the input
tensor, and explain why Week 9's simulator accuracy or elapsed time cannot be
reported as on-board accuracy or latency. *(2 points)*

## Part C — Calculations (2 questions × 5 points = 10 points)

**C1.** A model expects the Week 8 MNIST preprocessing
`(p / 255 − 0.1307) / 0.3081` on raw 0..255 grayscale pixels. TPU-MLIR instead
computes `(p − mean) × scale`.

(a) Derive `mean` and `scale` for the TPU-MLIR formula from the MNIST recipe. Show
the arithmetic. *(2 points)*

(b) Compute the normalized values for `p = 0` and `p = 255` using the TPU-MLIR
formula. Give four decimal places. *(1 point)*

(c) A classmate accidentally passes `--scale 78.5655` (the divisor) instead. Compute
the value produced for `p = 255` (to one decimal place), and state what the
calibration table's `input` threshold would become. *(2 points)*

**C2.** TinyCNN's verified artifacts and same-subset results:

| Item | Value |
|---|---:|
| ONNX FP32 | 425,503 bytes |
| INT8 cvimodel | 111,984 bytes |
| BF16 cvimodel | 217,624 bytes |
| ORT static INT8 QDQ | 116,881 bytes |
| raw INT8 weights (105,866 params × 1 B) | 105,866 bytes |
| FP32 PyTorch, 2,000 images | 1,956 correct |
| INT8 cvimodel, 2,000 images | 1,955 correct |
| BF16 cvimodel, 2,000 images | 1,955 correct |

(a) Compute the FP32 ONNX → INT8 cvimodel size reduction factor to two decimals, and
the percentage smaller to two decimals. *(2 points)*

(b) Compute the BF16 cvimodel / INT8 cvimodel byte ratio to two decimals. Is BF16
larger or smaller than INT8? Compute the INT8 accuracy delta versus FP32 in
percentage points (two decimals). *(2 points)*

(c) Compute the INT8 cvimodel's overhead over the raw INT8 weights in bytes. Give
one reason for this overhead. *(1 point)*

**End of quiz.**
