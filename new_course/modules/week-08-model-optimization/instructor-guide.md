# Week 8 Instructor Guide — Model Optimization in Practice

**Course:** From Scratch to Edge AI
**Week:** 8 of 12
**Format:** 2 sessions × 105 minutes (planned for 90–120 min slots)
**Audience:** Students who completed Weeks 1–7 (Python, data analysis, classical ML,
neural networks from scratch, PyTorch, CNNs, edge AI foundations)
**Hardware needed this week:** Laptop or Google Colab (CPU is sufficient; GPU optional).
No LicheeRV Nano board is required until Week 10.
**Primary demo files:** `demos/week08_demo_1_export_onnx.ipynb`,
`demos/week08_demo_2_quantization_benchmark.ipynb`
**Reference run:** `demos/artifacts/benchmark_results.json`

---

## 1. At a glance

| Item | Detail |
|---|---|
| Central task | Measure, export, quantize, and benchmark a small CNN with ONNX and ONNX Runtime |
| Demo model | `TinyCNN`: 105,866 parameters, 28×28 grayscale MNIST input, 10 classes |
| Verified stack | Python 3.12, PyTorch 2.13.0, torchvision 0.28.0, ONNX 1.17.0, ONNX Runtime 1.20.1, NumPy 1.26.4 |
| Reference accuracy (full 10k MNIST test set) | PyTorch FP32 98.49% · ONNX FP32 98.49% · dynamic INT8 98.48% · static INT8 98.44% |
| Reference size | ONNX FP32 425,503 bytes (0.426 MB) · dynamic INT8 113,843 bytes · static INT8 116,881 bytes |
| Reference latency (desktop CPU, batch 1, median) | FP32 0.0394 ms · dynamic INT8 0.0592 ms · static INT8 0.0236 ms (Intel Core Ultra 7 255HX, ONNX Runtime 1.20.1 CPU) |
| Key tools | `torch.onnx.export`, `onnx.checker`, `onnxruntime`, `onnxruntime.quantization` (`quantize_dynamic`, `quantize_static`, `CalibrationDataReader`) |
| Assessment evidence | Completed exercises, quiz, and the Optimization Readiness Package assignment |
| Bridge | Week 9 compiles the exported ONNX model to an INT8 `.cvimodel` for the SG2002 NPU with TPU-MLIR |

### The one-sentence takeaway

> Optimization is an evidence-based trade-off: measure model size, accuracy, and latency
> before and after every change, and only trust numbers you measured fairly.

Repeat this sentence at the start and end of both sessions. Every formula, demo, and
exercise should connect back to it.

---

## 2. Learning objectives and evidence

By the end of Week 8, students should be able to:

| # | Objective | Evidence in module | Instructor checks for |
|---|---|---|---|
| LO1 | Calculate parameter memory (FP32/FP16/INT8), model file size, and convolutional FLOPs/MACs for a small CNN | Lesson 1 §2, Exercise 1, Quiz A1/A2 + C1 | Correct bytes-per-parameter, distinguishes MB/MiB, uses 1 MAC = 2 FLOPs |
| LO2 | Explain latency, throughput (FPS), and the accuracy–latency–size trade-off | Lesson 1 §2.4, Lesson 2 §4, Quiz A10/B4 | Uses median/p95, warmup, batch 1; does not claim lower-bit always equals lower latency |
| LO3 | Compare pruning, knowledge distillation, input-resolution reduction, and quantization | Lesson 1 §3, Exercise 3, Quiz A6/A7/B5 | Names mechanism, benefit, risk, and hardware requirement for each |
| LO4 | Explain affine quantization (scale, zero point), symmetric vs asymmetric, per-tensor vs per-channel, and calibration | Lesson 1 §4, Exercise 2, Quiz A3/B2/C2 | Correct formula, explains calibration data distribution |
| LO5 | Differentiate dynamic quantization, static PTQ, and QAT and choose one for an NPU target | Lesson 1 §4.8, Lesson 2 §3, Quiz A4/A5/B3 | Static PTQ is the standard starting point for INT8 NPUs; QAT when accuracy drops |
| LO6 | Export a PyTorch classifier to ONNX and verify numerical equivalence | Lesson 2 §2, Quiz A8/B1, Assignment | Uses `.eval()`, opset 17, checks with `onnx.checker` and ONNX Runtime, max abs diff reported |
| LO7 | Apply dynamic and static INT8 quantization and benchmark accuracy, size, and latency against FP32 | Lesson 2 §3–4, Quiz A9, Assignment | Uses calibration data from training split, reports all three metrics, fair latency protocol |
| LO8 | Produce a reproducible optimization readiness package for Week 9 | Assignment; Quiz B1 (secondary) | Folder contains `model.onnx`, calibration set, metrics JSON, report |

A student who only runs the demo notebook has not met the objectives. Ask them to
explain *why* each step exists and to interpret a trade-off with numbers.

---

## 3. Session 1 plan (105 minutes) — Thinking like an edge optimizer

| Time | Section | Content | Instructor action | Materials |
|---|---|---|---|---|
| 0:00–0:07 | 1. Welcome & roadmap | Week 7 asked "what is edge AI?"; Week 8 asks "how do we make a model fit?" Week 8 → 9 → 10 → 12 pipeline | Show roadmap slide; state the takeaway sentence | Slides 1–4 |
| 0:07–0:27 | 2. Measure before you optimize | Parameters, parameter memory, file size vs runtime memory, latency/FPS, FLOPs/MACs; worked examples; Checkpoint 1 | Derive formulas live; ask students to predict INT8 size before revealing; run Checkpoint 1 | Slides 5–11; whiteboard |
| 0:27–0:47 | 3. The optimization toolbox | Pruning (unstructured vs structured), knowledge distillation, input-resolution reduction, quantization overview | Use trade-off table; give one real example per lever | Slides 12–14 |
| 0:47–0:57 | Break | — | — | — |
| 0:57–1:25 | 4. Quantization deep dive | Affine mapping, scale and zero point, symmetric/asymmetric, per-tensor/per-channel, calibration, dynamic vs static PTQ vs QAT | Work the `[-1, 2] → uint8` example step by step on the board | Slides 15–21 |
| 1:25–1:40 | 5. Guided practice, misconceptions & checkpoints | Checkpoint 2 (quantization math + method choice); calibration design discussion; common misconception corrections | Call on students; reveal answers after attempts; correct misconceptions | Slides 22–25; notebook paper |
| 1:40–1:45 | 6. Wrap-up & homework | Summary; Exercise 1; install `onnx` and `onnxruntime`; preview Session 2 lab | Assign Exercise 1 and reading | Slides 26–27 |

### Session 1 teaching notes

- **Start with a concrete budget.** "The SG2002 has a 1 TOPS INT8 NPU and 256 MiB of
  memory (vendor spec 2 Gbit, labelled "256 MB") shared with Linux. Our Week 6 CIFAR-10 CNN has 666,538 parameters — only
  2.67 MB in FP32. A 30-million-parameter detector is 120 MB in FP32. Why is that a
  problem?" (Weights plus activations plus OS must all fit; 120 MB in FP32 is 30 MB
  in INT8.)
- **Do not skip the arithmetic.** Students who can estimate size and FLOPs can reason
  about new hardware without a benchmark. Have them compute the TinyCNN numbers
  before showing the table.
- **Use the word "activation" carefully.** Parameter memory is fixed; activation
  memory grows with batch size and input resolution. The ONNX file does not include
  runtime activation buffers.
- **Pruning is not a free lunch.** Removing weights creates unstructured sparsity;
  dense hardware still multiplies by zeros unless sparse kernels or structured
  pruning are used. This links directly to Exercise 3: after `prune.remove()` the
  zeros are stored densely, so the file stays the same size; before `prune.remove()`,
  PyTorch keeps `weight_orig` plus a mask and the checkpoint is larger.
- **Quantization is the hero of this week**, but present it as one lever among four.
  The NPU requires INT8 because its MAC arrays are integer units.

---

## 4. Session 2 plan (105 minutes) — Export, quantize, benchmark lab

| Time | Section | Content | Instructor action | Materials |
|---|---|---|---|---|
| 0:00–0:08 | 1. Recap & lab goals | Workflow: FP32 baseline → ONNX export → validate → dynamic/static INT8 → evaluate & benchmark → report | Draw the workflow on the board; state lab success criteria | Slides 1–4 |
| 0:08–0:30 | 2. Export PyTorch → ONNX | `TinyCNN`; `torch.onnx.export` checklist; `onnx.checker`; ONNX Runtime session; output comparison; graph inspection | Live-code Demo 1; pause at each cell; ask for predictions | Demo 1; slides 5–8 |
| 0:30–0:50 | 3. Quantize with ONNX Runtime | Dynamic quantization; static PTQ with `CalibrationDataReader`; QDQ format; calibration set design | Run Demo 2's quantization sections; explain Q/DQ nodes | Demo 2; slides 9–11 |
| 0:50–1:00 | Break | — | — | — |
| 1:00–1:25 | 4. Benchmark & interpret | Accuracy on full test set; size; latency protocol; results table; why dynamic INT8 is slower on this CPU while static is faster; NPU preview | Run Demo 2's benchmark sections; students complete the results table in their notes | Demo 2; slides 12–16 |
| 1:25–1:40 | 5. Checkpoints, troubleshooting, exercises, assignment | Lab checkpoints; Exercise 2/3 clinic; common errors; assignment briefing (Optimization Readiness Package) | Show troubleshooting table; walk through rubric | Slides 17–21 |
| 1:40–1:45 | 6. Wrap-up & exit ticket | Summary; Week 9 preview (TPU-MLIR); exit ticket question | Collect one-sentence answers: "Which model would you ship to the NPU and why?" | Slides 22–23 |

### Session 2 teaching notes

- **The demo must be live.** Students should see the export succeed and the validation
  difference printed. Emphasise `.eval()`, `torch.no_grad()`, fixed input shape,
  explicit input/output names, and opset 17.
- **Accuracy sanity check.** The ONNX FP32 model should match PyTorch within about
  `1e-6` max absolute difference on the same input. If the difference is large, the
  export or preprocessing is wrong.
- **Calibration set.** Use 300 images sampled from the *training* split, not the test
  set. The test set stays held out for evaluation. Calibration images should come
  from the same distribution the model will see in deployment.
- **Do not oversell CPU latency.** On a desktop CPU with a tiny model, dynamic INT8
  was *slower* than FP32 in the reference run (0.0592 ms vs 0.0394 ms median), while
  static INT8 was faster (0.0236 ms). Real speedups require hardware with INT8
  acceleration — the SG2002 NPU is the target in Weeks 9–10. This is one of the most
  important honest lessons of the week.
- **Benchmark discipline.** Warm up at least 20 runs; time at least 200 runs (the
  reference uses 1,000); report median and p95; keep batch size 1, thread settings,
  and machine constant; never compare numbers measured under different conditions.

---

## 5. Core content and worked examples

### 5.1 Key definitions

- **Parameter:** a learnable weight or bias in the model. Stored in the model file.
- **Activation:** an intermediate tensor produced during inference. Allocated at
  runtime; size depends on input shape and batch size.
- **Model size:** bytes stored on disk. **Runtime memory:** weights + activations +
  runtime overhead + OS on a shared-memory board.
- **Latency:** time for one inference (batch 1), usually milliseconds. **Throughput
  (FPS):** frames per second; `FPS = 1000 / latency_ms` at batch 1.
- **MAC (multiply–accumulate):** one multiplication plus one addition (`a*b + c`).
  **1 MAC = 2 FLOPs.**
- **Pruning:** removing weights (unstructured) or whole channels/filters (structured).
- **Knowledge distillation:** training a smaller "student" model to imitate a larger
  "teacher" model's outputs (soft targets).
- **Quantization:** representing values with fewer bits (FP32 → FP16 → INT8).
- **Scale (s) and zero point (z):** numbers that map real values to integer codes.
- **Calibration dataset:** small representative sample (typically 100–500 inputs)
  used to estimate activation ranges for static quantization.
- **PTQ / QAT:** post-training quantization (calibrate or observe a trained model) vs
  quantization-aware training (simulate quantization during training).
- **ONNX:** an open graph format for exchanging models between frameworks and tools.
- **QDQ:** QuantizeLinear → DequantizeLinear nodes inserted around operators to
  represent quantization in an ONNX graph.

### 5.2 Size formulas and reference numbers

```
weight_bytes = parameters × bytes_per_parameter
FP32 = 4 bytes, FP16 = 2 bytes, INT8 = 1 byte

model_size_MB = weight_bytes / 1_000_000        (decimal MB)
model_size_MiB = weight_bytes / 1_048_576       (binary MiB)
```

| Model | Params | FP32 | FP16 | INT8 |
|---|---:|---:|---:|---:|
| TinyCNN (this week) | 105,866 | 423,464 B = 0.423 MB | 211,732 B = 0.212 MB | 105,866 B = 0.106 MB |
| Week 6 CIFAR-10 CNN | 666,538 | 2,666,152 B = 2.67 MB | 1.33 MB | 666,538 B = 0.67 MB |
| 30M-parameter detector | 30,000,000 | 120.0 MB | 60.0 MB | 30.0 MB |

Measured ONNX file sizes in the reference run include graph metadata and
non-quantized tensors, so they do not shrink by exactly 4×:

| ONNX file | Bytes | Compared with FP32 |
|---|---:|---:|
| `tinycnn_fp32.onnx` | 425,503 | 1.00× |
| `tinycnn_dynamic_int8.onnx` | 113,843 | 3.74× smaller |
| `tinycnn_static_int8.onnx` | 116,881 | 3.64× smaller |

### 5.3 FLOPs and MACs

For a convolution with input channels `Cin`, output channels `Cout`, kernel
`Kh × Kw`, output height `H`, output width `W`:

```
MACs = H × W × Cout × Cin × Kh × Kw      (dense convolution, groups = 1)
FLOPs = 2 × MACs                          (multiply + add)
```

For grouped or depthwise convolutions, divide the MACs by `groups`.

Worked examples:

- 3×3 conv, `Cin=16`, `Cout=32`, output `14×14`:
  `14 × 14 × 32 × 16 × 3 × 3 = 903,168 MACs = 1,806,336 FLOPs ≈ 1.81 MFLOPs`.
- 3×3 conv, `Cin=3`, `Cout=16`, output `32×32`:
  `32 × 32 × 16 × 3 × 3 × 3 = 442,368 MACs = 884,736 FLOPs ≈ 0.88 MFLOPs`.

Biases add negligible operations and are ignored in these estimates. Bias
parameters still count toward parameter memory.

### 5.4 Affine quantization — worked example

Unsigned 8-bit (`qmin = 0`, `qmax = 255`), real range `[xmin, xmax] = [-1.0, 2.0]`:

```
s = (xmax - xmin) / (qmax - qmin) = 3.0 / 255 = 0.0117647
z = round(qmin - xmin / s) = round(0 - (-1.0) / 0.0117647) = 85

quantize:   q = clamp(round(x / s) + z, qmin, qmax)
dequantize: x_hat = s × (q - z)
```

**Rounding rule:** for hand calculations in this course, `round` means round to the
nearest integer with ties rounded away from zero (for example, −76.5 → −77). Python's
built-in `round()` uses round-half-to-even instead, so Exercise 2 implements the tie
rule explicitly. ONNX `QuantizeLinear` also rounds `x / s` half-to-even before adding
the zero point, so it returns `q = 9` (not 8) for the tie `x = −0.90`; non-tie values
agree, and the quiz avoids tie values.

| x | q | x_hat | error |
|---:|---:|---:|---:|
| -0.90 | 8 | -0.90588 | -0.00588 |
| -0.25 | 64 | -0.24706 | +0.00294 |
| 0.55 | 132 | 0.55294 | +0.00294 |
| 1.37 | 201 | 1.36471 | -0.00529 |
| 2.00 | 255 | 2.00000 | 0.00000 |

Symmetric signed 8-bit (`qmin = -128`, `qmax = 127`, `z = 0`), range `[-0.5, 0.5]`:

```
s = max(|x|) / 127 = 0.5 / 127 = 0.00393701
q = clamp(round(x / s), -128, 127);  x_hat = s × q
```

Examples: `x = -0.31 → q = -79 → -0.31102`; `x = 0.20 → q = 51 → 0.20079`;
`x = 0.50 → q = 127 → 0.50000`.

**Why zero point exists:** for unsigned types, zero in real values must map to an
integer (85 in the example), so padding zeros in tensors are represented exactly.
Symmetric signed quantization sets `z = 0` and is simpler for weights.

### 5.5 Dynamic vs static PTQ vs QAT

| Method | Weights | Activations | Needs calibration data? | Effort | Typical accuracy | Typical use |
|---|---|---|---|---|---|---|
| Dynamic quantization | INT8 ahead of time | Quantized at runtime | No | Low | Close to FP32 for many models | Quick baseline, transformer/linear-heavy models, CPU |
| Static PTQ | INT8 ahead of time | INT8, ranges fixed from calibration | Yes (100–500 representative samples) | Medium | Slight drop (often small CNN classification) | **Standard starting point for INT8 NPUs** |
| QAT | INT8-aware during training | Simulated during training | Training data | High | Best recovery when PTQ drops too far | When PTQ accuracy is unacceptable |

### 5.6 Optimization toolbox comparison

| Technique | What it changes | Main benefit | Main risk / cost | Hardware requirement |
|---|---|---|---|---|
| Unstructured pruning | Removes individual near-zero weights (call `prune.remove()` to bake the dense zeros) | Fewer stored parameters (with sparse format) | Irregular sparsity; little speedup on dense hardware; accuracy loss | Sparse-aware runtime for real speedup |
| Structured pruning | Removes whole filters/channels | Real speedup on dense hardware | Larger accuracy loss without fine-tuning | Standard dense hardware |
| Knowledge distillation | Trains a small student to mimic a large teacher | Smaller/faster model with better accuracy than training small model alone | Extra training pipeline; teacher needed | None specific |
| Input-resolution reduction | Smaller H×W inputs | FLOPs and activation memory drop quadratically (half size → ~4× fewer) | Small/distant objects become harder to detect | None; accuracy risk |
| Quantization (INT8) | Lower-precision weights and activations | ~4× smaller weights, INT8 MAC throughput, lower memory bandwidth | Accuracy drop; calibration effort; operator support | INT8 hardware acceleration (NPU/CPU SIMD) |

---

## 6. Demo and lab specification

### 6.1 Files

| File | Purpose |
|---|---|
| `demos/week08_support.py` | `TinyCNN`, deterministic seed helper, MNIST loader (uses `W08_MNIST_ROOT` env var or sibling `week5/data` if present, else downloads to `demos/data`), accuracy/latency benchmark helpers, calibration reader |
| `demos/train_baseline.py` | Trains TinyCNN on MNIST (3 epochs, Adam 1e-3, batch 256, seed 42) and writes `artifacts/tinycnn_mnist_fp32.pt` |
| `demos/week08_demo_1_export_onnx.ipynb` | Loads checkpoint, exports `tinycnn_fp32.onnx`, validates with `onnx.checker` + ONNX Runtime, inspects graph operators, prints size math |
| `demos/week08_demo_2_quantization_benchmark.ipynb` | Dynamic quant, static PTQ (300 calibration images sampled with seed 42 from train split), full 10k test accuracy, latency benchmark, comparison table, saves `benchmark_results.json` and a chart |

### 6.2 Demo 1 flow

1. Install/import check (torch, onnx, onnxruntime, numpy).
2. Define/load `TinyCNN`; print parameter count (105,866) and theoretical FP32/FP16/INT8 weight sizes.
3. Load checkpoint (`artifacts/tinycnn_mnist_fp32.pt`) or train if missing; verify PyTorch FP32 test accuracy (98.49%, 9,849/10,000).
4. Export to ONNX with `opset_version=17`, `dynamo=False`, `input_names=["input"]`, `output_names=["logits"]`.
5. `onnx.checker.check_model`; inspect ops and shapes.
6. Compare PyTorch and ONNX Runtime outputs on one test input (batch 1): max abs diff 1.371e-6.
7. Measure ONNX FP32 size (425,503 bytes) vs theoretical weights (423,464 bytes); explain the 2,039-byte overhead.
8. Inspect graph nodes: `Conv`, `Relu`, `MaxPool`, `Flatten`, `Gemm` (5 operator types).

**Version note:** PyTorch 2.13 defaults to the newer dynamo-based ONNX exporter
(`dynamo=True`). This module explicitly sets `dynamo=False` for deterministic
opset-17 / IR-8 export and suppresses the deprecation warning; if a future PyTorch
removes the legacy path, install `onnxscript` and revisit the export call. `.eval()`
is required for correct export; `torch.no_grad()` is good practice but not enforced
by the exporter.

### 6.3 Demo 2 flow

1. Load `tinycnn_fp32.onnx` (export in Demo 1 or supported helper).
2. Dynamic quantization: `quantize_dynamic(model_input, model_output, weight_type=QuantType.QUInt8)`.
3. Static quantization: `quantize_static(..., calibration_data_reader=reader, quant_format=QuantFormat.QDQ, activation_type=QuantType.QUInt8, weight_type=QuantType.QInt8, per_channel=True)`.
4. Calibration reader yields 300 preprocessed training images sampled with `random.Random(42).sample(range(60000), 300)`, shape `(1, 1, 28, 28)`. The base class requires only `get_next()`; our reader also offers `rewind()` as a convenience reset. The indices are recorded in `benchmark_results.json`.
5. Evaluate each model on the full 10,000-image MNIST test set (batch 1), computing accuracy.
6. Benchmark latency: 100 warm-up runs, 1,000 timed runs on a fixed test image, batch 1; report median and p95 in ms, with identical session options for all models.
7. Build a results table and save `artifacts/benchmark_results.json` and `artifacts/benchmark_chart.png`.

### 6.4 Reference results (verified)

Measured on an Intel Core Ultra 7 255HX desktop CPU with ONNX Runtime 1.20.1
`CPUExecutionProvider` (default session options: intra/inter-op threads 0, sequential
execution, `ORT_ENABLE_ALL`), Python 3.12, PyTorch 2.13.0, NumPy 1.26.4, full MNIST
test set (10,000 images), batch 1, fixed input `test_ds[0]`, 100 warm-up runs and
1,000 timed runs. Latency is machine-dependent; accuracy and file sizes are
reproducible from the shipped checkpoint and seed.

| Model | File size (bytes) | Size vs FP32 | Test accuracy | Median latency (ms) | p95 latency (ms) |
|---|---:|---:|---:|---:|---:|
| ONNX FP32 | 425,503 | 1.00× | 98.49% | 0.0394 | 0.0429 |
| ONNX dynamic INT8 | 113,843 | 3.74× smaller | 98.48% | 0.0592 | 0.0631 |
| ONNX static INT8 (QDQ) | 116,881 | 3.64× smaller | 98.44% | 0.0236 | 0.0248 |

Reference accuracy on the same 10k test set: PyTorch FP32 98.49% (9,849/10,000).
Max absolute output difference between PyTorch FP32 and ONNX FP32 on one test input
(batch 1): 1.371 × 10⁻⁶. Static INT8 accuracy delta: −0.05 percentage points (98.49% → 98.44%,
5 test images); dynamic INT8: −0.01 pp (98.48%, 1 image).

**Interpretation to teach:** INT8 cuts file size by ~3.6× with a negligible accuracy
change on this task. On this desktop CPU, dynamic INT8 is slower than FP32, while
static INT8 is somewhat faster; neither result predicts NPU speed. The NPU's INT8
datapath is the reason INT8 matters for the LicheeRV Nano.

### 6.5 Calibration set design

- Draw from the training split, never the test split (held-out evaluation).
- 100–500 inputs is a typical starting point; the reference demo uses 300 sampled
  with `random.Random(42).sample(range(60000), 300)` and records the indices and class
  counts in `benchmark_results.json`.
- Match deployment preprocessing exactly (normalization, resize, channel order).
- Sample across classes and conditions; avoid one-class or corrupted samples.
- Record the sample indices/seed so the package is reproducible.

### 6.6 Troubleshooting

| Symptom | Likely cause | Fix |
|---|---|---|
| `Invalid rank for input: input Got: 3 Expected: 4` | Calibration reader yielded `(C,H,W)` | Add batch dimension: `x.unsqueeze(0)` → `(1,C,H,W)` |
| ONNX Runtime output differs from PyTorch | Model in train mode, different preprocessing, wrong input name/dtype | Call `.eval()`, compare raw tensors, check `sess.get_inputs()` |
| Export error mentioning `aten::...` or unsupported op | Unsupported PyTorch op or dynamic control flow | Simplify model / use supported ops; consider dynamo exporter; check opset |
| Quantized accuracy collapses | Calibration data unrepresentative, wrong preprocessing, bad ranges | Use representative training images, verify normalization, increase calibration set |
| Dynamic INT8 slower than FP32 | Small model on CPU without efficient INT8 kernels | Expected; compare on target hardware; benchmark static PTQ too |
| `ModuleNotFoundError: onnxruntime` | Environment mismatch | Install `onnx` and `onnxruntime` in the same environment as the notebook kernel |
| Static quantized model runs but slower/faster inconsistently | CPU frequency scaling, threads, noise | Warm up, pin thread count, use median of many runs, same machine |

---

## 7. Exercises (specification)

| Exercise | Goal | Time | Deliverable |
|---|---|---|---|
| Exercise 1 — Model budget | Compute parameter memory (FP32/FP16/INT8) and conv FLOPs/MACs for TinyCNN and the Week 6 CNN; decide what fits the 256 MiB LicheeRV Nano (vendor label "256 MB") | 20 min | Completed notebook cells with units and short interpretations |
| Exercise 2 — Affine quantization from scratch | Implement `quantize_affine` and `dequantize_affine` in NumPy; compute scale/zero point; measure max/mean error; test symmetric int8 and unsigned uint8 | 25 min | Working functions + error table + 2–3 sentence reflection |
| Exercise 3 — Pruning and sparsity | Use `torch.nn.utils.prune.l1_unstructured` to prune 50% of conv weights in TinyCNN; measure sparsity, accuracy change, and file size; explain why disk size is unchanged | 25 min | Executed notebook + explanation |

Solutions live in `exercises/solutions/` and are fully executed. The specification
for each exercise must be in its notebook markdown cells; the solution notebook
mirrors the student notebook with answers filled in.

---

## 8. Assessment summary

- **Quiz:** 10 MCQ (1 pt each) + 5 short answer (2 pts each) + 2 calculations
  (5 pts each) = 30 points; 30 minutes; answer key with explanations and LO codes.
- **Assignment — Optimization Readiness Package (20 points):** Using their Week 6
  CIFAR-10 CNN (or the provided TinyCNN if the Week 6 checkpoint is unavailable),
  students export to ONNX, validate equivalence, build a 200-image calibration set
  from the training split (raw PNG files in `calibration/images/` for Week 9 plus the
  matching preprocessed `calibration.npz` for ONNX Runtime), apply dynamic and static
  INT8 quantization with the mandated QDQ/QUInt8/QInt8/per-channel settings, evaluate
  on the held-out test set, benchmark latency, write a 400–600 word report including
  the required "Tools used" disclosure, and submit a reproducible `export/` folder.
- **Rubric (20 points):** completeness & reproducibility (4), ONNX export &
  validation (4), calibration set quality (3), benchmark methodology & results (5),
  analysis & NPU readiness (4).

---

## 9. Bridge to Week 9 and the LicheeRV Nano final project

Week 8 produces an **FP32** `model.onnx` plus calibration images saved as files. In
Week 9, the TPU-MLIR path for the SG2002/CV18xx target (`--processor cv181x`) takes
that FP32 ONNX graph and an image-folder calibration set (the TPU-MLIR docs describe
roughly 100–1,000 images), applies its own symmetric INT8 calibration, and emits a
`.cvimodel` that the on-board `cviruntime` runs through its `CVI_NN_*` API:

```
PyTorch → FP32 ONNX → (MLIR lowering) → TPU-MLIR INT8 calibration → .cvimodel → cviruntime on SG2002 NPU
```

The dynamic and static QDQ ONNX files from Week 8 are ONNX Runtime baselines; their
ORT calibration scales are not reused by TPU-MLIR. (BM-series Sophgo targets emit
`.bmodel`; SG2002 uses the CV18xx `.cvimodel` path.) Assignments that satisfy this
week's brief are directly reusable in Week 9, as long as the calibration images are
stored as files. Remind students that NPU operator support is narrower than ONNX
Runtime's and should be validated with the Week 9 toolchain; keeping the graph simple
reduces the risk of CPU fallback or compilation failure. The final capstone in Week 12
will run on the LicheeRV Nano.

---

## 10. Source list

See `references.md` for the full annotated list. Core sources used in this guide:

- ONNX Runtime documentation — quantization (dynamic, static PTQ, QDQ, calibration).
- PyTorch documentation — `torch.onnx.export`, `torch.nn.utils.prune`.
- Jacob et al. (2018), *Quantization and Training of Neural Networks for Efficient
  Integer-Arithmetic-Only Inference* — affine quantization and QAT.
- Han et al. (2015), *Deep Compression* — pruning, trained quantization, Huffman coding.
- Hinton et al. (2015), *Distilling the Knowledge in a Neural Network* — distillation.
- Sophgo TPU-MLIR and Sipeed LicheeRV Nano documentation — SG2002 NPU and `.cvimodel`
  deployment pipeline (further reading for Week 9).
