---
marp: true
theme: week08
paginate: true
size: 16:9
footer: From Scratch to Edge AI · Week 8 · Session 2
---

<!-- _class: lead -->

# Export, quantize, benchmark

## Week 8 · Session 2 — Model Optimization in Practice

105 minutes · Laptop or Colab · Demo 1 + Demo 2

> **Week 8 takeaway:** Optimization is an evidence-based trade-off: measure model size, accuracy, and latency before and after every change, and only trust numbers you measured fairly.

<!--
Speaker notes (0:00–0:01:00). Welcome to the lab. Today the estimates from Session 1 become measurements on TinyCNN. State the takeaway sentence again: measure size, accuracy, and latency, and trust only fair numbers. Remind students that both demo notebooks are shipped with artifacts, so they can run top to bottom without training.
-->

---

<!-- _class: compact figure-md -->

## Today's lab: turn estimates into evidence

![Model optimization workflow: FP32 baseline, export and validate ONNX, INT8 quantization, benchmark accuracy, size, and latency, then package for Week 9](../../../shared/diagrams/optimization-workflow.svg)

- **Lab succeeds when:** the ONNX (Open Neural Network Exchange) file passes `onnx.checker`; PyTorch and ONNX Runtime outputs match to ~1e-6; both INT8 models run; accuracy stays within 0.1 percentage points (pp) of FP32; median and p95 are reported; results JSON and chart saved.
- **Reference target:** FP32 (32-bit float) **98.49% / 425,503 B** → static INT8 (8-bit integer) **98.44% / 116,881 B** at **0.0236 ms** median.

<!--
Speaker notes (0:01:00–0:03:30). Draw the workflow on the board as you show the diagram: FP32 baseline → export ONNX → validate with onnx.checker and ONNX Runtime → dynamic INT8 or static INT8 → evaluate on the full test set and benchmark → report and package. State the success criteria and the reference target. The flow chart is shared/diagrams/optimization-workflow.svg, and its tag values match the canonical run (FP32 98.49% / 425,503 B; dynamic 113,843 B / 98.48%; static 116,881 B / 98.44% / 0.0236 ms).
-->

---

<!-- _class: dense -->

## Demo model: TinyCNN (105,866 parameters)

- Input `(1, 1, 28, 28)` grayscale MNIST; 10 classes. FP32 weights **423,464 B = 0.423 MB** (FP16, 16-bit float: 211,732 B; INT8: 105,866 B).
- Parameters include biases. ReLU is `max(0, x)`; MaxPool halves spatial size.

| Block | Layers | Output | Parameters |
|---|---|---|---:|
| Stem | Conv 1→16, 3×3, pad 1; ReLU; MaxPool 2 | 16 × 14 × 14 | 160 |
| Block 2 | Conv 16→32, 3×3, pad 1; ReLU; MaxPool 2 | 32 × 7 × 7 | 4,640 |
| Flatten | Reshape 32 × 7 × 7 → 1,568 | 1,568 | 0 |
| Classifier | Linear 1568 → 64; ReLU | 64 | 100,416 |
| Output | Linear 64 → 10 | 10 logits | 650 |
| **Total** | | | **105,866** |

<!--
Speaker notes (0:03:30–0:06:00). Open Demo 1 and show the TinyCNN definition in week08_support.py. Count the parameters with the class: Conv1 1×16×3×3 + 16 = 160; Conv2 16×32×3×3 + 32 = 4,640; Linear1 1,568×64 + 64 = 100,416; Linear2 64×10 + 10 = 650; total 105,866. The FP32 weight footprint is 105,866 × 4 = 423,464 B = 0.423 MB; FP16 is 211,732 B; INT8 is 105,866 B. Ask students to predict the number of parameters before revealing the table.
-->

---

<!-- _class: dense -->

## Setup, files, and runtime

| File | Purpose |
|---|---|
| `demos/week08_demo_1_export_onnx.ipynb` | Export, validate, and inspect the graph |
| `demos/week08_demo_2_quantization_benchmark.ipynb` | Dynamic + static INT8, accuracy, latency, JSON + chart |
| `demos/week08_support.py` | `TinyCNN`, data, ORT helpers, benchmark, calibration reader |
| `demos/artifacts/` | Checkpoint, ONNX models, results JSON, chart |

- Install into the notebook kernel's environment: `python -m pip install -r requirements.txt`.
- Verified stack: Python 3.12 · PyTorch 2.13.0 · ONNX 1.17.0 · ONNX Runtime 1.20.1 · NumPy 1.26.4; no GPU.
- Runtime: Demo 1 ≈ 10 s; Demo 2 ≈ 10–30 s (reference ~7–9 s); retraining if the checkpoint is missing ≈ 1 min 20 s.

<!--
Speaker notes (0:06:00–0:08:00). Point students to the two notebooks and the shared support module. Check the environment before starting: `python -m pip install -r requirements.txt` must go into the same interpreter as the Jupyter kernel; if `ModuleNotFoundError: onnxruntime` appears, the kernel is in a different environment. Demo 1 is about 10 s with the shipped checkpoint and local MNIST; Demo 2 is 10–30 s (reference 7–9 s). Only if the checkpoint is missing does training run (about 1 min 20 s on CPU, slower on low-core laptops). MNIST resolves from W08_MNIST_ROOT, then a sibling week5/data, then downloads about 12 MB to demos/data.
-->

---

## Why ONNX? One graph, many runtimes

- **ONNX (Open Neural Network Exchange)** is an open graph format for exchanging models between frameworks and tools. **ONNX Runtime (ORT)** executes it; Week 9's TPU-MLIR (the NPU compiler) consumes it. **NPU** = neural processing unit.
- A graph is a directed acyclic network: **nodes** are operators (Conv, Relu, MaxPool, Flatten, Gemm = general matrix multiply), **edges** are tensors, and **initializers** hold weights.
- Export copies the trained weights and records the operations for a **fixed input shape**; it is a translation, not retraining — outputs should match within floating-point tolerance.
- Keep the graph simple: NPU operator support is narrower than ORT's; unsupported operators may fall back to the CPU or fail in Weeks 9–10.

<!--
Speaker notes (0:08:00–0:11:00). ONNX is the interchange format; ONNX Runtime executes it; TPU-MLIR consumes it in Week 9. In a graph, nodes are operators, edges are tensors, and initializers hold weights. Export is a translation of the trained computation graph for a fixed input shape, not retraining, so accuracy should not change. Why keep it simple? NPU operator support is narrower than ORT's; a graph with only familiar operators is less likely to fall back to the CPU in Weeks 9 and 10.
-->

---

## Export checklist: prevent silent bugs

| Setting | Why it matters |
|---|---|
| `model.eval()` | Dropout is off; BatchNorm uses running statistics |
| `torch.no_grad()` | Lightweight reference pass; no gradients recorded |
| `opset_version=17` | Course convention; ONNX operator set 17, verified with ONNX 1.17.0 |
| `dynamo=False` | TorchScript-based exporter used in this course |
| `input_names=["input"]`, `output_names=["logits"]` | Stable names for ORT, quantization, and Week 9 |
| Fixed shape `(1, 1, 28, 28)`, float32, batch 1 | Export and benchmark convention |
| `export_params=True`, `do_constant_folding=True` | Embed trained weights; fold constant expressions |

> Export is a translation, not retraining: a correct export should not change accuracy.

<!--
Speaker notes (0:11:00–0:14:30). Emphasise `.eval()`, `torch.no_grad()`, fixed input shape, explicit names, and opset 17. The biggest silent bug is leaving the model in training mode: dropout stays active and BatchNorm uses batch statistics, so outputs differ. Keep batch 1 and float32 NCHW input (1, 1, 28, 28). `dynamo=False` selects the TorchScript-based exporter used in this course; it emits a deprecation warning on PyTorch 2.13 that the demo notebook silences. Save under `artifacts/` and keep the notebook reproducible from the top.
-->

---

## Export in code

```python
import torch
from week08_support import load_or_train_model

model = load_or_train_model()  # loads checkpoint, or trains if missing
model.eval()
dummy = torch.randn(1, 1, 28, 28)
with torch.no_grad():
    torch.onnx.export(
        model, dummy, "artifacts/tinycnn_fp32.onnx",
        export_params=True, opset_version=17,
        do_constant_folding=True, dynamo=False,
        input_names=["input"], output_names=["logits"],
    )
```

- Fixed `(1, 1, 28, 28)` dummy input, batch 1, names `input` and `logits`.
- Result: `artifacts/tinycnn_fp32.onnx`, **425,503 bytes** (reference).

<!--
Speaker notes (0:14:30–0:18:30). Live-code this in Demo 1, pausing at each line so students predict it. `load_or_train_model()` loads the shipped checkpoint or retrains if missing; `model.eval()` switches off dropout and uses running statistics; the dummy input fixes shape and batch. Names `input` and `logits` make later ORT sessions and quantization predictable. Reference output is tinycnn_fp32.onnx at 425,503 bytes.
-->

---

## Validate: structure, then numbers

- `onnx.checker.check_model` → **PASS**: validates the model structure, opset, tensor types, and shapes. It does not prove accuracy.
- Graph: **10 nodes, 5 operator types** (table). Numerical check: same input through PyTorch and ORT → max absolute logit difference **1.371 × 10⁻⁶**; a large difference signals a bug.
- File **425,503 B** vs raw FP32 weights **423,464 B** → **+2,039 B (+0.48%)** of graph metadata.

| Operator | Count | Role in TinyCNN |
|---|---:|---|
| Conv | 2 | 2D convolutions; most weights and MACs |
| Relu | 3 | Elementwise max(0, x) |
| MaxPool | 2 | Spatial downsampling; shrinks activations |
| Flatten | 1 | Reshapes feature maps into a vector |
| Gemm | 2 | General matrix multiply; the classifier |

<!--
Speaker notes (0:18:30–0:30:00). First check structure: onnx.checker validates the model, opset, tensor types, and shapes, but it does not prove numerical correctness or accuracy. Then inspect the graph: 10 nodes and 5 operator types — Conv ×2, Relu ×3, MaxPool ×2, Flatten ×1, Gemm ×2. Next run the same input through PyTorch and ORT and compare outputs: max absolute difference 1.371 × 10^-6 on one batch; small differences come from floating-point summation order. If the difference is large, suspect training mode, different preprocessing, wrong input name or dtype, or wrong weights. Finally, explain the file size: 425,503 B against 423,464 B of raw FP32 weights; the 2,039-byte gap is graph metadata (+0.48%).
-->

---

## Dynamic quantization: INT8 weights, runtime activations

```python
from onnxruntime.quantization import QuantType, quantize_dynamic

quantize_dynamic(
    model_input="artifacts/tinycnn_fp32.onnx",
    model_output="artifacts/tinycnn_dynamic_int8.onnx",
    weight_type=QuantType.QUInt8,
)
```

- No calibration data; activation ranges, scales, and zero points are computed during each inference.
- Result: **113,843 B** (3.74× smaller than FP32) · **98.48%** on 10,000 test images · **0.0592 ms** median (p95 0.0631 ms).
- The graph uses `DynamicQuantizeLinear`, `ConvInteger`, `MatMulInteger`, plus float glue.
- Treat it as a quick CPU baseline, not the NPU path.

<!--
Speaker notes (0:30:00–0:36:00). Run Demo 2's dynamic quantization cell. Dynamic quantization converts supported weights to 8-bit ahead of time and computes activation scales during inference, so no calibration set is needed. The reference file is 113,843 bytes (3.74× smaller than FP32), scores 98.48% on the 10,000 test images, and has a 0.0592 ms median latency with p95 0.0631 ms. Point out that the resulting graph contains DynamicQuantizeLinear, ConvInteger, and MatMulInteger plus float glue. This is a CPU baseline; it is not the fixed-point graph an NPU expects.
-->

---

<!-- _class: code-sm -->

## Static PTQ: calibrate with a data reader

**Static post-training quantization (PTQ):** 300 training images (seed 42) · QDQ (QuantizeLinear → DequantizeLinear) · QUInt8 activations · QInt8 per-channel weights.

```python
import random
from onnxruntime.quantization import QuantFormat, QuantType, quantize_static
from week08_support import (SEED, CALIBRATION_COUNT, get_mnist_datasets,
    make_calibration_tensors, MnistCalibrationDataReader)
train_ds, _ = get_mnist_datasets()
indices = random.Random(SEED).sample(
    range(len(train_ds)), CALIBRATION_COUNT)
calib = make_calibration_tensors(train_ds, indices)
reader = MnistCalibrationDataReader("input", calib)
quantize_static(
    model_input="artifacts/tinycnn_fp32.onnx",
    model_output="artifacts/tinycnn_static_int8.onnx",
    calibration_data_reader=reader,
    quant_format=QuantFormat.QDQ,
    activation_type=QuantType.QUInt8,
    weight_type=QuantType.QInt8,
    per_channel=True,
)
```

<!--
Speaker notes (0:36:00–0:44:00). Run Demo 2's quantization sections. Static PTQ fixes activation ranges from calibration data. Demo 2 draws 300 preprocessed training images with `random.Random(42).sample(range(len(train_ds)), 300)` and wraps them in `MnistCalibrationDataReader`. The reader yields `{input_name: array}` with one (1, 1, 28, 28) sample per `get_next()` call, returns None when exhausted, and implements `rewind()` to reset. `quantize_static` is called with QDQ format, QUInt8 activations, QInt8 per-channel weights. The reference manifest records the first indices, class counts, and seed 42.
-->

---

## Static PTQ: QDQ graph and results

- `QuantFormat.QDQ` inserts **QuantizeLinear** (`q = clamp(round(x/s) + z)`) and **DequantizeLinear** (`x_hat = s × (q − z)`) around operators; scales and zero points are stored as initializers, visible to tools.
- At session load, ORT recognizes QDQ patterns and fuses them into integer kernels. Activations: **QUInt8** (unsigned 8-bit, asymmetric, one scale per tensor). Weights: **QInt8**, **per-channel**.
- Reader contract: `get_next()` returns `{input_name: array}` with one `(1, 1, 28, 28)` sample, then `None`; `rewind()` is our helper reset (the base class requires only `get_next()`). Demo: 300 training images, seed 42.
- Result: **116,881 B** (3.64× smaller) · **98.44%** accuracy · **0.0236 ms** median (p95 0.0248 ms). Static is 3,038 B larger than dynamic (~2.7%) — the price of QDQ parameters and nodes.

<!--
Speaker notes (0:44:00–0:50:00). Explain the QDQ nodes: QuantizeLinear applies q = clamp(round(x/s) + z) and DequantizeLinear applies x_hat = s × (q - z). Scales and zero points are stored as initializers, so the graph exposes its quantization parameters to any tool that reads it; at session load, ORT recognizes QDQ patterns and fuses them into integer kernels. `activation_type=QuantType.QUInt8` makes activations unsigned 8-bit (asymmetric, one scale per activation tensor); `weight_type=QuantType.QInt8` makes weights signed 8-bit; `per_channel=True` gives each weight channel its own scale. The reference static file is 116,881 bytes and scores 98.44%. It is 3,038 bytes larger than the dynamic file because QDQ adds scales, zero points, and nodes, but it carries the fixed activation scales an NPU needs.
-->

---

## Benchmark protocol: same conditions or no comparison

- Accuracy on the **full 10,000-image MNIST test set** (batch 1); never on calibration data.
- Latency at **batch 1** on a fixed input (`test_ds[0]`): **100 warm-up runs**, then **1,000 timed runs**.
- Report **median** and **p95**; exclude warm-up and session creation; use `time.perf_counter()`.
- Same ORT settings for all models: ONNX Runtime 1.20.1, `CPUExecutionProvider`, default threads (`intra/inter-op = 0`), sequential execution, `ORT_ENABLE_ALL`.
- Same machine: Intel Core Ultra 7 255HX desktop CPU · Python 3.12 · PyTorch 2.13.0 · NumPy 1.26.4.
- Run on a quiet machine, repeat, and record the environment; latency is machine-dependent, while accuracy and file sizes reproduce.

<!--
Speaker notes (1:00:00–1:05:00). Walk through the protocol before revealing results. Accuracy uses the full 10,000-image test set, batch 1, never calibration data. Latency uses a fixed test image, batch 1; 100 warm-up runs are discarded, then 1,000 timed runs; report median and p95, excluding warm-up and session creation. All three models use identical session options: ONNX Runtime 1.20.1, CPUExecutionProvider, default intra/inter-op threads (0), sequential execution, ORT_ENABLE_ALL. Same machine and library versions. Tell students latency will differ on their laptops; accuracy and file sizes are the reproducible part.
-->

---

## Reference results (full 10,000-image test set)

| Model | File size (bytes) | Size vs FP32 | Test accuracy | Median (ms) | p95 (ms) |
|---|---:|---:|---:|---:|---:|
| ONNX FP32 | 425,503 | 1.00× | 98.49% | 0.0394 | 0.0429 |
| ONNX dynamic INT8 | 113,843 | 3.74× smaller | 98.48% | 0.0592 | 0.0631 |
| ONNX static INT8 (QDQ) | 116,881 | 3.64× smaller | 98.44% | 0.0236 | 0.0248 |

> INT8 cuts file size by ~3.6× with a negligible accuracy change on this task.

<p class="note">Intel Core Ultra 7 255HX CPU · ONNX Runtime 1.20.1 · batch 1 · 100 warm-up + 1,000 timed runs. PyTorch FP32 accuracy on the same test set: 98.49% (9,849/10,000). Latency is machine-dependent; accuracy and file sizes reproduce from the shipped checkpoint, calibration seed, and scripts.</p>

<!--
Speaker notes (1:05:00–1:10:30). Have students fill this table in their notes before showing it. Reference run: ONNX FP32 425,503 bytes, 98.49%, 0.0394 ms median, 0.0429 ms p95; dynamic INT8 113,843 bytes (3.74× smaller), 98.48%, 0.0592 ms, 0.0631 ms; static INT8 116,881 bytes (3.64× smaller), 98.44%, 0.0236 ms, 0.0248 ms. PyTorch FP32 accuracy is also 98.49% (9,849/10,000). Remind students these are canonical numbers recorded in demos/artifacts/benchmark_results.json; their own latency will differ.
-->

---

## The same results, visually

![Benchmark chart: three panels comparing file size, test accuracy, and median/p95 latency for ONNX FP32, dynamic INT8, and static INT8 TinyCNN models](../demos/artifacts/benchmark_chart.png)

<p class="note">Three panels: file size (decimal MB), accuracy on 10,000 test images (axis starts at 98.0%), and latency (ms, lower is better; bars = median, diamonds = p95).</p>

<!--
Speaker notes (1:10:30–1:14:00). Use the chart to reinforce the two stories: file size drops from 425,503 B to about 114,000–117,000 B, accuracy barely moves (98.49% → 98.48% / 98.44%), and latency tells a different story — dynamic INT8 is slower than FP32 on this CPU while static INT8 is faster. The accuracy panel's y-axis starts at 98.0%, so the bars exaggerate tiny differences; say this explicitly. The chart is generated by Demo 2 and saved as demos/artifacts/benchmark_chart.png.
-->

---

## Accuracy: five images in ten thousand

- One image on the 10,000-image test set = **0.01 percentage points (pp)**.

| Model | Accuracy | Correct | Delta vs FP32 |
|---|---:|---:|---:|
| ONNX FP32 | 98.49% | 9,849 | — |
| ONNX dynamic INT8 | 98.48% | 9,848 | −1 image (−0.01 pp) |
| ONNX static INT8 (QDQ) | 98.44% | 9,844 | −5 images (−0.05 pp) |

- The static delta is −0.05 pp — negligible on MNIST, but compare it with your product tolerance rather than assuming.
- Five images show the effect on this task is tiny, not that quantization helps or hurts in general. Evaluate on the held-out test set.

<!--
Speaker notes (1:14:00–1:17:30). Convert accuracy to images: 98.49% of 10,000 is 9,849 correct images. Dynamic INT8 at 98.48% is 9,848 — one fewer image; static INT8 at 98.44% is 9,844 — five fewer images (0.05 pp). One image equals 0.01 pp. Emphasise that five images show the effect on this task is tiny, not that quantization helps or hurts in general; compare the delta with the product tolerance rather than assuming it is acceptable. Always evaluate on the held-out test set, never calibration data.
-->

---

## Latency: the surprise is the lesson

- On this desktop CPU: FP32 **0.0394 ms** median; dynamic INT8 **0.0592 ms** (slower); static INT8 **0.0236 ms** (faster).
- **Why dynamic is slower:** it computes activation ranges, scales, and zero points inside every inference, then quantizes and dequantizes. For a 105,866-parameter model that fits in cache, per-call overhead outweighs the memory savings.
- **Why static is faster:** scales are fixed in the graph; ORT fuses QDQ into integer kernels with no per-call range computation.
- **Desktop ≠ NPU:** the SG2002 NPU is built from INT8 multiply–accumulate units rated 1 TOPS and requires calibration-derived fixed scales — the static PTQ execution model. Neither desktop result predicts NPU latency.

> Week 9 compiles the **FP32** ONNX graph with TPU-MLIR's own calibration; Week 10 measures on the board.

<!--
Speaker notes (1:17:30–1:25:00). This is one of the most important honest lessons of the week. Dynamic quantization computes activation ranges, scales, and zero points inside each inference, then quantizes and dequantizes; for a tiny model that fits in cache, that per-call overhead outweighs memory savings. Static PTQ fixes every scale, so ORT fuses QDQ into efficient integer kernels with no per-call range computation — hence 0.0236 ms. Does that make INT8 pointless? No: the SG2002 NPU is built from INT8 multiply-accumulate units rated at 1 TOPS; FP32 is not its native mode, and it executes fixed-point graphs with calibration-derived scales, the idea behind static PTQ; Week 9's TPU-MLIR recalibrates the FP32 ONNX with its own symmetric INT8 flow. Neither desktop result predicts NPU speed; Week 9 compiles and Week 10 measures on the board.
-->

---

## Checkpoints — interpret the evidence

**1. Ship to the SG2002 NPU.** Which model would you ship — FP32, dynamic INT8, or static INT8 — and why? Use size, accuracy, and latency.

**2. A bad calibration set.** A student calibrates with 100 test images, uses a different normalization than training, and their reader yields `(1, 28, 28)`. After adding an axis it runs, but static accuracy collapses. Name at least three mistakes and give the corrected procedure.

<!--
Speaker notes (1:25:00–1:29:00). Give pairs two minutes per question. For question 1, ask them to cite all three metrics and the execution model, not just accuracy. For question 2, prompt them to separate reader-shape mistakes from data-selection mistakes and preprocessing mistakes; there are at least four. Do not reveal the answers until both questions have been discussed.
-->

---

## Checkpoints — answers

**1. Ship static INT8.** **116,881 B** (3.64× smaller), **98.44%** (−0.05 pp, five test images), fastest median **0.0236 ms**. Its QDQ graph carries fixed activation scales — the INT8 NPU execution model. Dynamic is smaller (113,843 B) and scores 98.48% but quantizes activations at runtime, making it a CPU baseline. QAT (quantization-aware training) only if static accuracy falls below the requirement. NPU latency is unknown until Week 10.

**2. Calibration diagnosis.** Mistakes: (1) test-set calibration contaminates the held-out estimate — use the training split; (2) preprocessing mismatch shifts activation ranges; (3) the reader yields rank-3 `(1, 28, 28)` instead of `(1, 1, 28, 28)`; (4) 100 undocumented images may be unrepresentative and irreproducible. Fix: confirm the pipeline with the FP32 ONNX model; sample 300 training images with seed 42; preprocess as in training; yield `(1, 1, 28, 28)` per call (and reset the reader with `rewind()` if you reuse it); calibrate; evaluate on the full held-out test set.

<!--
Speaker notes (1:29:00–1:33:00). Question 1 expected answer: static INT8 — 116,881 bytes (3.64× smaller), 98.44% (−0.05 pp, five test images), fastest median 0.0236 ms, and its QDQ graph carries fixed activation scales, the NPU's execution model. Dynamic is smaller and scores 98.48% but quantizes activations at runtime; QAT only if static accuracy falls below the requirement; NPU latency is unknown until Week 10. Question 2: identify test-set calibration, preprocessing mismatch, rank-3 reader output, and unrepresentative undocumented sampling; the corrected procedure uses 300 training images with seed 42, training preprocessing, (1, 1, 28, 28) arrays, a reset between passes if the reader is reused, then full held-out evaluation.
-->

---

<!-- _class: dense -->

## Troubleshooting: common lab failures

| Symptom | Likely cause | Fix |
|---|---|---|
| `Invalid rank for input: input Got: 3 Expected: 4` | Reader hands over `(C, H, W)` | Add a batch axis: `x.unsqueeze(0)` or `x[None, ...]` → `(1, C, H, W)` |
| ORT output does not match PyTorch | Training mode, different preprocessing, wrong input name/dtype | Call `.eval()`, compare raw tensors, inspect `sess.get_inputs()` |
| Export fails with `aten::...` or unsupported op | Untranslatable op or data-dependent control flow | Simplify or restructure; confirm opset; consider dynamo |
| Accuracy collapses after static quantization | Calibration data unlike deployment, mismatched preprocessing, bad ranges | Recalibrate on representative training images, verify normalization, enlarge the sample |
| Dynamic INT8 runs slower than FP32 | Tiny model plus per-call overhead on a CPU that gains little from 8-bit | Expected; benchmark static PTQ and the target device |
| `ModuleNotFoundError: onnxruntime` | The package is not in the kernel's environment | Install with the interpreter that runs the notebook |

<!--
Speaker notes (1:33:00–1:35:30). Walk through the table as a clinic. The rank error means the calibration reader yielded (C, H, W); add the batch dimension so the shape is (1, C, H, W). Output mismatch means training mode, preprocessing, or the wrong input name/dtype; call .eval(), compare raw tensors, inspect sess.get_inputs(). Export failures mentioning aten:: mean an unsupported op or data-dependent control flow. Accuracy collapse after static quantization points to calibration data or preprocessing; recalibrate and inspect ranges. Dynamic INT8 slower than FP32 is expected on a tiny CPU model; benchmark static PTQ and the target device. ModuleNotFoundError means the notebook kernel is not the environment where requirements were installed.
-->

---

<!-- _class: dense -->

## Exercises: practice the arithmetic and the tools

| # | Exercise | Time | Deliverable |
|---|---|---|---|
| 1 | **Model budget:** weight memory (FP32/FP16/INT8) and convolution FLOPs/MACs for TinyCNN and the Week 6 CNN; decide what fits the 256 MiB board | ~20 min | Notebook cells with units and short interpretations |
| 2 | **Affine quantization from scratch:** NumPy `quantize_affine` / `dequantize_affine`, `s` and `z`, max/mean error, symmetric int8 and unsigned uint8 | ~25 min | Functions, error table, 2–3 sentence reflection |
| 3 | **Pruning and sparsity:** prune 50% of TinyCNN's convolution weights with `l1_unstructured`; measure sparsity, accuracy change, and file size; explain why disk size is unchanged | ~25 min | Executed notebook plus explanation |

> Start Exercises 2 and 3 in the clinic; finish them outside class. Exercise 1 is the Session 1 homework.

<!--
Speaker notes (1:35:30–1:37:30). Exercises reinforce different objectives. Exercise 1 (about 20 min) is the homework from Session 1: weight memory in FP32/FP16/INT8 and convolution FLOPs/MACs for TinyCNN and the Week 6 CNN, then decide what fits the 256 MiB board after activations and Linux. Exercise 2 (about 25 min) implements affine quantization from scratch in NumPy, including the round-ties-away-from-zero rule, measures max and mean error, and tests symmetric int8 and unsigned uint8. Exercise 3 (about 25 min) uses `torch.nn.utils.prune.l1_unstructured` to prune 50% of TinyCNN's convolution weights, measures sparsity, accuracy change, and file size, and explains why the disk size does not drop.
-->

---

<!-- _class: dense -->

## Assignment: Optimization Readiness Package (20 points)

- Work from your **Week 6 CIFAR-10 CNN** (or TinyCNN if that checkpoint is missing).
- **Deliver a reproducible `export/` folder:** `model.onnx`, a **200-image calibration set** from the training split, metrics JSON, and a **400–600-word report**; include dynamic + static INT8, held-out accuracy, latency benchmark, and ONNX validation.
- The demo uses 300 calibration images; the assignment asks for **200** — follow the brief.

| Criterion | Points |
|---|---:|
| Completeness & reproducibility | 4 |
| ONNX export & validation | 4 |
| Calibration set quality | 3 |
| Benchmark methodology & results | 5 |
| Analysis & NPU readiness | 4 |
| **Total** | **20** |

<!--
Speaker notes (1:37:30–1:40:00). The FP32 ONNX model and calibration images in this package are the direct input to Week 9's TPU-MLIR compilation, so make it reproducible. Students use their Week 6 CIFAR-10 CNN, or TinyCNN if that checkpoint is unavailable. The deliverable is an `export/` folder with model.onnx, a 200-image calibration set drawn from the training split, metrics JSON, and a 400–600-word report. They need dynamic and static INT8, held-out accuracy, a latency benchmark, and ONNX validation. Note the demo uses 300 calibration images but the assignment asks for 200 — follow the assignment brief. Walk through the rubric: completeness and reproducibility 4, ONNX export and validation 4, calibration set quality 3, benchmark methodology and results 5, analysis and NPU readiness 4, total 20.
-->

---

<!-- _class: compact figure-md -->

## Bridge to Week 9: TPU-MLIR and the SG2002 NPU

![Deployment pipeline: a PyTorch model is exported to ONNX, compiled by TPU-MLIR with calibration into an INT8 cvimodel, then executed by cviruntime on the SG2002 NPU](../../../shared/diagrams/deployment-pipeline.svg)

- **TPU-MLIR** (Sophgo's compiler for the SG2002/CV18xx path, `--processor cv181x`) lowers the **FP32** `model.onnx` through MLIR (Multi-Level Intermediate Representation), applies its own symmetric INT8 calibration from an image folder (~100–1,000 images), and emits a `.cvimodel`; `cviruntime` runs it on the SG2002 NPU.
- Inputs: FP32 `model.onnx` + calibration images saved as files. ORT's QDQ scales are not reused. Keep the graph simple; validate operator support and NPU accuracy on the board in Week 10 — ORT INT8 is not NPU accuracy.

<!--
Speaker notes (1:40:00–1:42:30). The Week 9 tool is TPU-MLIR for the SG2002/CV18xx path (--processor cv181x). It lowers the FP32 ONNX graph through MLIR (Multi-Level Intermediate Representation), applies its own symmetric INT8 calibration from an image folder (roughly 100–1,000 images), and emits a `.cvimodel` that `cviruntime` runs on the SG2002 NPU. Its inputs are what students built today: the FP32 `model.onnx` plus calibration images saved as files; the ORT QDQ scales are not reused. Keep the graph simple; operators the NPU does not support may fall back to the CPU or fail. Do not assume ORT INT8 accuracy equals NPU accuracy — validate on the board in Week 10. Stage 1–2 and the calibration set come from Week 8; stage 3 is Week 9; stage 4 is Week 10; the capstone is Week 12.
-->

---

## Summary and exit ticket

- You exported TinyCNN to ONNX, verified numerical equivalence (**1.371 × 10⁻⁶** max absolute logit difference), and inspected a simple 10-node, 5-operator graph.
- You applied dynamic and static INT8 quantization; static PTQ reached **98.44%** (9,844/10,000) with fixed activation scales for the NPU.
- You benchmarked fairly: median and p95 over 1,000 runs after 100 warm-ups; dynamic was slower on this CPU, static faster — desktop numbers do not predict the NPU.

> **Exit ticket (one sentence):** Which model would you ship to the SG2002 NPU, and why?

> **Week 8 takeaway:** Optimization is an evidence-based trade-off: measure model size, accuracy, and latency before and after every change, and only trust numbers you measured fairly.

<!--
Speaker notes (1:42:30–1:45:00). Collect the exit ticket before students leave: in one sentence, which model would you ship to the NPU, and why? Expected answer: static INT8 — 116,881 bytes (3.64× smaller), 98.44% accuracy (−0.05 pp, five test images), fastest median 0.0236 ms, and fixed calibrated activation scales that match the NPU's fixed-point execution. NPU latency is unknown until Week 10. Repeat the takeaway sentence and preview Week 9: TPU-MLIR turns the FP32 ONNX model and calibration images into a `.cvimodel`.
-->
