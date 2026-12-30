# Week 8 · Session 2 — Export, quantize, benchmark lab

| Field | Value |
|---|---|
| **Module** | Week 8 — Model Optimization in Practice (From Scratch to Edge AI) |
| **Session** | 2 of 2 |
| **Duration** | 105 minutes (fits a 90–120 minute slot) |
| **Audience** | University students and hobbyists who completed Weeks 1–7 and Session 1 |
| **Prerequisites** | Session 1; a working Python environment with `torch`, `onnx`, `onnxruntime`, and `numpy`; the Demo 1 and Demo 2 notebooks. |
| **Materials** | Laptop or Google Colab; `demos/week08_demo_1_export_onnx.ipynb`; `demos/week08_demo_2_quantization_benchmark.ipynb`; `demos/week08_support.py`; `demos/artifacts/tinycnn_mnist_fp32.pt`; reference `demos/artifacts/benchmark_results.json`. |
| **Learning objectives addressed** | LO2 and LO5 (reinforced); LO6, LO7, LO8 (primary) |

> **Week 8 takeaway:** Optimization is an evidence-based trade-off: measure model size, accuracy, and latency before and after every change, and only trust numbers you measured fairly.

## Session plan

| Time | Section | Content |
|---|---|---|
| 0:00–0:08 | 1. Recap and lab goals | Workflow: FP32 baseline → ONNX export → validate → dynamic/static INT8 → evaluate and benchmark → report. |
| 0:08–0:30 | 2. Export PyTorch → ONNX | `TinyCNN`; export checklist; `onnx.checker`; ONNX Runtime session; output comparison; graph inspection. |
| 0:30–0:50 | 3. Quantize with ONNX Runtime | Dynamic quantization; static PTQ with `CalibrationDataReader`; calibration design. |
| 0:50–1:00 | Break | — |
| 1:00–1:25 | 4. Benchmark and interpret | Full-test accuracy, size, latency protocol, results table, why dynamic is slower and static faster, NPU preview. |
| 1:25–1:40 | 5–7. Checkpoints, troubleshooting, exercises, assignment | Lab checkpoints, common errors, Exercise 2/3 clinic, assignment briefing. |
| 1:40–1:45 | 7. Week 9 bridge, recap, exit ticket | TPU-MLIR preview, summary, one-sentence exit ticket. |

## 1. Recap and lab workflow

In Session 1 you estimated sizes, FLOPs, latency, and quantization error on paper. Today you turn those estimates into measurements. Four points carry over: parameters are fixed while activations scale with input and batch; MB and MiB differ; one MAC is two FLOPs; and static PTQ is the starting point for an INT8 NPU, with dynamic quantization as a CPU baseline and QAT as the accuracy fallback.

```text
FP32 PyTorch checkpoint
   → export (eval, opset 17, fixed shape)
   → tinycnn_fp32.onnx → onnx.checker + ONNX Runtime equivalence check
   → dynamic INT8  |  static INT8 (300 calibration images)
   → evaluate on 10,000 test images + benchmark (100 warm-up, 1,000 timed)
   → results table, benchmark_results.json, chart, short report
```

Your lab succeeds when the ONNX file passes `onnx.checker`; outputs match PyTorch to about `1e-6`; both quantized models load and run; accuracy stays within 0.1 percentage points (pp) of FP32 on the reference task; the benchmark follows the agreed protocol and reports median and p95; and `benchmark_results.json` plus a chart are saved.

## 2. Export PyTorch to ONNX

ONNX (Open Neural Network Exchange) is an open graph format that lets a model trained in one framework run in another runtime or compiler. ONNX Runtime (ORT) executes it; TPU-MLIR consumes it in Week 9.

A graph is a directed acyclic network whose nodes are operators (Conv, Relu, and so on), whose edges are tensors, and whose initializers hold weights. Export copies the trained weights and records the operations for a fixed input shape. It is a translation, not a retraining, so outputs should match within floating-point tolerance.

Before exporting, call `model.eval()` so dropout is off and BatchNorm uses running statistics; use a fixed `(1, 1, 28, 28)` float32 dummy input; set `opset_version=17`; pass `dynamo=False` for the TorchScript-based exporter used in this course; name the tensors `input` and `logits`; keep batch 1; save under `artifacts/`.

```python
import torch
from week08_support import load_or_train_model

model = load_or_train_model()  # loads the checkpoint, or trains if missing
model.eval()

dummy = torch.randn(1, 1, 28, 28)
with torch.no_grad():
    torch.onnx.export(
        model,
        dummy,
        "artifacts/tinycnn_fp32.onnx",
        export_params=True,
        opset_version=17,
        do_constant_folding=True,
        input_names=["input"],
        output_names=["logits"],
        dynamo=False,
    )
```

`onnx.checker.check_model` validates the protobuf structure, opset, and tensor types and shapes. It does not prove numerical correctness or accuracy.

```python
import onnx

onnx_model = onnx.load("artifacts/tinycnn_fp32.onnx")
onnx.checker.check_model(onnx_model)
print(sorted({node.op_type for node in onnx_model.graph.node}))
# ['Conv', 'Flatten', 'Gemm', 'MaxPool', 'Relu']
```

Next, run the model in ORT. Create an `InferenceSession` on CPU, read the real input and output names from the session, and compare with PyTorch on the same batch.

```python
import numpy as np
import onnxruntime as ort
from week08_support import get_mnist_datasets

sess = ort.InferenceSession(
    "artifacts/tinycnn_fp32.onnx",
    providers=["CPUExecutionProvider"],
)
input_name = sess.get_inputs()[0].name      # "input"
output_name = sess.get_outputs()[0].name    # "logits"

_, test_ds = get_mnist_datasets()
x = test_ds[0][0].unsqueeze(0)  # (1, 1, 28, 28), preprocessed
with torch.no_grad():
    torch_logits = model(x).numpy()
ort_logits = sess.run([output_name], {input_name: x.numpy()})[0]
print("max abs diff:", np.max(np.abs(torch_logits - ort_logits)))
# reference: 1.371e-6
```

The reference maximum absolute difference is 1.371 × 10⁻⁶ on one test input at batch size 1. Small differences come from floating-point summation order. A large difference means something is wrong: training mode, preprocessing, input name or dtype, or wrong weights. Feed identical values to both models; `torch.no_grad()` keeps the reference pass lightweight.

The exported file is 425,503 bytes against 423,464 bytes of raw FP32 weights; the 2,039-byte gap is graph metadata. The reference graph has exactly five operator types:

| Operator | Role in `TinyCNN` |
|---|---|
| Conv | 2D convolutions; most weights and MACs |
| Relu | Elementwise max(0, x); activation |
| MaxPool | Spatial downsampling; shrinks activations |
| Flatten | Reshapes feature maps into a vector |
| Gemm | General matrix multiply; the classifier |

That simplicity matters for Week 9: NPU operator support is narrower than ORT's, and familiar operators are less likely to fall back to the CPU.

## 3. Quantize with ONNX Runtime

Dynamic quantization converts supported weights to 8-bit ahead of time and computes activation scales during inference. It needs no calibration data; the reference file is 113,843 bytes and scores 98.48%. Treat it as a quick CPU baseline, not the NPU path.

```python
from onnxruntime.quantization import QuantType, quantize_dynamic

quantize_dynamic(
    model_input="artifacts/tinycnn_fp32.onnx",
    model_output="artifacts/tinycnn_dynamic_int8.onnx",
    weight_type=QuantType.QUInt8,
)
```

Static PTQ fixes activation ranges from calibration data. Demo 2 draws 300 preprocessed training images with seed 42 and wraps them in a reader.

```python
import random
from onnxruntime.quantization import QuantFormat, QuantType, quantize_static
from week08_support import (
    CALIBRATION_COUNT, SEED, MnistCalibrationDataReader,
    get_mnist_datasets, make_calibration_tensors,
)

train_ds, _ = get_mnist_datasets()
indices = random.Random(SEED).sample(range(len(train_ds)), CALIBRATION_COUNT)
calib_tensors = make_calibration_tensors(train_ds, indices)  # 300 x (1, 1, 28, 28)
reader = MnistCalibrationDataReader("input", calib_tensors)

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

A `CalibrationDataReader` requires one method: `get_next()` returns `{input_name: array}` with one `(1, 1, 28, 28)` sample, then `None` when the calibration set is exhausted. Our `MnistCalibrationDataReader` in `week08_support.py` implements this contract and also provides `rewind()` as a convenience reset; the base class does not require `rewind()`.

`QuantFormat.QDQ` inserts QuantizeLinear and DequantizeLinear nodes around operators. QuantizeLinear applies `q = clamp(round(x / s) + z)`; DequantizeLinear applies `x_hat = s × (q - z)`. Scales and zero points are stored as initializers, so the graph exposes its quantization parameters to any tool that reads it; at session load, ORT recognizes QDQ patterns and fuses them into integer kernels.

`activation_type=QuantType.QUInt8` makes activations unsigned 8-bit (asymmetric, one scale per activation tensor); `weight_type=QuantType.QInt8` makes weights signed 8-bit; `per_channel=True` gives each weight channel its own scale. The reference static file is 116,881 bytes and scores 98.44%. It is slightly larger than the dynamic file because QDQ adds scales, zero points, and nodes, but it carries the fixed activation scales an NPU needs.

Calibration data is not a formality: 300 training images with seed 42, preprocessed exactly as in training. Test images would contaminate evaluation; wrong normalization estimates wrong ranges.

## 4. Benchmark and interpret

Protocol: ONNX Runtime 1.20.1 with `CPUExecutionProvider` on an Intel Core Ultra 7 255HX desktop CPU (default session options, identical for all models), Python 3.12, PyTorch 2.13.0, NumPy 1.26.4; accuracy on the full 10,000-image MNIST test set; latency at batch 1 after 100 warm-up runs and 1,000 timed runs; report median and p95. Latency depends on the machine; accuracy and file sizes are reproducible with the shipped checkpoint, calibration sampling (`random.Random(42)`), and scripts.

| Model | File size (bytes) | Size vs FP32 | Test accuracy | Median latency (ms) | p95 latency (ms) |
|---|---:|---:|---:|---:|---:|
| ONNX FP32 | 425,503 | 1.00× | 98.49% | 0.0394 | 0.0429 |
| ONNX dynamic INT8 | 113,843 | 3.74× smaller | 98.48% | 0.0592 | 0.0631 |
| ONNX static INT8 (QDQ) | 116,881 | 3.64× smaller | 98.44% | 0.0236 | 0.0248 |

Demo 2 uses the benchmark helper in `week08_support.py`; its core follows this pattern:

```python
import time
import numpy as np

def benchmark(sess, input_name, output_name, x, warmup=100, runs=1000):
    for _ in range(warmup):
        sess.run([output_name], {input_name: x})
    times_ms = np.empty(runs)
    for i in range(runs):
        t0 = time.perf_counter()
        sess.run([output_name], {input_name: x})
        times_ms[i] = (time.perf_counter() - t0) * 1000.0
    return float(np.median(times_ms)), float(np.percentile(times_ms, 95))
```

**Accuracy.** 98.49% is 9,849 correct out of 10,000, so one image equals 0.01 percentage points. Dynamic INT8 at 98.48% loses one image (9,848 correct); static INT8 at 98.44% loses five (9,844 correct). The static delta is −0.05 pp — negligible on MNIST, but compare it with your product tolerance rather than assuming.

**Size.** The reductions are 3.74× and 3.64×, not 4×, because of metadata, scales, and tensors not stored as single-byte weights. Static is 3,038 bytes larger than dynamic (about 2.7%), the price of explicit QDQ parameters and nodes.

**Latency.** FP32 has a 0.0394 ms median and 0.0429 ms p95; dynamic has 0.0592 ms and 0.0631 ms; static has 0.0236 ms and 0.0248 ms. At batch 1 these correspond to roughly 25,381, 16,892, and 42,373 FPS, which ignores capture, preprocessing, and post-processing.

**Why is dynamic slower here?** It quantizes activations during every inference: computing ranges, scales, and zero points, then quantizing and dequantizing. For a 105,866-parameter model that fits in cache, this per-call overhead outweighs the memory savings, and the CPU gains little from smaller weights at this size. Static PTQ fixes every scale, so ORT fuses QDQ into efficient integer kernels with no per-inference range computation — hence 0.0236 ms.

**Does that make INT8 pointless?** No. The SG2002 NPU is built from INT8 multiply–accumulate units rated at 1 TOPS; FP32 is not its native mode. NPUs execute fixed-point graphs with calibration-derived scales, exactly what static PTQ exports, while dynamic activation quantization does not match that execution model. Neither desktop result predicts NPU speed: Week 9 compiles and Week 10 measures on the board.

**Calibration pitfalls.**

- Test-set calibration contaminates evaluation; preprocessing mismatch (normalization, resize, channel order, dtype) estimates wrong ranges; one-class, one-lighting, or corrupted samples are unrepresentative.
- Very few samples give unstable ranges; 100–500 is typical, and the demo uses 300.
- Forgetting the batch axis triggers a rank error; yield `(1, C, H, W)`.
- Failing to record the seed and indices makes the package irreproducible.
- Changing the model or input shape after calibration invalidates the ranges; recalibrate.

**Fair benchmarking rules.**

- Keep machine, runtime version, provider, thread count, batch size, and input dtype constant.
- Warm up at least 20 runs (100 here) and time at least 200 (1,000 here).
- Report median and p95; exclude warm-up and session creation.
- Evaluate accuracy on the full held-out test set, never on calibration data.
- Run on a quiet machine, repeat, record the environment, and never compare different conditions.

## 5. Guided lab steps and checkpoints

Work through Demo 1, then Demo 2, pausing at each cell to predict the output before running it. Reference results are shown for comparison; your latency will vary.

| Step | Action | Reference result |
|---|---|---|
| 1 | Open Demo 1 and check versions | ONNX 1.17.0, ONNX Runtime 1.20.1 |
| 2 | Load `TinyCNN` | 105,866 parameters; 423,464 / 211,732 / 105,866 B |
| 3 | Verify PyTorch FP32 accuracy | 98.49% on the 10,000-image test set |
| 4 | Export ONNX with the checklist | `tinycnn_fp32.onnx` created |
| 5 | Run `onnx.checker`; list operators | Valid; Conv, Relu, MaxPool, Flatten, Gemm |
| 6 | Open an ORT session; compare outputs | Max abs diff ≈ 1.371 × 10⁻⁶; 425,503 B |
| 7 | Dynamic quantize; evaluate | 113,843 B; 98.48% |
| 8 | Static quantize with the reader; evaluate | 116,881 B; 98.44% |
| 9 | Benchmark all three models | Medians 0.0394 / 0.0592 / 0.0236 ms |
| 10 | Fill the table; save JSON and chart | `benchmark_results.json` saved |

**Check your understanding 1 — Interpreting the table.** Which model would you ship to the SG2002 NPU, and why? Use size, accuracy, and latency.

<details>
<summary>Show answer</summary>

Static INT8: 116,881 bytes (3.64× smaller), 98.44% (−0.05 pp, five test images), and the fastest median, 0.0236 ms. More importantly, its QDQ graph carries fixed activation scales, the execution model of an INT8 NPU. Dynamic INT8 is smaller (113,843 bytes) and scores 98.48%, but quantizes activations at runtime, making it a CPU baseline. QAT only if static accuracy falls below the requirement. NPU latency is unknown until Week 10.

</details>

**Check your understanding 2 — Accuracy in images.** FP32 scores 98.49% and static INT8 98.44% on 10,000 test images. How many images differ, and what does 98.48% for dynamic INT8 mean?

<details>
<summary>Show answer</summary>

98.49% = 9,849 images; 98.44% = 9,844; the difference is 5 images (0.05 pp). Dynamic INT8 at 98.48% is 9,848, one fewer than FP32. One image is 0.01 pp on 10,000 test images. Five images show the effect on this task is tiny, not that quantization helps or hurts in general; compare the delta with the product tolerance.

</details>

**Check your understanding 3 — Why dynamic is slower.** Explain why dynamic INT8 has a 0.0592 ms median while static INT8 has 0.0236 ms, and why the NPU changes the picture.

<details>
<summary>Show answer</summary>

Dynamic quantization computes activation ranges, scales, and zero points inside each inference, then quantizes and dequantizes; for a tiny model in cache, that overhead outweighs the memory saved. Static PTQ fixes scales in the graph, so ORT fuses QDQ into integer kernels with no per-call range work. On the SG2002 NPU, INT8 is the native datapath and static scales are required by the compiler. Desktop numbers do not predict NPU latency; measure on the board in Week 10.

</details>

**Check your understanding 4 — A bad calibration set.** A student calibrates with 100 test images without training normalization; their reader yields `(1, 28, 28)`. After adding an axis it runs, but static accuracy collapses. Diagnose and give the corrected procedure.

<details>
<summary>Show answer</summary>

First, the reader yields rank-3 `(1, 28, 28)`; the model expects `(1, 1, 28, 28)`, so add a batch axis. Second, test-image calibration contaminates the held-out evaluation; use the training split. Third, missing normalization estimates ranges on the wrong distribution; match training preprocessing. Fourth, 100 undocumented images may be unrepresentative and are not reproducible. Procedure: confirm the pipeline by running FP32 ONNX through the same evaluation code; sample 300 training images with seed 42; preprocess as in training; yield `(1, 1, 28, 28)` per call (and reset the reader with `rewind()` if you reuse it); calibrate; evaluate on the full held-out test set.

</details>

**Check your understanding 5 — Fair benchmarking.** A classmate reports FP32 at 0.010 ms from 10 runs with no warm-up on an idle laptop, and static INT8 at 0.030 ms from 50 runs on a busy laptop with a different runtime. What is wrong, and how should they redo it?

<details>
<summary>Show answer</summary>

The comparison is unfair: different machines, run counts, warm-up, load, and possibly runtime versions and thread settings. Use one machine and runtime; warm up at least 20 runs (100 in the reference); time at least 200 (1,000 in the reference); keep batch 1 and the same input dtype; report median and p95; exclude session creation; and repeat on a quiet machine. Only then compare the medians.

</details>

## 6. Troubleshooting

| Symptom | Likely cause | Fix |
|---|---|---|
| `Invalid rank for input: input Got: 3 Expected: 4` | The reader hands over `(C, H, W)` | Add a batch dimension — `x[None, ...]` in NumPy or `x.unsqueeze(0)` for a tensor — so the shape is `(1, C, H, W)`. |
| ORT output does not match PyTorch | Model in training mode, different preprocessing, or the wrong input name/dtype | Switch to `.eval()`, compare raw tensors, and inspect `sess.get_inputs()`. |
| Export fails with `aten::...`/unsupported op | Untranslatable op or data-dependent control flow | Replace the op, restructure control flow, confirm the opset, or try dynamo. |
| Accuracy collapses after static quantization | Calibration images unlike deployment, mismatched preprocessing, ranges that clip or stretch | Recalibrate on representative training images, confirm normalization, and enlarge the sample. |
| Dynamic INT8 runs slower than FP32 | Tiny model plus per-call overhead on a CPU that gains little from 8-bit | Expected; benchmark static PTQ and the target device. |
| `ModuleNotFoundError: onnxruntime` | The package is not in the kernel's environment | Install it with the interpreter that runs the notebook. |
| Static latency jumps between runs | Frequency scaling, thread count, or background load | Warm up, pin threads, use the median of many runs, and stay on one machine. |

## 7. Exercises, assignment, Week 9 bridge, and wrap-up

**Exercises (25 minutes each; start in the clinic or finish outside class).**

- **Exercise 2 — Affine quantization from scratch.** Implement `quantize_affine` and `dequantize_affine` in NumPy, compute `s` and `z`, measure maximum and mean error, and test symmetric int8 and unsigned uint8. Deliver the functions, an error table, and a 2–3 sentence reflection. This reinforces Session 1 arithmetic.
- **Exercise 3 — Pruning and sparsity.** Use `torch.nn.utils.prune.l1_unstructured` to prune 50% of TinyCNN's convolution weights. Measure sparsity, accuracy change, and file size (bake the masks with `prune.remove()`), then explain why the dense disk size does not drop.

**Assignment briefing — Optimization Readiness Package (20 points).** Work from your Week 6 CIFAR-10 CNN, or TinyCNN if that checkpoint is missing. Export and validate ONNX, draw a 200-image calibration set from training data, run both dynamic and static INT8, measure held-out accuracy, benchmark latency, and write a 400–600 word report. The submission is a reproducible `export/` folder containing `model.onnx`, the calibration set, metrics JSON, and the report. Marks break down as completeness and reproducibility (4), ONNX export plus validation (4), calibration quality (3), benchmark methodology and results (5), and analysis and NPU readiness (4). The demo uses 300 calibration images; the assignment asks for 200 — follow the brief.

**Week 9 bridge.** TPU-MLIR, Sophgo's compiler for the SG2002/CV18xx path (`--processor cv181x`), lowers the **FP32** `model.onnx` through MLIR (Multi-Level Intermediate Representation), applies its own symmetric INT8 calibration using an image folder (the docs describe roughly 100–1,000 images), and emits a `.cvimodel` that `cviruntime` executes on the SG2002 NPU. Its inputs are what you built today: the FP32 `model.onnx` plus the calibration images saved as files. The QDQ scales in the ONNX Runtime static model are not reused. Keep the graph simple and validate operator support with the Week 9 toolchain; operators the NPU does not support may fall back to the CPU or fail. Do not assume ORT INT8 accuracy equals NPU accuracy — validate on the board in Week 10.

**Exit ticket.** In one sentence: *Which model would you ship to the NPU, and why?* Submit it before you leave. Expected: static INT8, citing size, accuracy, and the NPU's fixed-point execution.

**Recap.** You exported and validated an ONNX model; applied dynamic and static QDQ quantization with a training-split reader; measured size, accuracy, and latency; and explained the latency surprise.

> **Week 8 takeaway:** Optimization is an evidence-based trade-off: measure model size, accuracy, and latency before and after every change, and only trust numbers you measured fairly.
