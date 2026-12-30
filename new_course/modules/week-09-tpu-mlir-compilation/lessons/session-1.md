# Week 9 · Session 1 — Why an NPU needs a compiler

| Field | Value |
|---|---|
| **Module** | Week 9 — Compiling for the SG2002 NPU with TPU-MLIR (From Scratch to Edge AI) |
| **Session** | 1 of 2 |
| **Duration** | 105 minutes (fits a 90–120 minute slot) |
| **Audience** | University students and hobbyists who completed Week 8 (ONNX export, quantization, calibration) |
| **Prerequisites** | Weeks 1–8; familiarity with ONNX graphs and INT8 quantization from Week 8; a laptop or Google Colab. No board needed. |
| **Materials** | Session 1 slides; `demos/artifacts/tpu_mlir/` verified artifacts; `demos/artifacts/tpu_mlir/tpu_mlir_results.json`; optional Docker image `sophgo/tpuc_dev:v3.4`. |
| **Learning objectives addressed** | LO1–LO4 primary; LO5, LO6, LO7 taught/introduced here (LO6–LO7 primary lab in Session 2); LO8 previewed here (primary in Session 2) |

> **Week 9 takeaway:** A `.cvimodel` comes from a pipeline — lower the graph, calibrate on representative images, compile for the target, and validate. The compiler's choices, not the ONNX file, decide what runs on the NPU.

## Session plan

| Time | Section | Content |
|---|---|---|
| 0:00–0:07 | 1. Welcome and roadmap | Week 8 → Week 9 → Week 10; the deployment pipeline; what a compiler is for. |
| 0:07–0:20 | 2. Why an NPU needs a compiler | High-level graph vs NPU; lowering and fusion in TinyCNN; Checkpoint 1 (0:11); operator support, CPU fallback, static shapes. |
| 0:20–0:47 | 3. Transform, calibrate, deploy | `model_transform` and preprocessing arithmetic (Checkpoint 2, 0:27); shapes and the 7/7 gate; calibration; symmetric INT8; reading the table (Checkpoint 3, 0:42); `model_deploy` gates. |
| 0:47–0:57 | Break | — |
| 0:57–1:19 | 4. Artifacts, size, and toolchain | Artifact roles; `tensor_info` and qscales; size accounting; BF16; Docker and venv setup. |
| 1:19–1:39 | 5. Failure modes, runtime preview, misconceptions | Verified failure evidence; Checkpoint 4 diagnosis (1:24); `cviruntime` C API preview; common misconceptions. |
| 1:39–1:45 | 6. Wrap-up and homework | Summary, verified vs unverified results, Exercise 1, Session 2 preview. |

## 1. Welcome and roadmap

Week 8 exported `TinyCNN` to FP32 ONNX (425,503 bytes) and built a calibration set. Week 9 asks a different question: **how does a high-level graph become an executable program for the SG2002 neural processing unit (NPU)?**

The LicheeRV Nano's SG2002 system-on-chip (SoC) has a 1 TOPS (trillion operations per second) NPU rated for INT8 (8-bit integer) arithmetic and 256 MiB of memory shared with Linux (vendor label "256 MB"). The NPU does not interpret ONNX. It runs a `.cvimodel`: a binary package of quantized weights, command buffers, and metadata produced by **TPU-MLIR**. The CV18xx/SG2002 path uses the `cv181x` target and the `cviruntime` runtime. Week 10 runs the model on the board; today we stay on the host.

| Week | Question | What you produce |
|---|---|---|
| 7 | Why optimize for the edge? | Constraints: memory, compute, power, latency. |
| 8 | How do we measure and shrink a model? | FP32 ONNX, calibration images, quantization benchmarks. |
| **9 (now)** | How does the NPU run the model? | An INT8 (and BF16) `.cvimodel` compiled with TPU-MLIR, plus artifact analysis. |
| 10 | Does it work on the board? | `cviruntime` inference, latency/FPS/memory, camera pipeline. |
| 12 | Can you ship an application? | An edge vision capstone. |

Today you learn why a compiler is needed, how to read the four artifacts, configure preprocessing, interpret calibration, and diagnose failures.

## 2. Why an NPU needs a compiler

### 2.1 Two different worlds

An ONNX graph is a portable description of tensor mathematics. TinyCNN has **10 nodes** and **5 operator types**: `Conv` ×2, `Relu` ×3, `MaxPool` ×2, `Flatten` ×1, and `Gemm` ×2; input `input` `(1, 1, 28, 28)` float32, output `logits` `(1, 10)`, and 105,866 parameters (423,464 bytes in FP32).

An NPU is different. The SG2002's NPU uses integer multiply–accumulate (MAC) arrays, small local memories, and a limited operation set. It does not run Python or read protobuf. It executes commands that load data, apply a supported operation, and write results. Its fastest datapath is **INT8**; BF16 (brain float 16) is also supported by the CV18xx toolchain but is not the format behind the 1 TOPS rating.

The compiler bridges the gap. TPU-MLIR must:

1. **Lower** operators to supported operations and **fuse** patterns such as Conv + ReLU.
2. **Choose precision and scales** via calibration (symmetric INT8) or compile BF16.
3. **Plan memory and execution**: tiling, addresses, layer groups, command order.
4. **Emit a binary package** of weights, biases, command buffers, and metadata.

Its decisions change correctness and speed; the `.cvimodel` is a different representation with different precision and operator boundaries.

### 2.2 What lowering looks like for TinyCNN

The top MLIR file `tinycnn.mlir` shows the translation. ONNX `Conv` + `Relu` becomes one `top.Conv` with `do_relu = true`; there is no `top.Relu`. `MaxPool` becomes `top.MaxPool`; `Flatten` becomes `top.Reshape`; the two `Gemm` layers become `top.MatMul` (`do_relu = true` for the hidden layer, `false` for the output). A `top.Input` node records preprocessing and module metadata (`module.FLOPs = 2,290,698`).

The command-buffer listing `tensor_info` has **13 rows**: five ignored packed weight/bias rows and eight runtime tensors (seven int8, one fp32 output cast). All seven compute layers are present; there is no CPU fallback for TinyCNN.

### 2.3 Operator support, fallback, and static shapes

TPU-MLIR's coverage is not identical to ONNX Runtime's. The CV18xx guide says the series supports ONNX and Caffe, not TFLite. An unsupported operator or attribute can fail conversion or run on the CPU (fallback). Fallback is easy to miss: data moves between CPU and NPU, latency rises, and memory grows. "It compiled" does not mean "everything runs on the NPU"; inspect `tensor_info`.

A `.cvimodel` also has **static shapes**: batch and resolution are fixed at compile time, and the CV18xx FAQ says dynamic shape is unsupported; different shapes need separate cvimodels. Audit operators, fix shapes, and simplify unusual pooling or reshape patterns before compiling.

<details>
<summary>Check your understanding 1</summary>

TinyCNN's ONNX graph lists a `Relu` after each `Conv`, yet `tinycnn.mlir` has no `top.Relu`. Where did the ReLUs go, and why does this matter for the layer count?

**Answer.** Each ReLU was fused into the preceding `Conv` (or `MatMul`) as the attribute `do_relu = true`. Fusion is one of the compiler's jobs; it reduces memory traffic and command count. The seven compute layers are still represented — as fused Conv/MatMul operations — and appear in `tensor_info`.
</details>

<details>
<summary>Check your understanding 2</summary>

A colleague's model contains `AdaptiveAvgPool2d((1, 1))`, a `Softmax`, and a dynamic batch dimension. List three checks or changes before compiling for `cv181x`.

**Answer.** (1) Check the TPU-MLIR supported-operations appendix for both operators; replace unsupported ops with supported equivalents and re-export if needed. (2) Fix the batch (for example batch 1) and resolution in the ONNX export, because cvimodel does not support dynamic shapes; compile one cvimodel per fixed shape. (3) Run `model_transform.py`, inspect the log and layer list for errors or CPU fallback, and validate the converted model on a held-out set and on the board.
</details>

## 3. The TPU-MLIR CV181x pipeline and its artifacts

The pipeline has three commands on the host and one runtime step on the board:

```text
tinycnn_fp32.onnx
  └─ model_transform.py ──> tinycnn.mlir + tinycnn_in_f32.npz + tinycnn_top.npz
       └─ run_calibration.py ──> tinycnn_cali_table
            └─ model_deploy.py --quantize INT8 \
                 --calibration_table tinycnn_cali_table \
                 --processor cv181x ──> tinycnn_cv181x_int8.cvimodel
                                         + tinycnn_cv181x_int8_tensor_info.txt
  (BF16 branch) model_deploy.py --quantize BF16 --processor cv181x
                 ──> tinycnn_cv181x_bf16.cvimodel
```

The four artifacts have distinct jobs:

| Artifact | What it is | Why you read it |
|---|---|---|
| `tinycnn.mlir` | Textual FP32 compiler IR, including `top.Input` preprocessing, operators, shapes, and module metadata | Confirm preprocessing, lowered operators, and static shapes |
| `tinycnn_cali_table` | Per-operator clipping threshold and observed min/max from calibration | Understand how qscales are chosen |
| `tinycnn_cv181x_int8_tensor_info.txt` | Command-buffer layer/tensor list with shapes, qtype, and qscale | Verify layer coverage and interpret integer data flow |
| `tinycnn_cv181x_int8.cvimodel` | Binary package: INT8 weights, packed biases, command buffers, I/O metadata, platform header | The file `cviruntime` loads on the board |

Two NPZ files are supporting material: `tinycnn_in_f32.npz` is the preprocessed test input, and `tinycnn_top.npz` holds FP32 reference activations for the test image. Both are used during deployment's validation gates.

## 4. `model_transform.py`: preprocessing, shapes, and validation

### 4.1 Command anatomy

The verified transform command is:

```bash
model_transform.py --model_name tinycnn --model_def tinycnn_fp32.onnx \
  --input_shapes [[1,1,28,28]] --mean 33.3285 --scale 0.012728233 \
  --pixel_format gray --test_input test_0.png \
  --test_result tinycnn_top.npz --mlir tinycnn.mlir
```

The tool loads the ONNX file, assigns the input shape, folds constants, infers shapes, simplifies the graph, writes a `top.Input` preprocessing node, produces the MLIR, and validates the FP32 MLIR against ONNX layer by layer.

### 4.2 Mean and scale are a recipe

TPU-MLIR's image input node computes:

```text
y = (pixel − mean) × scale
```

The scale is a **multiplier**. Week 8's MNIST preprocessing is `ToTensor()` (divide by 255) followed by `Normalize((0.1307,), (0.3081,))`:

```text
(p / 255 − 0.1307) / 0.3081
= (p − 0.1307 × 255) × 1 / (255 × 0.3081)
= (p − 33.3285) × 0.012728233
```

Worked arithmetic:

- `mean = 0.1307 × 255 = 33.3285` (pixel units).
- `scale = 1 / (255 × 0.3081) = 1 / 78.5655 = 0.012728233`.
- `p = 0` → `(0 − 33.3285) × 0.012728233 = −0.4242129`.
- `p = 128` → `(128 − 33.3285) × 0.012728233 = 94.6715 × 0.012728233 = 1.2050009`.
- `p = 255` → `(255 − 33.3285) × 0.012728233 = 221.6715 × 0.012728233 = 2.8214865`.

The archived `tinycnn_in_f32.npz` matches this formula (maximum absolute difference 0.0 in float32). If you instead pass the divisor `78.5655` as `--scale`, the input becomes `(p − 33.3285) × 78.5655`: the range becomes `−2,618.47 .. 17,415.73`, and the calibration input threshold becomes `17,415.73` with qscale `137.13` instead of `2.8214865` and `0.022216`. The transform still passes its own layer check because it compares ONNX and MLIR on the *same* wrongly preprocessed input; only the input range and later accuracy reveal the mistake.

In general, `(p/255 − m) / s` maps to `mean_px = m × 255` and `scale = 1 / (255 × s)`; for example `(p/255 − 0.5) / 0.5` gives mean `127.5` and scale `0.007843137`.

### 4.3 Shapes, pixel format, and the 7/7 gate

`--input_shapes [[1,1,28,28]]` must match the ONNX input: batch 1, one channel, 28×28, NCHW. `--pixel_format gray` describes a one-channel image; camera models use `rgb` or `bgr` and require checking channel order. The preprocessing is embedded in `tinycnn.mlir`, so calibration and deployment do not repeat mean and scale.

The transform validation compares ONNX and MLIR layer by layer on the preprocessed test image: **7 compared, 7 passed (2 EQUAL, 5 CLOSE, 0 failed)**, `min_similarity = (1.0, 1.0, inf)`, `npz compare PASSED`. It checks preprocessing, shapes, and lowering on **one** image, not test accuracy.

## 5. Calibration and symmetric INT8

### 5.1 Dataset and role

Static INT8 quantization freezes activation ranges before deployment. Calibration runs representative inputs through the model, observes each activation, and chooses clipping thresholds. `run_calibration.py` takes an **image folder**, not a `.npz` tensor:

```bash
run_calibration.py tinycnn.mlir --dataset calib --input_num 100 \
  -o tinycnn_cali_table
```

The CV18xx guide recommends around 100–1,000 images. TinyCNN used 120 raw 28×28 grayscale PNGs with `--input_num 100`; the table header records `sample number: 100`. The tool applies the preprocessing stored in the MLIR (the FAQ confirms this), so the input range matches the normalized tensor. No labels are needed and the test split stays held out. Unrelated images give wrong thresholds even when the gates pass.

### 5.2 Symmetric INT8 mathematics

The CV18xx path supports BF16 and **symmetric INT8**: zero point 0. For an activation with clipping threshold `T`:

```text
qscale = T / 127
q = clamp(round(x / qscale), −128, 127)
x_hat = q × qscale
```

The threshold `T` is chosen by the calibration method. The verified table uses KL divergence with a 2048-bin histogram and auto-tuning; the header records `method ['kl']`, `histogram number 2048`, and `tune number 5`. Because KL calibration deliberately clips rare outliers, `T` can be below the observed maximum. For example, the first ReLU has threshold `4.4593589` but observed maximum `4.8708630`; the second ReLU has threshold `7.3118972` but observed maximum `8.5543261`.

TinyCNN's calibration table (796 bytes) has eight operator rows:

| Operator | Threshold | Observed min | Observed max | qscale = T/127 |
|---|---:|---:|---:|---:|
| `input` | 2.8214865 | −0.4242129 | 2.8214865 | 0.022216 |
| `features.1/Relu` | 4.4593589 | 0 | 4.8708630 | 0.035113 |
| `features.2/MaxPool` | 4.5794709 | 0 | 4.8708630 | 0.036059 |
| `features.4/Relu` | 7.3118972 | 0 | 8.5543261 | 0.057574 |
| `features.5/MaxPool` | 8.5543261 | 0 | 8.5543261 | 0.067357 |
| `flatten/Flatten` | 8.5543261 | 0 | 8.5543261 | 0.067357 |
| `classifier.1/Relu` | 21.8776302 | 0 | 21.8776302 | 0.172265 |
| `logits_Gemm` | 19.2492561 | −16.9070930 | 19.2492561 | 0.151569 |

Week 8's ONNX Runtime QDQ scales are **not** reused: ORT used affine uint8 activations with zero points, while TPU-MLIR computes its own symmetric thresholds.

<details>
<summary>Check your understanding 3</summary>

Why is the calibration table's `input` threshold 2.8214865 rather than 255? What would a threshold near 17,415 tell you?

**Answer.** Calibration runs on the preprocessed (normalized) input, whose maximum is 2.8214865 for the test distribution. A threshold near 17,415 (with qscale about 137) indicates the preprocessing multiplied by 78.5655 instead of 0.012728233: the divisor was used as the scale.
</details>

<details>
<summary>Check your understanding 4</summary>

A classmate wants to copy the Week 8 ORT static QDQ scales into the TPU-MLIR calibration table. Explain why that is not appropriate.

**Answer.** ORT's QDQ scales were computed for a different quantization scheme (affine uint8 activations with zero points) on 300 images with a different calibration method. TPU-MLIR expects per-operator symmetric thresholds in its own calibration-table format, derived from its own KL/auto-tune pass on the MLIR preprocessing. Reuse is neither supported nor meaningful; run `run_calibration.py`.
</details>

## 6. `model_deploy.py`, gates, and the compiled package

### 6.1 The deploy command

```bash
model_deploy.py --mlir tinycnn.mlir --quantize INT8 \
  --calibration_table tinycnn_cali_table --processor cv181x \
  --test_input tinycnn_in_f32.npz --test_reference tinycnn_top.npz \
  --tolerance 0.85,0.45 --model tinycnn_cv181x_int8.cvimodel
```

The tool assigns the processor (`chip=cv181x mode=INT8`), imports the calibration table (`asymmetric=False`), converts the top graph to TPU operations, groups layers, assigns addresses, and generates the cvimodel. The log confirms each stage and runs two validation gates:

- **Gate 1** compares the quantized TPU output against the FP32 top MLIR reference on the test input. For INT8 it reported cosine similarity **0.999923**, Euclidean similarity **0.982147**, and SQNR **35.12 dB**, against the user tolerance `0.85,0.45`. In `npz_tool compare`, the tolerance pair sets minimum cosine similarity and minimum Euclidean similarity; SQNR is printed but not part of the pair.
- **Gate 2** compares the packed cvimodel simulator output against the TPU MLIR output, using an internal tolerance `0.99,0.90`; it reported `EQUAL` (`1.0, 1.0`).

BF16 deployment skips the calibration table: `--quantize BF16 --processor cv181x` produced a **217,624-byte** model with gate 1 cosine `0.999997`, Euclidean `0.995985`. The gates are smoke tests on one image; they catch broken preprocessing, wrong shapes, and bad lowering, but they cannot prove held-out accuracy. Evaluate on a test set before shipping, and never "fix" a failure by relaxing tolerance without understanding it.

### 6.2 Reading the INT8 package

`tensor_info` lists the command-buffer contents. Of its 13 rows, five are ignored packed weight/bias loads; the eight runtime tensors are:

| id | Tensor | Shape | qtype | qscale |
|---:|---|---|---|---:|
| 0 | `load_0` (input) | 1,1,28,28 | int8 | 0.022216 |
| 3 | `features.1/Relu` | 1,16,28,28 | int8 | 0.036059 |
| 4 | `features.2/MaxPool` | 1,16,14,14 | int8 | 0.036059 |
| 7 | `features.4/Relu` | 1,32,14,14 | int8 | 0.067357 |
| 8 | `features.5/MaxPool` | 1,32,7,7 | int8 | 0.067357 |
| 11 | `classifier.1/Relu` | 1,64,1,1 | int8 | 0.172265 |
| 12 | `logits_Gemm` | 1,10,1,1 | int8 | 0.151569 |
| 13 | `logits_Gemm_f32` | 1,10,1,1 | fp32 | 1.000000 |

The qscales match the calibration table divided by 127. The first conv+ReLU+MaxPool group uses `0.036059 = 4.5794709 / 127` (the MaxPool threshold), and the second uses `0.067357 = 8.5543261 / 127`; fusion means the group's output scale follows the pool, not the ReLU's own threshold. The classifier uses `21.8776302 / 127 = 0.172265`, and the int8 logits use `19.2492561 / 127 = 0.151569`. The final `tpu.Cast` converts the logits to FP32 (`logits_Gemm_f32`), so downstream code receives ten float32 values. Seven int8 runtime tensors plus one fp32 output, with all seven compute layers present, is the coverage evidence you want from `tensor_info`.

### 6.3 Size accounting

| Artifact | Bytes | Relation |
|---|---:|---|
| ONNX FP32 (`tinycnn_fp32.onnx`) | 425,503 | input |
| ONNX dynamic INT8 (Week 8) | 113,843 | ORT CPU baseline |
| ONNX static INT8 QDQ (Week 8) | 116,881 | ORT CPU baseline |
| INT8 cvimodel | 111,984 | **3.80× smaller** than FP32 ONNX; 4,897 B smaller than ORT static QDQ |
| BF16 cvimodel | 217,624 | **1.94× larger than INT8**; 1.96× smaller than FP32 ONNX |
| raw INT8 weights | 105,866 | +6,118 B overhead in the cvimodel (scales, biases, cmdbuf, metadata) |

Ratios: `425,503 / 111,984 = 3.7997`, `217,624 / 111,984 = 1.9433`, `425,503 / 217,624 = 1.9552`. Note the direction: 1.96 is FP32 ONNX over BF16, not BF16 over INT8. File size is not runtime memory; activations, runtime, and Linux also share 256 MiB.

BF16 is an accuracy fallback: on 2,000 images both INT8 and BF16 score 97.75% vs 97.80% for FP32, but BF16 costs 1.94× the bytes and the 1 TOPS rating is for INT8. Validate any BF16 use on the board.

## 7. Toolchain setup, failure modes, and the runtime preview

### 7.1 Docker and virtual environment

TPU-MLIR is distributed for a specific Linux/Python environment and is easiest to run inside the official image **`sophgo/tpuc_dev:v3.4`** (Python 3.10). Inside the container, create a virtual environment and install:

```bash
python3 -m venv tpu_env
source tpu_env/bin/activate
pip install --upgrade pip
pip install tpu_mlir[onnx]==1.28.1 psutil
pip install torch --index-url https://download.pytorch.org/whl/cpu
```

The verified environment reports `TPU-MLIR v1.28.1-20260429` with ONNX 1.14.1, ONNX Runtime 1.16.3, onnxsim 0.4.17, NumPy 1.24.3, psutil 7.2.2, and CPU torch. The host lab is separate: Python 3.12, ONNX 1.17.0, ONNX Runtime 1.20.1, NumPy 1.26.4.

Three traps:

1. **`tpu_mlir[all]` is unnecessary.** It pulls `paddlepaddle==2.5.0` and `paddle2onnx==1.0.8`; use the `onnx` extra.
2. **Activate the venv.** The venv puts `model_transform.py`, `run_calibration.py`, and `model_deploy.py` on `PATH` and supplies the right Python for helper subprocesses (`tpuc-opt`, `model_tool`, `npz_tool.py`). Without activation you see `model_transform.py: command not found`; invoking a tool with the wrong Python fails at `npz_tool.py compare` with `ModuleNotFoundError: No module named 'tpu_mlir.python'`. Run `source ../tpu_env/bin/activate`.
3. **Container DNS.** If `pip` cannot resolve hosts, run Docker with `--network host` (Linux).

### 7.2 Failure modes and their evidence

| Symptom / evidence | Cause | Fix |
|---|---|---|
| Calibration input threshold **17,415.73**, qscale **137.13** | `--scale 78.5655` (divisor) used as multiplier | Use `--scale 0.012728233`; regenerate MLIR and calibration |
| Build succeeds, **111,720 B**, header platform `cv183x` | Wrong `--processor`; compilation succeeds for a valid but wrong chip | Use `--processor cv181x`; inspect the header platform |
| Gates pass, but 2,000-image accuracy is **97.35%** vs 97.75% | Calibration on unrelated distribution (100 random-noise images); thresholds clipped differently (logits 9.014 vs 19.249) | Re-calibrate on representative images; verify preprocessing |
| `AssertionError: assert file.endswith('.npy')` | Uppercase `.JPG` `--test_input` not in extension whitelist | Rename to lowercase `.jpg`/`.png` or pass `.npz` (the calibration folder loader is case-insensitive) |
| Transform error or unexpected CPU layer | Unsupported operator or dynamic shape | Replace/simplify op; fix static shapes; inspect layer list |

For a genuine accuracy drop, try representative calibration data, verify preprocessing, then BF16 or QAT/mixed precision; do not lower tolerance to force a pass.

### 7.3 `cviruntime` preview

Week 10 uses the C API declared in `cviruntime.h`:

```c
CVI_MODEL_HANDLE model;
CVI_RC rc = CVI_NN_RegisterModel("tinycnn_cv181x_int8.cvimodel", &model);

CVI_TENSOR *inputs, *outputs;
int32_t in_num, out_num;
CVI_NN_GetInputOutputTensors(model, &inputs, &in_num, &outputs, &out_num);

/* copy the normalized float32 tensor (1,1,28,28) into inputs[0].sys_mem */
CVI_NN_Forward(model, inputs, in_num, outputs, out_num);
/* read outputs[0] logits (10 fp32 values) */
CVI_NN_CleanupModel(model);
```

`CVI_TENSOR` carries `sys_mem`, shape, format, `qscale`, `zero_point`, and `pixel_format`. Feed the normalized tensor and confirm parity with the simulator on `test_0.png` (argmax 7; INT8 max logit difference 0.203 vs FP32). TPU-MLIR also supports fused preprocessing for camera pipelines, but this build does not use it. No board steps run in Week 9.

<details>
<summary>Check your understanding 5</summary>

The INT8 cvimodel is 111,984 bytes and its gates pass. A classmate says, "So we know it will run at 1 TOPS and stay at 97.75% accuracy on the board." Identify two errors in that claim.

**Answer.** First, 1 TOPS is a peak rating, not a measured latency; Week 9 measured no NPU runtime, and file size says nothing about speed. Second, 97.75% is a host-side simulator result on 2,000 test images; board accuracy and preprocessing parity must be measured in Week 10.
</details>

<details>
<summary>Check your understanding 6</summary>

Why is the final runtime tensor `logits_Gemm_f32` fp32 with qscale 1.0 when all earlier tensors are int8?

**Answer.** The compiled graph computes the logits in int8 at qscale 0.151569, then a `tpu.Cast` converts them to FP32 for the model output. The output is a dequantized float tensor, so qscale is 1.0 and callers receive ten float32 logits.
</details>

## 8. Common misconceptions

- **"INT8 is always faster."** Integer arithmetic is faster only where the hardware accelerates it. Week 8's dynamic INT8 was slower than FP32 on a desktop CPU; the SG2002 NPU is an INT8 engine, but Week 9 has no NPU timing.
- **"Passing the tolerance gate proves accuracy."** The gates compare one test input with similarity thresholds. Calibration on the wrong distribution can pass both gates and still lose accuracy (97.35% vs 97.75% in the noise-calibration experiment).
- **"The ONNX file is the NPU model."** The compiler lowers, fuses, quantizes, and schedules the graph into a different binary, the `.cvimodel`.
- **"BF16 is 1.96× larger than INT8."** The correct ratios are BF16/INT8 = 1.94 and FP32/BF16 = 1.96. State which two files you are dividing.
- **"Calibration needs labels from the test set."** Calibration needs an unlabelled, representative image folder. Using the test split weakens evaluation and is poor practice.

## 9. Summary, homework, and preview

Today we connected graphs to NPU programs: TPU-MLIR lowers and fuses operators, embeds preprocessing, calibrates symmetric INT8 thresholds, compiles for `cv181x`, and validates with similarity gates. We learned to read the artifacts, convert a normalization recipe into `mean_px = mean × 255` and `scale = 1 / (255 × std)`, and diagnose failures from evidence.

**Verified in Session 1 / Session 2 (host):** 7/7 layer checks; 100-image calibration; INT8 cvimodel 111,984 B; BF16 217,624 B; gates passed; simulator accuracy on 2,000 images 97.80% FP32 / 97.75% INT8 / 97.75% BF16. **Not verified:** on-board latency, FPS, memory, camera preprocessing, and stability — all Week 10.

**Homework.** Complete Exercise 1 (ONNX audit and preprocessing arithmetic), read this lesson and the Session 2 lesson, and bring your Week 8 ONNX model and calibration images to the lab. If you can, pull the Docker image and create the TPU-MLIR venv before Session 2.

**Preview of Session 2.** In the lab we compile TinyCNN end to end, inspect every artifact, evaluate 2,000 test images, diagnose the failure experiments above, plan the Week 10 board validation, and brief the 20-point assignment. Exit ticket: name one thing the tolerance gate does not prove.
