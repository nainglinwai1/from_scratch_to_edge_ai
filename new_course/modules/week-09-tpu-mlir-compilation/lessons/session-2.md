# Week 9 · Session 2 — Lab: compile TinyCNN and validate

| Field | Value |
|---|---|
| **Module** | Week 9 — Compiling for the SG2002 NPU with TPU-MLIR (From Scratch to Edge AI) |
| **Session** | 2 of 2 |
| **Duration** | 105 minutes (fits a 90–120 minute slot) |
| **Audience** | University students and hobbyists who completed Session 1 |
| **Prerequisites** | Session 1; the Week 8 `tinycnn_fp32.onnx` and calibration images; a laptop with Python 3.12 for the host notebook; Docker with `sophgo/tpuc_dev:v3.4` and a TPU-MLIR venv are optional (the lab also validates the archived verified run). |
| **Materials** | `demos/week09_demo_1_onnx_to_mlir_artifacts.ipynb`; `demos/week09_demo_2_tpu_mlir_lab.ipynb`; `demos/week09_support.py`; `demos/artifacts/tpu_mlir/`; `demos/artifacts/tpu_mlir/tpu_mlir_results.json`; Session 2 slides. |
| **Learning objectives addressed** | LO5 (reinforced), LO6, LO7, LO8 (primary) |

> **Week 9 takeaway:** A `.cvimodel` comes from a pipeline — lower the graph, calibrate on representative images, compile for the target, and validate. Compiler and simulator results are not on-board measurements.

## Session plan

| Time | Section | Content |
|---|---|---|
| 0:00–0:08 | 1. Welcome, jobs, and reference results | Lab goals; the four commands; verified reference table; simulator vs board. |
| 0:08–0:25 | 2. Part A — inputs, `model_transform`, calibration | Input inventory; run transform; inspect MLIR; preprocessing checkpoint; run calibration and read the table. |
| 0:25–0:48 | 3. Part B — deploy, package, and artifacts | INT8 deploy gates; `tensor_info`; BF16; gates explanation; checkpoints; inventory. |
| 0:48–0:58 | Break | — |
| 0:58–1:15 | 4. Simulator evaluation and interpretation | 2,000-image procedure; results; one-image differences; preprocessing ablation; what the numbers prove. |
| 1:15–1:39 | 5. Failure clinic, Week 10 plan, assignment, exercises | Verified failure experiments; on-board validation plan; 20-point assignment; exercise clinic. |
| 1:39–1:45 | 6. Wrap-up and exit ticket | Summary; exit ticket; Week 10 preview. |

## 1. Welcome, lab goals, and reference results

Session 1 explained the compiler; today we run it and read its evidence. The lab has four parts:

1. Run the four commands on TinyCNN — or, if Docker is unavailable, validate the archived verified run shipped with the module.
2. Inspect `.mlir`, the calibration table, `tensor_info`, and both `.cvimodel` files.
3. Evaluate on the first 2,000 MNIST test images and interpret accuracy differences.
4. Diagnose common failures and plan the Week 10 on-board validation.

Success is not "a file appeared". You should be able to explain what each artifact contains, why every qscale has its value, what the tolerance gates check, and why the accuracy numbers are simulator results rather than board measurements.

### 1.1 The four commands

```bash
model_transform.py --model_name tinycnn --model_def tinycnn_fp32.onnx \
  --input_shapes [[1,1,28,28]] --mean 33.3285 --scale 0.012728233 \
  --pixel_format gray --test_input test_0.png --test_result tinycnn_top.npz \
  --mlir tinycnn.mlir

run_calibration.py tinycnn.mlir --dataset calib --input_num 100 -o tinycnn_cali_table

model_deploy.py --mlir tinycnn.mlir --quantize INT8 \
  --calibration_table tinycnn_cali_table --processor cv181x \
  --test_input tinycnn_in_f32.npz --test_reference tinycnn_top.npz \
  --tolerance 0.85,0.45 --model tinycnn_cv181x_int8.cvimodel

model_deploy.py --mlir tinycnn.mlir --quantize BF16 --processor cv181x \
  --test_input tinycnn_in_f32.npz --test_reference tinycnn_top.npz \
  --tolerance 0.85,0.45 --model tinycnn_cv181x_bf16.cvimodel
```

The tools run inside `sophgo/tpuc_dev:v3.4` with a TPU-MLIR v1.28.1-20260429 virtual environment. Demo 2 re-runs the commands when `W09_TPU_ENV` points to the venv and Docker is available; otherwise it verifies the archive.

### 1.2 The verified reference results

| Item | Verified result |
|---|---|
| Model | TinyCNN, 105,866 parameters, input `(1, 1, 28, 28)` gray, output `(1, 10)` |
| ONNX | `tinycnn_fp32.onnx`, 425,503 B, opset 17, 10 nodes, 5 operator types |
| Transform | 7/7 layers PASSED (2 EQUAL, 5 CLOSE); NPZ compare PASSED |
| Calibration | 120 raw PNGs, 100 sampled; 796 B table; 8 ops; KL/2048 bins/tune 5 |
| INT8 cvimodel | 111,984 B; platform `cv181x`; gates cosine 0.999923, Euclidean 0.982147 |
| BF16 cvimodel | 217,624 B; platform `cv181x`; gates cosine 0.999997, Euclidean 0.995985 |
| 2,000-image simulator accuracy | FP32 97.80% (1,956); INT8 97.75% (1,955); BF16 97.75% (1,955) |
| Preprocessing ablation, first 200 | normalized 99.5% (199/200) vs raw 94.5% (189/200) |

Everything in the accuracy row is a host-side TPU simulator result. No LicheeRV Nano board is used in Week 9.

## 2. Part A — inputs and `model_transform`

### 2.1 Inputs

The module ships the inputs in `demos/artifacts/tpu_mlir/`:

- `tinycnn_fp32.onnx` (425,503 B): the Week 8 export, opset 17, input `input` `(1, 1, 28, 28)`, output `logits` `(1, 10)`, 10 nodes and 5 operator types.
- `calib/` (120 files): raw 28×28 grayscale PNGs with pixels 0..255, taken from the MNIST training split.
- `test_0.png`: MNIST test index 0, a 28×28 grayscale image of the digit 7.
- `tinycnn_in_f32.npz` and `tinycnn_top.npz`: the preprocessed test input and FP32 reference activations produced by the transform step.

The host preprocessing contract is `(p/255 − 0.1307) / 0.3081`, equivalent to `(p − 33.3285) × 0.012728233` on raw pixels.

### 2.2 Running the transform

Run or read the command in §1.1. Expected output is **7 compared, 7 passed, 2 equal, 5 close, 0 failed**, `min_similarity = (1.0, 1.0, inf)`, and `npz compare PASSED`. The outputs are `tinycnn.mlir` (4,160 B), `tinycnn_in_f32.npz` (3,400 B), and `tinycnn_top.npz` (106,182 B).

Inspect `tinycnn.mlir`. The `top.Input` node stores `mean = [33.328498840332031]`, `scale = [0.012728232890367508]`, `pixel_format = "gray"`, and `channel_format = "nchw"`. The graph is reduced to `top.Conv` (with `do_relu = true`), `top.MaxPool`, `top.Reshape`, and `top.MatMul`; the module records `module.FLOPs = 2,290,698`.

### 2.3 Preprocessing checkpoint

Load `test_0.png` and compute `(p − 33.3285) × 0.012728233` with float32 arithmetic. It reproduces the archived `tinycnn_in_f32.npz` exactly (maximum absolute difference 0.0; a float64 calculation differs by about `2.4 × 10⁻⁷` from rounding). The range is `−0.4242129 .. 2.8214865`, identical to the `input` row in the calibration table. Check the endpoints: `p = 0 → −0.4242129`, `p = 128 → +1.2050009`, `p = 255 → +2.8214865`. If you pass `--scale 78.5655` (the divisor) instead, the range becomes `−2,618.47 .. 17,415.73`, and the calibration threshold later becomes `17,415.73` with qscale `137.13`.

## 3. Part B — calibration, deploy, and artifacts

### 3.1 Calibration

`run_calibration.py` reads the MLIR and the image folder. The verified log reports `input_num = 100, ref = 100`, `real input_num = 100`, and an auto-tune run. The output table has header `method ['kl']`, `histogram number 2048`, `sample number 100`, `tune number 5`, and eight calibrated operators.

TinyCNN's table:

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

Thresholds below the observed maximum for ReLU1, MaxPool1, and ReLU2 are KL/auto-tune outlier clipping. Symmetric signed INT8 has zero point 0, so `qscale = threshold / 127`.

### 3.2 INT8 deployment and gates

The INT8 deploy log shows `processor-assign chip=cv181x mode=INT8`, `import-calibration-table file=tinycnn_cali_table asymmetric=False`, conversion to TPU ops, layer grouping, address assignment, and codegen. Two gates run:

1. Quantized TPU output vs FP32 top reference: cosine **0.999923**, Euclidean **0.982147**, SQNR **35.12 dB**, tolerance `0.85,0.45` → PASSED.
2. Packed cvimodel simulator vs TPU output: `EQUAL` (`cosine 1.0, Euclidean 1.0`), tolerance `0.99,0.90` → PASSED.

Gate 1 uses one test input (`tinycnn_in_f32.npz`) and two similarity thresholds; SQNR is printed but not part of the tolerance pair. A passing gate catches preprocessing, shape, and lowering mistakes, but not calibration-domain mistakes or test-set accuracy loss.

### 3.3 `tensor_info`: layers, qscales, and output cast

`tinycnn_cv181x_int8_tensor_info.txt` has 13 rows: 8 runtime tensors and 5 ignored packed weight/bias rows. The runtime rows are:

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

The qscales are the calibration thresholds divided by 127. The first group's 0.036059 equals `4.5794709 / 127`, the features.2 MaxPool threshold, and the second group's 0.067357 equals `8.5543261 / 127`, the features.5 MaxPool threshold. Because Conv + ReLU + MaxPool are fused into one group, the group output uses the MaxPool threshold, not the ReLU's own threshold (0.035113 or 0.057574). The classifier uses `21.8776302 / 127 = 0.172265`; the int8 logits use `19.2492561 / 127 = 0.151569` and are cast to FP32 in `logits_Gemm_f32`. All seven compute layers appear; the only fp32 runtime tensor is the final cast.

### 3.4 BF16 comparison and inventory

The BF16 deploy has no calibration table. It produces `tinycnn_cv181x_bf16.cvimodel` at **217,624 B**, with gate 1 cosine 0.999997 and Euclidean 0.995985. Its `tensor_info` (regenerated in the independent rebuild) shows `bf16` runtime tensors with qscale 1.0 and an fp32 output. Sizes for the inventory check: ONNX 425,503 B; MLIR 4,160 B; in_f32 3,400 B; top 106,182 B; calibration table 796 B; INT8 cvimodel 111,984 B; BF16 cvimodel 217,624 B; INT8 tensor info 1,164 B; `calib/` 120 PNGs.

<details>
<summary>Check your understanding 1</summary>

The INT8 cvimodel's first feature tensor has qscale 0.036059. Which calibration row explains it, and why not 0.035113?

**Answer.** The features.2 MaxPool row: `4.5794709 / 127 = 0.036059`. The compiler fused Conv + ReLU + MaxPool; the group output scale follows the MaxPool calibration threshold, not the ReLU row `4.4593589 / 127 = 0.035113`.
</details>

<details>
<summary>Check your understanding 2</summary>

A classmate's rebuild reports a 111,720-byte cvimodel. Should they celebrate? What should they check?

**Answer.** No. A different size is a warning. In our failure experiment, `--processor cv183x` produced a 111,720-byte model whose header platform was `cv183x`; the build gates passed for that chip, but the SG2002 needs `cv181x`. Check the log's `chip=` line, the header platform, and the file size against the 111,984-byte verified `cv181x` artifact.
</details>

## 4. Simulator evaluation and interpretation

### 4.1 Procedure

The verified evaluation used MNIST test indices 0–1999 (2,000 images), preprocessed with `ToTensor()` + `Normalize((0.1307,), (0.3081,))`, at batch 1. Inside the TPU-MLIR container, each image was passed to `tpu_mlir.python.tools.model_runner.model_inference({"input": x}, cvimodel)`; the last output tensor (`logits_Gemm_f32`) was reduced with `argmax`. FP32 PyTorch TinyCNN (and ONNX Runtime, which agreed on every prediction) gave the reference on the same images. The archived `tpu_mlir_results.json` records counts, accuracies, extra-error indices, single-image logits, and the ablation; `demos/eval_simulator_2000.py` is a standalone copy of the loop.

### 4.2 Results

| Model | Correct | Accuracy | Delta vs FP32 |
|---|---:|---:|---:|
| FP32 PyTorch (same 2,000 images) | 1,956 / 2,000 | **97.80%** | — |
| INT8 cvimodel (simulator) | 1,955 / 2,000 | **97.75%** | **−0.05 pp** |
| BF16 cvimodel (simulator) | 1,955 / 2,000 | **97.75%** | **−0.05 pp** |

INT8 differs from FP32 on one prediction: index **950** is an extra error. BF16's extra error is index **1364**. INT8 and BF16 differ from each other on two predictions, yet their totals are equal. On the single image `test_0.png` (label 7), all three predict class 7; the maximum absolute logit difference against FP32 is **0.203** for INT8 and **0.056** for BF16, and the class-7 logit moves from 12.6185 (FP32) to 12.4375 (INT8) and 12.5625 (BF16).

Do not compare 97.80% with Week 8's 98.49%. Week 8 evaluated all 10,000 test images; Week 9 evaluates the first 2,000, which happen to be harder for TinyCNN. The valid comparison is within the same 2,000 images: 97.80% → 97.75%.

### 4.3 Preprocessing ablation

On the first 200 images, the INT8 cvimodel scores **199/200 = 99.5%** with normalized inputs and **189/200 = 94.5%** with raw 0..255 pixels — a **5.0 pp** drop (10 images). The calibration table's `input` range proves the normalized contract. On the board, either normalize in the host program or rebuild with TPU-MLIR's fused-preprocessing options and revalidate.

### 4.4 Size and accuracy summary

| Artifact | Bytes | Size vs FP32 ONNX | Notes |
|---|---:|---:|---|
| ONNX FP32 | 425,503 | 1.00× | input |
| ORT dynamic INT8 | 113,843 | 3.74× smaller | Week 8 CPU baseline |
| ORT static INT8 QDQ | 116,881 | 3.64× smaller | Week 8 CPU baseline |
| INT8 cvimodel | 111,984 | **3.80× smaller** | 4,897 B smaller than ORT static QDQ |
| BF16 cvimodel | 217,624 | 1.96× smaller | **1.94× larger than INT8** |
| raw INT8 weights | 105,866 | 4.02× smaller | cvimodel adds 6,118 B overhead |

The verified claims are compiler outputs, artifact sizes, gates, and simulator accuracy. On-board latency, FPS, memory, camera preprocessing, and long-run stability are not verified in Week 9.

<details>
<summary>Check your understanding 3</summary>

Why is 97.80% lower than Week 8's 98.49%? What comparison is fair?

**Answer.** The test subsets differ: Week 9 uses the first 2,000 MNIST test images, Week 8 uses all 10,000. The first 2,000 are harder for TinyCNN, so FP32 scores 97.80% there. The fair comparison is on the same 2,000 images: FP32 97.80% vs INT8 97.75% vs BF16 97.75%.
</details>

<details>
<summary>Check your understanding 4</summary>

You feed raw 0..255 pixels to the cvimodel and accuracy drops to 94.5% on the first 200 images. The model_transform step recorded mean and scale. Why didn't that preprocessing happen automatically when you called the cvimodel?

**Answer.** The `top.Input` preprocessing is part of the compiled model's declared input transform, but the direct simulator path (`model_runner.model_inference`) passes the input tensor straight to the compiled graph, whose input quantization is calibrated for the normalized range (`−0.424 .. 2.821`). The verified contract is to feed the normalized float32 tensor; raw pixels are out of range and saturate. Raw-fused preprocessing requires a build with the fused-preprocess options and a new validation.
</details>

## 5. Failure clinic, Week 10 plan, assignment, and exercises

### 5.1 Verified failure experiments

The module's `demos/artifacts/tpu_mlir/diagnostics/` folder contains evidence for four failure modes (secondary experiments, separate from the canonical run):

1. **Wrong scale multiplier.** Passing `--scale 78.5655` produced a `tinycnn_in_f32.npz` range of `−2,618.47 .. 17,415.73`; calibration gave an input threshold of `17,415.73` and qscale `137.13`. Fix: `0.012728233`. Check the input range in the calibration table.
2. **Wrong processor.** `--processor cv183x` compiled successfully (gates passed) to a `111,720 B` cvimodel whose header platform is `cv183x`. Fix: `cv181x` for the SG2002; check the header and the log's `chip=` field.
3. **Unrelated calibration data.** Calibrating on 100 uniform random-noise images (seed 42) produced a `111,984 B` cvimodel that passed the build gates, but 2,000-image accuracy fell to **97.35%** (1,947/2,000): −0.40 pp vs the correct calibration (97.75%) and −0.45 pp vs FP32 (97.80%). Thresholds also shifted (logits 9.014 vs 19.249; classifier 12.831 vs 21.878). Fix: representative calibration images; held-out evaluation.
4. **Uppercase `.JPG`.** `model_transform.py --test_input test_0.JPG` raises `AssertionError` at `assert file.endswith('.npy')` because `.JPG` is not in the test-input suffix whitelist. Fix: lowercase `.jpg`/`.png` or pass a preprocessed `.npz`. The calibration folder loader lowercases extensions and accepted a `.JPG` folder in our test, but consistent lowercase naming is safest.

Other failure classes: unsupported pooling/ops or dynamic shapes (transform error or CPU fallback; check supported ops, fix shapes, inspect the layer list); environment errors (`model_transform.py: command not found` or an `npz_tool.py` import failure → activate the venv; `pip` DNS failure → `--network host`; `[all]` extra → use `[onnx]`).

### 5.2 Week 10 on-board validation plan

Week 10 will copy `tinycnn_cv181x_int8.cvimodel` to the LicheeRV Nano and use `cviruntime` from `cviruntime.h`:

```c
CVI_MODEL_HANDLE model;
CVI_NN_RegisterModel("tinycnn_cv181x_int8.cvimodel", &model);
CVI_TENSOR *inputs, *outputs;
int32_t in_num, out_num;
CVI_NN_GetInputOutputTensors(model, &inputs, &in_num, &outputs, &out_num);
/* fill inputs[0].sys_mem with the normalized float32 tensor */
CVI_NN_Forward(model, inputs, in_num, outputs, out_num);
/* read outputs[0]: 10 fp32 logits */
CVI_NN_CleanupModel(model);
```

Checklist: (1) register and query tensors; (2) fill the input with the same normalized tensor; (3) compare `test_0.png` logits/argmax with the simulator (argmax 7; simulator INT8 max diff vs FP32 0.203); (4) measure latency and FPS with warm-up, repeated runs, median and p95; (5) record memory and run a soak; (6) verify camera preprocessing parity. Report board measurements separately from Week 9 compiler/simulator numbers.

### 5.3 Assignment briefing

The 20-point assignment asks you to compile and validate an INT8 cvimodel package with TinyCNN or your approved Week 8 package. Submit: the FP32 ONNX model, a calibration image folder, the four commands with logs, the `.mlir`, calibration table, `.cvimodel`, `tensor_info`, a 2,000-image simulator accuracy comparison against FP32, an artifact interpretation, a failure-mode analysis, and a 400–600 word report with the required **"Tools used"** disclosure and self-check. The rubric totals 20 points across six criteria: package completeness and reproducibility (4), model_transform and validation (4), calibration design (3), deploy and artifact interpretation (4), simulator evaluation and honest reporting (3), and failure analysis and report (2).

## 6. Common misconceptions

- **"Simulator accuracy is board accuracy."** The 97.75% INT8 result is a host-side TPU-MLIR simulator measurement on 2,000 images. On-board accuracy, latency, FPS, and memory are measured in Week 10 with `cviruntime`.
- **"97.80% is a regression from Week 8's 98.49%."** The subsets differ: Week 9 uses the first 2,000 MNIST test images, Week 8 uses all 10,000. Compare within the same 2,000 images (97.80% FP32 vs 97.75% INT8).
- **"Passing the deploy gates proves accuracy."** The gates compare one test input with similarity thresholds. Calibration on random noise passed both gates yet scored 97.35% on 2,000 images instead of 97.75%.
- **"The cvimodel preprocesses raw pixels automatically in the simulator."** The verified contract feeds the normalized float32 tensor. Raw 0..255 pixels dropped accuracy from 99.5% to 94.5% on the first 200 images.
- **"BF16 is a free accuracy upgrade and INT8 is always faster."** BF16 is 1.94× larger than INT8 and the SG2002's 1 TOPS rating is for INT8; Week 9 measured no on-board speed at all.

## 7. Wrap-up and exit ticket

This lab produced the full Week 9 evidence chain: 7/7 layer checks, a 100-image calibration table, INT8 and BF16 cvimodels compiled for `cv181x`, interpreted qscales and layer coverage, a 2,000-image simulator comparison (97.80% FP32, 97.75% INT8, 97.75% BF16), and a preprocessing ablation (99.5% vs 94.5%). Equally important is what it did not do: measure on-board latency, FPS, memory, or camera behavior.

**Exit ticket.** Name two pieces of evidence that the INT8 cvimodel is ready for Week 10, and one thing Week 9 did not measure. Examples of evidence: 7/7 transform layers, both deploy gates, a 111,984-byte `cv181x` cvimodel, 97.75% on 2,000 images, normalized-input parity. Not measured: on-board latency/FPS/memory, camera preprocessing, stability.

**Homework.** Complete the 20-point assignment (compile and validate an INT8 cvimodel package) and Exercises 2–3 if not finished in class. **Next week.** Week 10 brings up the LicheeRV Nano, sets up `cviruntime`, runs this cvimodel on the SG2002 NPU, and measures latency, FPS, and memory. Bring the cvimodel, the normalized-input contract, and the Week 10 checklist.
