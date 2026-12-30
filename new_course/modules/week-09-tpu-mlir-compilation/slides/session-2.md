---
marp: true
theme: week08
paginate: true
size: 16:9
footer: From Scratch to Edge AI · Week 9 · Session 2
---

<!-- _class: lead -->

# Lab: compile TinyCNN and validate

## Week 9 · Session 2 — Compiling for the SG2002 NPU with TPU-MLIR

105 minutes · TPU-MLIR lab · Docker optional · No board needed

> **Week 9 takeaway:** A `.cvimodel` comes from a pipeline — lower the graph, calibrate on representative images, compile for the target, and validate. Compiler and simulator results are not on-board measurements.

<!--
Speaker notes (0:00–0:01:30). Welcome to the Week 9 lab. Today we compile the Week 8 TinyCNN end to end: model_transform, calibration, INT8 and BF16 deploys, artifact interpretation, and a 2,000-image simulator evaluation. Everything is on a host; no LicheeRV Nano is required. Keep your notebook open and predict each output before it appears.
-->

---

## Today's lab: commands, artifacts, success criteria

![TPU-MLIR CV181x pipeline: commands, artifacts, and gates](figures/tpu-mlir-pipeline.svg)

- Run the four commands (or validate the archived verified run).
- Inspect `.mlir`, calibration table, `tensor_info`, and both `.cvimodel` files.
- Evaluate on 2,000 MNIST test images and diagnose common failures.
- Plan Week 10 on-board validation; do **not** claim on-board latency today.

<!--
Speaker notes (0:01:30–0:04:00). Point at the pipeline. Our lab covers the three boxes on the host: transform, calibration, deploy; we inspect the artifacts and then read the simulator evaluation. Success means the four commands succeed, the artifacts are interpreted with numbers, and the difference between compiler/simulator evidence and board evidence is explicit. We are not measuring latency today.
-->

---

## The verified reference run at a glance

| Item | Verified value |
|---|---|
| Model / input | TinyCNN, 105,866 parameters, `(1, 1, 28, 28)` gray, 10 logits |
| ONNX FP32 | `tinycnn_fp32.onnx`, 425,503 B, opset 17, 10 nodes |
| Preprocessing | `mean 33.3285`, `scale 0.012728233`, `pixel_format gray` |
| Calibration | 100 of 120 raw 28×28 PNGs → 796 B table, 8 ops, KL/2048 bins |
| Model transform | 7/7 layers PASSED (2 EQUAL, 5 CLOSE), NPZ compare PASSED |
| INT8 cvimodel | `cv181x`, gates PASSED, **111,984 B** |
| BF16 cvimodel | `cv181x`, gates PASSED, **217,624 B** |
| 2,000-image simulator accuracy | FP32 **97.80%**, INT8 **97.75%**, BF16 **97.75%** |
| Preprocessing ablation, first 200 | normalized **99.5%** vs raw **94.5%** |

<p class="note">TPU-MLIR v1.28.1-20260429 in sophgo/tpuc_dev:v3.4. All accuracy values are host-side simulator results, not on-board measurements.</p>

<!--
Speaker notes (0:04:00–0:08:00). This table is the target outcome. Do not read every cell; highlight the chain: 425,503 bytes ONNX, 100-image calibration, 111,984-byte INT8 cvimodel, 97.80% FP32 vs 97.75% INT8 on the same 2,000 images, and the preprocessing drop from 99.5% to 94.5%. Remind students the 2,000-image subset is not the Week 8 10,000-image test set. Everything is simulator output.
-->

---

## Lab setup: two ways to run

- **Docker rebuild (preferred):** `sophgo/tpuc_dev:v3.4`, TPU-MLIR venv mounted at `/workspace/tpu_env`, work folder at `/workspace/work`; run the four commands.
- **Archived validation:** no Docker; inspect the shipped verified artifacts and logs. Both paths execute top to bottom.
- Inputs in `demos/artifacts/tpu_mlir/`: `tinycnn_fp32.onnx`, `calib/` (120 PNGs), `test_0.png`, `tinycnn_in_f32.npz`, `tinycnn_top.npz`.

```bash
docker run --rm --network host \
  -v "$W09_TPU_ENV":/workspace/tpu_env:ro \
  -v "<workdir>":/workspace/work \
  -w /workspace/work sophgo/tpuc_dev:v3.4 \
  bash -lc 'source ../tpu_env/bin/activate && <command>'
```

<!--
Speaker notes (0:08:00–0:11:00). Explain the two modes. In the course environment Demo 2 re-runs the four commands in Docker; without Docker it verifies the archive. The container mounts the TPU-MLIR venv at /workspace/tpu_env and a temporary folder at /workspace/work, then activates the venv. Point out the input files: ONNX model, 120 calibration PNGs, test image, preprocessed tensor, and FP32 reference activations. They are all in the module, so nothing is downloaded.
-->

---

## Step 1 — `model_transform.py`

```bash
model_transform.py --model_name tinycnn \
  --model_def tinycnn_fp32.onnx \
  --input_shapes [[1,1,28,28]] \
  --mean 33.3285 --scale 0.012728233 \
  --pixel_format gray \
  --test_input test_0.png \
  --test_result tinycnn_top.npz \
  --mlir tinycnn.mlir
```

Expected output: **7 compared, 7 passed** (2 EQUAL, 5 CLOSE, 0 failed); `min_similarity = (1.0, 1.0, inf)`; `npz compare PASSED`.

Artifacts: `tinycnn.mlir` 4,160 B; `tinycnn_in_f32.npz` 3,400 B; `tinycnn_top.npz` 106,182 B.

<!--
Speaker notes (0:11:00–0:15:00). Run or read the command. Emphasise the preprocessing values are the multiplier form, not the divisor. The tool writes the top MLIR, the preprocessed test input, and reference activations, then compares the MLIR layer by layer with ONNX. The verified output is 7 compared, 7 passed, 2 equal, 5 close, with NPZ compare passed. File sizes are included so students can check their artifacts match.
-->

---

## Step 1 checkpoint — verify preprocessing

![Histogram of raw and normalized test image](../demos/artifacts/figures/preprocessing_histogram.png)

- `test_0.png` is 28×28, 0..255; `tinycnn_in_f32.npz` range **−0.4242129 .. 2.8214865**.
- Formula `(p − 33.3285) × 0.012728233` matches the archived tensor (max abs diff 0.0 in float32).
- Where do the constants come from? `33.3285 = 0.1307 × 255`; `0.012728233 = 1 / (255 × 0.3081)`.

<!--
Speaker notes (0:15:00–0:18:00). Have students run the check in Demo 1 or the notebook. The histogram shows how pixel values 0..255 map to the normalized range. The archived tensor and the formula agree exactly in float32. Ask the class where 33.3285 and 0.012728233 come from; reveal the conversion from mean 0.1307, std 0.3081. This is the single most important arithmetic check before calibration.
-->

---

## Step 2 — `run_calibration.py`

![First twelve calibration images](../demos/artifacts/figures/calib_grid.png)

```bash
run_calibration.py tinycnn.mlir --dataset calib \
  --input_num 100 -o tinycnn_cali_table
```

- 120 raw 28×28 PNGs; `--input_num 100` samples **100** (`sample number: 100`).
- Preprocessing is read from `tinycnn.mlir`; the table's `input` row matches the normalized range.
- Table header: method `['kl']`, histogram **2048**, tune **5**, **8** calibrated ops; 796 B.

<!--
Speaker notes (0:18:00–0:22:00). Calibration uses a folder of raw images, not the preprocessed npz. The tool loads each image, applies the preprocessing stored in the MLIR, and records activation ranges. The archived run sampled 100 of 120 images; the header confirms 100 samples, KL method, 2048 bins, and tune 5. The grid shows the images are 28×28 digits. No labels are needed; the set should represent the deployment distribution.
-->

---

## Reading the calibration table

| operator | threshold | observed max | qscale = T/127 |
|---|---:|---:|---:|
| `input` | 2.8214865 | 2.8214865 | 0.022216 |
| `features.1/Relu` | 4.4593589 | 4.8708630 | 0.035113 |
| `features.2/MaxPool` | 4.5794709 | 4.8708630 | 0.036059 |
| `features.4/Relu` | 7.3118972 | 8.5543261 | 0.057574 |
| `features.5/MaxPool` | 8.5543261 | 8.5543261 | 0.067357 |
| `flatten/Flatten` | 8.5543261 | 8.5543261 | 0.067357 |
| `classifier.1/Relu` | 21.8776302 | 21.8776302 | 0.172265 |
| `logits_Gemm` | 19.2492561 | 19.2492561 | 0.151569 |

- Symmetric signed INT8: zero point **0**, `qscale = threshold / 127`.
- Thresholds below the observed max (ReLU1, MaxPool1, ReLU2) are **KL outlier clipping**.

<!--
Speaker notes (0:22:00–0:25:00). Walk down the table. The qscale is always threshold over 127. For three rows the threshold is below the observed max: ReLU1, MaxPool1, and ReLU2; that is outlier clipping from the KL/auto-tune method. The input threshold matches the normalized range. Keep this table open for the next slides, because tensor_info qscales are derived from these thresholds.
-->

---

## Step 3 — `model_deploy.py` (INT8)

```bash
model_deploy.py --mlir tinycnn.mlir --quantize INT8 \
  --calibration_table tinycnn_cali_table --processor cv181x \
  --test_input tinycnn_in_f32.npz \
  --test_reference tinycnn_top.npz \
  --tolerance 0.85,0.45 \
  --model tinycnn_cv181x_int8.cvimodel
```

- Processor assign `chip=cv181x mode=INT8`; import table (`asymmetric=False`); convert; group; address; codegen.
- Gate 1 (quantized TPU vs FP32 top): cosine **0.999923**, Euclidean **0.982147**, SQNR 35.12 dB → PASSED.
- Gate 2 (cvimodel vs TPU): `EQUAL` (`1.0, 1.0`) → PASSED.
- Output: `tinycnn_cv181x_int8.cvimodel`, **111,984 B**; header platform `cv181x`.

<!--
Speaker notes (0:25:00–0:30:00). Run the deploy or read the log. Point out the processor is cv181x and the mode is INT8 with symmetric calibration. Show both gates: the quantized TPU output versus FP32 has cosine 0.999923 and Euclidean 0.982147, comfortably above the 0.85 and 0.45 tolerance; then the packed cvimodel output matches the TPU output exactly. The result is a 111,984-byte cvimodel whose header names cv181x. Note the two gates run on the single test input.
-->

---

## Inside the INT8 package

| id | tensor | shape | qtype | qscale |
|---:|---|---|---|---:|
| 0 | `load_0` (input) | 1,1,28,28 | int8 | 0.022216 |
| 3 | `features.1/Relu` | 1,16,28,28 | int8 | 0.036059 |
| 4 | `features.2/MaxPool` | 1,16,14,14 | int8 | 0.036059 |
| 7 | `features.4/Relu` | 1,32,14,14 | int8 | 0.067357 |
| 8 | `features.5/MaxPool` | 1,32,7,7 | int8 | 0.067357 |
| 11 | `classifier.1/Relu` | 1,64,1,1 | int8 | 0.172265 |
| 12 | `logits_Gemm` | 1,10,1,1 | int8 | 0.151569 |
| 13 | `logits_Gemm_f32` | 1,10,1,1 | fp32 | 1.000000 |

<p class="note">8 runtime rows + 5 ignored packed weight/bias rows = 13 rows. Seven int8 tensors, one fp32 output; all compute layers are present.</p>

<!--
Speaker notes (0:30:00–0:34:00). This is the layer list inside the compiled command buffer. Ignore the five packed weight and bias rows; the eight runtime rows show the data path. The first qscale is the input; the fused conv groups use the MaxPool scales 0.036059 and 0.067357; the classifier uses 0.172265; the logits are int8 at 0.151569 and then cast to fp32. The final output is the only fp32 runtime tensor, which is why the caller receives ten float32 logits.
-->

---

## Step 3b — BF16 comparison

```bash
model_deploy.py --mlir tinycnn.mlir --quantize BF16 \
  --processor cv181x --test_input tinycnn_in_f32.npz \
  --test_reference tinycnn_top.npz --tolerance 0.85,0.45 \
  --model tinycnn_cv181x_bf16.cvimodel
```

| Build | Bytes | Gate 1 (cos / euc) | Simulator accuracy (2,000) |
|---|---:|---|---:|
| FP32 ONNX | 425,503 | reference | 97.80% |
| INT8 cvimodel | 111,984 | 0.999923 / 0.982147 | 97.75% |
| BF16 cvimodel | 217,624 | 0.999997 / 0.995985 | 97.75% |

- BF16 has **no calibration table**; it is 1.94× larger than INT8 and 1.96× smaller than FP32 ONNX.

<!--
Speaker notes (0:34:00–0:38:00). Show the BF16 command: no calibration table. It builds a 217,624-byte cvimodel, with slightly closer FP32 similarity. On the same 2,000 images both INT8 and BF16 score 97.75%, versus 97.80% for FP32. BF16 is a fallback for accuracy, but it is 1.94 times larger than INT8, and the SG2002's 1 TOPS rating is for INT8. Do not present BF16 as faster or free.
-->

---

## How the gates work — and what they do not prove

- `--tolerance 0.85,0.45` = minimum **cosine similarity** and minimum **Euclidean similarity**; `npz_tool` also prints SQNR but does not gate on it here.
- **Gate 1:** quantized TPU MLIR vs FP32 top MLIR on `tinycnn_in_f32.npz` (one image). INT8: cos 0.999923, euc 0.982147. BF16: 0.999997 / 0.995985.
- **Gate 2:** packed cvimodel simulator vs TPU MLIR, internal tolerance `0.99,0.90`; result `EQUAL`.
- Gates catch broken preprocessing, wrong shapes, and bad lowering. They **do not prove** held-out accuracy or speed.
- If a gate fails, investigate preprocessing, calibration data, and ops; do not just loosen `--tolerance`.

<!--
Speaker notes (0:38:00–0:42:00). Decode the tolerance pair: cosine and Euclidean similarity. The source shows `npz_tool compare` also computes SQNR but the tolerance pair gates cosine and Euclidean only. Gate 1 is the quantized TPU model against the FP32 top on the single test input; gate 2 checks the packed cvimodel against the TPU model and is exact. Passing means the graph is consistent on one image, not that the model is accurate on a test set. That is why the next step evaluates 2,000 images.
-->

---

## Checkpoint — match the qscales

**In pairs, 90 seconds:**

1. Which calibration-table row explains qscale `0.036059` on `features.1/Relu`?
2. What is the qscale of `logits_Gemm`, and why is `logits_Gemm_f32` fp32 with qscale `1.0`?
3. How many runtime tensors are int8 and how many are fp32? How many rows are ignored?

<!--
Speaker notes (0:42:00–0:46:00). Answers after the pause: 1, the features.2 MaxPool threshold 4.5794709 divided by 127 equals 0.036059; the fused group uses the MaxPool scale. 2, logits_Gemm qscale is 19.2492561 divided by 127, or 0.151569; logits_Gemm_f32 is a cast to fp32, so qscale 1.0. 3, seven int8 runtime tensors, one fp32 runtime tensor, and five ignored packed weight/bias rows. These checks make sure students can read tensor_info before the simulator evaluation.
-->

---

## Lab inventory check

| File | Expected size |
|---|---:|
| `tinycnn_fp32.onnx` | 425,503 B |
| `tinycnn.mlir` | 4,160 B |
| `tinycnn_in_f32.npz` / `tinycnn_top.npz` | 3,400 B / 106,182 B |
| `tinycnn_cali_table` | 796 B |
| `tinycnn_cv181x_int8.cvimodel` | 111,984 B |
| `tinycnn_cv181x_bf16.cvimodel` | 217,624 B |
| `tinycnn_cv181x_int8_tensor_info.txt` | 1,164 B |
| `calib/` | 120 PNGs, 28×28 grayscale |

<p class="note">Matches the verified run: 7/7 transform, 100 calibration samples, gates PASSED. Break next: 10 minutes at 0:48.</p>

<!--
Speaker notes (0:46:00–0:48:00). Quick inventory before the break: students check their rebuilt artifacts against these sizes. Sizes matching the archive means the rebuild is consistent. The break is ten minutes. After the break: the 2,000-image simulator evaluation, failure diagnosis, the Week 10 plan, and the assignment briefing.
-->

---

## Step 4 — simulator evaluation on 2,000 images

**Procedure:** MNIST test indices 0–1999, `ToTensor` + `Normalize((0.1307,), (0.3081,))`, batch 1; inside the TPU-MLIR container, `model_runner.model_inference({"input": x}, cvimodel)` per image; last output tensor = `logits_Gemm_f32`.

| Model | Correct | Accuracy |
|---|---:|---:|
| FP32 PyTorch (same images) | 1,956 / 2,000 | **97.80%** |
| INT8 cvimodel (simulator) | 1,955 / 2,000 | **97.75%** |
| BF16 cvimodel (simulator) | 1,955 / 2,000 | **97.75%** |

- INT8 and BF16 are each **−0.05 pp** vs FP32 (one extra error: index 950 for INT8, 1364 for BF16).
- **Simulator only**; this is not on-board latency or board accuracy.

<!--
Speaker notes (0:58:00–1:03:00). Explain the evaluation loop and the subset: first 2,000 test images, not the full 10,000. The results are 1,956 FP32, 1,955 INT8, 1,955 BF16, so 97.80, 97.75, 97.75 percent and a 0.05 percentage point drop. Notice the small differences: INT8 adds one error at index 950; BF16 adds one at index 1364; they differ from each other on two images. The subset score 97.80 for FP32 is lower than Week 8's 98.49 on all 10,000; that is the subset, not a regression.
-->

---

## One-image differences and single-image logits

`test_0.png` (MNIST test index 0, label **7**):

| Output | Argmax | Max abs logit diff vs FP32 |
|---|---:|---:|
| FP32 (`tinycnn_top.npz`) | 7 | — |
| INT8 cvimodel | 7 | **0.203** |
| BF16 cvimodel | 7 | **0.056** |

- Class-7 logit: FP32 `12.6185`, INT8 `12.4375`, BF16 `12.5625`.
- Max logits stay large and ordered; the argmax is unchanged.
- BF16's logits are numerically closer to FP32, but both reach the same 2,000-image accuracy.

<!--
Speaker notes (1:03:00–1:07:00). Look at the single test image. All three models predict class 7. The maximum absolute logit difference against FP32 is 0.203 for INT8 and 0.056 for BF16; the class-7 logit falls from 12.6185 to 12.4375 for INT8 and 12.5625 for BF16. This is consistent with quantized logits being on a coarser grid. BF16 is closer on this image, yet on 2,000 images both models score the same; small per-image differences do not determine accuracy.
-->

---

## Preprocessing ablation: 99.5% vs 94.5%

**First 200 MNIST test images, INT8 cvimodel:**

| Input fed to cvimodel | Correct | Accuracy |
|---|---:|---:|
| Normalized `(p/255 − 0.1307) / 0.3081` | 199 / 200 | **99.5%** |
| Raw pixels 0..255 | 189 / 200 | **94.5%** |

- Drop: **5.0 pp** (10 images) when the input contract is violated.
- The calibration table's `input` range `−0.4242129 .. 2.8214865` proves what the model expects.
- On the board in Week 10, replicate the normalization or rebuild with the fused-preprocess options.

<!--
Speaker notes (1:07:00–1:11:00). This ablation makes the input contract concrete. On the first 200 test images, feeding normalized tensors gives 99.5 percent; feeding raw 0..255 pixels gives 94.5 percent, a 5 percentage point loss. The calibration input row records the normalized range, so this is not a surprise. When the board program feeds the cvimodel, it must apply the same normalization (or use TPU-MLIR's fused preprocessing options in a rebuilt cvimodel).
-->

---

## Size vs accuracy: what these numbers prove

![Bar chart comparing TinyCNN artifact sizes](../demos/artifacts/figures/size_comparison.png)

- INT8 cvimodel: **3.80× smaller** than FP32 ONNX, **4,897 B smaller** than ORT static QDQ, **1.94× smaller** than BF16.
- Accuracy on the same 2,000 images: 97.80% → 97.75% (−0.05 pp, one image).
- **Verified:** compiler outputs, artifact sizes, gates, simulator accuracy.
- **Not verified:** on-board latency, FPS, memory, camera preprocessing, long-run stability.

<!--
Speaker notes (1:11:00–1:15:00). Summarise what we have and have not shown. The size chart gives 425,503 down to 111,984 bytes, a factor of 3.80, and the cvimodel is 4,897 bytes smaller than ORT static QDQ. Accuracy is essentially unchanged on the subset. But nothing here measured the SG2002. On-board latency, FPS, memory, camera preprocessing, and stability are Week 10 measurements. Be strict about that distinction in the report and assignment.
-->

---

## Failure clinic 1 — scale, processor, extension

- **Wrong scale:** `--scale 78.5655` (divisor) → input range −2,618.47..17,415.73; calibration input threshold 17,415.73; qscale 137.13. Fix: `0.012728233`.
- **Wrong processor:** `--processor cv183x` compiles, gates pass, 111,720 B, header platform `cv183x`; it is the wrong chip. Fix: `cv181x`; check the header.
- **Uppercase `.JPG`:** `model_transform.py --test_input test_0.JPG` raises `AssertionError` (extension check falls through to `.npy`). Fix: lowercase `.jpg`/`.png` or pass `.npz`. The calibration folder loader is case-insensitive, but use lowercase consistently.

<!--
Speaker notes (1:15:00–1:20:00). These are three verified failure experiments from the module's diagnostics folder. The wrong scale inflates the input range to seventeen thousand and qscale to 137. The wrong processor is sneaky because the build succeeds and passes gates for cv183x with a 111,720-byte file; only the platform check reveals the error. Uppercase JPG fails the test-input suffix whitelist with an AssertionError. Each fix is concrete; students should cite the evidence in their failure analysis.
-->

---

## Failure clinic 2 — calibration domain and ops

- **Unrelated calibration:** 100 uniform noise images → gates pass (111,984 B), but 2,000-image accuracy **97.35%** vs 97.75% good calibration (−0.40 pp; −0.45 pp vs FP32). Thresholds shrink: logits 9.014 vs 19.249; classifier 12.831 vs 21.878.
- **Unsupported op / dynamic shape:** transform error or CPU fallback; check supported ops, fix static shapes, inspect layer list; validate.
- **Accuracy drop on a harder task:** representative calibration data → preprocessing check → more images → BF16 → QAT/mixed precision. Never hide it by lowering `--tolerance`.
- **Environment:** `model_transform.py: command not found` or `npz_tool.py` import error → activate the venv; DNS failure → `--network host`.

<!--
Speaker notes (1:20:00–1:24:00). The noise-calibration experiment shows why representative data matters. The build passes its gates and produces an identical 111,984-byte cvimodel, but accuracy falls to 97.35 percent, 0.40 points below good calibration and 0.45 below FP32. The thresholds are visibly lower; the logits threshold drops from 19.249 to 9.014. For unsupported ops and dynamic shapes, use supported equivalents and fixed shapes. For a real accuracy drop, improve calibration and preprocessing before trying BF16 or QAT/mixed precision. Address environment errors separately.
-->

---

## Week 10 on-board validation plan

- Copy `tinycnn_cv181x_int8.cvimodel` to the LicheeRV Nano.
- `cviruntime`: `CVI_NN_RegisterModel` → `CVI_NN_GetInputOutputTensors` → fill normalized input → `CVI_NN_Forward` → read 10 fp32 logits → `CVI_NN_CleanupModel`.
- Parity: run `test_0.png`; expect argmax 7 and logits close to simulator (`max |diff| ≈ 0.203` vs FP32 for INT8).
- Measure: warm-up + repeated runs, median and p95 latency, FPS, memory; test camera preprocessing parity.
- Report board numbers **separately** from Week 9 compiler/simulator numbers. **Not executed in Week 9.**

<!--
Speaker notes (1:24:00–1:29:00). Lay out the Week 10 plan. The cvimodel is the input. The C API sequence registers the model, gets tensor descriptors, fills the input tensor with the normalized tensor, forwards, reads the ten logits, and cleans up. First check prediction parity on test_0; then measure median and p95 latency, FPS, memory, and camera preprocessing parity. Report those separately from today's simulator results. No board step has been executed yet.
-->

---

## Assignment briefing — 20-point cvimodel package

- **Task:** compile and validate an INT8 `.cvimodel` package with TinyCNN (or your approved Week 8 package).
- **Submit:** FP32 ONNX + calibration image folder + the four commands and logs; `.mlir`, calibration table, `.cvimodel`, `tensor_info`; 2,000-image simulator accuracy vs FP32; artifact interpretation; failure-mode analysis; 400–600 word report with **“Tools used”** disclosure.
- **Rubric (20):** package completeness & reproducibility 4 · model_transform & validation 4 · calibration design 3 · deploy & artifact interpretation 4 · simulator evaluation & honest reporting 3 · failure analysis & report 2.
- **Self-check:** sizes/commands correct, gates logged, held-out accuracy reported on the same subset, simulator vs board separated.

<!--
Speaker notes (1:29:00–1:34:00). Brief the assignment. Students can use TinyCNN or their approved Week 8 package. The deliverable is a reproducible package: ONNX, calibration images, the four commands with logs, the four artifacts, a 2,000-image simulator comparison against FP32, artifact interpretation, at least four failure modes with evidence, and a 400–600 word report including the required Tools used disclosure. Walk the six rubric criteria and their points, totaling twenty. Point to assignment.md and rubric.md for the observable checks.
-->

---

## Exercises and troubleshooting clinic

- **Exercises:** 1 — ONNX audit & preprocessing arithmetic; 2 — calibration table, tensor_info, size/accuracy analysis; 3 — commands & fault diagnosis. Solutions are provided after an attempt.
- **Troubleshooting:** `model_transform.py: command not found` or `npz_tool.py` import error → activate the venv; `[all]` install issues → use `[onnx]`; DNS → `--network host`; `.JPG` → lowercase; wrong platform → check `--processor`; gates pass but accuracy low → check calibration data and preprocessing.
- **Now:** finish the lab notebook, compare your rebuilt sizes/accuracies, and ask about any mismatch.

<!--
Speaker notes (1:34:00–1:39:00). Point students to the three exercises and the troubleshooting table. Ask them to finish the lab notebook and note any mismatch between their rebuild and the verified sizes, gates, or accuracies. Remind them that Exercise 3's diagnosis scenarios use the same evidence we saw in the failure clinics. Offer a short clinic for students whose Docker rebuild failed or whose commands differ.
-->

---

## Wrap-up and exit ticket

**Takeaway:** lower the graph, calibrate on representative images, compile for `cv181x`, and validate on a held-out evaluation — then measure the board separately in Week 10.

**Exit ticket (2 minutes):** Name **two pieces of evidence** that the INT8 cvimodel is ready for Week 10, and **one thing** Week 9 did not measure.

**Next week (Week 10):** board bring-up, runtime setup, first NPU inference, and latency/FPS/memory measurement.

<!--
Speaker notes (1:39:00–1:45:00). Close the session. Ask for the exit ticket: two pieces of evidence of readiness — for example, 7/7 layer checks, successful gates, 111,984-byte cv181x cvimodel, 97.75% on 2,000 images, normalized-input parity — and one thing Week 9 did not measure: on-board latency, FPS, memory, camera pipeline, or stability. Preview Week 10: board bring-up and measurement. Remind students of the assignment deadline and office hours.
-->
