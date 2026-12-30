---
marp: true
theme: week08
paginate: true
size: 16:9
footer: From Scratch to Edge AI · Week 9 · Session 1
---

<!-- _class: lead -->

# Why an NPU needs a compiler

## Week 9 · Session 1 — Compiling for the SG2002 NPU with TPU-MLIR

105 minutes · Laptop or Colab · No board needed

> **Week 9 takeaway:** A `.cvimodel` comes from a pipeline — lower the graph, calibrate on representative images, compile for the target, and validate. The compiler's choices, not the ONNX file, decide what runs on the NPU.

<!--
Speaker notes (0:00–0:01:30). Welcome to Week 9. Week 8 produced an FP32 ONNX model and calibration images; today we learn how TPU-MLIR turns that graph into an INT8 .cvimodel for the SG2002 NPU. Read the takeaway slowly: a .cvimodel comes from a pipeline, and the compiler's choices decide what runs on the NPU. No board is needed today; the lab is Session 2 and the board is Week 10.
-->

---

## Where we are: from ONNX to the NPU

![Deployment pipeline from PyTorch to the LicheeRV Nano](figures/deployment-pipeline.svg)

- **Week 8** gave us `tinycnn_fp32.onnx` (425,503 B) and raw calibration images.
- **Week 9 (now)** compiles them to an INT8 `.cvimodel` with TPU-MLIR.
- **Week 10** loads the `.cvimodel` with `cviruntime` on the SG2002 NPU and measures latency.

<!--
Speaker notes (0:01:30–0:03:30). Point to stage 3 on the diagram. Week 8 produced two concrete inputs: an FP32 ONNX model and a folder of raw calibration images. Week 9 is the compiler stage. Week 10 runs the resulting cvimodel on the board. Emphasise that Week 9 measures accuracy with a host-side simulator; it does not measure on-board latency.
-->

---

<!-- _class: compact -->

## Session 1 at a glance

**By the end of this session you can:**

- **LO1** — Why compile; lowering and fusion; operator limits.
- **LO2** — CV181x pipeline and the four artifacts.
- **LO3** — `model_transform.py`: shapes, mean/scale, pixel format.
- **LO4** — Symmetric INT8 calibration and table reading.
- **LO5** — Toolchain setup and setup-failure diagnosis.
- **LO6 (introduced)** — `model_deploy.py` gates; INT8/BF16 (lab in Session 2).
- **LO7 (introduced)** — `tensor_info` qscales; size/accuracy (lab in Session 2).
- **LO8 (preview)** — `cviruntime` calls and the simulator/board boundary.

**Agenda (105 min):** Welcome 7 · Why compile 13 · Transform/calibrate/deploy 27 · **Break 0:47 (10)** · Artifacts/toolchain 22 · Failure clinic & preview 20 · Wrap-up 6

**Checkpoints:** 0:11 · 0:27 · 0:42 · 1:24

<!--
Speaker notes (0:03:30–0:05:00). Walk the outcomes. LO1–LO5 are primary today; LO6 and LO7 are introduced here and become primary in Session 2's lab; LO8 is previewed here and assessed in Session 2 and the assignment. Today's agenda matches the 105-minute plan: 7 minutes of framing, 13 minutes on why and how we compile, 27 minutes on transform/calibration/deploy, a 10-minute break at 0:47, 22 minutes on artifacts, size, and toolchain, 20 minutes on failure diagnosis, the runtime preview, and misconceptions, and 6 minutes to wrap up. There are four checkpoints: Checkpoint 1 at 0:11 after the lowering diagram, Checkpoint 2 at 0:27 after the preprocessing arithmetic, Checkpoint 3 at 0:42 on the calibration table, and Checkpoint 4 at 1:24 after the failure modes.
-->

---

## A graph is not a program for an NPU

| | ONNX / PyTorch graph | SG2002 NPU |
|---|---|---|
| What it contains | Generic tensor operators, FP32 tensors, shapes | INT8 MAC arrays, local memory, command buffers |
| Precision | FP32 (32-bit float) values | INT8 (8-bit integer) and BF16 (brain float 16) modes |
| Execution | A runtime interprets or compiles the graph | Executes compiled commands; no Python, no ONNX interpreter |
| Shapes | Can be dynamic | Static shapes; `.cvimodel` does not support dynamic shapes |
| Operator set | Broad | Limited; unsupported ops may fail or fall back |

> The NPU does not execute ONNX. It executes compiled commands and weights; the **compiler** decides lowering, fusion, precision, memory layout, and command order.

<!--
Speaker notes (0:05:00–0:07:30). Draw the contrast. ONNX describes maths with generic operators and tensors. The NPU has fixed integer multiply-accumulate arrays, small local memories, and a limited instruction set. It cannot interpret an ONNX file or run Python. That gap is why we need a compiler: it lowers operators, fuses them, chooses precision and scales, plans memory and tiling, and emits commands. Today's compiler is TPU-MLIR.
-->

---

## What the compiler does to TinyCNN

![ONNX graph to MLIR lowering to cvimodel package](figures/compiler-lowering.svg)

TinyCNN: 10 nodes, 5 operator types, 105,866 parameters; the compiler fuses `ReLU` into `Conv`/`MatMul` (`do_relu = true`) and lowers `Flatten` to a reshape.

<!--
Speaker notes (0:07:30–0:11:00). Walk left to right. Left: the ONNX graph has Conv, Relu, MaxPool, Flatten, and Gemm. Middle: MLIR lowers these to top.Input with preprocessing, top.Conv with do_relu, top.MaxPool, top.Reshape, and top.MatMul, with quantized types attached after calibration. Right: the cvimodel is a binary package of weights, command buffers, I/O tensors, and metadata. Note that TinyCNN has 10 nodes and 5 operator types; Relu is fused into Conv and MatMul attributes rather than staying a separate op.
-->

---

## Checkpoint 1 — trace TinyCNN through the compiler

**In pairs, answer in 60 seconds:**

1. Which ONNX operator disappears as a separate node in `tinycnn.mlir`, and where does it go?
2. What does `Flatten` become?
3. Which runtime tensor holds the final logits, and what dtype does the caller receive?

<!--
Speaker notes (0:11:00–0:13:30). Give 60 seconds of silent pair work, then reveal. Answers: ReLU is fused into Conv and MatMul via do_relu = true. Flatten becomes top.Reshape. The final logits are cast to fp32 in logits_Gemm_f32, so downstream code receives ten float32 values. This is the same layer list we will see in tensor_info in Session 2.
-->

---

## Operator support, CPU fallback, and static shapes

- TPU-MLIR supports a subset of ONNX/Caffe operators and attributes; CV18xx supports ONNX and Caffe, not TFLite.
- Unsupported or awkward ops can **fail conversion** or be placed on the **CPU** (fallback), adding memory copies and latency.
- "It compiled" is not "everything runs on the NPU": inspect the layer list and `tensor_info`, and profile on the board later.
- `.cvimodel` has **static shapes**: batch and resolution are fixed at compile time. A different shape needs a new compile (or a separate cvimodel).
- Audit the graph first; replace unusual pooling, dynamic reshapes, or custom ops with supported equivalents; keep it simple.

<!--
Speaker notes (0:13:30–0:17:00). Operator support is narrower than ONNX Runtime's. The CV18xx guide says the series supports ONNX and Caffe models, not TFLite, and the FAQ warns that transform errors are often unsupported operators or attributes. Fallback is a risk: the model may still run, but some layer executes on the CPU with extra copies. Also stress that cvimodel does not support dynamic shapes; fix batch 1 and resolution. Tell students to check the supported-ops appendix and the layer list.
-->

---

## The TPU-MLIR CV181x pipeline

![TPU-MLIR CV181x pipeline: commands, artifacts, and gates](figures/tpu-mlir-pipeline.svg)

<!--
Speaker notes (0:17:00–0:20:00). Walk the pipeline left to right. model_transform takes the ONNX model and preprocessing and emits tinycnn.mlir plus the preprocessed test input and reference activations. run_calibration reads the MLIR and an image folder and writes the calibration table. model_deploy uses the table to build the INT8 cvimodel and tensor info; BF16 skips the calibration table. The bottom box is Week 10: copy the cvimodel to the board and run it with cviruntime. We will return to every box.
-->

---

## `model_transform.py`: the translation step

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

- ONNX → **Top MLIR**: constant folding, shape inference, onnxsim, a `top.Input` preprocessing node.
- Writes `tinycnn.mlir`, `tinycnn_in_f32.npz` (preprocessed test input), `tinycnn_top.npz` (FP32 reference activations).
- Runs a layer-by-layer comparison of the ONNX reference vs the MLIR: **7/7 PASSED** (2 EQUAL, 5 CLOSE).

<!--
Speaker notes (0:20:00–0:23:00). Read the flags as a recipe, not a list. input_shapes must match the exported ONNX. mean, scale, and pixel_format describe the image preprocessing; they are baked into the MLIR as a top.Input node. test_input is one raw image; test_result stores reference activations used later by model_deploy. The command then validates the MLIR against the ONNX graph layer by layer: seven layers compared, seven passed, two exactly equal, five close; NPZ compare passed.
-->

---

## Preprocessing: mean and scale are a recipe

TPU-MLIR computes `y = (pixel − mean) × scale` on raw 0..255 pixels. **Scale is a multiplier.**

MNIST Week 8 recipe: `ToTensor()` (divide by 255), then `Normalize(0.1307, 0.3081)`:

```text
(p/255 − 0.1307) / 0.3081
= (p − 0.1307 × 255) × 1 / (255 × 0.3081)
= (p − 33.3285) × 0.012728233
```

| pixel p | normalized value |
|---:|---:|
| 0 | −0.4242129 |
| 128 | +1.2050009 |
| 255 | +2.8214865 |

<p class="note">Passing the divisor 78.5655 as <code>--scale</code> produces a range of about −2,618 .. 17,415 and a qscale of 137.13 instead of 0.022216.</p>

<!--
Speaker notes (0:23:00–0:27:00). Slow down here; this is the arithmetic students most often get wrong. TPU-MLIR's image node computes pixel minus mean, then multiplies by scale. Convert the Week 8 recipe by hand: mean is 0.1307 times 255, which is 33.3285; scale is one over 255 times 0.3081, which is one over 78.5655, about 0.012728233. Check p=0, p=128, and p=255 against the table. If you put 78.5655 in scale, you multiply by 78.5; model_transform still passes its own layer check, but the input range and calibration thresholds become about six thousand times too large.
-->

---

## Checkpoint 2 — convert a normalization recipe

**Try both in 90 seconds:**

1. A model expects `(p/255 − 0.5) / 0.5` on raw 0..255 pixels. What `--mean` and `--scale` does TPU-MLIR need?
2. A colour model expects `(p/255 − 0.485) / 0.229` per channel. What are the mean and scale values?

<!--
Speaker notes (0:27:00–0:30:00). Let students compute, then reveal. For the first recipe, mean is 0.5 times 255 = 127.5 and scale is 1 over 255 times 0.5 = 1 over 127.5 = 0.007843137. For the second, mean is 0.485 times 255 = 123.675 and scale is 1 over 255 times 0.229 = 1 over 58.395 = 0.01712475, repeated for each of the three channels. Remind them: mean is in pixel units; scale is always a multiplier.
-->

---

## Shapes, pixel format, and the 7/7 validation gate

- `--input_shapes [[1,1,28,28]]` must match the ONNX input: batch 1, 1 channel, 28×28, NCHW.
- `--pixel_format gray` for 1-channel input; `rgb`/`bgr` for 3-channel camera models; check `channel_format`.
- `--test_input test_0.png` is preprocessed by the mean/scale and saved as `tinycnn_in_f32.npz`; reference activations are `tinycnn_top.npz`.
- The gate compares the FP32 MLIR with ONNX on **one** preprocessed image: `7/7` layers PASSED, `2 EQUAL, 5 CLOSE`, min similarity `(1.0, 1.0, inf)`, NPZ compare PASSED.
- It checks preprocessing, shapes, and lowering — **not** test-set accuracy.

<!--
Speaker notes (0:30:00–0:33:00). The input shape must match the exported graph exactly. pixel_format tells the compiler how many channels and what order the raw image has; for MNIST it is gray, NCHW. test_input is one raw image; model_transform applies the mean/scale, saves the tensor as tinycnn_in_f32.npz, and saves reference activations as tinycnn_top.npz. The layer comparison is a strong sanity check for the graph translation, but it uses one image; it says nothing about accuracy on a test set.
-->

---

## Calibration: an image folder, not a tensor

- Static INT8 needs activation ranges. `run_calibration.py` reads a **folder of images**, not a `.npz` tensor.
- Typical size: about **100–1,000 images**. The verified run used `--input_num 100` from 120 raw 28×28 PNGs.
- **Preprocessing comes from the MLIR**: calibration applies the `mean`, `scale`, and `pixel_format` stored in `tinycnn.mlir`.
- No labels are needed. Use representative images from the training/deployment distribution; keep the test split held out.
- Command: `run_calibration.py tinycnn.mlir --dataset calib --input_num 100 -o tinycnn_cali_table`.

```bash
run_calibration.py tinycnn.mlir --dataset calib \
  --input_num 100 -o tinycnn_cali_table
```

<!--
Speaker notes (0:33:00–0:36:30). Calibration is not training; it does not change weights. It runs representative images through the model and observes activation ranges so the compiler can choose clipping thresholds. The input is a folder of images. The CV18xx guide says normally about 100 to 1,000 images. The FAQ confirms that run_calibration preprocesses the images using the parameters stored in the MLIR, so you do not pass mean or scale again. The shipped folder has 120 images; we sample 100. Results are only as good as the distribution of that folder.
-->

---

## Symmetric INT8: thresholds and qscales

- CV18xx supports **BF16** and **symmetric INT8**. Symmetric means **zero point 0**.
- For each activation, calibration picks a clipping threshold `T`; the scale is `qscale = T / 127`.
- Quantize: `q = clamp(round(x / qscale), −128, 127)`; dequantize: `x_hat = q × qscale`.
- `T` comes from KL divergence (2048-bin histogram) plus auto-tune over a few images; `T` can be **below the observed maximum** to clip outliers.
- Example: input `T = 2.8214865` → qscale `0.022216`; logits `T = 19.2492561` → qscale `0.151569`.
- Week 8's ONNX Runtime QDQ scales are **not reused**: different scheme, different tool.

<!--
Speaker notes (0:36:30–0:40:00). TPU-MLIR's CV18xx path uses symmetric signed INT8: zero point is zero, so there is no zero-point term. Calibration chooses a threshold; qscale is threshold divided by 127. Quantization maps values in minus T to plus T onto the signed int8 range; values outside clip. The verified TinyCNN table uses KL divergence with 2048 histogram bins and auto-tune; the threshold can be below the maximum observed activation because outliers are clipped. Examples: input threshold 2.8214865 gives qscale 0.022216; output logits threshold 19.2492561 gives 0.151569. Week 8's ORT QDQ scales are not reused by TPU-MLIR.
-->

---

## Reading TinyCNN's calibration table

| operator | threshold | min | max | qscale = T/127 |
|---|---:|---:|---:|---:|
| `input` | 2.8214865 | −0.4242129 | 2.8214865 | 0.022216 |
| `features.1/Relu` | 4.4593589 | 0 | 4.8708630 | 0.035113 |
| `features.2/MaxPool` | 4.5794709 | 0 | 4.8708630 | 0.036059 |
| `features.4/Relu` | 7.3118972 | 0 | 8.5543261 | 0.057574 |
| `features.5/MaxPool` | 8.5543261 | 0 | 8.5543261 | 0.067357 |
| `flatten/Flatten` | 8.5543261 | 0 | 8.5543261 | 0.067357 |
| `classifier.1/Relu` | 21.8776302 | 0 | 21.8776302 | 0.172265 |
| `logits_Gemm` | 19.2492561 | −16.9070930 | 19.2492561 | 0.151569 |

<p class="note">Header: 100 samples, KL method, 2048 histogram bins, tune 5, 8 calibrated ops, table 796 B. Rows whose threshold is below the observed maximum clip outliers (ReLU1, MaxPool1, ReLU2).</p>

**Checkpoint 3 (0:42):** Compute the qscale for the `logits_Gemm` row: `19.2492561 / 127`.

<!--
Speaker notes (0:40:00–0:43:00). Read the table by columns. The threshold is not always the observed maximum: for the first ReLU, threshold 4.459 is below observed max 4.871; for the second ReLU, 7.312 is below 8.554. That is KL outlier clipping. For the input, the thresholds and observed range match the normalized tensor. Then run Checkpoint 3 at 0:42: ask students to compute the logits qscale, 19.2492561 divided by 127, and reveal 0.151569. Later, when we read tensor_info, some qscales will come from MaxPool rows because the compiler fuses Conv+ReLU+MaxPool into one group.
-->

---

## `model_deploy.py`: gates before the `.cvimodel`

```bash
model_deploy.py --mlir tinycnn.mlir --quantize INT8 \
  --calibration_table tinycnn_cali_table --processor cv181x \
  --test_input tinycnn_in_f32.npz \
  --test_reference tinycnn_top.npz \
  --tolerance 0.85,0.45 \
  --model tinycnn_cv181x_int8.cvimodel
```

- Processor assign `chip=cv181x mode=INT8`; import calibration table (`asymmetric=False`); convert to TPU; group layers; assign addresses; codegen.
- **Gate 1:** quantized TPU output vs FP32 top on the test input: cosine **0.999923**, Euclidean **0.982147** (tolerance `0.85,0.45`), SQNR 35.12 dB.
- **Gate 2:** packed cvimodel simulator output vs TPU output: `EQUAL` (`1.0, 1.0`).
- Output: `tinycnn_cv181x_int8.cvimodel`, **111,984 B**, header platform `cv181x`.

<!--
Speaker notes (0:43:00–0:47:00). The deploy command turns the calibrated MLIR into a binary. The tolerance pair is cosine similarity and Euclidean similarity for the first comparison; the second comparison is stricter and passes exactly for the packed model. The verified run reports cosine 0.999923, Euclidean 0.982147, SQNR 35.12 decibels. It produces a 111,984-byte cvimodel whose header names the cv181x platform. Caution the class: gates run on one test image; passing them is a smoke test, not proof of test accuracy. The break follows this slide; Session 2 evaluates 2,000 images.
-->

---

## The four artifacts and what each one is for

| Artifact | What it contains | Used for |
|---|---|---|
| `tinycnn.mlir` | Textual FP32 IR: `top.Input` preprocessing, ops, shapes, `module.FLOPs` | Inspect lowering; input to calibration and deploy |
| `tinycnn_cali_table` | One row per calibrated op: threshold, observed min/max | Fix symmetric INT8 qscales |
| `tinycnn_cv181x_int8_tensor_info.txt` | Cmdbuf layer list: tensor names, shapes, qtype, qscale | Check layer coverage and per-tensor scales |
| `tinycnn_cv181x_int8.cvimodel` | Binary: INT8 weights, packed biases, command buffers, I/O metadata | Loaded by `cviruntime` on the LicheeRV Nano |

<p class="note">Also produced by transform: <code>tinycnn_in_f32.npz</code> (preprocessed test input) and <code>tinycnn_top.npz</code> (FP32 reference activations).</p>

<!--
Speaker notes (0:57:00–1:02:00). After the break, fix the vocabulary. The MLIR is a readable intermediate representation; the calibration table holds clipping thresholds; tensor_info describes what is inside the compiled command buffer; the cvimodel is the binary the runtime loads. Also keep track of the two NPZ files: the preprocessed test input and the FP32 reference activations. These roles are the basis of the assignment's artifact list and of Question B in the quiz.
-->

---

## Inside the INT8 package: layers and qscales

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

<p class="note">13 rows total: 8 runtime rows + 5 ignored packed weight/bias rows. All 7 compute layers are present; only the final output cast is fp32.</p>

<!--
Speaker notes (1:02:00–1:07:00). Read the layer list as evidence. There are thirteen rows, but five are packed weight or bias loads marked ignore true. The eight runtime rows are the signal. Seven are int8; the final logits are int8 at qscale 0.151569 and then cast to fp32 in logits_Gemm_f32. The conv+ReLU+MaxPool groups use qscale 0.036059 and 0.067357, which equal the MaxPool thresholds over 127. Seeing the final fp32 cast explains why the caller receives ten floats.
-->

---

## Size accounting: 425,503 → 111,984 bytes

![Bar chart comparing TinyCNN artifact sizes](../demos/artifacts/figures/size_comparison.png)

- FP32 ONNX **425,503 B** → INT8 cvimodel **111,984 B** = **3.80× smaller** (−73.68%).
- BF16 cvimodel **217,624 B** = **1.94× larger than INT8**; **1.96× smaller than FP32 ONNX**.
- ORT static QDQ **116,881 B**: the cvimodel is **4,897 B (4.2%) smaller**.
- Raw INT8 weights **105,866 B**: the cvimodel adds **6,118 B** for scales, biases, cmdbuf, metadata.
- File size is not runtime memory: activations, runtime overhead, and Linux still share 256 MiB.

<!--
Speaker notes (1:07:00–1:11:00). Walk the bar chart. The large FP32 ONNX bar drops to 111,984 bytes for the INT8 cvimodel, a factor of 3.80. BF16 is 217,624, which is 1.94 times the INT8 size and 1.96 times smaller than the FP32 ONNX file. Watch the direction of the ratio; 1.96 belongs to FP32 over BF16, not BF16 over INT8. ORT static QDQ is 116,881, so the cvimodel is 4,897 bytes smaller. The cvimodel is 6,118 bytes bigger than raw INT8 weights because it also stores scales, biases, commands, and metadata. Finally, file size is not the full memory bill on the board.
-->

---

## BF16: a bigger, higher-precision branch

- `model_deploy.py --mlir tinycnn.mlir --quantize BF16 --processor cv181x` — **no calibration table**.
- Output `tinycnn_cv181x_bf16.cvimodel`, **217,624 B**; gates pass: cosine 0.999997, Euclidean 0.995985.
- Simulator accuracy on the same 2,000 images: **97.75%**, identical to INT8 at two decimals (FP32 97.80%).
- BF16 keeps more dynamic range and precision, so it is an **accuracy fallback** if INT8 drops too far on a harder task.
- But it is **1.94× larger** than INT8, and the SG2002 NPU is rated **1 TOPS INT8**. Validate any BF16 use on the board.

<!--
Speaker notes (1:11:00–1:14:00). The BF16 branch skips calibration: you only specify the MLIR, quantize BF16, the cv181x processor, test input and reference, tolerance, and output model. It passes the gates with slightly higher similarity than INT8 and produces 217,624 bytes. On TinyCNN, BF16 and INT8 both score 97.75% on the 2,000-image simulator subset. BF16 is useful when INT8 is not accurate enough, but it is 1.94 times larger and the NPU's 1 TOPS rating is for INT8; treat BF16 as a fallback to test, not a free upgrade.
-->

---

## Toolchain setup: Docker + venv, and three traps

- **Docker image:** `sophgo/tpuc_dev:v3.4` (Python 3.10 inside).
- **TPU-MLIR venv:** `tpu_mlir[onnx]==1.28.1` + `psutil` + CPU torch; verify the banner `TPU-MLIR v1.28.1-20260429`.
- **Host lab:** Python 3.12, ONNX 1.17.0, ONNX Runtime 1.20.1, NumPy 1.26.4 — keep it separate from the container venv.
- **Trap 1 — `[all]`:** pulls `paddlepaddle==2.5.0` and `paddle2onnx`, unnecessary for ONNX and a common install failure. Use `tpu_mlir[onnx]`.
- **Trap 2 — venv not active:** `model_transform.py` is not on `PATH` (`command not found`), or the wrong Python fails in helper subprocesses (`npz_tool.py` → `ModuleNotFoundError: No module named 'tpu_mlir.python'`). Run `source ../tpu_env/bin/activate`.
- **Trap 3 — container DNS:** if `pip` cannot resolve hosts, run Docker with `--network host` (Linux only).

<!--
Speaker notes (1:14:00–1:19:00). Show the setup as three layers. The Docker image gives Ubuntu 22.04 and Python 3.10. Inside it you create a virtual environment with tpu_mlir onnx extra version 1.28.1, psutil, and a CPU torch build; keep that venv on a bind mount so it survives container restarts. The host notebook environment stays at Python 3.12 with ONNX 1.17 and ONNX Runtime 1.20. Three traps: the all extra drags in paddle packages; forgetting to activate the venv leaves model_transform.py off PATH and can break helper subprocesses such as npz_tool.py with an import error; and container DNS can fail during pip, where host networking is the workaround.
-->

---

## Five failure modes and how to read them

| Symptom / evidence | Likely cause | Fix |
|---|---|---|
| Input threshold **17,415.73**, qscale **137.13** | `--scale 78.5655` (divisor) used as multiplier | Use `--scale 0.012728233`; regenerate |
| Builds fine, **111,720 B**, platform `cv183x` | Wrong `--processor` (valid chip, wrong target) | Use `--processor cv181x`; check header |
| Gates pass, held-out accuracy **97.35%** vs 97.75% | Calibration images from unrelated distribution | Re-calibrate on in-domain images; check preprocessing |
| `AssertionError: assert file.endswith('.npy')` | Uppercase `.JPG` test input | Rename lowercase `.jpg`/`.png` or pass `.npz` |
| Transform error or unexpected CPU layer | Unsupported pooling/op or dynamic shape | Simplify/replace op; fix shapes; inspect layer list |

<p class="note">Accuracy drop: more/representative calibration data → check preprocessing → BF16 or QAT/mixed precision. Never “fix” a real drop by relaxing <code>--tolerance</code>.</p>

<!--
Speaker notes (1:19:00–1:24:00). Read each row as symptom, cause, fix. The huge input threshold is the multiplier confusion; we reproduced it: 17,415.73 and qscale 137.13. The wrong processor scenario compiles and passes gates for cv183x with a 111,720-byte file, but the SG2002 needs cv181x. Noise calibration passed the gates but scored 97.35% on 2,000 images instead of 97.75%, showing gates are not accuracy. Uppercase JPG fails the test_input extension check; calibration folder loading is case-insensitive, but use lowercase anyway. Unsupported ops or dynamic shapes can fail or fall back. For accuracy drops, fix data/preprocessing before considering BF16, QAT, or mixed precision; do not lower tolerance.
-->

---

## Checkpoint 4 — diagnose the evidence

**Give the cause and the next step for each:**

1. The calibration table's `input` row shows threshold `17415.7324`, qscale `137.13`.
2. `model_deploy.py` succeeds and writes a 111,720-byte cvimodel; its header says `cv183x`.
3. Gates pass on `test_0.png`, but 2,000-image accuracy is 97.35% after calibration on random noise images.

<!--
Speaker notes (1:24:00–1:29:00). Give 90 seconds. Reveal: 1 is the scale multiplier error — 78.5655 was passed instead of 0.012728233; fix and regenerate MLIR and calibration. 2 is the wrong processor — cv183x is a valid chip but not the SG2002; recompile with cv181x and check the header. 3 is calibration data mismatch — the gates used one image and passed, but thresholds were wrong for real digits; re-calibrate on representative images, evaluate held out. Ask students which of these could be caught by the 7/7 gate alone: none; the gate only checks graph translation.
-->

---

## Week 10 preview: running the cvimodel with cviruntime

```c
CVI_MODEL_HANDLE model;
CVI_NN_RegisterModel("tinycnn_cv181x_int8.cvimodel", &model);
CVI_TENSOR *inputs, *outputs;
int32_t in_num, out_num;
CVI_NN_GetInputOutputTensors(model, &inputs, &in_num, &outputs, &out_num);
/* fill inputs[0].sys_mem with normalized float32 (1,1,28,28) */
CVI_NN_Forward(model, inputs, in_num, outputs, out_num);
/* read outputs[0] logits (10 fp32 values) */
CVI_NN_CleanupModel(model);
```

- `CVI_TENSOR` carries `sys_mem`, shape, format, qscale, zero point, and pixel format.
- The verified contract: feed the **normalized** tensor; confirm parity with simulator on `test_0.png`.
- **Not executed in Week 9.** Week 10 measures board latency, FPS, memory, and camera preprocessing.

<!--
Speaker notes (1:29:00–1:34:00). Show the Week 10 C sequence. Register the model to get a handle; ask for the input and output tensor descriptors; fill the input tensor's memory with the preprocessed float32 tensor; call forward; read the ten fp32 logits; clean up. Point out that the tensor struct exposes shape, format, qscale, and zero point; the cvimodel expects the normalized input contract we verified. Also mention TPU-MLIR supports fused preprocessing options for camera pipelines, but our verified build does not use them. This is a preview only: no board was touched in Week 9.
-->

---

## Common misconceptions

- **“INT8 is always faster.”** Only on INT8 hardware. Week 8's dynamic INT8 was slower than FP32 on a desktop CPU; Week 9 has no NPU timing at all.
- **“Passing the tolerance gate proves accuracy.”** The gate compares one test image with similarity thresholds; evaluate on a held-out set.
- **“The ONNX file is the NPU model.”** The compiler lowers, fuses, quantizes, and schedules it; the `.cvimodel` is a different binary.
- **“BF16 is 1.96× larger than INT8.”** No: BF16 is **1.94×** larger than INT8; **1.96×** is FP32 ONNX over BF16.
- **“Calibration needs the labelled test set.”** It needs an unlabelled, representative image folder; keep the test split held out.

<!--
Speaker notes (1:34:00–1:39:00). Address these directly. INT8 speed depends on the hardware datapath; the SG2002's NPU is an INT8 engine, but we have not measured it. Similarity gates on one image cannot prove accuracy. ONNX and cvimodel are different representations; the compiler changes the graph. Correct the 1.94 versus 1.96 ratio explicitly. Calibration is unsupervised range measurement; it should come from the training/deployment distribution, not the test set.
-->

---

## Summary, homework, and Session 2 preview

**Takeaway:** lower the graph → calibrate on representative images → compile for `cv181x` → validate with a held-out evaluation. The compiler decides what runs on the NPU.

| Verified in Week 9 | Not verified in Week 9 |
|---|---|
| 7/7 MLIR layer checks, 100-image calibration, INT8/BF16 builds, 2,000-image simulator accuracy 97.80% / 97.75% / 97.75% | On-board latency, FPS, memory, camera preprocessing, long-run stability — Week 10 |

**Homework:** Exercise 1; read the lessons; bring your Week 8 `model.onnx` and calibration images. **Session 2:** compile TinyCNN in the lab, inspect every artifact, run the 2,000-image evaluation, and diagnose failures.

<!--
Speaker notes (1:39:00–1:45:00). Close by separating verified compiler/simulator results from unverified board behavior. Week 9 verified layer checks, calibration, both cvimodels, and simulator accuracy on 2,000 images. Week 10 must measure latency, FPS, memory, camera preprocessing parity, and stability. Assign Exercise 1, remind students to bring their Week 8 ONNX model and calibration images for the assignment, and preview the Session 2 lab. End with the exit ticket: name one thing the tolerance gate does not prove.
-->
