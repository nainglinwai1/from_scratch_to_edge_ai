# Week 9 Quiz — Answer Key and Marking Guide

**Course:** From Scratch to Edge AI (12 weeks)
**Week:** 9 of 12
**Total:** 30 points
**Release:** After the submission window closes.

All numeric answers below were checked with Python against the verified TPU-MLIR
v1.28.1-20260429 run (`demos/artifacts/tpu_mlir/tpu_mlir_results.json`). Every
accuracy and timing statement is a host-side compiler/simulator result unless the
answer explicitly says "on-board" (which is Week 10 work).

---

## Part A — Multiple choice (10 × 1 = 10 points)

| Q | Answer | Reasoning | LO | Pts |
|---|---|---|---|---:|
| A1 | **B** | `model_transform.py` lowers ONNX to MLIR; `run_calibration.py` builds the calibration table; `model_deploy.py` quantizes and emits the `.cvimodel`. | LO2 | 1 |
| A2 | **B** | The NPU has a limited operator set, uses quantized tensors and static shapes, and executes compiled commands; TPU-MLIR lowers, fuses, quantizes, and schedules. | LO1 | 1 |
| A3 | **D** | `tensor_info.txt` is the command-buffer layer/tensor list with shape, qtype, and qscale. `.mlir` is the FP32 IR; the calibration table holds thresholds; the `.cvimodel` is the binary. | LO2 | 1 |
| A4 | **B** | Calibration runs representative images through the model using the MLIR preprocessing to estimate activation ranges/thresholds; it does not train weights or measure final accuracy. | LO4 | 1 |
| A5 | **B** | TPU-MLIR uses `(pixel − mean) × scale` on raw pixels; `33.3285 = 0.1307 × 255` and `0.012728233 = 1/(255 × 0.3081)`, matching `(p/255 − 0.1307)/0.3081`. | LO3 | 1 |
| A6 | **C** | The SG2002/CV18xx path uses `--processor cv181x`. `cv183x` is a different CV18xx chip; `bm1684x` is a BM-series target. | LO6 | 1 |
| A7 | **C** | `425,503 / 111,984 = 3.7997 ≈ 3.80×` smaller. 1.94× is BF16/INT8; 1.96× is FP32/BF16; 4.00× is the raw FP32/INT8 weight ratio, not the measured files. | LO7 | 1 |
| A8 | **A** | `1,956/2,000 = 97.80%`; `1,955/2,000 = 97.75%`; delta `−0.05 pp` (one image, 0.05 pp). | LO7 | 1 |
| A9 | **B** | The tolerance pair gates cosine similarity and Euclidean similarity on the supplied test input. It is not test accuracy, sample count, or board latency. | LO6 | 1 |
| A10 | **B** | Symmetric INT8: `qscale = threshold / 127 = 2.8214865 / 127 = 0.0222164 ≈ 0.022216`. `0.012728` is the preprocessing scale; `0.151569` is the logits qscale. | LO4 | 1 |

---

## Part B — Short answer (5 × 2 = 10 points)

### B1 — Why a compiler? Lowering and fusion (2 points, LO1)

**Model answer.** The SG2002 NPU has a limited hardware operator set, integer
datapaths, local memories, and static shapes; it does not interpret ONNX or run
Python. TPU-MLIR chooses how to lower operators to supported TPU operations and fuse
patterns, how to quantize weights/activations and pick symmetric INT8 scales (or
BF16), how to tile/plan memory and addresses, and how to order commands into a
binary package. In TinyCNN, each `Relu` is fused into the preceding `Conv` or
`MatMul` as `do_relu = true`, and `Flatten` becomes a `Reshape`.

**Marking.** 2 = explains the graph/NPU mismatch and names at least two compiler
decisions, with a correct TinyCNN lowering/fusion example. 1 = names one decision or
gives a vague explanation without a correct example. 0 = claims the NPU runs ONNX
directly or gives no relevant mechanism.

### B2 — Artifact roles (2 points, LO2)

**Model answer.** (1) `tinycnn.mlir`: textual FP32 MLIR holding the `top.Input`
preprocessing (`mean`, `scale`, `pixel_format`), lowered/fused operators, and shapes.
(2) Calibration table (`tinycnn_cali_table`): per-operator clipping threshold and
observed min/max. (3) `tensor_info.txt`: command-buffer runtime tensor list with
shape, qtype, and qscale (8 runtime rows + 5 ignored packed rows). (4) `.cvimodel`:
binary package of weights, biases, command buffers, and I/O metadata; it is the file
loaded by `cviruntime` on the LicheeRV Nano.

**Marking.** 2 = all four roles essentially correct and identifies `.cvimodel` for
`cviruntime`. 1 = three correct roles or four with one minor confusion. 0 = two or
fewer correct or misidentifies the runtime file.

### B3 — Calibration for symmetric INT8 (2 points, LO4)

**Model answer.** `run_calibration.py` takes a **folder of images** (not a tensor),
typically about 100–1,000 representative images; it applies the preprocessing stored
in the `.mlir`, so mean/scale/pixel format are not passed again. No labels are
needed. TPU-MLIR uses symmetric signed INT8: zero point 0, `qscale = threshold / 127`;
thresholds come from KL histogram/auto-tune and may clip outliers below the observed
maximum. Week 8's ORT QDQ scales are not reused because ORT used affine uint8
activations with zero points and its own calibration; TPU-MLIR computes its own
symmetric table.

**Marking.** 2 = image folder + typical count + MLIR preprocessing + zero point 0 and
`T/127` + why ORT scales are not reused. 1 = most elements but one missing (for
example, omits the ORT rationale or says 1000 must be exact). 0 = describes training
or a labelled test-set requirement.

### B4 — Toolchain setup mistakes (2 points, LO5)

**Model answer (any three):**
1. Installing `tpu_mlir[all]` pulls `paddlepaddle==2.5.0`/`paddle2onnx` and can fail or
   waste time; use `tpu_mlir[onnx]==1.28.1` + `psutil` + CPU torch.
2. Forgetting `source ../tpu_env/bin/activate` → `model_transform.py: command not found`
   (and helper subprocesses such as `npz_tool.py` fail with `ModuleNotFoundError: No
   module named 'tpu_mlir.python'` when run with the wrong Python); activate the venv.
3. Container DNS fails during `pip` → run Docker with `--network host` (Linux).
4. (Also acceptable) running the host Python 3.12 environment as the TPU-MLIR venv;
   keep the container Python 3.10 venv separate; or using an uppercase `.JPG` test
   input; or wrong processor `cv183x`.

**Marking.** 2 = three accurate mistake+fix pairs (or two detailed plus one clearly
correct). 1 = two accurate pairs or three mistakes without fixes. 0 = zero/one.

### B5 — `cviruntime` order and the board boundary (2 points, LO8, LO6 secondary)

**Model answer.** Order: `CVI_NN_RegisterModel` → `CVI_NN_GetInputOutputTensors` →
`CVI_NN_Forward` → `CVI_NN_CleanupModel`. The host fills the input tensor
(`inputs[0].sys_mem`) with the preprocessed normalized float32 tensor `(1, 1, 28, 28)`
using the same contract as the simulator (`(p/255 − 0.1307)/0.3081`), and reads 10
fp32 logits. Week 9 ran the TPU-MLIR **simulator** on a host CPU: its accuracy is a
simulator result and its elapsed time is not NPU latency. On-board accuracy, latency,
FPS, and memory must be measured on the LicheeRV Nano in Week 10.

**Marking.** 2 = correct order, normalized-input contract, and explicit
simulator-versus-board distinction. 1 = correct order or contract but missing/weak
board boundary, or one ordering error. 0 = wrong order and no valid boundary.

---

## Part C — Calculations (2 × 5 = 10 points)

### C1 — Preprocessing arithmetic (5 points, LO3)

**(a) Derive mean and scale (2 points).**

```text
(p/255 − 0.1307) / 0.3081
= (p − 0.1307 × 255) × 1 / (255 × 0.3081)

mean  = 0.1307 × 255 = 33.3285
scale = 1 / (255 × 0.3081) = 1 / 78.5655 = 0.012728233
```

1 point for `mean = 33.3285` with the `0.1307 × 255` step; 1 point for
`scale = 0.012728233` with the reciprocal step.

**(b) Values at p = 0 and p = 255 (1 point).**

```text
p = 0:   (0 − 33.3285)   × 0.012728233 = −0.4242129 → −0.4242
p = 255: (255 − 33.3285) × 0.012728233 =  2.8214865 →  2.8215
```

0.5 point each; require four decimal places (accept −0.4242 and 2.8215; values
within ±0.0001).

**(c) Wrong `--scale 78.5655` (2 points).**

```text
(255 − 33.3285) × 78.5655 = 221.6715 × 78.5655 = 17,415.7322 → 17,415.7
```

The normalized input maximum is now about 17,415.7, so the calibration table's
`input` threshold becomes **17,415.73** (and its qscale `17,415.73 / 127 ≈ 137.13`).
1 point for the value 17,415.7 (±0.1); 1 point for stating the input threshold
becomes about 17,415.73 and explaining it is because scale acts as a multiplier.

### C2 — Size and accuracy (5 points, LO7)

**(a) FP32 ONNX → INT8 cvimodel reduction (2 points).**

```text
425,503 / 111,984 = 3.799676… → 3.80× smaller
(1 − 111,984 / 425,503) × 100 = 73.6819…% → 73.68% smaller
```

1 point for 3.80× (accept 3.8×; 3.7997 acceptable) and 1 point for 73.68%.

**(b) BF16/INT8 ratio and accuracy delta (2 points).**

```text
217,624 / 111,984 = 1.943349… → 1.94× larger than INT8
```

BF16 is **larger** than INT8. Accuracy:

```text
FP32: 1,956 / 2,000 × 100 = 97.80%
INT8: 1,955 / 2,000 × 100 = 97.75%
delta = 97.75 − 97.80 = −0.05 percentage points (pp)
```

1 point for 1.94× and "larger" (the 1.96× ratio is FP32 ONNX / BF16, so it is wrong
here); 1 point for −0.05 pp (accept 97.75% vs 97.80%, one image).

**(c) INT8 cvimodel overhead (1 point).**

```text
111,984 − 105,866 = 6,118 bytes
```

Reason (any one): the cvimodel also stores quantization scales, packed biases,
command buffers, and I/O/metadata; it is not only raw 1-byte weights.

---

## Learning-objective → item map

| LO | Items | Points |
|---|---|---:|
| LO1 — Why compile; lowering/fusion | A2 (1), B1 (2) | 3 |
| LO2 — Pipeline and artifact roles | A1 (1), A3 (1), B2 (2) | 4 |
| LO3 — Preprocessing and mean/scale | A5 (1), C1 (5) | 6 |
| LO4 — Calibration and symmetric INT8 | A4 (1), A10 (1), B3 (2) | 4 |
| LO5 — Toolchain setup and traps | B4 (2) | 2 |
| LO6 — `model_deploy`, gates, processor | A6 (1), A9 (1) (B5 secondary) | 2 |
| LO7 — Artifact interpretation; size/accuracy | A7 (1), A8 (1), C2 (5) | 7 |
| LO8 — Week 10 validation and board boundary | B5 (2) (A9 secondary) | 2 |
| **Total** | | **30** |

## Marking guidance

- **Part A:** 1 point for the exact letter; no partial credit. If two options are
  shaded, score 0 for that item.
- **Part B:** follow the per-item guidance. Award 1 point for a substantially correct
  but incomplete answer; do not award points for unsupported claims such as "INT8 is
  always faster" or "gates prove accuracy".
- **Part C:** award method marks even if the final arithmetic slips, as specified per
  part. Require units (percentage points for accuracy deltas, bytes for overhead).
  A wrong ratio direction (for example calling BF16 "smaller" in C2b) loses the ratio
  point.
- **Numbers:** all reference values come from the verified run: 425,503 B ONNX;
  111,984 B INT8 cvimodel; 217,624 B BF16; 116,881 B ORT static QDQ; 105,866 B raw
  INT8 weights; 1,956/1,955/1,955 correct on 2,000 images; calibration threshold
  2.8214865; mean 33.3285, scale 0.012728233. Accept small rounding differences only
  where stated.
- **Academic integrity:** a student who cannot explain a submitted answer when asked
  should not receive credit for that item, per the assessment plan.
