# Week 9 Exercises

Three short, formative exercises that practise the Week 9 compiler workflow: audit the
ONNX graph and preprocessing arithmetic, read the TPU-MLIR artifacts and evidence,
and assemble/diagnose the command sequence. Each notebook states its goal, time
estimate, what to submit, and a self-check. Fully executed solutions live in
[`solutions/`](solutions/).

| # | Notebook | Goal | Time | What to submit |
|---|---|---|---|---|
| 1 | `exercise_1_onnx_op_preprocessing_audit.ipynb` | Audit TinyCNN ONNX operators/shapes/bytes; map ONNX ops to MLIR lowering and assess compatibility risks; derive and verify `(p − 33.3285) × 0.012728233` against `tinycnn_in_f32.npz`; explain the static shape and normalized-input contract | ~25 min | Completed TODO cells, printed audit and arithmetic, written answers to Tasks 2 and 4 |
| 2 | `exercise_2_calibration_tensor_info_analysis.ipynb` | Compute symmetric INT8 qscales from the calibration table; map them to the `tensor_info` layer list; calculate size ratios/overheads; analyze the 2,000-image simulator accuracy, mismatches, and preprocessing ablation | ~30 min | Completed TODO cells, printed tables, written answers to Task 4 |
| 3 | `exercise_3_command_sequence_and_fault_diagnosis.ipynb` | Assemble the four `model_transform` / `run_calibration` / `model_deploy` commands; spot wrong or missing flags; diagnose eight failure scenarios; order the Week 10 `cviruntime` calls | ~25 min | Completed command lists, corrected flags, filled diagnosis table, ordered API calls and written answers |

Total: about 80 minutes of guided practice. These exercises use only the archived
artifacts and a CPU; no Docker, GPU, board, or download is required.

Solutions (fully executed, with visible outputs):

- `solutions/exercise_1_onnx_op_preprocessing_audit_solution.ipynb`
- `solutions/exercise_2_calibration_tensor_info_analysis_solution.ipynb`
- `solutions/exercise_3_command_sequence_and_fault_diagnosis_solution.ipynb`

The student notebooks contain TODOs, no outputs, and no solutions. Attempt each
exercise before opening its solution.

## Setup

```bash
cd modules/week-09-tpu-mlir-compilation
python -m pip install -r requirements.txt
jupyter lab exercises/exercise_1_onnx_op_preprocessing_audit.ipynb
```

The exercises import `demos/week09_support.py`; they search the current folder and
its parents, so they work whether opened from `exercises/` or the module root. No
absolute paths are hard-coded. The solutions were executed with the course kernel
`coursevenv` (Python 3.12.3, ONNX 1.17.0, NumPy 1.26.4, Pillow 10.2.0).

## Submission instructions

1. Work in your own copy of each student notebook (keep the task text).
2. Complete every cell marked `TODO`, run the notebook top to bottom, and make sure
   the outputs you want graded are saved in the `.ipynb` file.
3. Write your answers in the provided markdown cells (replace `*Your answer:*` and
   `TODO` placeholders). Use full sentences, name the units (bytes, percentage
   points), and distinguish simulator results from on-board measurements.
4. Submit the executed `.ipynb` file(s) as instructed by your instructor (for
   example `exercise_1_onnx_op_preprocessing_audit_<yourname>.ipynb`). Do not submit
   the solution notebooks and do not modify `demos/artifacts/`.
5. Individual work is expected; discussing concepts is fine, but the code, commands,
   and written answers must be your own.

## Self-check

Use the checklist at the end of each notebook; the key checks are:

**Exercise 1 — ONNX audit and preprocessing**

- `onnx.checker.check_model` passes; the audit reports **10 nodes**, **5 operator
  types** (`Conv` ×2, `Relu` ×3, `MaxPool` ×2, `Flatten` ×1, `Gemm` ×2),
  **105,866 parameters**, **423,464 B** of FP32 initializers, **425,503 B** ONNX file,
  and **2,039 B** (+0.48%) metadata overhead; theoretical INT8 weights = 105,866 B.
- MLIR lowering: `top.Conv` with `do_relu = true` absorbs the ReLU; `MaxPool` →
  `top.MaxPool`; `Flatten` → `top.Reshape`; `Gemm` → `top.MatMul`; the MLIR `top.*`
  ops are `Conv`, `Input`, `MatMul`, `MaxPool`, `Reshape`, `Weight`.
- Task 2b names operator-support checks, fixed shapes (no dynamic shapes on CV18xx),
  graph simplification, and held-out/on-board validation.
- `normalization_to_mean_scale(0.1307, 0.3081)` = `(33.3285, 0.012728233)`; values:
  p=0 → −0.4242129, p=128 → +1.2050009, p=255 → +2.8214865; max difference from
  `tinycnn_in_f32.npz` is `0.0` in float32. Wrong `--scale 78.5655` gives range
  −2,618.47 .. 17,415.73.
- Task 4: input `(1,1,28,28)` float32, output `(1,10)`, fixed batch 1; the cvimodel
  expects the normalized tensor (ablation 99.5% vs 94.5%, 5.0 pp drop).

**Exercise 2 — Calibration, tensor info, size/accuracy**

- 8 calibration ops; qscale = threshold / 127. Clipped rows: ReLU1 (4.4593589 <
  4.8708630), MaxPool1 (4.5794709 < 4.8708630), ReLU2 (7.3118972 < 8.5543261).
  Symmetric INT8 zero point = 0.
- `tensor_info`: 13 rows = 8 runtime + 5 ignored packed; runtime qtypes = 7 int8 +
  1 fp32 (`logits_Gemm_f32`, qscale 1.0). Fused groups use qscales 0.036059 and
  0.067357; classifier 0.172265; logits int8 0.151569.
- Size factors: **3.7997×** FP32 ONNX / INT8 cvimodel (73.68% smaller); BF16 **1.9433×**
  larger than INT8; FP32 ONNX / BF16 **1.9552×**; INT8 overhead over raw INT8 weights
  **+6,118 B (5.78%)**; the cvimodel is **4,897 B (4.19%) smaller** than the ORT static QDQ file.
- Accuracy on 2,000 images: FP32 **97.80%** (1,956/2,000), INT8 **97.75%**
  (1,955/2,000), BF16 **97.75%** (1,955/2,000); INT8 extra error at index **950**,
  BF16 at index **1364**; INT8 vs BF16 differ on 2 predictions. Ablation: **99.5%**
  normalized vs **94.5%** raw (5.0 pp drop). Week 8's 98.49% is on 10,000 images, a
  different subset.
- Written answers explain subset differences, justify INT8 shipment, and list the
  on-board measurements still missing.

**Exercise 3 — Commands and diagnosis**

- Commands contain `[[1,1,28,28]]`, `33.3285`, `0.012728233`, `gray`, `calib`, `100`,
  `tinycnn_cali_table`, `INT8`, `cv181x`, `0.85,0.45`, and the correct model names;
  BF16 omits `--calibration_table`.
- Task 2 identifies: wrong scale multiplier (78.5655 vs 0.012728233), wrong processor
  `cv183x` (builds to 111,720 B with platform `cv183x`), missing calibration table,
  uppercase `.JPG` test input (`AssertionError`), and tolerance gaming.
- Task 3 covers cause, evidence, fix, and prevention for all eight scenarios (scale,
  processor, noise calibration 97.35%, `.JPG`, unsupported op, accuracy drop,
  `model_transform.py` command-not-found / `npz_tool.py` import error, container
  DNS/`--network host`).
- Task 4 order: `CVI_NN_RegisterModel` → `CVI_NN_GetInputOutputTensors` →
  `CVI_NN_Forward` → `CVI_NN_CleanupModel`; preprocessing is applied by the host
  before filling `inputs[0].sys_mem`; simulator time is not NPU latency.
