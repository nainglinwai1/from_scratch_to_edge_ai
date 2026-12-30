# Week 8 Exercises

Three short, formative exercises that practise the arithmetic and measurements behind model
optimization. Each notebook states its goal, time estimate, what to submit, and a self-check.
Fully executed solutions live in [`solutions/`](solutions/).

| # | Notebook | Goal | Time | What to submit |
|---|---|---|---|---|
| 1 | `exercise_1_model_budget.ipynb` | Compute parameter memory (FP32/FP16/INT8, bytes/MB/MiB) and conv MACs/FLOPs for TinyCNN, the Week 6 CNN, and a 30M detector; decide what fits in the 256 MiB LicheeRV Nano (vendor label "256 MB") | ~20 min | Completed TODO cells, printed memory/FLOPs tables, written answer to Task 4 |
| 2 | `exercise_2_affine_quantization.ipynb` | Implement `quantize_affine`, `dequantize_affine`, and `quantize_symmetric` in NumPy; derive scale/zero point; measure rounding error for uint8 and symmetric int8 | ~25 min | Working functions, two printed error tables, answers to 3 reflection questions |
| 3 | `exercise_3_pruning.ipynb` | Prune 50% of TinyCNN's conv weights with L1 unstructured pruning; measure conv sparsity, accuracy without fine-tuning, and saved checkpoint bytes before/after | ~25 min | Completed helper, printed sparsity/accuracy/size measurements, answers to 3 reflection questions |

Total: about 70 minutes of guided practice.

Solutions:

- `solutions/exercise_1_model_budget_solution.ipynb`
- `solutions/exercise_2_affine_quantization_solution.ipynb`
- `solutions/exercise_3_pruning_solution.ipynb`

The solutions mirror the student notebooks with the TODOs filled in and are executed with visible
outputs. Attempt each exercise before opening its solution.

## Setup

```bash
cd modules/week-08-model-optimization
python -m pip install -r requirements.txt
```

- **Exercise 1** needs only Python (no data, GPU, or downloads).
- **Exercise 2** needs only NumPy.
- **Exercise 3** loads the shipped checkpoint `demos/artifacts/tinycnn_mnist_fp32.pt` (retrained
  automatically if missing) and MNIST. Data resolution is the same as the demos:
  `W08_MNIST_ROOT` -> sibling `week5/data` -> download to `demos/data/`.

The notebooks find `demos/week08_support.py` whether they are opened from `exercises/` or from the
module root; no absolute paths are hard-coded. Run them top to bottom in Jupyter with the same
environment that has the requirements installed.

## Submission instructions

1. Work in your own copy of each student notebook (keep the original task text).
2. Complete every cell marked `TODO`, run the notebook top to bottom, and make sure the outputs
   you want graded are saved in the `.ipynb` file.
3. Write your answers in the provided markdown cells (replace `*Your answer:* ...` and the
   placeholders). Use full sentences and name the units (MB vs MiB, ms, percentage points).
4. Submit the executed `.ipynb` file(s) as instructed by your instructor (for example named
   `exercise_1_model_budget_<yourname>.ipynb`). Do not submit the solution notebooks and do not
   modify anything under `demos/artifacts/`.
5. Individual work is expected; discussion of concepts is fine, but the code and written answers
   must be your own.

## Self-check

Use the checklist at the end of each notebook; the key checks are:

**Exercise 1 — Model budget**

- `weight_bytes` returns an integer; `weight_bytes(105_866, 32)` is 423,464 bytes (0.423 MB =
  0.404 MiB).
- The table has 9 rows with parameters, bytes, decimal MB, and binary MiB, all clearly labelled.
- `conv_macs(16, 32, 14, 14)` = 903,168 MACs and `conv_flops(...)` = 1,806,336 FLOPs (≈ 1.81
  MFLOPs); the `3 -> 16` at `32x32` layer gives 442,368 MACs and 884,736 FLOPs (≈ 0.88 MFLOPs).
- The Task 4 answer says which models fit, what changes the verdict for the 30M model, and lists
  at least three memory consumers besides weights (activations, OS, runtime, I/O buffers, ...).

**Exercise 2 — Affine quantization**

- Unsigned uint8 over `[-1.0, 2.0]`: `s = 3/255 ≈ 0.0117647`, `z = 85`; the halfway value
  `x = -0.90` (`-0.90/s = -76.5`) quantizes to `q = 8` with round-half-away-from-zero rounding;
  `x = 2.00` maps to `q = 255` with zero error; every error satisfies `|error| <= s/2`.
- Symmetric int8 over `[-0.5, 0.5]`: `s = 0.5/127 ≈ 0.00393701`, `z = 0`; `x = 0.50` maps to
  `q = 127` with zero error.
- All three reflection questions are answered in full sentences.

**Exercise 3 — Pruning and sparsity**

- Both `features.0` and `features.3` are pruned with `l1_unstructured(..., amount=0.5)` and then
  baked with `prune.remove`.
- Each conv layer reports 50% zeros; combined conv sparsity is 50.00%; overall parameter sparsity
  is about 2.24% (the linear layers are not pruned).
- Accuracy is reported before and after pruning on the same 2,000-image test subset, with the
  change in percentage points.
- State-dict bytes before and after baking are printed and equal (dense zeros still cost 4 bytes
  each); the reflection answers explain dense storage vs sparse formats, why sparse zeros do not
  speed up dense hardware, and structured vs unstructured pruning.
