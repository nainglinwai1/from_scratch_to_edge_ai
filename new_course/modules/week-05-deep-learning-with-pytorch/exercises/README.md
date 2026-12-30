# Week 5 Exercises

Three short, formative exercises that practise the tensor, autograd, module, and
training-loop skills from Sessions 1 and 2. Each notebook states its goal, time
estimate, what to submit, and a self-check. Student notebooks contain TODOs and
zero outputs; fully executed solutions live in [`solutions/`](solutions/).

| # | Notebook | Goal | Time | What to submit |
|---|---|---|---|---|
| 1 | `exercise_1_tensors_autograd.ipynb` | Tensor creation/dtypes, indexing, reshape/transpose, hand-written `broadcast_shape`, math/reductions, autograd, accumulation, linear-regression gradient check | ~25–30 min | Completed TODO cells, four reflection answers, self-check prints "All Exercise 1 checks passed." |
| 2 | `exercise_2_nn_module.ipynb` | Define `DigitNet` (101,770 parameters), count parameters, trace forward shapes with hooks, build equivalent `nn.Sequential`, transfer weights, compute FP32 bytes | ~20–25 min | Completed notebook, shape trace, five reflection answers, self-check passes |
| 3 | `exercise_3_training_pipeline.ipynb` | Transforms/loaders, five-step training loop, evaluation loop, confusion matrix, checkpoint save/load, single-image inference, flattening/convolution limitation reflection | ~35–45 min | Executed notebook with ~97.1% accuracy, confusion matrix, inference output, six reflection answers, self-check passes |

Total: about 80–100 minutes of guided practice.

Solutions:

- `solutions/exercise_1_tensors_autograd_solution.ipynb`
- `solutions/exercise_2_nn_module_solution.ipynb`
- `solutions/exercise_3_training_pipeline_solution.ipynb`

The solutions mirror the student notebooks with the TODOs filled in and are
executed with visible outputs. Attempt each exercise before opening its solution.
Running the Exercise 3 solution writes `exercise_3_checkpoint.pt` in its working
directory; that file is not part of the shipped solutions.

## Setup

```bash
cd modules/week-05-deep-learning-with-pytorch
python -m pip install -r requirements.txt
```

- **Exercise 1** needs only Python and PyTorch (no data, no GPU).
- **Exercise 2** needs only Python and PyTorch (no data, no GPU).
- **Exercise 3** loads MNIST through `demos/week05_support.py`. Data resolution
  is the same as the demos: `W05_MNIST_ROOT` → sibling `week5/data` →
  `demos/data/` download. A GPU is optional; CPU works and reaches 97.08%
  instead of 97.07%.

The notebooks find `demos/week05_support.py` whether they are opened from
`exercises/`, `exercises/solutions/`, or the module root; no absolute paths are
hard-coded. Run them top to bottom in Jupyter with the same environment that has
the requirements installed.

## Submission instructions

1. Work in your own copy of each student notebook (keep the original task text).
2. Complete every cell marked `TODO`, run the notebook top to bottom, and make
   sure the outputs you want graded are saved in the `.ipynb` file.
3. Write your answers in the provided markdown cells (replace `...` in
   `*Your answer:*` and complete the prompt). Use full sentences and name units
   where relevant.
4. Submit the executed `.ipynb` file(s) as instructed by your instructor (for
   example named `exercise_1_tensors_autograd_<yourname>.ipynb`). Do not submit
   the solution notebooks.
5. Individual work is expected; discussion of concepts is fine, but the code and
   written answers must be your own.

## Self-check

Use the checklist at the end of each notebook; the key checks are:

**Exercise 1 — Tensor operations and autograd**

- `zeros`: shape `(2, 3)`, dtype `torch.float32`; `arange`: `[0, 2, 4, 6, 8]`;
  `linspace`: `[0.0, 0.25, 0.5, 0.75, 1.0]`; `matrix`: `[[1, 2], [3, 4]]`.
- Indexing: `row_1 = [5, 6, 7, 8, 9]`, `element_2_3 = 13`,
  `column_2 = [2, 7, 12, 17]`, `block = [[7, 8], [12, 13]]`, `over_10` has 9 values
  `11…19`, `last_row = [15, 16, 17, 18, 19]`; `m_copy[0, 0] = -1` while
  `m[0, 0] = 0`.
- `broadcast_shape((3, 1), (1, 4)) == (3, 4)` and
  `broadcast_shape((4, 1, 3), (2, 3)) == (4, 2, 3)`; incompatible shapes raise
  `ValueError`; `grid.shape == (3, 4)`; `standardized == [[-1,-1,-1],[1,1,1]]`.
- `dot_ab == 32.0`; `C == [[20, 23, 26, 29], [56, 68, 80, 92]]`;
  `sum_dim0 == [3, 5, 7]`; `sum_dim1 == [3, 12]`; softmax rows sum to 1.
- Autograd: `grad_x3 = 12.0`, `grad_f = 42.0`, `grad_v = [2, 4, 6]`, accumulation
  `4.0 → 8.0 → 4.0`, `loss_value = 4.0`, `grad_w = -8.0`, `grad_b = -4.0`,
  `w_after = 1.8`, `b_after = 0.4`, `new_loss ≈ 0.4267`.
- All four reflection answers are complete.

**Exercise 2 — Build an `nn.Module` and forward pass**

- `DigitNet` has `Flatten`, `Linear(784, 128)`, `ReLU`, `Linear(128, 10)`;
  `count_parameters(model) == 101,770` (`fc1` 100,480, `fc2` 1,290).
- Shape trace for `(8, 1, 28, 28)`: flatten `(8, 784)` → fc1 `(8, 128)` → ReLU
  `(8, 128)` → fc2 `(8, 10)`.
- `nn.Sequential` has 101,770 parameters; forward `(4, 10)`; keys
  `['1.weight', '1.bias', '3.weight', '3.bias']`; outputs match `DigitNet` after
  weight transfer.
- FP32 weight bytes: `407,080` = 0.407 MB = 0.388 MiB.
- All five reflection answers are complete.

**Exercise 3 — Complete training pipeline**

Reference run on CUDA GPU with seed 42, batch 64, Adam lr 0.001, 3 epochs:

- Data: 60,000 train / 10,000 test; 938 train / 157 test batches; first batch
  `(64, 1, 28, 28)` float32 with labels `(64,)` int64.
- Model: 109,386 parameters; train losses `0.2692, 0.1112, 0.0802`; train
  accuracies `92.06%, 96.62%, 97.56%`.
- Test: loss `0.0933`, accuracy **97.07%** (`9,707/10,000`, 293 errors). On CPU:
  97.08% (`9,708/10,000`, 292 errors); individual matrix cells can differ by several
  images (up to 16 in the documented CPU run), while overall accuracy differs by
  0.01 pp.
- Confusion diagonal (GPU reference): `[962, 1125, 992, 984, 960, 868, 933, 1002,
  922, 959]`; weakest digit 8 (`94.66%`); largest confusion `8 → 3` (20 images).
  On CPU the weakest digit is 9 (`93.46%`); the self-check accepts either 8 or 9.
- Reloaded checkpoint: max absolute logit difference `0.0`; predictions agree.
- Single image index 0: true 7, predicted 7, confidence 99.99%.
- All six reflection answers are complete, including Q6 on why flattening loses spatial
  structure and how convolutions address it (LO8).

## Notes for instructors

- Student notebooks must keep **zero outputs** and `execution_count: null` until
  students run them; the shipped files satisfy this.
- Exercise 2's shape-trace helper is provided in full so students focus on
  `nn.Module`, parameter counts, and `Sequential`; the weight-transfer step
  verifies that both formulations are equivalent.
- Exercise 3's `make_loaders` gives both loaders private seeded generators, so
  iterating the test loader does not advance the global RNG and the reference run
  matches Demo 2 exactly. If students use their own seeding scheme, accuracy may
  differ slightly; grade the method, not exact equality.
- Exercise 3's self-check uses `int(np.argmin(per_class)) in (8, 9)` and an
  accuracy threshold `> 0.96`, so it passes on both GPU and CPU reference runs.
- Solutions were executed with the verified stack; see
  `exercises/solutions/` for the outputs.
