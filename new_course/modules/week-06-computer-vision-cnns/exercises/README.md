# Week 6 Exercises

Three short exercises that practise the arithmetic and workflow behind the CIFAR-10 CNN. Each notebook states its goal, time estimate, what to submit, and a self-check. Fully executed solutions live in [`solutions/`](solutions/).

| # | Notebook | Goal | Time | What to submit |
|---|---|---|---|---|
| 1 | `exercise_1_convolutions_by_hand.ipynb` | Implement the output-size formula, a 5×5 convolution by hand, manual 2×2 max pooling, and the seven-layer parameter table; answer four reflection questions | ~20 min | Completed TODO cells, printed tables, written answers in Task 5 |
| 2 | `exercise_2_build_cnn_and_count_parameters.ipynb` | Implement `SmallCNN` as an `nn.Module`, trace every shape, count parameters twice (PyTorch and by hand), compare with an MLP, and compute a no-pool variant | ~25 min | Completed TODO cells, shape trace, parameter tables, written answers in Task 5 |
| 3 | `exercise_3_evaluate_and_infer.ipynb` | Load the shipped `cifar10_cnn.pth`, evaluate it on the 10,000-image test set, build the confusion matrix, find top confused pairs, compute per-class recall, capture feature maps, and run inference on `sample_image.jpg` | ~35 min | Completed TODO cells, printed metrics and tables, written answers in Task 7 |

Total: about 80 minutes of practice.

Solutions:

- `solutions/exercise_1_convolutions_by_hand_solution.ipynb`
- `solutions/exercise_2_build_cnn_and_count_parameters_solution.ipynb`
- `solutions/exercise_3_evaluate_and_infer_solution.ipynb`

The solutions mirror the student notebooks with the TODOs filled in and are executed with visible outputs. Attempt each exercise before opening its solution.

## Setup

```bash
cd modules/week-06-computer-vision-cnns
python -m pip install -r requirements.txt
```

- **Exercise 1** needs only NumPy and PyTorch; no data, GPU, or checkpoint.
- **Exercise 2** needs only PyTorch; no data, GPU, or checkpoint.
- **Exercise 3** needs `demos/artifacts/cifar10_cnn.pth` and the CIFAR-10 test split. The notebook imports `demos/week06_support.py`, which resolves data via `W06_DATA_ROOT` → repo-local cache → download into `demos/data/`. If the checkpoint is missing, run `demos/week06_demo_2_train_cifar10_cnn.ipynb` first.

The notebooks find `demos/week06_support.py` whether they are opened from `exercises/` or from the module root; no absolute paths are hard-coded. Run them top to bottom in Jupyter with the same environment that has the requirements installed. Exercise 3 runs on CPU (a few seconds to tens of seconds) and on GPU.

## Submission instructions

1. Work in your own copy of each student notebook (keep the original task text).
2. Complete every cell marked `TODO`, run the notebook top to bottom, and make sure the outputs you want graded are saved in the `.ipynb` file.
3. Write your answers in the provided markdown cells (replace `*Your answer:*` and the placeholders). Use full sentences and show arithmetic where asked.
4. Submit the executed `.ipynb` file(s) as instructed by your instructor (for example named `exercise_1_<yourname>.ipynb`). Do not submit the solution notebooks and do not modify anything under `demos/artifacts/`.
5. Individual work is expected; discussion of concepts is fine, but the code and written answers must be your own.

## Self-check

Use the checklist at the end of each notebook; the key checks are:

**Exercise 1 — Convolutions by hand**

- `conv_output_size` returns: `(32,3,1,1) → 32`, `(32,3,0,1) → 30`, `(32,3,1,2) → 16`, `(32,5,2,1) → 32`, `(64,3,1,2) → 32`, `(32,3,2,2) → 17`.
- `convolve_2d` returns `[[0, 0, 0], [-2, -2, 3], [0, -3, 0]]` and matches `F.conv2d`; the centre-cell arithmetic sums to −2.
- `max_pool_2x2` returns `[[6, 4], [4, 8]]` and matches `F.max_pool2d`; average pooling gives `[[3.75, 1.75], [1.75, 5.75]]`.
- The parameter table has seven rows and totals **666,538**: 896; 9,248; 18,496; 36,928; 73,856; 524,544; 2,570.
- Task 5 answers: 64×64 with k=5, p=2, s=2 → 32×32; padding=1 makes 34×34 so the 3×3 kernel preserves 32×32; pooling has zero parameters and loses location; `fc1` has the most parameters because dense layers scale as `fan_in × fan_out`, while convolutions share weights.

**Exercise 2 — Build and count**

- `SmallCNN` accepts `(1, 3, 32, 32)` and returns `(1, 10)`; `trace_shapes` prints every layer in order and ends at `(1, 10)`.
- Layer counts: conv1 448, conv2 4,640, conv3 18,496, fc1 65,600, fc2 650; **total 89,834**, matching the manual formula total.
- MLP 3,072 → 512 → 10 has **1,578,506** parameters; MLP / CNN ratio **17.57×**.
- No-pool variant: flatten **4,096**, new `fc1` **262,208**, new total **286,442** (increase 196,608).
- Task 5.2: a 64×64 input gives a 64×8×8 = 4,096 flatten vector, which fails against `Linear(1024, 64)`; `fc1` would need 4,096 inputs.

**Exercise 3 — Evaluate and infer**

- `evaluate_model` returns test loss **0.6487** and accuracy **0.7766** (77.66%, 7,766 correct); the confusion-matrix diagonal sums to 7,766.
- `collect_predictions` returns 10,000 targets, 10,000 predictions, and a `(10000, 10)` probability matrix whose rows sum to 1.
- `top_confused_pairs` (k=5): dog → cat 143, cat → bird 120, cat → dog 105, dog → bird 103, airplane → bird 102.
- Per-class recall matches `classification_report`; worst **cat 0.575**, best **ship 0.897**.
- `capture_features` returns `(1, 32, 32, 32)` for `features[3]` and `(1, 128, 8, 8)` for `features[11]`; hooks are removed.
- `predict_top_k` returns airplane 89.85%, ship 5.64%, bird 2.11% for `sample_image.jpg`.
- Task 7 answers name the numbers (cat recall 0.575 vs precision 0.673; 120 cats → bird, 105 cats → dog; 143 dogs → cat) and explain preprocessing parity and hierarchy.

## Notes

- The student notebooks contain no outputs and no worked answers; the solution notebooks are fully executed.
- Exercise 3 uses the shipped checkpoint; its results match `demos/artifacts/metrics.json`. If you retrain with Demo 2, the checkpoint is overwritten and the numbers should reproduce on the verified stack (seed 42).
- If CIFAR-10 is not available, set `W06_DATA_ROOT` to a torchvision root containing `cifar-10-batches-py/`, or let the helper download it into `demos/data/`.
