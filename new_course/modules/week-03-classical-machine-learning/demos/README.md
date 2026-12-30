# Week 3 Demos — Data preparation, first models, and honest evaluation

These two demo notebooks build the Week 3 reference workflow on
`student_performance_dataset.csv`:

```text
raw CSV -> derive targets -> stratified split -> impute/encode/scale on train only
  -> Demo 1: four first models + new-student prediction
  -> Demo 2: train/validation comparison -> overfitting diagnosis -> CV -> calibration/subgroup checks -> final test estimate
```

Everything runs on CPU; no GPU or board is needed. All artifacts are shipped already
generated, so the notebooks can be read without rerunning first.

## Files

| File | What it does |
|---|---|
| `week03_support.py` | Shared helper module: constants (`SEED=42`), data loading, target/feature derivation, stratified splits, fitted preprocessor (`fit_preprocessor`/`transform_features`), classification and regression metric dictionaries, and artifact paths |
| `data/student_performance_dataset.csv` | Copy of the course practice dataset (350 rows; identical to the Week 3 source CSV) |
| `week03_demo_1_data_prep_models.ipynb` | Load/inspect, derive `Pass` and `Sleep_Pattern`, split, impute, one-hot encode, scale, fit logistic regression, KNN, decision tree, and linear regression; predict a new student; save `session1_results.json` and `study_hours_vs_score.png` |
| `week03_demo_2_evaluation_project.ipynb` | Train/validation split, validation comparison, tree-depth curve, regression validation table, 5-fold CV, final test evaluation, calibration and subgroup checks, confusion matrix and actual-vs-predicted figures; save `session2_results.json` |
| `artifacts/` | Executed outputs: four PNG figures and two JSON summaries (see [Artifacts](#artifacts)) |

## Setup

```bash
cd modules/week-03-classical-machine-learning
python -m pip install -r requirements.txt
```

Tested stack: Python 3.12, scikit-learn 1.9.0, pandas 3.0.5, NumPy 1.26.4,
Matplotlib 3.10.9. No GPU is required. Install the requirements into the same Python
environment as the Jupyter kernel you use. If you use a dedicated environment, register
it once:

```bash
python -m ipykernel install --user --name w03venv --display-name "W03 venv"
```

## Data handling

The dataset is shipped at `demos/data/student_performance_dataset.csv`; no downloads
are needed. It has 350 rows and six numeric columns:

```text
Study_Hours, Attendance_Percentage, Previous_Exam_Scores,
Assignment_Completion, Sleep_Hours, Final_Exam_Score
```

There are 10 missing cells (5 in `Study_Hours`, 5 in `Attendance_Percentage`). Models
use the four numeric features in `NUM_COLS` (`Study_Hours`, `Attendance_Percentage`,
`Previous_Exam_Scores`, `Assignment_Completion`) plus two `Sleep_Pattern` indicators;
raw `Sleep_Hours` is banded into `Sleep_Pattern` and not used directly in `X`. The
helpers derive:

- `Pass = 1` when `Final_Exam_Score >= 70`, else `0` (196 pass, 154 not pass);
- `Sleep_Pattern`: `Short` (< 6 h), `Typical` (6–8 h inclusive), `Long` (> 8 h)
  (81 / 180 / 89).

The test split is never used for imputation, encoding, scaling, or model selection.
Session 1 computes preview scores on the same test rows; that peek spends the holdout
(in a real project you would set aside fresh test data before a final estimate), and
Session 2 states this caveat wherever the test result appears.

## How to run

Recommended: open Jupyter Lab from the module root and run the notebooks top to bottom.

```bash
cd modules/week-03-classical-machine-learning
jupyter lab demos/week03_demo_1_data_prep_models.ipynb
```

Run order:

1. `demos/week03_demo_1_data_prep_models.ipynb` — Session 1 workflow; writes
   `artifacts/session1_results.json` and `artifacts/study_hours_vs_score.png`.
2. `demos/week03_demo_2_evaluation_project.ipynb` — Session 2 workflow; writes
   `artifacts/session2_results.json`, `confusion_matrix.png`, `tree_depth_curve.png`,
   and `actual_vs_predicted.png`.

Headless execution (optional; run from the `demos/` directory or pass the kernel name
that has the requirements installed):

```bash
jupyter nbconvert --to notebook --execute demos/week03_demo_1_data_prep_models.ipynb --inplace
jupyter nbconvert --to notebook --execute demos/week03_demo_2_evaluation_project.ipynb --inplace
```

The notebooks also find `demos/week03_support.py` and the data when opened from the
module root. In the reference environment they were executed with the `coursevenv`
kernel.

## Expected runtime

Measured on the reference laptop (CPU, Python 3.12, scikit-learn 1.9.0):

| Step | Runtime |
|---|---|
| Demo 1 (shipped data, CPU) | about 1.5 s of notebook execution (allow a few seconds for kernel startup) |
| Demo 2 (shipped data, CPU) | about 1.8 s of notebook execution (allow a few seconds for kernel startup) |

The runtime is dominated by plotting and notebook overhead, not by model fitting. Values are from the reference laptop and will vary with hardware.

## Expected outputs

Verified reference run (`SEED = 42`), stratified splits 280 train / 70 test and
196 train / 84 validation. The full machine-readable records are in
`artifacts/session1_results.json` and `artifacts/session2_results.json`.

**Demo 1 (Session 1 preview, 280 train / 70 test):**

| Output | Value |
|---|---|
| Dataset | 350 rows × 6 raw columns; 10 missing cells |
| Targets | 196 pass / 154 not pass; 81 Short / 180 Typical / 89 Long |
| Split sizes | 280 train (157 pass) / 70 test (39 pass) |
| Training medians | Study 5.6, Attendance 75.2, Previous 67.5, Assignment 51.75 |
| Encoded columns | `Sleep_Pattern_Short`, `Sleep_Pattern_Typical` |
| Feature matrices | 280 × 6 and 70 × 6 |
| Logistic regression | train 83.57%, test 90.00% |
| KNN (k=5) | train 86.43%, test 85.71% |
| Decision tree (max_depth=3) | train 82.86%, test 91.43%; depth 3, 8 leaves |
| Linear regression | train R² 0.833; test R² 0.874, MAE 3.504, RMSE 4.313 |
| New student | linear 91.98; logistic P(Pass) 0.9994; KNN 1.0000; tree 0.9710 |

**Demo 2 (Session 2, validation and final test):**

| Output | Value |
|---|---|
| Train part / validation / test | 196 / 84 / 70 rows; pass 110 / 47 / 39 |
| Validation comparison | logistic 88.10%, KNN k=5 72.62%, KNN k=7 71.43%, tree depth 3 73.81%, unlimited tree 70.24% (train 100.00%) |
| Tree depth curve | train 73.47% at depth 1 → 100.00% at depth 8–unlimited; validation 67.86–73.81% |
| Regression validation | linear val R² 0.765, MAE 3.645; unlimited tree train R² 1.000, val R² 0.486 |
| 5-fold CV | folds 80.36%, 87.50%, 83.93%, 82.14%, 82.14%; mean 83.21% ± 2.42 pp |
| Final classifier test | cm `[[29, 2], [5, 34]]`; accuracy 90.00%, precision 94.44%, recall 87.18%, specificity 93.55%, F1 90.67% |
| Flipped positive class | precision 85.29%, recall 93.55%, F1 89.23% |
| Validation depth-3 tree importances (196 rows) | Study 0.3937, Assignment 0.2262, Attendance 0.2041, Previous 0.1609, Sleep_Short 0.0151, Sleep_Typical 0.0000 |
| Subgroup check (`Sleep_Pattern`, test) | Long n=13 precision 100.00%/recall 85.71%; Short n=19 90.91%/83.33%; Typical n=38 94.74%/90.00% |
| Calibration bins (test) | 0.8–1.0: n=26, mean predicted 0.942, observed pass 96.15%; 0.4–0.6: n=7, 0.510 vs 85.71% |
| Final regression test | MAE 3.504, MSE 18.605, RMSE 4.313, R² 0.874; mean baseline MAE 9.781 |

### Note on the reference numbers

Accuracy, splits, and metrics reproduce from `SEED = 42` and the shipped data. The
Session 1 test scores are a teaching preview, not a model-selection result; no
imputation, encoding, scaling, or model selection uses the test rows, but looking at
their scores spends the holdout. Session 2 uses the validation split for choices and
reports one final test estimate with that caveat; a real project would set aside fresh
test data. Your numbers will differ if you change the seed, split ratio, features, or
model settings; report what you measure.

## Artifacts

| File | Size (bytes) | Description |
|---|---:|---|
| `artifacts/study_hours_vs_score.png` | 121,740 | Scatter of study hours vs final score for 345 complete pairs with a one-feature linear fit; correlation 0.636 |
| `artifacts/confusion_matrix.png` | 47,508 | Labelled 2×2 confusion matrix for the final logistic regression on the 70 test students |
| `artifacts/tree_depth_curve.png` | 72,482 | Training vs validation accuracy by decision-tree depth (196 train, 84 validation) |
| `artifacts/actual_vs_predicted.png` | 70,400 | Actual vs predicted final exam scores for the 70 test students with the perfect-prediction line; R² 0.874 |
| `artifacts/session1_results.json` | 4,143 | Session 1 split, preprocessing, preview metrics, coefficients, new-student predictions |
| `artifacts/session2_results.json` | 8,803 | Session 2 validation comparison, depth curves, CV folds, validation tree importances, final test metrics, confusion matrix, subgroup check, calibration bins, regression metrics |

The sizes above are the files in this repository; rerunning a notebook may change
timestamps or tiny layout bytes.

## Notes and troubleshooting

- **Matplotlib warning:** the reference environment emits an unrelated
  `Unable to import Axes3D` warning when Matplotlib is imported. The demo setup
  filters that specific message before importing `matplotlib`; it does not affect the
  plots.
- **Kernel mismatch:** `ModuleNotFoundError: sklearn` in Jupyter means the kernel is not
  the environment where `requirements.txt` was installed. Select the right kernel or
  install the requirements in that environment.
- **NaN or string errors:** check that imputation and encoding were fitted on training
  rows only and applied to validation/test; the demo helper `fit_preprocessor` and
  `transform_features` show the intended order.
- **`FileNotFoundError`:** run the notebook from `demos/` or the module root; the setup
  cell searches the current folder and its parents for `demos/data/`.
- **Results differ from the table:** confirm `SEED = 42`, the 80/20 and 70/30
  stratified splits, `drop="first"` one-hot encoding, and scaling fitted on training
  rows only. Do not tune the seed to match the reference.
- **The plots cannot be found in the notebook:** they are saved to `demos/artifacts/`;
  the notebook also displays them inline.

## Related

- `lessons/session-1.md`, `lessons/session-2.md` — full explanations and worked arithmetic
- `instructor-guide.md` §5–6 — teaching notes, demo specification, reference results
- `exercises/` — three practice notebooks and fully executed solutions
- `slides/` — Session 1 and Session 2 decks, including the artifact figures
