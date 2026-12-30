# Week 3 Exercises

Three short, formative exercises that practise the Week 3 workflow: preparing tabular
data without leakage, fitting and comparing the four first models, and computing
metrics and diagnosing overfitting. Each notebook states its goal, time estimate, what
to submit, and a self-check. Fully executed solutions live in [`solutions/`](solutions/).

| # | Notebook | Goal | Time | What to submit |
|---|---|---|---:|---|
| 1 | `exercise_1_data_prep_encoding_split.ipynb` | Load/inspect the dataset; derive `Pass` and `Sleep_Pattern`; make a stratified train/test split; impute missing values, one-hot encode the category, and scale features using training rows only; explain leakage | ~25 min | Completed TODO cells, printed shapes/medians/encoded columns, written Task 6 answer |
| 2 | `exercise_2_model_fitting_comparison.ipynb` | Fit logistic regression, KNN (k=5), a depth-3 decision tree, and linear regression; compare quick scores; predict a new student; reflect on why one test-split ranking is not enough | ~30 min | Fitted models, printed accuracy/R²/MAE/RMSE, completed comparison table, written Task 6 reflection |
| 3 | `exercise_3_metrics_overfitting.ipynb` | Compute accuracy, precision, recall, specificity, F1, MAE, MSE, RMSE, and R² by hand; verify with scikit-learn; run a depth-1/3/unlimited tree experiment; diagnose under/overfitting; explain a fairness check and human-review safeguard | ~30 min | Working metric functions, verified outputs, tree table, written Tasks 3–5 answers |

Total: about 85 minutes of practice, spread across homework and guided lab time.

Solutions (do not open until you have attempted the student notebook):

- `solutions/exercise_1_data_prep_encoding_split_solution.ipynb`
- `solutions/exercise_2_model_fitting_comparison_solution.ipynb`
- `solutions/exercise_3_metrics_overfitting_solution.ipynb`

## Setup

```bash
cd modules/week-03-classical-machine-learning
python -m pip install -r requirements.txt
```

- **Exercise 1** needs only the shipped dataset and scikit-learn; it does not import
  the demo helper, so you implement the preparation steps yourself.
- **Exercises 2 and 3** use the course helper `demos/week03_support.py` for data
  loading, the same splits as Demo 1, and preprocessing. Attempt Exercise 1 first; the
  helper contains a reference version of that pipeline.
- No downloads, GPU, or board are needed. The notebooks find the data and helper
  whether they are opened from `exercises/`, `exercises/solutions/`, or the module
  root; no absolute paths are hard-coded.

## Student notebook rules

- Student notebooks have **zero outputs** and `execution_count: null` until you run
  them. Replace each `raise NotImplementedError(...)` and `TODO` comment with your own
  code.
- Do not edit the task descriptions or the provided setup cells.
- Run each notebook top to bottom after completing it; save the outputs in your copy.
- Use `SEED = 42` where a random state is requested.

## Submission instructions

1. Work in your own copy of each student notebook; keep the original task text.
2. Complete every `TODO` cell, run the notebook top to bottom, and make sure the outputs
   you want graded are saved in the `.ipynb` file.
3. Write your answers in the provided markdown cells, in full sentences. Use the units
   and terminology from the lessons (percentage points, exam points, data leakage,
   overfitting, underfitting).
4. Submit the executed `.ipynb` files as instructed by your instructor, for example
   named `exercise_1_data_prep_encoding_split_<yourname>.ipynb`. Do not submit the
   solution notebooks and do not modify `demos/artifacts/`.
5. Individual work is expected; discussing concepts is fine, but the code and written
   answers must be your own.

## Self-check

Use the checklist at the end of each notebook. The key checks are qualitative here so
you can verify your own work without copying answers from the solutions:

**Exercise 1 — Data preparation**

- The dataset inspection prints the shape, columns, missing counts per column, and
  total missing cells; `Pass` and `Sleep_Pattern` counts are printed.
- The split uses `test_size=0.2`, `random_state=42`, and `stratify=df["Pass"]`; the
  training and test sizes add up to the full dataset, and both pass rates are close.
- The imputer, encoder, and scaler are fitted on training rows only; both prepared
  numeric frames have zero missing values.
- The encoded columns are consistent between train and test, and the feature matrix
  has one row per student and the expected number of columns.
- Task 6 explains data leakage and why test information must not influence training
  statistics.

**Exercise 2 — Model fitting comparison**

- Logistic regression and KNN use scaled features; the decision tree and linear
  regression use unscaled features.
- All three classifiers print training and test accuracy; linear regression prints
  training R², test R², test MAE, and test RMSE with units.
- The new-student row is transformed with the fitted preprocessor, and all four models
  produce a prediction.
- The comparison table is filled, and the reflection explains why the highest test
  accuracy on one split does not prove a model is best (mention validation, split
  noise, simplicity/interpretability).

**Exercise 3 — Metrics and overfitting**

- `manual_classification_metrics` returns accuracy, precision, recall, specificity, and
  F1; the manual values match the scikit-learn verification (same confusion matrix).
- `manual_regression_metrics` returns MAE, MSE, RMSE, R², SSE, and SST; the manual
  values match scikit-learn.
- The tree table has three rows (depth 1, 3, None) with training accuracy, validation
  accuracy, and the gap in percentage points.
- The diagnosis identifies an underfitting setting (low train and validation, small
  gap) and an overfitting setting (very high train, lower validation, large gap), with
  numbers as evidence, and names a valid remedy.
- Task 4 explains why 100% training accuracy is not sufficient and why comparing
  training with validation matters.
- Task 5 names a fairness check, a human-review safeguard, and why this dataset
  cannot support a full demographic fairness audit.
