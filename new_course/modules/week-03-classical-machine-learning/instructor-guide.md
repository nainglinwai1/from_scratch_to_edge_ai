# Week 3 Instructor Guide — Classical Machine Learning

**Course:** From Scratch to Edge AI
**Week:** 3 of 12
**Format:** 2 sessions × 105 minutes (planned for 90–120 min slots)
**Audience:** Students who completed Weeks 1–2 (Python, NumPy, Pandas, Matplotlib)
**Hardware needed this week:** Laptop or Google Colab. CPU only; no GPU and no
LicheeRV Nano board required.
**Primary demo files:** `demos/week03_demo_1_data_prep_models.ipynb`,
`demos/week03_demo_2_evaluation_project.ipynb`
**Reference runs:** `demos/artifacts/session1_results.json`,
`demos/artifacts/session2_results.json`

---

## 1. At a glance

| Item | Detail |
|---|---|
| Central task | Frame, prepare, fit, and honestly evaluate classical ML models on tabular student-performance data |
| Dataset | `student_performance_dataset.csv`: 350 rows, 5 numeric features + 1 numeric target, 10 missing cells; models use the four numeric features in `NUM_COLS` plus two `Sleep_Pattern` indicators (raw `Sleep_Hours` is not used directly) |
| Derived columns | `Pass = (Final_Exam_Score >= 70)` (196 pass / 154 not pass); `Sleep_Pattern` bands (81 Short / 180 Typical / 89 Long) |
| Verified stack | Python 3.12, scikit-learn 1.9.0, pandas 3.0.5, NumPy 1.26.4, Matplotlib 3.10.9 |
| Reference splits | 280 train / 70 test (stratified); 196 train / 84 validation inside the training rows |
| Reference classifiers | Logistic regression selected on validation 88.10%; KNN k=5 72.62%; KNN k=7 71.43%; tree depth 3 73.81%; unlimited tree 70.24% (train 100.00%) |
| Reference final test (logistic regression) | Accuracy 90.00% (63/70), precision 94.44%, recall 87.18%, specificity 93.55%, F1 90.67%; confusion matrix `[[29, 2], [5, 34]]`; majority baseline 55.71% |
| Reference regression (test) | MAE 3.504 points, MSE 18.605 points², RMSE 4.313 points, R² 0.874; mean-baseline MAE 9.781 points |
| Cross-validation | 5-fold logistic regression: 83.21% ± 2.42 pp (80.36, 87.50, 83.93, 82.14, 82.14) |
| Key tools | `train_test_split`, `SimpleImputer`, `OneHotEncoder`, `StandardScaler`, `LogisticRegression`, `KNeighborsClassifier`, `DecisionTreeClassifier`, `LinearRegression`, `accuracy_score`, `precision_score`, `recall_score`, `f1_score`, `confusion_matrix`, `mean_absolute_error`, `mean_squared_error`, `r2_score`, `StratifiedKFold` |
| Assessment evidence | Exercises 1–3; 30-point quiz; 20-point Applied Machine Learning Report |
| Bridge | Week 4 builds neural networks from scratch; the same features/labels, fitting, overfitting, and held-out evaluation vocabulary applies |

### The one-sentence takeaway

> **Learn the pattern, not the training rows — and prove it on data the model has never
> seen.**

Repeat this sentence at the start and end of both sessions. Every formula, demo, and
exercise should connect back to it.

---

## 2. Learning objectives and evidence

| # | Objective | Evidence in module | Instructor checks for |
|---|---|---|---|
| LO1 | Distinguish supervised vs unsupervised and classification vs regression; identify features/labels | Lesson 1 §2; Demo 1; Quiz A1, A2, B1 | Correct task framing; target is not in `X`; can name features and label for the dataset |
| LO2 | Prepare data without leakage: missing values, encoding, splits, scaling | Lesson 1 §3; Exercise 1; Quiz A3–A5, B2; Assignment Criterion 1 | Split before transforms; imputer/encoder/scaler fitted on training rows only; consistent columns; fixed seed |
| LO3 | Fit/predict with logistic regression, KNN, decision tree, linear regression | Lesson 1 §4–5; Demo 1; Exercise 2; Quiz A6, A7, B3; Assignment Criterion 2 | Correct task/model pairing; scaled features for KNN/logistic; unscaled for tree; X 2D, y 1D |
| LO4 | Compute/interp accuracy, precision, recall, F1, confusion matrix | Lesson 2 §2; Demo 2; Exercise 3 Task 1; Quiz A9, B4, C1; Assignment Criterion 3 | Confusion matrix labels; positive class stated; formulas correct; accuracy vs baseline; imbalance caveat |
| LO5 | Compute/interp MAE, MSE, RMSE, R² | Lesson 2 §3; Demo 2; Exercise 3 Task 2; Quiz A10, C2; Assignment Criterion 3 | Units (points, points²); RMSE = √MSE; R² relative to mean; baseline comparison |
| LO6 | Diagnose over/underfitting; use train/validation/test correctly | Lesson 2 §4–5; Demo 2; Exercise 3 Task 3; Quiz A8, B5; Assignment Criterion 4 | Validation used for choices; test reported once after validation with the Session 1 preview caveat; train–validation gap computed; underfit vs overfit distinguished; remedy named |
| LO7 | End-to-end mini-project with honest evaluation | Lesson 2 §6; Demo 2; Assignment Criterion 2–4 | Full workflow from raw CSV to final test; one chosen model refit on all training rows; no test tuning |
| LO8 | Report responsibly: limitations, no causal overclaims, fairness/human review | Lesson 2 §6.4, §7; Exercise 3 Task 5; case study; Quiz B4; Assignment Criterion 4 + report | 2–3 specific limitations; association vs causation; explicit fairness check; explicit human-review statement; calibration; Tools used disclosure |

A student who only runs the demo notebooks has not met the objectives. Ask them to
explain *why* each step exists and to interpret their own metrics with uncertainty.

---

## 3. Session 1 plan (105 minutes) — From data to a first model

| Time | Section | Content | Instructor action | Materials |
|---|---|---|---|---|
| 0:00–0:05 | 1. Welcome & roadmap | Week 2 → Week 3 → Week 4; LOs 1–3; agenda | State takeaway; show roadmap and break time | Slides 1–3 |
| 0:05–0:18 | 2. What ML is | Traditional programming vs ML; supervised vs unsupervised; classification vs regression; features/labels; Checkpoint 1 | Ask for examples; annotate X/y shapes on slide; reveal Checkpoint 1 answers | Slides 4–8 |
| 0:18–0:36 | 3. Data preparation | Split first; then missing values and median imputation; one-hot encoding and dummy trap; scaling; Checkpoint 2 | Work split counts and medians on slide; compare 75.2 vs 74.6; reveal leak answers | Slides 9–14 |
| 0:36–0:47 | 4. scikit-learn & logistic regression | `fit`/`predict`; sigmoid; odds ratios; first fit/predict preview | Walk code; explain coefficient scale; warn test preview is not selection | Slides 15–17 |
| 0:47–0:57 | Break | — | — | — |
| 0:57–1:09 | 5. Three more models | KNN; decision tree; linear regression | Explain KNN vote and scaling; tree depth; linear units | Slides 18–20 |
| 1:09–1:24 | 6. Comparison, prediction, and Demo 1 | Four-model comparison; new-student outputs; guided demo walkthrough; preview table | Read comparison table; read 91.98 and 99.94%; walk Demo 1; ask “should we ship the tree?” | Slides 21–23; Demo 1 |
| 1:24–1:37 | 7. Checkpoint, misconceptions, summary | Checkpoint 3; six misconceptions; summary | Reveal Checkpoint 3; discuss tempting errors; repeat takeaway | Slides 24–26 |
| 1:37–1:45 | 8. Homework & preview | Exercises 1–2; Session 2 preview; exit ticket | Assign work; collect exit ticket | Slide 27 |

### Session 1 teaching notes

- **Set up the preview trap deliberately.** Session 1's test scores are a preview; the
  tree is one student ahead of logistic regression. Do not let students conclude the
  tree is best. State the preview caveat: no preprocessing or selection uses test rows,
  but looking at their scores spends the holdout; a real project would set aside fresh
  test data before a final estimate. Session 2 resolves model selection with a
  validation split and reports one test estimate with that caveat. If a student asks
  “which model wins?”, answer: “We have not earned an answer yet.”
- **Make leakage concrete.** Use the attendance median: 75.2 on the training rows vs
  74.6 on all rows. The difference is small, but the principle is not: test rows must
  not influence training-time statistics. Have students find the leak in Checkpoint 2.
- **Use the scaling example.** Two rows from the data differ by 12.5 previous-score
  points; that difference contributes 156.25 of 200.14 squared distance, so it
  dominates. After scaling by training standard deviations, study hours contribute
  most. This is why KNN needs scaling and trees do not.
- **Be precise about logistic regression.** It is classification. Coefficients are
  log-odds on standardised features; exponentiating gives odds ratios. Study_Hours has
  coefficient 2.135 and odds ratio 8.457: one training SD (2.62 h) multiplies fitted
  odds by about 8.5, holding other features fixed. This is an association, not a causal
  effect.
- **Linear regression units.** Coefficients are exam points per unit: +2.64 per study
  hour, +0.29 per attendance point, +0.32 per previous-score point, +0.08 per
  assignment-completion point, and −1.71 for `Sleep_Pattern_Short` relative to the
  `Long` baseline. The new-student prediction is 91.98.
- **Avoid saying “the model is 90% accurate” as a conclusion.** Say “on this 70-row
  test split, the preview accuracy is 90.00%; one student is 1.43 pp.” The framing
  matters.

---

## 4. Session 2 plan (105 minutes) — Measuring what a model learned

| Time | Section | Content | Instructor action | Materials |
|---|---|---|---|---|
| 0:00–0:05 | 1. Welcome & roadmap | Session 1 preview vs Session 2 evidence; LOs 4–8; agenda | State takeaway; name exit ticket | Slides 1–3 |
| 0:05–0:24 | 2. Classification metrics | Confusion matrix; accuracy, precision, recall, specificity; F1; positive-class flip; Checkpoint 1 | Work formulas from `[[29,2],[5,34]]`; reveal Checkpoint 1; discuss threshold trade-off | Slides 4–8; figure `confusion_matrix.png` |
| 0:24–0:33 | 3. Regression metrics | MAE, MSE, RMSE, R²; units; mean baseline; Checkpoint 2 | Show SSE/SST arithmetic; compute Checkpoint 2; relate RMSE ≥ MAE | Slides 9–10 |
| 0:33–0:47 | 4. Splits, validation, overfitting | Train/validation/test; validation comparison; tree depth curve; underfit vs overfit | Annotate split diagram on slide; read 88.10% vs 70.24%; mark the 29.76 pp gap | Slides 11–13; split diagram; `tree_depth_curve.png` |
| 0:47–0:57 | Break | — | — | — |
| 0:57–1:10 | 5. Regression overfit, CV, Check 3 | Regression validation table; 5-fold CV; Checkpoint 3 | Compare tree train R² 1.000 vs validation 0.486; read CV mean 83.21%; reveal Check 3 | Slides 14–16 |
| 1:10–1:32 | 6. Mini-project and Demo 2 | Seven-step workflow; validation table; final test; coefficients; regression scatter | Walk Demo 2; pause for test-accuracy guess; reveal 90.00%; interpret limits | Slides 17–21; Demo 2; `actual_vs_predicted.png` |
| 1:32–1:39 | 7. Limitations, calibration & misconceptions | Small sample, one previewed split, association vs causation, calibration, fairness check, human-review statement; six misconceptions | Slow down on responsible use; define calibration; connect to case study | Slides 22–23 |
| 1:39–1:45 | 8. Wrap-up, homework, assignment | Summary; Exercise 3; exit ticket; 20-point assignment briefing; Week 4 preview | Read takeaway; brief rubric; repeat takeaway | Slides 24–25 |

### Session 2 teaching notes

- **Confusion matrix first, metrics second.** Make students read the matrix aloud before
  any formula. The positive class is `Pass`; flipping it to `Not pass` changes precision
  to 85.29% and recall to 93.55%. The model did not change; the question did.
- **Use the baseline.** Majority class on the test set is 39/70 = 55.71%; on an
  imbalanced problem, high accuracy can coexist with zero recall for the minority class.
- **Show the R² arithmetic.** SSE = 1302.366 and SST = 10304.551 on the test set;
  1 − 1302.366/10304.551 = 0.8736 → 0.874. R² can be negative on test data; report
  units and the mean baseline.
- **Validation is for choices; test for one final estimate with a caveat.** The
  validations compare five candidates on 84 rows; logistic regression wins at 88.10%.
  Refit on all 280 training rows, then report once on the 70 test rows. Because Session
  1 previewed that same split, it is not a pristine holdout; state the caveat and note
  that a real project would use fresh test data. If a student wants to “just check”
  test during selection, explain that every peek contaminates the estimate.
- **The depth curve is the overfitting lesson.** Training accuracy rises to 100.00%;
  validation stays 67.86–73.81%. The gap is the diagnosis. Underfitting is depth 1
  (73.47% train, 71.43% validation). The unlimited tree's 29.76 pp gap is the example
  to quote.
- **Do not overstate the test score.** The 90.00% test accuracy is above the 5-fold
  CV mean of 83.21% ± 2.42 pp. With 70 test rows, one student is 1.43 pp. Treat it as
  one estimate. Highlight this explicitly; it is the intellectual honesty of the module.
- **Define calibration, fairness check, and human review.** Calibration asks whether
  predicted probabilities match observed frequencies (Demo 2 bins: 0.8–1.0 bin mean
  predicted 0.942 vs 96.15% observed, n=26; small bins are noisy). A fairness check
  compares error rates or missingness across subgroups; with no demographic fields,
  only proxy groups such as `Sleep_Pattern` are available and small. A human-review
  statement says a flag prompts an advisor conversation, not an automated penalty, and
  students are informed/able to opt out. These are required in the assignment rubric
  and assessed in Quiz B4 and Exercise 3 Task 5.
- **Separate model accuracy from intervention effectiveness.** The case study's
  advising pilot may improve outcomes; that is a causal question requiring a comparison
  study, not a model metric. Mention feedback loops and monitoring.

---

## 5. Core content and worked examples

### 5.1 Dataset, target, and splits

- Raw: 350 rows × 6 columns; missing cells: 5 `Study_Hours`, 5 `Attendance_Percentage`
  (10 total).
- `Pass = 1` when `Final_Exam_Score >= 70`: 196 pass, 154 not pass (56.00% / 44.00%).
- `Sleep_Pattern`: Short < 6 h (81), Typical 6–8 h inclusive (180), Long > 8 h (89).
- Train/test split (`test_size=0.2`, `random_state=42`, `stratify=Pass`): 280 train
  (157 pass, 56.07%), 70 test (39 pass, 55.71%). One test student = 1/70 = 1.43 pp.
- Train/validation split (`test_size=0.3`, `random_state=42`, `stratify=Pass` on the
  280 training rows): 196 train part (110 pass, 56.12%), 84 validation (47 pass,
  55.95%).
- Training medians: `Study_Hours` 5.6, `Attendance_Percentage` 75.2,
  `Previous_Exam_Scores` 67.5, `Assignment_Completion` 51.75. Full-data attendance
  median: 74.6 (contrast for leakage).
- Encoded columns: `Sleep_Pattern_Short`, `Sleep_Pattern_Typical` (baseline `Long`).
  Sleep-Pattern counts: 280 training rows = 62 Short / 142 Typical / 76 Long;
  196 training part = 42 / 100 / 54; 84 validation = 20 / 42 / 22. Feature matrix shape:
  280 × 6 (Session 1 split) or 196 × 6 (Session 2 train part).
- Scaler on 280 training rows: means [5.502, 74.765, 67.334, 51.494, 0.221, 0.507],
  standard deviations [2.622, 14.407, 16.059, 29.474, 0.415, 0.500].

### 5.2 Worked arithmetic

**Pass rates.** 196 / 350 = 0.5600 = 56.00%; 154 / 350 = 44.00%. Training split
157 / 280 = 0.560714 = 56.07%; test 39 / 70 = 0.557143 = 55.71%.

**Distance scaling example.** Rows 0 and 10 differ on `Study_Hours`,
`Attendance_Percentage`, `Previous_Exam_Scores`, `Assignment_Completion` by
(3.2, 5.8, −12.5, 0.1). Unscaled squared distance = 10.24 + 33.64 + 156.25 + 0.01 =
200.14; √200.14 = 14.15. After dividing by training SDs, differences are (1.220, 0.403,
−0.778, 0.003); squared sum = 1.489 + 0.162 + 0.606 + 0.000 = 2.257; √2.257 = 1.50.

**Logistic regression odds ratios (final fit on 280 training rows).**
`Study_Hours` 2.1350 → exp = 8.457; `Attendance` 1.4026 → 4.066; `Previous` 1.7098 →
5.528; `Assignment` 0.9301 → 2.535; `Sleep_Pattern_Short` 0.0208 → 1.021;
`Sleep_Pattern_Typical` 0.0688 → 1.071. Intercept 0.4907.

**Linear prediction for the new student.** Coefficients: intercept 10.012703;
`Study_Hours` 2.643450 × 8 = 21.147600; `Attendance` 0.285141 × 95 = 27.088395;
`Previous` 0.321466 × 80 = 25.717280; `Assignment` 0.083343 × 100 = 8.334300;
`Sleep_Pattern_Typical` −0.317983 × 1 = −0.317983; `Sleep_Pattern_Short` × 0 = 0.
Sum = 91.982295 → **91.98 points**. Logistic P(Pass) = 0.9994; KNN P(Pass) = 1.0000;
tree P(Pass) = 0.9710.

**Classification metrics on test (`[[29, 2], [5, 34]]`).**
Accuracy = (34 + 29)/70 = 63/70 = 90.00%. Precision = 34/36 = 94.44%.
Recall = 34/39 = 87.18%. Specificity = 29/31 = 93.55%. F1 = 68/75 = 90.67%.
Baseline = 39/70 = 55.71%. Flipped positive class (`Not pass`): precision 29/34 =
85.29%, recall 29/31 = 93.55%, F1 58/65 = 89.23%.

**Regression metrics on test.** SSE = 1302.366; SST = 10304.551; MSE = 1302.366/70 =
18.605; RMSE = √18.605 = 4.313; R² = 1 − 1302.366/10304.551 = 0.8736 → 0.874;
MAE = 3.504; mean baseline MAE = 9.781. The largest test absolute error is 11.33 points
(7 students have errors of at least 8 points).

**Validation comparison.** Logistic 84.18% train / 88.10% validation; KNN k=5 85.71 /
72.62; KNN k=7 85.71 / 71.43; tree depth 3 85.20 / 73.81; unlimited tree 100.00 / 70.24
(gap 29.76 pp).

**Regression validation.** Linear train R² 0.853, validation MAE 3.645, validation R²
0.765; tree depth 2 0.492 / 6.237 / 0.361; tree depth 3 0.648 / 5.267 / 0.525;
unlimited tree 1.000 / 5.761 / 0.486.

**Five-fold CV (training rows).** Folds 80.36%, 87.50%, 83.93%, 82.14%, 82.14%; mean
83.21%, population SD 2.42 pp. Preprocessing fitted inside each fold.

### 5.3 Misconceptions to correct in class

| Misconception | Correction |
|---|---|
| “Logistic regression is a regression model.” | It predicts a class probability; classification. “Regression” refers to the linear score inside the sigmoid. |
| “High training accuracy means a good model.” | Training accuracy measures memorisation; compare with validation/test and inspect the gap. |
| “A more complex model is always better.” | The unlimited tree (100% train) loses to logistic regression on validation (70.24% vs 88.10%). |
| “Impute/encode/scale on all rows, then split.” | Data leakage; split first and fit transforms on training rows only. |
| “KNN does not need scaling.” | Distance-based; large-range features dominate. Trees, by contrast, do not need scaling. |
| “Accuracy is enough.” | Accuracy hides error types; use a confusion matrix, precision, recall, F1, and a baseline. |
| “R² = 1 on training means a great model.” | It can mean perfect memorisation; the unlimited tree has train R² 1.000 and validation R² 0.486. |
| “The model proves studying more causes passing.” | Coefficients are associations in an observational dataset, not causal effects. |

---

## 6. Demo and lab specification

### 6.1 Files

| File | Purpose |
|---|---|
| `demos/week03_support.py` | Shared helpers: constants, data loading, target and feature derivation, stratified splits, fitted preprocessor (`fit_preprocessor`/`transform_features`), classification and regression metric dictionaries, artifact paths |
| `demos/data/student_performance_dataset.csv` | Copy of the course practice dataset (identical source file) |
| `demos/week03_demo_1_data_prep_models.ipynb` | Load/inspect, derive targets, split, impute, encode, scale, fit four models, new student, save `session1_results.json` and `study_hours_vs_score.png` |
| `demos/week03_demo_2_evaluation_project.ipynb` | Train/validation split, validation comparison, tree depth curve, regression validation table, 5-fold CV, final test evaluation, confusion matrix and actual-vs-predicted figures, save `session2_results.json` |
| `demos/artifacts/` | Executed outputs (PNG figures and JSON summaries) |

### 6.2 Demo 1 flow

1. Load raw CSV and print shape/columns/missing counts (350 rows, 10 missing cells).
2. Add `Pass` (196/154) and `Sleep_Pattern` (81/180/89); plot study hours vs score
   for the 345 complete pairs; correlation 0.636.
3. Split 280/70 stratified; show missing counts (train 4+4, test 1+1).
4. Fit median imputer on train; print medians 5.6, 75.2, 67.5, 51.75.
5. Fit `OneHotEncoder(drop="first", handle_unknown="ignore")`; print categories and
   two encoded columns.
6. Combine and scale; print 280×6 / 70×6 shapes and scaler means/SDs.
7. Fit logistic regression (train 83.57%, test 90.00%), KNN k=5 (86.43%, 85.71%),
   tree depth 3 (82.86%, 91.43%; 3 depth, 8 leaves, importances 0.409/0.303/0.289),
   linear regression (train R² 0.833; test R² 0.874, MAE 3.504, RMSE 4.313).
8. Predict new-student profile: 91.98; P(Pass) logistic 0.9994, KNN 1.0000, tree
   0.9710.
9. Save `artifacts/session1_results.json` and `study_hours_vs_score.png`.

Runtime: about 1.5 s of notebook execution on the reference CPU; allow a few seconds for kernel startup.

### 6.3 Demo 2 flow

1. Load data and split 280/70; reserve the test rows from fitting (Session 1 previews them).
2. Split training rows 196/84 stratified (110/47 pass).
3. Fit preprocessing on 196 training rows (medians 5.9, 75.05, 68.15, 53.85).
4. Compare five candidates on validation; select logistic regression (88.10%); print
   depth-3 tree importances for the 196-row tree (Study 0.3937, Attendance 0.2041,
   Previous 0.1609, Assignment 0.2262, Sleep_Short 0.0151, Sleep_Typical 0.0000).
5. Print classification depth table (depths 1–unlimited) and save
   `tree_depth_curve.png`.
6. Print regression validation table; linear regression best (val R² 0.765).
7. Run 5-fold CV with preprocessing inside folds; mean 83.21% ± 2.42 pp.
8. Refit preprocessing + logistic regression on all 280 training rows; report on the
   70 test rows: cm `[[29, 2], [5, 34]]`, accuracy 90.00%, precision 94.44%, recall
   87.18%, specificity 93.55%, F1 90.67%; flipped positive class 85.29% / 93.55% /
   89.23%; save `confusion_matrix.png`.
8a. Print subgroup check by `Sleep_Pattern` (Long n=13 precision 100.00% recall 85.71%;
    Short n=19 90.91%/83.33%; Typical n=38 94.74%/90.00%) and calibration bins
    (0.8–1.0: n=26, mean predicted 0.942, observed pass 96.15%; 0.4–0.6: n=7, 0.510 vs
    85.71%); save both in `session2_results.json`.
9. Refit linear regression on 280 rows; test MAE 3.504, MSE 18.605, RMSE 4.313, R²
   0.874; save `actual_vs_predicted.png`.
10. Save `artifacts/session2_results.json`.

Runtime: about 1.8 s of notebook execution on the reference CPU; allow a few seconds for kernel startup.

### 6.4 Reference results (verified)

See `README.md` and the two JSON files. All metrics are computed on the 70-row test
split (39 pass / 31 not pass), seed 42, after selecting logistic regression on the
84-row validation split (47 pass / 37 not pass). Accuracies are reproducible;
runtimes are machine-dependent.

### 6.5 Troubleshooting

| Symptom | Likely cause | Fix |
|---|---|---|
| `Input X contains NaN` / imputer not applied | Missing values remain in a matrix passed to a model | Fit `SimpleImputer` on training rows only; transform train/validation/test; check `.isna().sum()` |
| `could not convert string to float: 'Typical'` | Categorical column not encoded | Fit `OneHotEncoder` on `Sleep_Pattern`; use the same columns for all parts |
| Feature columns differ between train and test | `pd.get_dummies` called separately on each part | Use `OneHotEncoder` fitted on train, or reindex test columns to train columns |
| `Found unknown categories` at transform | Encoder saw an unseen category | Use `handle_unknown="ignore"`; inspect new data |
| `ConvergenceWarning` from logistic regression | Too few iterations or unscaled features | Use `max_iter=1000` and scaled features; inspect any remaining warning |
| `ValueError: Expected 2D array, got 1D array` | Passing a Series/1D array as X | Select a DataFrame of features (`X_train` has shape rows × features) |
| `NameError: name 'y_test' is not defined` | Target variable named differently (e.g. `score_test`) | Keep clear names: `y_train`/`y_test` for `Pass`; `score_train`/`score_test` for scores |
| `precision_score` warns about zero division | Model predicts no positives | Decide whether that is expected; pass `zero_division=0` and report the confusion matrix |
| `ModuleNotFoundError: sklearn` in Jupyter | Notebook kernel is a different environment | Install requirements in the kernel's environment or select the right kernel |
| `FileNotFoundError` for the CSV | Notebook launched from an unexpected directory | Use the path-search cell in the demos or run from the `demos/` folder; no absolute paths |
| Results differ from the reference | Different split seed, model settings, or preprocessing order | Report your own numbers; do not tune the seed to match the reference |

---

## 7. Exercises (specification)

| Exercise | Goal | Time | Deliverable |
|---|---|---:|---|
| Exercise 1 — `exercise_1_data_prep_encoding_split.ipynb` | Load/inspect; derive `Pass` and `Sleep_Pattern`; stratified split; median imputation; one-hot encoding; scaling; written leakage explanation | ~25 min | Completed TODO cells, printed shapes/medians/columns, Task 6 answer |
| Exercise 2 — `exercise_2_model_fitting_comparison.ipynb` | Fit logistic regression, KNN, depth-3 tree, and linear regression with the course helper; compare quick scores; predict a new student; reflect on test-split ranking | ~30 min | Fitted models, accuracy/R²/MAE/RMSE outputs, completed comparison table, Task 6 reflection |
| Exercise 3 — `exercise_3_metrics_overfitting.ipynb` | Compute classification metrics from a confusion matrix and regression metrics by hand; verify with scikit-learn; run a depth-1/3/unlimited tree experiment and diagnose over/underfitting; explain a fairness check and human-review safeguard | ~30 min | Working metric functions, verified outputs, tree table, Tasks 3–5 answers |

Student notebooks have **zero outputs** and `TODO`/`NotImplementedError` placeholders,
with no answer values leaked. Solutions in `exercises/solutions/` are fully executed.
Expected reference answers for instructors: Exercise 1 medians 5.6/75.2/67.5/51.75,
shapes (280, 6)/(70, 6), encoded columns `Sleep_Pattern_Short/Typical`; Exercise 2
preview scores as in Demo 1 and new student 91.98 / 0.9994 / 1.0000 / 0.9710;
Exercise 3 metrics 75.00% / 71.43% / 62.50% / 83.33% / 66.67%, regression MAE 2.200,
MSE 5.000, RMSE 2.236, R² 0.975, tree table depth 1 73.47/71.43, depth 3 85.20/73.81,
None 100.00/70.24; Task 5 names a fairness check (e.g., subgroup error rates/missingness), a human-review safeguard (flag prompts a conversation, no automated penalty), and why the dataset lacks demographic fields for a full audit.

---

## 8. Assessment summary

- **Quiz:** 10 MCQ (1 pt) + 5 short answer (2 pts) + 2 applied calculations (5 pts) =
  30 points; 30 minutes; individual, closed-book; formula sheet on the paper; answer key
  with reasoning, LO map, and marking guidance. B4 assesses precision/recall, imbalance,
  and one fairness check + one human-review practice (LO4/LO8).
- **Assignment — Applied Machine Learning Report (20 points):** using the provided
  dataset or an approved alternative, prepare data without leakage; split
  train/validation/test; train at least two classifiers and a linear regression model;
  evaluate with metrics and a labelled confusion matrix; run a depth experiment and
  diagnose over/underfitting; include an explicit fairness check and human-review
  statement; write a 400–600 word report with a required “Tools used” disclosure;
  submit a reproducible notebook (or script + output log) and optional figures.
- **Rubric (20 points):** data preparation and leakage control (4), model training and
  validation-based selection (4), evaluation metrics and confusion matrix (5),
  overfitting/underfitting analysis, fairness, and human review (4), report/
  reproducibility/Tools used disclosure (3). See `assignment/rubric.md` for levels and observable
  checks.

---

## 9. Bridge to Week 4 and the rest of the course

Week 3's models are simple and interpretable; Week 4 opens the neural-network box and
builds a network from scratch in NumPy. The same workflow carries forward: define
features and labels, split the data, fit on training rows only, monitor training vs
validation, and report one final estimate on held-out data with any preview caveats. Two specific bridges:

- **Baselines.** A logistic regression or linear model is a sensible baseline before a
  neural network. If a deep model cannot beat a simple tabular model on a small
  dataset, that is a finding, not a failure of effort.
- **Evaluation vocabulary.** Precision, recall, F1, confusion matrices, MAE, MSE, R²,
  overfitting, and validation/test discipline reappear in Weeks 5–6 (MNIST and
  CIFAR-10 classifiers), Week 8 (quantization accuracy deltas in percentage points),
  and the final capstone.

Later weeks move to images and edge hardware; the principle from this week still
applies: measure honestly on unseen data and report what your model cannot do.

---

## 10. Source list

See `references.md` for the full annotated list (27 entries, accessed 2026-12-30).
Core sources used in this guide:

- scikit-learn User Guide: Getting Started; `train_test_split`; `LogisticRegression`;
  `KNeighborsClassifier`; `DecisionTreeClassifier`; `LinearRegression`; Metrics and
  scoring; `confusion_matrix`; Preprocessing data; Imputation of missing values; Common
  pitfalls and recommended practices; Choosing the right estimator; Cross-validation.
- scikit-learn API pages for `accuracy_score`, `precision_score`, `recall_score`,
  `f1_score`, `mean_absolute_error`, `mean_squared_error`, and `r2_score`.
- Hastie, Tibshirani, and Friedman, *The Elements of Statistical Learning* (2nd ed.).
- James, Witten, Hastie, and Tibshirani, *An Introduction to Statistical Learning*
  (2nd ed.).
- Domingos, “A Few Useful Things to Know About Machine Learning” (2012).
- Sculley et al., “Hidden Technical Debt in Machine Learning Systems” (2015).
- Cortez, UCI Student Performance dataset (2008); Kizilcec and Lee, “Algorithmic
  Fairness in Education” (2022); Barocas, Hardt, and Narayanan, *Fairness and Machine
  Learning* (2023).
