# Week 3 · Session 2 — Measuring what a model learned

| Field | Value |
|---|---|
| **Module** | Week 3 — Classical Machine Learning (From Scratch to Edge AI) |
| **Session** | 2 of 2 |
| **Duration** | 105 minutes (fits a 90–120 minute slot) |
| **Audience** | University students and hobbyists who completed Session 1 |
| **Prerequisites** | Session 1: features/labels, data preparation, `fit`/`predict`, the four first models |
| **Materials** | `demos/week03_demo_2_evaluation_project.ipynb`; `demos/artifacts/session2_results.json`; slides; calculator or paper |
| **Learning objectives addressed** | LO4, LO5, LO6, LO7, LO8 (LO1–LO3 revisited) |

> **Week 3 takeaway:** Learn the pattern, not the training rows — and prove it on data the model has never seen.

## Session plan

| Time | Section | Content |
|---|---|---|
| 0:00–0:05 | 1. Welcome and roadmap | Session 1 preview vs Session 2 evidence; exit ticket. |
| 0:05–0:24 | 2. Classification metrics | Confusion matrix; accuracy, precision, recall, specificity, F1; Check 1. |
| 0:24–0:33 | 3. Regression metrics | MAE, MSE, RMSE, R²; baseline; Check 2. |
| 0:33–0:47 | 4. Splits, validation, overfitting | Train/validation/test; validation comparison; depth curve. |
| 0:47–0:57 | Break | — |
| 0:57–1:10 | 5. Overfitting in regression, CV | Regression table; five-fold CV; Check 3. |
| 1:10–1:32 | 6. Mini-project and Demo 2 | End-to-end workflow; final test estimate (with preview caveat); calibration and subgroup checks; interpretation; regression. |
| 1:32–1:39 | 7. Limitations, calibration, and misconceptions | Responsible use; calibration; fairness check; human review; common errors. |
| 1:39–1:45 | 8. Wrap-up, homework, assignment | Summary; Exercise 3; assignment briefing; Week 4 preview. |

---

## 1. Welcome and roadmap

Session 1 ended with four fitted models and a warning: we had already looked at the test set, so the ranking was a preview rather than a fair comparison. This session supplies the missing evidence. We compute classification and regression metrics, split the training rows into a training part and a validation part, diagnose overfitting, repeat the comparison with five-fold cross-validation, and report one chosen model on the 70-row test set with the preview caveat. The same workflow is the basis of the 20-point assignment.

The takeaway stays the same: learn the pattern, not the training rows — and prove it on data the model has never seen. A model that scores well only on the rows it memorised has learned the training set, not the pattern.

---

## 2. Classification metrics

### 2.1 The confusion matrix

A **confusion matrix** counts predictions by actual and predicted class. With our positive class `Pass = 1`, the final logistic-regression model on the 70 test students gives:

|  | Predicted Not pass (0) | Predicted Pass (1) |
|---|---:|---:|
| **Actual Not pass (0)** | TN = 29 | FP = 2 |
| **Actual Pass (1)** | FN = 5 | TP = 34 |

- **True negative (TN):** actual 0, predicted 0.
- **False positive (FP):** actual 0, predicted 1 — a false alarm.
- **False negative (FN):** actual 1, predicted 0 — a missed case.
- **True positive (TP):** actual 1, predicted 1.

The diagonal gives 29 + 34 = 63 correct predictions out of 70. The off-diagonal cells are the two kinds of error. Which error matters more depends on the application: for a student-support programme, a false negative misses a student who may need help, while a false positive uses advisor time. The matrix makes both visible before we collapse them into one number. Note also that choosing `Not pass` as the positive class would swap the roles of the off-diagonal cells and change precision and recall; always state the positive class.

### 2.2 Accuracy, precision, recall, and specificity

Using the matrix above:

```text
Accuracy    = (TP + TN) / (TP + TN + FP + FN) = (34 + 29) / 70 = 63 / 70 = 0.9000  → 90.00%
Precision   = TP / (TP + FP)                  = 34 / (34 + 2) = 34 / 36 = 0.9444  → 94.44%
Recall      = TP / (TP + FN)                  = 34 / (34 + 5) = 34 / 39 = 0.8718  → 87.18%
Specificity = TN / (TN + FP)                  = 29 / (29 + 2) = 29 / 31 = 0.9355  → 93.55%
```

- **Accuracy** answers: of all students, how many were classified correctly? It is intuitive but can mislead when classes are imbalanced or when one error type is much more costly.
- **Precision** answers: of the students we predicted would pass, how many actually passed? Low precision means many false alarms.
- **Recall** (also called sensitivity) answers: of the students who actually passed, how many did we catch? Low recall means many missed cases.
- **Specificity** answers: of the students who did not pass, how many did we correctly identify? It is the recall of the negative class.

The majority-class baseline — always predicting `Pass` — would score 39 / 70 = 55.71% accuracy, but it would catch 0% of students who did not pass. A model must be compared with a sensible baseline, not with 0%.

### 2.3 F1 and choosing a metric

The **F1 score** combines precision and recall:

```text
F1 = 2 × TP / (2 × TP + FP + FN) = 2 × 34 / (68 + 2 + 5) = 68 / 75 = 0.9067 → 90.67%
```

It equals the harmonic mean of precision and recall, `2PR / (P + R)`. Because it is a harmonic mean, it is pulled down by the weaker of the two: a model with 99% recall and 10% precision has F1 = 2(0.99)(0.10) / (0.99 + 0.10) = 0.1817, not 0.545.

Choose the metric from the cost of errors:

| Setting | Costly error | Metric to watch |
|---|---|---|
| Spam filter | False positive (legitimate email marked spam) | Precision |
| Screening or at-risk support | False negative (a case is missed) | Recall |
| Balanced summary | Both error types matter | F1, plus the confusion matrix |

The positive class is a choice, not a fact. If we treat `Not pass` as the positive class in the same test predictions, the matrix becomes `[[34, 5], [2, 29]]`, so precision = 29 / 34 = 85.29%, recall = 29 / 31 = 93.55%, and F1 = 58 / 65 = 89.23%. The model did not change; only the question did.

#### Check your understanding 1

A screening model is evaluated on 100 students with `at risk` as the positive class:

|  | Predicted not at risk | Predicted at risk |
|---|---:|---:|
| **Actual not at risk** | TN = 40 | FP = 5 |
| **Actual at risk** | FN = 10 | TP = 45 |

1. Compute accuracy, precision, recall, and F1.
2. If missing an at-risk student is worse than a false alarm, which metric should the team prioritise, and what is its value?

<details>
<summary>Show answer</summary>

1. Accuracy = (45 + 40) / 100 = 85.00%. Precision = 45 / (45 + 5) = 90.00%. Recall = 45 / (45 + 10) = 45 / 55 = 81.82%. F1 = 2 × 45 / (90 + 5 + 10) = 90 / 105 = 85.71%.
2. Prioritise recall, which is 81.82%: the model catches 45 of the 55 students who are actually at risk. Lowering the decision threshold would likely raise recall while lowering precision; whether that trade is worth it is a policy decision that also depends on advisor capacity.

</details>

---

## 3. Regression metrics

Regression metrics measure how far predictions are from the actual numbers. On the 70 test students, the selected linear regression gives:

| Metric | Formula | Calculation | Value |
|---|---|---:|---:|
| MAE | mean(\|y − ŷ\|) | — | **3.504 points** |
| MSE | mean((y − ŷ)²) | — | **18.605 points²** |
| RMSE | √MSE | √18.605 | **4.313 points** |
| R² | 1 − SSE / SST | 1 − 1302.366 / 10304.551 | **0.874** |

Here `SSE = Σ(y − ŷ)² = 1302.366` and `SST = Σ(y − ȳ)² = 10304.551` on the test set. The arithmetic for R² is `1 − 1302.366 / 10304.551 = 1 − 0.12639 = 0.87361`, which rounds to 0.874. R² is the fraction of the test target's variance explained relative to predicting the test mean: 1 is perfect, 0 is no better than the mean, and negative means worse than the mean. On a test set, R² can be negative if the test mean differs from the training predictions.

- **MAE** is the typical absolute error, in the target's units. It is easy to explain: “the model is typically off by about 3.5 exam points.”
- **MSE** squares errors before averaging, so it is in squared points and penalises large misses more heavily.
- **RMSE** takes the square root, returning to points. Because it squares first, RMSE ≥ MAE; the gap grows when a few errors are much larger than the rest. Here RMSE 4.313 is noticeably above MAE 3.504, so some students are off by more than the typical 3.5 points.
- **R²** is unitless and compares the model with the mean baseline. The mean baseline's MAE on this test set is **9.781 points**, so the model more than halves the typical absolute error.

#### Check your understanding 2

For five students:

```text
y_true = [68, 72, 76, 80, 84]
y_pred = [72, 70, 75, 77, 79]
```

Compute the errors, MAE, MSE, RMSE, and R². What does the R² value say in words?

<details>
<summary>Show answer</summary>

Errors `y_true − y_pred` are −4, 2, 1, 3, 5.

- AE: 4 + 2 + 1 + 3 + 5 = 15 → MAE = 15 / 5 = 3.000 points.
- SE: 16 + 4 + 1 + 9 + 25 = 55 → MSE = 55 / 5 = 11.000 points².
- RMSE = √11 = 3.317 points.
- Mean of `y_true` = 76; SST = (−8)² + (−4)² + 0² + 4² + 8² = 64 + 16 + 0 + 16 + 64 = 160. R² = 1 − 55 / 160 = 0.65625 → 0.656.

In words: the predictions explain about 65.6% of the variance in these five scores, and the typical absolute error is 3 points. Note that this is a five-point toy example; report sample size and baseline on real data.

</details>

---

## 4. Train, validation, and test

### 4.1 Three different jobs

A single train/test split cannot both select a model and give an honest final estimate: if we compare many models on the test set and pick the best, the test set has influenced the choice. We therefore create a validation set from the training rows:

| Set | How it is made | Rows | Pass | Job |
|---|---|---:|---:|---|
| Training part | First 70% of the 280 training rows | 196 | 110 | Fit imputer, encoder, scaler, and model parameters |
| Validation | Remaining 30% of the 280 training rows | 84 | 47 | Compare candidates and choose settings |
| Test | Held out from the start | 70 | 39 | Final estimate after validation (same split previewed in Session 1; see caveat) |

The split is stratified at both stages, so the pass rates stay close: 110 / 196 = 56.12% in the training part and 47 / 84 = 55.95% in validation. For continuity and reproducibility, we reuse the same 70 test rows from Session 1 (39 pass, 55.71%). After choosing a model on validation, we refit the preprocessing and model on all 280 training rows and report one final estimate on those 70 test rows. **Preview caveat:** Session 1 already looked at scores on this split to demonstrate `fit` and `predict`, so it is not a pristine holdout in a strict sense. No preprocessing or model selection uses the test rows, and all choices in Session 2 are made on validation; in a real project, a test set that has been previewed would be replaced with fresh data before a final deployment estimate. We keep the split fixed here so every number is reproducible and call the caveat out wherever the test result appears.

Why not tune on test? Every peek turns the test set into training data: the score stops being an unbiased estimate of performance on unseen students. With 70 test rows, one student changes accuracy by 1 / 70 = 1.43 percentage points, so small differences in a test score are not meaningful anyway.

### 4.2 Model comparison on validation

Candidates are fitted on the 196 training rows and scored on the 84 validation rows:

| Candidate | Train accuracy | Validation accuracy | Train − validation |
|---|---:|---:|---:|
| **Logistic regression** | 84.18% | **88.10%** | −3.91 pp |
| KNN (k=5) | 85.71% | 72.62% | +13.10 pp |
| KNN (k=7) | 85.71% | 71.43% | +14.29 pp |
| Decision tree (max_depth=3) | 85.20% | 73.81% | +11.39 pp |
| Decision tree (unlimited) | 100.00% | 70.24% | +29.76 pp |

Logistic regression has the best validation accuracy, 74 / 84 = 88.10%, and is simple and interpretable, so it is selected. The negative gap for logistic regression means validation happened to be easier than training; with only 84 rows, a few percentage points of variation is normal. The unlimited tree has a 29.76 percentage-point gap: 100.00% on training and 70.24% on validation. That is a clear overfitting signal.

### 4.3 Overfitting and underfitting

- **Underfitting** (high bias): the model is too simple; training and validation scores are both low and close. A depth-1 tree reaches 73.47% training and 71.43% validation accuracy and is much weaker than logistic regression.
- **Overfitting** (high variance): the model fits the training rows too closely, including their noise; training performance is much higher than validation performance. An unlimited tree reaches 100.00% training but only 70.24% validation.
- **Good fit:** training and validation are reasonably high and close. Logistic regression: 84.18% training, 88.10% validation.

The decision-tree depth curve on the 196/84 split makes the pattern visible:

| max_depth | Train accuracy | Validation accuracy | Gap (pp) |
|---:|---:|---:|---:|
| 1 | 73.47% | 71.43% | +2.04 |
| 2 | 75.51% | 67.86% | +7.65 |
| 3 | 85.20% | 73.81% | +11.39 |
| 4 | 89.29% | 71.43% | +17.86 |
| 5 | 92.86% | 73.81% | +19.05 |
| 6 | 97.45% | 71.43% | +26.02 |
| 8 | 100.00% | 70.24% | +29.76 |
| 10 | 100.00% | 70.24% | +29.76 |
| None | 100.00% | 70.24% | +29.76 |

Training accuracy rises monotonically to 100.00%, while validation accuracy never exceeds 73.81% (at depth 3 and depth 5). The extra depth buys memorisation, not generalisation. Remedies include limiting depth, pruning, requiring a minimum number of samples per leaf, adding regularisation, collecting more data, or using cross-validation to choose the complexity. A more complex model is not automatically better.

#### Check your understanding 3

Three models are compared on the same validation set:

| Model | Train accuracy | Validation accuracy |
|---|---:|---:|
| A | 99.00% | 68.00% |
| B | 72.00% | 70.00% |
| C | 84.00% | 83.00% |

Which model is overfitting? Which is underfitting? Which would you choose, and why?

<details>
<summary>Show answer</summary>

- A is overfitting: training is 99.00% but validation is 68.00%, a 31.00 percentage-point gap.
- B is underfitting: both scores are low and close (72.00% and 70.00%), so the model is too simple or underpowered.
- C is the choice: it has the highest validation accuracy (83.00%) and a gap of only 1.00 percentage point, suggesting it generalises well. Training accuracy is a diagnostic; validation accuracy drives the decision.

</details>

---

## 5. Overfitting in regression and cross-validation

### 5.1 Regression models on the validation split

The same comparison for the numeric target:

| Model | Train R² | Validation MAE | Validation R² |
|---|---:|---:|---:|
| **Linear regression** | 0.853 | **3.645** | **0.765** |
| Decision tree regressor (max_depth=2) | 0.492 | 6.237 | 0.361 |
| Decision tree regressor (max_depth=3) | 0.648 | 5.267 | 0.525 |
| Decision tree regressor (unlimited) | 1.000 | 5.761 | 0.486 |

The unlimited tree fits the training rows perfectly (R² = 1.000) but is worse than the depth-3 tree on validation (R² 0.486 vs 0.525; MAE 5.761 vs 5.267 points), although it is better than the depth-2 tree (validation R² 0.361). It is also much worse than linear regression (validation R² 0.765). Linear regression has the highest validation R² and the lowest validation MAE (3.645 points), so it is selected and refitted on all 280 training rows before the final test. A perfect training fit is a warning, not a trophy.

### 5.2 Five-fold cross-validation

One 84-row validation split is noisy. **k-fold cross-validation** splits the 280 training rows into k parts, trains on k − 1 parts, and validates on the remaining part; each part is validation once. We use k = 5 with shuffling and `random_state=42`, and fit the preprocessing inside every fold on that fold's training rows only.

Logistic regression fold accuracies are 80.36%, 87.50%, 83.93%, 82.14%, and 82.14%. The mean is 83.21% and the population standard deviation is 2.42 percentage points. The single validation split gave 88.10% and the final test gave 90.00%; both are above the cross-validation mean. That is normal split-to-split variation with small data, and it is why we treat any single split as one estimate rather than a guarantee. Cross-validation costs more compute but uses the training rows more efficiently; keep the test set untouched for the final estimate.

---

## 6. End-to-end mini-project

### 6.1 Question and honest workflow

**Question:** using engagement and prior-performance features, can we predict whether a student will score at least 70?

The workflow:

1. Split the 350 rows into 280 train and 70 test, stratified on `Pass`; reserve the test set from all fitting (Session 1 previewed this split).
2. Split the 280 training rows into 196 train and 84 validation.
3. Fit the imputer, one-hot encoder, and scaler on the 196 training rows only.
4. Compare candidate classifiers on the 84 validation rows; choose logistic regression.
5. Refit preprocessing and model on all 280 training rows.
6. Report once on the 70 test rows after validation: accuracy, precision, recall, specificity, F1, confusion matrix (with the preview caveat).
7. Fit linear regression separately for the numeric score and report MAE, MSE, RMSE, R².

### 6.2 Final classifier on the test set

The final logistic regression on the 70 test students gives the confusion matrix `[[29, 2], [5, 34]]` and:

| Metric | Value |
|---|---:|
| Accuracy | 90.00% (63 / 70) |
| Precision | 94.44% (34 / 36) |
| Recall | 87.18% (34 / 39) |
| Specificity | 93.55% (29 / 31) |
| F1 | 90.67% (68 / 75) |
| Training accuracy (280 rows) | 83.57% |

If `Not pass` is the positive class, the same predictions give precision 85.29%, recall 93.55%, and F1 89.23%. The test accuracy 90.00% is above the five-fold cross-validation mean 83.21% ± 2.42 percentage points; one test student is 1.43 percentage points. Because Session 1 previewed the same split, treat this as a teaching estimate rather than a pristine holdout; a real project would use fresh test data. Treat it as one estimate, not a deployment guarantee.

### 6.3 What the model learned

The logistic-regression coefficients on standardised features are:

| Feature | Coefficient | Odds ratio |
|---|---:|---:|
| Study_Hours | 2.1350 | 8.457 |
| Attendance_Percentage | 1.4026 | 4.066 |
| Previous_Exam_Scores | 1.7098 | 5.528 |
| Assignment_Completion | 0.9301 | 2.535 |
| Sleep_Pattern_Short | 0.0208 | 1.021 |
| Sleep_Pattern_Typical | 0.0688 | 1.071 |

A one-standard-deviation increase in study hours (2.62 hours) multiplies the fitted odds of passing by about 8.46, holding the other features fixed. Feature importances from a depth-3 tree depend on which rows it sees. The Session 2 validation tree, fitted on the 196 training rows, gives `Study_Hours` 0.3937, `Assignment_Completion` 0.2262, `Attendance_Percentage` 0.2041, `Previous_Exam_Scores` 0.1609, `Sleep_Pattern_Short` 0.0151, and `Sleep_Pattern_Typical` 0.0000. The Session 1 tree, fitted on all 280 training rows, put `Study_Hours` 0.4086, `Attendance_Percentage` 0.3027, and `Previous_Exam_Scores` 0.2887 first, with assignment completion and the sleep indicators at 0.0000. Both put study hours first; Session 2 also ranks assignment completion second (0.2262), while Session 1 gives it 0.0000, so the order is unstable in a small sample — another reason not to over-interpret importances. The derived sleep feature adds little here; the raw correlation between `Sleep_Hours` and `Final_Exam_Score` is 0.026.

These are associations in a 350-row practice dataset, not causal effects. The coefficients also depend on the other features in the model, and the dataset omits many factors — teaching quality, motivation, health, assessment difficulty — that affect real exam scores.

### 6.4 Calibration and subgroup check

**Calibration** asks whether predicted probabilities match observed frequencies: among students assigned roughly 0.8 probability of passing, about 80% should actually pass. Demo 2 bins the 70 test predictions. In the 0.8–1.0 bin, 26 students had mean predicted probability 0.942 and an observed pass rate of 96.15%; in the 0.4–0.6 bin, only 7 students had mean predicted 0.510 and observed pass rate 85.71%. The high-probability bin is reasonably close, but small bins are noisy; a reliability curve or formal calibration metrics need more data. Calibration is separate from accuracy and from where you set the decision threshold: a model can rank students well yet be overconfident, and a threshold is a policy choice.

**Subgroup (fairness) check.** Demo 2 also compares test metrics across `Sleep_Pattern` groups. For `Pass` as the positive class: `Long` n = 13 (precision 100.00%, recall 85.71%); `Short` n = 19 (precision 90.91%, recall 83.33%); `Typical` n = 38 (precision 94.74%, recall 90.00%). The groups are small and `Sleep_Pattern` is not a protected demographic attribute, so this is an illustration of the check, not a fairness audit. The dataset contains no demographic fields, so we cannot evaluate performance across groups such as first-generation or part-time students; a real deployment would require prespecified subgroup error-rate and missingness checks, privacy protection, and justification for any sensitive features.

**Human review.** A model flag should prompt a conversation with an advisor, not an automated penalty or high-stakes decision. Students should be able to ask how the system works and opt out. Section 7.1 revisits these responsibilities.

### 6.5 Regression side

The final linear regression (refitted on the 280 training rows) gives on the 70 test students:

| Metric | Value |
|---|---:|
| MAE | 3.504 points |
| MSE | 18.605 points² |
| RMSE | 4.313 points |
| R² | 0.874 |
| Training R² | 0.833 |
| Mean-baseline MAE | 9.781 points |

The coefficient equation from Session 1 still applies (intercept 10.012703; `Study_Hours` 2.643450; `Attendance_Percentage` 0.285141; `Previous_Exam_Scores` 0.321466; `Assignment_Completion` 0.083343; `Sleep_Pattern_Short` −1.712483; `Sleep_Pattern_Typical` −0.317983). The scatter of actual vs predicted test scores clusters around the diagonal, but individual students can be off by 8–11 points (the largest test error is 11.33 points). R² = 0.874 does not mean every prediction is within 3.5 points.

#### Check your understanding 4

A classmate reports 90.00% test accuracy on 70 test students whose majority-class baseline is 55.71%. Their five-fold cross-validation mean is 83.21% with a standard deviation of 2.42 percentage points. Is 90.00% strong evidence that the model will work as well on next year's students? What would you ask them to report?

<details>
<summary>Show answer</summary>

It is encouraging but not strong evidence of future performance. The test set has only 70 rows, so one student is 1.43 percentage points; the test result is above the cross-validation mean of 83.21%, suggesting this particular split was somewhat easier. Ask for: the confusion matrix and precision/recall (to see which errors the model makes), the baseline (55.71%), the validation and cross-validation results, the sampling and split procedure, and any known shift between this cohort and next year's students. A single 90.00% is one estimate with several percentage points of uncertainty, not a guarantee; the Session 1 preview also means a real project would use a fresh holdout.

</details>

---

## 7. Limitations, responsible use, and misconceptions

### 7.1 Limitations and responsible use

- **Small practice dataset:** 350 rows, 70 test rows; results carry several percentage points of uncertainty.
- **One split, previewed in Session 1:** the 90.00% test accuracy is one estimate and not a pristine holdout; the cross-validation mean is 83.21% ± 2.42 percentage points. A real project would replace a previewed test set with fresh data.
- **Association, not causation:** coefficients describe this dataset, not the effect of an intervention.
- **Omitted context:** teaching quality, motivation, health, assessment difficulty, and other factors are absent.
- **Calibration:** check that predicted probabilities match observed rates (Section 6.4); calibration is separate from accuracy and threshold choice.
- **Fairness check:** compare recall, precision, or missingness across relevant subgroups; with no demographic fields in this dataset, only proxy groups such as `Sleep_Pattern` can be checked, and they are small. A real audit needs prespecified subgroup checks and privacy protection.
- **Human review statement:** a flag should prompt a conversation and advisor judgement, never an automated penalty or high-stakes decision; students should be informed and able to ask questions or opt out.

The case study in `examples/real-world-case-study.md` is an illustrative student-support scenario that explores these issues: threshold trade-offs, fairness checks, missing data, monitoring, and human oversight.

### 7.2 Common misconceptions

1. **“90% accuracy means the model is good.”** Check the baseline, class balance, and confusion matrix; 90% can hide poor recall for the class you care about.
2. **“Tune the model on the test set until it looks best.”** The test set is for the final estimate. Tune on validation or cross-validation; every peek at test turns it into training data.
3. **“The test score will be the deployment score.”** A 70-row test set is noisy, and next year's students may differ from this sample.
4. **“R² = 1.000 on training means a great model.”** It can mean perfect memorisation. The unlimited tree had training R² 1.000 and validation R² 0.486.
5. **“A more complex model is always better.”** Linear models often beat deep trees on small tabular data; complexity must be justified by validation evidence.
6. **“Adding more features always helps.”** Irrelevant or leaky features can hurt generalisation or break the evaluation.
7. **“High accuracy means the probabilities are calibrated.”** Calibration asks whether predicted probabilities match observed rates; it is a separate check from accuracy and threshold choice.

---

## 8. Summary, homework, and next week

### 8.1 Summary

- Classification metrics come from the confusion matrix: accuracy, precision, recall, specificity, and F1; choose metrics from the cost of errors and state the positive class.
- Regression metrics are MAE, MSE, RMSE, and R²; report units and compare with the mean baseline.
- Use three sets: train for fitting, validation for choices, and one final estimate on the test rows (noting the Session 1 preview caveat). Cross-validation averages over several validation folds when data is small.
- Overfitting shows a large training–validation gap; underfitting shows both low. Compare training and validation performance before trusting a model.
- The mini-project selected logistic regression on validation (88.10%), then measured 90.00% accuracy on the 70-row test set (a previewed split; treat as a teaching estimate), with precision 94.44% and recall 87.18%; regression MAE was 3.504 points and R² 0.874. Report uncertainty, calibration, a fairness check, a human-review statement, and limitations with every result.

### 8.2 Homework and assignment

Before Week 4:

1. Read this lesson and run `demos/week03_demo_2_evaluation_project.ipynb` top to bottom.
2. Complete `exercises/exercise_3_metrics_overfitting.ipynb` (about 30 minutes). Attempt it before opening the solution.
3. Start the 20-point assignment: `assignment/assignment.md` and `assignment/rubric.md`. The report is 400–600 words, uses a reproducible notebook, and includes a fairness check, a human-review statement, and a “Tools used” disclosure.
4. Self-check the assignment against the checklist before submitting.

**Exit ticket:** what would make you distrust a 90% test accuracy?

**Next week (Week 4):** neurons, weights and biases, activation functions, forward propagation, loss functions, backpropagation, and a neural network trained from scratch in NumPy. The vocabulary from this week — features, labels, fitting, overfitting, evaluation on unseen data — carries directly into deep learning.

**Further reading:** see `references.md` for scikit-learn pages on model evaluation, `confusion_matrix`, cross-validation, and common pitfalls, plus the fairness and educational-data sources used in the case study.
