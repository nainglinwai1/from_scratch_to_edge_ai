# Week 3 Quiz — Answer Key

**Course:** From Scratch to Edge AI (12 weeks)
**Week:** 3 of 12
**Total:** 30 points
**Instructor use only.** Do not distribute before the quiz.

All formulas used below appear on the formula sheet in `quiz.md`. The mapping table
at the end lists each item's learning objective(s) and points. Where a sub-part is
worth 0.5, the item total is still an integer; record fractional marks only within an
item, then report the item total.

## Quick answers — Part A

| Item | A1 | A2 | A3 | A4 | A5 | A6 | A7 | A8 | A9 | A10 |
|---|---|---|---|---|---|---|---|---|---|---|
| Answer | C | A | B | C | D | C | D | A | D | C |

---

## Part A — Answer explanations (10 × 1 point)

### A1 — C (LO1, 1 point)

**Why C.** The target is a numeric exam score, so this is regression. **A** and **D**
have categorical targets (spam/not spam; pass/fail), so they are classification.
**B** has no labels at all; grouping customers is unsupervised clustering.

### A2 — A (LO1, 1 point)

**Why A.** Features (`X`) are the inputs; labels (`y`) are the target values. **B**
reverses the definitions. **C** is false: features can be numeric and categorical, and
labels are usually numbers; text must be encoded. **D** is false: unsupervised learning
by definition has no labels.

### A3 — B (LO2, 1 point)

**Why B.** The imputation statistic is a training-time parameter: it must be learned
from training rows only, then applied unchanged to test rows. **A** computes the median
on all rows, including test, which leaks test information. **C** uses test rows to
define a statistic and ignores training data. **D** deletes test rows and makes the
test set no longer representative; it does not address the training rows.

### A4 — C (LO2, 1 point)

**Why C.** Four categories minus the dropped baseline gives `4 − 1 = 3` indicator
columns. The dropped category is represented by all zeros in the remaining columns.
**B** would be the count if two categories were dropped; **D** would be the count
without `drop="first"`, which creates the dummy variable trap for a linear model.

### A5 — D (LO2, 1 point)

**Why D.** `stratify=y` preserves the class proportions in both parts, which matters
for small datasets and imbalanced classes. **A** is the role of `random_state`;
**B** is the role of scaling; **C** is not something `train_test_split` does.

### A6 — C (LO3, 1 point)

**Why C.** Logistic regression models the probability of a class and is used for
classification despite its name. **A** describes linear regression. **B** describes
clustering. **D** is false: `fit` learns coefficients from training data.

### A7 — D (LO3, 1 point)

**Why D.** KNN ranks neighbours by distance, so a feature with a large numeric range
would dominate the distance. Standardisation puts features on comparable scales.
**A** is false: KNN needs numeric features, not categorical-only inputs. **B** is
false: imputation handles missing values, not scaling. **C** is false: trees split one
feature at a time and do not need scaling.

### A8 — A (LO6, 1 point)

**Why A.** A large gap between high training accuracy and much lower validation
accuracy is the signature of overfitting: the tree has memorised the training rows.
**B** would show low training and validation accuracy. **C** is not implied by the
numbers; leakage usually inflates the test/validation score, not lowers it. **D** is
contradicted by the 32-point gap.

### A9 — D (LO4, 1 point)

**Why D.** Recall measures the fraction of actual positive cases (students needing
support) that the model catches; when missing a case is costly, recall is the priority.
**A** (precision) matters when false alarms are costly. **B** (specificity) is the
recall of the negative class. **C** (training accuracy) is not an evaluation metric for
unseen cases.

### A10 — C (LO5, 1 point)

**Why C.** R² = 1 − SSE/SST; R² = 0 means SSE = SST, so the model explains none of the
variance relative to predicting the test mean. **A** (every prediction correct) and **B** (zero MAE) would give R² = 1. **D** overfitting is a property of the training/validation gap, not
implied by R² = 0 on test.

---

## Part B — Short answer (5 × 2 points = 10 points)

Award up to 2 points per item. Accept correct equivalent wording and examples; the
marking notes below give the intended split.

### B1 — Supervised vs unsupervised (LO1, 2 points)

**Model answer.** Supervised learning uses labelled examples: each row has features
and a known target, and the model learns a mapping from features to target (for
example, predicting a final exam score from study hours and attendance). Unsupervised
learning uses unlabelled data and looks for structure, such as grouping customers into
segments (for example, clustering by purchase history). Our student-performance dataset
is supervised because the raw data includes `Final_Exam_Score` for every student, and
the derived `Pass` label is computed from it.

**Marking.** 1 point for the labels/no-labels distinction with a correct example for
each; 1 point for identifying our dataset as supervised with a valid reason (known
score/label). Deduct the example point if the examples are mismatched.

### B2 — Data leakage (LO2, LO8, 2 points)

**Model answer.** Data leakage happens when information that would not be available
when predicting a new case influences training or model selection. If we impute
medians, learn encoder categories, or compute scaling means on all rows before
splitting, the test rows help define training-time statistics. The correct order is
split first, fit the imputer/encoder/scaler on training rows only, then transform
validation and test rows with those fitted objects. One consequence is an overly
optimistic test score: the model appears to generalise better than it will on genuinely
new students. Other examples include tuning on the test set or leaving the target in
the feature matrix.

**Marking.** 1 point for a correct definition/description of test information
influencing training or preprocessing; 1 point for split-first/fit-on-train reasoning
or a concrete consequence (optimistic score, poor deployment). Accept “test set becomes
training data” as the consequence.

### B3 — KNN and scaling (LO3, 2 points)

**Model answer.** KNN stores the training rows and, for a new row, computes the
distance to the training rows in feature space, selects the `k` nearest rows, and
takes a majority vote of their labels (or averages their values for regression). It
is distance-based, so a feature with a large numeric range (for example, attendance
ranging 50–100) would dominate a small-range feature such as study hours; standardising
features puts them on comparable scales. A decision tree splits one feature at a time
with a threshold and is invariant to monotone rescaling, so it does not need scaling.

**Marking.** 1 point for KNN mechanism (nearest neighbours + vote); 1 point for scaling
explanation including why trees differ.

### B4 — Precision, recall, imbalance, fairness, and human review (LO4, LO8, 2 points)

**Model answer.** Precision is TP / (TP + FP): of the cases predicted positive, how many
are truly positive. Recall is TP / (TP + FN): of the actual positive cases, how many
the model catches. Accuracy is (TP + TN) / total. When classes are imbalanced, a model
that always predicts the majority class can have high accuracy while catching none of
the minority class; accuracy also hides the balance between false positives and false
negatives. Report the confusion matrix, precision, recall, F1, and a majority-class
baseline. A fairness check would compare recall, precision, and missingness across
relevant subgroups (for example first-generation or part-time students) and confirm
sample sizes are large enough to interpret the differences. A human-review practice
would have an advisor review every flag; the flag prompts a support conversation, not
an automated penalty or high-stakes decision, and students are informed and can opt
out.

**Marking.** 1 point for correct precision and recall definitions in words (allow
formulas); 0.5 point for explaining the imbalance failure mode with an example or the
majority-class baseline; 0.5 point for one valid fairness check **and** one valid
human-review practice. Award the fairness/human-review half-point only if both parts
are present; award partial credit within the item as allowed by your gradebook.

### B5 — Overfitting vs underfitting (LO6, LO7, 2 points)

**Model answer.** Overfitting is when a model fits the training rows very well but
performs much worse on validation/test rows: training accuracy is high and validation
accuracy is lower, leaving a large gap. Underfitting is when the model is too simple:
training and validation accuracy are both low and close to each other. One remedy for
an overfitting decision tree is to limit `max_depth`, prune the tree, require a minimum
number of samples per leaf, collect more data, or choose the depth with
cross-validation.

**Marking.** 1 point for both definitions with the train/validation evidence pattern
(high-train/low-validation vs low/low); 1 point for one valid remedy. Accept
regularisation or ensembling as remedies with brief justification.

---

## Part C — Applied calculations (2 × 5 points = 10 points)

### C1 — Classification metrics from a confusion matrix (LO4, 5 points)

Given: TN = 129, FP = 11, FN = 15, TP = 45; total = 129 + 11 + 15 + 45 = 200.

**(a) Accuracy (1 point).**

```text
Accuracy = (TP + TN) / total = (45 + 129) / 200 = 174 / 200 = 0.8700 = 87.00%
```

**(b) Precision (1 point).**

```text
Precision = TP / (TP + FP) = 45 / (45 + 11) = 45 / 56 = 0.80357... = 80.36%
```

**(c) Recall (1 point).**

```text
Recall = TP / (TP + FN) = 45 / (45 + 15) = 45 / 60 = 0.7500 = 75.00%
```

**(d) F1 (1 point).**

```text
F1 = 2 × TP / (2 × TP + FP + FN) = 90 / (90 + 11 + 15) = 90 / 116 = 0.77586... = 77.59%
```

**(e) Metric priority (1 point).** They should prioritise **recall**, which is
**75.00%**: the model catches 45 of the 60 students who are actually at risk, missing
15. Precision (80.36%) matters for advisor workload — 11 of 56 flagged students are
false alarms — but the stated cost makes recall the primary metric.

**Marking notes.** 1 point per correct value (a–d). Accept percentages within ±0.01
percentage point if rounding is consistent with intermediate work; if the student
gives fractions (174/200, 45/56, 45/60, 90/116) and the correct percentage, full
credit. For (e), 1 point for recall plus a correct interpretation; 0.5 if recall is
named without explanation or if the explanation is vague. Specificity, if mentioned,
is 129 / 140 = 92.14%.

### C2 — Regression metrics (LO5, LO7, 5 points)

Given: `y_true = [68, 72, 76, 80, 84]`, `y_pred = [66, 75, 72, 81, 86]`.

**(a) Errors (1 point).** `error = y_true − y_pred`:

```text
68 − 66 =  2
72 − 75 = −3
76 − 72 =  4
80 − 81 = −1
84 − 86 = −2
```

Errors: **2, −3, 4, −1, −2**.

**(b) MAE and MSE (2 points).**

```text
Absolute errors: 2, 3, 4, 1, 2  → sum = 12  → MAE = 12 / 5 = 2.400 points
Squared errors:  4, 9, 16, 1, 4 → sum = 34  → MSE = 34 / 5 = 6.800 points²
```

**(c) RMSE and R² (1 point).**

```text
RMSE = sqrt(6.800) = 2.60768... = 2.608 points
mean(y_true) = (68 + 72 + 76 + 80 + 84) / 5 = 380 / 5 = 76
SST = (−8)² + (−4)² + 0² + 4² + 8² = 64 + 16 + 0 + 16 + 64 = 160
SSE = 34
R² = 1 − 34 / 160 = 126 / 160 = 0.7875 = 0.788
```

**(d) Mean baseline (1 point).** The mean baseline would do **worse**. R² = 0.788 > 0
means the model explains about 78.8% of the variance in this sample relative to
always predicting the mean; the mean baseline would have SSE = SST and R² = 0. (Its
MAE would be (8 + 4 + 0 + 4 + 8) / 5 = 24 / 5 = 4.800 points, double the model's
2.400.)

**Marking notes.** (a) 1 point for all five signs and magnitudes; 0.5 if magnitudes
are correct but signs are reversed without explanation. (b) 1 point for MAE 2.400
(accept 2.4), 1 point for MSE 6.800 (accept 6.8); include units in the answer:
points and points². (c) 0.5 for RMSE 2.608 (accept 2.607–2.608), 0.5 for R² 0.788
(accept 0.7875); if only one is correct, award 0.5. (d) 1 point for “worse” with a
correct R² interpretation; 0.5 for “worse” without justification.

---

## Total and marking summary

| Part | Items | Points |
|---|---|---:|
| A — Multiple choice | 10 × 1 | 10 |
| B — Short answer | 5 × 2 | 10 |
| C — Applied calculations | 2 × 5 | 10 |
| **Total** | | **30** |

**Marking guidance**

- Mark each item against the point allocation above; record fractional marks only
  within an item, then report the item total as an integer or half-point as allowed by
  your gradebook.
- Accept correct equivalent wording and valid alternative examples in Part B. Do not
  penalise spelling unless the meaning is unclear.
- In Part C, award formula/working marks even if an arithmetic slip changes the final
  value: 0.5 of the sub-part for the correct formula or substitution. Carry full
  precision until the final rounding step; accept the stated tolerances.
- Round percentages to two decimals and regression metrics to three decimals. If a
  student reports 0.75 instead of 75.00%, award the value point if the meaning is
  unambiguous and the conversion is correct; otherwise ask for the percentage.
- Do not award points for answers that contradict the stated positive class (for
  example, swapping precision and recall in C1).

## LO → item → points map

| LO | Items | Points (approx.) |
|---|---|---:|
| LO1 — ML types, classification vs regression, features/labels | A1, A2, B1 | 4 |
| LO2 — Data preparation without leakage | A3, A4, A5, B2 | 5 |
| LO3 — Fit/predict with the four models; KNN scaling | A6, A7, B3 | 4 |
| LO4 — Classification metrics | A9, B4, C1 | 8 |
| LO5 — Regression metrics | A10, C2 | 6 |
| LO6 — Overfitting/underfitting and splits | A8, B5 | 3 |
| LO7 — End-to-end mini-project | B5 (secondary), C2 (secondary); assignment primary | — |
| LO8 — Responsible reporting | B2, B4 (fairness + human review); assignment report primary | — |

Point totals overlap across LOs because several items assess more than one objective;
the sum of all item points is 30.

## Objective → evidence blueprint

| LO | Taught in | Practised in | Assessed in |
|---|---|---|---|
| LO1 | Lesson 1 §2 | Exercise 2 setup; Demo 1 | Quiz A1, A2, B1; assignment task 1 |
| LO2 | Lesson 1 §3 | Exercise 1; Demo 1 | Quiz A3, A4, A5, B2; assignment data-prep criterion |
| LO3 | Lesson 1 §4–5 | Exercise 2; Demo 1 | Quiz A6, A7, B3; assignment model criterion |
| LO4 | Lesson 2 §2 | Exercise 3 Task 1; Demo 2 | Quiz A9, B4, C1; assignment evaluation criterion |
| LO5 | Lesson 2 §3 | Exercise 3 Task 2; Demo 2 | Quiz A10, C2; assignment evaluation criterion |
| LO6 | Lesson 2 §4–5 | Exercise 3 Task 3; Demo 2 | Quiz A8, B5; assignment overfitting criterion |
| LO7 | Lesson 2 §6 | Demo 2; Exercise 2/3 | Assignment (primary); Quiz B5/C2 (secondary) |
| LO8 | Lesson 2 §6.4, §7; case study | Exercise 3 Task 5; Demo 2 calibration/subgroup check; case-study discussion | Assignment Criterion 4 + report (fairness check, human-review statement, Tools used); Quiz B4 (fairness + human review), B2 |

**End of answer key.**
