# Week 3 Quiz — Classical Machine Learning

**Course:** From Scratch to Edge AI (12 weeks)
**Week:** 3 of 12
**Time:** 30 minutes
**Total:** 30 points
**Work mode:** Individual, closed-book

**Name:** ______________________  **Date:** ____________

**Materials:** This question paper and a basic calculator. No notes, textbooks, or
internet access. A formula sheet is provided at the end.

## Instructions

- Answer **all** questions. Part A is worth 10 points, Part B 10 points, and Part C
  10 points.
- **Part A:** Each question has exactly one correct option (A–D). Write the letter of
  the best answer.
- **Part B:** Answer in 2–5 sentences or bullet points. Use course terminology; a
  small table or labelled sketch is acceptable where it helps.
- **Part C:** Show the formula, the substitution, and units where applicable. Carry
  full precision until the final rounding step; round percentages to two decimals and
  regression metrics to three decimals unless told otherwise.
- Suggested pace: Part A about 6 minutes, Part B about 12 minutes, Part C about
  10 minutes, with 2 minutes to check your work.

## Learning objectives assessed

- **LO1** — Distinguish supervised vs unsupervised learning and classification vs
  regression, and identify features and labels.
- **LO2** — Handle missing values, encode categorical variables, split train/test, and
  scale features without leakage.
- **LO3** — Fit and predict with logistic regression, K-nearest neighbours, a decision
  tree classifier, and linear regression.
- **LO4** — Compute and interpret accuracy, precision, recall, F1, and a confusion
  matrix.
- **LO5** — Compute and interpret MAE, MSE, RMSE, and R².
- **LO6** — Diagnose overfitting and underfitting and use train/validation/test splits
  correctly.
- **LO7** — Build and evaluate an end-to-end ML mini-project with honest
  interpretation.
- **LO8** — Report results responsibly, including limitations and ethical cautions.

LO7 and LO8 are assessed mainly by the assignment; items B2, B4, and B5 also touch
leakage, metric choice, and honest model selection. B4 explicitly asks for one
fairness check and one human-review practice.

## Part A — Multiple choice (10 questions × 1 point = 10 points)

**A1.** Which of the following is a **regression** task? *(1 point)*

A. Predicting whether an email is spam or not spam.
B. Grouping customers into segments using purchase history.
C. Predicting a student's final exam score from study hours and attendance.
D. Predicting whether a student passes or fails.

**A2.** In supervised learning, which statement is correct? *(1 point)*

A. Features (`X`) are the inputs; labels (`y`) are the target values we want to
   predict.
B. Features are the values we want to predict; labels are the inputs.
C. Both features and labels are always text columns.
D. Labels are used only in unsupervised learning.

**A3.** You split a dataset into training and test rows. Some numeric feature values
are missing. Which approach avoids data leakage? *(1 point)*

A. Fill missing values with the median of all rows before splitting.
B. Fill missing values with the median of the training rows only, then apply that
   median to the test rows.
C. Fill missing values with the mean of the test rows only.
D. Delete the test rows that contain missing values.

**A4.** A categorical feature has four categories. You one-hot encode it with
`drop="first"`. How many indicator columns are produced? *(1 point)*

A. 1
B. 2
C. 3
D. 4

**A5.** Why do we pass `stratify=y` to `train_test_split` for a classification
dataset? *(1 point)*

A. To make the split reproducible.
B. To scale the features before splitting.
C. To remove duplicate rows.
D. To keep the class proportions approximately the same in the training and test
   sets.

**A6.** Which statement best describes logistic regression in scikit-learn?
*(1 point)*

A. It predicts a continuous numeric target and is evaluated with R².
B. It groups unlabeled rows into clusters.
C. It predicts the probability of a class and is used for classification.
D. It requires no training data.

**A7.** Why do we standardise features before using K-nearest neighbours?
*(1 point)*

A. KNN only accepts categorical features.
B. Standardisation removes missing values.
C. Decision trees require standardised inputs.
D. KNN is distance-based, so features with larger numeric ranges would otherwise
   dominate the distance.

**A8.** A decision tree achieves 100% accuracy on training rows and 68% on validation
rows. What is the best description? *(1 point)*

A. Overfitting; the model has memorised the training rows and generalises poorly.
B. Underfitting; the model is too simple.
C. Data leakage from the validation set.
D. The model is perfectly generalising.

**A9.** A screening model flags students who may need support. Missing a student who
needs support is much more costly than a false alarm. Which metric should the team
monitor most closely? *(1 point)*

A. Precision
B. Specificity
C. Training accuracy
D. Recall (sensitivity)

**A10.** A regression model has R² = 0.0 on a test set. Which statement is the best
interpretation? *(1 point)*

A. Every prediction is exactly correct.
B. The model has zero mean absolute error.
C. The model's predictions explain none of the variance relative to always predicting
   the mean of the test target.
D. The model has overfitted the training data.

## Part B — Short answer (5 questions × 2 points = 10 points)

**B1.** Explain the difference between supervised and unsupervised learning, giving
one example of each. State which type our student-performance dataset uses and why.
*(2 points)*

**B2.** What is data leakage? Explain why we split the data before imputing missing
values, encoding categories, and scaling features, and give one consequence of
leaking test information. *(2 points)*

**B3.** Describe how K-nearest neighbours (KNN) makes a prediction for a new row, and
explain why feature scaling is important for KNN but not for a decision tree.
*(2 points)*

**B4.** Explain precision and recall in words. Why can accuracy alone be misleading
when classes are imbalanced? Then state one fairness check and one human-review
practice you would require before using such a model to flag students for support.
*(2 points)*

**B5.** Explain the difference between overfitting and underfitting using training
and validation performance, and name one way to reduce overfitting for a decision
tree. *(2 points)*

## Part C — Applied calculations (2 questions × 5 points = 10 points)

**C1.** A screening model predicts whether students are **at risk** (positive class)
using 200 students. The confusion matrix is:

|  | Predicted not at risk | Predicted at risk |
|---|---:|---:|
| **Actual not at risk** | TN = 129 | FP = 11 |
| **Actual at risk** | FN = 15 | TP = 45 |

(a) Compute the accuracy. *(1 point)*

(b) Compute the precision. *(1 point)*

(c) Compute the recall. *(1 point)*

(d) Compute the F1 score. *(1 point)*

(e) The advising team says missing an at-risk student is worse than a false alarm.
Which metric should they prioritise, and what does its value mean in this setting?
*(1 point)*

**C2.** A regression model predicts five students' final exam scores:

```text
y_true = [68, 72, 76, 80, 84]
y_pred = [66, 75, 72, 81, 86]
```

(a) Compute the five errors `y_true − y_pred`. *(1 point)*

(b) Compute the mean absolute error (MAE) and the mean squared error (MSE).
*(2 points)*

(c) Compute the root mean squared error (RMSE) and R². *(1 point)*

(d) Would a baseline that always predicts the mean of `y_true` do better or worse
than this model on this sample? Explain using R². *(1 point)*

## Formula sheet (provided)

```text
Confusion matrix (positive class = 1):
  TN = actual 0, predicted 0      FP = actual 0, predicted 1
  FN = actual 1, predicted 0      TP = actual 1, predicted 1

Classification metrics
  Accuracy    = (TP + TN) / (TP + TN + FP + FN)
  Precision   = TP / (TP + FP)
  Recall      = TP / (TP + FN)
  Specificity = TN / (TN + FP)
  F1          = 2 × TP / (2 × TP + FP + FN) = 2PR / (P + R)

Regression metrics
  error_i = y_i − ŷ_i
  MAE  = (1/n) Σ |error_i|
  MSE  = (1/n) Σ error_i²
  RMSE = sqrt(MSE)
  SSE  = Σ error_i²
  SST  = Σ (y_i − mean(y))²
  R²   = 1 − SSE / SST

Preprocessing
  z = (x − training_mean) / training_standard_deviation
  One-hot encoding with drop="first": columns = categories − 1
```

---

*Answer key (separate file): answers with reasoning, worked steps, LO map, and marking
guidance.*
