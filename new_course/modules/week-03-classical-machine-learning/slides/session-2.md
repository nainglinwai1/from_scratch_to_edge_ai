---
marp: true
theme: week08
paginate: true
size: 16:9
footer: From Scratch to Edge AI · Week 3 · Session 2
---

<!-- _class: lead -->

# Measuring what a model learned

## Week 3 · Session 2 — Classical Machine Learning

105 minutes · Laptop or Colab · No board needed

> **Week 3 takeaway:** Learn the pattern, not the training rows — and prove it on data the model has never seen.

<!--
Speaker notes (0:00–0:01). Welcome back. Session 1 built four models and ended with a warning: the test-set preview was not a fair model-selection table. Today we fix that. Read the takeaway again, slowly: “Learn the pattern, not the training rows — and prove it on data the model has never seen.” Tell students Session 2 is about the proof: metrics, a validation split, overfitting diagnosis, and an end-to-end mini-project.
-->

---

## Where we are: from predictions to evidence

| Session | Question | Artifact |
|---|---|---|
| **1** | How do we prepare data and fit a first model? | Clean split, four fitted models, preview scores |
| **2 (now)** | How do we know a model is actually good? | Metrics, validation comparison, honest test evaluation |
| **4** | How do neural networks learn? | A network from scratch in NumPy |
| **Assignment** | Can you apply the workflow to a new question? | A reproducible analysis and a 400–600 word report |

<p class="note">A model that scores well only on the rows it memorised has learned the training set, not the pattern.</p>

<!--
Speaker notes (0:01–0:03). Recap Session 1: we split 280/70, imputed and encoded on training rows, and fitted logistic regression, KNN, a depth-3 tree, and linear regression. The preview table was not a fair comparison because we looked at the test set. Today we add a validation split, compute several metrics, and report one chosen model on the test set with the preview caveat. Point to the assignment row: the same workflow is the basis of the 20-point report.
-->

---

## Session 2 at a glance

**By the end of this session you can:**

- **LO4** — Compute and interpret accuracy, precision, recall, F1, and a confusion matrix.
- **LO5** — Compute and interpret MAE, MSE, RMSE, and R².
- **LO6** — Diagnose overfitting and underfitting and use train/validation/test splits correctly.
- **LO7** — Build and evaluate an end-to-end ML mini-project with honest interpretation.
- **LO8** — Report results responsibly: held-out evidence, limitations, and ethical cautions.

**Agenda:** Metrics (0:05–0:33) → Split and validation (0:33–0:47) → **Break (0:47–0:57)** → Overfitting and CV (0:57–1:10) → Mini-project and demo (1:10–1:32) → Limits, calibration, misconceptions, wrap-up, assignment (1:32–1:45)

<!--
Speaker notes (0:03–0:05). Walk the five outcomes: classification metrics, regression metrics, over/underfitting and splits, the mini-project, and responsible reporting. Point out the break at 0:47; the demo runs after 1:10. Tell students the assignment briefing is at the very end and that the rubric is in the module folder. The exit ticket today is: “What would make you distrust a 90% test accuracy?”
-->

---

## Why evaluation is hard

- **Training accuracy is not the goal.** A model can fit the training rows and still fail on new students.
- We need a stand-in for **unseen data** — the test set — and a separate **validation** set for choices.
- The test set is small: **70 rows**, so one student changes accuracy by **1.43 percentage points**.
- **Accuracy hides error types.** Two models can both be 90% accurate with very different mistakes.
- We need metrics that match the **cost of errors**, plus a model-selection procedure that does not spend the test set.

<!--
Speaker notes (0:05–0:08). Start with a question: “If I tell you a model is 90% accurate, is it good?” Not necessarily: 90% on 10 students is one error; 90% on 10,000 is different; and on an imbalanced set, always predicting the majority class can score high while catching no positives. Point to the 70-row test set: one student is 1.43 percentage points, so differences of a few points are noise. Today's tools fix this: a confusion matrix, several metrics, a validation split, and cross-validation.
-->

---

## The confusion matrix, with our final model

<img src="../demos/artifacts/confusion_matrix.png" alt="Confusion matrix for logistic regression on 70 test students: 29 true negatives, 2 false positives, 5 false negatives, and 34 true positives" style="display:block; width:42%; margin:6px auto 4px; border:1px solid #cbd5e1; border-radius:10px; background:#ffffff;">

- Rows = actual outcome; columns = predicted outcome; positive class = **Pass**.
- Correct cells: **TN = 29**, **TP = 34**. Errors: **FP = 2** (predicted pass, did not pass), **FN = 5** (passed, predicted not pass).
- Total = 70 test students; the diagonal is 63 correct predictions.

<!--
Speaker notes (0:08–0:12). Use the image as the anchor. Explain the layout: each row is an actual outcome; each column is a prediction; the diagonal cells are correct. Read the counts: 29 true negatives, 2 false positives, 5 false negatives, 34 true positives. Ask: “Which error is worse for a student-support programme?” There is no universal answer: a false negative misses a student who needs help; a false positive uses advisor time. The confusion matrix makes both errors visible before we collapse them into one number. Note the positive class choice: here Pass is positive; flipping the label later will swap precision and recall.
-->

---

## Accuracy, precision, recall (and specificity)

| Metric | Formula | Calculation | Value |
|---|---|---:|---:|
| Accuracy | (TP + TN) / total | (34 + 29) / 70 | **90.00%** |
| Precision | TP / (TP + FP) | 34 / (34 + 2) | **94.44%** |
| Recall (sensitivity) | TP / (TP + FN) | 34 / (34 + 5) | **87.18%** |
| Specificity | TN / (TN + FP) | 29 / (29 + 2) | **93.55%** |

- **Precision:** of the students we predicted would pass, how many actually passed?
- **Recall:** of the students who actually passed, how many did we catch?
- Baseline (always predict Pass): 39/70 = **55.71%** accuracy.
- Accuracy can hide a weak positive class; precision and recall separate the two error types.

<!--
Speaker notes (0:12–0:16). Work each formula aloud using the confusion matrix from the previous slide. Accuracy: 63 of 70, 90.00%. Precision: 34 correct pass predictions out of 36 predicted pass, 94.44%. Recall: 34 of 39 actual passes caught, 87.18%. Specificity: 29 of 31 actual not-pass identified, 93.55%. Compare with the baseline: always predicting Pass gives 55.71% accuracy but zero recall for Not pass; that is why accuracy alone is insufficient. Ask students to phrase precision and recall in plain English; make them say the denominator.
-->

---

## F1 and choosing a metric

- **F1 score** balances precision and recall:

```text
F1 = 2 × TP / (2 × TP + FP + FN) = 68 / 75 = 90.67%
```

- **F1 is the harmonic mean of precision and recall:** it is pulled down by the weaker of the two.
- Choose the metric from the **cost of errors**:
  - Spam filter: false positives annoy users → watch **precision**.
  - Screening or at-risk support: missing a case is costly → watch **recall**.
  - Balanced summary: **F1**; always report the confusion matrix too.
- **Positive class matters:** treat `Not pass` as positive and the same model gives precision **85.29%**, recall **93.55%**, F1 **89.23%**.

<!--
Speaker notes (0:16–0:20). Derive F1: 2 times TP divided by 2TP plus FP plus FN, 68/75 = 90.67%. Explain harmonic mean intuitively: a model with recall 99% and precision 10% does not get a 55% F1; it gets about 18%. Connect metric choice to error costs: spam precision, screening recall, balanced F1. Then flip the label: if “Not pass” is the positive class, the same test predictions give precision 29/34 = 85.29%, recall 29/31 = 93.55%, F1 58/65 = 89.23%. There is no single “best” metric without a stated goal.
-->

---

## Check your understanding 1

A screening model for 100 students is evaluated with **at risk** as the positive class:

|  | Predicted not at risk | Predicted at risk |
|---|---:|---:|
| **Actual not at risk** | TN = 40 | FP = 5 |
| **Actual at risk** | FN = 10 | TP = 45 |

1. Compute accuracy, precision, recall, and F1.
2. The advising team says missing an at-risk student is worse than a false alarm. Which metric should they prioritise, and what is its value?

<!--
Speaker notes (0:20–0:24). Give students 2 minutes to calculate, then reveal. Accuracy = (45+40)/100 = 85.00%. Precision = 45/(45+5) = 90.00%. Recall = 45/(45+10) = 81.82%. F1 = 2×45/(90+5+10) = 90/105 = 85.71%. If missing at-risk students is the costly error, prioritise recall: the model catches 81.82% of actual at-risk students. Push further: what would happen if they lowered the decision threshold? Recall would likely rise while precision falls; the right trade-off is a policy decision, not purely a modelling one.
-->

---

## Regression metrics: how far off is the number?

For the linear regression on the 70 test students:

| Metric | Formula | Value |
|---|---|---:|
| MAE | mean(abs(y − ŷ)) | **3.504 points** |
| MSE | mean((y − ŷ)²) | **18.605 points²** |
| RMSE | √MSE | **4.313 points** |
| R² | 1 − SSE / SST | **0.874** (SSE 1302.366, SST 10304.551) |

- **MAE** is the typical absolute error, in the target's units.
- **RMSE** is also in points, but squares errors first, so a few large misses pull it up more than MAE.
- **R²** is the fraction of variance in the test target explained relative to predicting its mean; 1 is perfect, 0 is no better than the mean, negative is worse than the mean.
- Mean baseline on this test set: MAE **9.781 points**.

<!--
Speaker notes (0:24–0:29). Explain each metric. MAE 3.504 points: the model is typically off by about three and a half exam points. MSE 18.605 is in squared points; RMSE takes the square root to return to points, 4.313. The gap between MAE 3.504 and RMSE 4.313 tells us some errors are larger than typical. R² 0.874 means the model explains about 87.4% of the variance in this test set relative to predicting the mean; show the arithmetic 1 − 1302.366/10304.551 = 0.8736, rounded to 0.874. Compare with the mean baseline MAE 9.781. Note R² can be negative on a test set if the model is worse than predicting the mean.
-->

---

## Check your understanding 2

For five students:

```text
y_true = [68, 72, 76, 80, 84]
y_pred = [72, 70, 75, 77, 79]
```

1. Compute the errors `y_true − y_pred`, MAE, MSE, RMSE, and R².
2. What does the R² value say in words?

<!--
Speaker notes (0:29–0:33). Give students 2 minutes. Answers: errors are −4, 2, 1, 3, 5; absolute errors 4, 2, 1, 3, 5 sum to 15, so MAE = 3.000. Squared errors 16, 4, 1, 9, 25 sum to 55, so MSE = 11.000 and RMSE = sqrt(11) = 3.317. Mean y = 76; SST = 64 + 16 + 0 + 16 + 64 = 160; R² = 1 − 55/160 = 0.656. In words: the predictions explain about 65.6% of the variance in these five scores, and the typical absolute error is 3 points. Remind students that R² here is computed on this small sample; it is not a universal score.
-->

---

<!-- _class: compact -->

## Train, validation, and test: three different jobs

<img src="assets/split-diagram.svg" alt="Train, validation, and test split: 350 students become 280 training rows and 70 test rows reserved from fitting; the 280 training rows become 196 training rows and 84 validation rows" style="display:block; width:92%; margin:4px auto 2px; border:1px solid #cbd5e1; border-radius:10px; background:#ffffff;">

- **Train part (196 rows):** fit imputers, encoders, scalers, and model parameters.
- **Validation (84 rows):** compare models and choose settings.
- **Test (70 rows):** reserved from all fitting; previewed in Session 1, so treat the result as a teaching estimate — a real project would use a fresh holdout.
- **Why not tune on test?** Every peek turns the test set into training data.

<!--
Speaker notes (0:33–0:37). Walk the diagram top to bottom: first split 280/70; then split the 280 training rows 196/84. The validation rows are for decisions. After choosing a model on validation, refit on all 280 training rows and report once on the 70 test rows. Be honest about the caveat: Session 1 already looked at scores on these same test rows, so this is not a pristine holdout; a real project would set aside fresh test data. Even so, no preprocessing or model selection uses the test rows here. Cross-validation, after the break, reuses training rows across several validation folds.
-->

---

## Model comparison on the validation split

| Candidate | Train accuracy | Validation accuracy | Train − validation |
|---|---:|---:|---:|
| **Logistic regression** | 84.18% | **88.10%** | −3.91 pp |
| KNN (k=5) | 85.71% | 72.62% | +13.10 pp |
| KNN (k=7) | 85.71% | 71.43% | +14.29 pp |
| Decision tree (max_depth=3) | 85.20% | 73.81% | +11.39 pp |
| Decision tree (unlimited) | 100.00% | 70.24% | +29.76 pp |

- Logistic regression gives the best validation accuracy and is simple and interpretable.
- The unlimited tree memorises training rows (100.00%) but generalises poorly (70.24%).
- **Choose on validation**, refit on all 280 training rows, then report once on the 70-row test set with the preview caveat.

<!--
Speaker notes (0:37–0:41). Read the table: logistic regression wins validation accuracy at 88.10%; KNN k=5 72.62%, k=7 71.43%, depth-3 tree 73.81%, unlimited tree 70.24%. Note the unlimited tree's training accuracy is 100.00% and its validation accuracy is 70.24% — a 29.76 percentage-point gap, our first clear overfitting signal. The negative gap for logistic regression means validation happened to be easier than training; with 84 validation rows, variation of a few points is normal. Stress: we did not look at the test set here. The chosen model is logistic regression.
-->

---

<!-- _class: compact -->

## Overfitting vs underfitting

<img src="../demos/artifacts/tree_depth_curve.png" alt="Line chart of training and validation accuracy as decision tree depth increases from 1 to unlimited; training accuracy rises to 100 percent while validation stays between about 68 and 74 percent" style="display:block; width:48%; margin:4px auto 2px; border:1px solid #cbd5e1; border-radius:10px; background:#ffffff;">

- **Underfitting (depth 1):** training 73.47%, validation 71.43% — both low, small gap: the model is too simple.
- **Overfitting (depth 8–unlimited):** training 100.00%, validation 70.24% — a 29.76 pp gap: the tree memorised noise.
- **Validation accuracy does not improve beyond depth 3 (73.81%)**; logistic regression still leads at 88.10%.

<!--
Speaker notes (0:41–0:47). The x-axis is tree depth; blue is training accuracy and orange is validation accuracy. At depth 1 both are low and close: underfitting. As depth grows, training accuracy climbs to 100.00% while validation stays roughly 68–74%. At depth 8 and beyond the gap is 29.76 percentage points: overfitting. Ask: “Which depth would you choose from this chart?” Depth 3 or 5 ties validation at 73.81%, but logistic regression is still much better at 88.10%. Explain the gap: training accuracy rewards memorisation; validation accuracy tests generalisation. Announce the break at 0:47; return at 0:57.
-->

---

## The same pattern in regression

| Model | Train R² | Validation MAE | Validation R² |
|---|---:|---:|---:|
| **Linear regression** | 0.853 | **3.645** | **0.765** |
| Decision tree regressor (max_depth=2) | 0.492 | 6.237 | 0.361 |
| Decision tree regressor (max_depth=3) | 0.648 | 5.267 | 0.525 |
| Decision tree regressor (unlimited) | 1.000 | 5.761 | 0.486 |

- The unlimited tree achieves a **perfect training R² of 1.000** but a validation R² of only **0.486**.
- Linear regression generalises better on this validation split: validation R² **0.765**, MAE **3.645 points**.
- A complex model that memorises training noise is not a better model.

<!--
Speaker notes (0:57–1:02). This is the regression version of the previous chart. The unlimited tree reaches training R² 1.000 — it fits every training point — but validation R² is only 0.486 and MAE is 5.761 points. Linear regression has lower training R² (0.853) but much better validation R² (0.765) and MAE 3.645. This is the classic bias–variance trade-off in concrete numbers. Ask students to name the warning sign: a large gap between training and validation performance. Remind them we selected linear regression on validation, not on test.
-->

---

## Cross-validation: average over several validation folds

- One 84-row validation split is noisy. **5-fold cross-validation** splits the 280 training rows into five folds and uses each fold as validation once.
- Preprocessing is fitted **inside each fold** on that fold's training rows only.
- Logistic regression fold accuracies: **80.36%, 87.50%, 83.93%, 82.14%, 82.14%** → mean **83.21% ± 2.42 pp** (population SD).
- Compare with the single validation split 88.10% and final test 90.00%: split-to-split variation is several percentage points.
- Use CV for model selection when data is small; keep the test set untouched for the final estimate.

<!--
Speaker notes (1:02–1:06). Explain the mechanics: five folds; train on four, validate on the fifth; rotate; average. Fitting preprocessing inside each fold is essential, otherwise the fold's validation rows leak into the scaler or imputer. Read the fold accuracies and the mean 83.21% with SD 2.42 pp. Point out that the single validation split gave 88.10% and the test split gave 90.00%; both are above the CV mean. That is normal variation with small samples, and it is why we should not over-interpret one split. Cross-validation costs more compute but uses the training data more efficiently.
-->

---

## Check your understanding 3

Three models are compared on the same validation set:

| Model | Train accuracy | Validation accuracy |
|---|---:|---:|
| A | 99.00% | 68.00% |
| B | 72.00% | 70.00% |
| C | 84.00% | 83.00% |

1. Which model is overfitting? What is the evidence?
2. Which model is underfitting? What is the evidence?
3. Which model would you choose, and why?

<!--
Speaker notes (1:06–1:10). Give 90 seconds. Answers: A is overfitting: training 99.00% but validation 68.00%, a 31.00 pp gap. B is underfitting: both scores are low and close, so the model is too simple or underpowered. C is the best choice: validation 83.00% is highest and the gap is only 1.00 pp, suggesting it generalises well. Remind students that validation accuracy is the decision criterion; training accuracy only diagnoses the gap. If time permits, ask what they would do next: try another model, tune C, or collect more data.
-->

---

## Mini-project: can we predict passing?

**Question:** using engagement and prior-performance features, can we predict whether a student will score at least 70?

**Honest workflow (the rest of this session):**

1. Split 350 rows into 280 train / 70 test, stratified on `Pass`; reserve the test set from all fitting (Session 1 previewed it).
2. Split the 280 training rows into 196 train / 84 validation.
3. Fit imputer, one-hot encoder, and scaler on the 196 training rows only.
4. Compare candidate classifiers on the 84 validation rows; choose logistic regression.
5. Refit preprocessing and model on all 280 training rows.
6. Report once on the 70 test rows after validation: accuracy, precision, recall, specificity, F1, confusion matrix.
7. Fit linear regression separately for the numeric score and report MAE, MSE, RMSE, R².

<!--
Speaker notes (1:10–1:14). Frame this as a small applied project, not just a demo. State the question in words: can we predict Pass (Final_Exam_Score ≥ 70) from study hours, attendance, previous scores, assignment completion, and a derived sleep pattern? Walk the seven steps; these are exactly the steps the assignment expects. Emphasise step 4 versus step 6: validation chooses, then test is reported once with the preview caveat. Note that we also fit a regression model for the numeric score, because the two tasks use different metrics.
-->

---

## Demo 2: validation comparison

Run `demos/week03_demo_2_evaluation_project.ipynb`.

| Candidate | Train accuracy | Validation accuracy |
|---|---:|---:|
| **Logistic regression** | 84.18% | **88.10%** |
| KNN (k=5) | 85.71% | 72.62% |
| KNN (k=7) | 85.71% | 71.43% |
| Decision tree (max_depth=3) | 85.20% | 73.81% |
| Decision tree (unlimited) | 100.00% | 70.24% |

- Selected: **logistic regression**, validation accuracy **88.10%** (74/84 correct).
- The test set was not used for imputation, encoding, scaling, or model selection.

<!--
Speaker notes (1:14–1:19). Open Demo 2 and show the validation comparison cell. It reproduces the table from earlier. Walk through the code: split train/test, split train/validation, fit preprocessing on 196 rows, fit five candidates, score on 84 validation rows, select logistic regression. Point out that the test rows were never touched. The notebook saves the comparison and depth curves to `artifacts/session2_results.json`. Ask students to predict what the final test accuracy will be; record a few guesses; reveal next.
-->

---

<!-- _class: dense -->

## Final test evaluation: report once after validation

Refit logistic regression on all **280 training rows**, then evaluate on the **70 test rows**:

| Metric | Value | Calculation |
|---|---:|---:|
| Accuracy | **90.00%** | 63 / 70 |
| Precision | **94.44%** | 34 / 36 |
| Recall | **87.18%** | 34 / 39 |
| Specificity | **93.55%** | 29 / 31 |
| F1 | **90.67%** | 68 / 75 |
| Training accuracy | 83.57% | on the 280 training rows |

- Confusion matrix: **TN 29, FP 2, FN 5, TP 34**.
- If `Not pass` is the positive class: precision **85.29%**, recall **93.55%**, F1 **89.23%**.
- Test accuracy 90.00% is above CV mean 83.21%; one student is 1.43 pp. Same split previewed in Session 1: a teaching estimate, not a pristine holdout.

<!--
Speaker notes (1:19–1:24). Reveal the final numbers. The model correctly classified 63 of 70 students: 90.00% accuracy, with 94.44% precision and 87.18% recall for the Pass class. Read the confusion matrix: 29 true negatives, 2 false positives, 5 false negatives, 34 true positives. Show the flipped-label metrics: if Not pass is positive, precision 85.29%, recall 93.55%, F1 89.23%. Note the test accuracy 90.00% is higher than the 5-fold CV mean 83.21%; with 70 rows, one student is 1.43 pp. State the preview caveat: Session 1 looked at this same split, so a real project would replace it with fresh test data before a final estimate; here it is a teaching estimate.
-->

---

<!-- _class: dense compact -->

## Reading the model: associations, not causes

**Logistic regression coefficients (standardised features):**

| Feature | Coefficient | Odds ratio |
|---|---:|---:|
| Study_Hours | 2.135 | 8.457 |
| Attendance_Percentage | 1.403 | 4.066 |
| Previous_Exam_Scores | 1.710 | 5.528 |
| Assignment_Completion | 0.930 | 2.535 |
| Sleep_Pattern_Short | 0.021 | 1.021 |
| Sleep_Pattern_Typical | 0.069 | 1.071 |

- Positive coefficients push predicted probability toward `Pass`. Study_Hours odds ratio 8.457: a one-SD increase (2.62 h) multiplies fitted odds by about 8.5, holding other features fixed.
- The Session 2 depth-3 tree (196 training rows) gives Study 0.394, Assignment 0.226, Attendance 0.204, Previous 0.161; sleep Short 0.0151, Typical 0.0000. Session 1's 280-row tree gave 0.409 / 0.303 / 0.289 for the top three.
- `Sleep_Pattern` adds little here (raw correlation 0.026). **Association is not causation**.

<!--
Speaker notes (1:24–1:28). Walk the coefficient table. Because features are standardised, magnitudes are comparable. Study_Hours 2.135 (odds ratio 8.457), Previous 1.710 (5.528), Attendance 1.403 (4.066), Assignment 0.930 (2.535); Sleep indicators are near zero. Explain odds ratio in one sentence: exponentiate the coefficient; a 1.0 unit increase in the standardised feature multiplies odds by that factor. The Session 2 depth-3 tree (fitted on the 196 training rows) has importances Study 0.3937, Assignment 0.2262, Attendance 0.2041, Previous 0.1609, Sleep_Short 0.0151, Sleep_Typical 0.0000; Session 1's 280-row tree gave 0.4086 / 0.3027 / 0.2887 for Study, Attendance, Previous. The order differs with the training rows, so treat importances as unstable in small samples. Stress the two cautions: the sleep feature barely matters in this synthetic-style practice dataset; and these are associations in 350 rows, not causal effects. Changing study hours by policy is not the same as observing students who study more.
-->

---

## Regression side: predicted scores

<img src="../demos/artifacts/actual_vs_predicted.png" alt="Scatter plot of actual versus predicted final exam scores for 70 test students with a perfect-prediction diagonal; points cluster around the line with some errors of up to about 11 points" style="display:block; width:34%; margin:4px auto 2px; border:1px solid #cbd5e1; border-radius:10px; background:#ffffff;">

- Linear regression on the 70 test students: **MAE 3.504**, **MSE 18.605**, **RMSE 4.313**, **R² 0.874**; training R² 0.833.
- Mean baseline MAE **9.781 points**; typical error cut by more than half.
- Points cluster near the diagonal, but individual misses reach about 11 points.

<!--
Speaker notes (1:28–1:32). Point to the scatter: each dot is a test student; the diagonal is perfect prediction. Most points cluster near the line; some are visibly above or below. Read the metrics: MAE 3.504 points, MSE 18.605 points², RMSE 4.313 points, R² 0.874; training R² 0.833. The mean baseline MAE on the same test split is 9.781, so the model roughly halves the typical error. Remind students that R² 0.874 does not mean every prediction is within 3.5 points; the residual scatter shows individual misses. And the model was selected on validation (linear regression validation R² 0.765), then reported once on test with the preview caveat.
-->

---

<!-- _class: compact -->

## Limitations and responsible use

- **Small practice dataset:** 350 rows, 70 test rows; several percentage points of uncertainty. **One split, previewed in Session 1:** 90.00% is not a pristine holdout; CV mean 83.21% ± 2.42 pp.
- **Association, not causation:** coefficients describe this dataset, not intervention effects. **Omitted context:** teaching quality, motivation, health, assessment difficulty absent.
- **Calibration:** predicted probabilities should match observed rates (Demo 2: 0.8–1.0 bin mean predicted 0.942 vs 96.15% observed pass, n=26). Calibration is separate from accuracy and threshold choice.
- **Fairness check:** compare recall/precision or missingness across relevant subgroups; this dataset has no demographic fields, so only proxy groups (e.g., `Sleep_Pattern`) can be checked and groups are small.
- **Human review:** flags prompt conversations and advisor judgement, never automated penalties or high-stakes decisions. See `examples/real-world-case-study.md`.

<!--
Speaker notes (1:32–1:36). Slow down. The model is a teaching example on a 350-row practice dataset; it is not validated for real deployment. List the threats: small sample, one split (previewed in Session 1), omitted variables, measurement error, and the risk that a model reflects existing inequities. Define calibration: predicted probabilities should match observed frequencies — among students assigned roughly 0.8 probability of passing, about 80% should actually pass; Demo 2 checks this in bins and finds the 0.8–1.0 bin reasonably close (mean 0.942 vs 96.15% observed, n=26), but small bins are noisy. Calibration is separate from accuracy and from where you set the threshold. Define the fairness check: our dataset has no demographic fields, so we can only compare proxy groups such as Sleep_Pattern, and those groups are small; a real deployment needs prespecified subgroup error-rate and missingness checks. A human-review statement: flags prompt conversations and advisor judgement, never automated penalties. The case study explores these issues.
-->

---

## Common misconceptions

| Misconception | Correction |
|---|---|
| “90% accuracy means it is good.” | Check the baseline, class balance, and the confusion matrix; 90% can hide poor recall. |
| “Tune the model on the test set until it looks best.” | Test is for the final estimate; tune on validation or cross-validation. |
| “The test score is the deployment score.” | A small test split is noisy, and deployment data may shift. |
| “R² = 1.000 on training means a great model.” | It can mean perfect memorisation; check validation R² (the unlimited tree: 1.000 vs 0.486). |
| “A more complex model is always better.” | Linear models often beat deep trees on small tabular data. |
| “Adding more features always helps.” | Irrelevant or leaky features can hurt generalisation or break the evaluation. |

<!--
Speaker notes (1:36–1:39). These are the most common mistakes from exercises and reports. For accuracy, ask what the majority-class baseline is. For test tuning, connect to the train/validation/test split. For R², point back to the unlimited tree. For complexity, point to logistic regression vs trees. For more features, mention target leakage and overfitting. Ask students which misconception they expect to see in a classmate's assignment; use that as a peer-review prompt.
-->

---

## Wrap-up and homework

> **Learn the pattern, not the training rows — and prove it on data the model has never seen.**

- Classification: confusion matrix, accuracy, precision, recall, specificity, F1; choose metrics from error costs.
- Regression: MAE, MSE, RMSE, R²; report units and compare with the mean baseline.
- Choose models on validation or cross-validation; report one final test estimate, noting the Session 1 preview caveat; compare train and validation to spot overfitting.
- Report limitations and avoid causal claims.

**Before next session:** read `lessons/session-2.md`, run `demos/week03_demo_2_evaluation_project.ipynb`, complete **Exercise 3**, and start the assignment.

**Exit ticket:** what would make you distrust a 90% test accuracy?

<!--
Speaker notes (1:39–1:42). Read the takeaway again. Summarise the three big blocks: metrics, splits, overfitting. Then the homework: read lesson 2, run Demo 2, complete Exercise 3, and begin the assignment. Collect exit tickets: valid answers include a small test set, an imbalanced target, tuning on test, leakage, a lucky split, or a metric that ignores the costly error. Tell students the assignment briefing is next.
-->

---

## Assignment briefing and next week

**Applied ML Report — 20 points** (rubric in `assignment/rubric.md`)

- Use the provided student-performance dataset or an approved alternative.
- Clean and encode without leakage; split train/validation/test; train **at least two classifiers** and a regression model.
- Report metrics and a labelled confusion matrix; discuss overfitting/underfitting with evidence.
- Include an explicit fairness check (subgroup errors or missingness) and a human-review statement.
- Submit a **reproducible notebook** and a **400–600 word report** with a **“Tools used” disclosure**.
- Self-check before submitting; individual work.

**Next week (Week 4):** neurons, weights, activations, forward propagation, and a neural network from scratch in NumPy.

<!--
Speaker notes (1:42–1:45). Hand over to the assignment. Point to `assignment/assignment.md` and `assignment/rubric.md`. Summarise the five rubric areas: data preparation and leakage control, models and comparison, metrics and confusion matrix, overfitting and honest interpretation, and report/reproducibility with the Tools used disclosure. Emphasise the 400–600 word limit, the fairness check and human-review statement, and the self-check. Remind students the assignment is individual and due before Week 4 Session 1. Preview Week 4: we will build a neural network from scratch and see how the same ideas — features, labels, fitting, overfitting, evaluation — carry into deep learning. End by repeating the takeaway.
-->
