# Week 3 Assignment Rubric — Applied Machine Learning Report

**Course:** From Scratch to Edge AI (12 weeks)
**Week:** 3 of 12
**Total:** 20 points
**Applies to:** `assignment/assignment.md`

This rubric matches the assessment summary in the Week 3 instructor guide: data
preparation and leakage control (4), model training and validation-based selection (4),
evaluation metrics and confusion matrix (5), overfitting/underfitting analysis,
fairness, and human review (4), and report, reproducibility, and Tools used
disclosure (3).

## How to use this rubric

- Grade each criterion independently from the student's notebook, report, and optional
  figures. Open the notebook and confirm the outputs; do not grade from the report
  alone.
- Choose the performance level that best matches the observable evidence, then award the
  points shown for that level. When evidence sits between two levels, use the lower
  level unless it clearly meets the higher one.
- There is no single correct accuracy, split, or set of numbers. Results depend on the
  split seed, model settings, and preprocessing choices. Judge the method, internal
  consistency, and interpretation, not whether the student matched a demo number.
- Numbers in the report must match the notebook outputs. A mismatch that suggests a
  copy-paste error or a fabricated result is a substantive problem, not a rounding slip.
- Award integer points as shown. Record brief evidence (file and cell/section) for any
  score below Proficient.

## At a glance

| Criterion | Max | Exemplary | Proficient | Developing | Beginning |
|---|---:|---:|---:|---:|---:|
| 1. Data preparation and leakage control | 4 | 4 | 3 | 2 | 0–1 |
| 2. Model training and validation-based selection | 4 | 4 | 3 | 2 | 0–1 |
| 3. Evaluation metrics and confusion matrix | 5 | 5 | 4 | 2–3 | 0–1 |
| 4. Overfitting/underfitting analysis, fairness, and human review | 4 | 4 | 3 | 2 | 0–1 |
| 5. Report, reproducibility, and Tools used disclosure | 3 | 3 | 2 | 1 | 0 |
| **Total** | **20** |  |  |  |  |

---

## 1. Data preparation and leakage control — 4 points

| Level | Points | Descriptor |
|---|---:|---|
| **Exemplary** | 4 | Splits train/test first, then train/validation; fits imputer, one-hot encoder, and scaler on training rows only and applies them to validation/test. Handles all missing values and encodes at least one categorical feature with consistent columns. The derived feature is based on a fixed rule, not the target, and the target is not used as a feature. Seed, medians, and shapes are recorded; no absolute paths. |
| **Proficient** | 3 | Performs all core preparation steps correctly, with one minor gap (for example, does not print the medians or does not state why scaling was used for only some models). No leakage. |
| **Developing** | 2 | Prepares the data and fits models, but has one substantive leakage or consistency problem: for example, imputes or scales before splitting, fits the encoder on all rows, or lets train/test columns differ. Or omits the categorical encoding / missing-value evidence. |
| **Beginning** | 0–1 | Missing or incorrect preparation, such as dropping most rows without justification, leaving NaNs, or no split before transforms. |

**Observable checks**

- A split cell creates train/test before any `fit`/`fit_transform` on imputation,
  encoding, or scaling; a second split creates train/validation from the training rows.
- The imputer, encoder, and scaler are fitted on the training portion only; validation
  and test use `transform`.
- `Pass` is created from `Final_Exam_Score >= 70`; `Final_Exam_Score` is not in `X` for
  the classifier.
- At least one categorical feature is encoded (for example `Sleep_Pattern`) and the
  resulting columns are consistent across splits.
- Outputs show dataset shape, missing counts, training medians, and prepared matrix
  shapes; `SEED`/`random_state` is fixed and stated.

---

## 2. Model training and validation-based selection — 4 points

| Level | Points | Descriptor |
|---|---:|---|
| **Exemplary** | 4 | Fits at least two classifiers from the course set and a linear regression model with sensible settings. Compares classifiers on the validation split with a train-vs-validation table, selects one using validation accuracy and a stated justification (including simplicity/interpretability), then refits the chosen model and preprocessing on all training rows. Does not use the test set for selection. |
| **Proficient** | 3 | Trains the required models and compares them, with one minor gap: for example, selects on validation but forgets to refit on all training rows before the final test, or provides a thin justification. No test-set selection. |
| **Developing** | 2 | Trains only one classifier, or compares models only on the test set, or does not use a validation split. Models fit and produce predictions, but model selection is not defensible. |
| **Beginning** | 0–1 | Models are missing, fail to run, or are trained on the wrong target (for example, a classifier on the continuous score without binarising). |

**Observable checks**

- At least two classifier classes (logistic regression, KNN, decision tree) are fitted
  and scored on the validation rows.
- A comparison table or equivalent output shows train and validation accuracy for each
  candidate; the chosen model is identified from validation performance.
- The chosen classifier is refitted on all training rows with preprocessing refitted on
  those rows, then evaluated on test once.
- Linear regression is fitted on `Final_Exam_Score`; its target and units are correct.
- The test set is not used in the selection loop or to tune hyperparameters.

---

## 3. Evaluation metrics and confusion matrix — 5 points

| Level | Points | Descriptor |
|---|---:|---|
| **Exemplary** | 5 | On the test set, reports accuracy, precision, recall, and F1 from a correctly labelled confusion matrix (TN, FP, FN, TP), states the positive class, and compares with the majority-class baseline. Reports the metrics with the opposite positive class or otherwise explains how precision and recall change. For regression, reports MAE, MSE, RMSE, and R² with units and compares MAE with the mean baseline; comments on the largest errors or shows actual-vs-predicted scores. |
| **Proficient** | 4 | Reports the core classification and regression metrics correctly with a labelled confusion matrix and baseline comparison, but omits one enrichment (for example, the flipped positive class, specificity, or the error commentary). Minor rounding/units slip. |
| **Developing** | 2–3 | Computes some metrics, but a substantive error or omission: for example, precision and recall swapped or mislabelled, confusion matrix axes ambiguous or incorrect, missing MAE/MSE/R² or units, or no baseline. Some correct interpretation is present. |
| **Beginning** | 0–1 | Metrics are missing, substantially incorrect, or reported without the confusion matrix; regression metrics absent or wrong. |

**Observable checks**

- Confusion matrix is 2×2 with rows/columns labelled actual/predicted and the positive
  class named; TN, FP, FN, TP are identifiable.
- Accuracy = (TP + TN)/total; precision = TP/(TP + FP); recall = TP/(TP + FN);
  F1 = 2TP/(2TP + FP + FN). Values are computed from the reported matrix.
- Majority-class baseline is reported, and the accuracy difference is in percentage
  points.
- Regression output includes MAE, MSE, RMSE (points) and R², plus the mean baseline MAE;
  R² arithmetic is consistent with SSE/SST if shown.
- The report's reported metrics match the notebook outputs (within rounding).

---

## 4. Overfitting/underfitting analysis, fairness, and human review — 4 points

| Level | Points | Descriptor |
|---|---:|---|
| **Exemplary** | 4 | Shows a depth experiment (or comparable complexity comparison) with training and validation performance and gaps. Correctly identifies an underfitting setting and an overfitting setting using the numbers, explains what the gap means, and names at least one valid remedy. Discusses 2–3 specific limitations (for example small sample, one split, omitted context, measurement error, drift), states that results are associations not causes, and avoids presenting the practice model as ready for high-stakes use. Includes an explicit fairness check (subgroup error rates or missingness, or a reasoned explanation of why the data cannot support one) **and** an explicit human-review statement (how a flag may be used, who reviews it, and safeguards). |
| **Proficient** | 3 | Includes the depth experiment and a correct over/underfitting diagnosis with a remedy; limitations are present; a fairness check and human-review statement are present but brief or less specific; causal language is mostly avoided. |
| **Developing** | 2 | Mentions overfitting/underfitting in general terms with weak or missing numeric evidence, or gives a shallow limitations section, or omits the fairness check or human-review statement, or slips into a causal claim without justification. |
| **Beginning** | 0–1 | No overfitting/underfitting analysis, or the diagnosis contradicts the reported numbers; limitations, fairness check, and human-review statement missing. |

**Observable checks**

- Tree-depth table or figure includes training accuracy, validation accuracy, and the
  difference (pp) for depth 1, an intermediate depth, and unlimited (or an equivalent
  range).
- Underfitting is tied to low training and validation scores with a small gap;
  overfitting is tied to a large train–validation gap.
- A remedy is named (limit `max_depth`, prune, minimum samples per leaf, more data, or
  cross-validation).
- Report contains 2–3 limitations and avoids causal claims such as “studying more
  causes a pass”; coefficients/importances are described as associations.
- Report contains an explicit fairness check: subgroup recall/precision or missingness
  (or a reasoned statement that the dataset cannot support a demographic audit and
  what data would be needed).
- Report contains an explicit human-review statement: how a flag may be used, who
  reviews it, and safeguards such as no automated penalty and student information or
  opt-out.

---

## 5. Report, reproducibility, and Tools used disclosure — 3 points

| Level | Points | Descriptor |
|---|---:|---|
| **Exemplary** | 3 | Report body is 400–600 words with Question and data, Method, Results, Interpretation and limitations, and a specific Tools used disclosure. The notebook (or script + output log) re-runs top to bottom from the documented environment with no errors; no absolute paths; the report's numbers match the outputs. Prose is clear, concise, and uses units correctly. |
| **Proficient** | 2 | Report contains all main sections and the disclosure, but is slightly outside 400–600 words or has a minor clarity/consistency issue; notebook runs. The disclosure may be brief but is present. |
| **Developing** | 1 | Report is substantially short or missing one or more required sections, or the notebook does not re-run cleanly (an error remains), or the Tools used disclosure is missing/vague. |
| **Beginning** | 0 | No report, or the notebook cannot reproduce the reported results, or the disclosure is absent with no explanation. |

**Observable checks**

- Word count of the body (Question and data through Interpretation and limitations) is
  400–600 words; headings/tables/code/Tools used disclosure excluded.
- Report includes all required sections and the required “Tools used” disclosure with
  enough specificity to show how tools were used.
- `analysis.ipynb` (or `analysis.py` + `outputs.txt`) opens and runs; outputs are
  visible/saved; seed and relative paths are used.
- Numbers in `report.md` match the executed notebook; percentages have two decimals,
  regression metrics three decimals, and differences are in percentage points.
- No datasets, caches, absolute paths, or sensitive/confidential data are included in
  the submission.

---

## Grading summary and feedback

| Criterion | Points earned | Evidence / comment |
|---|---:|---|
| 1. Data preparation and leakage control | /4 | |
| 2. Model training and validation-based selection | /4 | |
| 3. Evaluation metrics and confusion matrix | /5 | |
| 4. Overfitting/underfitting analysis, fairness, and human review | /4 | |
| 5. Report, reproducibility, and Tools used disclosure | /3 | |
| **Total** | **/20** | |

**Common deductions to apply consistently**

- Imputation, encoding, or scaling fitted on all rows before splitting: at most
  Developing (2) on Criterion 1.
- Selecting the model by test accuracy: at most Developing (2) on Criterion 2, and note
  it under Criterion 3 if the reported test estimate is contaminated.
- Missing confusion matrix or swapped precision/recall: at most Developing on
  Criterion 3.
- No numeric evidence for overfitting/underfitting: at most Developing on Criterion 4.
- Missing fairness check or human-review statement: at most Developing on Criterion 4.
- Missing Tools used disclosure: at most Developing (1) on Criterion 5.
- Numbers in the report that do not match the notebook: deduct under Criterion 5 and,
  if the mismatch appears to be fabricated, follow the academic integrity policy.

**End of rubric.**
