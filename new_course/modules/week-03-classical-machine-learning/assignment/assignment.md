# Week 3 Assignment — Applied Machine Learning Report

**Course:** From Scratch to Edge AI (12 weeks)
**Week:** 3 of 12
**Points:** 20
**Work mode:** Individual
**Estimated time:** 2–3 hours
**Due:** Before Week 4, Session 1
**Submission:** One zip containing your `analysis.ipynb` (or script and output log), `report.md`, and optional `figures/`

---

## 1. Purpose

This assignment asks you to apply the complete Week 3 workflow to a small, honest
machine-learning study. You will frame a question, prepare tabular data without
leakage, train and compare models, evaluate your chosen model on a held-out test set
with appropriate metrics, diagnose overfitting, and communicate what the results do
and do not mean.

The task uses the same practice dataset and tools as the demos. You are not expected
to produce a novel algorithm or a production system. You **are** expected to follow
the workflow, report your own measured numbers, and interpret them with appropriate
caution.

## 2. Scenario

You are a junior analyst supporting a student-success pilot at a college. The pilot
team has a practice dataset of 350 students with engagement and prior-performance
features and a final exam score. They want two things:

1. a **classifier** that estimates whether a student will pass (`Final_Exam_Score >= 70`);
2. a **regression model** that estimates the numeric final exam score.

The team knows this is a small practice dataset, not real student records. They want
a transparent analysis they can question: how the data was prepared, how models were
chosen, how well the chosen model performs on data it never saw, and what the
limitations are. They are **not** asking you to deploy anything or to make high-stakes
decisions about real students.

## 3. Learning objectives assessed

| LO | How this assignment assesses it |
|---|---|
| **LO1** | State the question, identify features and labels, and distinguish the classification target (`Pass`) from the regression target (`Final_Exam_Score`). |
| **LO2** | Inspect the data; handle missing values, encode a categorical feature, split train/validation/test, and scale features without leakage. |
| **LO3** | Fit and compare at least two classifiers (logistic regression, KNN, or decision tree) and a linear regression model; explain key settings. |
| **LO4** | Compute and interpret accuracy, precision, recall, F1, and a labelled confusion matrix; compare with a majority-class baseline. |
| **LO5** | Compute and interpret MAE, MSE, RMSE, and R² for the regression task; compare with a mean baseline and report units. |
| **LO6** | Use a validation split for model selection; show training vs validation performance for a decision tree of increasing depth; diagnose underfitting and overfitting. |
| **LO7** | Combine the steps into an end-to-end, reproducible analysis with one final test estimate and an explicit preview caveat. |
| **LO8** | Write a concise report that states limitations, includes an explicit fairness check and human-review statement, avoids causal overclaims, and includes a “Tools used” disclosure. |

## 4. What you will submit

Create a folder named `week03_<lastname>_<firstname>/` containing:

```text
week03_<lastname>_<firstname>/
├── analysis.ipynb        # executed top to bottom, outputs visible
├── report.md             # 400–600 word body + Tools used disclosure
└── figures/              # optional: confusion_matrix.png, depth_curve.png, actual_vs_predicted.png
```

- **`analysis.ipynb`** is preferred. If you use a script instead, submit `analysis.py`
  and a `outputs.txt` log captured from a clean run, plus the same report and optional
  figures. A notebook must be executed before submission so its outputs are visible.
- **`report.md`** contains your written analysis. The body sections (Question and data,
  Method, Results, Interpretation and limitations) must total **400–600 words**,
  excluding headings, tables, code, and the Tools used disclosure.
- **`figures/`** is optional. If you include figures, use clear titles, axis labels,
  and a legend where needed. Recommended: the confusion matrix, the tree-depth curve,
  and an actual-vs-predicted scatter.
- Your notebook/script must run top to bottom from the module environment with
  `python -m pip install -r requirements.txt`. Use `SEED = 42` (or another fixed seed,
  stated in the report). Use relative paths; no absolute paths or personal paths.

### Dataset choice

- **Default:** `demos/data/student_performance_dataset.csv` (350 rows, six numeric
  columns; 10 missing cells). Copy it into your submission folder or read it with a
  relative path, and state which you did.
- **Approved alternative:** a public tabular dataset with at least about 200 rows, a
  clear classification target and a numeric target (or two related targets), and at
  least one categorical feature. Email your instructor for approval **before**
  starting; include the source URL, license, and a one-sentence justification in your
  report. Do not use personal or confidential data, and do not scrape it.
- Grading does not favour the default dataset. Consistency, honest evaluation, and
  interpretation matter. Your numbers will not match the demo exactly; report what
  you measured.

## 5. Before you start

- **Environment.** Python 3.12, scikit-learn 1.9, pandas 3.0.5, NumPy 1.26.4,
  Matplotlib 3.10.9 (the module requirements). No GPU is required.
- **Terminology.** `Pass = 1` when `Final_Exam_Score >= 70`, else `0`. State your
  positive class explicitly in the report; the default is `Pass`.
- **Reference results.** The demos use seed 42, a 280/70 train/test split, a 196/84
  train/validation split inside the training rows, and preprocessing fitted on training
  rows only. You may follow the same choices or make different defensible choices; if
  you differ, explain why. Do not copy the demo numbers into your report — use your own.
- **Time plan.** The steps below take about 2 hours 35 minutes, including writing the
  report. Read the whole brief before starting.

## 6. Step-by-step task list

| Step | Task | Time |
|---|---|---:|
| 1 | Frame the question and inspect the data | 15 min |
| 2 | Prepare the data without leakage | 25 min |
| 3 | Train and compare classifiers; evaluate the chosen one | 35 min |
| 4 | Fit and evaluate the regression model | 25 min |
| 5 | Diagnose overfitting and underfitting | 20 min |
| 6 | Write `report.md` | 25 min |
| 7 | Self-check and package | 10 min |

### Step 1 — Frame the question and inspect the data (15 min)

1. State the two questions: classification (will the student pass?) and regression
   (what will the final exam score be?).
2. Load the data and record: number of rows and columns, missing-value counts per
   column, target ranges, and the class balance for `Pass`.
3. Derive `Pass` and at least one categorical feature. If you use the default dataset,
   you can use the rule-based `Sleep_Pattern` from the lessons (`Short` < 6 h,
   `Typical` 6–8 h inclusive, `Long` > 8 h) or another clear rule you justify. The
   feature must be usable at prediction time and must not be derived from the target.
4. Do not use `Final_Exam_Score` as a feature when predicting `Pass`.

### Step 2 — Prepare the data without leakage (25 min)

1. Split the data into **train and test** first. Use an 80/20 split (or comparable),
   stratify on `Pass`, and set a fixed `random_state` (for example 42). Reserve the
   test set from all fitting (Session 1 previews it; state the caveat in the report).
2. Split the training rows again into a **training part and a validation set**
   (for example 70/30, stratified on `Pass`). Use validation for model choices; keep
   test for the final evaluation.
3. Fit **median imputation** on the training rows only; transform the validation and
   test rows with the same imputer.
4. Fit a **one-hot encoder** on the training rows only (`drop="first"` is fine;
   `handle_unknown="ignore"` is recommended). Apply it to validation and test rows.
5. Fit a **StandardScaler** on the training rows only for distance-based and
   regularised models. Trees do not need scaling; state which models use scaled
   features.
6. Print or record the medians and shapes, and confirm there are no missing values in
   the prepared matrices.

### Step 3 — Train and compare classifiers; evaluate the chosen one (35 min)

1. Fit **at least two** of: logistic regression, K-nearest neighbours, decision tree
   classifier. Use the training part and score on the validation set.
2. Print a comparison table with training accuracy and validation accuracy for each
   candidate, plus the gap in percentage points. Choose one model using validation
   accuracy and justify the choice (consider simplicity and interpretability too).
3. Refit the chosen model and its preprocessing on **all training rows** (the full
   280-row training set, not the 196-row training part).
4. Report **once** on the test set after validation (state the Session 1 preview caveat in the report). Report:
   - accuracy, precision, recall, F1 (and specificity if you like);
   - a labelled confusion matrix with TN, FP, FN, TP;
   - the majority-class baseline accuracy;
   - the training accuracy for comparison.
5. Also compute the metrics with the opposite positive class (for example `Not pass`)
   and state how precision and recall change. This shows you understand that the
   positive class is a choice.

### Step 4 — Fit and evaluate the regression model (25 min)

1. Fit `LinearRegression` on the training-part features and the numeric
   `Final_Exam_Score` target; score on validation. Optionally compare with a decision
   tree regressor at depth 2 or 3 and an unlimited tree.
2. Refit the selected regression model and preprocessing on all training rows.
3. Report once on the test set after validation. Report **MAE, MSE, RMSE, and R²** with units (points
   and squared points), plus training R².
4. Compare the MAE with the mean baseline (always predicting the training mean) and
   report the baseline's MAE.
5. Include one figure or a short table of actual vs predicted test scores, or the
   residuals, and comment on the largest misses.

### Step 5 — Diagnose overfitting and underfitting (20 min)

1. On the training-part/validation split, fit decision trees at depths **1, 3, and
   unlimited** (or a depth range of your choice). Print a table of training accuracy,
   validation accuracy, and the gap in percentage points.
2. Identify the underfitting candidate and the overfitting candidate, using the
   numbers. Explain what the gap means.
3. Repeat the idea for regression with training R² and validation R² (or validation
   MAE) for linear regression and tree regressors.
4. Name at least one way to reduce overfitting for a tree (for example limit
   `max_depth`, prune, require minimum samples per leaf, collect more data, or tune
   with cross-validation).
5. Optional: run five-fold cross-validation on the training rows and report the mean
   and standard deviation of accuracy.

### Step 6 — Write `report.md` (25 min)

Write **400–600 words** in the body (excluding headings, tables, code, and the Tools
used disclosure) using the following sections:

1. **Question and data.** State the two questions, the dataset and its size, the
   features used, the targets, the missing-value handling, and the categorical feature
   you encoded. State the positive class.
2. **Method.** Describe the train/validation/test split sizes and seed, how leakage
   was avoided, the candidate models and key settings, how the model was chosen on
   validation, and how the final model was refit and evaluated.
3. **Results.** Include a compact table (metrics for the chosen classifier and
   regressor) and the confusion matrix. Use your own numbers. State the accuracy
   difference from the majority-class baseline in **percentage points (pp)**, and the
   MAE difference from the mean baseline in points.
4. **Interpretation and limitations.** Explain what the model learned (for example
   the largest coefficients or feature importances), the overfitting/underfitting
   evidence, and 2–3 specific limitations (small sample, one split, omitted context,
   measurement error, drift). **Fairness check (required):** compare error rates
   (for example recall or precision) or missingness across a meaningful subgroup, or
   explain why this dataset cannot support that check and what data would be needed.
   **Human-review statement (required):** say how a flag may be used (for example a
   prompt for an advisor conversation, not an automated penalty or high-stakes
   decision), who reviews it, and what safeguards apply. State clearly that
   associations are not causal effects and that a practice model should not drive
   high-stakes decisions.
5. **Tools used (required disclosure).** In one to three sentences, disclose any AI
   assistants, code-generation tools, or external resources you used and how you used
   them (for example: “Used an AI assistant to explain how `OneHotEncoder` handles
   unseen categories; all code, measurements, and prose are my own.”). This disclosure
   is required by the course assessment policy. Using tools as tutors is allowed;
   submitted code, measurements, and prose must be your own, and you must be able to
   explain every part of your submission.

Report rules:

- Use your own measured numbers from your notebook; do not copy the demo or instructor
  guide numbers. If your result differs, report it and explain possible reasons.
- Round percentages to two decimals and regression metrics to three decimals. Use
  **percentage points (pp)** for differences between percentages.
- Do not include code in the report body; keep the notebook for code.

### Step 7 — Self-check and package (10 min)

1. Re-run your notebook from a clean kernel, top to bottom, and confirm zero errors
   and visible outputs.
2. Check the report word count (400–600 words in the body).
3. Complete the self-check in Section 9.
4. Create the zip `week03_<lastname>_<firstname>.zip` containing the folder with
   `analysis.ipynb` (or `analysis.py` + `outputs.txt`), `report.md`, and `figures/`
   if used. Exclude datasets, virtual environments, and notebook checkpoints.

## 7. Evaluation criteria (20 points)

The full descriptors are in `assignment/rubric.md`. A summary:

| Criterion | Points | What the grader checks |
|---|---:|---|
| 1. Data preparation and leakage control | 4 | Missing-value handling, categorical encoding, split-first order, transforms fitted on training rows only, reproducible seed. |
| 2. Model training and validation-based selection | 4 | At least two classifiers and a regression model; sensible settings; comparison on validation; refit on all training rows. |
| 3. Evaluation metrics and confusion matrix | 5 | Correct test metrics for the chosen classifier, labelled confusion matrix, baseline comparison, precision/recall interpretation, regression metrics with units and mean baseline. |
| 4. Overfitting/underfitting analysis, fairness, and human review | 4 | Depth experiment with train/validation evidence; correct diagnosis; remedy; honest limitations; explicit fairness check; explicit human-review statement; no causal overclaims. |
| 5. Report, reproducibility, and Tools used disclosure | 3 | Report 400–600 words with all sections; notebook re-runs; numbers match the report; Tools used disclosure present. |
| **Total** | **20** | |

## 8. Academic integrity

- This is an **individual** assignment. You may discuss concepts, APIs, and
  troubleshooting with classmates, and consult official documentation and course
  materials.
- Write your own notebook/script, produce your own measurements, and write your own
  report. Do not copy another student's code, numbers, or prose, and do not share your
  submission.
- You may reuse and adapt the Week 3 demo code; say so in your report or a comment.
  Cite any external code snippet you reuse.
- Do not fabricate, hand-edit, or round measurements to match a target. Report every
  model you actually ran and every result you obtained, including surprising ones.
- Disclose AI-assistant and external-helper use in the “Tools used” section of
  `report.md` (course policy: `docs/assessment-plan.md` §5). Assistants may be used as
  tutors, but submitted code, measurements, and prose must be your own, and you must
  be able to explain every part of your submission.
- Suspected violations are handled under the course academic integrity policy.

## 9. Self-check before submitting

Tick every box. If you cannot tick a box, fix it before submitting.

- [ ] `analysis.ipynb` (or `analysis.py` + `outputs.txt`) runs top to bottom with zero
      errors and visible outputs; it uses a fixed seed and relative paths only.
- [ ] I created `Pass` and at least one categorical feature, and did not use
      `Final_Exam_Score` as a feature when predicting `Pass`.
- [ ] I split train/test first, then train/validation, and fitted imputation, encoding,
      and scaling on training rows only.
- [ ] I trained at least two classifiers and a linear regression model, compared
      classifiers on validation, and chose one using validation accuracy.
- [ ] I refit the chosen classifier and preprocessing on all training rows, then
      reported once on the test set after validation (with the Session 1 preview caveat).
- [ ] I report accuracy, precision, recall, F1, a labelled confusion matrix, the
      majority-class baseline, and the training accuracy.
- [ ] I report MAE, MSE, RMSE, and R² for the regression model, with units and the mean
      baseline MAE.
- [ ] I include a depth experiment showing training vs validation performance, identify
      underfitting/overfitting with evidence, and name a remedy.
- [ ] `report.md` has a 400–600 word body with Question and data, Method, Results,
      Interpretation and limitations, plus a Tools used disclosure.
- [ ] The report uses my own numbers; percentages have two decimals; regression
      metrics have three decimals; differences between percentages are in percentage
      points.
- [ ] The report states 2–3 limitations, avoids causal claims, and does not present the
      practice model as ready for high-stakes decisions.
- [ ] The report includes an explicit fairness check (subgroup error rates or
      missingness, or why the data cannot support one) and a human-review statement
      (how a flag may be used, who reviews it, and safeguards).
- [ ] The zip opens and contains the required files, excluding datasets, caches, and
      virtual environments.

**End of assignment.**
