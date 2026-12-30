# Week 3 — Classical Machine Learning

**Course:** From Scratch to Edge AI (12 weeks)
**Week:** 3 of 12 · **Sessions:** 2 × 105 min (fits 90–120 min slots)
**Audience:** Learners who completed Weeks 1–2 (Python, NumPy, Pandas, Matplotlib)
**Language:** English

---

## What this week is about

Week 2 taught students to inspect and plot data. Week 3 turns that data into
predictions with classical machine learning: framing a supervised problem, preparing
tabular data without leakage, fitting four first models with scikit-learn, and then
evaluating them honestly with a validation split, a confusion matrix, and regression
metrics. Students finish with an end-to-end mini-project and a 20-point applied report.
The workflow and vocabulary — features, labels, fitting, overfitting, held-out
evaluation — carry directly into Week 4 (neural networks from scratch) and Week 6
(CNNs).

> **Takeaway:** Learn the pattern, not the training rows — and prove it on data the
> model has never seen.

## Learning objectives

By the end of this module, students can:

1. **LO1** — Distinguish supervised vs unsupervised learning and classification vs regression, and identify features and labels in a dataset.
2. **LO2** — Handle missing values, encode categorical variables, split train/test/validation, and scale features without data leakage.
3. **LO3** — Fit and predict with logistic regression, K-nearest neighbours, a decision tree classifier, and linear regression.
4. **LO4** — Compute and interpret accuracy, precision, recall, F1, and a confusion matrix, including the effect of the positive class.
5. **LO5** — Compute and interpret MAE, MSE, RMSE, and R², with units and a mean baseline.
6. **LO6** — Diagnose overfitting and underfitting from training vs validation performance and use train/validation/test splits correctly.
7. **LO7** — Build and evaluate an end-to-end scikit-learn mini-project with honest, held-out evaluation.
8. **LO8** — Report results responsibly: state limitations, distinguish association from causation, and discuss fairness and human review.

## Session map

| Session | Focus | Key activities |
|---|---|---|
| **Session 1** | From data to a first model | What ML is; supervised vs unsupervised; classification vs regression; split first, then missing values, one-hot encoding, scaling; `fit`/`predict`; logistic regression, KNN, decision tree, linear regression; Demo 1; Checkpoints 1–3 |
| **Session 2** | Measuring what a model learned | Confusion matrix; accuracy, precision, recall, specificity, F1; MAE, MSE, RMSE, R²; train/validation/test; model comparison; overfitting depth curve; five-fold CV; calibration and subgroup checks; end-to-end mini-project with Demo 2; assignment briefing |

## Verified reference results

Dataset: `demos/data/student_performance_dataset.csv`, 350 rows, 5 numeric columns
and 1 numeric target, 10 missing cells (5 `Study_Hours`, 5 `Attendance_Percentage`).
Derived targets/features: `Pass = (Final_Exam_Score >= 70)` (196 pass / 154 not pass)
and `Sleep_Pattern` (Short < 6 h, Typical 6–8 h inclusive, Long > 8 h; 81 / 180 / 89).
Models use the four numeric features in `NUM_COLS` plus two `Sleep_Pattern` indicators;
raw `Sleep_Hours` is banded into `Sleep_Pattern` and not used directly in `X`.
Seed 42; stratified splits: 280 train / 70 test, then 196 train / 84 validation.
Preprocessing (median imputation, one-hot encoding with `drop="first"`, standardisation)
is fitted on training rows only.

**Session 1 preview — 280 train / 70 test (single split, not model selection; no preprocessing or selection uses test rows, but the peek spends the holdout — a real project would use fresh test data):**

| Model | Train | Test |
|---|---:|---:|
| Logistic regression | 83.57% accuracy | 90.00% accuracy |
| KNN (k=5) | 86.43% accuracy | 85.71% accuracy |
| Decision tree (max_depth=3) | 82.86% accuracy | 91.43% accuracy |
| Linear regression | R² 0.833 | R² 0.874; MAE 3.504; RMSE 4.313 |

**Session 2 — validation (196 train / 84 validation), final test (70), and CV:**

| Model | Validation accuracy |
|---|---:|
| Logistic regression (selected) | **88.10%** |
| KNN (k=5) | 72.62% |
| KNN (k=7) | 71.43% |
| Decision tree (max_depth=3) | 73.81% |
| Decision tree (unlimited) | 70.24% (train 100.00%) |

- Final test confusion matrix `[[29, 2], [5, 34]]`: accuracy **90.00%** (63/70),
  precision **94.44%**, recall **87.18%**, specificity **93.55%**, F1 **90.67%**;
  majority-class baseline **55.71%**. This is a teaching estimate: Session 1 previewed
  the same split; a real project would use fresh test data before a final estimate.
- Flipping the positive class to `Not pass`: precision **85.29%**, recall **93.55%**,
  F1 **89.23%**.
- Final linear regression on test: MAE **3.504 points**, MSE **18.605 points²**,
  RMSE **4.313 points**, R² **0.874**; mean-baseline MAE **9.781 points**.
- Five-fold cross-validation on the 280 training rows: **83.21% ± 2.42 pp**
  (folds 80.36%, 87.50%, 83.93%, 82.14%, 82.14%).
- Calibration bins (test, 70 students): 0.8–1.0 bin n=26, mean predicted 0.942 vs
  observed pass 96.15%; 0.4–0.6 bin n=7, 0.510 vs 85.71%. Subgroup check by
  `Sleep_Pattern` (precision/recall): Long n=13 100.00%/85.71%; Short n=19
  90.91%/83.33%; Typical n=38 94.74%/90.00% (small proxy groups, not a fairness audit).
- Session 2 depth-3 tree importances (196 training rows): Study 0.3937, Assignment
  0.2262, Attendance 0.2041, Previous 0.1609, Sleep_Short 0.0151, Sleep_Typical 0.0000;
  Session 1 280-row tree: Study 0.4086, Attendance 0.3027, Previous 0.2887, rest 0.0000.
- New-student profile (8 h study, 95% attendance, 80 previous, 100% assignments,
  8 h sleep): linear prediction **91.98**; logistic P(Pass) **0.9994**; KNN
  **1.0000**; tree **0.9710**.
- Stack: Python 3.12, scikit-learn 1.9.0, pandas 3.0.5, NumPy 1.26.4,
  Matplotlib 3.10.9. Runtimes on the reference laptop: Demo 1 about 1.5 s, Demo 2
  about 1.8 s (notebooks execute top to bottom with zero errors).

Machine-readable records: `demos/artifacts/session1_results.json` and
`demos/artifacts/session2_results.json`. Metrics and splits reproduce from seed 42;
runtimes are machine-dependent.

## Module contents

| Path | What it is |
|---|---|
| `instructor-guide.md` | At-a-glance table, LO→evidence map, minute-by-minute Session 1/2 plans with slide numbers, teaching notes, worked examples, demo/lab instructions, troubleshooting, assessment summary, bridge to Week 4 |
| `lessons/session-1.md`, `lessons/session-2.md` | Complete written lessons with worked arithmetic, code blocks, checkpoints, and misconceptions |
| `scripts/video-session-1.md`, `scripts/video-session-2.md` | Video recording scripts with per-slide timestamps, narration, cues, and word counts |
| `slides/session-1.md`, `slides/session-2.md` | Marp slide decks (27 and 25 slides), shared theme in `slides/theme.css`; exports in `slides/export/` |
| `demos/` | Executed demo notebooks, `week03_support.py`, dataset copy, artifacts (figures + JSON), README |
| `exercises/` | Three student exercise notebooks (zero outputs, TODOs), executed solutions, README |
| `examples/real-world-case-study.md` | Original illustrative early-warning advising case study with discussion questions and verified sources |
| `quiz/quiz.md`, `quiz/answer-key.md` | 30-point quiz and annotated answer key with LO map and marking guidance |
| `assignment/assignment.md`, `assignment/rubric.md` | 20-point Applied Machine Learning Report brief and rubric |
| `references.md` | Annotated, verified sources (27 entries, accessed 2026-12-30) |

## Setup

```bash
cd modules/week-03-classical-machine-learning
python -m pip install -r requirements.txt
jupyter lab demos/week03_demo_1_data_prep_models.ipynb
```

The dataset is already in `demos/data/student_performance_dataset.csv`; no network
downloads are needed. The demo and solution notebooks use the `coursevenv` kernel in
the reference environment; if you create your own virtual environment, register it once
with `python -m ipykernel install --user --name week03venv --display-name "Week 3 venv"`
and select that kernel in Jupyter.

Run order:

1. `demos/week03_demo_1_data_prep_models.ipynb` — data preparation, four first models,
   new-student prediction, `artifacts/session1_results.json`.
2. `demos/week03_demo_2_evaluation_project.ipynb` — validation comparison, depth curve,
   five-fold CV, final test evaluation, calibration and subgroup checks, regression,
   `artifacts/session2_results.json` and three figures.
3. `exercises/exercise_1_data_prep_encoding_split.ipynb`,
   `exercise_2_model_fitting_comparison.ipynb`, `exercise_3_metrics_overfitting.ipynb`
   — attempt before opening `exercises/solutions/`.

## Assessment

- **Exercises:** three formative notebooks (data preparation ~25 min; model fitting
  comparison ~30 min; metrics/overfitting/fairness reflection ~30 min) with fully
  executed solutions.
- **Quiz:** 10 MCQ + 5 short answer + 2 applied calculations = 30 points; 30 minutes;
  individual, closed-book; formula sheet included; answer key with LO map and marking
  guidance.
- **Assignment:** Applied Machine Learning Report (20 points): clean/encode without
  leakage, split train/validation/test, train at least two classifiers and a regression
  model, report metrics and a confusion matrix, analyse overfitting, include an
  explicit fairness check and human-review statement, write a 400–600 word report
  with a required “Tools used” disclosure, and submit a reproducible notebook. Rubric
  in `assignment/rubric.md` (criteria total 20).

## Status

Independently reviewed and **approved with minor revisions** (2026-12-30; see `new_course/review/week-03-quality-review.md`); all findings and residual editorial items are closed. Published in the course repository and on the course portal: https://nainglinwai1.github.io/from_scratch_to_edge_ai/
