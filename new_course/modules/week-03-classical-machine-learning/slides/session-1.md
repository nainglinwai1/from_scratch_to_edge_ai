---
marp: true
theme: week08
paginate: true
size: 16:9
footer: From Scratch to Edge AI · Week 3 · Session 1
---

<!-- _class: lead -->

# From data to a first model

## Week 3 · Session 1 — Classical Machine Learning

105 minutes · Laptop or Colab · No board needed

> **Week 3 takeaway:** Learn the pattern, not the training rows — and prove it on data the model has never seen.

<!--
Speaker notes (0:00–0:01). Welcome to Week 3. Week 2 taught us to inspect and plot data; today we turn data into predictions. Read the takeaway once, slowly: “Learn the pattern, not the training rows — and prove it on data the model has never seen.” Tell students we will repeat it at the end of both sessions, and that Session 2 is where the “prove it” part lives. No board or GPU is needed; everything runs on a laptop.
-->

---

## Where we are: from analysis to prediction

| Week | Question | What you build |
|---|---|---|
| 2 | What is in the data? | Pandas summaries and Matplotlib plots |
| **3 (now)** | Can we predict an outcome from features? | Clean splits and four first models; honest metrics |
| 4 | How do neural networks learn? | A neural network from scratch in NumPy |
| 5–6 | How do we train and evaluate deep models? | PyTorch classifiers and CNNs |

<p class="note">Classical ML is not a warm-up you throw away: on small tabular datasets it is often the right tool, and its vocabulary — features, labels, fit, overfitting — carries straight into deep learning.</p>

<!--
Speaker notes (0:01–0:03). Point to the table. Week 2 gave us the data-analysis skills; today we build the prediction workflow. Session 1 covers data preparation and four first models. Session 2 covers metrics, overfitting, and an end-to-end mini-project. Week 4 explains how neural networks learn, and Weeks 5–6 scale that up. Emphasise that classical ML is still useful for small tables; it is also the shared language for everything later.
-->

---

## Session 1 at a glance

**By the end of this session you can:**

- **LO1** — Distinguish supervised vs unsupervised learning and classification vs regression, and identify features and labels.
- **LO2** — Handle missing values, encode categories, split train/test, and scale features without leakage.
- **LO3** — Fit and predict with logistic regression, KNN, a decision tree classifier, and linear regression.

**Agenda:** Concepts (0:05–0:18) → Data preparation (0:18–0:36) → scikit-learn and logistic regression (0:36–0:47) → **Break (0:47–0:57)** → More models (0:57–1:09) → Comparison, prediction, and demo (1:09–1:24) → Checkpoint, misconceptions, summary (1:24–1:37) → Homework (1:37–1:45)

<!--
Speaker notes (0:03–0:05). Walk through the three outcomes quickly. LO4–LO8 (metrics, overfitting, the end-to-end project, and responsible reporting) are introduced in Session 2 and assessed by the quiz and assignment. Point out the break at 0:47 and the guided demo after 1:09. Tell students to keep the dataset open in Jupyter if they want to follow along, but the live demo is instructor-led.
-->

---

## What is machine learning?

**Traditional programming:** write the rules, feed in data, get answers.

```text
rules + data  →  answers
```

**Machine learning:** feed in data and answers, let the computer find the rules.

```text
data + answers  →  rules
```

- The “rules” are model parameters learned by an algorithm, not hand-written `if` statements.
- We still choose the features, the model, the split, and the metrics — those choices decide whether the result is trustworthy.

<!--
Speaker notes (0:05–0:08). Use the classic contrast: in traditional programming we write the recipe; in machine learning we show examples and the algorithm fits the recipe. Connect to Week 2: the scatter plot of study hours against final score showed a positive trend, but nobody wrote “add 2.6 points per study hour”; the fit in Demo 1 comes from the data. Stress that humans still frame the problem and choose the data, split, and metrics. Ask: “What could go wrong if the examples are biased or messy?” Keep the answer short; we return to it in data preparation.
-->

---

## Three kinds of learning

| Kind | What the data gives | What the model learns | Example |
|---|---|---|---|
| **Supervised** | Inputs **and** labels | A mapping from features to a label | Predict Pass/Fail or an exam score |
| **Unsupervised** | Inputs only | Structure, groups, or compact representations | Group students by study patterns |
| **Reinforcement** | A reward signal through interaction | A policy that maximises reward | A robot learning to navigate |

> This module focuses on **supervised learning**, where every training row has a known answer.

<p class="note">In this course, “label” and “target” mean the same thing: the value we want to predict.</p>

<!--
Speaker notes (0:08–0:10). Define supervised learning as learning from examples with known answers. Unsupervised learning has no labels; clustering is the standard example. Reinforcement learning learns from trial and error and a reward; we mention it so students know the map, but it is not assessed here. Check vocabulary: features are inputs, labels or targets are outputs. Emphasise that supervised learning needs a reliable label; noisy or unfair labels produce noisy or unfair models.
-->

---

## Classification vs regression

| Task | Target type | Question | Examples | Our dataset target |
|---|---|---|---|---|
| **Classification** | Category | Which class? | Spam or not; pass or fail; defect or OK | `Pass`: 1 if `Final_Exam_Score ≥ 70`, else 0 — 196 pass, 154 not pass |
| **Regression** | Number | How much? | Exam score; house price; temperature | `Final_Exam_Score` — ranges 33.2 to 94.9 |

- Classification metrics are about counts of right and wrong classes; regression metrics are about distance from a number.
- We will build **both** from the same five input features.

<!--
Speaker notes (0:10–0:13). Ask students for one classification and one regression example from daily life before revealing the table. Then map both tasks onto our dataset: `Pass` is a derived binary label, and `Final_Exam_Score` is the original numeric target. Point out the balance: 196 pass and 154 not pass, so the majority-class baseline is 56.0% overall (55.71% on the test split). Warn that “logistic regression” is a classification model despite its name; we will see why in a few slides.
-->

---

## Features and labels

| Study_Hours | Attendance_Percentage | Previous_Exam_Scores | Assignment_Completion | Sleep_Hours | **Final_Exam_Score** |
|---:|---:|---:|---:|---:|---:|
| 4.4 | 75.2 | 69.3 | 87.5 | 6.5 | **73.9** |
| 9.6 | 92.8 | 42.9 | 52.9 | 6.5 | **80.6** |
| 7.6 | 82.9 | 58.5 | 93.9 | 6.5 | **83.0** |
| 2.4 | 53.5 | 43.5 | 99.8 | 7.6 | **53.9** |

- **Features (`X`)** — the inputs, usually a 2D table of shape `(n_rows, n_features)`.
- **Labels (`y`)** — the target, usually a 1D vector of length `n_rows`.
- Never put the target inside `X`; that is a shortcut to a meaningless perfect score.

<!--
Speaker notes (0:13–0:15). Walk across one row: five feature values predict the target on the right. Write X as an n-by-d matrix and y as a length-n vector. Use our split: X_train has 280 rows and 6 columns after encoding; y_train has 280 labels. Warn about target leakage: if Final_Exam_Score were left in X, the model would “predict” it trivially and the evaluation would be meaningless. Ask students to identify which columns are features in the raw CSV.
-->

---

## Check your understanding 1

For each scenario, decide **supervised or unsupervised**, and for supervised tasks **classification or regression**.

1. Flag an email as spam or not spam.
2. Predict the price of a used car from its age and mileage.
3. Group customers into segments using only their purchase histories.
4. Predict whether a student will pass, using attendance and study hours.

**Write your answers, then check with your neighbour.**

<!--
Speaker notes (0:15–0:18). Give students 60–90 seconds to write answers, then 30 seconds to compare with a neighbour, then reveal. Answers: 1 supervised, classification (labels are spam/not spam); 2 supervised, regression (price is numeric); 3 unsupervised (no labels; clustering); 4 supervised, classification (two classes). Probe: for scenario 4, what are the features and what is the label? Features are attendance and study hours; label is pass/fail. Keep the pacing brisk; this checkpoint is formative.
-->

---

## Data preparation: the part that decides the result

![Six-step machine-learning workflow: raw data, split into train and test, clean and encode using training rows only, fit, predict, evaluate](assets/ml-workflow.svg)

- Models need **numbers**, **complete rows**, and **comparable scales** — after the split.
- Order: define `X`/`y`, **split first**, then fit every transform on training rows only and transform test.
- The same data can produce a great model or a misleading one depending on these choices.

<!--
Speaker notes (0:18–0:20). Use the diagram as a map for the next four slides. Step 2 is the split: we reserve 70 test rows before touching any statistic. Step 3 fits imputation, encoding, and scaling on the 280 training rows only. The next slides follow that order exactly: split (slide 10), missing values (slide 11), encoding (slide 12), and scaling (slide 13). Say plainly that no imputer, encoder, or scaler may see the test rows.
-->

---

<!-- _class: compact -->

## Train/test split first: reserve the test rows

```python
train_df, test_df = train_test_split(
    df, test_size=0.2, random_state=42,
    stratify=df["Pass"]
)
```

- 350 rows → **280 train / 70 test** (80% / 20%); **stratify** keeps the pass rate similar: 157/280 (56.07%) and 39/70 (55.71%).
- `random_state=42` makes the split reproducible; a different seed gives a different split.
- No imputation, encoding, scaling, or model selection may use the test rows.
- **Preview caveat:** Session 1 looks at these test scores for teaching. That spends the holdout; a real project would set aside fresh test data before a final estimate (Session 2).
- If data is very small, use cross-validation instead of a single split (Session 2).

<!--
Speaker notes (0:20–0:23). Explain why a test set is needed: a stand-in for future students the model has never seen. Do the split before any preprocessing; we now have 280 training rows and 70 test rows. Stratification keeps the class balance close; without it, a 70-row test set could become 50/50 by chance. One test student equals 1.43 percentage points. Warn that changing random_state until the score looks good is cheating. State the preview caveat plainly: Session 1 computes test scores to show fit and predict, but no preprocessing or selection uses them; in a real project, that peek would mean replacing the test set before a final estimate. Session 2 explains the clean protocol with a validation split.
-->

---

<!-- _class: compact -->

## Missing values: fit on training rows only

Now `train_df` has 280 rows and `test_df` has 70. Our data has **10 missing cells**: 5 in `Study_Hours` and 5 in `Attendance_Percentage`.

- Models cannot compute with `NaN`; drop rows (lossy) or **impute** with a training statistic.
- Use the **median** (less sensitive to extremes); fit on the 280 training rows only:

```python
NUM_COLS = ["Study_Hours", "Attendance_Percentage",
            "Previous_Exam_Scores", "Assignment_Completion"]
imputer = SimpleImputer(strategy="median")
imputer.fit(train_df[NUM_COLS])
train_num = imputer.transform(train_df[NUM_COLS])
test_num  = imputer.transform(test_df[NUM_COLS])
```

- Training medians: Study 5.6, Attendance 75.2, Previous 67.5, Assignment 51.75 (full-data attendance 74.6 would leak).
- `Sleep_Hours` is not in `NUM_COLS`: it is banded into `Sleep_Pattern` (next slide), not used directly in `X`.

<!--
Speaker notes (0:23–0:27). Ask what happens if you pass NaN to scikit-learn: it raises an error. State the two choices; we prefer median imputation because dropping rows would throw away 10 of 350 students. Define NUM_COLS explicitly: the four numeric features passed to models. Raw Sleep_Hours is not used directly; we band it into Sleep_Pattern so we can teach encoding, so the feature matrix has four numeric columns plus two sleep indicators. Show the medians. Contrast the full-data attendance median 74.6 with the training median 75.2: using 74.6 would let test rows affect a training-time statistic. Call that leakage.
-->

---

<!-- _class: compact -->

## Encoding categorical variables

`Sleep_Pattern` is text, so after the split we turn it into indicator columns.

| Student | Sleep_Hours | Sleep_Pattern | Short | Typical |
|---|---:|---|---:|---:|
| A | 5.0 | Short | 1 | 0 |
| B | 7.0 | Typical | 0 | 1 |
| C | 9.0 | Long | 0 | 0 |

- **One-hot encoding:** one binary column per category, except one reference category (`drop="first"`).
- Why drop one? For linear models, all columns would be perfectly correlated (the “dummy variable trap”); the dropped category becomes the baseline.
- Fit on **training rows only** and keep the same columns for test rows: `OneHotEncoder(drop="first", handle_unknown="ignore", sparse_output=False)`.
- Raw `Sleep_Hours` is not used directly in `X`: the model matrix is the four numeric features plus the two `Sleep_Pattern` indicators. `pd.get_dummies` is fine for quick exploration; the encoder is safer across train/test.

<!--
Speaker notes (0:27–0:30). Use the three-student table to define one-hot encoding. Categories are sorted alphabetically, so Long is first and gets dropped; the remaining columns are Sleep_Pattern_Short and Sleep_Pattern_Typical. Explain the dummy variable trap in one sentence. Stress that the encoder must see only training categories; handle_unknown='ignore' prevents an unseen category at prediction time from crashing the pipeline. State clearly that raw Sleep_Hours is not used directly in X: the six model features are four numeric columns plus two sleep indicators. Mention pd.get_dummies as a quick check, but the demo fits the encoder on train only.
-->

---

## Feature scaling: make distances fair

**StandardScaler** transforms each feature to zero mean and unit variance:

```text
z = (x − training_mean) / training_standard_deviation
```

- Fit on training rows only; transform train, validation, and test with the same values.
- Why it matters: attendance ranges roughly 50–100, while study hours range about 1–10. Without scaling, a 20-point attendance difference dominates a 2-hour study difference in Euclidean distance.
- **Scale-sensitive:** KNN, logistic regression with regularisation. **Scale-insensitive:** decision trees.
- Our scaler means: Study 5.502, Attendance 74.765, Previous 67.334, Assignment 51.494.

<!--
Speaker notes (0:30–0:33). Write the z-score formula. Ask which model breaks without scaling: KNN, because it ranks neighbours by distance; the largest-range feature dominates. Logistic regression also benefits because regularisation treats coefficients on a common scale. Decision trees split one feature at a time, so monotone rescaling does not change their splits. Give the concrete comparison: a 20-point attendance gap is 20 units, a 2-hour sleep gap is 2 units; after standardisation both are expressed in standard deviations. Now that the split, imputation, and encoding are done, we scale the six model features; the scaler is fitted on train only.
-->

---

## Check your understanding 2: spot the leak

A classmate writes:

```python
df = df.fillna(df.median())              # A
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42)
scaler = StandardScaler().fit(X)         # B
```

1. Which line leaks test information, and why?
2. What is the correct order of split, impute, encode, and scale?
3. Should the one-hot encoder be fitted on all 350 rows?

<!--
Speaker notes (0:33–0:36). Give 90 seconds, then reveal. Answers: line A computes medians on all rows before splitting, so test values influence training; line B fits the scaler on all of X, including test rows. The correct order is split first, then fit imputer/encoder/scaler on training rows only, then transform validation and test with those fitted objects. The encoder should not be fitted on all 350 rows for the same reason; categories are learned from training rows and unseen categories are ignored at prediction time. Ask students to name the general term: data leakage.
-->

---

## The scikit-learn workflow: fit, then predict

```python
from sklearn.linear_model import LogisticRegression

model = LogisticRegression(max_iter=1000, random_state=42)
model.fit(X_train_scaled, y_train)         # learn parameters
y_pred = model.predict(X_test_scaled)      # apply to new rows
proba  = model.predict_proba(X_test_scaled)[:, 1]
```

- `X` must be 2D (rows × features); `y` is 1D for these tasks.
- `fit` learns from training data; `predict` does not change the model.
- Every estimator in this module uses the same pattern; only the class and a few settings change.
- `random_state` controls randomness (for example, the split or tree tie-breaking).

<!--
Speaker notes (0:36–0:39). This is the single most important API pattern of the week. Point out the three steps: instantiate, fit, predict. `predict_proba` returns one column per class; we take column 1 for P(Pass). Remind students that X_train_scaled has 280 rows and 6 columns, while y_train has 280 labels. `fit` learns from training data only; `predict` applies the learned parameters. Tell them the next three slides introduce the four models, and the demo will fit all four with this exact pattern.
-->

---

## First model: logistic regression

- **Classification**, despite the name: it predicts the probability of `Pass = 1`.

```text
z = b0 + b1·x1 + b2·x2 + ... + bd·xd
p = 1 / (1 + e^(−z))            threshold 0.5 → class 1
```

- Coefficients are **log-odds** on standardized features: a positive coefficient pushes the predicted probability toward `Pass`.
- In the demo, `Study_Hours` has coefficient **2.135**; `exp(2.135) ≈ 8.46`, so one training standard deviation (2.62 study hours) multiplies the fitted odds by about 8.5, holding the other features fixed.
- That is an **association in this fitted model**, not proof that forcing a student to study more causes a pass.
- Outputs: `predict` gives 0/1; `predict_proba` gives the probability.

<!--
Speaker notes (0:39–0:43). Address the name first: logistic regression is a classification method because it models a probability for a binary outcome; the “regression” refers to the linear score inside the sigmoid. Write the log-odds equation and the sigmoid. Explain the coefficient scale: because features are standardised, coefficients are comparable in magnitude. The Study_Hours coefficient 2.135 corresponds to an odds ratio of 8.457; one standard deviation is 2.62 hours on the training rows. Add the causal caution strongly: this is an observational association, not an intervention effect. Mention that `predict_proba` gives a score, not a guarantee, and that thresholds can be changed in Session 2's discussion.
-->

---

## Your first fit and predict (preview)

```python
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score

log_reg = LogisticRegression(max_iter=1000, random_state=42)
log_reg.fit(X_train_scaled, y_train)
y_pred = log_reg.predict(X_test_scaled)

print(accuracy_score(y_train, log_reg.predict(X_train_scaled)))
print(accuracy_score(y_test, y_pred))
```

- Demo preview: training accuracy **83.57%**, test accuracy **90.00%**.
- We are not choosing a model from this number yet. Session 2 explains why a test score used for selection is no longer a fair test score.

<!--
Speaker notes (0:43–0:47). Run through the code line by line. The first accuracy uses the training rows; the second uses the 70 test rows. Read the numbers: 83.57% on training and 90.00% on test. Ask: “The test score is higher than the training score. Does that mean the model is perfect?” No: the test set is small, and this split happened to be easier. Hold that thought; right after the break we meet three more models, and Session 2 shows how to compare them properly. Announce the break at 0:47 and tell students to return at 0:57.
-->

---

<!-- _class: dense -->

## K-nearest neighbours (KNN)

- **How it predicts:** store the training rows; find the `k` nearest rows to a new student; take a majority vote of their labels.
- **`k = 5` in the demo:** a small `k` is flexible but noisy; a large `k` is smoother but can blur real boundaries.
- **Needs scaling:** distances are computed from feature values; unscaled attendance would dominate study hours.
- **Strengths:** simple, no training-time optimisation, naturally non-linear.
- **Weaknesses:** prediction can be slow on large data, sensitive to irrelevant features and to `k`, and it “memorises” the training set.

```python
knn = KNeighborsClassifier(n_neighbors=5)
knn.fit(X_train_scaled, y_train)
y_pred = knn.predict(X_test_scaled)
```

<!--
Speaker notes (0:57–1:01). Ask students to describe how KNN would classify a new student with 8 study hours and 95% attendance if k=5. It finds the five closest training rows in scaled feature space and takes the majority vote. Discuss k: k=1 memorises; very large k underfits. Emphasise scaling: KNN is the model that most clearly needs it. Point out that KNN has no learned coefficients; “training” is just storing the rows, which is why prediction cost grows with dataset size. The demo's preview is 86.43% train and 85.71% test; we will not rank models from that preview.
-->

---

## Decision tree classifier

- **How it predicts:** ask a sequence of yes/no questions about features, then assign the majority class in the final leaf.
- **`max_depth=3`** limits the tree to three questions deep: small, readable, less prone to memorising noise.
- Without a limit, a tree can keep splitting until every training row is isolated — training accuracy reaches 100%, while validation accuracy may fall (Session 2).
- **Feature importances** show how much each feature reduced impurity; for the depth-3 tree fitted on the 280 training rows, `Study_Hours` 0.409, `Attendance` 0.303, `Previous` 0.289, the rest 0.000.
- **Does not need scaling**; trees split features one at a time.

```python
tree = DecisionTreeClassifier(max_depth=3, random_state=42)
tree.fit(X_train, y_train)
y_pred = tree.predict(X_test)
```

<!--
Speaker notes (1:01–1:05). Walk through the idea of a decision tree: a flowchart of feature thresholds. With max_depth=3 the preview tree has depth 3 and 8 leaves. Feature importances are useful for a quick look, but warn that they are not causal and can split credit between correlated features. Explain why scaling is unnecessary: splits depend only on the order of values, not on their units. Preview scores: 82.86% train and 91.43% test; again, a preview. Tell students the unlimited-tree overfitting story comes in Session 2 with a depth curve.
-->

---

## Linear regression

- **Regression:** predict a continuous number with a weighted sum plus intercept.

```text
score_hat = b0 + b1·Study + b2·Attendance + b3·Previous + ...
```

- Fit by **least squares**: choose coefficients that minimise the sum of squared prediction errors on the training rows.
- Coefficients are in **exam points per unit** (or per category relative to the baseline). In our preview:
  `Study_Hours +2.64`, `Attendance +0.29`, `Previous +0.32`, `Assignment +0.08` points per unit.
- The new-student profile (8 h, 95%, 80, 100%, 8 h) predicts **91.98** points.
- **Cautions:** assumes additive straight-line effects; no extrapolation beyond observed ranges; correlation is not causation.

<!--
Speaker notes (1:05–1:09). Write the linear equation and explain least squares in words: the fit penalises large squared errors most heavily, which is why a few outliers can pull the line. Read the coefficients in units: each extra study hour is associated with +2.64 points in this fitted model, holding the other features fixed; each attendance percentage point is +0.29. Show the new-student calculation result 91.98 (we will see the full breakdown in Demo 1). Warn about extrapolation: a student with 20 study hours is outside the observed range, and the straight line is not evidence there. Also note that the linear model predicts a score, not a pass/fail class.
-->

---

<!-- _class: dense -->

## Four models, one interface

| Model | Task | Key setting | Needs scaling? | What it gives you |
|---|---|---|---|---|
| Logistic regression | Classification | `max_iter=1000` | Yes (regularised, comparable coefficients) | Probabilities and log-odds coefficients |
| K-nearest neighbours | Classification | `n_neighbors=5` | **Yes — distance-based** | Local, non-linear decisions |
| Decision tree | Classification (or regression) | `max_depth=3` | No | Readable thresholds and feature importances |
| Linear regression | Regression | none | No (predictions unchanged by scaling) | A weighted equation in outcome units |

- All four use `fit(X_train, y_train)` and `predict(X_new)`; choose the **task first**, then the model.
- A more complex model is not automatically better on a small tabular dataset.

<!--
Speaker notes (1:09–1:12). Summarise the four models as a decision aid: classification versus regression comes first. Logistic regression gives coefficients and probabilities; KNN gives local non-linear boundaries but needs scaling; a shallow tree is readable; linear regression gives a direct equation. Stress that linear regression's predictions do not change under scaling, though coefficients do. The “more complex is better” instinct is tested in Session 2 when an unlimited tree overfits while a simple linear model generalises. Keep this table handy for the checkpoint.
-->

---

## Reading a first prediction

New student profile: **8.0 study hours, 95% attendance, 80 previous score, 100% assignments, 8.0 sleep hours** → `Sleep_Pattern = Typical`.

| Model | Prediction | Model output |
|---|---|---|
| Logistic regression | Pass | P(Pass) = 0.9994 |
| KNN (k=5) | Pass | P(Pass) = 1.0000 |
| Decision tree (max_depth=3) | Pass | P(Pass) = 0.9710 |
| Linear regression | **91.98 points** | a score, not a class |

- The profile is strong but near the top of the observed ranges: `Assignment_Completion` 100.0 is 0.2 above the training maximum 99.8. Check ranges before trusting a prediction.
- Probabilities near 1.0 look confident, but they are model scores, not guarantees. Calibration and fairness are separate questions we will discuss in Session 2.

<!--
Speaker notes (1:12–1:16). Walk through the table. The logistic model gives a 99.94% probability of passing; KNN is effectively 1.0; the tree gives 97.10%; linear regression predicts 91.98 points. Ask why the probabilities are so extreme: the profile is near the top of the data, and the model is confident. Remind students that a probability is not a promise and that a model can be overconfident. Also note that linear regression gives a number, so you would need a threshold to turn it into a pass/fail decision. This leads into the demo.
-->

---

## Guided demo: from CSV to predictions

Run `demos/week03_demo_1_data_prep_models.ipynb`; it follows the exact workflow on screen.

| Step | Output |
|---|---|
| Load + inspect | 350 rows, 6 columns, 10 missing cells; 196 pass / 154 not pass |
| Split | 280 train / 70 test; stratified pass counts 157 and 39 |
| Impute + encode | training medians; two `Sleep_Pattern` indicator columns |
| Classifiers (train / test) | Logistic 83.57% / 90.00%; KNN 86.43% / 85.71%; Tree 82.86% / 91.43% |
| Linear regression (test) | R² 0.874; MAE 3.504 points; RMSE 4.313 points |

<p class="note">Session 1 teaching preview: no preprocessing or model selection uses these 70 test rows, but looking at their scores spends the holdout. A real project would set aside fresh test data before a final estimate; Session 2 explains the validation-first protocol.</p>

<!--
Speaker notes (1:16–1:24). Open the notebook and walk through the cells live if time allows; otherwise summarise the outputs. Point to the missing-cell counts and the training medians. Show that the Feature matrix is 280 × 6 and 70 × 6. Read the preview table. Highlight the linear regression metrics: R² 0.874 on test, MAE 3.504 points, RMSE 4.313 points. Then pause and ask: “The tree beats logistic regression on this test table. Does that mean we should ship the tree?” Let a few answers land, then explain that no preprocessing or model selection used the test rows, but looking at their scores spends the holdout: Session 1 test scores are a teaching preview, and Session 2 selects on validation before reporting a final test estimate with that caveat. The notebook saves `session1_results.json` and the scatter figure.
-->

---

## Check your understanding 3

1. Which model would you choose to predict a numeric exam score: logistic regression, KNN, or linear regression?
2. Why does KNN need feature scaling while a decision tree does not?
3. A classmate imputes missing values on all 350 rows before calling `train_test_split`. What is wrong, and what should they do instead?
4. A categorical feature has 5 categories; you one-hot encode with `drop="first"`. How many indicator columns do you get?

<!--
Speaker notes (1:24–1:28). Give 90 seconds, then reveal. Answers: 1 linear regression (the target is continuous); logistic regression and KNN are classifiers. 2 KNN uses distances, so large-range features would dominate; trees split one feature at a time and are invariant to monotone rescaling. 3 It leaks test information into the training medians; split first and fit the imputer on training rows only. 4 Four columns, because one of the five categories is the dropped baseline. Ask students to connect question 3 to the term data leakage.
-->

---

## Common misconceptions

| Misconception | Correction |
|---|---|
| “Logistic regression is a regression model.” | It predicts a **class** (or class probability). “Regression” refers to the linear score inside the sigmoid. |
| “Higher training accuracy means a better model.” | Training accuracy only measures memorisation; compare with validation/test accuracy. |
| “A more complex model is always better.” | On small tabular data, simple models can win; validate the choice. |
| “Impute and scale on all rows, then split.” | That leaks test information; **split first**, then fit transforms on training rows only. |
| “KNN does not need scaling.” | KNN is distance-based; unscaled features dominate the vote. |
| “A strong correlation proves causation.” | It does not; models describe associations in the observed data. |

<!--
Speaker notes (1:28–1:32). Go down the table quickly; these are the errors we see most often in exercises. For the first row, connect back to the sigmoid slide. For the second and third, preview Session 2's validation split and depth curve. For the fourth, repeat the split-first rule. For the last row, use the Study_Hours coefficient: it is an association, and a randomised or well-controlled study would be needed for causal claims. Ask students which misconception they find most tempting.
-->

---

## Session 1 summary

> **Learn the pattern, not the training rows — and prove it on data the model has never seen.**

- ML learns a mapping from **features (`X`)** to a **label or target (`y`)**; supervised tasks are **classification** (class) or **regression** (number).
- Split first; fit imputers, encoders, and scalers on **training rows only**; never leak test information.
- All four models share `fit` / `predict`; choose the task first, then the model.
- The test preview shows all four models learn something useful — but Session 2 will give us the tools to compare them honestly.

<!--
Speaker notes (1:32–1:37). Read the takeaway again. Summarise the three blocks: concepts, preparation, models. Emphasise the split-first rule and the fit/predict interface. Remind students that the Session 1 preview test numbers are not the final answer; Session 2 adds precision, recall, F1, MAE, MSE, R², validation splits, and overfitting diagnosis. Ask for one-sentence answers to “What is one thing that could make a test score look better than it really is?” Accept answers such as leakage, tuning on test, small test set, or a lucky split.
-->

---

## Homework and next session

**Before Session 2:**

1. Read `lessons/session-1.md` and skim `lessons/session-2.md` through §2.
2. Run `demos/week03_demo_1_data_prep_models.ipynb` top to bottom.
3. Complete **Exercise 1** (data preparation, ~25 min) and **Exercise 2** (model fitting, ~30 min). Attempt them before opening the solutions.
4. Install the requirements if you have not already: `python -m pip install -r requirements.txt`.

**Next session:** metrics from a confusion matrix; MAE, MSE, R²; train/validation/test; overfitting; an end-to-end mini-project; assignment briefing.

**Exit ticket:** name one thing that can make a test score look better than it really is.

<!--
Speaker notes (1:37–1:45). Read the homework list and check that students know where the files are. Exercise 1 practises the preparation pipeline; Exercise 2 fits the four models and predicts a new student. Remind them to attempt exercises before reading solutions. Preview Session 2: confusion matrix, precision/recall/F1, MAE/MSE/R², validation splits, overfitting, the mini-project, and the assignment. Collect the exit ticket: valid answers include data leakage, imputing before splitting, tuning on the test set, a small test split, or selecting the best of many runs on the same test set. End by repeating the takeaway one last time.
-->
