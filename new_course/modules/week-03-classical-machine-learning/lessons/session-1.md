# Week 3 · Session 1 — From data to a first model

| Field | Value |
|---|---|
| **Module** | Week 3 — Classical Machine Learning (From Scratch to Edge AI) |
| **Session** | 1 of 2 |
| **Duration** | 105 minutes (fits a 90–120 minute slot) |
| **Audience** | University students and hobbyists who completed Weeks 1–2 |
| **Prerequisites** | Python basics; NumPy, Pandas, and Matplotlib from Weeks 1–2 |
| **Materials** | `demos/data/student_performance_dataset.csv`; `demos/week03_demo_1_data_prep_models.ipynb`; slides; paper or notes |
| **Learning objectives addressed** | LO1, LO2, LO3 (LO4–LO8 previewed in Session 2) |

> **Week 3 takeaway:** Learn the pattern, not the training rows — and prove it on data the model has never seen.

## Session plan

| Time | Section | Content |
|---|---|---|
| 0:00–0:05 | 1. Welcome and roadmap | Week 2 → Week 3 → Week 4; session goals. |
| 0:05–0:18 | 2. What machine learning is | Supervised vs unsupervised; classification vs regression; features and labels; Check 1. |
| 0:18–0:36 | 3. Preparing data | Train/test split first; then missing values, one-hot encoding, scaling; leakage; Check 2. |
| 0:36–0:47 | 4. scikit-learn and logistic regression | The `fit`/`predict` API; first classifier; preview code. |
| 0:47–0:57 | Break | — |
| 0:57–1:09 | 5. Three more models | KNN, decision tree, linear regression; model comparison. |
| 1:09–1:24 | 6. Comparison, first prediction, and the demo | Four-model comparison; new-student profile; guided walkthrough of Demo 1. |
| 1:24–1:37 | 7. Checkpoint, misconceptions, summary | Check 3; common errors; recap. |
| 1:37–1:45 | 8. Homework and preview | Exercises 1–2; Session 2 preview; exit ticket. |

---

## 1. Welcome and roadmap

Week 2 gave us the tools to inspect and visualise data. This session turns that data into predictions. By the end, you will be able to frame a supervised learning problem, prepare a table for scikit-learn without leaking information from the test set, and fit four first models on the student-performance dataset. Session 2 adds the evaluation tools — a confusion matrix, precision and recall, regression metrics, a validation split, and an overfitting diagnosis — and an end-to-end mini-project.

The four models share one interface and one dataset:

| Model | Task in this session | Key setting |
|---|---|---|
| Logistic regression | Classify `Pass` (0/1) | `max_iter=1000` |
| K-nearest neighbours (KNN) | Classify `Pass` (0/1) | `n_neighbors=5` |
| Decision tree classifier | Classify `Pass` (0/1) | `max_depth=3` |
| Linear regression | Predict `Final_Exam_Score` | none |

Classical machine learning is not a disposable warm-up. On small tabular datasets it is often the right tool, and its vocabulary — features, labels, fitting, overfitting — carries straight into deep learning in Weeks 4–6.

---

## 2. What machine learning is

### 2.1 Programming with rules versus learning from examples

In traditional programming we write the rules, feed in data, and get answers:

```text
rules + data  →  answers
```

If we wanted to flag failing students by hand, we might write “if the final score is below 70, mark fail.” In machine learning we reverse the direction:

```text
data + answers  →  rules
```

We show the algorithm examples — rows with features and a known outcome — and it fits parameters that map features to the outcome. The result is not a hand-written list of `if` statements; it is a set of numbers (coefficients, thresholds, or stored neighbours) that the algorithm chose to fit the training data. Humans still frame the problem, choose the features, decide the split, pick the model, and choose the metrics. Those choices decide whether the result is trustworthy.

### 2.2 Supervised, unsupervised, and reinforcement learning

- **Supervised learning** uses inputs and labels. The model learns a mapping from features to a label. All tasks in this module are supervised because every training row has a known answer.
- **Unsupervised learning** uses inputs only. The model looks for structure, such as groups of similar customers or a compact representation of high-dimensional data.
- **Reinforcement learning** learns from interaction and a reward signal. It is how agents learn games and control tasks; it is outside this module’s scope.

Here, **label** and **target** mean the same thing: the value we want to predict.

### 2.3 Classification and regression

Supervised tasks divide by whether the target is a category or a number:

| Task | Target | Question | Example |
|---|---|---|---|
| Classification | Category | Which class? | Spam or not spam; pass or fail |
| Regression | Number | How much? | Exam score; house price; temperature |

Our dataset supports both. The raw file has 350 rows and six columns: five numeric inputs (`Study_Hours`, `Attendance_Percentage`, `Previous_Exam_Scores`, `Assignment_Completion`, `Sleep_Hours`) and the numeric target `Final_Exam_Score`, which ranges from 33.2 to 94.9. We derive:

```python
df["Pass"] = (df["Final_Exam_Score"] >= 70).astype(int)
```

There are 196 pass rows and 154 not-pass rows. The overall pass rate is 196 / 350 = 0.5600, or 56.00%. So `Pass` is a reasonably balanced binary classification target; a model that always predicts `Pass` would score 56.00% accuracy overall, and 55.71% on our test split. That will be our baseline in Session 2.

### 2.4 Features and labels

**Features (`X`)** are the inputs, arranged as a two-dimensional table with one row per example and one column per feature. **Labels (`y`)** are the target, a one-dimensional vector with one value per row. For example:

| Study_Hours | Attendance_Percentage | Previous_Exam_Scores | Assignment_Completion | Sleep_Hours | Final_Exam_Score |
|---:|---:|---:|---:|---:|---:|
| 4.4 | 75.2 | 69.3 | 87.5 | 6.5 | 73.9 |
| 9.6 | 92.8 | 42.9 | 52.9 | 6.5 | 80.6 |

The first five columns are features; the last column is the target. Never leave the target inside `X`: if `Final_Exam_Score` stays in the feature table, the model can predict it trivially, and the evaluation becomes meaningless. This is a form of **target leakage**.

#### Check your understanding 1

Classify each scenario as supervised or unsupervised; for supervised tasks, say whether it is classification or regression.

1. Flag an email as spam or not spam.
2. Predict the price of a used car from its age and mileage.
3. Group customers into segments using only their purchase histories.
4. Predict whether a student will pass, using attendance and study hours.

<details>
<summary>Show answer</summary>

1. Supervised classification: the label is spam/not spam, a category.
2. Supervised regression: the price is a continuous number.
3. Unsupervised clustering: there are no labels; the goal is to discover groups.
4. Supervised classification: the target is pass/fail, a category; features are attendance and study hours.

Notice that the task is defined by the target, not by the algorithm. Logistic regression is a classification method despite its name, and a decision tree can be used for either task.

</details>

---

## 3. Preparing data

Models need numbers, complete rows, and comparable scales. The order of operations matters: define `X` and `y` (§2.4), **split first**, then fit every transform on training rows only, and apply those fitted transforms to test rows. This section follows that order.

For modelling, raw `Sleep_Hours` is **not** used directly. We band it into the categorical feature `Sleep_Pattern` and one-hot encode that feature, so the model matrix `X` has four numeric features plus two sleep indicators. The four numeric features are:

```python
NUM_COLS = [
    "Study_Hours",
    "Attendance_Percentage",
    "Previous_Exam_Scores",
    "Assignment_Completion",
]
```

### 3.1 Train/test split first

We hold out a test set as a stand-in for future students the model has never seen:

```python
from sklearn.model_selection import train_test_split

train_df, test_df = train_test_split(
    df, test_size=0.2, random_state=42, stratify=df["Pass"]
)
```

The arithmetic: 350 rows × 0.8 = 280 training rows and 350 × 0.2 = 70 test rows. Because we used `stratify=df["Pass"]`, both parts keep the pass rate close to the overall 56.00%:

| Part | Rows | Pass | Pass rate |
|---|---:|---:|---:|
| Training | 280 | 157 | 157 / 280 = 56.07% |
| Test | 70 | 39 | 39 / 70 = 55.71% |

The test rows are **reserved**: no imputation medians, encoder categories, scaling means, or model-selection decisions may use them. The `random_state=42` makes the split reproducible; a different seed gives a different split. With only 70 test rows, one student changes accuracy by 1 / 70 = 0.0143, or **1.43 percentage points**, so a 70-row test set is precise only to within a few percentage points. Do not change the seed until the score looks good; that is a form of cheating.

**Preview caveat.** In Session 1 we compute scores on these test rows to show `fit` and `predict` in action. No preprocessing or model selection uses the test rows, but looking at their scores still spends the holdout. In a real project, you would set aside fresh test data before a final estimate; Session 2 explains the validation-first protocol and keeps this caveat explicit.

### 3.2 Missing values: fit on training rows only

Now `train_df` has 280 rows and `test_df` has 70. The dataset has 10 missing cells: 5 in `Study_Hours` and 5 in `Attendance_Percentage`. A model cannot compute with `NaN`, so we have two choices:

- **Drop** the affected rows. This discards 10 of 350 rows (2.86%) and may bias the data if missingness is related to the outcome.
- **Impute** — fill the missing cells with a statistic estimated from the data. The median is less sensitive to extreme values than the mean; the mean is also common.

We fit a `SimpleImputer(strategy="median")` on the 280 training rows, then transform both parts:

```python
from sklearn.impute import SimpleImputer

imputer = SimpleImputer(strategy="median")
imputer.fit(train_df[NUM_COLS])
train_num = imputer.transform(train_df[NUM_COLS])
test_num = imputer.transform(test_df[NUM_COLS])
```

The training medians are:

| Feature | Training median |
|---|---:|
| Study_Hours | 5.6 |
| Attendance_Percentage | 75.2 |
| Previous_Exam_Scores | 67.5 |
| Assignment_Completion | 51.75 |

Why not compute the medians on all 350 rows? The full-data attendance median is 74.6, not 75.2. The difference is small in this dataset, but using 74.6 would let the 70 test rows influence a training-time statistic. That is **data leakage**: information the model would not have when predicting a genuinely new student has leaked into training. The test score then looks better than it will in practice.

### 3.3 Encoding categorical variables

Models need numbers, so a text column must be encoded. We create a categorical feature from `Sleep_Hours` using fixed, interpretable bands:

```python
import numpy as np

df["Sleep_Pattern"] = np.select(
    [df["Sleep_Hours"] < 6, df["Sleep_Hours"] <= 8],
    ["Short", "Typical"],
    default="Long",
)
```

The bands are `Short` for less than 6 hours, `Typical` for 6 to 8 hours inclusive, and `Long` for more than 8 hours. There are 81 Short, 180 Typical, and 89 Long rows. The thresholds are fixed rules chosen by us, not statistics learned from the data, so this feature does not leak test information. Raw `Sleep_Hours` is not used directly in `X`: the six model features are the four numeric columns above plus the two encoded sleep indicators.

**One-hot encoding** turns each category into a binary indicator column. With three categories we could use three columns, but then the three columns sum to 1 for every row — they are perfectly collinear. For linear models that causes the **dummy variable trap**, so we drop one category as the baseline:

```python
from sklearn.preprocessing import OneHotEncoder

encoder = OneHotEncoder(
    sparse_output=False, handle_unknown="ignore", drop="first"
)
encoder.fit(train_df[["Sleep_Pattern"]])
train_cat = encoder.transform(train_df[["Sleep_Pattern"]])
test_cat = encoder.transform(test_df[["Sleep_Pattern"]])
```

Categories are sorted alphabetically, so `Long` is first and is dropped. The two encoded columns are `Sleep_Pattern_Short` and `Sleep_Pattern_Typical`; a Long sleeper is 0 in both. On the 280 training rows, the counts are 62 Short, 142 Typical, and 76 Long. The encoder is fitted on training rows only; `handle_unknown="ignore"` prevents a crash if new data contains a category not seen in training. For a quick look, `pd.get_dummies` is convenient, but fitting an encoder on train and reusing it on test keeps the columns consistent.

### 3.4 Feature scaling

KNN and regularised logistic regression care about feature scale. After the split, imputation, and encoding, `StandardScaler` transforms each of the six model features to a z-score using training statistics:

```text
z = (x − training_mean) / training_standard_deviation
```

It is fitted on training rows only. On the 280 training rows, the scaler means and standard deviations are:

| Feature | Training mean | Training standard deviation |
|---|---:|---:|
| Study_Hours | 5.502 | 2.622 |
| Attendance_Percentage | 74.765 | 14.407 |
| Previous_Exam_Scores | 67.334 | 16.059 |
| Assignment_Completion | 51.494 | 29.474 |
| Sleep_Pattern_Short | 0.221 | 0.415 |
| Sleep_Pattern_Typical | 0.507 | 0.500 |

Why this matters: take two students from the data, one with 4.4 study hours, 75.2% attendance, 69.3 previous score, and 87.5 assignment completion, and another with 1.2 hours, 69.4%, 81.8, and 87.4. On the four numeric features, the differences are 3.2, 5.8, −12.5, and 0.1. The unscaled Euclidean distance is:

```text
sqrt(3.2² + 5.8² + (−12.5)² + 0.1²)
= sqrt(10.24 + 33.64 + 156.25 + 0.01)
= sqrt(200.14) = 14.15
```

The previous-score difference alone contributes 156.25 of the 200.14, so it dominates the distance. After dividing by the training standard deviations, the differences become 1.220, 0.403, −0.778, and 0.003, and the distance is:

```text
sqrt(1.220² + 0.403² + (−0.778)² + 0.003²)
= sqrt(1.489 + 0.162 + 0.606 + 0.000)
= sqrt(2.257) = 1.50
```

Now study hours contribute the most. Trees do not need scaling because they split one feature at a time, and a monotone rescaling does not change the order of values in a column.

#### Check your understanding 2

A classmate writes:

```python
df = df.fillna(df.median())
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)
scaler = StandardScaler().fit(X)
```

1. Which operations leak test information, and why?
2. What is the correct order of split, impute, encode, and scale?
3. A categorical feature has five categories. You one-hot encode with `drop="first"`. How many indicator columns do you get?

<details>
<summary>Show answer</summary>

1. `fillna` computes medians on all rows, including test rows; `StandardScaler().fit(X)` fits the scaler on all rows, including test rows. Both leak test information into training-time statistics.
2. Split first. Then fit the imputer, encoder, and scaler on the training rows only, and use those fitted objects to transform the validation and test rows.
3. Four columns: five categories minus the dropped baseline gives 4 indicator columns. The dropped category is represented by all zeros in the remaining columns.

</details>

---

## 4. The scikit-learn workflow and logistic regression

Every estimator in this module follows the same pattern:

```python
model = LogisticRegression(max_iter=1000, random_state=42)
model.fit(X_train_scaled, y_train)       # learn parameters
y_pred = model.predict(X_test_scaled)    # apply to new rows
proba = model.predict_proba(X_test_scaled)[:, 1]
```

`X` must be two-dimensional (rows × features); `y` is one-dimensional for these tasks. `fit` learns from training data; `predict` applies the learned parameters and does not change the model. `predict_proba` returns one probability per class; column 1 is P(Pass).

### 4.1 Logistic regression: a classifier

Logistic regression computes a linear score and maps it through the sigmoid function:

```text
z = b0 + b1·x1 + b2·x2 + ... + bd·xd
p = 1 / (1 + e^(−z))
```

The predicted class is 1 when `p ≥ 0.5`. Because the features are standardised, the coefficients are log-odds and are comparable in magnitude. A positive coefficient pushes the predicted probability toward `Pass`. In the Demo 1 fit, the coefficients are:

| Feature | Coefficient | Odds ratio `exp(coef)` |
|---|---:|---:|
| Study_Hours | 2.1350 | 8.457 |
| Attendance_Percentage | 1.4026 | 4.066 |
| Previous_Exam_Scores | 1.7098 | 5.528 |
| Assignment_Completion | 0.9301 | 2.535 |
| Sleep_Pattern_Short | 0.0208 | 1.021 |
| Sleep_Pattern_Typical | 0.0688 | 1.071 |

A one-standard-deviation increase in `Study_Hours` (2.62 hours on the training rows) multiplies the fitted odds of passing by about 8.46, holding the other features fixed. That is a statement about this fitted model on this observational dataset, not proof that making a student study more causes a pass. The demo prints training accuracy 83.57% and test accuracy 90.00%; hold that as a preview, not a verdict.

### 4.2 K-nearest neighbours

KNN stores the training rows and classifies a new row by a majority vote among its `k` nearest neighbours. It is simple and naturally non-linear, but it needs scaled features because it relies on distances. A small `k` is flexible but noisy; a large `k` is smoother but can blur boundaries. With `n_neighbors=5`, Demo 1 prints training accuracy 86.43% and test accuracy 85.71%.

### 4.3 Decision tree classifier

A decision tree asks a sequence of yes/no questions about features and assigns the majority class in each leaf. Limiting `max_depth=3` keeps the tree small: in Demo 1, the depth-3 tree fitted on the 280 training rows has 8 leaves, with feature importances `Study_Hours` 0.409, `Attendance_Percentage` 0.303, `Previous_Exam_Scores` 0.289, and 0.000 for the others. Trees do not need scaling. The preview is 82.86% training and 91.43% test accuracy. Unlimited trees can memorise the training rows; Session 2 shows this with a depth curve.

### 4.4 Linear regression

Linear regression predicts a continuous number with a weighted sum:

```text
score_hat = b0 + b1·Study_Hours + b2·Attendance_Percentage + ...
```

It is fitted by least squares: choose coefficients that minimise the sum of squared errors on the training rows. Demo 1 fits the equation (training split, with `Sleep_Pattern = Long` as the baseline):

| Term | Value |
|---|---:|
| Intercept | 10.012703 |
| Study_Hours | 2.643450 |
| Attendance_Percentage | 0.285141 |
| Previous_Exam_Scores | 0.321466 |
| Assignment_Completion | 0.083343 |
| Sleep_Pattern_Short | −1.712483 |
| Sleep_Pattern_Typical | −0.317983 |

For the new student with 8.0 study hours, 95% attendance, 80 previous score, 100% assignment completion, 8.0 sleep hours (`Sleep_Pattern = Typical`), the prediction is the sum of the terms:

```text
10.012703
+ 2.643450 × 8   = 21.147600
+ 0.285141 × 95  = 27.088395
+ 0.321466 × 80  = 25.717280
+ 0.083343 × 100 =  8.334300
+ (−0.317983) × 1 = −0.317983
+ 0
= 91.982295  → 91.98 points
```

The same profile gives logistic regression P(Pass) = 0.9994, KNN P(Pass) = 1.0000, and the depth-3 tree P(Pass) = 0.9710. The profile is strong but near the top of the observed ranges: `Assignment_Completion` = 100.0 is 0.2 percentage points above the observed training maximum of 99.8. A prediction is an estimate, not a guarantee. The linear model assumes additive straight-line effects and should not be extrapolated far outside the observed data.

#### Check your understanding 3

1. Which model would you choose to predict a numeric exam score: logistic regression, KNN, or linear regression?
2. Why does KNN need feature scaling while a decision tree does not?
3. Why is it dangerous to leave `Final_Exam_Score` in the feature matrix when predicting `Pass`?

<details>
<summary>Show answer</summary>

1. Linear regression: the target is continuous. Logistic regression and KNN are classifiers.
2. KNN computes distances, so a feature with a large numeric range dominates the vote; scaling puts features on comparable footing. A decision tree splits one feature at a time using thresholds, so a monotone rescaling does not change its splits.
3. `Pass` is derived directly from `Final_Exam_Score ≥ 70`. Leaving the score in `X` gives the model the answer in disguised form — target leakage — and the evaluation becomes meaningless.

</details>

---

## 5. Demo 1: from CSV to predictions

Run `demos/week03_demo_1_data_prep_models.ipynb` top to bottom. It follows the workflow in this lesson:

1. Load and inspect: 350 rows, 6 columns, 10 missing cells.
2. Derive `Pass` (196 pass / 154 not pass) and `Sleep_Pattern` (81 Short / 180 Typical / 89 Long).
3. Split 280 train / 70 test, stratified on `Pass` (157 and 39 pass).
4. Fit median imputation, one-hot encoding, and scaling on the 280 training rows only.
5. Fit and predict with the four models, and predict the new-student profile.
6. Save `artifacts/session1_results.json` and a scatter plot of study hours against final score.

The Session 1 preview results are:

| Model | Train score | Test score |
|---|---:|---:|
| Logistic regression | 83.57% accuracy | 90.00% accuracy |
| KNN (k=5) | 86.43% accuracy | 85.71% accuracy |
| Decision tree (max_depth=3) | 82.86% accuracy | 91.43% accuracy |
| Linear regression | R² 0.833 | R² 0.874; MAE 3.504 points; RMSE 4.313 points |

These test numbers are a **preview**. No imputation, encoding, scaling, or model selection uses the test rows, but looking at their scores still spends the holdout; in a real project you would set aside fresh test data before a final estimate. The ranking (tree one student ahead of logistic regression) is based on one student. Session 2 uses a validation split and a depth curve for choices, reports one final estimate on the 70 test rows, and keeps this preview caveat explicit.

#### Check your understanding 4

A model gets 100% accuracy on the training rows and 85% on the test rows. Is it a good model? What could explain the gap, and what would you check next?

<details>
<summary>Show answer</summary>

It may be overfitting: it fits the training rows, including their noise, better than it generalises. The gap is a warning sign. Check how the validation accuracy changes with model complexity, compare with a simpler model, and ensure preprocessing was fitted on training rows only. A high training score alone is not evidence of a good model; an 85% test score also needs a baseline and a confusion matrix before judging it. Session 2 formalises this diagnosis.

</details>

---

## 6. Common misconceptions

1. **“Logistic regression is a regression model.”** It is a classification method: it predicts a class probability. The word “regression” refers to the linear score inside the sigmoid.
2. **“Higher training accuracy means a better model.”** Training accuracy measures how well the model fits the rows it saw. A flexible model can reach 100% by memorising; validation and test performance measure generalisation.
3. **“A more complex model is always better.”** On small tabular datasets, linear models often match or beat deep trees. Complexity must be justified by validation evidence.
4. **“Impute and scale on all rows, then split.”** That leaks test information into training statistics. Split first and fit every transformer on training rows only.
5. **“KNN does not need scaling.”** KNN is distance-based; unscaled features with large ranges dominate the vote.
6. **“A strong correlation proves causation.”** The coefficients describe associations in the observed data. A randomised or well-controlled study would be needed to claim that changing a feature changes the outcome.

---

## 7. Summary

- Supervised learning maps features (`X`) to a label or target (`y`). Classification predicts a category; regression predicts a number.
- Prepare data in the right order: split first, then fit imputation, encoding, and scaling on training rows only, and apply them to validation and test rows.
- All four models share `fit(X_train, y_train)` and `predict(X_new)`; choose the task first, then the model.
- The demo's test scores are a preview that spends the holdout. Session 2 introduces the metrics and validation procedure that turn a preview into trustworthy evidence, with the caveat stated.

---

## 8. Homework and preview of Session 2

Before Session 2:

1. Read this lesson and skim Session 2 through §2.
2. Run `demos/week03_demo_1_data_prep_models.ipynb` top to bottom.
3. Complete `exercises/exercise_1_data_prep_encoding_split.ipynb` (about 25 minutes) and `exercises/exercise_2_model_fitting_comparison.ipynb` (about 30 minutes). Attempt them before opening the solutions.
4. Install the requirements if needed: `python -m pip install -r requirements.txt`.

**Session 2 preview.** We compute accuracy, precision, recall, specificity, and F1 from a confusion matrix; MAE, MSE, RMSE, and R² for regression; compare models on a validation split; diagnose overfitting with a depth curve; run a five-fold cross-validation; and report one final estimate on the 70 test rows (noting that Session 1 previewed the same split). The session ends with the 20-point assignment briefing.

**Exit ticket:** name one thing that can make a test score look better than it really is.

**Further reading:** see `references.md` for the scikit-learn user guide pages for `train_test_split`, `LogisticRegression`, `KNeighborsClassifier`, `DecisionTreeClassifier`, `LinearRegression`, preprocessing, imputation, and common pitfalls, plus the introductory machine-learning texts listed there.
