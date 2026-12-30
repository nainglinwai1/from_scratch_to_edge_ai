# Week 4 Assignment — Build, Train, and Analyse a NumPy Neural Network from Scratch

**Course:** From Scratch to Edge AI (12 weeks)
**Week:** 4 of 12
**Points:** 20
**Work mode:** Individual
**Estimated time:** 3–3.5 hours
**Due:** Before Week 5, Session 1
**Submission:** One zip containing your `submission/` folder

---

## 1. Purpose

The purpose of this assignment is to build a complete neural network from scratch in
NumPy — forward propagation, binary cross-entropy, backpropagation, gradient checking,
and gradient descent — and to evaluate it honestly on a small classification problem.
You will not use PyTorch or any other deep-learning framework. Every parameter update
must be written and understood by you.

This is the same workflow you practised in Demo 2 and Exercise 3, now on your own
run: you choose a network width or learning rates to compare, you select the final
model on validation data, and you report the test result once. The assignment is
preparation for Week 5, where PyTorch will automate the backward pass; knowing what
`loss.backward()` and `optimizer.step()` compute is the point of doing it by hand
first.

## 2. Scenario

You are given a small, non-linearly separable binary classification dataset: the
**two-moons** problem. A linear model underfits it, so a hidden layer is required.
You will build a two-layer network (input → hidden → output), train it with gradient
descent, verify the gradients numerically, and write a short analysis suitable for a
technical teammate.

**Dataset options.**

- **Option A (recommended): two moons.** Use the deterministic generator in
  Section 5 (the same algorithm as `demos/week04_support.py`). Generate 500 points
  with noise `0.18` and seed `42`, giving 300 training, 100 validation, and 100 test
  points (stratified by class). You may change `noise` or `seed` only if you state the
  values and use the same data for every experiment.
- **Option B: another synthetic binary dataset.** A 2D or higher-dimensional
  synthetic binary classification dataset you generate yourself with NumPy, with at
  least 300 samples and a documented seed. It must be non-linearly separable or
  otherwise require a hidden layer (justify in one sentence). Get instructor approval
  if you are unsure. Do not download external datasets.

**Fixed choices (so results are comparable).** You may choose network width and
learning rates, but use:

- sigmoid hidden units and a sigmoid output (one output probability for class 1);
- binary cross-entropy loss;
- full-batch gradient descent (all training samples per step) for at least 1,000 epochs;
- a stratified train/validation/test split that keeps the test set untouched until the
  final evaluation;
- a documented random seed (default `42`) for initialisation and data;
- float64 NumPy arrays.

If you want to use a different hidden activation (for example ReLU) as your ablation,
that is allowed; it must be implemented and gradient-checked too.

## 3. Learning objectives assessed

| LO | How this assignment assesses it |
|---|---|
| **LO1** | Implement a neuron/layer weighted sum `Z = X W + b` and report the model's parameter count. |
| **LO2** | Use and explain the sigmoid activation; optionally compare an activation in an ablation. |
| **LO3** | Track shapes through forward propagation and document layer dimensions and parameter counts in `metrics.json`. |
| **LO4** | Implement binary cross-entropy and report train, validation, and test loss. |
| **LO5** | Derive or implement the output- and hidden-layer gradients and apply gradient descent updates. |
| **LO6** | Implement forward and backward propagation in NumPy and pass a finite-difference gradient check (`max relative error < 1e-6`). |
| **LO7** | Train with a train/validation/test split, select the model on validation data, read the loss curve, and evaluate the test set once with accuracy, confusion matrix, precision, and recall. |
| **LO8** | Map the NumPy components to PyTorch in one paragraph of the report (Week 5 bridge). |

## 4. What you will submit

Create this folder and these files. Names matter: the grader will look for these paths.

```text
submission/
├── model.py                  # self-contained NumPy code (data, network, training, evaluation)
├── metrics.json              # all measured numbers and configuration
├── figures/
│   ├── loss_curve.png        # train and validation loss by epoch
│   ├── decision_boundary.png # learned boundary on train and test points
│   └── ablation.png          # learning-rate comparison or architecture ablation
├── report.md                 # 400–600 words, including the "Tools used" disclosure
└── run_log.txt               # console output from one top-to-bottom run (optional but helpful)
```

A notebook (`week04_mlp.ipynb`) may replace `model.py` if it contains the same
self-contained code and is executed top to bottom with outputs saved. If you use a
notebook, also state the exact filename in `report.md`. No external library beyond
NumPy and Matplotlib is required; do not use PyTorch, TensorFlow, JAX, scikit-learn
models, or automatic differentiation.

### Required content by file

| File | Required content |
|---|---|
| `model.py` | Runs top to bottom from the `submission/` folder with `python model.py`: generates or loads data, splits and standardises, initialises parameters with a fixed seed, implements `forward`, `bce_loss`, `backward`, a finite-difference gradient check, the training loop, an ablation/learning-rate comparison, final evaluation, and writes `metrics.json` and the three figures. No absolute paths. |
| `metrics.json` | Valid JSON with the schema in Section 6, Step 7; no `null` or placeholder values. |
| `figures/loss_curve.png` | Train and validation BCE loss by epoch for the selected model (log scale optional but recommended). |
| `figures/decision_boundary.png` | The learned decision boundary on the training and test points (a probability field with the 0.5 contour is ideal). |
| `figures/ablation.png` | Learning-rate comparison or architecture ablation: at least three settings compared on validation data. |
| `report.md` | 400–600 words excluding headings, tables, and code, with the sections in Section 6, Step 8 and the required “Tools used” disclosure. |

### There is no single “correct” result

> **Run it yourself.** Your accuracy depends on your seed, split, noise, network width,
> learning rate, and number of epochs. Your reference run may differ from the
> instructor's (`98.33%` train, `95.00%` validation, `99.00%` test on 100 points with a
> 2–8–1 network and `lr = 2.0`). Do not copy those numbers or any other student's
> numbers into your submission. You are graded on a sound, reproducible method,
> internal consistency, honest reporting, and interpretation of your own evidence.

## 5. Before you start

- **Environment.** Python 3.12, NumPy 1.26.4, Matplotlib 3.10.9 (see
  `requirements.txt`). No GPU is needed; training takes seconds.
- **Working directory.** Run everything from your `submission/` folder so relative paths
  work. Do not hard-code absolute paths anywhere in code or printed output.
- **Directory setup.**

  ```bash
  mkdir -p submission/figures
  ```

- **Two-moons generator.** Copy this function into `model.py` (and record the seed and
  noise in `metrics.json`):

  ```python
  import numpy as np

  def make_two_moons(n_samples=500, noise=0.18, seed=42):
      rng = np.random.default_rng(seed)
      n0 = n_samples // 2
      n1 = n_samples - n0
      t0 = rng.uniform(0.0, np.pi, n0)
      t1 = rng.uniform(0.0, np.pi, n1)
      x0 = np.stack([np.cos(t0), np.sin(t0)], axis=1)
      x1 = np.stack([1.0 - np.cos(t1), 0.5 - np.sin(t1)], axis=1)
      X = np.vstack([x0, x1])
      y = np.concatenate([np.zeros(n0), np.ones(n1)])
      X = X + rng.normal(0.0, noise, size=X.shape)
      order = rng.permutation(n_samples)
      return X[order], y[order].astype(int)
  ```

- **Split and standardise.** Split stratified by class (for example 60% train, 20%
  validation, 20% test). Fit the feature mean and standard deviation on the **training
  split only**; apply those values to validation and test. Record the mean and
  standard deviation in `metrics.json`.
- **Time plan.** The steps below total about 3 hours 20 minutes (200 minutes), including
  writing the report; allow 3–3.5 hours in total. Read the whole brief before starting.

## 6. Step-by-step task list

| Step | Task | Time |
|---|---|---:|
| 1 | Set up data, split, standardise, and plot | 20 min |
| 2 | Implement forward propagation and BCE loss | 20 min |
| 3 | Implement backpropagation and the gradient check | 35 min |
| 4 | Implement gradient descent, train, and plot the loss curve | 25 min |
| 5 | Run a learning-rate comparison or architecture ablation | 30 min |
| 6 | Evaluate the selected model on the test set | 20 min |
| 7 | Write `metrics.json` | 10 min |
| 8 | Write `report.md` | 25 min |
| 9 | Self-check and package | 15 min |

### Step 1 — Data, split, and standardisation (20 min)

Generate the data and split it three ways. Print the class counts in each split and
confirm that the test set is not used in any later decision except the final
evaluation. Standardise with training statistics only.

```python
X, y = make_two_moons(n_samples=500, noise=0.18, seed=42)
# ... stratified split into train/val/test ...
mean = X_train.mean(axis=0)
std = X_train.std(axis=0)
X_train_s = (X_train - mean) / std
X_val_s = (X_val - mean) / std
X_test_s = (X_test - mean) / std
print("train/val/test sizes:", len(y_train), len(y_val), len(y_test))
```

Plot the three splits (a single figure is fine) and include a sentence in the report
about why the standardiser is fitted on training data only.

### Step 2 — Forward propagation and loss (20 min)

Choose a hidden width `H` between 4 and 16 (for example `H = 8`) and implement:

- `init_params(n_in=2, n_hidden=H, seed=42)` with Glorot-style normal weights and zero
  biases; report the parameter count (`2H + H + H + 1 = 4H + 1` for a 2–H–1 sigmoid
  network; 33 for `H = 8`);
- `forward(X, params)` returning probabilities and a cache of `X`, `A1`, `A2`;
- `bce_loss(y_true, y_prob, eps=1e-12)` with column reshaping and clipping.

Print the shapes at each stage for the training batch and the initial training loss.

### Step 3 — Backpropagation and gradient check (35 min)

Implement `backward(y_true, params, cache)` for sigmoid hidden and output units with
binary cross-entropy. Every gradient must have the same shape as its parameter.

Then implement a finite-difference gradient check and run it on the first **5 training
samples** with `eps = 1e-5`. Compute the maximum relative error across all parameters,
print per-parameter errors, and assert it is below `1e-6`. Record the result in
`metrics.json` under `gradient_check`.

```text
max relative error = max |g_analytic - g_num| / max(|g_analytic| + |g_num|, 1e-12)
```

If the check fails, fix the backward pass before training. A training run with wrong
gradients is not acceptable, even if the loss happens to fall.

### Step 4 — Training loop and loss curve (25 min)

Implement full-batch gradient descent for at least 1,000 epochs (2,000 recommended).
Record the training loss and validation loss for every epoch. Plot both on
`figures/loss_curve.png`, preferably with a linear and a log-scale panel or a single
log-scale panel. Report the initial and final losses and the train and validation
accuracies.

### Step 5 — Learning-rate comparison or architecture ablation (30 min)

Choose **one** of the following, keeping the data, split, seed, initialisation scheme,
and epoch budget fixed:

- **Option A — learning-rate comparison (recommended).** Train the network with at
  least three learning rates spanning a wide range, for example
  `{0.01, 0.1, 1.0, 2.0, 4.0}`. For each, record final training loss, training
  accuracy, validation loss, and validation accuracy. Select the learning rate with
  the lowest validation loss (tie-break by validation accuracy).
- **Option B — architecture ablation.** Compare at least three hidden widths (for
  example `H ∈ {2, 8, 16}`) using the same learning rate, or compare sigmoid against
  ReLU hidden units (ReLU requires its own gradient check). Report the same four
  metrics and select on validation loss.

Do **not** use the test set to choose. Plot the comparison on `figures/ablation.png`
(for example validation loss curves plus a final validation-accuracy bar chart).

### Step 6 — Final evaluation on the held-out test set (20 min)

Evaluate the **selected** model on the test split once. Report:

- test loss (BCE) and test accuracy as a fraction and as a percentage with two
  decimals;
- the confusion matrix (`TP`, `TN`, `FP`, `FN`);
- precision `= TP / (TP + FP)` and recall `= TP / (TP + FN)` (guard against division by
  zero if needed);
- the number of test points and the number of errors, and one sentence about what one
  error means in percentage points for your test size.

Plot the decision boundary on the training and test points in
`figures/decision_boundary.png` (a filled probability field with the 0.5 contour is
ideal). Mention any misclassified test point and whether it lies near the boundary.

### Step 7 — Write `metrics.json` (10 min)

The file must parse as JSON and contain every field with your measured values. Replace
the illustrative placeholders; do not copy the reference numbers.

```json
{
  "dataset": {
    "name": "two_moons",
    "n_samples": 500,
    "noise": 0.18,
    "seed": 42,
    "split": {"train": 300, "val": 100, "test": 100},
    "standardization": {"mean": [0.0, 0.0], "std": [1.0, 1.0]}
  },
  "network": {
    "layers": [2, 8, 1],
    "hidden_activation": "sigmoid",
    "output_activation": "sigmoid",
    "parameters": 33,
    "initialization": "Glorot-style normal, seed 42"
  },
  "training": {
    "optimizer": "full-batch gradient descent",
    "loss": "binary cross-entropy",
    "learning_rate": 2.0,
    "epochs": 2000,
    "seed": 42
  },
  "gradient_check": {
    "samples": 5,
    "epsilon": 1e-05,
    "max_relative_error": 1e-09,
    "passed": true
  },
  "selection": {
    "criterion": "lowest validation loss",
    "candidates": [
      {"lr": 0.1, "train_loss": 0.0, "train_accuracy": 0.0, "val_loss": 0.0, "val_accuracy": 0.0}
    ],
    "selected": {"learning_rate": 2.0}
  },
  "final": {
    "train_loss": 0.0,
    "train_accuracy": 0.0,
    "val_loss": 0.0,
    "val_accuracy": 0.0,
    "test_loss": 0.0,
    "test_accuracy": 0.0,
    "test_correct": 0,
    "test_total": 100,
    "confusion_matrix": {"tp": 0, "tn": 0, "fp": 0, "fn": 0},
    "precision": 0.0,
    "recall": 0.0
  }
}
```

For Option B, replace `candidates` entries with `hidden_width` or `hidden_activation`
instead of `lr`, and set `selection.selected` accordingly. Accuracy values are fractions
in `[0, 1]`; losses are BCE values; the gradient-check error is a float.

### Step 8 — Write `report.md` (25 min)

Write 400–600 words excluding headings, tables, and code. Use these sections:

1. **Method.** Dataset and split sizes, standardisation, network architecture and
   parameter count, loss, learning rate(s) or ablation, epoch budget, seed, and
   gradient-check result.
2. **Results.** Include a small table for the final model (train, validation, test
   accuracy and loss; confusion matrix or precision/recall) and one for the
   learning-rate comparison or ablation. Include the figures by filename.
3. **Analysis.** Interpret the loss curve (does it fall smoothly? is there a gap
   between train and validation?), explain what the selected learning rate or
   architecture shows (underfitting, overfitting, overshoot, capacity), and discuss the
   decision boundary. Connect one observation to a Week 4 concept (for example
   non-linearity, activation saturation, or gradient checking).
4. **Threats to validity.** Give 2–3 specific threats: for example, a 100-point test
   set is a coarse estimate; one seed and one split may be lucky; two moons is a toy
   dataset; the learning-rate grid is coarse; the network is small.
5. **Bridge to PyTorch (Week 5).** In 2–3 sentences, map your NumPy `forward`,
   `bce_loss`, `backward`, and update to `nn.Linear`/activations,
   `nn.BCEWithLogitsLoss`, `loss.backward()`, and `optimizer.step()`.
6. **Tools used (required disclosure).** In 1–3 sentences, disclose any AI assistants,
   code-generation tools, or external resources you used and how you used them (for
   example: “Used an AI assistant to explain why the batch-mean loss gradient simplifies to
   (A2 − Y)/m; all code was written and verified by me.”). This disclosure is required by
   the course assessment policy; tool use as a tutor is allowed, but submitted code,
   measurements, and prose must be your own and you must be able to explain every part.

## 7. Evaluation checklist

Your submission is worth 20 points. The rubric in `assignment/rubric.md` gives the full
descriptors; this table summarizes what the grader checks.

| Criterion | Points | What the grader checks | Where to find it |
|---|---:|---|---|
| 1. Implementation & gradient check | 5 | Forward, BCE, and backward implemented in NumPy; shapes match; finite-difference check on ≥5 samples with `eps=1e-5` and max relative error `< 1e-6`; code runs. | `model.py`, `metrics.json` (`gradient_check`) |
| 2. Training loop, loss curve & selection | 4 | Full-batch gradient descent for ≥1,000 epochs; train/validation loss recorded and plotted; selected model uses validation data only; loss curve is internally consistent with `metrics.json`. | `model.py`, `figures/loss_curve.png` |
| 3. Final evaluation & honest reporting | 4 | Test set touched once; accuracy, confusion matrix, precision, recall, and error count reported; decision boundary figure; small-sample caveat; numbers consistent across JSON, figures, and report. | `metrics.json`, `figures/decision_boundary.png`, `report.md` |
| 4. Ablation or learning-rate comparison & analysis | 4 | ≥3 settings compared with the same data/seed/epochs; validation metrics table/figure; a clear, correct interpretation (underfit, overshoot, capacity); no test-set selection. | `model.py`, `figures/ablation.png`, `report.md` |
| 5. Reproducibility, report & integrity | 3 | `model.py` reruns with documented command and seed; no absolute paths; `metrics.json` valid and complete; report 400–600 words with required sections and “Tools used” disclosure; all work own. | whole `submission/` folder |
| **Total** | **20** |  |  |

## 8. Academic integrity

- This is an **individual** assignment. You may discuss concepts, NumPy APIs, and
  troubleshooting with classmates, and consult the course materials and official NumPy
  and Matplotlib documentation.
- You must write your own `model.py` (or notebook), produce your own measurements, and
  write your own report. Do not copy another student's code, numbers, or prose.
- Do not use a deep-learning framework or automatic differentiation; the point is to
  implement forward and backward propagation yourself. NumPy and Matplotlib are the only
  required libraries. You may reuse the course's two-moons generator and plotting
  helpers, with a comment saying so and a note in the report; the network mathematics
  and training loop must be yours.
- Do not fabricate, hand-edit, or round measurements to match the instructor's reference
  numbers or another student's results. Report every result you actually obtained,
  including surprising ones.
- Disclose AI-assistant and external-helper use in the “Tools used” section of
  `report.md` (course policy: `docs/assessment-plan.md` §5). Assistants may be used as
  tutors, but submitted code, measurements, and prose must be your own, and you must be
  able to explain every part of your submission.
- Suspected violations are handled under the course academic integrity policy.

## 9. Submission instructions

1. Run the self-check in Section 10 and rerun `python model.py` from `submission/`.
2. Create one zip containing the `submission/` folder. Suggested name:
   `week04_<lastname>_<firstname>_mlp.zip` (follow your course platform's naming
   convention if it differs).
3. Include `model.py` (or the executed notebook), `metrics.json`, the three figures,
   and `report.md`. Do **not** include datasets, virtual environments, or
   `.ipynb_checkpoints`.
4. Verify the zip opens, `metrics.json` parses, and `python model.py` runs with the
   documented command.
5. Submit before **Week 5, Session 1**. Late submissions follow the course policy.

## 10. Self-check before submitting

Tick every box. If you cannot tick a box, fix it before you submit.

- [ ] `submission/` contains `model.py` (or an executed notebook), `metrics.json`,
      `figures/loss_curve.png`, `figures/decision_boundary.png`, `figures/ablation.png`,
      and `report.md`.
- [ ] `python model.py` runs top to bottom from `submission/` with no errors and writes
      the metrics and figures; no absolute paths appear in code or output.
- [ ] A fixed seed is used for data generation, splitting, and initialisation; the seed
      is recorded in `metrics.json`.
- [ ] The split is stratified, and the test set was not used for standardisation,
      training, learning-rate selection, or any other choice.
- [ ] The standardiser was fitted on the training split only; its mean and standard
      deviation are recorded.
- [ ] `forward`, `bce_loss`, and `backward` are implemented in NumPy without a
      deep-learning framework; all gradient shapes match their parameter shapes.
- [ ] The gradient check runs on at least 5 samples with `eps = 1e-5`, reports the
      maximum relative error, and passes `< 1e-6`.
- [ ] Training runs for at least 1,000 epochs; the loss curve shows train and validation
      loss; `metrics.json` reports the selected learning rate (or ablation choice) and
      the candidate comparison.
- [ ] The selection criterion is validation loss or validation accuracy, not test
      accuracy; at least three settings were compared.
- [ ] Final test evaluation reports accuracy (two decimals), test loss, confusion
      matrix, precision, recall, test size, and error count; the numbers match
      `metrics.json`.
- [ ] The decision-boundary figure shows the learned boundary and test points.
- [ ] `report.md` is 400–600 words excluding headings, tables, and code, contains all
      six sections (including the bridge to PyTorch), and includes the **“Tools used”**
      disclosure.
- [ ] The numbers in `report.md` match `metrics.json` and the figures.
- [ ] The report and code are my own work; reused course code is cited; I have not
      copied another student's numbers or prose.
- [ ] The zip opens, contains `submission/`, and excludes datasets, environments, and
      caches.

**End of assignment.**
