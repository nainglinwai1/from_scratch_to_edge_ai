# Week 4 Assignment Rubric — Build, Train, and Analyse a NumPy Neural Network

**Course:** From Scratch to Edge AI (12 weeks)
**Week:** 4 of 12
**Total:** 20 points
**Applies to:** `assignment/assignment.md`

This rubric matches the assessment summary in the Week 4 instructor guide: implementation
and gradient check (5), training loop and selection (4), final evaluation and honest
reporting (4), ablation or learning-rate comparison and analysis (4), and
reproducibility, report, and integrity (3).

## How to use this rubric

- Grade each criterion independently from the artifacts in the student's `submission/`
  folder. Open and run the code; do not grade from the report alone.
- Choose the performance level that best matches the observable evidence, then award the
  points shown for that level. When evidence sits between two levels, use the lower level
  unless it clearly meets the higher one.
- Point ranges within a level are shown; the maximum possible total is 20.
- There is no single correct accuracy, loss, or test result. Judge the method, internal
  consistency, and interpretation, not whether the student matched the instructor's
  reference run (2–8–1, `lr = 2.0`, 98.33% train / 95.00% validation / 99.00% test on 100
  points).
- “Acceptable dataset” means two moons as specified, or an approved synthetic binary
  dataset with a documented seed, at least 300 samples, and a non-linear structure.

## At a glance

| Criterion | Max | Exemplary | Proficient | Developing | Beginning |
|---|---:|---:|---:|---:|---:|
| 1. Implementation & gradient check | 5 | 5 | 4 | 2–3 | 0–1 |
| 2. Training loop, loss curve & selection | 4 | 4 | 3 | 2 | 0–1 |
| 3. Final evaluation & honest reporting | 4 | 4 | 3 | 2 | 0–1 |
| 4. Ablation or learning-rate comparison & analysis | 4 | 4 | 3 | 2 | 0–1 |
| 5. Reproducibility, report & integrity | 3 | 3 | 2 | 1 | 0 |
| **Total** | **20** |  |  |  |  |

---

## 1. Implementation & gradient check — 5 points

| Level | Points | Descriptor |
|---|---:|---|
| **Exemplary** | 5 | `model.py` (or executed notebook) implements the affine forward pass, sigmoid activations, BCE loss, and backpropagation in NumPy without a deep-learning framework or autograd. Gradient shapes match parameter shapes; the `1/m` batch-mean factor and the hidden sigmoid derivative are correct. A central finite-difference check runs on at least 5 training samples with `eps = 1e-5`, reports the maximum relative error across all parameters, and it is below `1e-6` (typically about `1e-9`). `metrics.json` records the sample count, epsilon, error, and `passed: true`. The code runs without errors. |
| **Proficient** | 4 | Forward, loss, and backward are implemented correctly and the gradient check passes, but one minor gap exists: for example, the gradient check uses only 1–4 samples, epsilon is not recorded, the check is run once outside the main script, or one gradient expression is correct but written less clearly (for example, the `1/m` applied in a different but equivalent place). The implementation is still trustworthy. |
| **Developing** | 2–3 | Forward and loss work, but the backward pass has a substantive flaw (missing `1/m`, missing hidden activation derivative, transpose error, or a wrong sign) that the gradient check either fails or would fail if run correctly; or the gradient check is implemented incorrectly (one-sided with a large epsilon, comparing the wrong shapes, or reporting only an absolute error without a relative-error threshold). No framework is used. |
| **Beginning** | 0–1 | No working forward pass or loss; no backpropagation; uses PyTorch/autograd or a framework for the network; code does not run; or the gradient check is absent and the gradients are clearly wrong (for example, training does not decrease the loss at all). |

**Observable checks:** run `python model.py` or the notebook; read `forward`, `bce_loss`,
and `backward`; print parameter and gradient shapes; rerun the gradient check yourself on
5 samples; confirm the relative error and that it is `< 1e-6`; check `metrics.json`.

**Common issues to look for:** forgetting to divide by `m`; using `A2 - Y` without the
mean; using `A1 * (1 - A1)` with a ReLU hidden layer; multiplying matrices in the wrong
order; a loss broadcasting bug where `y` has shape `(m,)` and `p` has shape `(m, 1)`,
producing an `m × m` array. That last bug usually makes the loss value look plausible at
first; the gradient check catches it.

---

## 2. Training loop, loss curve & selection — 4 points

| Level | Points | Descriptor |
|---|---:|---|
| **Exemplary** | 4 | Full-batch gradient descent runs for at least 1,000 epochs (2,000 recommended) with the required sigmoid output and BCE loss. Training and validation losses are recorded each epoch and plotted in `figures/loss_curve.png` with both curves and labelled axes. The final model is selected on validation data (lowest validation loss, or validation accuracy with a stated tie-break), never on test data. Training/validation losses and accuracies in `metrics.json` are consistent with the curve and the code. The report reads the curve (smooth fall, flattening, train–validation gap). |
| **Proficient** | 3 | Training works, the loss curve is present and consistent, and selection uses validation data, but one minor weakness exists: for example, the curve shows only training loss, the validation loss is recorded only at the end rather than per epoch, the epoch budget is between 500 and 999 without justification, or the selection criterion is stated vaguely. The procedure is still sound. |
| **Developing** | 2 | Training runs but the loop or reporting has a flaw: fewer than 500 epochs with an underfit result and no discussion; the model is selected by training or test performance; the loss curve is missing, unlabelled, or inconsistent with `metrics.json`; validation data is used for weight updates; or the loss increases or is unstable without being investigated. |
| **Beginning** | 0–1 | No working training loop, or training does not update parameters; no loss curve; no validation split; or the reported training numbers cannot be reproduced from the code. |

**Observable checks:** inspect the training loop (forward → loss → backward → update);
confirm the number of epochs and the optimizer; check that `X_train`, `y_train` update the
parameters and `X_val`, `y_val` do not; inspect the loss image; compare final losses and
accuracies with `metrics.json`; confirm the selected learning rate or architecture comes
from validation metrics.

---

## 3. Final evaluation & honest reporting — 4 points

| Level | Points | Descriptor |
|---|---:|---|
| **Exemplary** | 4 | The selected model is evaluated once on the test split. The submission reports test loss, test accuracy as a fraction and as a percentage with two decimals, the confusion matrix entries, precision, and recall, plus the test size and error count. `figures/decision_boundary.png` shows the learned boundary on training and test points (for example, a probability field with the 0.5 contour). The report notes the small-sample caveat (one error equals `100/n_test` percentage points) and describes any misclassified point. Numbers match `metrics.json`, figures, and code. |
| **Proficient** | 3 | Test evaluation is complete and honest, but one minor gap exists: for example, the decision-boundary figure shows only the training points, one of precision/recall is missing, the error count or test size is omitted, or the small-sample caveat is brief or generic. The conclusion is still supported. |
| **Developing** | 2 | Evaluation is present but has a substantive flaw: the test set was used to choose the model or learning rate; accuracy is reported as a bare percentage without the test size or confusion matrix; precision or recall is computed incorrectly; the decision boundary is missing; or the reported numbers contradict `metrics.json` or the code. |
| **Beginning** | 0–1 | No test evaluation; the test set was merged into training or validation; accuracy is fabricated or inconsistent with the code; or there is no decision-boundary artifact and no numerical evaluation. |

**Observable checks:** inspect the split code and confirm test indices are disjoint from
train and validation; confirm the test set appears only in the final evaluation function;
recompute accuracy, confusion matrix, precision, and recall from the saved predictions or
by rerunning; inspect the decision-boundary image; check that percentages have two
decimals and that the error count matches `1 - accuracy` times the test size.

**Honest reporting note.** A student who reports a lower accuracy than the instructor's
reference (for example 94% or 96%) is not penalised. A student who reports 99.00% on 100
points while also stating “99 of 100, one error, so ±1 pp granularity” is meeting the
objective. A student who claims “99.00% accuracy, therefore the model generalises to all
similar data” without caveat loses the interpretation mark, not the whole criterion.

---

## 4. Ablation or learning-rate comparison & analysis — 4 points

| Level | Points | Descriptor |
|---|---:|---|
| **Exemplary** | 4 | At least three settings are compared with the same data, split, seed, initialisation, and epoch budget: either three or more learning rates across a wide range, or an architecture ablation (for example three hidden widths or sigmoid vs ReLU with a ReLU gradient check). A table reports training loss/accuracy and validation loss/accuracy for every setting, plotted in `figures/ablation.png`. The best setting is selected on validation loss (or validation accuracy with a stated tie-break). The report interprets the pattern correctly: underfitting at small learning rates, overshoot or higher validation loss at large rates, or the effect of width/activation on capacity, with concrete numbers. The test set is not used for selection. |
| **Proficient** | 3 | The comparison has at least three settings and a figure/table, and selection uses validation data, but one weakness exists: for example, the settings vary two factors at once, the epoch budget differs between settings without justification, interpretation is mostly descriptive (“lr = 2 was best”) without explaining underfit/overshoot/capacity, or one metric column is missing. |
| **Developing** | 2 | Fewer than three settings; the comparison changes data, seed, or epochs between settings so it is not attributable; the figure or table is missing; the test set is used to pick the winner; or the interpretation is wrong or absent (for example, selecting the lowest training loss without comment). |
| **Beginning** | 0–1 | No comparison or ablation; results are copied from the instructor's reference; or the comparison is fabricated and cannot be reproduced from the code. |

**Observable checks:** read the ablation loop; confirm the same data and seed for every
setting and that only the intended factor changes; confirm at least three candidates;
check that `selection` in `metrics.json` lists the candidates and the selected setting;
verify that the selected test result matches the model trained with that setting; inspect
the figure and the analysis paragraph.

**Instructor note.** Both learning-rate comparison and architecture ablation are
acceptable. Do not require one over the other. A coarse learning-rate grid (for example
`{0.01, 0.1, 1.0, 2.0, 4.0}`) is sufficient; a student who chooses `{0.01, 0.1, 1.0}`
and sees underfitting at the low end and a good result at 1.0 has still met the objective.
The key is that the comparison is controlled and selected on validation data.

---

## 5. Reproducibility, report & integrity — 3 points

| Level | Points | Descriptor |
|---|---:|---|
| **Exemplary** | 3 | All required artifacts are present at the specified paths. `python model.py` (or the executed notebook) runs top to bottom from `submission/` without undocumented steps and reproduces the reported accuracy and figures from the documented seed. No absolute paths appear in code or printed output. `metrics.json` parses, contains every required field with measured values, and is internally consistent with the report and figures. `report.md` is 400–600 words (excluding headings, tables, code), contains Method, Results, Analysis, Threats to validity, Bridge to PyTorch, and a specific “Tools used” disclosure, and cites no framework as the implementation. Work is the student's own; reused course code is acknowledged. |
| **Proficient** | 2 | All core artifacts are present and the package is usable, but one minor gap exists: for example, the report is slightly outside 400–600 words, the “Tools used” disclosure is brief or generic, one `metrics.json` field is missing, a rerun needs a small clarification, or the report is missing one minor section. The code and numbers are still traceable. |
| **Developing** | 1 | Several artifacts are missing or poorly documented; `metrics.json` is incomplete or invalid; the script requires undocumented manual steps or hard-coded absolute paths; the report is missing required sections or is far outside the word range; the “Tools used” disclosure is absent. Reproduction requires guessing. |
| **Beginning** | 0 | Core artifacts are missing (for example `model.py`, `metrics.json`, or `report.md`); the code cannot be run; the numbers cannot be traced to the code and are internally contradictory; or there is evidence of copying or fabrication. |

**Observable checks:** list the `submission/` directory; parse `metrics.json`; count
report words excluding headings, tables, and code; grep for absolute home-directory paths; run `python model.py` in a clean copy of `submission/` and compare the
outputs with `metrics.json`; check the disclosure; compare the report and JSON values.

---

## Instructor grading notes

- **Grade the artifacts and the method.** Some students will obtain slightly different
  losses or accuracies because of different widths, seeds, or learning rates. That is
  expected. Check that their numbers are internally consistent and reproducible from
  their own code and data.
- **Do not reward or penalise a particular accuracy.** The instructor's reference run
  (2–8–1, 2,000 epochs, `lr = 2.0`, 300/100/100 split) reaches 98.33% train, 95.00%
  validation, and 99.00% test (99/100). A student using `lr = 1.0` may see 97.00% test;
  a student using a smaller width may see lower accuracy. Both can earn full marks if
  the method and analysis are sound.
- **Gradient check.** The threshold is `< 1e-6` maximum relative error with `eps = 1e-5`
  and at least 5 samples. Typical correct values are `1e-10` to `1e-8`. If a student
  reports a suspiciously exact `0.0`, ask how they computed it; a relative error of
  exactly zero usually means the check copied the analytic gradient or compared a value
  with itself. If they check only one parameter, that is Proficient at best.
- **The `1/m` factor.** A common partial-credit case: forward and backward are right
  except the batch mean. The gradient check will fail by roughly a factor of `m`; the
  student may then fix it. If the final submission passes, award full credit for the
  implementation regardless of earlier drafts. If it does not pass, score Developing even
  if the loss curve looks reasonable.
- **Test-set discipline.** If the student tuned the learning rate or width on the test
  set, or selected the final model by test accuracy, score Criterion 2 and/or 4 at
  Developing and reflect the compromised holdout in Criterion 3. If the student clearly
  documents that the test set was touched (for example “I first looked at test accuracy
  and then re-ran with a fresh seed”), treat it as an honest limitation and note it in
  Criterion 3 rather than as misconduct.
- **Small-sample reporting.** One error on 100 test points is 1 percentage point. A
  student who reports “99.00%, one error” is more rigorous than one who reports only
  “99%”. A student who uses a larger test split by changing the split (for example
  50/25/25) is allowed if the split is stratified, the test set is untouched, and the
  change is documented; do not penalise a deviation that strengthens the evaluation.
- **Ablation versus learning-rate comparison.** Both satisfy Criterion 4. An architecture
  ablation with ReLU requires a separate ReLU gradient check; if the student compares
  sigmoid vs ReLU but does not implement the ReLU derivative correctly, the comparison is
  invalid and Criterion 4 drops to Developing.
- **Word count.** 400–600 words excluding headings, tables, and code. Small deviations
  of about ±10% are acceptable when the content is complete; larger deviations should be
  reflected in Criterion 5 and/or 3.
- **Partial credit and feedback.** Award the level matching the majority of observable
  evidence. When between levels, use the lower unless the evidence clearly meets the
  higher. Record one or two concrete notes per criterion.
- **Academic integrity.** Discussion of concepts and troubleshooting is allowed;
  submitted code, measurements, and prose must be the student's own. Look for identical
  metrics across different seeds, copied report text, unexplained reference numbers, or
  an unused framework in the environment while claiming a NumPy implementation. Follow
  the course academic integrity policy when concerns arise.

## Connection to Week 5

Students who pass the gradient check and write their own backward pass are ready for
PyTorch's autograd. In Week 5 they will replace `forward` with `nn.Linear` and
activations, `bce_loss` with `nn.BCEWithLogitsLoss`, `backward` with `loss.backward()`,
and the manual update with `optimizer.step()`. The Week 4 report's “Bridge to PyTorch”
section is a useful diagnostic: a student who can map each function to its PyTorch
counterpart understands what the library automates.
