# Week 5 Assignment Rubric — PyTorch Image Classifier with a Complete Training Loop

**Course:** From Scratch to Edge AI (12 weeks)
**Week:** 5 of 12
**Total:** 20 points
**Applies to:** `assignment/assignment.md`

This rubric matches the assessment summary in the Week 5 instructor guide (§8):
completeness & reproducibility (3), data pipeline (3), model & training loop (5),
evaluation & error analysis (4), checkpoint/reload/inference (3), and report &
reflection (2).

## How to use this rubric

- Grade each criterion independently from the artifacts in the student's
  `week05_submission/` folder. Open the files; do not grade from the report alone.
- Choose the performance level that best matches the observable evidence, then
  award the points shown for that level. When evidence sits between two levels,
  use the lower level unless it clearly meets the higher one.
- There is no single correct accuracy, model width, or epoch count. Judge the
  method, internal consistency, reproducibility, and interpretation, not whether
  the student matched the Week 5 demo's 97.07%.
- Both MNIST and Fashion-MNIST are acceptable. Do not penalize a lower accuracy
  on Fashion-MNIST; it is a harder dataset.

## At a glance

| Criterion | Max | Exemplary | Proficient | Developing | Beginning |
|---|---:|---:|---:|---:|---:|
| 1. Completeness & reproducibility | 3 | 3 | 2 | 1 | 0 |
| 2. Data pipeline | 3 | 3 | 2 | 1 | 0 |
| 3. Model & training loop | 5 | 5 | 4 | 2–3 | 0–1 |
| 4. Evaluation & error analysis | 4 | 4 | 3 | 2 | 0–1 |
| 5. Checkpoint, reload & inference | 3 | 3 | 2 | 1 | 0 |
| 6. Report & reflection | 2 | 2 | 1 | 0.5 | 0 |
| **Total** | **20** |  |  |  |  |

---

## 1. Completeness & reproducibility — 3 points

| Level | Points | Descriptor |
|---|---:|---|
| **Exemplary** | 3 | All required artifacts are present: code (`train.py` or executed notebook), `checkpoint.pt`, `metrics.json`, `confusion_matrix.png`, `training_curves.png`, `model_card.md`, `report.md`. `metrics.json` is valid JSON with every required field populated by measured values and no `null` placeholders. The report is 400–600 words (excluding headings, table, code) and includes the "Tools used" disclosure. A reader can rerun the documented commands with the recorded seed and reproduce the reported accuracy and metrics (within normal device noise). The dataset choice is stated consistently. No absolute paths are hard-coded. |
| **Proficient** | 2 | All core artifacts are present and usable, but one minor gap: for example, a thin model card, one protocol field missing, the "Tools used" disclosure vague, the report slightly outside 400–600 words, or rerun instructions need small clarification. Reproduction remains possible. |
| **Developing** | 1 | Several required artifacts are missing or poorly documented. `metrics.json` is incomplete, invalid, or contains placeholders/unmeasured values. Reproduction requires guessing paths, settings, or the dataset. The report misses sections or is well outside the word range. |
| **Beginning** | 0 | The submission is seriously incomplete or disorganized: code, checkpoint, `metrics.json`, or `report.md` missing, or numbers cannot be traced to submitted code and are internally contradictory. |

**Observable checks:** list the submission folder; parse `metrics.json`; count report words; read the run command and check it references only relative paths; confirm the dataset name is the same in model card, metrics, and report.

---

## 2. Data pipeline — 3 points

| Level | Points | Descriptor |
|---|---:|---|
| **Exemplary** | 3 | Uses `torchvision.datasets` for MNIST or Fashion-MNIST with train and test splits. Applies `ToTensor()` and `Normalize` with stated constants (MNIST `(0.1307,), (0.3081,)`; for Fashion-MNIST, training-split statistics reported). Builds a training `DataLoader` with `shuffle=True` and a private seeded generator, and a test loader with `shuffle=False` and its own generator. Prints/records counts and confirms a batch shape `(B, 1, 28, 28)` and labels `(B,)` int64. The test split is never used for training or calibration; preprocessing is reused for evaluation and inference. |
| **Proficient** | 2 | Dataset, transforms, and loaders are correct, but one detail is incomplete: for example, normalization constants are not stated, the test loader has no separate generator (and iterating it may advance global RNG), or batch shapes/counts are not shown. The test split is still excluded from training. |
| **Developing** | 1 | A pipeline exists but has a substantive flaw: transforms or normalization are missing/wrong; shuffling or seeds are absent; the test split is used for training or tuning; or data statistics are computed on the test split. |
| **Beginning** | 0 | No working data pipeline, or the dataset/loader code cannot run, or the test set is used for training without acknowledgment. |

**Observable checks:** read transform code and constants; confirm `Generator().manual_seed(...)` passed to the training loader; inspect a printed batch shape/dtype; confirm `train=True` vs `train=False` usage; check `test_ds` appears only in evaluation.

---

## 3. Model & training loop — 5 points

| Level | Points | Descriptor |
|---|---:|---|
| **Exemplary** | 5 | Model is an `nn.Module` with `nn.Flatten`, at least two hidden `nn.Linear` layers with `nn.ReLU`, and 10 output logits; no softmax in `forward`. Parameter count is computed by hand in the model card (per-layer arithmetic) and matches code. Uses `nn.CrossEntropyLoss` on raw logits and int64 labels, and an optimizer (Adam or SGD) with stated learning rate. The five steps appear in the correct order (`zero_grad` → forward → loss → `backward` → `step`) inside a complete loop over batches and at least 3 epochs. Per-epoch loss and training accuracy are recorded, weighted by batch size. A seeded generator and seed are set. Training evidence (history and curves) shows the model learning. No test-set tuning. |
| **Proficient** | 4 | Model and loop are correct with at least 3 epochs, but one minor issue: for example, parameter count is not shown by hand, batch-size weighting is missing, training accuracy is not recorded, or the epoch/optimizer rationale is thin. The loop order is correct so learning is valid. |
| **Developing** | 2–3 | Model works, but the loop has a significant flaw or omission: `zero_grad()` is missing or misplaced (for example, after `backward()`), `backward()` is before loss or `step()` before `backward()`, softmax is applied before `CrossEntropyLoss`, labels are one-hot/floats, or fewer than 3 epochs are run without justification. Training may still run, but the gradient logic is not defensible. |
| **Beginning** | 0–1 | Model or training loop is missing/broken, the five steps are absent, `step()` is called without `backward()`, or no training evidence exists (no history or plots). |

**Observable checks:** inspect `forward` for Flatten/Linear/ReLU/10 logits and absence of softmax; verify parameter count arithmetic (`Linear(a,b)` = `a*b+b`); grep the loop for the five calls in order; confirm `criterion(logits, labels)` and label dtype int64; check `len(history) >= 3`; inspect training loss/accuracy trend and `training_curves.png`.

---

## 4. Evaluation & error analysis — 4 points

| Level | Points | Descriptor |
|---|---:|---|
| **Exemplary** | 4 | Evaluates the final model on all 10,000 test images with `model.eval()` and `torch.no_grad()`, no weight updates, no shuffling. Reports test loss, overall accuracy (correct/total, two decimals), a complete 10×10 confusion matrix (rows true, columns predicted; sums to 10,000), per-class accuracy for all 10 classes, the weakest class, and the most frequent off-diagonal misclassification (true, predicted, count). `confusion_matrix.png` and `training_curves.png` are readable, labeled, and titled. Test set is touched once for the final estimate; any model selection used a validation split or was fixed in advance. Interpretation names plausible reasons for the weak classes. |
| **Proficient** | 3 | All core metrics and both plots are present and correct, but one weakness: for example, per-class accuracy or the most frequent confusion is missing, the plot lacks labels/title, or the interpretation is brief/generic. The evaluation protocol is sound. |
| **Developing** | 2 | Metrics exist but are incomplete or flawed: accuracy only without a confusion matrix, evaluation on a subset without justification, missing `eval()` or `no_grad()`, or confusion matrix orientation (rows/columns) is undocumented or inconsistent with the report. Selection or tuning on the test set is visible. |
| **Beginning** | 0–1 | Accuracy or confusion matrix is missing, numbers are fabricated or inconsistent with the code, or the model is evaluated on training data only. |

**Observable checks:** check `model.eval()` and `with torch.no_grad()` around the test loop; verify `sum(cm) == 10000` and `trace(cm)/10000` matches reported accuracy; recompute per-class from the matrix; inspect both PNGs; compare the report's stated weak class/confusion with the matrix.

---

## 5. Checkpoint, reload & inference — 3 points

| Level | Points | Descriptor |
|---|---:|---|
| **Exemplary** | 3 | `checkpoint.pt` contains `state_dict` (CPU tensors), `arch`, `seed`, `epochs`, `test_accuracy`, `preprocessing`, and `classes`. A fresh model class instance loads it with `torch.load(..., map_location="cpu", weights_only=True)` and `load_state_dict`, moves to device, and calls `eval()`. Logits from original and reloaded models are compared on a test batch and the max absolute difference is reported (around 0.0 for an identical reload). Single-image inference uses `unsqueeze(0)`, matching preprocessing, `eval()`, `no_grad()`, softmax, and reports true label, prediction, confidence, and top-3. Values are recorded in `metrics.json`. No absolute paths. |
| **Proficient** | 2 | Checkpoint saves/loads and inference works, but one item is missing or vague: for example, no logit comparison, metadata incomplete, top-3 missing, or inference preprocessing is not explicitly shown to match training. |
| **Developing** | 1 | Checkpoint exists but has a substantive gap: saves only raw weights without metadata; loads with `weights_only=False` or pickles the model object; reload verification missing; inference forgets batch axis or uses different normalization; or the checkpoint cannot be loaded into the submitted class. |
| **Beginning** | 0 | No usable checkpoint, reload fails, or single-image inference is absent or incorrect. |

**Observable checks:** inspect checkpoint keys with `torch.load(..., weights_only=True)`; confirm tensors are CPU; run or trace the reload code; check max-diff value; inspect single-image steps for `unsqueeze(0)`, transform reuse, `softmax`, and reported values; compare `metrics.json` fields.

---

## 6. Report & reflection — 2 points

| Level | Points | Descriptor |
|---|---:|---|
| **Exemplary** | 2 | Report is 400–600 words (excluding headings, table, code), covers Method (dataset, model, preprocessing, optimizer, batch, epochs, seed), Results (table with accuracy, correct/total, loss, weakest class, most frequent confusion plus epoch summary), Interpretation (training behavior, weakest classes, confusion-matrix insight), 2–3 specific threats to validity, one concrete next step, and a clear "Tools used" disclosure. All numbers match `metrics.json`. |
| **Proficient** | 1 | Report covers most required sections and numbers are consistent, but one element is thin or missing (for example, only one specific threat, a generic next step, or a brief/vague "Tools used"). Word count is approximately in range. |
| **Developing** | 0.5 | Report is largely descriptive or incomplete: interpretation is missing or unsupported, threats are generic or absent, numbers disagree with `metrics.json`, or word count is well outside 400–600. |
| **Beginning** | 0 | Report is missing essential sections, contradicts the measured results, or lacks the required "Tools used" disclosure and/or is not the student's own work (refer to academic integrity policy). |

**Observable checks:** count words excluding table/headings/code; read each section; verify the results table against `metrics.json`; confirm the "Tools used" disclosure is present; check that the next step names a concrete change.

---

## Instructor grading notes

- **Grade the artifacts.** Open the folder and every required file. If the
  submitted code runs from the documented commands and reproduces accuracy and
  the confusion matrix, the reproducibility part of Criterion 1 is met. If it only
  runs on a personal machine or Colab with undocumented paths, reflect the gap in
  Criterion 1.
- **Both datasets are acceptable.** Do not penalize Fashion-MNIST for a lower
  accuracy, or MNIST for using the course architecture. The requirement is one
  dataset used consistently, an honest evaluation, and an accurate description.
  MNIST around 95–98% is plausible for a small MLP trained for a few epochs;
  Fashion-MNIST is harder, so lower accuracy is expected. Do not require any
  particular accuracy and do not compare with the 97.07% demo as a target.
- **Check the loop, not just the result.** A student can reach a plausible
  accuracy with a subtly wrong loop (for example, missing `zero_grad`). Inspect the
  five calls and their order. If `zero_grad` is between `backward` and `step`, the
  weights cannot update; if `zero_grad` is missing, gradients accumulate. Score
  Criterion 3 at Developing unless the code is demonstrably corrected.
- **Test-set leakage.** If the student chose epochs or widths by watching test
  accuracy, the reported score is optimistic. Note it as a threat; reflect in
  Criterion 4 (and Criterion 6 if not acknowledged). If test data entered training
  or normalization statistics, score Criterion 2 at Developing.
- **Normalization constants.** MNIST constants `(0.1307,)`, `(0.3081,)` are the
  course standard. For Fashion-MNIST, accept any training-split mean/std the
  student computes and reports (commonly around 0.286 and 0.353); penalize only if
  constants are unstated, computed on the test split, or inconsistent between
  training and inference.
- **Accuracy and per-class conventions.** `metrics.json` may store fractions in
  `[0, 1]` or percentages, provided the model card states which and the report
  matches. Recompute `trace(cm)/sum(cm)` and per-class `cm[i,i]/row_sum[i]`
  yourself; check the report's values against them. Accuracy to two decimals.
- **Confusion matrix orientation.** Rows must be true labels and columns predicted.
  A transposed matrix still yields the same accuracy, but per-class accuracy and
  the weak-class/confusion analysis change; check orientation and consistency.
- **Checkpoint safety.** The brief requires `weights_only=True`. If a student used
  `torch.save(model)` and cannot load with `weights_only=True`, score Criterion 5
  at Developing; the load path is part of the learning objective.
- **Inference parity.** Verify that single-image inference uses the same transform
  constants and adds a batch axis. A correct prediction from raw `[0, 1]` pixels is
  unlikely for a normalized model; if reported, check the code.
- **Word count.** 400–600 words excluding headings, table, and code. Small
  deviations (about ±10%) are acceptable when content is complete; larger
  deviations should be reflected in Criterion 1 and/or 6.
- **"Tools used" disclosure.** Required by the assessment policy. A missing or
  vague disclosure costs Criterion 6 at least one level; if there is evidence of
  undisclosed copying or fabricated results, follow the academic integrity
  policy.
- **Partial credit.** Award the level matching the majority of observable
  evidence. When between levels, use the lower unless the evidence clearly meets
  the higher. Record one or two notes per criterion for feedback.
- **Connection to Week 6.** The code structure (data pipeline, five-step loop,
  evaluation loop, checkpoint) is directly reusable with a CNN. If the submission
  is strong, tell the student to carry the pipeline into Week 6 and replace only
  the model class and input shape.
