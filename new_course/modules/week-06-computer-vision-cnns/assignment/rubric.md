# Week 6 Assignment Rubric — Train, Evaluate, and Explain a CIFAR-10 CNN

**Course:** From Scratch to Edge AI (12 weeks)
**Week:** 6 of 12
**Total:** 20 points
**Applies to:** `assignment/assignment.md`

This rubric matches the assessment summary in the Week 6 instructor guide (§8): training and data discipline (4), test evaluation and confusion matrix (4), error analysis (4), feature-map visualisation (3), save/load and inference (3), report and integrity (2).

## How to use this rubric

- Grade each criterion independently from the submitted notebook, artifacts, and report. Open the files; do not grade from the report alone.
- Choose the performance level that best matches the observable evidence, then award the points shown for that level. When evidence sits between two levels, use the lower level unless it clearly meets the higher one.
- Point ranges within a level are shown; the maximum possible total is 20.
- There is no single correct accuracy, file size, or latency. Judge methodology, internal consistency, and interpretation, not whether the student matched a reference number. A mid-70% CIFAR-10 result after 8 epochs is healthy; an approved alternative dataset will have different numbers.
- If the student used an instructor-approved alternative dataset, evaluate the same criteria with the documented input shape, classes, and split.

## At a glance

| Criterion | Max | Exemplary | Proficient | Developing | Beginning |
|---|---:|---:|---:|---:|---:|
| 1. Training and data discipline | 4 | 4 | 3 | 2 | 0–1 |
| 2. Test evaluation and confusion matrix | 4 | 4 | 3 | 2 | 0–1 |
| 3. Error analysis | 4 | 4 | 3 | 2 | 0–1 |
| 4. Feature-map visualisation | 3 | 3 | 2 | 1 | 0 |
| 5. Save/load and inference | 3 | 3 | 2 | 1 | 0 |
| 6. Report and integrity | 2 | 2 | 1.5 | 1 | 0 |
| **Total** | **20** |  |  |  |  |

---

## 1. Training and data discipline — 4 points

| Level | Points | Descriptor |
|---|---:|---|
| **Exemplary** | 4 | Correct 45,000 / 5,000 / 10,000 split (or documented alternative) from a seeded permutation; augmentation applied only to the training subset; validation/test use deterministic transforms; normalization uses fixed training statistics and the same statistics are saved and reused. Model is trained from scratch (no pretrained weights), seeded, with `model.train()`/`model.eval()`, `optimizer.zero_grad()`, `loss.backward()`, `optimizer.step()`, and weighted loss/accuracy accumulation. Validation is evaluated every epoch; test is untouched until the final evaluation. Curves and epoch history are saved. |
| **Proficient** | 3 | The split and training loop are correct and reproducible, but one minor issue exists: for example, a sanity batch or per-epoch validation log is missing, the seed is recorded but not applied to every source, augmentation/transform details are thin, or the training-curves plot is missing while the history is present. The test set is still held out. |
| **Developing** | 2 | Training runs and produces a model, but methodology has a substantive gap: validation images are augmented, normalization is computed per batch or inconsistently, test data influenced training or selection, `zero_grad`/`eval()` is missing in a way that changes results, or the split is not 45,000 / 5,000 / 10,000 and the difference is undocumented. |
| **Beginning** | 0–1 | The model is untrained, uses pretrained weights, trains on the test set, or the notebook does not run top to bottom. No credible training evidence. |

**Observable checks:** read the split code and print; confirm augmentation is attached only to the training view; inspect `optimizer.zero_grad()` and `model.eval()` in the loop; check seed values; verify the test set appears only after the last epoch; open `training_curves.png` and compare with `metrics.json` history.

---

## 2. Test evaluation and confusion matrix — 4 points

| Level | Points | Descriptor |
|---|---:|---|
| **Exemplary** | 4 | Test loss and accuracy are computed once on the full held-out split; accuracy matches correct/total; the 10×10 (or k×k) confusion matrix is labelled with rows = true and columns = predicted, counts visible, and matches `metrics.json`. Per-class precision, recall, F1, and support are reported and at least one class is verified by hand from the matrix; macro average is reported; the five largest ordered mistakes, worst-recall class, and best-recall class are identified; validation vs test accuracy is compared. |
| **Proficient** | 3 | Evaluation is correct on the full test set with a labelled confusion matrix and per-class metrics, but one minor item is missing or imprecise: for example, macro average is omitted, the five mistakes are listed without the worst/best summary, or the validation-vs-test comparison is absent. |
| **Developing** | 2 | Evaluation exists but has a substantive flaw: only a subset is evaluated without justification, the confusion matrix has no labels or swaps rows/columns, per-class metrics are missing, accuracy is inconsistent with the matrix diagonal, or the test set was reused for tuning. |
| **Beginning** | 0–1 | No test evaluation, no confusion matrix, or numbers are fabricated/inconsistent with the outputs. |

**Observable checks:** recompute accuracy from correct/total and from the confusion-matrix diagonal; check the row/column labels; verify precision/recall for one class from the matrix; compare `metrics.json`, `per_class_metrics.json`, the plot, and the report.

---

## 3. Error analysis — 4 points

| Level | Points | Descriptor |
|---|---:|---|
| **Exemplary** | 4 | `misclassified_examples.png` shows 6–8 misclassified test images, selected by high confidence on the wrong class, each labelled with true class, predicted class, and confidence. The report offers 2–3 specific, image-grounded hypotheses (ambiguity, occlusion, background, pose, resolution, possible label error) and connects them to observed confusions. It avoids overclaiming causes the images cannot support. |
| **Proficient** | 3 | Misclassified examples are shown and labelled, and hypotheses are offered, but one of the following is missing: confidence values, the high-confidence selection rationale, or specificity (hypotheses are generic rather than tied to particular images). |
| **Developing** | 2 | A gallery exists, but it shows random or correct examples, has missing labels, or the written analysis is a single generic sentence with no link to the images. |
| **Beginning** | 0–1 | No error gallery, or the analysis is absent or contradicts the evidence. |

**Observable checks:** open `misclassified_examples.png`; confirm titles include true, predicted, and confidence; check the indices are sorted by wrong-class confidence; read the report hypotheses against the specific images.

---

## 4. Feature-map visualisation — 3 points

| Level | Points | Descriptor |
|---|---:|---|
| **Exemplary** | 3 | Forward hooks capture an early and a deeper layer for one held-out image; hooks are removed; activation shapes are printed and match the architecture; at least four channels per layer are displayed with per-channel normalisation for display; the report explains early vs deep differences and states that a bright map is a filter response, not a class probability or a localisation map. |
| **Proficient** | 2 | Visualisation is correct with shapes shown, but one requirement is incomplete: for example, only one layer is shown, fewer than four channels, display normalisation is unexplained, or the interpretation overstates what the maps prove. |
| **Developing** | 1 | A figure exists but has a substantive problem: shapes are wrong or unprinted, the wrong layer is captured, hooks are leaked, or the image is not a held-out sample / is a training image without note. |
| **Beginning** | 0 | No feature-map visualisation or it is not from the trained model. |

**Observable checks:** inspect hook registration/removal and captured shape output; check the figure has early and deep rows; read the caption and report for the "not a probability/localisation" caution.

---

## 5. Save/load and inference — 3 points

| Level | Points | Descriptor |
|---|---:|---|
| **Exemplary** | 3 | `artifacts/model.pt` contains `state_dict` plus metadata (model name, class names, input shape, normalization mean/std, params, test accuracy, epochs, seed, `export_ready: True`). Reload uses the same architecture; `eval()` is called; verification reports the maximum absolute logit difference (0.0 for an exact reload) and identical predictions. Single-image inference on a held-out image matches training preprocessing (RGB, resize, ToTensor, saved normalization, batch axis, `eval()` + `no_grad()`, softmax, top-3); `inference_sample.png` shows the image and top-3 probabilities; the report frames the result as a sanity check, not a benchmark. |
| **Proficient** | 2 | Save/load and inference work, but one requirement is missing or thin: for example, metadata lacks normalization or input shape, reload verification is not shown, the inference image is from the training set without note, or preprocessing matching is implied but not shown. |
| **Developing** | 1 | A checkpoint exists but reload verification is missing or fails; inference uses different preprocessing (for example, different mean/std or no resize) without acknowledging it; or the top-3 is not displayed. |
| **Beginning** | 0 | No checkpoint, no inference, or the saved artifact cannot be loaded. |

**Observable checks:** load `model.pt` with `torch.load(..., weights_only=True)`; print keys; check metadata fields; inspect reload comparison output; inspect inference transform and `inference_sample.png`.

---

## 6. Report and integrity — 2 points

| Level | Points | Descriptor |
|---|---:|---|
| **Exemplary** | 2 | `report.md` is 400–600 words excluding headings/tables/code/references; covers all required sections (problem/data, model, training, evaluation, error analysis, what the model learned, limitations/next steps); every number matches `metrics.json`; includes a clear **"Tools used"** disclosure listing libraries, any AI assistants and their role, and any adapted external code (or "No AI tools used"); `README.md` documents dataset, seed, run command, and artifacts; no pretrained weights, no absolute paths, no dataset files in the zip. |
| **Proficient** | 1.5 | Report is complete and internally consistent but has one issue: slightly outside 400–600 words, the "Tools used" disclosure is vague (for example, omits an AI assistant or library versions), one required section is thin, or `README.md` lacks a run command or approval note. Integrity is not in question. |
| **Developing** | 1 | Report is missing multiple required sections, numbers conflict with `metrics.json`, is far outside the word range, or the "Tools used" disclosure is absent. |
| **Beginning** | 0 | No report, or evidence of pretrained weights, test-set tuning, fabricated numbers, or undisclosed AI/tool use. |

**Observable checks:** count report words (exclude headings, tables, code, references); compare every numeric claim with `metrics.json`; read the "Tools used" section; check `README.md`; scan the zip for dataset files and absolute paths; confirm no pretrained model loading (`torchvision.models`, `pretrained=True`, etc.).

---

## Score sheet

| Criterion | Max | Score | Notes |
|---|---:|---:|---|
| 1. Training and data discipline | 4 |  |  |
| 2. Test evaluation and confusion matrix | 4 |  |  |
| 3. Error analysis | 4 |  |  |
| 4. Feature-map visualisation | 3 |  |  |
| 5. Save/load and inference | 3 |  |  |
| 6. Report and integrity | 2 |  |  |
| **Total** | **20** |  |  |

## General feedback rules

- Give credit for an honest, well-documented weaker result over an unverifiable strong claim.
- Do not penalise an approved alternative dataset for different accuracy; evaluate methodology and interpretation.
- If the notebook does not run top to bottom, cap criterion 1 at 1 point and note it in feedback; other artifacts may still earn points if they are consistent and traceable.
- Report score by criterion and a one-paragraph summary: one strength and one concrete next step.
