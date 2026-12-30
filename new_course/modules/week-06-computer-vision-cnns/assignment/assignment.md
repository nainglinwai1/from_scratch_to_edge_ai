# Week 6 Assignment — Train, Evaluate, and Explain a CIFAR-10 CNN

**Course:** From Scratch to Edge AI (12 weeks)
**Week:** 6 of 12
**Points:** 20
**Work mode:** Individual
**Estimated time:** 3–4 hours
**Due:** Before Week 7, Session 1
**Submission:** One zip containing your `week06_submission/` folder

---

## 1. Purpose

The purpose of this assignment is to train a convolutional neural network (CNN) **from scratch**, evaluate it honestly, explain what it learned and where it fails, and package the result so it can be reused. This is the Week 6 lab applied to your own run, with the analysis written up for a reader who has not seen your notebook.

No pretrained weights are allowed. You will build the model yourself, split the data yourself, report test accuracy and a confusion matrix, analyse misclassified examples, visualise feature maps, save and reload the model, and run inference on a held-out image. The checkpoint you produce is also the input to Week 8's ONNX export and quantization lab, so keep it clean and documented.

## 2. Scenario

You are the vision engineer on a small edge-AI team. A stakeholder asks: "Can a small CNN trained only on our labelled images recognise these classes well enough to be useful — and how do you know where it fails?" You have a laptop or a free GPU runtime, one week, and a mandate to **report evidence, not just accuracy**.

Choose **one dataset and use it throughout**:

- **Preferred:** CIFAR-10 (10 classes, 32×32 RGB, 45,000 / 5,000 / 10,000 train/validation/test). Use the course's CIFAR-10 pipeline, or your own from-scratch CNN with the same input shape.
- **Approved alternative:** a different image-classification dataset approved by your instructor (for example, a small custom 5–10 class dataset you collected, or a torchvision dataset such as Fashion-MNIST). State the approval in `README.md`; adapt the input channels, normalization, and class list; keep a held-out test split that you touch once.

Grading does not favour CIFAR-10 over an approved alternative. Consistency, correct methodology, and honest interpretation matter. Your accuracy may differ from the course reference (77.66%); report **what you measure**.

## 3. Learning objectives assessed

| LO | How this assignment assesses it |
|---|---|
| **LO1** | Document image preprocessing: channels, layout (HWC/CHW/NCHW), resize, scaling, normalization, and why statistics must be reused at inference. |
| **LO2** | Justify the CNN design over an MLP baseline with parameter counts and the locality/weight-sharing/hierarchy argument. |
| **LO3** | Report the architecture and parameter counts; show the output-size and parameter arithmetic for at least two layers. |
| **LO4** | Trace shapes through the model to the logits; explain flatten size and pooling. |
| **LO5** | Implement an honest train/validation/test loop with augmentation only on training, `train()`/`eval()`, and `zero_grad`/`step`. |
| **LO6** | Report test accuracy, confusion matrix, per-class precision/recall/F1, and error analysis with misclassified examples. |
| **LO7** | Visualise learned filters or intermediate feature maps and interpret them cautiously. |
| **LO8** | Save a checkpoint with metadata, verify the reload, run single-image inference with matched preprocessing, and prepare an export-ready checkpoint for Week 8. |

## 4. What you will submit

Create this folder. Names matter: the grader looks for these paths.

```text
week06_submission/
├── week06_assignment.ipynb        # executed top to bottom, outputs visible
├── report.md                      # 400–600 words (see Section 7) + Tools used
├── README.md                      # dataset, approval (if alternative), seed, how to run, file map
└── artifacts/
    ├── model.pt                   # checkpoint: state_dict + metadata
    ├── metrics.json               # machine-readable results (see Step 9)
    ├── training_curves.png        # loss and accuracy per epoch (train vs validation)
    ├── confusion_matrix.png       # labelled 10×10 (or k×k) matrix
    ├── per_class_metrics.json     # precision, recall, F1, support per class + macro avg
    ├── misclassified_examples.png # 6–8 confident errors with true/pred/confidence
    ├── feature_maps.png           # early and deep maps for one held-out image
    └── inference_sample.png       # held-out image + top-3 probabilities
```

If you prefer scripts to a notebook, submit `train.py` and `evaluate.py` instead of the notebook, plus a short `run_log.txt`; the notebook is the recommended format. If your notebook imports a model class from another file, copy that file into `week06_submission/` so the package is self-contained. Do not submit absolute paths or datasets inside the zip.

### Required content by file

| File | Required content |
|---|---|
| `week06_assignment.ipynb` | Top-cell title, purpose, runtime estimate, "run top to bottom"; deterministic seed (`SEED = 42`); data split; preprocessing; model definition; parameter count; training loop; validation; one test evaluation; confusion matrix; per-class metrics; error gallery; feature-map hook; save/load verification; single-image inference. All outputs saved. |
| `artifacts/model.pt` | `state_dict` plus metadata: `model_name`, `class_names`, `input_shape` (for CIFAR-10: `[1, 3, 32, 32]`), `normalization` (mean/std), `params`, `test_accuracy`, `epochs`, `seed`, `export_ready: True`. |
| `artifacts/metrics.json` | Valid JSON with: dataset, split sizes, config (epochs, batch, lr, optimizer, augmentation, seed), history (train/val loss and accuracy), test loss and accuracy, correct/total, class names, confusion matrix, per-class precision/recall/F1/support, macro average, top confused pairs, worst/best recall classes, inference top-3, checkpoint bytes. |
| `artifacts/per_class_metrics.json` | Per-class precision, recall, F1, support, plus macro and weighted averages (or the same block inside `metrics.json` if you clearly point to it). |
| `artifacts/feature_maps.png` | At least two layers of one held-out image (early and deep); caption with layer names and shapes; colour scale labelled or explained. |
| `report.md` | 400–600 words (excluding headings, tables, code, references) with the sections in Section 7 and the required **"Tools used"** disclosure. |
| `README.md` | Dataset and approval note (if alternative), seed, environment, exact run command, and a one-line description of each artifact. |

## 5. Before you start

- **Environment.** Use the Week 6 stack: Python 3.12, PyTorch 2.x, torchvision, NumPy 1.26, Matplotlib, scikit-learn. A GPU is recommended; CPU works if you allow time or reduce epochs (and say so in the report). Install `requirements.txt` from the module root.
- **Terminology.** CNN, MLP, NCHW, ReLU, logits, softmax, precision, recall, F1, macro average, confusion matrix, checkpoint, `state_dict`, forward hook.
- **Rules.**
  - Train **from scratch**. No pretrained weights and no transfer learning in the main model.
  - Never train on, augment with, tune on, or normalize with the test split. Touch test once at the end.
  - Seed everything (`SEED = 42`), record it, and report the seed with your results.
  - No absolute paths in code, outputs, or metadata. No hidden data downloads other than the documented dataset download.
  - CIFAR-10 images are 32×32 RGB; keep 10 classes unless your approved alternative differs.
- **Time plan.** The steps below take about 3–4 hours including the report. Read the whole brief before starting.

## 6. Step-by-step task list

| Step | Task | Time |
|---|---|---:|
| 1 | Choose the dataset and set up | 10 min |
| 2 | Build the data pipeline and split | 20 min |
| 3 | Build the CNN and count parameters | 20 min |
| 4 | Train with validation monitoring | 30 min |
| 5 | Evaluate once on test; build the confusion matrix | 25 min |
| 6 | Error analysis with misclassified examples | 20 min |
| 7 | Visualise feature maps | 20 min |
| 8 | Save, reload, verify, and infer | 20 min |
| 9 | Write `metrics.json` and the report | 40 min |
| 10 | Self-check and package | 10 min |

### Step 1 — Choose the dataset and set up

Create `week06_submission/` and `week06_submission/artifacts/`. State in `README.md` whether you are using CIFAR-10 or an instructor-approved alternative. If you use CIFAR-10, load it with `torchvision.datasets.CIFAR10`; point the root at a local cache if you have one. Do not commit the dataset.

### Step 2 — Build the data pipeline and split

For CIFAR-10: split 50,000 training images into 45,000 train and 5,000 validation using a seeded permutation; keep 10,000 test. Create two views of the training images so augmentation applies only to the training subset:

- Train: `RandomCrop(32, padding=4)`, `RandomHorizontalFlip(p=0.5)`, `ToTensor`, `Normalize(mean=(0.4914, 0.4822, 0.4465), std=(0.2470, 0.2435, 0.2616))`.
- Validation/test: `ToTensor`, `Normalize` only.

For an approved alternative, use an equivalent deterministic eval transform and label-preserving augmentation; justify any flip/crop in the report. Print split sizes and a sanity batch: shape, dtype, min, max, and a few labels.

### Step 3 — Build the CNN and count parameters

Build `CIFAR10CNN` (recommended) or your own from-scratch CNN. Print the model and the trainable parameter count. Show the output-size and parameter arithmetic for at least two layers (for example, Conv 3→32 and Conv 64→128). Trace one dummy batch through every layer and verify the final shape is `(1, 10)` (or `(1, k)`). Include a one-sentence comparison with an MLP baseline on the same flattened input.

Recommended architecture (666,538 parameters): Conv(3→32, 3×3, p=1)+ReLU → Conv(32→32, 3×3, p=1)+ReLU → MaxPool(2) → Conv(32→64, 3×3, p=1)+ReLU → Conv(64→64, 3×3, p=1)+ReLU → MaxPool(2) → Conv(64→128, 3×3, p=1)+ReLU → MaxPool(2) → Flatten(2,048) → Linear(2,048→256)+ReLU+Dropout(0.4) → Linear(256→10).

### Step 4 — Train with validation monitoring

Train for 8 epochs (CIFAR-10) with Adam (`lr=0.001`), batch size 64, seed 42, CrossEntropyLoss. Each epoch:

1. `model.train()`; iterate minibatches; `optimizer.zero_grad()`; forward; loss; `loss.backward()`; `optimizer.step()`.
2. Accumulate weighted training loss and accuracy.
3. `val_loss, val_acc = evaluate(model, val_loader, criterion)` with `model.eval()` and `torch.no_grad()`.

Record the history and plot training vs validation loss and accuracy. Run at least 8 epochs for CIFAR-10; if you use CPU and reduce epochs, state the number clearly in the report and label any comparison with the reference as not like-for-like. Report the seed and the final validation metrics.

### Step 5 — Evaluate once on test; build the confusion matrix

Evaluate the final model on the test split **once**. Report test loss, test accuracy (correct / total), and the number correct. Compute the confusion matrix with rows = true class and columns = predicted class. Plot it with class labels and counts. Identify:

- the five largest ordered mistakes `(true → predicted, count)`;
- per-class precision, recall, F1, and support (scikit-learn `classification_report` is fine; verify one class by hand from the matrix);
- the worst-recall class and the best-recall class;
- the macro average.

Compare validation accuracy with test accuracy and say whether the difference is small.

### Step 6 — Error analysis with misclassified examples

Collect all test predictions and probabilities. Display 6–8 misclassified examples, choosing the most confident errors (highest probability on the wrong class). For each, show the image, true class, predicted class, and confidence. Then write 2–3 hypotheses for the failures, referring to specific images: ambiguity, background, occlusion, unusual pose, low resolution, or a possibly wrong label. Do not claim a cause you cannot support with the images.

### Step 7 — Visualise feature maps

Choose one held-out image (for CIFAR-10, `demos/assets/sample_image.jpg` is supplied; an approved alternative needs its own test image). Use forward hooks to capture:

- an early layer's output (for `CIFAR10CNN`, `features[3]` is 32 channels at 32×32);
- a deeper layer's output (`features[11]` is 128 channels at 8×8).

Remove the hooks. Display at least four channels from each layer (normalise each channel for display). Print the activation shapes. In the report, explain what early vs deep maps show and state clearly that a bright map is a filter response, not a class probability or a localisation map.

### Step 8 — Save, reload, verify, and infer

Save `artifacts/model.pt` with `state_dict` plus metadata (see Section 4). Reload it into a fresh model, call `eval()`, and verify that logits on a validation batch match the original (report the maximum absolute difference and whether predictions are identical). Run single-image inference on the held-out image:

1. Open as RGB; resize to the model input size; `ToTensor`; normalize with the **saved** mean/std; add batch axis.
2. `model.eval()`, `torch.no_grad()`, softmax, top-3.
3. Save `artifacts/inference_sample.png` showing the image and top-3 probabilities.

State whether the top-1 prediction is correct and why this is a sanity check rather than a benchmark.

### Step 9 — Write `metrics.json` and the report

Write a valid `artifacts/metrics.json` containing every field listed in Section 4. Round sensibly (for example, accuracy to 4 decimals, losses to 4 decimals) and keep internal consistency: every number in `report.md` must match `metrics.json`.

Write `report.md` (400–600 words, excluding headings, tables, code, references) with these sections:

1. **Problem and data** — dataset, classes, split, preprocessing/normalization, why these choices.
2. **Model** — architecture, parameter count, one arithmetic check, why a CNN rather than an MLP.
3. **Training** — optimizer, learning rate, epochs, batch, seed, augmentation; what the curves show.
4. **Evaluation** — test loss/accuracy, confusion matrix, per-class metrics, worst recall, top confusion; validation vs test.
5. **Error analysis** — 2–3 hypotheses tied to specific misclassified examples.
6. **What the model learned** — filters/feature maps, with the caution about interpretation.
7. **Limitations and next steps** — at least two limitations and one concrete improvement to test on validation.
8. **Tools used** — required disclosure (see Section 8).

### Step 10 — Self-check and package

Run the notebook top to bottom from a clean kernel; confirm every artifact exists and every number is consistent. Zip `week06_submission/` and submit it before Week 7, Session 1.

## 7. Report word count

The report body must be **400–600 words**, excluding headings, tables, code, references, and the "Tools used" section if presented as a short list (a list counts; keep it concise). Aim for about 500 words. A report far outside the range loses points under the rubric's report criterion.

## 8. Academic integrity and the "Tools used" disclosure

- The code, analysis, and report must be your own work. You may discuss concepts with classmates, but submit your own implementation and wording.
- You may use the course notebooks, the course helper `demos/week06_support.py`, and standard library documentation. If you copy or adapt code from another source, cite it in a comment and in the report.
- **No pretrained weights, no transfer learning, and no hidden datasets** in the main model. The model must be trained from scratch on your chosen dataset.
- **"Tools used" disclosure (required).** In `report.md`, include a short section titled **"Tools used"** that lists:
  - software libraries and versions (for example, PyTorch 2.13.0, torchvision 0.28.0, scikit-learn 1.9.0);
  - any AI assistants, code generators, or autocomplete tools you used, with a one-sentence description of what they helped with (for example, "Chat assistant used to explain forward hooks; all code reviewed and run by me");
  - if you used no AI tools, write "No AI tools used."
  - any external code or tutorial you adapted, with its source.
- Omitting the disclosure, misrepresenting your work, or using pretrained weights is an academic-integrity matter and is handled under course policy.

## 9. There is no single "correct" accuracy

> **Measure on your own run.** Your accuracy depends on your initialization, augmentation, split, and hardware. Do not copy the course reference numbers (77.66% test accuracy, 0.6487 test loss) into your report unless your own run produces them. A mid-70% result after 8 epochs of CIFAR-10 is healthy for this small from-scratch model; lower accuracy with an honest analysis can score well, and inflated or untraceable numbers cannot. If you use an approved alternative dataset, your accuracy will naturally differ.

## 10. Self-check

Before you submit, confirm:

- [ ] `week06_assignment.ipynb` runs top to bottom in a clean kernel with no errors, and outputs are saved.
- [ ] Data split is 45,000 / 5,000 / 10,000 (or documented alternative); augmentation is applied only to training; the test set is used once.
- [ ] The model is trained from scratch with seed 42 (or documented seed); no pretrained weights; parameter count is printed and correct for your architecture.
- [ ] `artifacts/model.pt` contains `state_dict` plus metadata (class names, input shape, normalization, test accuracy, epochs, seed, `export_ready`).
- [ ] Reload verification reports the maximum logit difference (0.0 for an exact reload) and identical predictions.
- [ ] `artifacts/metrics.json` is valid JSON, contains the required fields, and matches `report.md` and `per_class_metrics.json`.
- [ ] Confusion matrix is labelled, rows are true classes, and the top confused pairs and worst-recall class are identified.
- [ ] `artifacts/misclassified_examples.png` shows 6–8 confident errors with true/predicted/confidence; the report offers 2–3 hypotheses tied to specific images.
- [ ] `artifacts/feature_maps.png` shows early and deep layers with shapes and a display-normalisation note; the report avoids claiming causality or calibrated confidence.
- [ ] `artifacts/inference_sample.png` shows the held-out image and top-3 probabilities; preprocessing matches training; the report frames it as a sanity check.
- [ ] `report.md` is 400–600 words excluding headings/tables/code/references and includes a **"Tools used"** disclosure.
- [ ] `README.md` explains the dataset (and approval if alternative), seed, environment, run command, and artifacts.
- [ ] No absolute paths, no dataset files, no secrets, and no solution notebooks are in the zip.

## 11. Submission

1. Name the folder `week06_submission/` and zip it as `week06_submission_<yourname>.zip`.
2. Submit before Week 7, Session 1, through the course submission link.
3. Keep your checkpoint (`artifacts/model.pt`) — Week 8's optimization lab will build on it (Week 8's assignment accepts the Week 6 CIFAR-10 checkpoint).
4. Late policy and extensions follow `new_course/docs/assessment-plan.md`.

## 12. Grading

The rubric in `assignment/rubric.md` totals **20 points**:

| Criterion | Points |
|---|---:|
| Training and data discipline | 4 |
| Test evaluation and confusion matrix | 4 |
| Error analysis | 4 |
| Feature-map visualisation | 3 |
| Save/load and inference | 3 |
| Report and integrity | 2 |
| **Total** | **20** |
