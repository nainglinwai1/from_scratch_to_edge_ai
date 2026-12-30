# Week 5 Assignment — PyTorch Image Classifier with a Complete Training Loop

**Course:** From Scratch to Edge AI (12 weeks)
**Week:** 5 of 12
**Points:** 20
**Work mode:** Individual
**Estimated time:** 2–3 hours
**Due:** Before Week 6, Session 1
**Submission:** One zip containing the `week05_submission/` folder

---

## 1. Purpose

The purpose of this assignment is to build a complete, honest PyTorch image
classifier on your own: load a real dataset, preprocess it, define a model,
train it with the five-step loop, evaluate it with a confusion matrix, save and
reload a checkpoint, and classify a single image. You will also write a short
report that interprets your results and discloses any tools you used.

This is the same workflow you practised in Session 2, applied to a dataset and
model that you configure yourself. The training loop and evaluation code carry
directly into Week 6's convolutional networks; only the model changes.

## 2. Task overview

Choose **one** dataset and use it throughout:

- **MNIST** — 60,000 training and 10,000 test images, 28×28 grayscale, digits
  0–9. Reference in the Week 5 demo: 97.07% (9,707/10,000) with a 109,386-parameter
  MLP after 3 epochs.
- **Fashion-MNIST** — 60,000 training and 10,000 test images, 28×28 grayscale,
  10 clothing classes: T-shirt/top, Trouser, Pullover, Dress, Coat, Sandal, Shirt,
  Sneaker, Bag, Ankle boot. It is harder than MNIST; expect a lower accuracy with
  a small MLP.

Both are available through `torchvision.datasets`. State your choice in
`model_card.md`, `metrics.json`, and `report.md`; do not switch datasets halfway
through. Grading does not favor one dataset or a particular accuracy. Consistency,
correct loops, honest evaluation, and clear interpretation matter.

Your classifier must:

1. use `ToTensor()` and `Normalize` preprocessing with statistics that you state;
2. use a `Dataset` and `DataLoader` with a seeded training shuffle;
3. define an `nn.Module` with `Flatten`, at least **two hidden `nn.Linear` layers
   with ReLU**, and 10 output logits;
4. use `nn.CrossEntropyLoss` and an optimizer (Adam or SGD) with stated settings;
5. implement the five-step training loop (zero gradients, forward, loss, backward,
   step) for at least **3 epochs**;
6. evaluate on the full 10,000-image test split with `model.eval()` and
   `torch.no_grad()`, reporting accuracy, a 10×10 confusion matrix, per-class
   accuracy, the weakest class, and the most frequent misclassification;
7. save a `state_dict` checkpoint with metadata, reload it into a fresh model
   with `weights_only=True`, verify outputs match, and classify one test image
   with preprocessing that matches training;
8. write a 400–600 word report with the required **“Tools used”** disclosure.

## 3. Learning objectives assessed

| LO | How this assignment assesses it |
|---|---|
| **LO1** | Set up tensors, dtype, and device correctly; state preprocessing constants and input shapes. |
| **LO2** | Use `reshape`/`unsqueeze` where needed and confirm tensor shapes through the data pipeline and model. |
| **LO3** | Correctly use `backward()`, gradient accumulation, `zero_grad()`, `no_grad()`, and `detach()`/`.cpu()` where appropriate. |
| **LO4** | Build an `nn.Module` with `nn.Linear`/`nn.ReLU`/`nn.Flatten`, count parameters by hand, and report the architecture. |
| **LO5** | Build datasets, transforms, and seeded `DataLoader`s; inspect a batch; explain normalization. |
| **LO6** | Use `CrossEntropyLoss` with raw logits and int64 labels; implement the five-step loop in order. |
| **LO7** | Evaluate on held-out data with accuracy, confusion matrix, per-class accuracy; save/load a checkpoint; run single-image inference. |
| **LO8** | Explain one limitation of the flattened MLP and one concrete next step (for example, a CNN in Week 6). |

## 4. What you will submit

Create the folder and files below. Names matter: the grader looks for these paths.

```text
week05_submission/
├── train.py                 # or week05_assignment.ipynb, executed top to bottom
├── model.py                 # optional; only if the model class is in a separate file
├── checkpoint.pt            # saved state_dict + metadata
├── metrics.json             # all measured numbers and settings
├── confusion_matrix.png     # 10 x 10 test confusion matrix
├── training_curves.png      # training loss and accuracy over epochs
├── model_card.md            # model, data, preprocessing, interface, results
└── report.md                # 400-600 word analysis, including "Tools used"
```

If you submit a notebook, it must be **executed top to bottom** with outputs
saved, and it must reproduce the checkpoint, metrics, and plots. If you submit
`train.py`, include the inference steps (reload and single-image prediction) in
the same script or in a clearly documented separate section/cell. The code must
run from documented commands with no hard-coded absolute paths.

### Required content by file

| File | Required content |
|---|---|
| `train.py` or `.ipynb` | Seeds; data loading with transforms; model; loss/optimizer; five-step training loop; evaluation loop; confusion matrix; checkpoint save; reload verification; single-image inference. Runs from documented commands. |
| `checkpoint.pt` | Dictionary with at least `arch` (a string name), `state_dict` (CPU tensors), `seed`, `epochs`, `test_accuracy`, `preprocessing` (mean/std), and `classes`. Loadable with `weights_only=True`. |
| `metrics.json` | Valid JSON with the fields in §6 Step 7; no `null` placeholders. |
| `confusion_matrix.png` | 10×10 matrix with axes labeled true/predicted, digits 0–9, values readable, and a title with accuracy. |
| `training_curves.png` | Training loss and training accuracy per epoch (two panels or clearly labeled lines). |
| `model_card.md` | Dataset, model architecture, parameter count, input shape, preprocessing constants, optimizer/loss/batch/epochs/seed, test accuracy, class names, checkpoint keys, versions. |
| `report.md` | 400–600 words excluding headings, table, and code; sections in §6 Step 8; includes the “Tools used” disclosure. |

> **There is no single target accuracy.** Your result depends on dataset, model
> width, optimizer, epochs, and seed. You are graded on correct loops, honest
> evaluation, reproducibility, and interpretation of your own numbers. Do not copy
> the Week 5 demo numbers (97.07%) into your report.

## 5. Before you start

- **Environment.** Python 3.12, PyTorch 2.x, torchvision, NumPy, Matplotlib (the
  module's `requirements.txt`). A CUDA GPU is optional; CPU works. If you use
  Colab, say so in the report and save outputs before downloading.
- **Terminology.** `state_dict` = ordered dictionary of parameter tensors;
  `logits` = raw class scores before softmax; `confusion matrix` = counts by true
  and predicted class; `epoch` = one full pass over the training set.
- **Working directory.** Run from your `week05_submission/` folder so relative
  paths work. For datasets, use a relative root such as `data`: torchvision will
  download MNIST or Fashion-MNIST there once (~12 MB for MNIST, ~30 MB for
  Fashion-MNIST).
- **Time plan.** Steps 1–8 below take about 2 hours 30 minutes to 3 hours,
  including writing the report. Read the whole brief before starting.

## 6. Step-by-step task list

| Step | Task | Time |
|---|---|---:|
| 1 | Set up and choose the dataset | 10 min |
| 2 | Build the data pipeline | 20 min |
| 3 | Define and inspect the model | 20 min |
| 4 | Train with the five-step loop | 35 min |
| 5 | Evaluate and analyse errors | 25 min |
| 6 | Save/load checkpoint and classify one image | 20 min |
| 7 | Write `metrics.json` and `model_card.md` | 15 min |
| 8 | Write `report.md` and self-check | 30 min |

### Step 1 — Set up and choose the dataset (10 min)

Create `week05_submission/` and confirm the environment:

```bash
mkdir -p week05_submission
cd week05_submission
python -c "import torch, torchvision, numpy, matplotlib; print(torch.__version__, torchvision.__version__, numpy.__version__)"
```

Set a seed at the top of your script or notebook:

```python
SEED = 42
import random
import numpy as np
import torch

random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)
if torch.cuda.is_available():
    torch.cuda.manual_seed_all(SEED)

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print("device:", device.type)
```

Choose MNIST or Fashion-MNIST and record the class names. Do not switch later.

### Step 2 — Build the data pipeline (20 min)

Use `ToTensor()` and `Normalize`. For MNIST, the course constants are
`Normalize((0.1307,), (0.3081,))`. For Fashion-MNIST, compute the training-pixel
mean and standard deviation once and report the constants you use (commonly around
0.286 and 0.353), then use the same constants for training, evaluation, and
inference. Do not compute statistics on the test split.

```python
from torchvision import datasets, transforms

transform = transforms.Compose([
    transforms.ToTensor(),
    transforms.Normalize((MEAN,), (STD,)),   # state your constants
])

train_ds = datasets.MNIST(root="data", train=True, download=True, transform=transform)
test_ds = datasets.MNIST(root="data", train=False, download=True, transform=transform)
# For Fashion-MNIST use datasets.FashionMNIST with the same arguments.
```

Create a training loader with `shuffle=True` and a **private seeded generator**,
and a test loader with `shuffle=False` (give it its own seeded generator too, so
iterating it does not advance the global RNG). Use a documented batch size, for
example 64. Print:

- `len(train_ds)`, `len(test_ds)`;
- number of train/test batches;
- one batch's image shape, image dtype, label shape, and label dtype.

Expected counts are 60,000 / 10,000 images. For batch 64: 938 train batches and
157 test batches, with final batch sizes 32 and 16. Confirm the test split is not
used for training.

### Step 3 — Define and inspect the model (20 min)

Define an `nn.Module` with `nn.Flatten()`, at least two hidden `nn.Linear` layers
with `nn.ReLU()`, and a final `nn.Linear` to 10 logits. For example, you may use
the course architecture `Linear(784, 128) → ReLU → Linear(128, 64) → ReLU →
Linear(64, 10)` (109,386 parameters) or choose your own widths. **Do not put
softmax in `forward`.** Print the model, count the parameters by hand (show the
arithmetic in `model_card.md`), and verify the count with code:

```python
params = sum(p.numel() for p in model.parameters())
print("parameters:", params)
```

Pass a dummy batch such as `torch.zeros(8, 1, 28, 28)` through the model and print
the output shape; it must be `(8, 10)`.

### Step 4 — Train with the five-step loop (35 min)

Set up `nn.CrossEntropyLoss` and an optimizer (Adam, lr = 0.001, or SGD with a
stated learning rate and momentum). Write the loop yourself; do not hide it in a
library call. For every batch:

1. move images and labels to the device;
2. `optimizer.zero_grad()`;
3. `logits = model(images)`;
4. `loss = criterion(logits, labels)`;
5. `loss.backward()`;
6. `optimizer.step()`.

Train for at least **3 epochs**. Record per-epoch mean training loss and training
accuracy, weighted by batch size. Fix the recipe in advance or, if you experiment
with epochs or widths, use a validation split carved from the training data —
never the test split. State the final choice in the report. Keep the test set
untouched during training.

### Step 5 — Evaluate and analyse errors (25 min)

Evaluate the final model on the full 10,000-image test split with `model.eval()`
and `torch.no_grad()`; no weight updates and no shuffling. Compute:

- test loss and overall accuracy (`correct / 10,000`, as a percentage with two
  decimals);
- a 10×10 confusion matrix with rows = true class, columns = predicted class;
- per-class accuracy = diagonal entry divided by the row total (two decimals);
- the weakest class and the most frequent off-diagonal misclassification (true
  class, predicted class, count).

Save a readable `confusion_matrix.png` (axis labels, digit ticks, annotated counts
or clear color scale, title with accuracy) and `training_curves.png` (loss and
accuracy over epochs). For MNIST, check whether the errors concentrate in digits
such as 8, 9, or 3; for Fashion-MNIST, check which garment classes are confused.
Use the confusion matrix in the report; do not rely on overall accuracy alone.

Useful NumPy pattern:

```python
import numpy as np
cm = np.zeros((10, 10), dtype=int)
for true_label, predicted in zip(all_labels, all_preds):
    cm[int(true_label), int(predicted)] += 1
accuracy = np.trace(cm) / cm.sum()
per_class = np.diag(cm) / cm.sum(axis=1)
```

### Step 6 — Save/load checkpoint and classify one image (20 min)

Save a checkpoint dictionary with `torch.save`:

```python
checkpoint = {
    "arch": "YourModelName",
    "state_dict": {k: v.detach().cpu() for k, v in model.state_dict().items()},
    "seed": SEED,
    "epochs": EPOCHS,
    "test_accuracy": test_accuracy,
    "preprocessing": {"mean": MEAN, "std": STD},
    "classes": CLASS_NAMES,
}
torch.save(checkpoint, "checkpoint.pt")
```

Create a fresh model instance, load the file with
`torch.load("checkpoint.pt", map_location="cpu", weights_only=True)`, call
`load_state_dict`, move the model to the device, and call `.eval()`. Verify that
logits from the original and reloaded models match on one test batch (print the
maximum absolute difference; it should be small, around `0.0` for an identical
reload). Then classify one test image (for example, `test_ds[0][0]`): add a batch
axis with `unsqueeze(0)`, apply the same preprocessing, run in `eval()` and
`no_grad()`, apply softmax, and print the true label, predicted label, confidence,
and top-3 probabilities. Record the values in `metrics.json`.

### Step 7 — Write `metrics.json` and `model_card.md` (15 min)

`metrics.json` must be valid JSON with measured values (no `null` placeholders).
Use this schema; adjust architecture/model names for your submission:

```json
{
  "student": {"name": "Your Name", "dataset": "MNIST"},
  "model": {
    "name": "YourModel",
    "architecture": "Flatten-784-128-64-10",
    "parameters": 0,
    "input_shape": [1, 28, 28],
    "num_classes": 10
  },
  "data": {
    "train_images": 60000,
    "test_images": 10000,
    "batch_size": 64,
    "train_batches": 0,
    "test_batches": 0,
    "seed": 42,
    "mean": 0.1307,
    "std": 0.3081
  },
  "training": {
    "epochs": 0,
    "optimizer": "Adam",
    "learning_rate": 0.001,
    "loss": "CrossEntropyLoss",
    "history": [{"epoch": 1, "train_loss": 0.0, "train_accuracy": 0.0}]
  },
  "evaluation": {
    "test_loss": 0.0,
    "test_accuracy": 0.0,
    "test_correct": 0,
    "test_total": 10000,
    "confusion_matrix": [[0]],
    "per_class_accuracy": [0.0],
    "weakest_class": 0,
    "most_frequent_confusion": {"true": 0, "predicted": 0, "count": 0}
  },
  "checkpoint": {
    "file": "checkpoint.pt",
    "bytes": 0,
    "reload_max_abs_diff": 0.0
  },
  "single_image": {
    "index": 0,
    "true_label": 0,
    "predicted": 0,
    "confidence": 0.0,
    "top3": [{"class": 0, "probability": 0.0}]
  },
  "versions": {"python": "", "torch": "", "torchvision": "", "numpy": ""},
  "tools_used": "Short disclosure matching report.md"
}
```

Notes: `test_accuracy` and `per_class_accuracy` may be fractions in `[0, 1]`
(consistent with the demo) or percentages; state which in `model_card.md` and use
the same convention in the report. `confusion_matrix` must be a full 10×10 list of
integers summing to 10,000. `top3` must have three entries summing to at most 1.

`model_card.md` should include: dataset and class names; model architecture and
parameter count (with arithmetic); input shape `(1, 28, 28)`; preprocessing
constants; loss, optimizer, learning rate, batch size, epochs, seed, device;
test accuracy; the checkpoint keys; and library versions. A short template:

```markdown
# Model card — [Dataset] classifier

- **Dataset:** [MNIST or Fashion-MNIST], 60,000 train / 10,000 test, 28x28 grayscale
- **Classes:** [list all 10 class names]
- **Architecture:** Flatten -> Linear(784, H1) -> ReLU -> Linear(H1, H2) -> ReLU -> Linear(H2, 10)
- **Parameters:** [total; show per-layer arithmetic]
- **Input:** (1, 28, 28) float32, NCHW
- **Preprocessing:** ToTensor(); Normalize(mean=[...], std=[...])
- **Training:** Adam lr=[...], batch=[...], epochs=[...], seed=42, device=[...]
- **Test accuracy:** xx.xx% (c / 10,000)
- **Checkpoint keys:** arch, state_dict, seed, epochs, test_accuracy, preprocessing, classes
- **Versions:** Python ..., PyTorch ..., torchvision ..., NumPy ...
```

### Step 8 — Write `report.md` and self-check (30 min)

Write 400–600 words, excluding headings, the results table, and code. Use these
sections plus the required “Tools used” disclosure:

1. **Method.** Dataset and split; preprocessing constants; model and parameter
   count; loss; optimizer and learning rate; batch size; epochs; seed; whether
   you used a validation split and why.
2. **Results.** Include a table such as:

   | Metric | Value |
   |---|---:|
   | Test accuracy | |
   | Correct / total | |
   | Test loss | |
   | Weakest class (per-class accuracy) | |
   | Most frequent confusion (count) | |

   Also summarize the per-epoch training loss and accuracy.
3. **Interpretation.** What happened during training? Which classes are weakest
   and why might that be? What does the confusion matrix show beyond overall
   accuracy? Name one concrete error example you saw or would expect.
4. **Threats to validity.** Give 2–3 specific threats, for example: a single seed
   and single training run; no validation split or tuning done on test data (if
   applicable); preprocessing mismatch risk at inference; dataset difficulty or
   class imbalance; a small MLP's capacity limit.
5. **Next step.** One concrete improvement you would try next and why — for
   example, a convolutional network (Week 6), more epochs, data augmentation, a
   validation split for tuning, or a wider hidden layer.
6. **Tools used (required disclosure).** In one to three sentences, disclose any
   AI assistants, code-generation tools, or external resources you used and how
   (for example: “Used an AI assistant to explain `torch.Generator` seeding; all
   code written, run, and verified by me.”). This disclosure is required by the
   course assessment policy (`docs/assessment-plan.md` §5). Tools may be used as
   tutors; submitted code, measurements, and prose must be your own.

Use your own numbers from `metrics.json`. If your accuracy differs from the Week 5
demo or a classmate’s, that is expected; explain the difference (dataset, model,
epochs, seed, device) rather than changing the numbers.

## 7. Evaluation checklist

Your submission is worth 20 points. The rubric in `assignment/rubric.md` gives the
full descriptors; this table summarizes what the grader checks.

| Criterion | Points | What the grader checks | Where to look |
|---|---:|---|---|
| Completeness & reproducibility | 3 | All required files; `metrics.json` valid and complete; report 400–600 words; code reruns from documented commands and seed. | submission folder, `train.py`/notebook, `metrics.json` |
| Data pipeline | 3 | `ToTensor` + `Normalize` with stated constants; seeded shuffle; batch shape/dtype; test split not used for training; dataset choice stated. | code, `metrics.json`, `model_card.md` |
| Model & training loop | 5 | `nn.Module` with Flatten, ≥2 hidden Linear+ReLU, 10 logits; correct parameter count; `CrossEntropyLoss` on logits + int64 labels; five steps in correct order; ≥3 epochs; training evidence. | code, `metrics.json`, plots |
| Evaluation & error analysis | 4 | Full 10,000-image test evaluation with `eval()` + `no_grad()`; accuracy, 10×10 confusion matrix, per-class accuracy, weakest class, most frequent confusion; readable plots. | code, `metrics.json`, PNGs, report |
| Checkpoint, reload & inference | 3 | `checkpoint.pt` with `state_dict` + metadata; loads with `weights_only=True`; max logit diff reported; single-image inference with matching preprocessing; true/predicted/confidence/top-3 recorded. | `checkpoint.pt`, code, `metrics.json` |
| Report & reflection | 2 | Method, results table, interpretation, 2–3 threats, next step, “Tools used”; numbers match `metrics.json`. | `report.md` |
| **Total** | **20** |  |  |

## 8. Academic integrity

- This is an **individual** assignment. You may discuss concepts, APIs, and
  troubleshooting with classmates, and consult official documentation (PyTorch,
  torchvision) and the course materials.
- Write your own code, run your own training, and write your own report. Do not
  copy another student's code, numbers, or prose. Do not fabricate results or
  hand-edit `metrics.json` to match a target.
- Cite any external code snippets you reuse (in a comment or the report). Week 5
  course code may be reused and adapted; say so in `model_card.md`.
- If you used Colab or another machine, say so in the report; the saved outputs
  must come from a run you performed.
- Disclose AI-assistant and external-helper use in the “Tools used” section of
  `report.md` (course policy: `docs/assessment-plan.md` §5). Assistants may be
  used as tutors, but submitted code, measurements, and prose must be your own,
  and you must be able to explain every part of your submission.
- Suspected violations are handled under the course academic integrity policy.

## 9. Submission instructions

1. Run the self-check in §10.
2. Create one zip containing the `week05_submission/` folder. Suggested name:
   `week05_<lastname>_<firstname>_classifier.zip` (follow your course platform's
   naming convention if it differs).
3. Include `checkpoint.pt`, `metrics.json`, both PNG figures, `model_card.md`,
   `report.md`, and your code. Do **not** include the MNIST or Fashion-MNIST
   dataset, virtual environments, `.ipynb_checkpoints`, or large caches; the
   zip should be small (a few MB).
4. Verify the zip opens, `metrics.json` parses, and the code runs from the
   documented commands.
5. Submit before **Week 6, Session 1**. Late submissions follow the course policy.

## 10. Self-check before submitting

Tick every box. If you cannot tick a box, fix it before submitting.

- [ ] `week05_submission/` contains `train.py` (or an executed notebook),
      `checkpoint.pt`, `metrics.json`, `confusion_matrix.png`,
      `training_curves.png`, `model_card.md`, and `report.md`.
- [ ] The dataset choice (MNIST or Fashion-MNIST) is stated consistently in the
      model card, metrics, and report.
- [ ] Preprocessing is `ToTensor()` plus `Normalize` with stated constants; the
      same transform is used for training, evaluation, and inference.
- [ ] The training loader shuffles with a seeded generator; the test loader does
      not shuffle; the test split is never used for training or tuning.
- [ ] The model has `Flatten`, at least two hidden `Linear` layers with `ReLU`,
      and 10 output logits with no softmax in `forward`.
- [ ] The parameter count is computed by hand and matches the code.
- [ ] The five steps are in the correct order: `zero_grad` → forward → loss →
      `backward` → `step`; training ran for at least 3 epochs.
- [ ] Evaluation uses `model.eval()` and `torch.no_grad()` on all 10,000 test
      images; accuracy, 10×10 confusion matrix, per-class accuracy, weakest class,
      and most frequent confusion are recorded.
- [ ] `confusion_matrix.png` and `training_curves.png` are readable and titled.
- [ ] `checkpoint.pt` contains `state_dict` (CPU tensors) and metadata; it loads
      with `weights_only=True` into a fresh model; reload logit difference is
      reported; single-image inference uses training preprocessing and records
      true label, prediction, confidence, and top-3.
- [ ] `metrics.json` parses, has no `null` placeholders, and matches the report.
- [ ] `report.md` is 400–600 words (excluding headings, table, code), contains all
      sections, and includes the “Tools used” disclosure.
- [ ] The code runs from documented commands with no hard-coded absolute paths.
- [ ] The work is my own; any reused external code is cited; I have not copied
      another student’s numbers or prose.

**End of assignment.**
