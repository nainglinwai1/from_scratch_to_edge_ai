# Week 5 · Session 2 — Data, training loops, and honest evaluation

| Field | Value |
|---|---|
| **Module** | Week 5 — Deep Learning with PyTorch (From Scratch to Edge AI) |
| **Session** | 2 of 2 |
| **Duration** | 105 minutes (fits a 90–120 minute slot) |
| **Audience** | University students and hobbyists who completed Weeks 1–4 and Session 1 |
| **Prerequisites** | Session 1 (tensors, autograd, `nn.Module`); Week 4 (loss functions, gradient descent); Week 3 (accuracy, confusion matrix, precision/recall concepts) |
| **Materials** | Session 2 slides (26); `demos/week05_demo_2_mnist_training_loop.ipynb`; `demos/week05_support.py`; MNIST via `W05_MNIST_ROOT`, sibling `week5/data`, or download; a laptop or Google Colab |
| **Learning objectives addressed** | LO5, LO6, LO7, LO8 |

> **Week 5 takeaway:** A PyTorch training run is five steps repeated honestly — zero
> gradients, forward, loss, backward, step — then evaluate on data the model never saw.

## Session plan

| Time | Section | Content |
|---|---|---|
| 0:00–0:05 | 1. Welcome, roadmap, and objectives | Session 1 → Session 2 → Week 6; the complete pipeline; session map |
| 0:05–0:13 | 2. Datasets and transforms | Dataset interface, `torchvision.datasets.MNIST`, `ToTensor`, `Normalize`, preprocessing parity |
| 0:13–0:22 | 3. DataLoader and a batch in hand | Batching, shuffling, seeded generators, batch shapes and counts |
| 0:22–0:32 | 4. Loss functions and optimizers | `CrossEntropyLoss` worked example, MSE, SGD and Adam, `zero_grad` |
| 0:32–0:45 | 5. Loops and metrics | Five-step training loop, evaluation loop, accuracy, confusion matrix, honest evaluation |
| 0:45–0:55 | Break | — |
| 0:55–1:10 | 6. MNIST end to end (Demo 2) | Data, model, training history, test accuracy, confusion matrix, error gallery |
| 1:10–1:18 | 7. Checkpoint 3 | Loop order and accuracy from a confusion matrix |
| 1:18–1:30 | 8. Checkpoints and single-image inference | `state_dict`, metadata, `weights_only`, preprocessing, softmax and top-k |
| 1:30–1:38 | 9. Misconceptions and discussion | Six common evaluation and checkpointing errors |
| 1:38–1:41 | 10. Bridge to Week 6 | Why flattening loses spatial structure; parameter growth; convolutions |
| 1:41–1:43 | 11. Summary | Key rules and the reference numbers |
| 1:43–1:45 | 12. Homework and next session | Exercises 2–3, assignment briefing, Week 6 preview |

## 1. Welcome, roadmap, and objectives

In Session 1 you learned the three pieces: tensors, autograd, and `nn.Module`. Today we
connect them to data and to a loop. The result is the complete PyTorch workflow you will
reuse for the rest of the course:

```text
Dataset -> transform -> DataLoader -> model -> loss -> optimizer
        -> training loop (zero_grad, forward, loss, backward, step)
        -> evaluation loop (eval, no_grad, accuracy, confusion matrix)
        -> checkpoint -> single-image inference
```

This session adds **LO5–LO8**: loading data with `Dataset`/`DataLoader` and transforms;
choosing a loss and optimizer and writing the loop in the right order; evaluating
honestly and saving/loading a model; and understanding why a flattened MLP is the wrong
tool for images, which leads to Week 6.

The lab is **Demo 2** (`demos/week05_demo_2_mnist_training_loop.ipynb`); its canonical
record is `demos/artifacts/metrics.json`.

## 2. Datasets and transforms

### 2.1 What a dataset provides

A PyTorch **dataset** is any object that implements two methods:

- `__len__(self)` — how many samples it contains;
- `__getitem__(self, index)` — one sample, usually `(input, label)`.

`torchvision.datasets.MNIST` implements both and handles the download and file parsing.
With `train=True` it returns 60,000 training images; with `train=False`, 10,000 test
images. Each image is 28×28 grayscale, stored as a PIL image before the transform, and
each label is a digit 0–9.

A **transform** is a callable applied to each sample in `__getitem__`. The course
pipeline is:

```python
from torchvision import transforms

transform = transforms.Compose([
    transforms.ToTensor(),
    transforms.Normalize((0.1307,), (0.3081,)),
])
```

`transforms.Compose` chains transforms in order. The two steps do different jobs:

1. **`ToTensor()`** converts a PIL image to a `torch.float32` tensor, divides pixel
   values by 255 so they lie in `[0, 1]`, and moves the channel dimension first:
   `(H, W)` → `(1, H, W)`. One MNIST sample therefore has shape `(1, 28, 28)`.
2. **`Normalize((0.1307,), (0.3081,))`** subtracts the mean `0.1307` and divides by the
   standard deviation `0.3081` for every pixel. These are the mean and standard
   deviation of the MNIST training pixels, rounded to four decimals.

After both steps, a pixel value `p` in `[0, 255]` becomes
`(p/255 − 0.1307) / 0.3081`. For three representative values:

```text
p = 0    -> (0.0000 − 0.1307) / 0.3081 = −0.4242
p = 128  -> (0.5020 − 0.1307) / 0.3081 =  1.2050
p = 255  -> (1.0000 − 0.1307) / 0.3081 =  2.8215
```

Demo 2 confirms the range `[−0.4242, 2.8215]`. Normalization centers and scales inputs
for stable gradient descent. Consistency matters more than the constants: training,
evaluation, and deployment must use the same transform, or the model sees a shifted
distribution.

## 3. DataLoader and a batch in hand

A **`DataLoader`** wraps a dataset and yields **batches**. It handles shuffling,
collation (stacking samples into tensors), and optional multiprocessing:

```python
from torch.utils.data import DataLoader

generator = torch.Generator()
generator.manual_seed(42)
train_loader = DataLoader(train_ds, batch_size=64, shuffle=True, generator=generator)
test_loader = DataLoader(test_ds, batch_size=64, shuffle=False)
```

Batch size 64 means 64 images of shape `(1, 28, 28)` stack into one tensor of shape
`(64, 1, 28, 28)`, and 64 labels stack into `(64,)` with dtype `torch.int64`. That
integer dtype is required by `CrossEntropyLoss`.

With 60,000 training images and batch size 64, the loader yields
`ceil(60,000 / 64) = 938` batches; the last batch holds 32 images. The 10,000-image test
set yields `ceil(10,000 / 64) = 157` batches; its last batch holds 16. With
`drop_last=False` (the default), no image is discarded; the loops must use each batch's
actual size (for example, `labels.size(0)`), not assume 64.

**Shuffling.** Shuffle training data each epoch so class order does not repeat. Without
a generator, `DataLoader` uses the global PyTorch generator, and creating an iterator
also consumes global randomness. Our helper gives both loaders private generators
seeded with 42, keeping order reproducible even when other random operations run
earlier.

**Inspection.** In Demo 2 the first test batch prints:

```text
images: (64, 1, 28, 28) float32
labels: (64,) int64
first 10 labels: [7, 2, 1, 0, 4, 1, 4, 9, 5, 9]
```

Visualizing a few samples (unnormalizing only for display) confirms the images and
labels line up. This two-minute check catches most dataset bugs before training starts.

## 4. Loss functions and optimizers

### 4.1 `CrossEntropyLoss` for classification

For multi-class classification, PyTorch's standard loss is
`nn.CrossEntropyLoss()`. It takes two arguments:

- **logits** of shape `(N, C)` — raw, unnormalized scores, one row per sample;
- **labels** of shape `(N,)`, dtype `torch.int64`, with values in `0 … C−1`.

The loss for one sample with logits `z` and true class `y` is

```text
loss = −log( softmax(z)[y] ),   where softmax(z)_i = exp(z_i) / Σ_j exp(z_j).
```

In other words, softmax turns the scores into probabilities, and the loss is the
negative log-probability assigned to the correct class. PyTorch fuses the two operations
for numerical stability. **Do not apply softmax in your model's `forward`** when using
this loss; hand it raw logits.

Worked example: logits `[2.0, 1.0, 0.1]`. Softmax gives

```text
exp:      [7.3891, 2.7183, 1.1052]   sum = 11.2125
softmax:  [0.6590, 0.2424, 0.0986]
```

- If the true class is 0: `loss = −ln(0.6590) = 0.4170`.
- If the true class is 1: `loss = −ln(0.2424) = 1.4170`.
- If the true class is 2: `loss = −ln(0.0986) = 2.3170`.

`nn.CrossEntropyLoss()(torch.tensor([[2.0, 1.0, 0.1]]), torch.tensor([0]))` returns
`0.4170`, matching the hand calculation.

For regression (predicting a number), use `nn.MSELoss()`, the mean squared error. In the
Session 1 linear-regression example, predictions `[1, 2, 3]` against targets
`[3, 4, 5]` gave `L = 4.0`. Choose the loss to match the task: cross-entropy for mutually
exclusive classes, MSE for continuous targets, binary cross-entropy with logits for
two-class problems.

### 4.2 Optimizers

An **optimizer** holds references to the model's parameters and updates them using their
gradients. The simplest rule is stochastic gradient descent (SGD):

```text
w <- w − learning_rate × grad
```

For the linear-regression example with `dL/dw = −8.0` and learning rate `0.1`, SGD gives
`w = 1.0 − 0.1 × (−8.0) = 1.8`, as computed in Session 1. Adam is the default choice in
this course: it keeps a running average of gradients and of squared gradients per
parameter, adapting step sizes; it usually converges faster on small networks. We use `torch.optim.Adam(model.parameters(), lr=0.001)`.

An optimizer is created **after** the model and receives `model.parameters()`:

```python
criterion = nn.CrossEntropyLoss()
optimizer = torch.optim.Adam(model.parameters(), lr=0.001)
```

Every optimizer exposes two key methods: `step()`, which applies the update, and
`zero_grad()`, which clears `.grad` for all managed parameters. One optimizer can manage
several parameter groups, recorded in `optimizer.param_groups`; ours has one.

## 5. Training loop, evaluation loop, and honest metrics

### 5.1 The five-step training loop

For each batch, perform these five steps **in this order**:

```python
optimizer.zero_grad()                    # 1. clear gradients from the last batch
logits = model(images)                   # 2. forward pass
loss = criterion(logits, labels)         # 3. compute the loss
loss.backward()                          # 4. backpropagate, filling .grad
optimizer.step()                         # 5. update the weights
```

Why the order matters:

- `zero_grad()` must come **before** `backward()`. Gradients accumulate, so stale
  gradients from the previous batch would otherwise be added to the new ones.
- `backward()` must come **before** `step()`, because `step()` reads the gradients.
- `zero_grad()` must not be moved between `backward()` and `step()`: it would erase the
  gradients before the update, and the weights would stop changing.

An **epoch** is one complete pass over the training set; the outer loop repeats the
batch loop. To report a
meaningful epoch loss, weight each batch's loss by its size:

```text
epoch_loss = Σ (batch_loss × batch_size) / N
```

Otherwise a small final batch would be overweighted. Training accuracy is computed the
same way, by comparing `logits.argmax(dim=1)` with the labels.

### 5.2 The evaluation loop

Evaluation differs from training in three ways:

```python
model.eval()                       # layers use inference behavior
with torch.no_grad():              # no graph, less memory, faster
    for images, labels in test_loader:
        images, labels = images.to(device), labels.to(device)
        logits = model(images)
        loss = criterion(logits, labels)
        # accumulate loss, argmax predictions, correct counts
```

1. **`model.eval()`** switches layers such as dropout and batch normalization to
   inference behavior. `MNISTMLP` has neither, but Week 6 models may.
2. **`torch.no_grad()`** disables graph recording, so evaluation does not allocate
   memory for backpropagation.
3. **No weight updates** and **no shuffling** are needed; the loader for evaluation
   uses `shuffle=False`.

Call `model.train()` to resume training. `eval()` does not affect gradients and
`no_grad()` does not affect layers; you need both.

Accuracy is the fraction of correct predictions: `correct / total`. For the reference
run, `9,707 / 10,000 = 0.9707`, reported as **97.07%**.

### 5.3 The confusion matrix and per-class accuracy

Overall accuracy compresses every error into one number. The **confusion matrix** keeps
the detail: entry `(i, j)` counts samples whose true label is `i` and whose prediction is
`j`. Rows are true classes; columns are predicted classes. In MNIST the matrix is 10×10; its
diagonal holds correct predictions and off-diagonal entries are mistakes.

From the matrix you can read:

- **Overall accuracy** = `trace(cm) / sum(cm)` = sum of the diagonal divided by all
  samples.
- **Per-class accuracy** = `cm[i, i] / sum(cm[i, :])` — the diagonal entry divided by the
  number of samples whose true class is `i`.
- **Error analysis** — the largest off-diagonal entries tell you which classes the model
  confuses. For MNIST, 8→3 and 9→4 are common because the shapes are similar.

Worked example (3 classes, 30 samples):

```text
            predicted
             0   1   2
true 0       8   1   1
true 1       0   9   1
true 2       1   2   7
```

- Correct: `8 + 9 + 7 = 24`; accuracy `24 / 30 = 0.80 = 80.00%`.
- Per-class: class 0 `8/10 = 80%`, class 1 `9/10 = 90%`, class 2 `7/10 = 70%`.
- Weakest class: class 2 at 70%. Largest confusion: true 2 → predicted 1, 2 samples.

### 5.4 What "honest" means

- **Never train on the test set and never tune on it.** The test set estimates
  performance on unseen data; using it to choose epochs, learning rates, or
  architectures makes your reported accuracy optimistic.
- **Hold out a validation set** from training for model selection. Here the recipe is
  fixed in advance (3 epochs, Adam, lr = 0.001, batch 64), so we evaluate the test set
  once after training; use a validation split for any experiments in the assignment.
- **Report the split, seed, preprocessing, and hyperparameters** with the number.
- **Report more than accuracy when errors matter.** Per-class accuracy and the confusion
  matrix show whether a single weak class is hiding behind a strong average.

## 6. MNIST end to end: Demo 2

Demo 2 follows the pipeline on the full dataset:

| Step | Setting |
|---|---|
| Dataset | MNIST, 60,000 train / 10,000 test, 28×28 grayscale |
| Preprocessing | `ToTensor()`, `Normalize((0.1307,), (0.3081,))` |
| Loaders | batch 64, training shuffled with a seeded generator; 938 train / 157 test batches |
| Model | `MNISTMLP`: Flatten → Linear(784, 128) → ReLU → Linear(128, 64) → ReLU → Linear(64, 10) |
| Parameters | 109,386 |
| Loss | `CrossEntropyLoss` |
| Optimizer | Adam, lr = 0.001 |
| Epochs | 3 |
| Seed | 42 |

Training history from the reference run:

| Epoch | Train loss | Train accuracy |
|---:|---:|---:|
| 1 | 0.2692 | 92.06% |
| 2 | 0.1112 | 96.62% |
| 3 | 0.0802 | 97.56% |

After the third epoch, a single pass over the 10,000-image test set gives test loss
**0.0933** and test accuracy **97.07%** (9,707/10,000), with 293 errors. A CPU run with
the same recipe and seed reaches 97.08% (9,708/10,000); the tiny difference comes from
floating-point ordering, not from a different model.

Per-class accuracy on the reference run ranged from **94.66%** (digit 8) and **95.04%**
(digit 9) up to **99.12%** (digit 1). The confusion matrix diagonal (digits 0–9) is:

```text
962, 1125, 992, 984, 960, 868, 933, 1002, 922, 959
```

The largest off-diagonal cells are `8 → 3` (20 images), `9 → 4` (20 images), and
`9 → 7` (15 images). The full matrix is in `demos/artifacts/metrics.json` and
`confusion_matrix.png`.

Single-image inference on test index 0 gives true digit **7**, predicted **7**, with
confidence **99.99%**; the top-3 probabilities are 99.99% for 7, 0.01% for 3, and 0.00%
for 1. The checkpoint `demos/artifacts/mnist_mlp.pt` is **441,005 bytes** (0.441 MB): raw
FP32 weights account for `109,386 × 4 = 437,544` bytes; metadata and layout add 3,461.

## 7. Checkpoint 3 — Check your understanding

**Check your understanding 1 (loop order).** A classmate writes the inner training loop
as: forward → loss → `optimizer.step()` → `loss.backward()` → `optimizer.zero_grad()`.
List the mistakes and write the correct order. What happens to the weights if
`optimizer.zero_grad()` is placed after `loss.backward()` and before `optimizer.step()`?

<details>
<summary>Show answer</summary>

The correct order is `optimizer.zero_grad()` → forward → loss → `loss.backward()` →
`optimizer.step()`. In the snippet, `step()` runs before `backward()` and has no
current gradients, so the weights never update; `zero_grad()` at the end clears the
gradients `backward()` produced, so later steps also see none. Clearing at the end is
not itself the fault — the fault is `step()` before `backward()`. If `zero_grad()` runs
between `backward()` and `step()`, the freshly computed gradients are erased before the
update; the weights do not change.

</details>

**Check your understanding 2 (confusion matrix).** Using the 3-class matrix in §5.3,
compute overall accuracy and per-class accuracy, and name the weakest class and largest
confusion.

<details>
<summary>Show answer</summary>

Correct = `8 + 9 + 7 = 24` of 30 → **80.00%**. Per-class: class 0 = 8/10 = 80.00%;
class 1 = 9/10 = 90.00%; class 2 = 7/10 = 70.00%. The weakest class is **class 2**; the
largest confusion is **true 2 → predicted 1** (2 samples).

</details>

**Check your understanding 3 (shapes).** A batch of 64 MNIST images enters `MNISTMLP`.
Give the shape after flatten, after `fc1`, after `fc2`, and the final logits shape. What
shape and dtype must the labels have for `CrossEntropyLoss`?

<details>
<summary>Show answer</summary>

Input `(64, 1, 28, 28)` → flatten `(64, 784)` → `fc1` `(64, 128)` → ReLU `(64, 128)` →
`fc2` `(64, 64)` → ReLU `(64, 64)` → `fc3` logits `(64, 10)`. Labels must have shape
`(64,)` and dtype `torch.int64`, with values 0–9.

</details>

**Check your understanding 4 (loss).** For logits `[2.0, 1.0, 0.1]` and true class 1,
what is the cross-entropy loss? Show the softmax and the negative log.

<details>
<summary>Show answer</summary>

Softmax of `[2.0, 1.0, 0.1]` is `[0.6590, 0.2424, 0.0986]`. For true class 1 the loss is
`−ln(0.2424) = 1.4170`. PyTorch's `CrossEntropyLoss` returns `1.4170`.

</details>

**Check your understanding 5 (checkpoint).** Why does `torch.load(..., weights_only=True)`
need the model class definition before `load_state_dict`? What should you save in
addition to `state_dict` to resume training exactly?

<details>
<summary>Show answer</summary>

`state_dict` maps layer names to tensors; it carries neither the class nor `forward`, so
construct the same architecture first. To resume training, also save
`optimizer.state_dict()`, the epoch, and train/eval mode; for inference, store test
accuracy, preprocessing, and seed as metadata.

</details>

## 8. Checkpoints and single-image inference

### 8.1 Saving and loading

The recommended way to persist a model is to save its **`state_dict`**, not the Python
object:

```python
checkpoint = {
    "arch": "MNISTMLP",
    "state_dict": {k: v.detach().cpu() for k, v in model.state_dict().items()},
    "test_accuracy": test_accuracy,
    "epoch": 3,
    "seed": 42,
}
torch.save(checkpoint, "mnist_mlp.pt")

model = MNISTMLP()
loaded = torch.load("mnist_mlp.pt", map_location="cpu", weights_only=True)
model.load_state_dict(loaded["state_dict"])
model.eval()
```

Points to note:

- **Structure is separate.** The checkpoint keys tensors by name (`fc1.weight`, …);
  instantiate the matching class first. `strict=True` reports missing or unexpected keys.
- **Save CPU tensors** so the file loads anywhere; `map_location="cpu"` remaps tensors
  on load.
- **`weights_only=True`** restricts loading to tensors and basic Python types, preventing
  arbitrary code execution from untrusted files; our checkpoints use only those types.
- **Optimizer state for resuming.** To resume training, include `optimizer.state_dict()`
  and the epoch. Our inference checkpoint omits optimizer state, which is why it is
  441,005 bytes rather than several times larger.
- **Verify after loading.** Run the same small batch through both models and compare
  logits. In Demo 2 the maximum absolute difference is exactly **0.0** and predictions
  agree.

### 8.2 Single-image inference

A single image from the dataset has shape `(1, 28, 28)`; the model expects
`(N, 1, 28, 28)`, so add a batch axis and move it to the device. Apply the training
preprocessing, run under `eval()` and `no_grad()`, convert logits to probabilities, and
read the top class:

```python
image, true_label = test_ds[0]                 # (1, 28, 28), already transformed
batch = image.unsqueeze(0).to(device)          # (1, 1, 28, 28)
model.eval()
with torch.no_grad():
    logits = model(batch)                      # (1, 10)
    probs = torch.softmax(logits, dim=1)[0]    # 10 probabilities summing to 1
confidence, predicted = torch.max(probs, dim=0)
```

For test index 0: true label 7, predicted 7, confidence 99.99%. The top-3 probabilities
are 7 (99.99%), 3 (0.01%), and 1 (0.00%). `torch.topk(probs, k=3)` returns the largest
probabilities and indices, useful when a wrong answer has a close runner-up. Common
bugs: missing `unsqueeze(0)`, wrong normalization, or forgetting `.eval()` with dropout.

## 9. Common misconceptions

1. **"`CrossEntropyLoss` expects probabilities, so the model should end with softmax."**
   It expects raw logits and applies log-softmax internally; softmax first
   double-normalizes and weakens gradients. Apply it only at inference.
2. **"Check test accuracy every epoch and keep the best one."** That tunes on the test
   set and makes the reported score optimistic. Use a validation split from the training
   data for model selection and evaluate the test set once.
3. **"`optimizer.zero_grad()` can go anywhere before `step()`, or is unnecessary because
   the optimizer resets gradients."** PyTorch accumulates gradients and the optimizer
   never clears them. `zero_grad()` must run before `backward()`; between `backward()`
   and `step()` it erases the update.
4. **"`model.eval()` is enough for evaluation; `no_grad()` is optional."** `eval()`
   changes layer behavior (dropout, batch norm) only; it does not stop graph
   construction. Without `no_grad()`, evaluation builds a graph, using more memory and
   time. Use both.
5. **"Setting `torch.manual_seed(42)` makes the training data order reproducible no
   matter how the loader is built."** `DataLoader` shuffling uses its own generator or
   the global one, and iterator creation consumes randomness. For reproducible order,
   pass a seeded generator to the training loader (as our helper does).
6. **"`torch.save(model)` is the best checkpoint because it saves everything."** Pickling
   records a class and module path, can break when code moves, and is unsafe with
   `weights_only=True`. Save `state_dict` plus metadata and reconstruct the class; it is
   portable and inspectable.

## 10. Bridge to Week 6: why convolutions?

`MNISTMLP` flattens each 28×28 image into a vector of 784 numbers. Flattening destroys
the **spatial layout**: pixel (0, 0) and pixel (0, 1) are adjacent in the image but
become elements 0 and 1 of a vector; a one-pixel shift of the same digit produces a
completely different input vector. The network must learn each digit separately at every
possible position.

The first layer also dominates the parameter budget: `fc1` alone has `100,480` of the
`109,386` parameters — `100,480 / 109,386 = 91.86%` (100,352 weights plus 128 biases) —
because every one of the 784 inputs connects to all 128 hidden units. Scale that to a modest color image: a
`224 × 224 × 3` image flattens to `150,528` values, and a single `Linear(150,528, 128)`
layer would have `150,528 × 128 + 128 = 19,267,712` parameters — 77.07 MB in FP32
before any other layer. For images, dense connections are both wasteful and blind to
locality.

**Convolutional neural networks (CNNs)**, the subject of Week 6, fix both problems:

- **Local receptive fields** — each filter looks at a small patch (for example 3×3), so
  it learns edges and shapes locally rather than connecting every pixel to every unit.
- **Weight sharing** — the same filter slides across the whole image, so a feature
  learned at one position is recognized at every position and uses far fewer
  parameters.
- **Spatial feature maps** — the output keeps height and width, so the next layer can
  reason about neighboring locations instead of a flat vector.

A small CNN on CIFAR-10 in Week 6 has about 666,538 parameters and learns local features
directly; you will measure its accuracy yourself. The training loop you write today does
not change: only the model class and the input shape change. That is the payoff of this week's
loop and evaluation skills.

## 11. Summary, homework, and preview

**Summary.** You can build a preprocessing pipeline, load batches with a seeded
`DataLoader`, write the five-step loop in order, evaluate with `model.eval()` and
`torch.no_grad()` using accuracy, a confusion matrix, and per-class accuracy, and
save/reload a `state_dict` checkpoint for single-image inference. The reference
`MNISTMLP` (109,386 parameters) reaches **97.07%** (9,707/10,000) after 3 epochs.

**Homework.**

- **Exercise 2 — Build an `nn.Module` and trace a forward pass (about 20–25 minutes).**
  Complete `exercises/exercise_2_nn_module.ipynb`: define `DigitNet` (`101,770`
  parameters), implement `count_parameters`, trace shapes with the provided hooks, build
  the equivalent `nn.Sequential`, and transfer weights. No dataset needed.
- **Exercise 3 — Complete a training pipeline (about 35–45 minutes).** Complete
  `exercises/exercise_3_training_pipeline.ipynb`: transforms and loaders, the five-step
  training loop, evaluation, confusion matrix, checkpoint save/load, single-image
  inference, and the LO8 reflection on why flattening loses spatial structure. The
  reference run reaches 97.07% (9,707/10,000); run the self-check cell.
- **Assignment 1 (20 points, due before Week 6, Session 1).** Build your own PyTorch
  image classifier with a complete training loop on MNIST or Fashion-MNIST; see
  `assignment/assignment.md` and `assignment/rubric.md`. Include the required "Tools
  used" disclosure in your report.
- **Read.** In `references.md`, read the annotations for the PyTorch data, optimization,
  and save/load tutorials, `torch.nn.CrossEntropyLoss`, `torch.optim`, and the MNIST
  dataset page.

**Preview of Week 6.** Week 6 replaces the flattened MLP with convolutional layers:
channels, convolution, stride, padding, pooling, output-size arithmetic, and a CIFAR-10
CNN with a confusion matrix, error analysis, and feature maps. Today's loops carry over
unchanged.

> **Week 5 takeaway:** A PyTorch training run is five steps repeated honestly — zero
> gradients, forward, loss, backward, step — then evaluate on data the model never saw.
