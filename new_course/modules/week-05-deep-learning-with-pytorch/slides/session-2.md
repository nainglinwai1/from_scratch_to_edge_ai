---
marp: true
theme: week08
paginate: true
size: 16:9
footer: From Scratch to Edge AI · Week 5 · Session 2
---

<!-- _class: lead -->

# Data, training loops, and honest evaluation

## Week 5 · Session 2 — Deep Learning with PyTorch

105 minutes · Laptop or Colab · MNIST (downloads or reuses `week5/data`)

> **Week 5 takeaway:** A PyTorch training run is five steps repeated honestly — zero gradients, forward, loss, backward, step — then evaluate on data the model never saw.

<!--
Speaker notes (0:00–0:01:30). Welcome back. Session 1 gave us tensors, autograd, and nn.Module; today we connect them to data and a loop. Read the takeaway sentence once now; we repeat it at the end. Tell students Demo 2 trains the 109,386-parameter MNISTMLP in about 14 seconds on the reference GPU or 21 seconds on the reference CPU (longer on slower laptops), using MNIST from W05_MNIST_ROOT, a sibling week5/data folder, or a download.
-->

---

## Where we are: from building blocks to a full run

| Stage | Session 1 gave you | Session 2 adds |
|---|---|---|
| Input data | — | `Dataset`, `DataLoader`, transforms |
| Model | `nn.Module`, `nn.Linear`, `nn.Flatten` | The `MNISTMLP` architecture and its 109,386 parameters |
| Learning | `autograd`, `zero_grad` | `CrossEntropyLoss`, Adam, the five-step loop |
| Checking | — | `eval()`, `no_grad()`, accuracy, confusion matrix |
| Delivery | — | `state_dict` checkpoint, load, single-image inference |

- Week 6 will replace the flattened MLP with convolutional layers; the loops stay the same.

<!--
Speaker notes (0:01:30–0:03:00). This table is the map of the session: each row is something Session 1 started and Session 2 completes. Point out that Week 6 changes only the model and input shape; the data loaders, loss, optimizer, training loop, and evaluation code carry over unchanged. That is why the loop is worth learning carefully now.
-->

---

## Session 2 at a glance

**By the end of this session you can:**

- **LO5** — Load image data with `torchvision` datasets, transforms, and `DataLoader`.
- **LO6** — Choose `CrossEntropyLoss` and Adam and implement the five-step training loop in order.
- **LO7** — Evaluate honestly with `eval()`, `no_grad()`, accuracy, confusion matrix, per-class accuracy; save/load checkpoints and classify one image.
- **LO8** — Explain why flattening loses spatial information and why that motivates convolutions.

**Agenda:** Welcome (5 min) → Data (17) → Loss & optimizer (10) → Loops & metrics (13) → Break (10) → MNIST (15) → Checkpoint 3 (8) → Checkpoints & inference (12) → Misconceptions (8) → Bridge & wrap-up (7) — total 105 minutes

<!--
Speaker notes (0:03:00–0:05:00). Walk the four outcomes quickly. Mention the break at 0:45 and Checkpoint 3 at 1:10. Demo 2 is the lab; we will run its sections alongside the explanations. Emphasise "honest evaluation": the test set is touched once, after training, and never used to choose hyperparameters.
-->

---

## The complete training pipeline

```text
Dataset + transform  ->  DataLoader (batches)
  -> model -> logits -> loss -> backward -> optimizer.step()
  -> evaluate on held-out test -> accuracy + confusion matrix
  -> save state_dict -> load -> single-image inference
```

- Each stage has **one job**; a bug is easier to find when you check stages in order.
- Data and model must agree on preprocessing, shapes, dtype, and device.
- Evaluation is a separate loop: `model.eval()`, `torch.no_grad()`, no weight updates.
- The test set is the **final exam**, not a tuning knob.

<!--
Speaker notes (0:05:00–0:08:30). Trace the pipeline left to right. The dataset returns one transformed sample; the data loader stacks samples into batches; the model turns a batch into logits; the loss compares logits with labels; backward fills gradients; step updates weights. After the epochs, one evaluation pass computes accuracy and a confusion matrix. Then we save the weights and load them for inference. Tell students Demo 2 follows this exact order and prints each stage.
-->

---

## Datasets and transforms

```python
from torchvision import datasets, transforms

transform = transforms.Compose([
    transforms.ToTensor(),
    transforms.Normalize((0.1307,), (0.3081,)),
])
train_ds = datasets.MNIST(root=root, train=True, download=False, transform=transform)
```

- A dataset implements `__len__` and `__getitem__(index)` → `(image, label)`.
- MNIST: **60,000** train and **10,000** test images, 28×28 grayscale, 10 classes.
- `ToTensor()`: `[0, 255]` → `[0, 1]`, shape `(1, 28, 28)`.
- `Normalize`: `(p/255 − 0.1307) / 0.3081` → `0 → −0.4242`, `128 → 1.2050`, `255 → 2.8215`.

<!--
Speaker notes (0:08:30–0:13:00). Run Demo 2 cells 2–3. Explain each transform separately: ToTensor changes range and channel order; Normalize standardizes using the training mean and std. Work one pixel: 128/255 = 0.5020; subtract 0.1307 gives 0.3713; divide by 0.3081 gives 1.2050. Stress preprocessing consistency: training and deployment must apply the exact same pipeline, or the model sees shifted inputs. Mention that the mean and std come from the training split, not the test split.
-->

---

## DataLoader: batches and shuffling

```python
generator = torch.Generator()
generator.manual_seed(42)
train_loader = DataLoader(train_ds, batch_size=64,
                          shuffle=True, generator=generator)
test_loader = DataLoader(test_ds, batch_size=64, shuffle=False)
```

- 60,000 / 64 → **938** training batches; last batch has **32** images.
- 10,000 / 64 → **157** test batches; last batch has **16** images.
- One batch: images `(64, 1, 28, 28)` float32; labels `(64,)` int64.
- Shuffle training data each epoch; never shuffle the test set.
- Pass a seeded generator: iterator creation consumes randomness, so global seeds alone are fragile.

<!--
Speaker notes (0:13:00–0:17:00). Run Demo 2 cell 4. Show the batch counts: 60,000 / 64 = 937.5, so 938 batches with a final 32; 10,000 / 64 = 156.25, so 157 batches with a final 16. Explain why the loop must use each batch's actual size rather than assuming 64. For reproducibility, the helper passes a private seeded generator to the training loader; creating a loader iterator even with shuffle=False can consume global randomness, which is why both loaders get their own generator.
-->

---

## A batch in hand

- First test batch: `(64, 1, 28, 28)` float32, labels `(64,)` int64.
- First 10 labels: `[7, 2, 1, 0, 4, 1, 4, 9, 5, 9]`.
- Always inspect shapes, dtype, and a few samples before training.

![Sixteen MNIST test digits arranged in two rows of eight, labeled with their digits 7, 2, 1, 0, 4, 1, 4, 9, 5, 9, 0, 6, 9, 0, 1, 5](../demos/artifacts/sample_digits.png)

<!--
Speaker notes (0:17:00–0:22:00). Run Demo 2 cells 4–5. Ask what the label dtype must be for CrossEntropyLoss (int64, not float). Point at the sample grid: images are unnormalized only for display; the tensor itself is normalized. Emphasise the habit of checking shapes and dtypes before training, because most data bugs show up immediately in a batch inspection.
-->

---

## Cross-entropy loss

- `nn.CrossEntropyLoss()` takes **logits** `(N, C)` and integer labels `(N,)`.
- It fuses `log_softmax` with negative log-likelihood; do **not** apply softmax first.
- For logits `[2.0, 1.0, 0.1]`: softmax = `[0.6590, 0.2424, 0.0986]`.
- True class 0 → `−ln(0.6590) = 0.4170`; class 1 → `1.4170`; class 2 → `2.3170`.
- Regression: `nn.MSELoss()`; the Session 1 example gave `L = 4.0`.
- Match the loss to the task: cross-entropy for exclusive classes, MSE for numbers.

<!--
Speaker notes (0:22:00–0:27:00). Work the softmax arithmetic: exp(2)=7.389, exp(1)=2.718, exp(0.1)=1.105; sum 11.213; divide each to get 0.6590, 0.2424, 0.0986. The negative log of the true class is 0.4170 for class 0, 1.4170 for class 1, and 2.3170 for class 2. Show that PyTorch returns the same value. Ask what goes wrong if forward already applied softmax: the loss treats probabilities as logits and normalizes again, weakening gradients and usually increasing loss.
-->

---

## Optimizers

- **SGD:** `w <- w − lr × grad`. Session 1 example: `1.0 − 0.1 × (−8.0) = 1.8`.
- **Adam:** per-parameter adaptive steps; our default at `lr = 0.001`.
- Created after the model: `torch.optim.Adam(model.parameters(), lr=0.001)`.
- `optimizer.zero_grad()` clears `.grad`; `optimizer.step()` applies the update.
- `optimizer.param_groups` holds the learning rate and parameter references.

```python
criterion = nn.CrossEntropyLoss()
optimizer = torch.optim.Adam(model.parameters(), lr=0.001)
```

<!--
Speaker notes (0:27:00–0:32:00). Run Demo 2 cell 7. Review SGD from Week 4 and the Session 1 calculation: w = 1.0 - 0.1*(-8.0) = 1.8. Explain Adam intuitively as SGD with per-parameter momentum and scaling; the learning rate 0.001 is a common starting point. Point out that the optimizer stores references to the parameters, so it must be created from model.parameters() after the model exists. zero_grad and step are the two methods the loop uses.
-->

---

## The five-step training loop

```python
for images, labels in train_loader:
    images, labels = images.to(device), labels.to(device)
    optimizer.zero_grad()                  # 1. clear old gradients
    logits = model(images)                 # 2. forward pass
    loss = criterion(logits, labels)       # 3. compute loss
    loss.backward()                        # 4. backpropagate
    optimizer.step()                       # 5. update weights
```

- The **order** matters: `zero_grad` before `backward`; `backward` before `step`.
- Gradients accumulate; skip `zero_grad` and each update uses a growing sum.
- Weight each batch loss by its size: `epoch_loss = Σ(loss × batch_size) / N`.
- `model.train()` at the start of each epoch; the outer loop repeats over epochs.

<!--
Speaker notes (0:32:00–0:36:30). Run Demo 2 cell 8 or show its printed epochs. Recite the five steps. Ask what happens if zero_grad is omitted: gradients accumulate and updates become wrong. Ask what happens if zero_grad runs between backward and step: gradients are erased and weights stop changing. Point out that the final batch has 32 images, so weighting the loss by batch size matters for an accurate epoch average.
-->

---

## The evaluation loop

```python
model.eval()                               # inference behavior
with torch.no_grad():                      # no graph: memory + speed
    for images, labels in test_loader:
        images, labels = images.to(device), labels.to(device)
        logits = model(images)
        loss = criterion(logits, labels)
        # accumulate loss, argmax predictions, correct count
```

- **No** weight updates and **no** shuffling; evaluate on the full held-out split.
- `eval()` changes layer behavior; `no_grad()` disables graph recording. Use **both**.
- Accuracy = `correct / total`; the reference run gives `9,707 / 10,000 = 97.07%`.
- Return to `model.train()` if you continue training afterwards.

<!--
Speaker notes (0:36:30–0:41:00). Run Demo 2 cell 9. Emphasise three differences from training: eval mode, no_grad, and no optimizer step. Note that dropping the last batch is not desired; evaluate all 10,000 images. Explain what goes wrong if you only call model.eval(): layers behave correctly but the graph is still built, wasting memory and time. If you only use no_grad(), dropout and batch norm would still behave in training mode once the model has them.
-->

---

## Metrics and honest evaluation

- **Accuracy** hides *which* errors happen; the **confusion matrix** counts every (true, predicted) pair.
- Rows are true classes; columns are predicted classes; the diagonal is correct.
- Accuracy = `trace(cm) / sum(cm)`; per-class accuracy = `cm[i, i] / sum(cm[i, :])`.

| true \ pred | 0 | 1 | 2 |
|---|---:|---:|---:|
| **0** | 8 | 1 | 1 |
| **1** | 0 | 9 | 1 |
| **2** | 1 | 2 | 7 |

- Example: `24 / 30 = 80.00%`; weakest class 2 at `7/10 = 70%`; largest confusion `2 → 1`.
- **Honest:** test set is held out; use a validation split for tuning; report split, seed, preprocessing.

<!--
Speaker notes (0:41:00–0:45:00). Walk the 3x3 matrix: diagonal 8+9+7 = 24 of 30 → 80.00%; per-class 80%, 90%, 70%; weakest class 2; largest error true 2 → predicted 1 with 2 images. Emphasise that a model can have 80% accuracy while one class is at 70%. Explain the three honesty rules: never train or tune on the test set, use a validation split from the training data for choices, and report the split, seed, and preprocessing with every number. Break next.
-->

---

## MNIST: the dataset and preprocessing

- **60,000** training images, **10,000** held-out test images; 28×28 grayscale.
- Transform: `ToTensor()` then `Normalize((0.1307,), (0.3081,))`.
- Batch size 64: **938** train batches, **157** test batches.
- Data source: `W05_MNIST_ROOT` → sibling `week5/data` → `demos/data/` download.
- Pixel range after normalization: `[−0.4242, 2.8215]`.
- The test split is used **once**, after training; no test images enter the loaders.

<!--
Speaker notes (0:55:00–0:58:00). Re-orient after the break. Run Demo 2 cells 2–5 if not already shown or point back to their outputs. Mention the data-source order so students know their local data is reused without copying: W05_MNIST_ROOT, then a sibling week5/data folder, then a download to demos/data. Reiterate: the test split is loaded only for final evaluation, and the training loader shuffles with a private seeded generator.
-->

---

## The `MNISTMLP` model

```python
class MNISTMLP(nn.Module):
    def __init__(self):
        super().__init__()
        self.flatten = nn.Flatten()
        self.fc1 = nn.Linear(28 * 28, 128)
        self.relu = nn.ReLU()
        self.fc2 = nn.Linear(128, 64)
        self.fc3 = nn.Linear(64, 10)

    def forward(self, x):
        x = self.flatten(x)
        x = self.relu(self.fc1(x))
        x = self.relu(self.fc2(x))
        return self.fc3(x)
```

- Output: `(N, 10)` logits, one per digit. **109,386** parameters.
- `fc1` 100,480 · `fc2` 8,256 · `fc3` 650.

<!--
Speaker notes (0:58:00–1:01:00). Run Demo 2 cell 6. Walk the forward pass: flatten to 784, fc1 to 128 with ReLU, fc2 to 64 with ReLU, fc3 to 10 logits. Verify parameter counts: 784*128+128 = 100,480; 128*64+64 = 8,256; 64*10+10 = 650; total 109,386. Remind students there is no softmax in forward because CrossEntropyLoss expects logits.
-->

---

## Training setup

| Setting | Value |
|---|---|
| Loss | `nn.CrossEntropyLoss()` |
| Optimizer | `torch.optim.Adam`, learning rate **0.001** |
| Batch size | 64 |
| Epochs | 3 |
| Seed | 42 |
| Training data | 60,000 images, shuffled |
| Evaluation | 10,000 test images, once after training |
| Device | CUDA when available; CPU works |

- The recipe is fixed **before** looking at the test set; the test set is not a tuning set.
- Reference runtime: about 14 s on the reference GPU, 21 s on the reference CPU (slower laptops take longer).

<!--
Speaker notes (1:01:00–1:03:00). Run Demo 2 cells 6–8. Emphasise that all hyperparameters are chosen before the test evaluation: 3 epochs, batch 64, Adam lr 0.001. This is only a small MLP, so training takes about 14 s on the reference GPU and 21 s on the reference CPU; we are not optimizing for accuracy here. The fixed recipe is what makes the test accuracy an honest estimate.
-->

---

## Verified results: training history

![Training loss falls across three epochs while training accuracy rises; exact epoch values appear in the bullets below and in the chart.](../demos/artifacts/training_curves.png)

- Epochs 1–3: train loss **0.2692 → 0.1112 → 0.0802**; train accuracy **92.06% → 96.62% → 97.56%**.
- After epoch 3: test loss **0.0933**, test accuracy **97.07%** (**9,707 / 10,000**).

<!--
Speaker notes (1:03:00–1:07:00). Run Demo 2 cells 8–9 and 12 (or show outputs). Point at the two curves: loss drops quickly between epochs 1 and 2, then slows; training accuracy reaches 97.56%. The held-out test accuracy is 97.07%, slightly below training accuracy, which is normal. Mention the CPU cross-check: 97.08% (9,708/10,000), a 0.01 percentage point difference from floating-point ordering. Test loss 0.0933 is close to training loss 0.0802, so there is no strong overfitting at 3 epochs.
-->

---

## Confusion matrix and error analysis

- **97.07%** test accuracy = 9,707 correct, **293 errors** on 10,000 images.
- Per-class accuracy ranges from **94.66%** (digit 8) and **95.04%** (digit 9) to **99.12%** (digit 1).
- Largest confusions: **8 → 3** (20), **9 → 4** (20), **9 → 7** (15), `2 → 3` (11), `2 → 7` (11).

<img src="../demos/artifacts/confusion_matrix.png" alt="Ten by ten MNIST test confusion matrix with accuracy 97.07 percent; diagonal counts are 962, 1125, 992, 984, 960, 868, 933, 1002, 922, 959; largest off-diagonal cells are 8 to 3 and 9 to 4 with 20 images each" style="width: 400px; margin: 6px auto 0;" />

<!--
Speaker notes (1:07:00–1:10:00). Run Demo 2 cells 10–11. Read the diagonal and the largest off-diagonal cells. Digits 8 and 9 are weakest because handwritten 8s and 9s can look like 3, 4, or 7. Note that the overall accuracy alone would not tell you this; the confusion matrix turns a number into a diagnosis. The misclassified image gallery (Demo 2 cell 13) shows examples. This sets up the Week 6 motivation: spatial features help separate similar shapes.
-->

---

## Checkpoint 3 — loop order and accuracy

**1. Loop order.** A classmate writes: forward → loss → `optimizer.step()` → `loss.backward()` → `optimizer.zero_grad()`.
(a) List the mistakes. (b) Write the correct order. (c) What happens if `zero_grad()` is between `backward()` and `step()`?

**2. Confusion matrix.** Using the 3-class matrix on slide 12:
(a) Overall accuracy? (b) Per-class accuracy? (c) Weakest class and largest confusion?

> Try both on paper first; then check your answers.

<!--
Speaker notes (1:10:00–1:14:00). Give students three minutes. For part 1, ask them to trace what gradients exist at each line. For part 2, remind them rows are true and columns are predicted, and that per-class accuracy divides by the row total. Circulate and look for dividing by 10 (class count) instead of the row total.
-->

---

## Checkpoint 3 — answers

**1.** Correct order: `optimizer.zero_grad()` → forward → loss → `loss.backward()` → `optimizer.step()`.
- `step()` runs before `backward()`, so it has no current gradients and weights do not update.
- `zero_grad()` at the end clears the new gradients, so later steps also see none; the fault is the order, not the clearing.
- `zero_grad()` between `backward()` and `step()` erases the update.

**2.** (a) `8 + 9 + 7 = 24` of 30 → **80.00%**. (b) Class 0 `8/10 = 80%`; class 1 `9/10 = 90%`; class 2 `7/10 = 70%`. (c) Weakest class **2**; largest confusion **true 2 → predicted 1** (2 images).

<!--
Speaker notes (1:14:00–1:18:00). Walk the answers. For part 1, write the five steps in order on the whiteboard and mark the two dependencies: zero_grad before backward, and backward before step. Explain that clearing at the end is not itself wrong; the fatal fault is step() before backward(), which leaves step() with no current gradients (on the first batch grad is None, and the end-of-loop zeroing keeps it empty). For part 2, compute 24/30 = 0.8; per-class by row: 8/10, 9/10, 7/10; the off-diagonal maximum is row 2 column 1 with 2 images. Link back to the five-step loop in Demo 2.
-->

---

## Saving and loading checkpoints

```python
checkpoint = {
    "arch": "MNISTMLP",
    "state_dict": {k: v.detach().cpu() for k, v in model.state_dict().items()},
    "test_accuracy": test_accuracy,
    "epoch": 3,
    "seed": 42,
}
torch.save(checkpoint, "mnist_mlp.pt")

loaded = torch.load("mnist_mlp.pt", map_location="cpu", weights_only=True)
reloaded = w5.MNISTMLP()
reloaded.load_state_dict(loaded["state_dict"])
reloaded.eval()
```

- Save `state_dict` + metadata, not the model object; the class must match on reload.
- `mnist_mlp.pt`: **441,005 bytes** (0.441 MB); raw FP32 weights **437,544 bytes**.
- To resume training, also save `optimizer.state_dict()` and the epoch.
- Verify: max absolute logit difference after reload **0.0**; predictions agree.

<!--
Speaker notes (1:18:00–1:24:00). Run Demo 2 cells 14–15. Explain why state_dict is portable: it is a mapping from layer names to tensors. The class definition is still required, so checkpoints are tied to the architecture, not to a pickled object. Point out the 3,461-byte difference between the file and raw weights: metadata, names, and tensor layout; we omit optimizer state because this checkpoint is for inference. weights_only=True refuses arbitrary pickled objects, and our checkpoint contains only tensors and simple Python types. After loading, Demo 2 compares logits on a test batch and gets 0.0 difference.
-->

---

## Single-image inference

```python
image, true_label = test_ds[0]                 # (1, 28, 28), transformed
batch = image.unsqueeze(0).to(device)          # (1, 1, 28, 28)
model.eval()
with torch.no_grad():
    logits = model(batch)                      # (1, 10)
    probs = torch.softmax(logits, dim=1)[0]    # sums to 1
confidence, predicted = torch.max(probs, dim=0)
```

- Same preprocessing as training; add the batch axis; `eval()` + `no_grad()`.
- Test index 0: true **7**, predicted **7**, confidence **99.99%**.
- Top-3: 7 at 99.99%, 3 at 0.01%, 1 at 0.00%.

<img src="../demos/artifacts/single_prediction.png" alt="A handwritten digit 7 predicted correctly with 99.99 percent confidence" style="width: 170px; margin: 4px auto 0;" />

<!--
Speaker notes (1:24:00–1:30:00). Run Demo 2 cell 16. Walk the inference sequence: take one transformed image, add a batch dimension with unsqueeze(0), move to device, set eval, disable gradients, run forward, apply softmax to the 10 logits, take the maximum. Test index 0 is a clear 7 with 99.99% confidence; top-3 shows the runner-up is 3 at 0.01%. List the common inference bugs: missing batch dimension, wrong normalization, forgetting eval() when dropout exists, or moving the model but not the image.
-->

---

## Common misconceptions (1 of 2)

| Myth | Reality |
|---|---|
| "`CrossEntropyLoss` expects probabilities, so put softmax at the end of `forward`." | It expects raw logits and applies log-softmax internally. Softmax first double-normalizes and weakens gradients. |
| "Check test accuracy every epoch and keep the best epoch." | That tunes on the test set. Use a validation split from training data; evaluate the test set once. |
| "`zero_grad()` can go anywhere before `step()`, or is unnecessary." | PyTorch accumulates gradients. `zero_grad()` must run before `backward()`; moving it between `backward()` and `step()` erases the update. |

<!--
Speaker notes (1:30:00–1:34:00). Ask students to restate each myth before revealing the reality. For row 1, connect to the cross-entropy worked example. For row 2, ask what "held out" means: if you choose an epoch because the test score was highest, the test set has entered training decisions. For row 3, recall the Session 1 accumulation demo and the checkpoint answer.
-->

---

## Common misconceptions (2 of 2)

| Myth | Reality |
|---|---|
| "`model.eval()` is enough for evaluation; `no_grad()` is optional." | `eval()` changes layer behavior only; `no_grad()` stops graph construction, saving memory and time. Use both. |
| "`torch.manual_seed(42)` guarantees the data order regardless of the loader." | `DataLoader` shuffling uses its own generator or the global one. Pass a seeded generator to the training loader for reproducible order. |
| "`torch.save(model)` is the best checkpoint." | Pickling the whole object embeds a class reference and path. Save `state_dict` plus metadata, reconstruct the class, and load with `weights_only=True`. |

<!--
Speaker notes (1:34:00–1:38:00). Reinforce the distinction between eval and no_grad. For DataLoader, explain that even creating an iterator draws randomness for worker seeding; a private seeded generator keeps order stable. For checkpoints, explain portability: a state_dict loads into any matching class instance, while a pickled model ties the file to code layout and is unsafe to load from untrusted sources. Preview Exercise 3, which asks students to implement all of this themselves.
-->

---

## Bridge to Week 6: why convolutions?

- Flattening a 28×28 image loses spatial layout; a one-pixel shift changes every input coordinate.
- `fc1` (100,352 weights + 128 biases = 100,480) uses **100,480 / 109,386 = 91.86%** of the parameters: every pixel connects to every hidden unit.
- A 224×224×3 image flattens to 150,528 values; `Linear(150,528, 128)` would have **19,267,712** parameters → **77.07 MB** in FP32.
- **CNNs** fix this with local receptive fields, weight sharing, and spatial feature maps.
- Week 6: images as arrays, convolution, stride/padding, pooling, a CIFAR-10 CNN. The training loop stays the same.

<!--
Speaker notes (1:38:00–1:41:00). Show the arithmetic: 100,480 / 109,386 = 0.9186 = 91.86%, so about 92% of the MLP's parameters sit in the first layer (100,352 weights plus 128 biases). Scale to a 224x224 RGB image: 224*224*3 = 150,528 inputs; a single 128-unit linear layer needs 150,528*128 + 128 = 19,267,712 parameters, 77.07 MB in FP32. Then explain the three CNN ideas: local receptive fields look at small patches; weight sharing reuses the same filter at every position; feature maps keep height and width. The training and evaluation loops from today do not change.
-->

---

## Key takeaways

- **Data:** `Dataset` + transforms + seeded `DataLoader`; 938 train / 157 test batches of 64; inspect one batch.
- **Loss and optimizer:** `CrossEntropyLoss` on logits; Adam lr = 0.001; `zero_grad` before `backward`, `backward` before `step`.
- **Loop:** zero gradients → forward → loss → backward → step; weight each batch by its size.
- **Evaluation:** `eval()` + `no_grad()`; accuracy, confusion matrix, per-class accuracy; test set touched once.
- **Persistence:** save `state_dict` + metadata; load with `weights_only=True`; single-image inference matches training preprocessing.
- **Reference:** MNISTMLP 109,386 params; **97.07%** (9,707/10,000); 293 errors; checkpoint 441,005 bytes.

> **Week 5 takeaway:** A PyTorch training run is five steps repeated honestly — zero gradients, forward, loss, backward, step — then evaluate on data the model never saw.

<!--
Speaker notes (1:41:00–1:43:00). Recite the takeaways. Quick retrieval: what order are the five steps? What must labels look like for CrossEntropyLoss? Why is 8 the weakest digit? What do you save in a checkpoint? What is the first thing to check when a single image inference fails? Then read the Week 5 takeaway sentence again with the class.
-->

---

## Homework & next session

**Before Week 6**

- **Exercise 2 — Build an `nn.Module` (~20–25 min):** `DigitNet` with 101,770 parameters, shape trace, `nn.Sequential`, weight transfer.
- **Exercise 3 — Complete training pipeline (~35–45 min):** loaders, five-step loop, evaluation, confusion matrix, checkpoint, single image. Reference: 97.07% (9,707/10,000).
- **Assignment 1 (20 points):** PyTorch image classifier on MNIST or Fashion-MNIST with a complete training loop, accuracy + confusion matrix, checkpoint save/load, single-image inference, and a 400–600 word report with "Tools used". See `assignment/`.
- **Read:** `references.md` entries for data loading, `CrossEntropyLoss`, `torch.optim`, and saving/loading.
- **Next — Week 6:** images as arrays, convolution, stride/padding, pooling, and a CIFAR-10 CNN.

<!--
Speaker notes (1:43:00–1:45:00). Assign Exercises 2 and 3 and the 20-point assignment, due before Week 6 Session 1. Remind students to include the "Tools used" disclosure and to use a validation split if they experiment with epochs or learning rates. Preview Week 6: we replace the flattened MLP with convolutions on CIFAR-10; the loops they wrote today carry over. Read the takeaway one last time. End of Week 5 Session 2.
-->
