# Week 6 · Session 2 — Train, evaluate, and inspect

| Field | Value |
|---|---|
| **Module** | Week 6 — Computer Vision & CNNs (From Scratch to Edge AI) |
| **Session** | 2 of 2 |
| **Duration** | 105 minutes (fits a 90–120 minute slot) |
| **Audience** | University students and hobbyists who completed Weeks 1–5 and Session 1 |
| **Prerequisites** | Session 1: images as tensors, convolution, pooling, CNN architecture. Weeks 4–5: training loops in PyTorch. |
| **Materials** | Session 2 slides; `demos/week06_demo_2_train_cifar10_cnn.ipynb`; `demos/week06_support.py`; `demos/artifacts/`; `demos/assets/sample_image.jpg`. GPU recommended; CPU works. |
| **Learning objectives addressed** | LO5, LO6, LO7, LO8 (reinforces LO1–LO4) |

> **Week 6 takeaway:** A CNN learns compact, reusable feature detectors and composes them layer by layer into a hierarchy that maps pixels to class scores.

## Session plan

| Time | Section | Content |
|---|---|---|
| 0:00–0:06 | 1. Welcome and roadmap | Architecture → evidence; the checkpoint hand-off to Week 8; Session 2 objectives. |
| 0:06–0:16:30 | 2. Data | CIFAR-10; 45,000 / 5,000 / 10,000 split; transforms and normalization; DataLoaders and sanity batch. |
| 0:16:30–0:30 | 3. Model and training | Architecture blocks; loss, optimizer, evaluation helper; the eight-epoch training loop. |
| 0:30–0:47 | 4. Results | Learning curves; verified epoch table; test evaluation; confusion matrix. |
| 0:47–0:57 | Break | — |
| 0:57–1:09:30 | 5. Metrics and errors | Precision, recall, F1; per-class table; confident mistakes; what errors teach. |
| 1:09:30–1:18 | 6. Inside the model | Learned first-layer filters; early and deep feature maps; interpretation cautions. |
| 1:18–1:29:30 | 7. Save, load, infer | Checkpoint metadata; reload verification; single-image inference; preprocessing parity and abstention. |
| 1:29:30–1:45 | 8. Lab close | Checkpoints and troubleshooting; misconceptions; takeaways; homework, assignment, and Week 7 preview. |

## 1. Welcome and roadmap

Session 1 gave us the 666,538-parameter `CIFAR10CNN` on paper. Today we turn the architecture into evidence: a test accuracy, a confusion matrix, per-class metrics, error examples, feature maps, and a saved checkpoint.

The workflow is linear and disciplined:

1. Load CIFAR-10; split 45,000 train / 5,000 validation / 10,000 test.
2. Train for 8 epochs, monitoring validation every epoch.
3. Evaluate **once** on test.
4. Diagnose with a confusion matrix, per-class metrics, and misclassified examples.
5. Visualise what the model learned.
6. Save the model with metadata, reload it, verify the reload, and run inference on a held-out image.

The last step is a real hand-off. Week 7 motivates optimizing this model for the LicheeRV Nano's SG2002 chip (a 1 TOPS — trillion operations per second — INT8 — 8-bit integer — NPU, or neural processing unit — with 256 MiB of shared memory; vendor label "256 MB"). Week 8 reads this checkpoint's metadata to export ONNX (Open Neural Network Exchange) and quantize to INT8 (8-bit integer) without guessing the input shape, class order, or normalization.

## 2. Data (0:06–0:16:30)

### 2.1 CIFAR-10

CIFAR-10 contains 60,000 colour images at 32×32 pixels in 10 balanced classes: airplane, automobile, bird, cat, deer, dog, frog, horse, ship, truck. The official split is 50,000 training and 10,000 test. We hold out 5,000 of the training images as validation, leaving **45,000 train / 5,000 validation / 10,000 test**.

At 32×32, fine texture is limited and some images are genuinely ambiguous or off-centre. That limits the accuracy any model can reach; it is also why cat/dog/bird confusions are predictable.

### 2.2 The two-view split

Splitting a single augmented dataset would expose validation images to random crops and flips, adding noise to every epoch's score. Instead we create two views over the same 50,000 training images:

- `train_augmented` uses the augmentation pipeline;
- `train_clean` uses the deterministic evaluation transform.

We split the **indices** once with `torch.randperm(50_000, generator=torch.Generator().manual_seed(42))`: the first 5,000 become validation, the remaining 45,000 training. Both subsets read the same underlying images; only the preprocessing differs.

| Split | Size | Transform |
|---|---:|---|
| Train | 45,000 | `RandomCrop(32, padding=4)`, `RandomHorizontalFlip(p=0.5)`, `ToTensor`, `Normalize` |
| Validation | 5,000 | `ToTensor`, `Normalize` |
| Test | 10,000 | `ToTensor`, `Normalize` — touched once at the end |

Normalization uses the CIFAR-10 training statistics:

```text
mean = (0.4914, 0.4822, 0.4465)
std  = (0.2470, 0.2435, 0.2616)
```

Augmentation is valid because a mirrored airplane is still an airplane. It would be wrong for digit recognition, where flipping can turn a 6 into something ambiguous, or for any task where left/right is semantically meaningful.

### 2.3 DataLoaders and the sanity batch

Training uses batch size 64 with `shuffle=True` (704 batches). Validation and test use batch size 128 with `shuffle=False` (40 and 79 batches), so evaluation is in a fixed order. A seeded generator and worker seeds make the workflow reproducible; `pin_memory=True` speeds host-to-GPU copies when CUDA is available.

Before training, inspect one validation batch:

```text
Image batch shape: (128, 3, 32, 32)
Label batch shape: (128,)
Image dtype: torch.float32
Batch min / max: -1.99 / 2.13
First five labels: [6, 2, 8, 6, 6]
```

A range of 0 to 1 would mean Normalize was skipped; a shape of `(128, 32, 32, 3)` would mean channels-first conversion was skipped. Stop and fix the pipeline before spending time on training.

## 3. Model and training (0:16:30–0:30)

### 3.1 The architecture in blocks

| Block | Layers | Output shape | Parameters |
|---|---|---:|---:|
| Input | RGB image | 3 × 32 × 32 | — |
| Block 1 | `Conv 3×3 (3→32)`, ReLU, `Conv 3×3 (32→32)`, ReLU, MaxPool 2×2 | 32 × 16 × 16 | 10,144 |
| Block 2 | `Conv 3×3 (32→64)`, ReLU, `Conv 3×3 (64→64)`, ReLU, MaxPool 2×2 | 64 × 8 × 8 | 55,424 |
| Block 3 | `Conv 3×3 (64→128)`, ReLU, MaxPool 2×2 | 128 × 4 × 4 | 73,856 |
| Head | Flatten → Linear 2,048→256 → ReLU → Dropout(0.4) → Linear 256→10 | 10 logits | 527,114 |
| **Total** | | | **666,538** |

The subtotals follow from the parameter formula: block 1 is `896 + 9,248 = 10,144`; block 2 is `18,496 + 36,928 = 55,424`; the head is `524,544 + 2,570 = 527,114`. The model returns **logits**. `CrossEntropyLoss` expects logits; applying softmax before the loss is a bug. Dropout is active only in `train()` mode and has no parameters.

### 3.2 Loss, optimizer, and evaluation helper

We use `nn.CrossEntropyLoss`, which combines log-softmax and negative log-likelihood, and Adam with learning rate 0.001. The evaluation helper is reused for validation and test:

```python
@torch.no_grad()
def evaluate(model, loader, criterion):
    model.eval()
    total_loss, correct, total = 0.0, 0, 0
    for images, labels in loader:
        images, labels = images.to(device), labels.to(device)
        logits = model(images)
        total_loss += criterion(logits, labels).item() * images.size(0)
        correct += (logits.argmax(dim=1) == labels).sum().item()
        total += images.size(0)
    return total_loss / total, correct / total
```

Three details matter:

- `model.eval()` turns Dropout off; `model.train()` turns it back on. Mixing these up makes validation noisy or training regularised incorrectly.
- `torch.no_grad()` avoids building a computation graph during evaluation, saving memory and time.
- Loss is accumulated as `loss × batch size` so the final partial batch is weighted correctly.

### 3.3 The training loop

```python
for epoch in range(1, NUM_EPOCHS + 1):
    model.train()
    for images, labels in train_loader:
        images, labels = images.to(device), labels.to(device)
        optimizer.zero_grad()
        logits = model(images)
        loss = criterion(logits, labels)
        loss.backward()
        optimizer.step()
        # accumulate weighted loss and correct count
    val_loss, val_acc = evaluate(model, val_loader, criterion)
    # record history and print one line
```

Hyperparameters: **8 epochs**, batch 64, Adam `1e-3`, seed 42, augmentation on the training view only. `optimizer.zero_grad()` clears the previous gradients; without it, gradients accumulate across batches. Validation loss and accuracy guide every decision; the test set stays untouched.

## 4. Results (0:30–0:47)

### 4.1 Learning curves

Training loss falls from **1.6775** to **0.7193**, and training accuracy rises from **37.29%** to **75.08%**. Validation loss falls from **1.3666** to **0.6348**, and validation accuracy rises from **50.32%** to **77.76%**. Epoch 7 dips slightly (validation loss 0.7025, accuracy 75.88%) before epoch 8 recovers; small non-monotonic moves are normal.

What would overfitting look like? Training accuracy would keep rising while validation loss turned upward and the gap widened. Here the final gap is modest: 75.08% training versus 77.76% validation, because augmentation makes the training task harder. Use the validation curve for decisions.

### 4.2 The verified eight-epoch run

The executed reference run on the module's verified stack (Python 3.12, PyTorch 2.13.0, NVIDIA GeForce RTX 5070 Ti Laptop GPU, seed 42) is:

| Epoch | Train loss | Train acc | Val loss | Val acc |
|---:|---:|---:|---:|---:|
| 1 | 1.6775 | 37.29% | 1.3666 | 50.32% |
| 2 | 1.2663 | 53.90% | 1.0717 | 61.78% |
| 3 | 1.0751 | 61.89% | 0.8884 | 69.42% |
| 4 | 0.9507 | 66.60% | 0.8660 | 69.92% |
| 5 | 0.8626 | 70.02% | 0.7291 | 73.94% |
| 6 | 0.8033 | 71.97% | 0.6616 | 76.50% |
| 7 | 0.7605 | 73.76% | 0.7025 | 75.88% |
| 8 | 0.7193 | 75.08% | 0.6348 | 77.76% |

Training took **21.5 seconds** on the reference GPU. Timing is machine-dependent; on CPU, expect minutes. The source package's 2026-11-01 run reported 77.60% test accuracy; the re-executed run below is the canonical set for this module.

### 4.3 Test-set evaluation

The test set is used once, after all training and model-selection decisions:

```text
Test loss:     0.6487
Test accuracy: 0.7766  (77.66%)
Correct:       7,766 / 10,000
```

Accuracy is correct predictions divided by total predictions: `7,766 / 10,000 = 0.7766`. Validation accuracy (77.76%) and test accuracy (77.66%) are within 0.10 percentage points, so there is no sign of a test-set surprise. Accuracy is a useful summary, but it hides *which* classes are confused.

### 4.4 The confusion matrix

A confusion matrix counts true class against predicted class. Rows are true labels; columns are predicted labels. Each row sums to 1,000 because CIFAR-10 is balanced. The diagonal is correct predictions and sums to 7,766. Off-diagonal cells are specific mistakes.

The largest ordered mistakes in the executed run are:

| True class | Predicted class | Count |
|---|---|---:|
| dog | cat | 143 |
| cat | bird | 120 |
| cat | dog | 105 |
| dog | bird | 103 |
| airplane | bird | 102 |

Read **down a column** for precision problems (of all images predicted as this class, how many were right?) and **across a row** for recall problems (of all images of this class, how many were found?). With balanced classes, raw counts are easy to compare; for imbalanced data, row-normalise first.

## 5. Metrics and errors (0:57–1:09:30)

### 5.1 Per-class precision, recall, and F1

- **Precision** = TP / (TP + FP): when the model predicts this class, how often is it right?
- **Recall** = TP / (TP + FN): of all images of this class, how many did the model find?
- **F1** = harmonic mean of precision and recall.

| Class | Precision | Recall | F1 | Support |
|---|---:|---:|---:|---:|
| airplane | 0.83 | 0.75 | 0.79 | 1,000 |
| automobile | 0.91 | 0.89 | 0.90 | 1,000 |
| bird | 0.58 | 0.74 | 0.65 | 1,000 |
| cat | 0.67 | 0.57 | 0.62 | 1,000 |
| deer | 0.69 | 0.79 | 0.74 | 1,000 |
| dog | 0.77 | 0.61 | 0.68 | 1,000 |
| frog | 0.79 | 0.84 | 0.81 | 1,000 |
| horse | 0.84 | 0.81 | 0.82 | 1,000 |
| ship | 0.85 | 0.90 | 0.87 | 1,000 |
| truck | 0.90 | 0.85 | 0.88 | 1,000 |
| **Macro average** | **0.78** | **0.78** | **0.78** | **10,000** |

**Worst recall: cat (0.575)** — only 575 of 1,000 cats were found. **Best recall: ship (0.897)**. That is a 32.2-percentage-point spread hidden inside the single accuracy number. **Lowest precision: bird (0.575)**, because many cats, dogs, and airplanes are predicted as bird; **highest precision: automobile (0.910)**. The macro average weights each class equally and is 0.78 for precision, recall, and F1.

### 5.2 Error analysis with confident mistakes

We sort all wrong test predictions by the probability the model gave to the wrong class and display the eight most confident mistakes. The five worst in the executed run are:

| True class | Predicted class | Confidence |
|---|---|---:|
| bird | frog | 100.0% |
| truck | bird | 99.8% |
| automobile | truck | 99.7% |
| cat | dog | 99.6% |
| cat | ship | 99.6% |

A high-confidence mistake means the model saw a misleading pattern, not uncertainty. When inspecting an image, ask: Is it blurry? Is the object tiny or occluded? Is the background misleading? Is the pose unusual? Is the label itself wrong? A softmax probability of 100% is not a guarantee of truth; calibration and abstention are separate design problems.

### 5.3 What the mistakes teach us

- **Related classes blur together:** dog ↔ cat and cat ↔ bird dominate; 32×32 loses texture and silhouette detail.
- **Some errors are label ambiguity:** a small blurry image can be genuinely uncertain; inspect before assuming a model bug.
- **High-confidence errors are the most dangerous** in deployment.
- **Possible responses:** more or cleaner data, stronger augmentation, higher input resolution, a larger architecture, calibration, or abstention.
- **Measure every change on validation first**, then confirm once on test.

## 6. Inside the model (1:09:30–1:18)

### 6.1 Learned filters

The first convolution weight tensor has shape `(32, 3, 3, 3)`: 32 filters, each a 3×3 weight grid for each of R, G, and B. These values came from backpropagation, not from a human. Enlarged for display with per-filter normalisation, they show colour-opponent patches and simple edge-like patterns. A 3×3 filter cannot represent a whole object; the hierarchy comes from stacking layers.

### 6.2 Feature maps and forward hooks

A **forward hook** attaches a temporary observation point to a layer. We capture the output of:

- `features[3]`, the ReLU after the second convolution in block 1: shape `(1, 32, 32, 32)`;
- `features[11]`, the ReLU after the convolution in block 3: shape `(1, 128, 8, 8)`.

```python
captured = {}
def make_hook(name):
    def hook(module, inputs, output):
        captured[name] = output.detach().cpu()
    return hook

h1 = model.features[3].register_forward_hook(make_hook("early"))
h2 = model.features[11].register_forward_hook(make_hook("deep"))
model.eval()
with torch.no_grad():
    model(sample_input)
h1.remove(); h2.remove()
```

Early maps keep high spatial resolution and respond to local edges, colour boundaries, and textures. Deep maps have lower resolution but more channels, and each cell covers a larger region of the input, so responses combine simpler features into more abstract evidence. A bright map is a filter response, **not** a class probability and **not** a localisation map. Visualisations are diagnostic evidence, not a causal explanation.

## 7. Save, load, infer (1:18–1:29:30)

### 7.1 Checkpoint contents and size

A `state_dict` stores learned weights and biases but not the architecture. We save it with metadata:

```python
checkpoint = {
    "model_state_dict": model.state_dict(),
    "class_names": class_names,
    "input_shape": [1, 3, 32, 32],
    "normalization": {"mean": CIFAR_MEAN, "std": CIFAR_STD},
    "params": 666_538,
    "test_accuracy": 0.7766,
    "epochs": 8,
    "seed": 42,
    "export_ready": True,
}
torch.save(checkpoint, "artifacts/cifar10_cnn.pth")
```

The saved file is **2,673,097 bytes = 2.673 MB = 2.55 MiB**. Of that, `666,538 × 4 = 2,666,152` bytes are the raw FP32 weights; the rest is metadata. Reloading needs the `CIFAR10CNN` class definition. Load trusted checkpoints with `torch.load(..., weights_only=True)`; `weights_only=True` restricts unpickling to tensor-like data and simple metadata. Week 8 reads this metadata to export ONNX without guessing preprocessing.

### 7.2 Reload verification

Load the checkpoint into a fresh `CIFAR10CNN`, call `load_state_dict`, and put the model in `eval()` mode. On the same four validation images used for the pre-training sanity check, the maximum absolute logit difference between the original and reloaded models is **0.0**, and their predictions are identical. A round-trip check is cheap and catches architecture or preprocessing mismatches before they become silent errors.

### 7.3 Inference on a held-out image

The inference pipeline must repeat training preprocessing exactly:

```text
1. open image as RGB          5. add batch axis: (1, 3, 32, 32)
2. resize to 32 × 32          6. move to device
3. ToTensor: HWC → CHW, /255  7. model.eval() + torch.no_grad()
4. Normalize(mean, std)       8. softmax → top-k
```

For `sample_image.jpg`, a held-out CIFAR-10 airplane image, the model predicts:

| Rank | Class | Probability |
|---:|---|---:|
| 1 | airplane | 89.85% |
| 2 | ship | 5.64% |
| 3 | bird | 2.11% |

One correct, confident prediction is a sanity check, not a benchmark; the test-set result is the evidence.

### 7.4 Preprocessing parity and abstention

| Pitfall | Effect | Guard |
|---|---|---|
| Forgot resize or channel order | shape error or nonsense | reuse the training transform |
| Different mean/std | silent accuracy drop | store normalization in the checkpoint |
| Forgot batch axis | expected 4-D input | `.unsqueeze(0)` |
| Forgot `eval()` | Dropout stays active | call `model.eval()` |
| Confidence treated as truth | overconfident errors ship | calibrate; consider abstention |

An **abstention rule** — "if top-1 probability is below a threshold, ask a human" — trades coverage for reliability. Choose the threshold on validation data, never on test.

## 8. Lab close, misconceptions, and homework

### 8.1 Lab checkpoints and troubleshooting

By the end of the lab you should have:

1. Run Demo 2 top to bottom and confirmed 666,538 parameters and 77.66% test accuracy.
2. Read the confusion matrix and named the largest mistake (dog → cat, 143).
3. Written two hypotheses for errors from the misclassified gallery.
4. Captured `features[3]` and `features[11]` and confirmed `(1, 32, 32, 32)` and `(1, 128, 8, 8)`.
5. Saved, reloaded, verified identical predictions, and inferred `sample_image.jpg`.

| What you see | Usual explanation | First thing to try |
|---|---|---|
| Validation accuracy stuck near 10% | outputs and labels do not line up, or weights never update | print the ten-logit tensor; confirm `zero_grad()` and `step()` run |
| Error about a four-dimensional input | a single image lacks its batch or channel axis | format as NCHW; call `unsqueeze(0)` for one image |
| Dense layer rejects the flattened vector | flatten width does not match `Linear.in_features` | multiply channels × height × width; update the layer |
| GPU runs out of memory | mini-batch too large for the card | halve the batch size (32, then 16) |
| Training loss improves while validation loss worsens | the model is memorising the training split | strengthen augmentation or regularisation; stop earlier |

### 8.2 Common misconceptions

| Myth | Reality |
|---|---|
| "High training accuracy means a good model." | What matters is validation and test accuracy on unseen data. |
| "A high-confidence prediction is a correct prediction." | Softmax scores are often poorly calibrated; the most confident errors were bird → frog at 100% and truck → bird at 99.8%. |
| "Test accuracy is enough." | Cat recall is 0.575 versus ship 0.897; per-class metrics reveal what accuracy hides. |
| "Use the test set to pick the best epoch." | That makes the test estimate optimistic. Select on validation; touch test once. |
| "Feature maps explain the prediction." | They show filter responses, not causes or calibrated class evidence. |
| "The model needs a pretrained backbone." | This model is trained from scratch and reaches 77.66%; transfer learning is an option, not a requirement. |

### 8.3 Check your understanding

**Q1.** The model predicts 7,766 of 10,000 test images correctly. Compute accuracy and explain why it is not the only metric you should report.

<details><summary>Show answer</summary>
`7,766 / 10,000 = 0.7766 = 77.66%`. Accuracy hides class-specific failures: cat recall is 0.575 while ship recall is 0.897, and the confusion matrix shows dog → cat as the largest mistake (143). Report per-class precision/recall/F1 and the confusion matrix alongside accuracy.
</details>

**Q2.** A row of the confusion matrix for "cat" reads `[11, 4, 120, 575, 63, 105, 77, 30, 11, 4]` (classes in order airplane, automobile, bird, cat, deer, dog, frog, horse, ship, truck). Compute cat recall and cat precision from the matrix, given that the predicted-as-cat column sums to 854. Show the arithmetic.

<details><summary>Show answer</summary>
Cat recall = true cats correctly predicted / all true cats = `575 / 1,000 = 0.575`. Cat precision = true cats predicted as cat / all images predicted as cat = `575 / 854 ≈ 0.673`. The row sum is 1,000 because there are 1,000 true cats; the column sum 854 is the number of images predicted as cat.
</details>

**Q3.** Why must inference use the same normalization as training? Name four pieces of preprocessing that must match.

<details><summary>Show answer</summary>
The network learned weights for one input distribution; a different normalization shifts activations and can drop accuracy with no error message. Match: RGB channel order, resize to 32×32, scaling to `[0, 1]` and HWC→CHW layout, and the channel mean/std `(0.4914, 0.4822, 0.4465)` / `(0.2470, 0.2435, 0.2616)`. The checkpoint stores these values for this reason.
</details>

**Q4.** A checkpoint saved with `torch.save({"model_state_dict": state})` is reloaded with `model = CIFAR10CNN()` and `load_state_dict`. Why is `model.eval()` still necessary before inference?

<details><summary>Show answer</summary>
`load_state_dict` loads weights but does not change the training-mode flag. In training mode, Dropout stays active and randomly zeroes activations, making predictions stochastic and different from the trained evaluation behaviour. `model.eval()` disables Dropout and any other train-only layers.
</details>

**Q5.** What do the feature-map shapes `(1, 32, 32, 32)` and `(1, 128, 8, 8)` tell you about the network's hierarchy?

<details><summary>Show answer</summary>
The early layer keeps high spatial resolution (32×32) with 32 channels, suited to local edges, colours, and textures. The deeper layer has lower resolution (8×8) but 128 channels; each cell covers a larger receptive field and combines simpler features into more abstract evidence. Spatial resolution falls while channel count grows.
</details>

**Q6.** The top-1 probability for `sample_image.jpg` is 89.85%. Does that mean the model is correct 89.85% of the time on similar images? Explain.

<details><summary>Show answer</summary>
No. Softmax outputs are not guaranteed to be calibrated probabilities. A single prediction with 89.85% confidence is a sanity check. Correctness rates must be measured on a held-out test set, and calibration may need to be assessed separately (for example, with a reliability diagram). Some errors in this model were made with 99–100% confidence.
</details>

### 8.4 Summary, homework, and preview

**Key ideas**

- Split honestly: 45,000 train / 5,000 validation / 10,000 test; augment only training; touch test once.
- Train with discipline: `model.train()`, `zero_grad`, forward, loss, `backward`, `step`; evaluate with `eval()` and `no_grad()`.
- Evaluate beyond accuracy: confusion matrix, per-class precision/recall/F1, and confident errors.
- Visualise cautiously: filters and feature maps are diagnostic evidence, not proof.
- Ship reproducibly: save `state_dict` + metadata, verify the reload, match preprocessing at inference.
- This week's result: **666,538 parameters · 77.66% test accuracy · 2.55 MiB checkpoint · export-ready for Week 8**.

**Homework**

- **Exercise 3 (~35 min):** evaluate the shipped checkpoint, build the confusion matrix, find the top confused pairs, compute per-class recall, capture feature maps, and run inference on `sample_image.jpg`.
- **Assignment — Train, evaluate, and explain a CIFAR-10 CNN (20 points):** training/validation loop, test accuracy + confusion matrix, error analysis with misclassified examples, feature-map visualisation, save/load + single-image inference, and a 400–600 word report with a **"Tools used"** disclosure. See `assignment/assignment.md` and `assignment/rubric.md`.
- **Keep:** `cifar10_cnn.pth` and your metrics JSON for Week 8.

**Preview: Week 7**

Week 7 moves to edge AI: cloud versus edge, latency, bandwidth, privacy, and power; CPU versus GPU versus NPU; the SG2002 (1 TOPS INT8 NPU, 256 MiB) and LicheeRV Nano; and the deployment pipeline and benchmark planning that lead to Week 8's optimization lab.
