---
marp: true
theme: week08
paginate: true
size: 16:9
footer: From Scratch to Edge AI · Week 6 · Session 2
---

<!-- _class: lead -->

# Train, evaluate, and inspect

## Week 6 · Session 2 — Computer Vision and Convolutional Neural Networks (CNNs)

105 minutes · Laptop or Colab · GPU recommended, CPU works

> **Week 6 takeaway:** A CNN learns compact, reusable feature detectors and composes them layer by layer into a hierarchy that maps pixels to class scores.

<!--
Speaker notes (0:00–0:01:30). Welcome back. Session 1 built the 666,538-parameter CIFAR-10 CNN on paper. Today we train it, evaluate it honestly, inspect what it learned, and save an export-ready checkpoint. Read the Week 6 takeaway again. Say that Demo 2 is the live thread for the whole session.
-->

---

## Where we are: from architecture to evidence

| Step | What happens | Evidence |
|---|---|---|
| Session 1 | Images as tensors; convolution, pooling, CNN architecture | 666,538-parameter `CIFAR10CNN` |
| **Session 2 (now)** | Train on CIFAR-10, evaluate, inspect, save, infer | Test accuracy, confusion matrix, feature maps, checkpoint |
| Week 7 | Why edge AI? | SG2002 memory and compute budget |
| Week 8 | Export and quantize | ONNX (Open Neural Network Exchange), INT8 (8-bit integer), and benchmark results |

- Today turns the architecture into **measured evidence**: 45,000 train / 5,000 validation / 10,000 test.
- The checkpoint we save is the exact model Week 8 optimizes for the LicheeRV Nano's NPU (neural processing unit), rated at 1 TOPS (trillion operations per second).

<!--
Speaker notes (0:01:30–0:03:30). Walk the four rows. Emphasise that Session 1 produced an architecture, Session 2 produces evidence and a checkpoint, Week 7 motivates optimization, and Week 8 consumes the checkpoint. The test split is touched once at the end.
-->

---

<!-- _class: compact -->

## Session 2 at a glance

**By the end of this session you can:**

- **LO5** — Implement and train a CNN in PyTorch with a correct train/validation/test loop and augmentation.
- **LO6** — Evaluate with accuracy, loss, confusion matrix, and per-class precision, recall, and F1 (harmonic mean of precision and recall).
- **LO7** — Visualise learned filters and feature maps, and interpret them cautiously.
- **LO8** — Save, reload, and run inference on a new image; prepare an export-ready checkpoint.

**Agenda:** Welcome 6 → Dataset and loaders 10.5 → Model and training loop 13.5 → Curves and test evaluation 17 → **Break at 0:47 (10 min)** → Per-class and error analysis 12.5 → Filters and feature maps 8.5 → Save, load, infer 11.5 → Lab clinic and wrap-up 15.5 — total 105 minutes

> Demo notebook: `demos/week06_demo_2_train_cifar10_cnn.ipynb`; run it live or follow the projected outputs.

<!--
Speaker notes (0:03:30–0:06). Walk LO5-LO8. Point out the break at 0:47 and that the lab is one notebook. Say that if live training is slow, the executed outputs in the notebook are the fallback reference, but we will run it live on GPU.
-->

---

## CIFAR-10: the dataset

- **60,000** colour images, **32 × 32** pixels, **10 classes**: airplane, automobile, bird, cat, deer, dog, frog, horse, ship, truck.
- Official split: **50,000 train** + **10,000 test**; we hold out **5,000** of the train images for validation.
- Small, low-resolution, sometimes off-centre or ambiguous — that limits achievable accuracy.

<img src="figures/class_examples.png" alt="Ten CIFAR-10 validation images, one per class, each 32 by 32 pixels upscaled for display: airplane, automobile, bird, cat, deer, dog, frog, horse, ship, truck" style="width: 720px; margin-top: 4px;">

<!--
Speaker notes (0:06–0:09). Describe CIFAR-10 and show one image per class. Point out how small 32x32 is and how ambiguous some images are. Explain that we hold out 5,000 training images as validation so the test set can stay untouched until the end.
-->

---

## Splits, transforms, and normalization

| Split | Size | Transform |
|---|---:|---|
| Train | 45,000 | `RandomCrop(32, padding=4)`, `RandomHorizontalFlip(0.5)`, `ToTensor`, `Normalize` |
| Validation | 5,000 | `ToTensor`, `Normalize` |
| Test | 10,000 | `ToTensor`, `Normalize` — touched once at the end |

- Two views of the same 50,000 training images; only the **indices** are split, so validation stays clean.
- Normalization: `mean=(0.4914, 0.4822, 0.4465)`, `std=(0.2470, 0.2435, 0.2616)`.
- Augmentation is valid because a mirrored airplane is still an airplane; it would be wrong where left/right matters.

<!--
Speaker notes (0:09–0:13). Explain the two-view split: augmented training view and clean validation view over the same images, with indices split once. Read the train transform. Ask why horizontal flipping is fine for CIFAR-10 but wrong for digits or left/right tasks.
-->

---

## DataLoaders and a one-batch sanity check

- **Train:** batch 64, `shuffle=True` → **704 batches**; **validation/test:** batch 128, `shuffle=False` → **40 / 79 batches**.
- Seeded generator and worker seeds; `pin_memory=True` on a GPU.
- Sanity-check one validation batch **before** training:

```text
Image batch shape: (128, 3, 32, 32)
Label batch shape: (128,)
Image dtype: torch.float32
Batch min / max: -1.99 / 2.13
First five labels: [6, 2, 8, 6, 6]
```

- If shapes, dtype, or ranges look wrong, stop and fix the pipeline before training.

<!--
Speaker notes (0:13–0:16:30). Explain shuffle only for training and why eval loaders stay ordered. Walk the sanity batch: shape, dtype, range, labels. Ask what a range of 0 to 1 would suggest (forgotten Normalize) and what a (128, 32, 32, 3) shape would suggest (forgotten ToTensor/CHW).
-->

---

<!-- _class: dense -->

## The CIFAR-10 CNN: 666,538 parameters

| Block | Layers | Output shape | Parameters |
|---|---|---:|---:|
| Input | RGB image | 3 × 32 × 32 | — |
| Block 1 | 2 × Conv 3×3 (3→32, 32→32) + ReLU, MaxPool 2×2 | 32 × 16 × 16 | 10,144 |
| Block 2 | 2 × Conv 3×3 (32→64, 64→64) + ReLU, MaxPool 2×2 | 64 × 8 × 8 | 55,424 |
| Block 3 | Conv 3×3 (64→128) + ReLU, MaxPool 2×2 | 128 × 4 × 4 | 73,856 |
| Head | Flatten → Linear 2,048→256 → ReLU → Dropout(0.4) → Linear 256→10 | 10 logits | 527,114 |
| **Total** | | | **666,538** |

- Same architecture as Session 1; `CrossEntropyLoss` expects **logits**, not softmax.
- ReLU (rectified linear unit) is `max(0, x)`; Dropout is active only in `train()` mode and adds no parameters.

<!--
Speaker notes (0:16:30–0:21). Reconnect to Session 1: block parameters subtract to 10,144, 55,424, 73,856, and the head holds 527,114. Ask students to predict the output of one batch: (N, 10). Emphasise logits and Dropout in train mode.
-->

---

## Loss, optimizer, and the evaluation helper

- **Loss:** `nn.CrossEntropyLoss()` — log-softmax + negative log-likelihood; expects logits `(N, 10)` and integer labels `0..9`.
- **Optimizer:** Adam, learning rate `0.001`.
- **Evaluation helper:** `model.eval()`, `torch.no_grad()`, weighted loss `loss × batch_size`, accuracy = correct / total.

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

<!--
Speaker notes (0:21–0:25). Explain CrossEntropyLoss and Adam. Walk the helper line by line: eval mode, no_grad, weighted loss so the last partial batch is correct, accuracy. Ask what goes wrong if model.eval() is omitted (Dropout stays active) or if losses are averaged without weights.
-->

---

## The training loop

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

- **Eight epochs**, batch 64, Adam `1e-3`, seed 42, augmentation on the training view only.
- `optimizer.zero_grad()` clears old gradients; forgetting it accumulates them.
- Monitor **validation** loss and accuracy; never tune on test.

<!--
Speaker notes (0:25–0:30). Walk the loop as a recipe: train mode, batch loop, data to device, zero_grad, forward, loss, backward, step, then validation. Explain what happens if zero_grad is omitted or if model.train and eval are mixed up. Note eight epochs and seed 42.
-->

---

## Reading the learning curves

- Training loss falls **1.6775 → 0.7193**; training accuracy rises **37.29% → 75.08%**.
- Validation loss falls **1.3666 → 0.6348**; validation accuracy rises **50.32% → 77.76%** (epoch 7 dips to 75.88%, then recovers).
- A widening train–validation gap would signal overfitting; here the final gap is modest (75.08% vs 77.76%).

<img src="figures/training_curves.png" alt="Two training curves over eight epochs: loss falling for training and validation, and accuracy rising for both, with final validation accuracy 77.76 percent" style="width: 760px; margin-top: 4px;">

<!--
Speaker notes (0:30–0:33:30). Read the curves: both losses fall, both accuracies rise. Point at epoch 7's small dip and say validation noise is normal. Explain what overfitting would look like: training accuracy keeps rising while validation loss turns up. Stress that the validation curve, not the training curve alone, guides model selection.
-->

---

<!-- _class: dense -->

## The verified 8-epoch run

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

<p class="note">Executed 2026-12-30 on NVIDIA GeForce RTX 5070 Ti Laptop GPU · Python 3.12 · PyTorch 2.13.0 · 21.5 s for 8 epochs · seed 42. The source package's 2026-11-01 run reported 77.60%; this re-executed run is the canonical set for this module. Timing is machine-dependent.</p>

<!--
Speaker notes (0:33:30–0:38). Walk one or two rows; do not read all eight. Point out the note: the re-executed run is canonical (77.66% test), and the original source package reported 77.60%. Say timing is machine-dependent; the epoch numbers and accuracy are reproducible from seed 42 on the verified stack. On CPU, training takes minutes; reduce epochs for a live demo and label it.
-->

---

## Test-set evaluation: 77.66%

```text
Test loss:     0.6487
Test accuracy: 0.7766  (77.66%)
Correct:       7,766 / 10,000
```

- **Accuracy** = correct predictions / total predictions = 7,766 / 10,000 = **0.7766**.
- Validation accuracy (77.76%) and test accuracy (77.66%) are within 0.10 percentage points — no sign of a test-set surprise.
- The test set is used **once**, after all training and model selection decisions.
- Accuracy is a useful summary, but it hides *which* classes are confused.

<!--
Speaker notes (0:38–0:42). Read the three lines. Compute 7,766 / 10,000 = 0.7766. Compare validation 77.76% with test 77.66%: a 0.10 pp difference is small and healthy. Reinforce that test was never used for tuning. Transition to why accuracy is not the whole story.
-->

---

## Confusion matrix: reading the grid

<img src="figures/confusion_matrix.png" alt="10 by 10 CIFAR-10 confusion matrix from the re-executed model; rows are true classes, columns are predicted classes, and the diagonal holds correct predictions such as 754 airplane and 893 automobile; the largest off-diagonal cell is dog to cat with 143" style="width: 560px; float: right; margin: 4px 0 12px 24px;">

- Rows = true class, columns = predicted class. Row sums are 1,000 test images per class.
- **Diagonal** = correct (sum 7,766). Off-diagonal = specific mistakes.
- Largest off-diagonal cells: **dog → cat 143**, **cat → bird 120**, **cat → dog 105**, **dog → bird 103**, **airplane → bird 102**.
- Read down a column for precision problems; read across a row for recall problems.
- A row-normalised matrix is useful when classes are unbalanced; CIFAR-10 is balanced.

<!--
Speaker notes (0:42–0:47). Explain rows versus columns with one cell, for example true dog predicted cat. Point to the diagonal and the darkest off-diagonal cells. Ask which mistakes are largest. Explain reading down a column versus across a row. Mention row-normalisation for imbalanced data.
-->

---

<!-- _class: dense -->

## Per-class metrics: precision, recall, F1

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
| **Macro avg** | **0.78** | **0.78** | **0.78** | **10,000** |

- **Worst recall: cat 0.575; best: ship 0.897** (575 of 1,000 cats found).
- **Lowest precision: bird 0.575; highest: automobile 0.910.** F1 is the harmonic mean of precision and recall.

<!--
Speaker notes (0:57–1:01:00). Define precision and recall using the cat row. Point out that cat recall is 0.575 while ship is 0.897, a 32-point gap hidden by 77.66% accuracy. Note bird precision is lowest. Mention macro average weighting each class equally.
-->

---

## Error analysis: confident mistakes

- The eight **most confident** errors: bird → frog (100.0%), truck → bird (99.8%), automobile → truck (99.7%), cat → dog (99.6%), cat → ship (99.6%).
- High confidence + wrong = a misleading pattern, not uncertainty. Look for blur, occlusion, odd pose, misleading background, or a wrong label.

<img src="figures/misclassified_examples.png" alt="A two by four grid of eight CIFAR-10 test images that the model got wrong, each labelled with true and predicted class and confidence; examples include bird predicted as frog at 100 percent, truck predicted as bird at 99.8 percent, and cat predicted as dog at 99.6 percent" style="width: 660px; margin-top: 4px;">

<!--
Speaker notes (1:01:00–1:06:00). Explain how the gallery is built: collect wrong predictions, sort by the probability of the wrong class, show the top eight. Pick one image and ask what the model might be keying on. Stress that a 100% confidence on a bird predicted as frog is a calibration warning, not proof of a systematic rule.
-->

---

## What the mistakes teach us

- **Related classes blur together:** dog ↔ cat and cat ↔ bird dominate; 32×32 loses texture and silhouette detail.
- **Some errors are label ambiguity:** a small blurry image can be genuinely uncertain; inspect before assuming a model bug.
- **High-confidence errors are the most dangerous** in deployment; softmax confidence is not calibrated truth.
- **Possible responses:** more or cleaner data, stronger augmentation, higher input resolution, a larger architecture, calibration or abstention.
- Improvements must be measured on **validation**, then confirmed once on test.

<!--
Speaker notes (1:06:00–1:09:30). Summarise the failure modes: related classes, ambiguous labels, confident errors. List responses and insist on validation-first evaluation. Note that this model is intentionally small and from scratch; improving it is a design loop, not a one-line change.
-->

---

## Learned filters

<img src="figures/filter_grid.png" alt="A grid of 32 learned first-layer 3 by 3 filters shown as small colour patches, each enlarged with nearest-neighbour scaling; filters contain colour-opponent and edge-like patterns" style="width: 640px; float: right; margin: 4px 0 12px 24px;">

- First convolution: shape **32 × 3 × 3 × 3** — 32 filters, each a 3×3 weight grid for R, G, B.
- These values came from backpropagation, not from a human.
- Small filters show colour-opponent patches and simple edge-like patterns.
- A 3×3 filter cannot represent a whole object; depth builds the hierarchy.

<!--
Speaker notes (1:09:30–1:13:30). Show the filter tensor shape (32, 3, 3, 3). Explain we normalise each 3x3 filter for display. Stress that filters are learned; early filters often resemble edges or colour-opponent patches, but that is emergent. Connect to depth: 3x3 is a local pattern, not an object.
-->

---

## Feature maps: early vs deep

<img src="figures/demo_feature_maps.png" alt="Feature maps from the re-executed model on the held-out sample image: top row eight early 32 by 32 channels with fine colour and edge structure; bottom row eight deeper 8 by 8 channels with coarser, more abstract activation patterns" style="width: 960px; margin-top: 4px;">

- Early layer `features[3]`: 32 channels at **32 × 32**; deep layer `features[11]`: 128 channels at **8 × 8**.
- Early maps keep location; deep maps combine larger regions. A bright map is a filter response, **not** a class probability.

<!--
Speaker notes (1:13:30–1:18:00). Explain forward hooks briefly: a temporary observer on a layer. Show the captured shapes (1,32,32,32) and (1,128,8,8). Point out the resolution-versus-channel trade-off. Repeat the caution: feature maps are not class-localisation maps and not probabilities.
-->

---

## Save a reloadable, export-ready checkpoint

```python
checkpoint = {
    "model_state_dict": model.state_dict(),      # weights only
    "class_names": class_names,                  # class order
    "input_shape": [1, 3, 32, 32],               # fixed NCHW
    "normalization": {"mean": CIFAR_MEAN, "std": CIFAR_STD},
    "params": 666_538, "test_accuracy": 0.7766,
    "epochs": 8, "seed": 42, "export_ready": True,
}
torch.save(checkpoint, "artifacts/cifar10_cnn.pth")
```

- `state_dict` stores weights, **not** the architecture; reload needs the `CIFAR10CNN` class.
- Saved file: **2,673,097 bytes = 2.673 MB = 2.55 MiB** (weights 2,666,152 bytes + metadata).
- Load trusted files with `torch.load(..., weights_only=True)`.
- Week 8 reads this metadata to export ONNX without guessing preprocessing.

<!--
Speaker notes (1:18:00–1:22:00). Explain state_dict versus whole model. Walk the metadata fields and why each matters for reload and Week 8 export. Give the exact file size and break it into 2,666,152 weight bytes plus metadata. Mention weights_only for safe loading.
-->

---

## Load, verify, and infer on a new image

- Reload checkpoint → `load_state_dict` → `eval()`; compare logits with the original: **max difference 0.0**, identical predictions.
- Inference on `sample_image.jpg`: **airplane 89.85%**, ship 5.64%, bird 2.11%.
- The sample is a held-out CIFAR-10 test image; the model never trained on it.

<img src="figures/inference_sample_image.png" alt="The held-out airplane sample image next to a horizontal bar chart of top-3 predicted probabilities: airplane 89.85%, ship 5.64%, bird 2.11%" style="width: 820px; margin-top: 4px;">

<!--
Speaker notes (1:22:00–1:26:00). Show the verification: max logit difference 0.0 and identical predictions. Walk the inference result: airplane 89.85%, ship 5.64%, bird 2.11%. Remind students the sample is held out and that a single success is a sanity check, not a benchmark.
-->

---

## Inference pipeline and preprocessing parity

```text
1. open image as RGB          5. add batch axis: (1, 3, 32, 32)
2. resize to 32 × 32          6. move to device
3. ToTensor: HWC → CHW, /255  7. model.eval() + torch.no_grad()
4. Normalize(mean, std)       8. softmax → top-k
```

| Pitfall | Effect | Guard |
|---|---|---|
| Forgot resize or channel order | shape error or nonsense | reuse the training transform |
| Different mean/std | silent accuracy drop | store normalization in the checkpoint |
| Forgot batch axis | expected 4-D input | `.unsqueeze(0)` |
| Forgot `eval()` | Dropout stays active | call `model.eval()` |
| Confidence treated as truth | overconfident errors ship | calibrate; consider abstention |

- An **abstention rule** ("if top-1 probability < threshold, ask a human") trades coverage for reliability; choose the threshold on validation, not test.

<!--
Speaker notes (1:26:00–1:29:30). Walk the eight steps and the pitfalls table. Emphasise silent failures: normalization mismatch and forgetting eval. Introduce abstention as a design trade-off and state that the threshold is chosen on validation.
-->

---

<!-- _class: dense -->

## Lab checkpoints and troubleshooting

**Checkpoints**

1. Run Demo 2 top to bottom; confirm **666,538** parameters and test accuracy **77.66%**.
2. Read the confusion matrix and name the largest mistake (**dog → cat, 143**).
3. Inspect the misclassified gallery and write two hypotheses for errors.
4. Capture `features[3]` and `features[11]`; confirm both activation shapes.
5. Save, reload, verify identical predictions, and infer `sample_image.jpg`.

| What you see | Usual explanation | First thing to try |
|---|---|---|
| Model stuck near chance | outputs and labels misaligned | print ten logits; check `zero_grad` and `step` |
| Four-dimensional input error | missing batch or channel axis | NCHW layout; `unsqueeze(0)` |
| Linear layer size error | flatten width mismatch | channels × height × width |
| GPU memory error | mini-batch too large | halve the batch size |
| Val loss climbs, train falls | memorising training split | more augmentation; stop earlier |

<!--
Speaker notes (1:29:30–1:33:30). Walk the five checkpoints students should reach, then the troubleshooting table. Ask which checkpoint is hardest and which error is most common. Remind students that Exercise 3 and the assignment reuse this checkpoint.
-->

---

<!-- _class: dense -->

## Common misconceptions

| Myth | Reality |
|---|---|
| "High training accuracy means a good model." | What matters is validation and test accuracy on unseen data; memorising the training set is not generalisation. |
| "A high-confidence prediction is a correct prediction." | Softmax scores are often poorly calibrated; the most confident errors are bird → frog at 100% and truck → bird at 99.8%. |
| "Test accuracy is enough." | Cat recall is 0.575 versus ship 0.897; per-class metrics and the confusion matrix reveal what accuracy hides. |
| "Use the test set to pick the best epoch." | That makes the test estimate optimistic. Select on validation; touch test once. |
| "Feature maps explain the prediction." | They show filter responses, not causes or calibrated class evidence. |
| "The model needs a pretrained backbone." | This model is trained from scratch and reaches 77.66%; transfer learning is an option, not a requirement. |

<!--
Speaker notes (1:33:30–1:36:30). Ask students to correct each myth before revealing. Use the actual numbers: cat recall 0.575, ship 0.897, bird-to-frog 100%. Reinforce validation-only selection and the caution about feature maps.
-->

---

## Key takeaways

- **Split honestly:** 45,000 train / 5,000 validation / 10,000 test; augment only training; touch test once.
- **Train with discipline:** `model.train()`, `zero_grad`, forward, loss, `backward`, `step`; evaluate with `eval()` and `no_grad()`.
- **Evaluate beyond accuracy:** confusion matrix, per-class precision/recall/F1, and confident errors.
- **Visualise cautiously:** filters and feature maps are diagnostic evidence, not proof.
- **Ship reproducibly:** save `state_dict` + metadata, verify the reload, match preprocessing at inference.
- **This week's result:** 666,538 parameters · 77.66% test accuracy · 2.55 MiB checkpoint · export-ready for Week 8.

> **Week 6 takeaway:** A CNN learns compact, reusable feature detectors and composes them layer by layer into a hierarchy that maps pixels to class scores.

<!--
Speaker notes (1:36:30–1:40:00). Recite the takeaway with the class. Ask students to name one number they can now defend with evidence. Preview the assignment and Week 7.
-->

---

<!-- _class: compact -->

## Homework, assignment, and Week 7

**Before Week 7, Session 1**

- **Exercise 3 (~35 min):** evaluate the checkpoint, build the confusion matrix, find the top confused pairs, compute per-class recall, capture feature maps, and infer on `sample_image.jpg`.
- **Assignment — Train, evaluate, and explain a CIFAR-10 CNN (20 points):** training/validation loop, test accuracy + confusion matrix, error analysis with misclassified examples, feature-map visualisation, save/load + single-image inference, and a 400–600 word report with a **"Tools used"** disclosure. Rubric in `assignment/`.
- **Keep:** `cifar10_cnn.pth` and your metrics JSON — Week 8 exports this checkpoint.

**Next — Week 7: Edge AI & Hardware Foundations**

Cloud vs edge; latency, bandwidth, privacy, power; CPU vs GPU vs NPU; the SG2002 (1 TOPS INT8, 256 MiB) and LicheeRV Nano; deployment pipeline and benchmark planning.

<!--
Speaker notes (1:40:00–1:45:00). Assign Exercise 3 (about 35 minutes) and the 20-point assignment, due before Week 7 Session 1. Walk the deliverable list briefly and point to the rubric. Tell students to keep the checkpoint and metrics JSON for Week 8. Preview Week 7: edge constraints, NPU hardware, SG2002 and LicheeRV Nano.
-->
