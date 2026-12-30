# Week 6 Quiz — Answer Key

**Course:** From Scratch to Edge AI (12 weeks)
**Week:** 6 of 12
**Total:** 30 points
**Instructor use only.** Do not distribute before the quiz.

All formulas used below appear on the formula sheet in `quiz.md`. The mapping table at the end lists each item's learning objective(s) and points. Where a sub-part is worth 1 or 2 points, the item total is still an integer; record fractional marks only within an item, then report the item total.

## Quick answers — Part A

| Item | A1 | A2 | A3 | A4 | A5 | A6 | A7 | A8 | A9 | A10 |
|---|---|---|---|---|---|---|---|---|---|---|
| Answer | A | C | D | B | C | D | C | D | A | C |

---

## Part A — Answer explanations (10 × 1 point)

### A1 — A (LO1, 1 point)

**Working.** NumPy and Pillow store colour images as **HWC**: `(height, width, channels)` = `(32, 32, 3)`. CHW `(3, 32, 32)` is the PyTorch tensor layout produced by `ToTensor`; it is not what `np.asarray(PIL_image)` returns.

**Distractors.** B is the CHW layout after conversion. C is a transposed layout that matches neither convention. D flattens the image, losing the 2-D grid.

### A2 — C (LO1, 1 point)

**Why C.** Normalization subtracts a channel mean and divides by a channel standard deviation. For CIFAR-10 the constants are the training-set statistics `mean=(0.4914, 0.4822, 0.4465)` and `std=(0.2470, 0.2435, 0.2616)`. The same constants must be used at inference.

**Distractors.** A uses per-image statistics, so training and inference would see inconsistent scales. B leaks the test set into preprocessing and contaminates the accuracy estimate. D is wrong: skipping normalization at inference shifts the input distribution and silently degrades accuracy.

### A3 — D (LO2, 1 point)

**Why D.** A convolution reuses the same small filter at every spatial position, so its parameter count depends on `Cin`, `Cout`, and the kernel size, not on the image area. The first 3×3 convolution from 3 to 32 channels needs 896 parameters, versus 1,573,376 for the first layer of a 3,072→512 MLP.

**Distractors.** A and B do not explain the magnitude. C is false: the bias is included (`+ Cout`). D is the weight-sharing principle.

### A4 — B (LO3, 1 point)

**Working.** `output = floor((64 + 2×2 − 5) / 2) + 1 = floor(63 / 2) + 1 = 31 + 1 = 32` → **32×32**.

**Distractors.** A (31) forgets the final `+ 1`. C (33) does not apply floor correctly or mis-adds. D (64) ignores stride and kernel.

### A5 — C (LO3, 1 point)

**Working.** `weights = Cout × Cin × k × k = 16 × 3 × 5 × 5 = 16 × 3 × 25 = 1,200`; `bias = 16`; total `= 1,216`.

**Distractors.** A (1,200) omits the bias. B (1,225) is `5 × 5 × 7²` or another arithmetic slip. D (400) ignores the input channels or kernel area.

### A6 — D (LO4, 1 point)

**Why D.** Max pooling takes the maximum over each window; it has no learnable weights. It keeps the strongest response and reduces spatial size; it does not change the channel count.

**Distractors.** A is false: pooling has zero parameters. B describes average pooling. C is false: a 2×2 max pool with stride 2 halves height and width, not channels.

### A7 — C (LO4, 1 point)

**Working.** Flatten unrolls `C × H × W = 128 × 4 × 4 = 2,048`, so the sample shape is `(1, 2048)`.

**Distractors.** A is the channel count alone. B is `128 × 4`. D is `128 × 4 × 4 × 2` or a different configuration; the verified CIFAR-10 CNN flattens to 2,048.

### A8 — D (LO5, 1 point)

**Why D.** Evaluation/validation calls `model.eval()` to disable Dropout and uses `torch.no_grad()` to avoid building a graph. Training calls `model.train()` and needs gradients.

**Distractors.** A, B, and C each mix up one of the two settings: gradients on during validation, train mode during validation, or both.

### A9 — A (LO6, 1 point)

**Working.** Recall = true positives / all true class samples = `conf[cat, cat] / row sum = 575 / 1,000 = 0.575`.

**Distractors.** B (0.673) is precision: `575 / 854 ≈ 0.673` (the predicted-as-cat column sums to 854). C (0.854) is the column sum divided by 1,000. D (0.143) is the dog → cat cell count divided by 1,000.

### A10 — C (LO7, 1 point)

**Why C.** A feature map is one filter's activation grid. A bright region means the filter's pattern matched strongly there; it is not calibrated class confidence, a segmentation label, or an error indicator.

**Distractors.** A confuses activation with calibrated probability. B confuses an activation map with pixel labels. D is unrelated. Class-specific localisation would need Grad-CAM or similar methods.

---

## Part B — Short answer (5 × 2 points)

### B1 — Normalization mismatch (LO1, LO8, 2 points)

**Model answer.** The model receives inputs standardized with the wrong mean and standard deviation: `(x − 0.5) / 0.5` instead of `(x − mean) / std`. The activations shift off the distribution the weights were trained on, so accuracy can drop sharply — and no exception is raised, because the shape and dtype are still valid. This is a silent failure. The checkpoint prevents it by storing `normalization` with the CIFAR-10 mean and std (and the preprocessing description); the inference code should load those values and apply the same transform used for validation/test.

**Marking.** 2 points: explains the input/activation shift and silent accuracy drop (1); explains storing and reusing normalization metadata from the checkpoint (1). Give 1 point if only the mismatch is described without the fix.

### B2 — Parameters and weight sharing (LO2, LO3, 2 points)

**Model answer.**
(a) `parameters = Cout × Cin × k × k + Cout = 32 × 16 × 3 × 3 + 32 = 32 × 16 × 9 + 32 = 4,608 + 32 = 4,640`.
(b) The same 3×3 filter for each input–output channel pair is applied at every spatial position, so each output channel needs only `Cin × k × k` weights plus one bias, independent of image height and width. A 64×64 input changes the output spatial size and the number of activations, not the weight count.

**Marking.** 1 point for 4,640 with arithmetic; 1 point for weight sharing / independence from image size.

### B3 — Receptive field and hierarchy (LO4, LO7, 2 points)

**Model answer.** The receptive field is the region of the original input that can affect one activation. Stacked 3×3 convolutions grow it: two cover a 5×5 region, three cover 7×7, and pooling enlarges it further. Deeper maps usually have lower spatial resolution because pooling or strided convolutions downsample height and width; they have more channels because each layer learns more filters to represent complex combinations. This trades precise location for more abstract, larger-context evidence.

**Marking.** 1 point for defining receptive field and growth; 1 point for the resolution-down/channels-up rationale.

### B4 — Augmentation and evaluation discipline (LO5, 2 points)

**Model answer.** Augmentation only on the training split teaches invariance (for example, to shifts and mirroring) without changing the distribution used to measure generalisation. If validation or test images were randomly augmented, the metric would be noisy and not comparable across epochs. `model.eval()` disables Dropout (and switches layers to evaluation behaviour); `torch.no_grad()` disables gradient tracking, saving memory and time and ensuring no parameter updates.

**Marking.** 1 point for training-only augmentation and its rationale; 1 point for both `eval()` and `no_grad()` with correct purposes.

### B5 — Reading confusion-matrix directions (LO6, 2 points)

**Model answer.**
(a) `dog → cat = 143` counts true dogs predicted as cat. `cat → dog = 105` counts true cats predicted as dog.
(b) `dog → cat` adds false positives to the cat class, so it hurts **cat precision** most directly. `cat → dog` removes true cats from the cat predictions, so it hurts **cat recall** most directly. (Equivalently, dog→cat hurts dog recall and cat→dog hurts dog precision.)

**Marking.** 1 point for correct interpretation of both cells; 1 point for mapping to cat precision and cat recall correctly. Accept the equivalent dog-side statements if clearly labelled.

---

## Part C — Applied calculations (2 × 5 points)

### C1 — Convolution arithmetic and shapes (LO3, LO4, 5 points)

**Input:** `(1, 3, 64, 64)`.

**(a) Output spatial sizes (2 points).**
- Conv1: kernel 3, padding 1, stride 2:
  `(64 + 2×1 − 3) // 2 + 1 = 63 // 2 + 1 = 31 + 1 = 32` → **32×32** (16 channels).
- Conv2: kernel 5, padding 0, stride 1, applied to 32×32:
  `(32 + 0 − 5) // 1 + 1 = 27 + 1 = 28` → **28×28** (32 channels).

**(b) Parameter counts (2 points).**
- Conv1: `16 × 3 × 3 × 3 + 16 = 16 × 27 + 16 = 432 + 16 = 448`.
- Conv2: `32 × 16 × 5 × 5 + 32 = 32 × 16 × 25 + 32 = 12,800 + 32 = 12,832`.

**(c) Output tensor shape (1 point).** Batch size 1, 32 channels, 28×28 → **`(1, 32, 28, 28)`**.

**Marking.** (a) 2 points: 1 for each correct size with substitution. (b) 2 points: 1 per layer, arithmetic must include bias. (c) 1 point. Deduct 0.5 within a part if arithmetic is right but a unit/label is missing; do not double-penalise a correct answer in (c) that follows from (a)/(b).

### C2 — Reading a confusion matrix (LO6, 5 points)

**Matrix.** Rows: true good (800), scratch (150), missing clip (50). Columns: predicted good, scratch, missing clip.

**(a) Accuracy (1 point).** Correct = `760 + 120 + 48 = 928`. Accuracy = `928 / 1,000 = 0.928 = 92.8%`.

**(b) Scratch recall and precision (2 points).**
- Recall = `120 / 150 = 0.80` (80.0%). (TP = 120; all true scratch = 150.)
- Precision = `120 / (30 + 120 + 0) = 120 / 150 = 0.80` (80.0%). (TP = 120; predicted-as-scratch column = 30 + 120 + 0 = 150.)

**(c) Lowest precision (1 point).**
- good: `760 / (760 + 20 + 2) = 760 / 782 ≈ 0.9719`
- scratch: `120 / 150 = 0.80`
- missing clip: `48 / (10 + 10 + 48) = 48 / 68 ≈ 0.7059` → **missing clip**, about **70.6%**.

**(d) Priority (1 point).** A defensible answer names a specific cell and links it to cost. Example: if a missed missing-clip is the most expensive error, prioritise reducing the 2 false negatives in the true missing-clip → predicted good cell (and keep monitoring 0 → scratch), for example with more missing-clip training images or class weighting; the 20 false positives (10 good + 10 scratch predicted missing) mostly cost extra manual inspection. Alternative: if scratch defects also reach customers, target the 20 scratch → good errors first. Full credit requires naming the cell(s) and the cost reasoning, not just "improve accuracy".

**Marking.** (a) 1 point. (b) 2 points: 1 per metric with numerator and denominator. (c) 1 point for the class and value (accept 0.706 / 70.6%). (d) 1 point for a specific cell plus cost-aware rationale; accept either priority if reasoned. Do not accept a vague "get more data" without naming a cell.

---

## LO → item → points map

| LO | Items | Points | Notes |
|---|---|---:|---|
| LO1 — images as tensors, layouts, normalization | A1 (1), A2 (1), B1 (1 of 2) | 3 | B1 also touches LO8 |
| LO2 — MLP inefficiency, locality/weight sharing/hierarchy | A3 (1), B2 (1 of 2) | 2 | B2 also touches LO3 |
| LO3 — convolution, stride, padding, output size, parameters | A4 (1), A5 (1), B2 (1 of 2), C1 (3 of 5) | 6 | C1 also touches LO4 |
| LO4 — pooling, flatten, head, shapes | A6 (1), A7 (1), B3 (1 of 2), C1 (2 of 5) | 5 | |
| LO5 — training/validation/test discipline, augmentation | A8 (1), B4 (1 of 2) | 2 | |
| LO6 — accuracy, confusion matrix, per-class metrics | A9 (1), B5 (2), C2 (5) | 8 | |
| LO7 — filters and feature maps, cautious interpretation | A10 (1), B3 (1 of 2) | 2 | |
| LO8 — save/load/inference, preprocessing, export | B1 (1 of 2), B4 (1 of 2) | 2 | Assignment assesses LO8 in depth |
| **Total** | **10 MCQs + 5 short + 2 applied** | **30** | |

LO coverage check: all eight LOs appear. LO1–LO7 each have at least one item; LO8 appears in B1 and B4 and is assessed in depth by the assignment (save/load + inference + checkpoint metadata).

## Marking guidance

- **Part A:** 1 point per correct letter; no partial credit. Wrong letter or blank = 0.
- **Part B:** 2 points per item. Award 1 point for a partially correct answer that names the right concept but misses a required link; 0 for an answer that is wrong or blank.
- **Part C:** Follow the point splits in each solution. Full credit requires the formula, the substitution, and the final answer; a correct final answer with no working receives at most half of that sub-part. Carry full precision; accept rounded answers within ±0.001 or ±0.1 percentage point.
- **Units and labels:** deduct 0.5 within a sub-part (not below 0) for missing units/percent signs or for mixing MB/MiB (not applicable here). Accuracy may be written as a fraction or percentage if clearly labelled.
- **Rounding:** C2 precision values are 0.972, 0.800, 0.706; accept 0.97, 0.80, 0.71 only if the class ranking and arithmetic are clear. C1 outputs are integers.
- **Ambiguity:** no item depends on exact ties or ambiguous rounding. If a student gives an equivalent correct statement (for example, B5 phrased on the dog side), award the point if it is explicitly labelled.

## Common errors to watch for

| Error | Items | Feedback |
|---|---|---|
| Omitting the bias `+ Cout` in convolution parameters | A5, B2, C1 | Mark wrong for that numeric part; remind that each output channel has one bias. |
| Forgetting the final `+ 1` or using true division instead of floor | A4, C1 | Show `floor(...) + 1`; stride 2 on 63 gives 31. |
| Reading confusion-matrix columns as true classes | A9, B5, C2 | Rows are true; columns are predicted. Recall uses the row; precision uses the column. |
| Confusing precision and recall | A9, B5, C2 | Cat recall 575/1000; cat precision 575/854. |
| Treating feature-map brightness as class confidence | A10 | It is a filter response, not a calibrated probability. |
| Saying pooling has learnable weights | A6 | Pooling is a fixed reduction with zero parameters. |
| Using test images for normalization, calibration, or model selection | A2, B1, B4 | Test stays held out; training statistics only. |
| Calling `model.eval()` unnecessary after `load_state_dict` | B4 | Loading weights does not change the train/eval flag; Dropout stays active without `eval()`. |
