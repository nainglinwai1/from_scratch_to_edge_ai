# Week 5 Quiz — Answer Key

**Course:** From Scratch to Edge AI (12 weeks)
**Week:** 5 of 12
**Total:** 30 points
**Instructor use only.** Do not distribute before the quiz.

All formulas used below appear on the formula sheet in `quiz.md`. The mapping
table at the end lists each item’s learning objective(s) and points. Where a
sub-part is worth 0.5, the item total is still an integer; record fractional marks
only within an item, then report the item total.

**Verification.** All numerical answers were checked with Python 3.12,
PyTorch 2.13.0, and NumPy 1.26.4: tensor shape and dtype, broadcast result shape,
autograd gradient and accumulation, `nn.Linear` parameter counts, `DataLoader`
batch arithmetic, and confusion-matrix accuracy and per-class accuracy. The
matrix questions use no rounding ties.

## Quick answers — Part A

| Item | A1 | A2 | A3 | A4 | A5 | A6 | A7 | A8 | A9 | A10 |
|---|---|---|---|---|---|---|---|---|---|---|
| Answer | C | C | A | D | A | C | D | B | C | D |

---

## Part A — Answer explanations (10 × 1 point)

### A1 — C (LO1, 1 point)

**Working.** `[[1, 2], [3, 4]]` is a 2×2 nested list; all four literals are
integers, so the dtype is `torch.int64` and the shape is `(2, 2)`.

**Distractors.** A is the dtype you would get from decimals such as `1.0`; B
confuses shape with a flattened `(4,)` tensor; D is a boolean tensor.

### A2 — C (LO2, 1 point)

**Working.** Align from the right: `(2, 1, 3)` and `(1, 4, 1)` pair as `2 vs 1`,
`1 vs 4`, and `3 vs 1`. Each pair takes the non-1 size, giving `(2, 4, 3)`.

**Distractors.** A and B copy one input shape; D applies broadcasting to the
first two dimensions only and ignores the third.

### A3 — A (LO3, 1 point)

**Working.** `y = x³`; at `x = 2`, `y = 8`. The derivative is `3x²`, so at
`x = 2`, `x.grad = 3 × 4 = 12.0`.

**Distractors.** B (`6.0`) is `3x` at `x = 2`; C (`8.0`) is `y` itself; D
(`4.0`) is `x²`.

### A4 — D (LO4, 1 point)

**Working.** `nn.Linear(in_features, out_features)` has
`in_features × out_features + out_features` parameters with default bias:
`128 × 64 + 64 = 8,192 + 64 = 8,256`.

**Distractors.** A (`8,192`) omits the 64 biases; B (`8,320`) adds 128 instead of
64; C (`64`) is only the output width.

### A5 — A (LO6, 1 point)

**Working.** For each batch: clear gradients, forward, compute loss, backpropagate,
update weights.

**Distractors.** B calls `step()` before `backward()`, so the update has no current
gradient; C also calls `step()` before `backward()` and only clears gradients at the
end, so the weights never update; D clears gradients between `backward()` and
`step()`, erasing the update.

### A6 — C (LO6, 1 point)

**Why C.** `nn.CrossEntropyLoss` expects raw logits of shape `(N, C)` and integer
class labels of shape `(N,)` with dtype `torch.int64`. It applies log-softmax and
negative log-likelihood internally.

**Distractors.** A and D pass probabilities, double-normalizing if softmax was
already applied; B accepts logits but expects one-hot float labels, which this
loss does not take.

### A7 — D (LO5, 1 point)

**Working.** With `drop_last=False`, the number of batches is
`ceil(60,000 / 64) = ceil(937.5) = 938`. The first 937 batches hold `937 × 64 =
59,968` images, leaving `60,000 − 59,968 = 32` images in the final batch.

**Distractors.** A rounds down; B assumes a full final batch; C adds an extra
batch and misstates the remainder.

### A8 — B (LO7, 1 point)

**Working.** The diagonal is `8 + 9 + 7 = 24`; total `10 + 10 + 10 = 30`;
accuracy `24 / 30 = 0.80 = 80.00%`.

**Distractors.** A (`70%`) is the weakest class’s per-class accuracy; C (`75%`)
and D (`90%`) are arithmetic slips or a single class’s accuracy.

### A9 — C (LO7, 1 point)

**Why C.** `state_dict` is a portable mapping of parameter tensors keyed by layer
name; you reconstruct the same class, load with `map_location="cpu"` and
`weights_only=True`, call `load_state_dict`, and switch to `eval()`.

**Distractors.** A pickles the model object and skips reconstructing the class;
`weights_only=True` is designed to avoid such arbitrary objects. B discards the
weights. D cannot recreate trained weights from a seed alone (the seed initializes
the model, not the learned values).

### A10 — D (LO8, 1 point)

**Why D.** Flattening maps a 2-D image to a vector, so neighboring pixels become
unrelated positions; a one-pixel shift changes the input coordinates, and every
pixel connects densely to every hidden unit (`fc1` holds 100,480 / 109,386 = 91.86%
of `MNISTMLP`’s parameters, including its 128 biases). Convolutions preserve spatial layout with local receptive fields and
weight sharing.

**Distractors.** A reverses the real problem: a dense flattened layer makes models
larger, not too small. B and C are false: grayscale images and cross-entropy work
fine with flattened inputs.

---

## Part B — Model answers and grading guidance (5 × 2 points)

### B1 — `.reshape()` versus `.view()` (LO2; 2 points)

**Model answer.**

- Both change a tensor’s shape while preserving the number of elements. `view`
  only works when the requested shape is compatible with the tensor’s existing
  memory layout (strides); it shares storage and does not copy. `reshape` checks
  the layout and returns a view when possible, or copies to a compatible layout
  when necessary.
- `m.T` is a transpose; it changes the logical axes without moving data, so it is
  **non-contiguous**. `m.T.view(12)` therefore fails with a `RuntimeError`.
- Two fixes: `m.T.reshape(12)` or `m.T.contiguous().view(12)`. For
  `m = torch.arange(12).reshape(3, 4)`, both produce
  `[0, 4, 8, 1, 5, 9, 2, 6, 10, 3, 7, 11]`.

**Grading guidance.**

- **2 points:** explains the contiguity/copy distinction and correctly identifies
  the non-contiguous transpose; gives both fixes (`reshape` or `contiguous().view`).
- **1 point:** says “reshape copies, view does not” without the contiguity reason;
  or identifies the transpose problem but gives only one fix.
- **0 points:** claims they are identical, or that `view` always fails after any
  operation.

### B2 — `backward()`, accumulation, and `zero_grad()` (LO3; 2 points)

**Model answer.**

- `loss.backward()` walks the computational graph recorded during the forward
  pass, applies the chain rule, and adds each parameter’s derivative into its
  `.grad` attribute. The parameter tensors are the leaves; the loss must be a
  scalar.
- PyTorch **accumulates** gradients by default: each `backward()` adds to the
  existing `.grad` rather than replacing it. This is useful for gradient
  accumulation, but in a standard training loop it is a hazard.
- `optimizer.zero_grad()` clears every managed parameter’s `.grad` before the next
  backward pass, so each update uses only the current batch’s gradient.
- If `zero_grad()` is omitted, `.grad` is the sum of gradients from all batches so
  far (and repeated epochs); the effective step grows and the update direction
  reflects stale data. If placed between `backward()` and `step()`, the gradients
  are erased before the update and the weights do not change.

**Grading guidance.**

- **2 points:** explains graph/chain rule, accumulation, and the purpose of
  `zero_grad()`; correctly states the consequence of omitting it or placing it
  after backward.
- **1 point:** explains accumulation and `zero_grad()` but not what `backward()`
  computes; or misses one consequence.
- **0 points:** says `backward()` resets gradients, or that `zero_grad()` is
  unnecessary because the optimizer clears them automatically.

### B3 — Held-out evaluation, `eval()`, and `no_grad()` (LO7; 2 points)

**Model answer.**

- The test set estimates performance on unseen data. Choosing epochs, learning
  rates, or architectures by test accuracy leaks test information into the model
  selection; the reported score becomes optimistic. Use a validation split from
  the training data for choices, and evaluate the held-out test set once at the
  end.
- `model.eval()` switches layers with training-specific behavior (dropout, batch
  normalization) to inference behavior. It does **not** disable gradients.
- `torch.no_grad()` disables graph recording during the forward pass, reducing
  memory and time and ensuring no gradients are tracked. It does **not** change
  layer behavior.
- Both are needed: `eval()` gives the right layer behavior; `no_grad()` avoids
  building a graph. Without `no_grad()`, accuracy is usually still correct but
  memory and time are wasted; without `eval()`, dropout/batch normalization can
  make predictions noisy or biased.

**Grading guidance.**

- **2 points:** explains leakage and validation split; correctly separates the two
  switches and why both are used.
- **1 point:** covers leakage or the switches, but not both; or swaps the roles of
  `eval()` and `no_grad()`.
- **0 points:** says to tune on the test set, or that `eval()` disables gradients.

### B4 — Saving and loading a checkpoint (LO7; 2 points)

**Model answer.**

- `model.state_dict()` is an ordered dictionary mapping each parameter (and
  buffer) name, such as `fc1.weight` and `fc1.bias`, to its tensor. It contains
  the learned values but not the Python class or `forward` code.
- Save the `state_dict` plus metadata (architecture name, seed, test accuracy,
  preprocessing constants, versions) instead of pickling the model object. A
  pickled object records a class/module path, can break when code moves, and is
  unsafe with untrusted files; `state_dict` is portable and works with
  `weights_only=True`.
- To load: instantiate the same model class, `torch.load(path,
  map_location="cpu", weights_only=True)`, `model.load_state_dict(ckpt["state_dict"])`,
  move to the device, and call `model.eval()`. Verify outputs on a small batch.
- To resume training exactly, also save `optimizer.state_dict()` (for Adam, its
  running estimates), the epoch number, and the train/eval mode; the random
  generator state if exact continuation of shuffling is required.

**Grading guidance.**

- **2 points:** identifies `state_dict` contents; explains why it plus metadata is
  preferred; gives the load steps; names optimizer state and epoch for resuming.
- **1 point:** one of the four elements missing or vague (for example, knows to
  save weights but not why not the model object; or omits optimizer state).
- **0 points:** says `torch.save(model)` is best, or describes saving only the
  accuracy or hyperparameters.

### B5 — Normalization and preprocessing parity (LO5; 2 points)

**Model answer.**

- `ToTensor()` scales pixels to `[0, 1]`; `Normalize((0.1307,), (0.3081,))`
  subtracts the training mean and divides by the training standard deviation.
  This centers inputs near zero with unit scale, improving gradient conditioning
  and training stability, and matches the distribution the weights were trained
  on. After normalization the observed range is `[−0.4242, 2.8215]`.
- If inference omits `Normalize` (or uses a different mean/std, resize, color
  order, or `ToTensor` pipeline), the model receives inputs from a shifted
  distribution. Activations and logits move off-distribution; accuracy can drop
  sharply even though the weights are unchanged.
- Prevent it by defining the transform once in a shared module or class, reusing
  the exact same object for training, validation, test, and inference, storing the
  constants and resize in the checkpoint metadata or model card, and running a
  known-sample sanity check at deployment.

**Grading guidance.**

- **2 points:** explains centering/scaling and training consistency; describes the
  distribution shift consequence; gives at least one concrete prevention measure.
- **1 point:** explains normalization but not the mismatch, or the mismatch but
  not why normalization is used.
- **0 points:** says normalization is cosmetic, or that the model “fixes” the
  preprocessing automatically.

---

## Part C — Worked solutions and marking (2 × 5 points)

### C1 — Shapes, parameters, and one gradient (LO4; secondary LO3; 5 points)

**Given network:** `Flatten → Linear(784, 128) → ReLU → Linear(128, 64) → ReLU →
Linear(64, 10)`, batch of 32 images of shape `(32, 1, 28, 28)`.

**(a) Total parameters (2 points).**

`nn.Linear(a, b)` with bias has `a × b + b` parameters.

| Layer | Arithmetic | Parameters |
|---|---|---:|
| `fc1` | `784 × 128 + 128 = 100,352 + 128` | `100,480` |
| `fc2` | `128 × 64 + 64 = 8,192 + 64` | `8,256` |
| `fc3` | `64 × 10 + 10 = 640 + 10` | `650` |

Total: `100,480 + 8,256 + 650 = **109,386**` parameters. `Flatten` and `ReLU`
have none.

**Marking.** 2 points: 1 point for correct values for `fc1` and `fc2`; 1 point for
`fc3` and the correct total. A missing bias in one layer costs the corresponding
sub-point; a correct method with a small arithmetic slip may retain the method
point.

**(b) Forward shapes and labels (1 point).**

`input (32, 1, 28, 28) → flatten (32, 784) → fc1 (32, 128) → ReLU (32, 128) →
fc2 (32, 64) → ReLU (32, 64) → fc3 logits (32, 10)`.
Labels must have shape `(32,)` and dtype `torch.int64` (values 0–9).

**Marking.** 1 point: all four shapes and label shape/dtype correct. Deduct 0.5
for a wrong shape or dtype; the item is rounded to the nearest 0.5 within the
item.

**(c) Autograd (2 points).**

`y = x² + 5x` at `x = 2.0`, with `dy/dx = 2x + 5` (power rule and constant
multiple).

- (i) `y = 2² + 5 × 2 = 4 + 10 = 14.0`.
- (ii) `x.grad = 2 × 2 + 5 = 9.0` after the first backward.
- (iii) With `y` recomputed, the second backward adds another `9.0` because gradients
  accumulate, so `x.grad = 18.0`. (Passing `retain_graph=True` on the first call also
  gives `18.0`.) Calling `y.backward()` twice on the original graph **without**
  `retain_graph=True` raises `RuntimeError: Trying to backward through the graph a
  second time` in PyTorch 2.13.

**Marking.** 2 points: 1 for `y = 14.0` and `dy/dx = 9.0`; 1 for part (iii). Award
the part-(iii) point for either (a) `18.0` with the recompute / `retain_graph=True`
condition stated, or (b) correctly reporting the `RuntimeError` for a same-graph
second backward and giving `18.0` when the forward pass is recomputed (or
`retain_graph=True`). If a student writes only `18.0` with no condition, award 0.5
for part (iii). A response of `9.0` for part (iii) shows the accumulation
misconception and earns 0 for that part.

### C2 — Loop order and confusion matrix (LO7; secondary LO6; 5 points)

**(a) Training-loop order (2 points).**

The given sequence is wrong, and the weights do not update. Correct order:

```text
optimizer.zero_grad() → forward → loss → loss.backward() → optimizer.step()
```

Faults in the given sequence: `step()` runs before `backward()`, so it cannot use
the current batch’s gradients. On the first iteration no gradients exist yet
(`grad is None`), so no update occurs; `zero_grad()` at the end then clears the
gradients that `backward()` produced, so every later `step()` also sees no current
gradients. Clearing gradients at the end of an iteration is not itself a fault
(clearing at the start of the next iteration would be equivalent); here the fatal
fault is `step()` before `backward()`.

If `zero_grad()` is placed between `backward()` and `step()`, the freshly
computed gradients are erased before the update; `step()` sees no gradients and
the weights do not change.

**Marking.** 2 points: 1 point for the correct five-step order; 1 point for
identifying that `step()` before `backward()` cannot use current gradients (so the
weights do not update), and that `zero_grad()` between `backward()` and `step()`
erases the update. Do not require “zero_grad at the end” to be called a fault; a
student who correctly explains the real fault and the consequence earns the point.

**(b) Overall accuracy (1 point).**

Correct predictions = diagonal = `40 + 38 + 42 + 52 = 172`.
Total samples = `45 + 45 + 50 + 60 = 200`.
Accuracy = `172 / 200 = 0.86 = **86.00%**`.

**Marking.** 1 point for `86.00%` with diagonal and total shown. A correct
fraction `172/200` with no percentage earns the point; `43/50` is equivalent.

**(c) Per-class accuracy (1 point).**

| Class | Correct / true total | Accuracy |
|---:|---:|---:|
| 0 | `40 / 45` | `88.89%` |
| 1 | `38 / 45` | `84.44%` |
| 2 | `42 / 50` | `84.00%` |
| 3 | `52 / 60` | `86.67%` |

**Marking.** 1 point for all four values within 0.01 percentage points; 0.5 for
two or three correct; 0 if fewer. Accept fractions such as `8/9 = 88.89%`.

**(d) Weakest class and most frequent misclassification (1 point).**

- Lowest per-class accuracy: **class 2** at **84.00%**.
- Largest off-diagonal cell: **true class 3 predicted as class 2**, **5 images**.
  (No other off-diagonal cell exceeds 4.)

**Marking.** 1 point: 0.5 for class 2 (84.00%); 0.5 for `3 → 2` with count 5.
Requiring both true and predicted class; reversing the direction loses the half
point.

---

## Item → learning objective → points mapping

| Item | Format | Primary LO | Secondary LO | Points | Topic |
|---|---|---|---|---:|---|
| A1 | MCQ | LO1 | — | 1 | Tensor shape and dtype from integer literals |
| A2 | MCQ | LO2 | — | 1 | Broadcast shape `(2,1,3) + (1,4,1)` |
| A3 | MCQ | LO3 | — | 1 | Autograd gradient of `x³` at `x = 2` |
| A4 | MCQ | LO4 | — | 1 | `nn.Linear(128, 64)` parameter count |
| A5 | MCQ | LO6 | — | 1 | Order of the five training steps |
| A6 | MCQ | LO6 | — | 1 | `CrossEntropyLoss` inputs: logits and int64 labels |
| A7 | MCQ | LO5 | — | 1 | `DataLoader` batch count and final batch size |
| A8 | MCQ | LO7 | — | 1 | Accuracy from a 3-class confusion matrix |
| A9 | MCQ | LO7 | — | 1 | Checkpoint best practice |
| A10 | MCQ | LO8 | — | 1 | Limitation of flattening images for an MLP |
| B1 | Short answer | LO2 | — | 2 | `reshape` vs `view`; non-contiguous transpose |
| B2 | Short answer | LO3 | — | 2 | `backward()`, accumulation, `zero_grad()` |
| B3 | Short answer | LO7 | — | 2 | Held-out test, `eval()`, and `no_grad()` |
| B4 | Short answer | LO7 | — | 2 | `state_dict` checkpoints, loading, resuming |
| B5 | Short answer | LO5 | — | 2 | Normalization and training/inference parity |
| C1 | Applied/calculation | LO4 | LO3, LO1 | 5 | Parameter count, forward shapes, autograd |
| C2 | Applied/calculation | LO7 | LO6 | 5 | Loop order; accuracy and per-class accuracy from a confusion matrix |
| **Total** | | | | **30** | |

**Coverage by primary LO:** LO1 = 1 (A1); LO2 = 3 (A2, B1); LO3 = 3 (A3, B2);
LO4 = 6 (A4, C1); LO5 = 3 (A7, B5); LO6 = 2 (A5, A6) plus 2 points in C2(a);
LO7 = 11 (A8, A9, B3, B4, C2); LO8 = 1 (A10). All eight objectives are assessed;
LO6’s loop-order skill is assessed again inside C2(a).

## General grading notes

- **Method and final answer.** Award method marks where shown; a correct formula
  with a small arithmetic slip should retain the method mark. A correct final
  number with no working may lose a mark where the question says “show the
  arithmetic”.
- **Percentages.** Give accuracy to two decimals: `80.00%`, `86.00%`,
  `88.89%`, `84.44%`, `84.00%`, `86.67%`. Percentage points are used for
  differences, not for these absolute accuracies.
- **Rounding.** Per-class values round to two decimals; accept `0.8889` as
  equivalent to `88.89%`. No item has a tie.
- **MCQ.** Only the letter counts; no negative marking.
- **Partial credit in short answers.** Each B item is marked holistically out of
  2 using the descriptors above. Do not require exact wording; check that the
  mechanism is explained.
- **C1/C2 partial credit.** Follow the sub-part marking; record marks out of the
  5-point item total. If a student carries an arithmetic error from (a) into (b)
  or (c), apply “follow-through” only where the later method is correct.
