# Week 5 Quiz — Deep Learning with PyTorch

**Course:** From Scratch to Edge AI (12 weeks)
**Week:** 5 of 12
**Time:** 30 minutes
**Total:** 30 points
**Work mode:** Individual, closed-book

**Materials:** This question paper and a basic calculator. No notes, textbooks, or
internet access.

## Instructions

- Answer **all** questions. Part A is worth 10 points, Part B 10 points, and Part C
  10 points.
- **Part A:** Each question has exactly one correct option (A–D). Write the letter of
  the best answer.
- **Part B:** Answer in 2–5 sentences or bullet points. Use course terminology; a
  small table or labeled sketch is acceptable where it helps.
- **Part C:** Show the formula, the substitution, and the final answer. Carry full
  precision until the final rounding step.
- A formula sheet is provided below. No other formulas are required.
- Suggested pace: Part A about 6 minutes, Part B about 12 minutes, Part C about
  12 minutes.

## Learning objectives assessed

- **LO1** — Explain the NumPy-to-PyTorch mapping and create, inspect, cast, and move
  tensors with the correct shape, dtype, and device.
- **LO2** — Manipulate tensors with indexing and slicing, reshaping and transposing,
  broadcasting, and elementwise, reduction, and matrix operations.
- **LO3** — Compute gradients with autograd, explain gradient accumulation, and use
  `backward()`, `zero_grad()`, `no_grad()`, and `detach()` correctly.
- **LO4** — Build networks with `nn.Module`, `nn.Linear`, `nn.ReLU`, `nn.Flatten`, and
  `nn.Sequential`; count parameters and trace forward-pass shapes.
- **LO5** — Load image data with `torchvision` datasets and `DataLoader`, compose
  preprocessing transforms, and explain batching, shuffling, and normalization.
- **LO6** — Select a loss function and optimizer and implement the five-step training
  loop in the correct order.
- **LO7** — Evaluate a classifier honestly with `eval()`/`no_grad()`, accuracy, a
  confusion matrix, and per-class accuracy; save/load checkpoints and run
  single-image inference.
- **LO8** — Explain why flattening an image into an MLP loses spatial structure and
  how that motivates convolutional neural networks in Week 6.

## Formula sheet (provided)

```text
Parameter count
  nn.Linear(in_features, out_features) with default bias:
      parameters = in_features × out_features + out_features

Broadcasting
  Align shapes from the right. Dimensions match if equal or one is 1.
  The result uses the larger size in each dimension.

Confusion matrix (rows = true labels, columns = predicted labels)
  accuracy          = sum of diagonal / total samples
  per-class acc[i]  = cm[i, i] / sum(cm[i, :])

Calculus (needed for Part C)
  d(x^n)/dx = n x^(n-1)
  d(f + g)/dx = df/dx + dg/dx
  d(c·f)/dx = c · df/dx for a constant c

Training loop
  The five steps are: zero_grad, forward, loss, backward, step.
```

## Part A — Multiple choice (10 questions × 1 point = 10 points)

**A1.** What are the shape and dtype of `t = torch.tensor([[1, 2], [3, 4]])`?
*(1 point)*

A. shape `(2, 2)`, dtype `torch.float32`
B. shape `(4,)`, dtype `torch.int64`
C. shape `(2, 2)`, dtype `torch.int64`
D. shape `(2, 2)`, dtype `torch.bool`

**A2.** `a = torch.zeros(2, 1, 3)` and `b = torch.zeros(1, 4, 1)`. What is the shape
of `a + b`? *(1 point)*

A. `(2, 1, 3)`
B. `(1, 4, 1)`
C. `(2, 4, 3)`
D. `(2, 4, 1)`

**A3.** `x = torch.tensor(2.0, requires_grad=True)`, `y = x**3`, `y.backward()`.
What is `x.grad`? *(1 point)*

A. `12.0`
B. `6.0`
C. `8.0`
D. `4.0`

**A4.** How many parameters does `nn.Linear(128, 64)` have with its default bias?
*(1 point)*

A. `8,192`
B. `8,320`
C. `64`
D. `8,256`

**A5.** Which sequence is the correct order of the five training steps for one batch?
*(1 point)*

A. `zero_grad()` → forward → loss → `backward()` → `step()`
B. `zero_grad()` → forward → loss → `step()` → `backward()`
C. forward → loss → `step()` → `backward()` → `zero_grad()`
D. forward → loss → `backward()` → `zero_grad()` → `step()`

**A6.** Which inputs does `nn.CrossEntropyLoss` expect for a 10-class classifier?
*(1 point)*

A. probabilities of shape `(N, 10)` and one-hot float labels of shape `(N, 10)`
B. raw logits of shape `(N, 10)` and one-hot float labels of shape `(N, 10)`
C. raw logits of shape `(N, 10)` and integer class labels of shape `(N,)`
D. probabilities of shape `(N, 10)` and integer class labels of shape `(N,)`

**A7.** A training dataset has 60,000 images. A `DataLoader` uses batch size 64 and
`drop_last=False`. How many batches does it yield, and how large is the last batch?
*(1 point)*

A. 937 batches; last batch 64 images
B. 938 batches; last batch 64 images
C. 939 batches; last batch 48 images
D. 938 batches; last batch 32 images

**A8.** A 3-class classifier gives this confusion matrix (rows are true labels,
columns are predicted labels):

| true \ pred | 0 | 1 | 2 |
|---|---:|---:|---:|
| **0** | 8 | 1 | 1 |
| **1** | 0 | 9 | 1 |
| **2** | 1 | 2 | 7 |

What is the overall accuracy? *(1 point)*

A. 70.00%
B. 80.00%
C. 75.00%
D. 90.00%

**A9.** Which checkpointing practice is best? *(1 point)*

A. Call `torch.save(model)`; load it later with `weights_only=True` into a new
   variable without constructing a model class.
B. Save only the optimizer state; the weights can be recomputed by rerunning the seed.
C. Save the `state_dict` plus metadata; reconstruct the same model class; load with
   `map_location="cpu"` and `weights_only=True`; call `load_state_dict` and `eval()`.
D. Save the test accuracy and epoch; recreate the weights from the seed on load.

**A10.** What is the main limitation of flattening a 28×28 image into a 784-value
vector for an MLP? *(1 point)*

A. The model becomes too small to fit in memory.
B. The network can no longer represent grayscale images.
C. `CrossEntropyLoss` cannot be used with flattened inputs.
D. Spatial arrangement is lost: nearby pixels are no longer local, and a small shift
   changes every input coordinate.

## Part B — Short answer (5 questions × 2 points = 10 points)

**B1.** Explain the difference between `.reshape()` and `.view()` on a tensor. Why
does `m.T.view(12)` fail for a `(3, 4)` tensor `m`, and what are two correct ways to
flatten `m.T`? *(2 points)*

**B2.** Explain what `loss.backward()` does in PyTorch, why gradients accumulate in
`.grad`, and why the training loop calls `optimizer.zero_grad()` before each
`backward()`. What happens if `zero_grad()` is omitted? *(2 points)*

**B3.** Explain why the test set must stay held out and must not be used to choose the
number of epochs or learning rate. Then explain what `model.eval()` and
`torch.no_grad()` each do during evaluation, and why both are used. *(2 points)*

**B4.** A classmate wants to save a trained model for later inference. What does
`model.state_dict()` contain? Explain why saving the `state_dict` plus metadata is
preferred over saving the whole model object, how the checkpoint is loaded into a
fresh model, and what else you would save to resume training exactly. *(2 points)*

**B5.** Why does the MNIST transform normalize pixels with the training mean `0.1307`
and standard deviation `0.3081`? What happens if the inference pipeline forgets
`Normalize` (or uses a different resize or mean/std), and how can a project prevent
this mismatch? *(2 points)*

## Part C — Applied and calculation (2 questions × 5 points = 10 points)

**C1.** A network is `Flatten → Linear(784, 128) → ReLU → Linear(128, 64) → ReLU →
Linear(64, 10)`. It receives a batch of 32 MNIST images of shape `(32, 1, 28, 28)`.

(a) Compute the total number of parameters. Show the arithmetic for each linear layer.
*(2 points)*

(b) Give the shape after flatten, after the first linear layer, after the second
linear layer, and the final logits shape. State the shape and dtype that the 32
labels must have for `CrossEntropyLoss`. *(1 point)*

(c) For `x = torch.tensor(2.0, requires_grad=True)` and `y = x**2 + 5*x`:
(i) What is `y`?
(ii) What is `x.grad` after the first `y.backward()`?
(iii) The classmate recomputes `y = x**2 + 5*x` and calls `y.backward()` again without
zeroing. What is `x.grad`? What would happen if they instead called `backward()` a
second time on the first graph without `retain_graph=True`?
Show the derivative rule you use. *(2 points)*

**C2.** A 4-class model produces this confusion matrix on 200 test images (rows are
true labels, columns are predicted labels):

| true \ pred | 0 | 1 | 2 | 3 |
|---|---:|---:|---:|---:|
| **0** | 40 | 2 | 1 | 2 |
| **1** | 1 | 38 | 3 | 3 |
| **2** | 0 | 4 | 42 | 4 |
| **3** | 2 | 1 | 5 | 52 |

(a) A classmate writes the inner training loop as: forward → loss →
`optimizer.step()` → `loss.backward()` → `optimizer.zero_grad()`. Does this order
update the weights? List the faults, write the correct five-step order, and explain
what happens if `optimizer.zero_grad()` is placed between `loss.backward()` and
`optimizer.step()`. *(2 points)*

(b) Compute the overall accuracy as a percentage. *(1 point)*

(c) Compute the per-class accuracy for classes 0, 1, 2, and 3, to two decimal places.
*(1 point)*

(d) Which class has the lowest per-class accuracy, and which specific misclassification
is most frequent? Give the true class, predicted class, and count. *(1 point)*

**End of quiz.**
