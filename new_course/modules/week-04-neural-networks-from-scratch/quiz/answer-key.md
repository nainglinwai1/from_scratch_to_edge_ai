# Week 4 Quiz — Answer Key

**Course:** From Scratch to Edge AI (12 weeks)
**Week:** 4 of 12
**Total:** 30 points
**Instructor use only.** Do not distribute before the quiz.

All formulas used below appear on the formula sheet in `quiz.md`. Every numerical
answer was computed with NumPy 1.26.4 (see the verification note at the end). The
mapping table at the end lists each item's learning objective(s) and points.

## Quick answers — Part A

| Item | A1 | A2 | A3 | A4 | A5 | A6 | A7 | A8 | A9 | A10 |
|---|---|---|---|---|---|---|---|---|---|---|
| Answer | B | B | A | C | B | D | C | B | B | B |

---

## Part A — Answer explanations (10 × 1 point)

### A1 — B (LO1, 1 point)

**Working.** `z = w · x + b = 0.5(2.0) + 0.3(−1.0) + (−0.1) = 1.0 − 0.3 − 0.1 = 0.6`.

**Distractors.** C (1.2) adds the second term instead of subtracting: `1.0 + 0.3 − 0.1`.
A (0.4) treats the bias as `−0.3` or misplaces a sign. D (1.4) adds both the second term
and the bias magnitude: `1.0 + 0.3 + 0.1`. The most common error is a sign slip on a
negative input times a positive weight.

### A2 — B (LO2, 1 point)

**Working.** `σ(0) = 0.5`; `σ'(z) = σ(z)(1 − σ(z))`; `σ'(0) = 0.5 × 0.5 = 0.25`. This is
the maximum slope of the sigmoid.

**Distractors.** C (0.5) is the output value `σ(0)`, not the derivative. A (0.0) is the
derivative at saturation (for large `|z|`). D (1.0) is the maximum slope of tanh at zero,
not sigmoid.

### A3 — A (LO2, 1 point)

**Why A.** Without activations each layer is affine: `Z = X W + b`. Composing two gives
`(X W1 + b1) W2 + b2 = X(W1 W2) + (b1 W2 + b2)`, another affine map. By induction, any
number of linear layers collapses to one `X W + b`.

**Distractors.** B confuses matrix multiplication (a linear operation) with non-linearity.
C is false unless the composed matrix happens to be the identity. D describes a piecewise-
linear function, which requires non-linear activations such as ReLU between layers.

### A4 — C (LO3, 1 point)

**Working.** `n_in × n_out + n_out = 6 × 9 + 9 = 54 + 9 = 63`.

**Distractors.** A (54) omits the 9 biases. B (60) and D (69) come from arithmetic slips
or adding only part of the bias vector. Every neuron in the layer has one weight per
input and one bias.

### A5 — B (LO3, 1 point)

**Working.** `(16, 5) @ (5, 4) + (1, 4) → (16, 4)`. The batch dimension 16 is preserved;
the feature dimension changes from 5 to 4.

**Distractors.** A (16, 5) forgets the layer changes the feature dimension. C (5, 4) is
the weight matrix's shape. D (4, 16) multiplies in the wrong order and treats the batch
as the output feature dimension.

### A6 — D (LO4, 1 point)

**Working.** For `y = 0`, only the second term of BCE survives:
`−[1 · ln(1 − 0.9)] = −ln(0.1) = 2.302585 ≈ 2.303`.

**Distractors.** A (0.105) is `−ln(0.9)`, the loss for `y = 1`, `p = 0.9` (confident and
correct) or for `y = 0`, `p = 0.1`. B (0.693) is `ln 2`, the loss at `p = 0.5`. C (0.980)
is the MSE `(0 − 0.9)²`, not the BCE.

### A7 — C (LO4, 1 point)

**Working.** For a one-hot label, only the true class's probability enters:
`CE = −ln(p_1) = −ln(0.2) = 1.609438 ≈ 1.609`.

**Distractors.** A (0.357) is `−ln(0.7)`, using the largest probability (class 0) instead
of the true class. B (0.693) is `ln 2`. D (2.303) is `−ln(0.1)`, using the class-2
probability or the binary BCE calculation `−ln(0.1)`.

### A8 — B (LO5, 1 point)

**Working.** `w ← w − η (dL/dw) = 1.0 − 0.1(0.5) = 1.0 − 0.05 = 0.95`.

**Distractors.** C (1.05) adds the gradient instead of subtracting it (gradient ascent).
A (0.90) uses a step of 0.1, forgetting to multiply by the gradient 0.5. D (1.50) adds
0.5 without the learning rate.

### A9 — B (LO6, 1 point)

**Why B.** A finite-difference gradient check perturbs each parameter by a small `ε`,
estimates the slope with a central difference, and compares it with the analytic gradient
from backpropagation. A large relative mismatch (above about `1e-6`) usually means a bug
in the backward pass or in the gradient-check implementation.

**Distractors.** A describes a training-progress check, not a gradient check. C describes
test-set evaluation. D describes a learning-rate search, which uses validation data.

### A10 — B (LO8, 1 point)

**Why B.** `loss.backward()` traverses PyTorch's computation graph and fills the `.grad`
attribute of every parameter that contributed to the loss. `optimizer.step()` then uses
those gradients to update the parameters; `optimizer.zero_grad()` clears old gradients;
`model.eval()` switches modules such as dropout and batch normalisation to evaluation
mode.

**Distractors.** A uses gradients but does not compute them. C only clears them. D
changes inference behaviour, not gradients.

---

## Part B — Model answers and grading guidance (5 × 2 points)

### B1 — Weight, bias, and non-linearity (LO1 primary; LO2 secondary; 2 points)

**Model answer.**

- **Weight.** A weight `w_i` multiplies input `x_i`; it sets how strongly that input
  affects the neuron's pre-activation `z`, and its sign sets the direction (positive
  pushes toward class 1, negative away). Weights are learned from data.
- **Bias.** The bias `b` is added after the weighted sum. It shifts the threshold of the
  neuron independently of the inputs; changing `b` moves the decision boundary without
  rescaling any feature. It is also learned.
- **Non-linearity.** Without an activation, each layer is affine. Two layers compose as
  `(X W1 + b1) W2 + b2 = X(W1 W2) + (b1 W2 + b2)`, which is one affine map. Any depth
  therefore collapses to a single linear transformation and cannot represent a curved
  decision boundary (such as two moons). A non-linear activation between layers breaks
  this collapse and allows composition to create non-linear features.

**Grading guidance.**

- **2 points:** both weight and bias are explained correctly (weight scales/directs an
  input; bias shifts the threshold/offset), and the non-linearity argument is correct
  (composition of affine maps is affine; activations break it; non-linear boundary
  becomes possible).
- **1 point:** two of the three parts are correct, or all three are attempted but one is
  vague (for example, saying activations “add complexity” without explaining the collapse,
  or confusing bias with a weight).
- **0 points:** bias and weight are confused, or no explanation of why activations matter.

### B2 — MSE vs BCE for binary classification (LO4; 2 points)

**Model answer.**

- **MSE** averages squared differences `(y − p)²`; it penalises errors quadratically. It
  gives only `(0.01)² = 0.0001` for a confident correct prediction (`y = 1`, `p = 0.99`),
  but `(1 − 0.01)² = 0.9801` — about `0.980` — for a confident mistake (`y = 1`, `p = 0.01`).
- **BCE** averages `−[y ln p + (1 − y) ln(1 − p)]`; it is the negative log-likelihood of
  the observed labels. The same confident mistake gives `−ln(0.01) = 4.605`, about 4.7×
  larger than MSE. A confident correct prediction gives `−ln(0.99) = 0.010`, small.
- **Preference.** BCE penalises confident wrong probabilities much more strongly, which
  is the desired behaviour for a probability model, and it pairs with sigmoid so that
  `dL/dz = p − y`. Under MSE with sigmoid, the gradient includes an extra `σ'(z)` factor
  that can shrink when the model is confidently wrong, slowing correction. MSE also does
  not correspond to a likelihood for Bernoulli labels.

**Grading guidance.**

- **2 points:** explains both losses at a conceptual or formula level, correctly uses the
  `y = 1`, `p = 0.01` case (BCE 4.605 > MSE 0.980), and gives a valid reason for
  preferring BCE (confident-mistake penalty, likelihood interpretation, or cleaner
  gradient with sigmoid).
- **1 point:** correct comparison of magnitudes but weak or missing reason for the
  preference; or a correct reason with a numerical error in the example; or only one loss
  explained properly.
- **0 points:** says the losses are equivalent, claims MSE is better for classification
  without justification, or confuses the two formulas.

### B3 — Backpropagation vs gradient descent (LO5; 2 points)

**Model answer.**

- **Backpropagation** is an algorithm that *computes* the gradient of the scalar loss with
  respect to every parameter by applying the chain rule backward through the network,
  reusing cached forward values (`Z`, `A`). It is bookkeeping for derivatives, not an
  update rule.
- **Gradient descent** is the optimization update that *uses* the gradients:
  `θ ← θ − η ∇L`. Choosing the learning rate and performing the update is gradient
  descent's job.
- **Output gradient for sigmoid + BCE.** For one sample, `L = −[y ln a + (1 − y) ln(1 − a)]` with
  `a = σ(z)`. Differentiating: `dL/da = −(y/a − (1 − y)/(1 − a)) = (a − y)/(a(1 − a))`.
  The sigmoid derivative is `da/dz = a(1 − a)`. Multiplying by the chain rule cancels the
  denominator: `dL/dz = (a − y)`. Averaging over `m` samples gives `dZ2 = (A2 − Y)/m`.

**Grading guidance.**

- **2 points:** clearly distinguishes computing gradients (backprop) from updating
  parameters (gradient descent), and shows or correctly describes the cancellation that
  yields `a − y` (batch mean `(A2 − Y)/m`).
- **1 point:** distinguishes the two roles but the derivation of `dZ2` is missing, vague,
  or contains a minor slip; or derives `dZ2` but treats backprop and gradient descent as
  the same thing.
- **0 points:** says backpropagation and gradient descent are the same, or gives an
  incorrect derivative that changes the result.

### B4 — Test-set tuning and small-sample reporting (LO7; 2 points)

**Model answer.**

- **Problem 1: test-set leakage.** Choosing the learning rate by test accuracy uses the
  test set to make a model-selection decision, so the reported accuracy is no longer an
  unbiased held-out estimate. The test set should be touched once, after all choices.
- **Problem 2: no validation split.** A validation set (for example 20% of the training
  data, stratified) should be used to compare the five learning rates; the test set then
  evaluates the single selected model. (Accept a discussion of cross-validation as an
  alternative.)
- **Problem 3 (also valid): small-sample precision.** 99.00% is 99 of 100 points; one
  error is 1 percentage point, and the uncertainty from 100 points is much wider than
  from thousands. Report “99 of 100 correct (99.00%), 1 error”, not a claim of exact
  99.00% performance on all future data.
- **Better protocol.** Split train/validation/test (or cross-validate on train), fit
  preprocessing on train only, select the learning rate on validation loss (and accuracy),
  retrain or keep the selected model, evaluate once on the untouched test set, and report
  test size, error count, accuracy, and (if useful) confusion matrix, precision, recall.

**Grading guidance.**

- **2 points:** identifies test-set leakage/model-selection contamination and proposes a
  validation-based protocol; also notes (or clearly implies) that 100 test points give a
  coarse estimate with one error = 1 pp.
- **1 point:** identifies leakage but proposes only a vague fix, or proposes the
  validation split correctly but does not notice the test-set contamination; or only
  discusses the small-sample issue.
- **0 points:** sees no problem with tuning on the test set, or recommends reporting the
  best test accuracy over the five runs.

### B5 — NumPy to PyTorch mapping (LO8; 2 points)

**Model answer.**

| NumPy component | PyTorch equivalent |
|---|---|
| `X @ W + b` | `nn.Linear(n_in, n_out)` |
| Binary cross-entropy | `nn.BCEWithLogitsLoss` (fuses sigmoid and loss; preferred) or `nn.BCELoss` on probabilities |
| Hand-written backward pass | `loss.backward()` (autograd) |
| `p -= lr * g` | `optimizer.step()` after `optimizer.zero_grad()` |

**Benefit of autograd.** PyTorch records the operations of the forward pass as a graph
and computes all parameter gradients automatically, removing manual chain-rule code and
the risk of silent backprop bugs; it also supports GPU execution and optimizers such as
SGD and Adam. The concepts (shapes, activations, loss, update) are unchanged.

**Grading guidance.**

- **2 points:** at least three of the four mappings are correct (including a correct loss
  class and `loss.backward()` for gradients), plus one valid benefit of autograd.
- **1 point:** two mappings correct, or all mappings attempted with one clear error, or
  mappings correct but no benefit stated.
- **0 points:** confuses `loss.backward()` with `optimizer.step()`, or claims PyTorch
  removes the need to understand gradients or shapes.

---

## Part C — Worked solutions and marking (2 × 5 points)

### C1 — Forward pass and parameter count (LO3 primary; LO1 secondary; 5 points)

**Given:** `x = [2.0, −1.0]`,
`W1 = [[0.1, 0.5, −0.2], [0.4, −0.3, 0.6]]`, `b1 = [0.0, 0.2, −0.1]`,
`W2 = [[0.7], [0.2], [−0.5]]`, `b2 = [0.1]`.

**(a) Layer 1 (2 points).**

```text
z1_1 = 2.0(0.1) + (−1.0)(0.4) + 0.0 = 0.2 − 0.4 + 0.0 = −0.2
z1_2 = 2.0(0.5) + (−1.0)(−0.3) + 0.2 = 1.0 + 0.3 + 0.2 = 1.5
z1_3 = 2.0(−0.2) + (−1.0)(0.6) + (−0.1) = −0.4 − 0.6 − 0.1 = −1.1
Z1 = [−0.2, 1.5, −1.1]
A1 = ReLU(Z1) = [0.0, 1.5, 0.0]
```

**Marking.** 2 points: 1 point for `Z1`, 1 point for `A1`. Award 1.5 if `Z1` is correct
and `A1` has one entry wrong (for example, leaving `−0.2` unclipped). If `Z1` is wrong,
award the `A1` point only if the ReLU rule is applied correctly to the student's `Z1`.

**(b) Layer 2 (2 points).**

```text
z2 = 0.0(0.7) + 1.5(0.2) + 0.0(−0.5) + 0.1 = 0.0 + 0.3 + 0.0 + 0.1 = 0.4
A2 = sigmoid(0.4) = 1 / (1 + e^(−0.4)) = 1 / (1 + 0.670320) = 0.59868766 ≈ 0.5987
```

**Marking.** 2 points: 1 point for `Z2 = 0.4`, 1 point for `A2 = 0.5987` (accept
`0.5987` or `0.599`; require four decimal places as asked). If `Z2` is correct but the
sigmoid is evaluated incorrectly, award only the `Z2` point. If `Z2` uses a clipped
`Z1` consistently, award the method point for `Z2` only if the student's `A1` was
correct; otherwise follow through with their `A1` for at most 1 point total in (b).

**(c) Parameter count (1 point).**

```text
Layer 1: 2×3 + 3 = 9
Layer 2: 3×1 + 1 = 4
Total: 13 parameters
```

**Marking.** 1 point for `13` with the breakdown (or a convincing equivalent). No point
for `12` (forgetting one bias) or `10` (forgetting both bias vectors).

### C2 — Loss, gradients, and one update (LO5 primary; LO4 secondary; 5 points)

**Given:** `x = [1.0, 2.0]`, `w = [0.0, 0.0]`, `b = 0.0`, `y = 1`, sigmoid output,
BCE loss, `η = 0.1`.

**(a) Initial forward and loss (1 point).**

```text
z = 0.0(1.0) + 0.0(2.0) + 0.0 = 0.0
p = sigmoid(0.0) = 0.5
L = −[1 · ln(0.5) + 0 · ln(0.5)] = −ln(0.5) = 0.693147 ≈ 0.6931
```

**Marking.** 1 point: `p = 0.5` and `L = 0.6931` (accept `ln 2`). Half credit (0.5) if
`p = 0.5` but the loss is missing or wrong.

**(b) Gradients (2 points).**

With one sample, `m = 1`, and a sigmoid output with BCE, `dL/dz = p − y = 0.5 − 1 = −0.5`.

```text
dL/dw1 = (p − y) x1 = (−0.5)(1.0) = −0.5
dL/dw2 = (p − y) x2 = (−0.5)(2.0) = −1.0
dL/db  = (p − y)     = −0.5
```

**Marking.** 2 points: 1 point for `dL/dz = −0.5` (or correct gradients without showing
`dL/dz`), 1 point for all three parameter gradients `[−0.5, −1.0]` and `−0.5`. If signs
are flipped (using `y − p`), deduct 1 point (method point for `dL/dz` may still be
awarded if magnitude is right). Accept `0.5`/`1.0` with negative signs only.

**(c) Update (1 point).**

```text
w1 ← 0.0 − 0.1(−0.5) = +0.05
w2 ← 0.0 − 0.1(−1.0) = +0.10
b  ← 0.0 − 0.1(−0.5) = +0.05
```

**Marking.** 1 point for all three updated values `w = [0.05, 0.10]`, `b = 0.05`. 0.5 if
two of three are correct; 0 if the update adds the gradient instead of subtracting it.

**(d) New forward and loss (1 point).**

```text
z_new = 0.05(1.0) + 0.10(2.0) + 0.05 = 0.05 + 0.20 + 0.05 = 0.3
p_new = sigmoid(0.3) = 1 / (1 + e^(−0.3)) = 0.5744425 ≈ 0.5744
L_new = −ln(0.5744425) = 0.5543552 ≈ 0.5544
Decrease = 0.693147 − 0.554355 = 0.138792 ≈ 0.1388 (the loss decreased)
```

**Marking.** 1 point for `z_new = 0.3`, `p_new ≈ 0.5744`, `L_new ≈ 0.5544`, and stating
that the loss decreased (by about `0.1388`). 0.5 if `z_new` and `p_new` are correct but
the loss or direction statement is missing. Follow-through: if the student's part (c)
update is consistent, award part (d) marks for correct evaluation of their updated
parameters.

---

## Item → learning objective → points mapping

| Item | Format | Primary LO | Secondary LO | Points | Topic |
|---|---|---|---|---:|---|
| A1 | MCQ | LO1 | — | 1 | Neuron pre-activation `z = w·x + b` |
| A2 | MCQ | LO2 | — | 1 | Sigmoid derivative at zero |
| A3 | MCQ | LO2 | — | 1 | Linear stack without activations collapses |
| A4 | MCQ | LO3 | — | 1 | Dense-layer parameter count |
| A5 | MCQ | LO3 | — | 1 | Batch output shape |
| A6 | MCQ | LO4 | — | 1 | Binary cross-entropy for one sample |
| A7 | MCQ | LO4 | — | 1 | Multi-class cross-entropy |
| A8 | MCQ | LO5 | — | 1 | Gradient-descent update sign and magnitude |
| A9 | MCQ | LO6 | — | 1 | Purpose of a finite-difference gradient check |
| A10 | MCQ | LO8 | — | 1 | PyTorch `loss.backward()` |
| B1 | Short answer | LO1 | LO2 | 2 | Weight, bias, and non-linearity |
| B2 | Short answer | LO4 | — | 2 | MSE vs BCE; confident mistakes |
| B3 | Short answer | LO5 | — | 2 | Backprop vs gradient descent; `dZ2 = (A2 − Y)/m` |
| B4 | Short answer | LO7 | LO6 | 2 | Test-set leakage and small-sample reporting |
| B5 | Short answer | LO8 | — | 2 | NumPy-to-PyTorch mapping; autograd benefit |
| C1 | Calculation | LO3 | LO1 | 5 | 2–3–1 forward pass and parameter count |
| C2 | Calculation | LO5 | LO4 | 5 | BCE, gradients, and one gradient-descent step |
| **Total** | | | | **30** | |

**Coverage.** Primary-LO points sum to 30: LO1 = 3 (A1, B1); LO2 = 2 (A2, A3); LO3 = 7
(A4, A5, C1); LO4 = 4 (A6, A7, B2); LO5 = 8 (A8, B3, C2); LO6 = 1 (A9); LO7 = 2 (B4);
LO8 = 3 (A10, B5). LO6 is assessed in depth by Exercise 3 and the assignment's required
gradient check; LO7 is assessed in depth by the assignment's three-way split, validation
selection, and final test report. Every module learning objective appears at least once
on the quiz and is practised in lessons and exercises.

## General grading notes

- **Method over final answer.** Award method marks where the working shows a correct
  formula and substitution, even if a later arithmetic slip changes the final value.
  Conversely, a correct final number with no working loses the working mark where the
  question asks to show the formula and substitution.
- **Units and precision.** Losses are dimensionless; probabilities are in `[0, 1]`.
  The quiz asks for four decimal places in C1(b), C2(a), and C2(d). Accept `ln 2`
  alongside `0.6931` in C2(a). Do not penalise one extra decimal correctly rounded.
- **Follow-through.** In multi-part calculations (C1, C2), carry a student's earlier
  answer through later parts; do not double-penalise the same slip.
- **No negative marking.** For MCQ, only the letter counts. A correct letter with an
  incorrect reason still earns the point unless the item asks for reasoning.
- **B4 nuance.** A student who says “test accuracy on 100 points is noisy” but does not
  identify that choosing the learning rate on test data leaks the test set earns at most
  1 point. A student who identifies leakage and proposes validation, even without the
  small-sample point, earns 2 if the protocol is complete.
- **B5 variants.** Accept `nn.BCELoss` (with probabilities) as well as
  `nn.BCEWithLogitsLoss`; accept `torch.optim.SGD`/`Adam` as the update mechanism.
- **Academic integrity.** The quiz is individual and closed-book. Suspected violations
  follow the course academic integrity policy.

## Numerical verification note

All numerical values in this key were checked with NumPy 1.26.4 (Python 3.12):
`z = 0.6`; `σ'(0) = 0.25`; `6×9 + 9 = 63`; `−ln(0.1) = 2.302585`; `−ln(0.2) = 1.609438`;
`1.0 − 0.1(0.5) = 0.95`; `C1: Z1 = [−0.2, 1.5, −1.1]`, `A1 = [0, 1.5, 0]`, `Z2 = 0.4`,
`A2 = 0.59868766`, 13 parameters; `C2: p = 0.5`, `L = 0.693147`, gradients `[−0.5, −1.0]`
and `−0.5`, updated `w = [0.05, 0.10]`, `b = 0.05`, `z = 0.3`, `p = 0.5744425`,
`L = 0.5543552`, decrease `0.138792`. Parts B1–B5 contain no new numerical claims.
