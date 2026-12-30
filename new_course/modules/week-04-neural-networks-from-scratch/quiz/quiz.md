# Week 4 Quiz — Neural Networks from Scratch

**Course:** From Scratch to Edge AI (12 weeks)
**Week:** 4 of 12
**Time:** 30 minutes
**Total:** 30 points
**Work mode:** Individual, closed-book

**Materials:** This question paper, the formula sheet below, and a basic calculator. No
notes, textbooks, or internet access.

## Instructions

- Answer **all** questions. Part A is worth 10 points, Part B 10 points, and Part C
  10 points.
- **Part A:** Each question has exactly one correct option (A–D). Write the letter of
  the best answer.
- **Part B:** Answer in 2–4 sentences or bullet points. Use course terminology; a small
  table or labelled sketch is acceptable where it helps.
- **Part C:** Show the formula, the substitution, and the final answer. Carry full
  precision until the final rounding step; give probabilities and losses to four
  decimal places unless stated otherwise.
- A formula sheet is provided below. No other formulas are required.
- Suggested pace: Part A about 7 minutes, Part B about 12 minutes, Part C about
  11 minutes.

## Learning objectives assessed

- **LO1** — Explain what an artificial neuron computes (weighted sum plus bias) and
  compute `z = w · x + b` and its activation.
- **LO2** — Compare sigmoid, tanh, ReLU, and softmax (formulas, ranges, derivatives,
  uses) and explain why non-linear activations are required.
- **LO3** — Trace shapes through a multi-layer network, count trainable parameters,
  and perform forward propagation.
- **LO4** — Compute MSE and cross-entropy losses and explain which fits regression and
  which fits classification.
- **LO5** — Explain gradients, backpropagation (chain rule), and gradient descent, and
  compute gradients and parameter updates for a small network.
- **LO6** — Implement forward and backward propagation in NumPy and verify analytic
  gradients with finite differences.
- **LO7** — Train and evaluate a network with a train/validation/test split, using
  validation for choices and reporting test results honestly.
- **LO8** — Map NumPy neural-network components to their PyTorch equivalents.

LO6 is assessed in depth by the Week 4 assignment (gradient check) and in Exercise 3;
item A9 tests the purpose of a gradient check. LO7 is assessed in depth by the
assignment and in B4.

## Formula sheet (provided)

```text
Neuron and layer
  z = w · x + b = sum_i w_i x_i + b
  a = f(z)
  Z = X W + b          (m, n_in) @ (n_in, n_out) + (n_out,) -> (m, n_out)
  parameters in a dense layer = n_in * n_out + n_out

Activations
  sigmoid(z) = 1 / (1 + exp(-z))          derivative: s * (1 - s), s = sigmoid(z)
  tanh(z)                                  derivative: 1 - tanh^2(z)
  relu(z) = max(0, z)                      derivative: 1 if z > 0 else 0
  softmax(z)_i = exp(z_i) / sum_j exp(z_j)
  sigmoid(0) = 0.5, sigmoid'(0) = 0.25, tanh(0) = 0, tanh'(0) = 1

Losses
  MSE = (1/n) * sum_i (y_i - yhat_i)^2
  BCE = -(1/n) * sum_i [ y_i * ln(p_i) + (1 - y_i) * ln(1 - p_i) ]
  CE  = -sum_c y_c * ln(p_c)        (y is one-hot)

Gradient descent
  theta <- theta - eta * dL/dtheta
  For one sigmoid output with BCE:  dL/dz = p - y

Gradient check
  g_num(theta) = ( L(theta + eps) - L(theta - eps) ) / (2 * eps),  eps = 1e-5
  relative error = |g_analytic - g_num| / max(|g_analytic| + |g_num|, 1e-12)

Evaluation
  accuracy  = (TP + TN) / (TP + TN + FP + FN)
  precision = TP / (TP + FP)
  recall    = TP / (TP + FN)
```

`ln` is the natural logarithm. `round(·)` is not needed in this quiz. `TP`, `TN`,
`FP`, `FN` are true positives, true negatives, false positives, and false negatives.

## Part A — Multiple choice (10 questions × 1 point = 10 points)

**A1.** A neuron has inputs `x = [2.0, −1.0]`, weights `w = [0.5, 0.3]`, and bias
`b = −0.1`. What is the pre-activation `z`? *(1 point)*

A. 0.4
B. 0.6
C. 1.2
D. 1.4

**A2.** For the sigmoid function `σ(z) = 1 / (1 + e^(−z))`, what is `σ'(0)`?
*(1 point)*

A. 0.0
B. 0.25
C. 0.5
D. 1.0

**A3.** A network stacks 10 linear layers with **no activation functions** between
them. What function can the whole stack represent? *(1 point)*

A. A single affine transformation `X W + b`.
B. A non-linear function, because matrix multiplication is non-linear.
C. Always the identity function.
D. A piecewise-linear function with 10 separate regions.

**A4.** A dense layer takes 6 inputs and has 9 neurons. Including biases, how many
trainable parameters does the layer have? *(1 point)*

A. 54
B. 60
C. 63
D. 69

**A5.** A batch `X` has shape `(16, 5)`. A dense layer maps 5 inputs to 4 neurons,
so `Z = X W + b`. What is the shape of `Z`? *(1 point)*

A. `(16, 5)`
B. `(16, 4)`
C. `(5, 4)`
D. `(4, 16)`

**A6.** For one sample with true label `y = 0`, a model predicts probability
`p = 0.9` of class 1. What is the binary cross-entropy loss for this sample?
*(1 point)*

A. 0.105
B. 0.693
C. 0.980
D. 2.303

**A7.** A 3-class classifier outputs softmax probabilities `p = [0.7, 0.2, 0.1]`.
The true class is index 1 (one-hot label `[0, 1, 0]`). What is the cross-entropy
loss? *(1 point)*

A. 0.357
B. 0.693
C. 1.609
D. 2.303

**A8.** Gradient descent uses `w = 1.0`, gradient `dL/dw = +0.5`, and learning rate
`η = 0.1`. What is the updated weight? *(1 point)*

A. 0.90
B. 0.95
C. 1.05
D. 1.50

**A9.** What is the main purpose of a finite-difference gradient check in this
course? *(1 point)*

A. To confirm that the loss decreases after every parameter update.
B. To compare analytic gradients with numerical estimates; a large mismatch
   indicates a bug in backpropagation.
C. To measure accuracy on a held-out test set.
D. To choose the learning rate by trying several values.

**A10.** In PyTorch, after `logits = model(x)` and `loss = criterion(logits, y)`,
which call computes the gradients of `loss` with respect to all model parameters?
*(1 point)*

A. `optimizer.step()`
B. `loss.backward()`
C. `optimizer.zero_grad()`
D. `model.eval()`

## Part B — Short answer (5 questions × 2 points = 10 points)

**B1.** Explain the roles of a **weight** and a **bias** in an artificial neuron.
Then explain why a stack of layers without non-linear activation functions cannot
learn a non-linear decision boundary. *(2 points)*

**B2.** Compare mean squared error (MSE) and binary cross-entropy (BCE) for binary
classification. Explain why BCE is preferred for a probability output, and support
your answer with the case `y = 1`, `p = 0.01` (BCE `= 4.605`, MSE `= 0.980`).
*(2 points)*

**B3.** Explain the difference between **backpropagation** and **gradient descent**.
In your answer, state how the chain rule gives `dZ2 = (A2 − Y)/m` for a sigmoid output
with binary cross-entropy (batch mean). *(2 points)*

**B4.** A classmate trains a network, tries five learning rates, picks the one with
the highest **test** accuracy, and reports: “99.00% accuracy on 100 test points.”
Identify two problems with this procedure and describe a better evaluation protocol.
*(2 points)*

**B5.** Map each Week 4 NumPy component to its PyTorch equivalent and state one
benefit of PyTorch's automatic differentiation:
(a) `X @ W + b`; (b) binary cross-entropy loss; (c) the hand-written backward pass;
(d) the manual update `p -= lr * g`. *(2 points)*

## Part C — Applied calculations (2 questions × 5 points = 10 points)

**C1.** A 2–3–1 network has one input sample `x = [2.0, −1.0]`. The first layer uses
ReLU; the output layer uses sigmoid.

```text
W1 = [[ 0.1,  0.5, -0.2],      b1 = [0.0, 0.2, -0.1]
      [ 0.4, -0.3,  0.6]]
W2 = [[ 0.7],
      [ 0.2],
      [-0.5]]                  b2 = [0.1]
```

(a) Compute `Z1 = x W1 + b1` and `A1 = ReLU(Z1)`. *(2 points)*

(b) Compute `Z2 = A1 W2 + b2` and `A2 = sigmoid(Z2)`. Give `A2` to four decimal
places. *(2 points)*

(c) How many trainable parameters does the network have in total? Show the
calculation. *(1 point)*

**C2.** A single neuron has inputs `x = [1.0, 2.0]`, weights `w = [0.0, 0.0]`, bias
`b = 0.0`, and a sigmoid output. It is trained with binary cross-entropy on one
sample with label `y = 1`. The learning rate is `η = 0.1`.

(a) Compute the initial pre-activation `z`, probability `p`, and loss. *(1 point)*

(b) Compute the gradients `dL/dw1`, `dL/dw2`, and `dL/db`. *(2 points)*

(c) Apply one gradient-descent step to `w` and `b`. *(1 point)*

(d) Compute the new `z`, new probability `p`, and new loss. Did the loss decrease,
and by how much? *(1 point)*

**End of quiz.**
