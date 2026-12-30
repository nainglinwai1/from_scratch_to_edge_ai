# Week 4 · Session 2 — Teaching a network to learn

| Field | Value |
|---|---|
| **Module** | Week 4 — Neural Networks from Scratch (From Scratch to Edge AI) |
| **Session** | 2 of 2 |
| **Duration** | 105 minutes (fits a 90–120 minute slot; includes a 10-minute break) |
| **Audience** | University students and hobbyists who completed Weeks 1–3 and Session 1 |
| **Prerequisites** | Session 1: neurons, activations, shapes, forward propagation; Week 3: accuracy, precision, recall, confusion matrix |
| **Materials** | Session 2 slides; `demos/week04_demo_2_train_numpy_network.ipynb`; `demos/week04_support.py`; `demos/artifacts/metrics.json`; paper and pen; NumPy 1.26.4 and Matplotlib 3.10.9 |
| **Learning objectives addressed** | LO4, LO5, LO6, LO7; LO8 |

> **Week 4 takeaway:** A neural network is a stack of simple, differentiable functions: forward propagation computes a prediction, and backpropagation computes how to change every weight to make it better.

## Session plan

| Time | Section | Content |
|---|---|---|
| 0:00–0:08 | 1. Welcome and the learning loop | Recap forward pass; forward → loss → backward → update |
| 0:08–0:28 | 2. Loss functions | MSE, binary cross-entropy, multi-class cross-entropy; Checkpoint 3 |
| 0:28–0:36 | 3. Gradients and gradient descent | Partial derivatives, update rule, learning rate |
| 0:36–0:48 | 4. Backpropagation | Chain rule, output and hidden layers, worked 2–2–1 backward pass |
| 0:48–0:58 | Break | — |
| 0:58–1:10 | 5. Update step, gradient check, training loop | Worked descent step; finite differences; loop pseudocode |
| 1:10–1:22 | 6. Demo 2: data, forward, backward, training | Data and split, 33-parameter network, gradient check, training run |
| 1:22–1:27 | 7. Learning-rate comparison | Validation curves, selection, underfit and overshoot |
| 1:27–1:31 | 8. Final test evaluation | Held-out test metrics and decision boundary |
| 1:31–1:45 | 9. Misconceptions, summary, PyTorch bridge, homework | Corrections, check-your-understanding, assignment briefing |

## 1. Welcome and the learning loop (0:00–0:08)

Session 1 ended with a network that could compute a prediction but had not learned anything: the weights were chosen by hand. Session 2 closes that gap.

**The learning loop.**

1. **Forward.** Run the batch through the network: `Z1 = X W1 + b1`, `A1 = f1(Z1)`, `Z2 = A1 W2 + b2`, `A2 = f2(Z2)`.
2. **Loss.** Compare predictions with labels and reduce the error to one number, `L`.
3. **Backward.** Compute the gradient of `L` with respect to every parameter: `∂L/∂W1`, `∂L/∂b1`, `∂L/∂W2`, `∂L/∂b2`.
4. **Update.** Move each parameter a small step opposite its gradient. Repeat.

The loop has two distinct questions. *How wrong is the model?* is answered by the loss. *Which way should each parameter move, and by how much?* is answered by the gradient. Keeping them separate helps when debugging: a loss that does not fall can come from a bad learning rate (update), a bug in backpropagation (gradient), or an unsuitable loss (measurement).

## 2. Loss functions (0:08–0:28)

A **loss function** maps predictions to a single real number; lower is better. The loss must be differentiable with respect to the parameters because we train by following gradients. Accuracy is not differentiable — moving a weight slightly usually changes no predictions, so the gradient is zero almost everywhere — which is why we optimise a smooth surrogate and report accuracy separately.

### 2.1 Mean squared error (MSE)

For regression, where the target `y_i` is a real number:

$$
\mathrm{MSE}(y, \hat{y}) = \frac{1}{n}\sum_{i=1}^{n}(y_i - \hat{y}_i)^2, \qquad \frac{\partial \mathrm{MSE}}{\partial \hat{y}_i} = \frac{2}{n}(\hat{y}_i - y_i).
$$

Squaring makes large errors dominate and removes the sign. The gradient with respect to a prediction is zero when the prediction is exact and grows linearly with the error. The units of MSE are the square of the target's units; the **root mean squared error** (RMSE) restores them, so an RMSE of 2 degrees means a typical error of about 2 degrees. Reporting RMSE alongside MSE is common because it is easier to interpret.

**Worked example.** `y = [1, 0, 1]`, `ŷ = [0.9, 0.1, 0.8]`.

```text
errors   = [0.1, -0.1, 0.2]
squares  = [0.01, 0.01, 0.04]
sum      = 0.06
MSE      = 0.06 / 3 = 0.02
```

MSE is the natural loss when the model predicts a number: a sensor reading, a temperature, a price. It is also used in the calibration case study, where a low-cost sensor is corrected against a reference instrument.

### 2.2 Binary cross-entropy (BCE)

For binary classification, the output is a probability `p_i` of class 1 and the label is `y_i ∈ {0, 1}`:

$$
\mathrm{BCE}(y, p) = -\frac{1}{n}\sum_{i=1}^{n}\left[y_i \ln p_i + (1-y_i)\ln(1-p_i)\right].
$$

Read the formula as two cases. If `y_i = 1`, only `ln p_i` survives; if `y_i = 0`, only `ln(1 − p_i)` survives. In both cases we take the log of the probability the model assigned to the **correct** class and average with a minus sign, so a confident correct prediction gives a small loss and a confident wrong prediction gives a large one. The log comes from maximum likelihood: maximising the probability of the observed labels is equivalent to minimising this negative log-likelihood.

| True label `y` | Prediction `p` | BCE `= −[y ln p + (1−y) ln(1−p)]` | MSE `= (y − p)²` |
|---:|---:|---:|---:|
| 1 | 0.99 | 0.01005 | 0.0001 |
| 1 | 0.90 | 0.10536 | 0.0100 |
| 1 | 0.50 | 0.69315 | 0.2500 |
| 1 | 0.10 | 2.30259 | 0.8100 |
| 1 | 0.01 | **4.60517** | **0.98010** |
| 0 | 0.99 | **4.60517** | **0.98010** |
| 0 | 0.01 | 0.01005 | 0.0001 |

When the model is confidently wrong (`y = 1`, `p = 0.01`), BCE is `4.605` while MSE is `0.980`: BCE penalises the mistake about 4.7 times more. That is the behaviour we want from a probability model. Pairs of examples make the symmetry visible: `(y=1, p=0.9)` and `(y=0, p=0.1)` both have BCE `0.10536`.

**Numerical stability.** `ln(0)` is negative infinity. Clip `p` to `[1e-12, 1 - 1e-12]` before taking the log. In Demo 2, `bce_loss([1, 0], [1, 0])` returns `1.000 × 10^-12`, finite.

**Why BCE pairs with sigmoid.** Let `a = σ(z)` be a sigmoid output. The derivative of BCE with respect to the pre-activation `z` simplifies to `a − y` per sample. We derive this in Section 4.2. That cancellation makes the output-layer gradient unusually clean and is one reason sigmoid and BCE are a standard pair. In PyTorch, `nn.BCEWithLogitsLoss` fuses the sigmoid and the loss for better numerical behaviour; `nn.BCELoss` expects probabilities and needs clipping.

**Worked example.** `y = [1, 0]`, `p = [0.9, 0.1]`:

```text
L = −½ [ 1·ln(0.9) + (1−1)·ln(0.1) + 0·ln(0.1) + (1−0)·ln(0.9) ]
  = −½ [ ln(0.9) + ln(0.9) ]
  = −½ [ −0.10536 − 0.10536 ]
  = 0.10536
```

For `y = [1, 0]`, `p = [0.7, 0.4]`:

```text
L = −½ [ ln(0.7) + ln(1 − 0.4) ]
  = −½ [ −0.35667 − 0.51083 ]
  = 0.43375
```

The same predictions under MSE give `[(1−0.7)² + (0−0.4)²] / 2 = (0.09 + 0.16) / 2 = 0.125`.

### 2.3 Multi-class cross-entropy

For `C` classes with a softmax output `p = [p_1, …, p_C]` and a one-hot label `y`, the loss is

$$
\mathrm{CE}(y, p) = -\sum_{c=1}^{C} y_c \ln p_c.
$$

Only the true class contributes: for `p = [0.7, 0.2, 0.1]` and true class index 1, `CE = −ln(0.2) = 1.609`. Averages over a batch as before. The pairing with softmax gives an output gradient `p − y` analogous to the binary case; PyTorch's `CrossEntropyLoss` combines log-softmax and negative log-likelihood and expects raw logits.

### 2.4 Choosing the loss

| Task | Output activation | Loss |
|---|---|---|
| Regression (predict a number) | None / linear | MSE (report RMSE) |
| Binary classification | One sigmoid | Binary cross-entropy |
| Multi-class classification | Softmax | Categorical cross-entropy |

### Checkpoint 3

**Question.** `y = [1, 0]`, predictions `[0.7, 0.4]`.

1. Compute the MSE.
2. Treat the predictions as probabilities and compute the BCE.
3. For one sample with `y = 1`, compute BCE and MSE for `p = 0.99` and for `p = 0.01`. Which loss punishes the confident mistake more?

**Answers.** (1) Errors `0.3, −0.4`; squares `0.09, 0.16`; mean `0.125`. (2) `−½[ln 0.7 + ln 0.6] = −½[−0.35667 − 0.51083] = 0.43375`. (3) `p = 0.99`: BCE `0.01005`, MSE `0.0001`; `p = 0.01`: BCE `4.60517`, MSE `0.98010`. BCE punishes the confident mistake about 4.7 times more. Under a sigmoid, its gradient is also much larger, because `p − y = −0.99`.

## 3. Gradients and gradient descent (0:28–0:36)

### 3.1 Gradients

A **partial derivative** `∂L/∂θ` measures how the loss changes when one parameter `θ` increases slightly while the others stay fixed. The **gradient** `∇_θ L` collects all partial derivatives into a vector with one entry per parameter.

- **Sign:** if `∂L/∂θ > 0`, increasing `θ` increases the loss, so we should decrease `θ`.
- **Magnitude:** steepness. At a minimum, the gradient is zero.
- For `L(w) = (w − 3)²`, `dL/dw = 2(w − 3)`. At `w = 0` the gradient is `−6`: the loss slopes downward to the right, so increasing `w` lowers the loss. At `w = 3` the gradient is zero.

For a network, the loss depends on many parameters through nested compositions. Computing each partial derivative by hand is infeasible; backpropagation computes all of them efficiently in one backward pass.

### 3.2 Gradient descent

**Gradient descent** repeats

$$
\theta \leftarrow \theta - \eta\,\nabla_\theta L,
$$

where `η` (eta) is the **learning rate**. The update always steps opposite the gradient. The learning rate is a hyperparameter: the training loop does not learn it, and it must be chosen on validation data.

**Worked step.** `w = 0`, `∂L/∂w = −0.5`, `η = 0.5`: `w ← 0 − 0.5(−0.5) = 0.25`. With `η = 0.1` the step would be `0.05`.

- `η` **too small:** the loss falls slowly; after a fixed epoch budget the model may still be underfit.
- `η` **too large:** steps overshoot the minimum; the loss can bounce, diverge, or end higher on validation data.
- **Full-batch** descent uses every training sample per step; **mini-batch** descent uses a subset. Demo 2 uses full-batch descent on 300 points: one epoch is one step. Larger datasets usually use mini-batches.

Gradient descent on a neural network is not guaranteed to find the global minimum, because the loss is non-convex. In practice it finds a good minimum, and the validation curve tells you whether training is working.

## 4. Backpropagation (0:36–0:48)

### 4.1 The chain rule

If `L` depends on `z` and `z` depends on `w`, then

$$
\frac{\partial L}{\partial w} = \frac{\partial L}{\partial z}\cdot\frac{\partial z}{\partial w}.
$$

A network is a composition of functions, so the chain rule applies layer by layer. **Backpropagation** evaluates these derivatives efficiently by walking backward from the output, reusing the forward-pass values `Z` and `A` and sharing intermediate derivatives across parameters. It computes gradients; gradient descent uses them to update parameters. They are not the same algorithm.

Every gradient has the same shape as the parameter it updates: `dW1` like `W1`, `db1` like `b1`, and so on. Checking shapes is the fastest way to catch a transpose error.

### 4.2 Output layer: sigmoid with binary cross-entropy

For a batch of `m` samples, let `a_i = σ(z_i)` and

$$
L = -\frac{1}{m}\sum_{i=1}^{m}\left[y_i \ln a_i + (1-y_i)\ln(1-a_i)\right].
$$

Differentiate with respect to `a_i`:

$$
\frac{\partial L}{\partial a_i} = -\frac{1}{m}\left(\frac{y_i}{a_i} - \frac{1-y_i}{1-a_i}\right) = \frac{a_i - y_i}{m\,a_i(1-a_i)}.
$$

The sigmoid derivative is `∂a_i/∂z_i = a_i(1-a_i)`. Multiplying cancels the denominator:

$$
\frac{\partial L}{\partial z_i} = \frac{a_i - y_i}{m}.
$$

So for the whole batch, `dZ2 = (A2 − Y) / m`. Then, because `Z2 = A1 W2 + b2`:

```text
dW2 = A1.T @ dZ2
db2 = sum(dZ2, axis=0, keepdims=True)
```

### 4.3 Hidden layer

The hidden pre-activations `Z1` affect the loss through `A1 = f(Z1)` and then `Z2 = A1 W2 + b2`. Starting from `dZ2`:

```text
dA1 = dZ2 @ W2.T
dZ1 = dA1 * A1 * (1 - A1)        # elementwise sigmoid derivative
dW1 = X.T @ dZ1
db1 = sum(dZ1, axis=0, keepdims=True)
```

For ReLU hidden units, replace `A1 * (1 - A1)` with `(Z1 > 0)` cast to float. For other activations, use that activation's derivative. The `1/m` appears once in `dZ2` and propagates through the chain; all other layers are linear in `dZ2`.

### 4.4 Worked backward pass: a 2 → 2 → 1 network

One sample: `x = [[1.0, 2.0]]`, `y = [[1.0]]`.

```text
W1 = [[0.2, -0.3],      b1 = [[0.0, 0.1]]
      [0.4,  0.1]]
W2 = [[ 0.5],           b2 = [[0.0]]
      [-0.2]]
```

**Forward pass.**

- `Z1 = x W1 + b1 = [1.0(0.2) + 2.0(0.4) + 0, 1.0(−0.3) + 2.0(0.1) + 0.1] = [1.0, 0.0]`.
- `A1 = sigmoid(Z1) = [0.7311, 0.5000]`. (`sigmoid(1) = 0.731059`; `sigmoid(0) = 0.5`.)
- `Z2 = A1 W2 + b2 = 0.7311(0.5) + 0.5000(−0.2) + 0 = 0.3655 − 0.1 = 0.2655`.
- `A2 = sigmoid(0.2655) = 0.5660`.
- `L = −ln(0.5660) = 0.5692`.

**Backward pass.**

- `dZ2 = A2 − y = 0.5660 − 1 = −0.4340` (one sample, so `m = 1`).
- `dW2 = A1.T dZ2 = [0.7311(−0.4340), 0.5000(−0.4340)] = [−0.3173, −0.2170]`.
- `db2 = dZ2 = −0.4340`.
- `dA1 = dZ2 W2.T = (−0.4340)[0.5, −0.2] = [−0.2170, +0.0868]`.
- `A1(1 − A1) = [0.7311(0.2689), 0.5(0.5)] = [0.1966, 0.2500]`.
- `dZ1 = dA1 ⊙ A1(1 − A1) = [−0.2170(0.1966), 0.0868(0.2500)] = [−0.0427, +0.0217]`.
- `dW1 = x.T dZ1 = [[1.0(−0.0427), 1.0(0.0217)], [2.0(−0.0427), 2.0(0.0217)]] = [[−0.0427, 0.0217], [−0.0853, 0.0434]]`.
- `db1 = dZ1 = [−0.0427, +0.0217]`.

**Sanity checks.** Each gradient shape matches its parameter: `dW1 (2,2)`, `db1 (1,2)`, `dW2 (2,1)`, `db2 (1,1)`. The sign of `dZ2` is negative because the prediction `0.5660` is below the label `1`; adding the negative gradient moves the weights up and the prediction toward 1. A finite-difference check on this single sample agrees with the analytic gradients to a maximum relative error of `1.459 × 10^-10` (Exercise 3).

### 4.5 One gradient-descent step

With `η = 0.5`:

```text
W2 ← [[0.5], [-0.2]] − 0.5 [[-0.3173], [-0.2170]] = [[0.6586], [-0.0915]]
b2 ← 0.0 − 0.5(−0.4340) = 0.2170
W1 ← [[0.2, -0.3], [0.4, 0.1]] − 0.5 [[-0.0427, 0.0217], [-0.0853, 0.0434]]
   = [[0.2213, -0.3109], [0.4427, 0.0783]]
b1 ← [0.0, 0.1] − 0.5[-0.0427, 0.0217] = [0.0213, 0.0891]
```

Forward again: `Z1 = [1.1280, −0.0651]`; `A1 = [0.7555, 0.4837]`; `Z2 = 0.6703`; `A2 = 0.6616`; `L = −ln(0.6616) = 0.4131`. The loss fell from `0.5692` to `0.4131` (`−0.1560`). The gradient pointed in the direction that increases the loss, and we stepped the other way.

## 5. Gradient checking and the training loop (0:58–1:10)

### 5.1 Gradient checking

Backpropagation bugs are often silent: the code runs, the loss falls a little, and the model is subtly wrong. A **gradient check** compares the analytic gradient with a numerical estimate. For each parameter element `θ`:

$$
g_{\text{num}}(\theta) = \frac{L(\theta + \varepsilon) - L(\theta - \varepsilon)}{2\varepsilon}, \qquad
\text{relative error} = \frac{|g_{\text{analytic}} - g_{\text{num}}|}{\max(|g_{\text{analytic}}| + |g_{\text{num}}|,\ 10^{-12})}.
$$

The **central difference** is accurate to `O(ε²)`; the denominator puts small and large gradients on a comparable scale. With `ε = 1e-5` and float64, a correct implementation gives relative errors around `10^-9`. A relative error above `10^-6` is a red flag: wrong shape, missing sign, a forgotten activation derivative, or a broadcasting mistake.

In Demo 2, the check runs on 5 samples and 33 parameters and reports a maximum relative error of `3.379 × 10^-9` (`PASS`). Exercise 3 checks 9 parameters on one sample and reports `1.459 × 10^-10`. The check is expensive per parameter, so run it once on a few samples, then trust the analytic gradients. When it fails, shrink the model and the batch and compare parameter by parameter.

### 5.2 The training loop

```python
params = init_params(seed=42)
for epoch in range(epochs):
    y_prob, cache = forward(X_train, params)   # 1. forward
    loss = bce_loss(y_train, y_prob)           # 2. loss
    grads = backward(y_train, params, cache)   # 3. backward
    for p, g in zip(params, grads):
        p -= learning_rate * g                 # 4. update
```

An **epoch** is one pass over the training set; here one full-batch step. Validation forward passes use no gradient and no update. In Demo 2's implementation, the training loss recorded for an epoch is evaluated at the start of that epoch (before its update) and the validation loss after the update; the first training loss is therefore the initial random network's loss.

## 6. Demo 2: data, forward, backward, and training (1:10–1:22)

### 6.1 Data and splits

`demos/week04_demo_2_train_numpy_network.ipynb` generates 500 two-moons points with noise `0.18` and seed `42` (the generator lives in `demos/week04_support.py`). A stratified split produces:

| Split | Fraction | Samples | Class counts | Purpose |
|---|---:|---:|---|---|
| Train | 60% | 300 | 150 / 150 | Fit weights |
| Validation | 20% | 100 | 50 / 50 | Choose learning rate and compare models |
| Test | 20% | 100 | 50 / 50 | Report once, after all choices |

Features are standardised using the training mean `[0.494214, 0.270158]` and standard deviation `[0.878043, 0.509382]`. The same values are applied to validation and test. Fitting the standardiser on all 500 points would leak information about the held-out sets into preprocessing.

### 6.2 Network, forward, and backward

The network is 2–8–1 with sigmoid hidden and output units, Glorot-style normal initialisation from seed 42, zero biases, and binary cross-entropy. Parameters: `(2×8 + 8) + (8×1 + 1) = 24 + 9 = 33`. The forward and backward functions are exactly the equations from Sections 4.2–4.3. Gradient shapes are `dW1 (2, 8)`, `db1 (1, 8)`, `dW2 (8, 1)`, `db2 (1, 1)`. The initial training loss is `0.683903` and initial training accuracy `54.33%`; the loss is near `ln 2 ≈ 0.693`, the loss of a coin flip.

Gradient check: first 5 training samples, `ε = 1e-5`, all 33 parameters; maximum relative error `3.379 × 10^-9`. Per-parameter maximum relative errors: `W1 8.812 × 10^-10`, `b1 3.379 × 10^-9`, `W2 2.038 × 10^-10`, `b2 1.324 × 10^-11`.

### 6.3 Training run

Full-batch gradient descent, learning rate `2.0`, 2,000 epochs:

| Epoch | Train loss | Validation loss |
|---:|---:|---:|
| 0 | 0.6839 | 0.6399 |
| 1 | 0.6458 | 0.6083 |
| 10 | 0.3806 | 0.3884 |
| 100 | 0.2658 | 0.3696 |
| 500 | 0.1537 | 0.2326 |
| 1,000 | 0.0762 | 0.1453 |
| 1,999 | 0.0442 | 0.1383 |

Final training accuracy `98.33%`; validation accuracy `95.00%`. Both curves fall smoothly and flatten. The validation loss sits above the training loss, as expected, and the gap is modest; the model is not badly overfitting on this dataset. The log-scale plot shows a curve that bends and flattens rather than a straight line (which would be exponential decay).

## 7. Learning-rate comparison (1:22–1:27)

Same network, same seed, 2,000 epochs, five learning rates. The test split is not consulted; selection uses validation data.

| `lr` | Train loss | Train acc | Val loss | Val acc |
|---:|---:|---:|---:|---:|
| 0.01 | 0.379327 | 85.00% | 0.400041 | 85.00% |
| 0.1 | 0.265670 | 88.00% | 0.369380 | 85.00% |
| 1.0 | 0.076138 | 98.00% | 0.145342 | 95.00% |
| **2.0** | 0.044240 | 98.33% | **0.138320** | 95.00% |
| 4.0 | 0.034899 | 98.33% | 0.156611 | 95.00% |

- `0.01` and `0.1` underfit within the epoch budget: the loss is still high and validation accuracy is 85%.
- `1.0` and `2.0` descend well; `2.0` reaches the lowest validation loss `0.138320`.
- `4.0` reaches the lowest training loss `0.034899` but its validation loss rises to `0.156611`. The steps are large enough to overshoot near the minimum and fit training noise more aggressively.

Choosing by training loss would pick `4.0`; choosing by validation loss picks `2.0`. Because the test split has not been touched, the final evaluation in Section 8 will be a fair held-out estimate for the selected model. Notice also that three rates tie at `95.00%` validation accuracy; the continuous validation loss breaks the tie, which is one reason to track loss as well as accuracy.

## 8. Final test evaluation and decision boundary (1:27–1:31)

Only after training and learning-rate selection do we touch the 100 test points:

| Metric | Value |
|---|---:|
| Test loss (BCE) | 0.030593 |
| Accuracy | **99.00%** (99/100) |
| Confusion matrix | TP 49, TN 50, FP 0, FN 1 |
| Precision | 1.00 |
| Recall | 0.98 |

Precision is `TP / (TP + FP) = 49 / 49 = 1.00`; recall is `TP / (TP + FN) = 49 / 50 = 0.98`. The single misclassified point is a class-1 point predicted with probability `0.3722`, close to the 0.5 threshold. The decision-boundary plot shows a curved black contour separating the two moons; a linear model could not produce it.

**Honest reporting.** On 100 test points, one error changes accuracy by 1 percentage point. The correct statement is “99 of 100 test points correct (99.00%), one false negative”, not a claim of 99.00% on all future data. A test set of 100 points gives a coarse estimate; report the denominator and the error count, and treat the test split as held out only if you never used it to choose a model or hyperparameter.

## 9. Common misconceptions, summary, and bridge (1:31–1:45)

### Common misconceptions

| Myth | Reality |
|---|---|
| “Backpropagation is gradient descent.” | Backpropagation computes gradients; gradient descent uses them to update parameters. |
| “Lower training loss always means a better model.” | `lr = 4.0` had the lowest training loss (`0.0349`) but worse validation loss (`0.1566`) than `lr = 2.0` (`0.1383`). |
| “A gradient check is unnecessary if the loss goes down.” | A wrong backward pass can still decrease the loss slowly. The check took milliseconds and gives quantitative confidence (`3.379 × 10^-9`). |
| “Tune hyperparameters on the test set.” | Use validation; touch test once at the end. On 100 points, one error is 1 percentage point. |
| “Softmax and BCE are separate; the gradient must be messy.” | Sigmoid + BCE has `dZ2 = (A2 − Y)/m`; softmax + cross-entropy has the same clean form. The derivatives cancel. |
| “Neural networks need big data and GPUs.” | This 33-parameter network trains in about 2–3 seconds on a laptop CPU and scores 99.00% on 100 test points. That is a teaching-scale result, not a claim about every problem. |
| “Fitting the standardiser on all data is harmless.” | It lets validation and test statistics into preprocessing. Fit on train, apply to all. |

### Summary

- Losses: MSE for regression, BCE for binary probabilities, cross-entropy for multi-class; BCE punishes confident mistakes strongly.
- Gradient: partial derivatives for every parameter; sign gives direction, magnitude gives steepness.
- Backpropagation: chain rule from output to input; `dZ2 = (A2 − Y)/m` for sigmoid + BCE; every gradient matches a parameter shape.
- Gradient descent: `θ ← θ − η ∇L`; learning rate chosen on validation; too small underfits, too large overshoots.
- Gradient check: central differences on a few samples; relative error should be below `1e-6`.
- Honest evaluation: train / validation / test; test once; report the test size and error count.
- Verified run: 2–8–1 network, 33 parameters, 2,000 epochs, `lr = 2.0`; train `98.33%`, validation `95.00%`, test `99.00%` (99/100); precision `1.00`, recall `0.98`.

### Check your understanding

<details>
<summary>Show answer — 1. MSE and BCE on the same predictions</summary>

`y = [1, 0]`, `p = [0.7, 0.4]`: MSE `= [(1−0.7)² + (0−0.4)²] / 2 = (0.09 + 0.16)/2 = 0.125`. BCE `= −½[ln 0.7 + ln 0.6] = −½[−0.35667 − 0.51083] = 0.43375`. The two numbers are on different scales; BCE grows much faster as the correct-class probability approaches zero.

</details>

<details>
<summary>Show answer — 2. One gradient step for a single neuron</summary>

`x = 2.0`, `w = 1.0`, `b = 0.0`, `y = 1.0`, sigmoid output, BCE, `η = 0.1`.

- `z = 2.0`; `p = σ(2.0) = 0.8808`; `L = −ln(0.8808) = 0.1269`.
- `dL/dz = p − y = −0.1192`; `dL/dw = (p − y)x = −0.2384`; `dL/db = −0.1192`.
- Update: `w = 1.0 − 0.1(−0.2384) = 1.02384`; `b = 0.0 − 0.1(−0.1192) = 0.01192`.
- New `z = 2(1.02384) + 0.01192 = 2.05960`; new `p = σ(2.0596) = 0.8869`; new loss `= 0.1200`, lower than `0.1269`.

</details>

<details>
<summary>Show answer — 3. Gradient check relative error</summary>

Analytic gradient `0.500`, numerical gradient `0.510`: relative error `= |0.500 − 0.510| / (0.500 + 0.510) = 0.010 / 1.010 = 0.0099`, about 1%. That is far above the `1e-6` threshold, so the check fails and points to a bug in the backward pass (or in the finite-difference implementation). Common causes: a missing `1/m`, a transpose error, or a forgotten activation derivative.

</details>

<details>
<summary>Show answer — 4. Test-set arithmetic</summary>

With 200 test points and 4 errors: accuracy `= 196/200 = 98.00%`. One error is `100/200 = 0.5` percentage points. A report should say “196 of 200 correct (98.00%), 4 errors”, not present the number as if it were exact on all future data. With 100 test points, one error is 1 percentage point (the Demo 2 case).

</details>

<details>
<summary>Show answer — 5. Backpropagation vs gradient descent</summary>

Backpropagation is an algorithm that computes `∂L/∂θ` for every parameter by applying the chain rule backward through the network, reusing forward activations. Gradient descent is the update rule that uses those gradients: `θ ← θ − η ∂L/∂θ`. Backprop produces numbers; gradient descent consumes them. A wrong learning rate is a gradient-descent problem; wrong gradient values are a backpropagation problem.

</details>

<details>
<summary>Show answer — 6. Bridge to PyTorch</summary>

`X @ W + b` becomes `nn.Linear`; sigmoid or ReLU becomes `torch.sigmoid` or `nn.ReLU`; BCE becomes `nn.BCEWithLogitsLoss` (which fuses sigmoid and loss) or `nn.BCELoss`; the hand-written backward becomes `loss.backward()`, which fills `.grad` on every parameter via autograd; and `p -= lr * g` becomes `optimizer.step()` after `optimizer.zero_grad()`. The learning rate moves into the optimizer, for example `torch.optim.SGD(model.parameters(), lr=2.0)`.

</details>

### Bridge to Week 5: PyTorch

| Week 4 (NumPy) | Week 5 (PyTorch) | What changes |
|---|---|---|
| `X @ W + b` | `nn.Linear(n_in, n_out)` | Layer object holds weights and bias; handles batches |
| `sigmoid`, `relu` | `torch.sigmoid`, `nn.ReLU` | Same functions on tensors |
| `bce_loss` | `nn.BCEWithLogitsLoss` | Fuses sigmoid + BCE for numerical stability |
| `backward` | `loss.backward()` | Autograd records the forward graph and fills `.grad` |
| `p -= lr * g` | `optimizer.step()` | Optimizer updates all parameters; `zero_grad()` clears old gradients |
| manual loop over data | `DataLoader` | Batching, shuffling, and loading |
| CPU NumPy arrays | tensors on CPU or GPU | Same operations, optional GPU acceleration |

PyTorch automates the backward pass, but it does not remove the need to understand shapes, activation derivatives, or the difference between training and validation. Because you wrote the loop by hand, you will recognise what `loss.backward()`, `optimizer.step()`, and `optimizer.zero_grad()` do when something goes wrong.

### Homework

1. **Exercise 2 — Activations and losses (~25 min).** Implement and plot the activations, implement MSE and BCE, run the stability checks, and answer the reflection questions.
2. **Exercise 3 — Backpropagation and a small training loop (~30 min).** Complete the forward and backward functions for a 2–2–1 network, run the gradient check, apply one gradient-descent step, and train the 2–4–1 XOR network.
3. **Assignment (20 points).** Build, train, and analyse your own NumPy neural network on two moons or another approved synthetic binary dataset. Implement forward and backward propagation, pass a gradient check, plot the loss curve, evaluate on a held-out test set, compare at least three learning rates or one ablation on validation data, and write a 400–600 word report with a **“Tools used”** disclosure. Full brief in `assignment/assignment.md`; rubric in `assignment/rubric.md`. Due before Week 5, Session 1.

### Preview: Week 5

Tensors and CPU/GPU, reshaping, automatic differentiation, `nn.Module`, `DataLoader`, loss functions and optimizers, a complete training and evaluation loop, an MNIST classifier, and saving and loading models. Every concept maps to something you implemented by hand this week.
