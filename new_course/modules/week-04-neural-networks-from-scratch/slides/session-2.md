---
marp: true
theme: week08
paginate: true
size: 16:9
footer: From Scratch to Edge AI · Week 4 · Session 2
---

<!-- _class: lead -->

# Teaching a network to learn

## Week 4 · Session 2 — Neural Networks from Scratch

105 minutes · Laptop with NumPy · Demo 2 runs in about 2–3 s · No GPU needed

> **Week 4 takeaway:** A neural network is a stack of simple, differentiable functions: forward propagation computes a prediction, and backpropagation computes how to change every weight to make it better.

<!--
Speaker notes (0:00:00–0:02:00). Welcome back. In Session 1 you computed predictions by hand: weighted sums, activations, shapes. Today we make the network learn. Here is the takeaway again: “A neural network is a stack of simple, differentiable functions: forward propagation computes a prediction, and backpropagation computes how to change every weight to make it better.” Say it with me. By 1:45 you will have watched a 33-parameter network trained from scratch reach 99.00% on 100 held-out test points, and you will know exactly why that number needs a caveat. The break is at 0:48; the live-coded demo starts at 1:10.
-->

---

## Session 2 at a glance

**By the end of this session you can:**

- **LO4** — Compute MSE and binary cross-entropy, and explain which fits regression and which fits classification.
- **LO5** — Explain gradients, backpropagation (the chain rule), and gradient descent; compute gradients for a small network.
- **LO6** — Implement forward and backward propagation in NumPy and verify the gradients with finite differences.
- **LO7** — Train a network with a train/validation/test split, compare learning rates, and evaluate honestly.
- **LO8** — Map each NumPy step to its PyTorch equivalent for Week 5.

**Agenda:** Recap & losses (28 min) → Gradients & backprop (20) → Break (10) → Worked step, check & live coding (24) → Learning rates (5) → Final test evaluation (4) → Misconceptions, wrap-up & homework (14) — total 105 minutes

<!--
Speaker notes (0:02:00–0:05:00). Walk the objectives. Notice the balance: about half the session is concepts and hand calculations, half is the live-coded demo and its results. Checkpoint 3 on losses is at 0:21; the break is at 0:48; Demo 2 begins at 1:10. The assignment briefing is at 1:40. Tell students that the gradient check is not optional decoration: it is how we know the hand-written backward pass is correct.
-->

---

## Recap: from forward pass to learning

- **Forward pass (Session 1):** `Z1 = X W1 + b1`, `A1 = f(Z1)`, `Z2 = A1 W2 + b2`, `p = g(Z2)`.
- Hand-set weights produce predictions, but the network has not learned yet.
- **The learning loop:**
  1. **Forward:** compute a prediction for the batch.
  2. **Loss:** turn “how wrong?” into one number.
  3. **Backward:** compute the gradient of the loss for every parameter.
  4. **Update:** take a small step opposite the gradient. Repeat.
- Two separate questions: *how wrong?* (loss) and *which way should each weight move?* (gradient).

<!--
Speaker notes (0:05:00–0:08:00). Draw the four-step loop as a cycle. Forward gives predictions; the loss collapses the error across all samples into one scalar; backpropagation computes the partial derivative of that scalar with respect to every weight and bias; the update changes each parameter a little. Emphasise that the loss is a single number, which is what makes the chain rule applicable. In the next four slides we build step two; then we build step three.
-->

---

## Loss functions: measuring wrongness

- A **loss** `L(y, ŷ)` maps predictions to one number; lower is better.
- **Regression** (predict a number) → mean squared error (MSE).
- **Classification** (predict a probability) → cross-entropy.
- Training minimises the **mean loss** over the training batch; validation loss monitors generalisation.
- Loss is **not accuracy**: a model can be accurate and overconfident, and its loss reveals that.

> The loss must be differentiable with respect to the parameters — that is why we do not train on accuracy directly.

<!--
Speaker notes (0:08:00–0:12:00). Ask why we do not just minimise accuracy: accuracy is a step function of the parameters, with zero gradient almost everywhere and no information about how close a wrong prediction was. A loss like MSE or cross-entropy is smooth and tells every parameter which way to move. Point out that we have two losses because we have two kinds of output: a real number and a probability. The demo uses binary cross-entropy because the output is a probability of class one.
-->

---

## Mean squared error (MSE)

```text
MSE = (1/n) Σ_i (y_i − ŷ_i)²
```

- Penalises large errors quadratically; the units are squared, so report RMSE if units matter.
- Gradient with respect to a prediction: `∂L/∂ŷ_i = (2/n)(ŷ_i − y_i)`.
- Worked example: `y = [1, 0, 1]`, `ŷ = [0.9, 0.1, 0.8]`
  - errors: `0.1, −0.1, 0.2`
  - squares: `0.01, 0.01, 0.04`
  - mean: `0.06 / 3 = 0.02`
- Natural for regression, e.g. calibrating a sensor reading to a reference instrument.

<!--
Speaker notes (0:12:00–0:16:00). Derive the worked example in three steps: pad the errors, square them, average. The result is 0.02. Then read the gradient: for each prediction, the derivative is two over n times prediction minus label. Notice the gradient is zero when the prediction is perfect, and grows linearly with the error. That is exactly what gradient descent needs. MSE is the loss used in the sensor-calibration case study in the module.
-->

---

<!-- _class: compact -->

## Cross-entropy: binary and multi-class

```text
BCE = −(1/n) Σ_i [ y_i ln p_i + (1 − y_i) ln(1 − p_i) ]
CE  = −Σ_c y_c ln p_c            (multi-class, one-hot y)
```

- `p_i` is the predicted probability of class 1; `y_i` is 0 or 1.
- Confident and right (`y = 1`, `p = 0.99`): `−ln 0.99 = 0.0101`.
- Confident and wrong (`y = 1`, `p = 0.01`): `4.6052` — compared with MSE `0.9801`.
- Pairs with a sigmoid output; the combined gradient is simply `p − y`.
- Clip `p` to `[1e−12, 1 − 1e−12]` before taking the log.
- **Multi-class:** softmax `p = [0.7, 0.2, 0.1]`, true class 1 → `CE = −ln(0.2) = 1.609` (only the true class contributes).

> Cross-entropy punishes confident mistakes, which is what a probability model should do.

<!--
Speaker notes (0:16:00–0:21:00). Read the formula as two cases: if the label is one, only the log p term survives; if the label is zero, only the log of one minus p term survives. Check the confident-and-wrong case: log of 0.01 is minus 4.605, with the minus sign in front gives 4.605. MSE for the same prediction is only 0.98, because squaring a small probability difference hides how catastrophic a confident error is. The combined sigmoid-plus-BCE gradient being p minus y is why the backward pass is so clean; we will use it on the next slides. For multi-class classification, softmax probabilities pair with categorical cross-entropy: CE equals minus the sum over classes of y_c ln p_c, and since the label is one-hot only the true class contributes. For p = [0.7, 0.2, 0.1] and true class 1, CE is minus ln 0.2 = 1.609, which is the same calculation as quiz A7.
-->

---

## Checkpoint 3 — compute MSE and BCE

1. `y = [1, 0]`, `ŷ = [0.7, 0.4]`. Compute the MSE.
2. Treat the same prediction as probabilities `p = [0.7, 0.4]` for the same labels and compute the BCE.
3. For one sample with `y = 1` and `p = 0.99`, compute BCE and MSE. Then repeat for a confident mistake: `y = 1`, `p = 0.01`. Which loss punishes the mistake more?

> Four minutes; show the substitution for every part.

<!--
Speaker notes (0:21:00–0:25:00). Give students three minutes of work and use the last minute to circulate. Hints: for MSE, square the differences and average; for BCE, substitute into the two terms and be careful with the minus sign. For part 3, compare 4.605 with 0.980. Do not reveal the answers until most students have attempted all three parts.
-->

---

## Checkpoint 3 — answers

**1. MSE:** errors `0.3, −0.4`; squares `0.09, 0.16`; mean `0.25 / 2 = 0.125`.

**2. BCE:** `−½[ln 0.7 + ln(1 − 0.4)] = −½[−0.35667 − 0.51083] = 0.43375`.

**3. One sample, `y = 1`:**

| `p` | BCE `= −ln p` | MSE `= (1 − p)²` |
|---:|---:|---:|
| 0.99 | 0.01005 | 0.0001 |
| 0.01 | **4.60517** | **0.98010** |

> A confident mistake costs about 4.7× more under BCE than under MSE.

<!--
Speaker notes (0:25:00–0:28:00). Work through the table. For p equals 0.01, the BCE is minus natural log of 0.01, which is 4.60517; MSE is 0.99 squared, 0.9801. The ratio is about 4.7. Emphasise that the gradient of BCE with a sigmoid is p minus y, so a confident mistake produces a large gradient and a large correction, while the same mistake under MSE with sigmoid has a gradient that includes an extra sigmoid-derivative factor and can be much smaller.
-->

---

## Gradients: the slope of the loss

- A **gradient** `∇_θ L` collects the partial derivatives with respect to every parameter: how `L` changes if each parameter changes slightly.
- The **sign** gives the direction: if `∂L/∂θ > 0`, increasing `θ` increases the loss, so decrease `θ`.
- The **magnitude** gives steepness; at a minimum, the gradient is zero.
- Example: `L(w) = (w − 3)²`; `dL/dw = 2(w − 3)`. At `w = 0`, the gradient is `−6`: increase `w` to reduce the loss.
- A network has many parameters, so we need an efficient algorithm: **backpropagation**.

<!--
Speaker notes (0:28:00–0:32:00). Start with the one-dimensional picture: the derivative is the slope of the loss curve. At w equals zero the slope is minus six, so moving to the right lowers the loss. In a network, the loss depends on dozens or millions of parameters, and changing one parameter changes all the downstream activations. Backpropagation computes all those partial derivatives in one backward sweep, at roughly the cost of one forward pass.
-->

---

<!-- _class: compact -->

## Gradient descent and the learning rate

- **Update rule:** `θ ← θ − η ∇_θ L`, where `η` is the **learning rate**.
- Worked: `w = 0`, `∂L/∂w = −0.5`, `η = 0.5` → `w ← 0 − 0.5(−0.5) = 0.25`.
- `η` too small: slow progress, underfits within the epoch budget.
- `η` too large: steps overshoot, loss bounces or validation loss rises.
- **Full-batch** gradient descent uses all training samples per step; **mini-batch** uses a subset. Demo 2 uses full-batch.

<img src="figures/gradient_descent.png" alt="Illustration of gradient descent: a ball moves down a curved loss surface in small steps toward the minimum, with each step following the negative slope." style="width: 35%;">

<!--
Speaker notes (0:32:00–0:36:00). The update is always parameter minus learning rate times gradient. Do the one-dimensional arithmetic: minus 0.5 times minus 0.5 is plus 0.25. The learning rate is a hyperparameter, not learned from the data; we choose it on validation data. Point at the gradient-descent diagram: each step moves downhill, and the step size is the slope scaled by eta. In Session 2's demo, five learning rates from 0.01 to 4.0 will show underfitting at the low end and overshoot at the high end.
-->

---

<!-- _class: compact -->

## Backpropagation: the chain rule

- **Backpropagation** computes the gradient of a scalar loss with respect to every parameter, walking backward from the output and reusing forward values.
- **Chain rule:** if `L` depends on `z` and `z` depends on `w`, then `dL/dw = dL/dz · dz/dw`.
- Forward pass caches `Z` and `A`; the backward pass multiplies local derivatives layer by layer.
- Every gradient has the same shape as the parameter it updates: `dW` like `W`, `db` like `b`.
- Backpropagation **computes** gradients; gradient descent **uses** them.

<img src="figures/backpropagation.png" alt="Diagram of backpropagation through a neural network: errors and gradients flow from the output layer backward through the hidden layers toward the inputs." style="width: 34%;">

<!--
Speaker notes (0:36:00–0:40:00). Use the chain-rule sentence as the definition. For a composition of functions, multiply the local derivatives along the path. Backprop is an efficient bookkeeping scheme for doing this for every parameter in a network, not a different kind of calculus. Emphasise the distinction from gradient descent: backprop produces numbers, gradient descent consumes them. That distinction is a common quiz question and a common source of confusion.
-->

---

## Backprop through the output and hidden layers

For a batch of `m` samples with sigmoid outputs and BCE:

```text
Output layer:
  dZ2 = (A2 − Y) / m              # sigmoid + BCE derivative cancel
  dW2 = A1.T @ dZ2
  db2 = sum(dZ2, axis=0, keepdims=True)

Hidden layer:
  dA1 = dZ2 @ W2.T
  dZ1 = dA1 * A1 * (1 − A1)       # sigmoid derivative
  dW1 = X.T @ dZ1
  db1 = sum(dZ1, axis=0, keepdims=True)
```

- The `1/m` comes from the mean loss; every matrix multiply matches the forward pass in reverse.
- For ReLU hidden units, replace `A1 * (1 − A1)` with `(Z1 > 0)`.

<!--
Speaker notes (0:40:00–0:44:00). Explain the first line carefully: the derivative of BCE through a sigmoid simplifies to a2 minus y, per sample, divided by the batch size. Then dW2 is the transpose of the hidden activations times dZ2, because W2 multiplied A1 in the forward pass. The hidden layer receives dA1 equal to dZ2 times W2 transpose, then multiplies by the local sigmoid derivative. Every line mirrors a forward-pass line. If the hidden activation were ReLU, the derivative would be one where z1 is positive and zero elsewhere.
-->

---

<!-- _class: dense -->

## Worked backward pass: a 2 → 2 → 1 network

One sample: `x = [1.0, 2.0]`, `y = 1.0`; `W1 = [[0.2, −0.3], [0.4, 0.1]]`, `b1 = [0.0, 0.1]`; `W2 = [[0.5], [−0.2]]`, `b2 = [0.0]`.

**Forward:** `z1 = [1.0, 0.0]`; `a1 = [0.7311, 0.5000]`; `z2 = 0.2655`; `a2 = 0.5660`; loss `= 0.5692`.

**Backward:**

- `dZ2 = a2 − y = −0.4340`
- `dW2 = [a1_0 · dZ2, a1_1 · dZ2] = [−0.3173, −0.2170]`; `db2 = −0.4340`
- `dA1 = dZ2 · W2ᵀ = [−0.2170, +0.0868]`
- `dZ1 = dA1 ⊙ [a1(1 − a1)] = [−0.2170, 0.0868] ⊙ [0.1966, 0.2500] = [−0.0427, +0.0217]`
- `dW1 = xᵀ dZ1 = [[−0.0427, 0.0217], [−0.0853, 0.0434]]`; `db1 = [−0.0427, 0.0217]`

<!--
Speaker notes (0:44:00–0:48:00). Work through the numbers slowly. The forward values were computed earlier: a1 is sigmoid of one and zero, giving 0.7311 and 0.5; z2 is 0.2655; a2 is 0.5660; the negative log of 0.5660 is 0.5692. Then dZ2 is a2 minus one, minus 0.4340. Each dW2 entry is the corresponding hidden activation times dZ2. For the hidden layer, dA1 is dZ2 times W2 transpose, giving minus 0.2170 and plus 0.0868; multiply elementwise by a1 times one minus a1, giving 0.1966 and 0.25. The resulting dZ1 is minus 0.0427 and plus 0.0217. Outer product with the input gives dW1. Pause here for the break; after the break we apply these gradients.
-->

---

<!-- _class: lead -->

# Break

## 10 minutes

When we return: one gradient-descent step, a gradient check, and live coding.

<!--
Speaker notes (0:48:00–0:58:00). Break slide. Hold for ten minutes. Do not fill the silence. When students return, we apply the gradients from the worked example and then open Demo 2.
-->

---

<!-- _class: compact -->

## Worked example: one gradient-descent step

From the previous slide: `a2 = 0.5660`, loss `0.5692`. Use `η = 0.5`.

- `W2 ← [0.5, −0.2] − 0.5[−0.3173, −0.2170] = [0.6586, −0.0915]`; `b2 ← 0.2170`
- `W1 ← [[0.2213, −0.3109], [0.4427, 0.0783]]`; `b1 ← [0.0213, 0.0891]`
- Forward again: `a1 = [0.7555, 0.4837]`; `z2 = 0.6703`; `a2 = 0.6616`.
- New loss: `−ln(0.6616) = 0.4131`.

```text
loss: 0.5692  →  0.4131   (a decrease of 0.1560)
```

> The gradient pointed in the direction that increases the loss, so we stepped the other way.

<!--
Speaker notes (0:58:00–1:02:00). Show the update for one weight: W2 first entry 0.5 minus 0.5 times minus 0.3173 equals 0.6586. Repeat for b2 and the W1 entries. Then run the forward pass with the new parameters: z1 is 1.128 and minus 0.065; a1 is 0.7555 and 0.4837; z2 is 0.6703; a2 is 0.6616. The loss drops from 0.5692 to 0.4131. That is gradient descent in one picture: follow the negative gradient and the loss falls.
-->

---

## Gradient checking: trust, but verify

- Finite-difference estimate for each parameter element:

```text
g_num(θ) = ( L(θ + ε) − L(θ − ε) ) / (2ε),   ε = 1e-5
rel error = |g_analytic − g_num| / max(|g_analytic| + |g_num|, 1e-12)
```

- **Demo 2:** 33 parameters, 5 samples → max relative error **3.379 × 10⁻⁹** (PASS).
- **Exercise 3:** one sample, 9 parameters → max relative error **1.459 × 10⁻¹⁰** (PASS).
- A relative error above `1e-6` points to a bug: wrong shape, missing sign, or forgotten activation derivative.
- Expensive per element, so check a few samples and then trust the analytic gradients.

<!--
Speaker notes (1:02:00–1:06:00). Explain the central difference: nudging a parameter up and down by a tiny epsilon estimates the slope without needing calculus. The relative error puts small and large gradients on the same scale. The demo's check on 33 parameters takes milliseconds and returns 3.379 times ten to the minus nine. If a student's check fails, the most common causes are forgetting the batch mean, multiplying matrices in the wrong order, or dropping the hidden sigmoid derivative.
-->

---

<!-- _class: code-sm -->

## The training loop

```python
params = init_params(seed=42)
for epoch in range(epochs):
    y_prob, cache = forward(X_train, params)   # 1. forward
    loss = bce_loss(y_train, y_prob)           # 2. loss
    grads = backward(y_train, params, cache)   # 3. backward
    for p, g in zip(params, grads):
        p -= learning_rate * g                 # 4. update
```

- One **epoch** is one full pass over the training set; here, one full-batch step.
- Validation forward passes use no gradient and no update.
- Demo 2: 300 training points, 2,000 epochs, learning rate 2.0 → about 2–3 s on a laptop CPU.

<!--
Speaker notes (1:06:00–1:10:00). Read the loop out loud and map each line to the four-step cycle from the start of the session. The order matters: forward, loss, backward, update. The validation loss is computed with the updated parameters and never triggers an update. In Demo 2 the training set has 300 points, so one epoch is one full-batch step; 2,000 epochs is 2,000 forward-backward-update cycles. This is deliberately small so every step fits on screen.
-->

---

<!-- _class: compact -->

## Demo 2, part 1: data and forward pass

- `demos/week04_demo_2_train_numpy_network.ipynb` — 500 two-moons points, noise 0.18, seed 42.
- Stratified split: **300 train / 100 validation / 100 test**; each subset is 50/50 class balanced.
- Standardiser fitted on **train only**: mean `[0.4942, 0.2702]`, std `[0.8780, 0.5094]`; reused unchanged on validation and test.
- Network 2–8–1, sigmoid hidden and output, **33 parameters**; initial training loss `0.6839`, initial accuracy `54.33%`.

<img src="figures/data_splits.png" alt="Three scatter panels of the two-moons dataset: train with 300 samples, validation with 100 samples, and test with 100 samples; each panel shows class 0 blue circles and class 1 orange triangles with the same two-crescent shape." style="width: 76%;">

<!--
Speaker notes (1:10:00–1:14:00). Open the notebook and run Section 1 live. Ask why the standardiser is fitted on the training split only: because the validation and test sets must not influence any decision, including the feature scaling. Point at the three panels: the split is stratified, so each subset keeps the same crescent shape. Then run the forward-pass cell: the first probabilities are near 0.5 and the loss is 0.6839, close to log two. That is the loss of a coin flip, as expected for random weights.
-->

---

<!-- _class: code-sm -->

## Demo 2, part 2: backward pass live-coded

```python
def backward(y_true, params, cache):
    W1, b1, W2, b2 = params
    X, A1, A2 = cache["X"], cache["A1"], cache["A2"]
    m = X.shape[0]
    y_col = y_true.reshape(-1, 1)
    dZ2 = (A2 - y_col) / m
    dW2 = A1.T @ dZ2
    db2 = np.sum(dZ2, axis=0, keepdims=True)
    dA1 = dZ2 @ W2.T
    dZ1 = dA1 * A1 * (1.0 - A1)
    dW1 = X.T @ dZ1
    db1 = np.sum(dZ1, axis=0, keepdims=True)
    return [dW1, db1, dW2, db2]
```

- Shapes: `dW1 (2, 8)`, `db1 (1, 8)`, `dW2 (8, 1)`, `db2 (1, 1)` — each matches its parameter.
- Gradient check prints **3.379 × 10⁻⁹** and `PASS`.

<!--
Speaker notes (1:14:00–1:18:00). Type the backward function live, or step through the notebook cell. Before running, ask students to predict the shape of dW1: same as W1, two by eight. Point at the `1/m` and at the hidden sigmoid derivative. Then run the gradient-check cell: 33 parameters on five samples, max relative error 3.379 times ten to the minus nine, PASS. This is the moment where the hand-derived formulas from slides 12 and 13 are confirmed by an independent numerical method.
-->

---

<!-- _class: compact -->

## Demo 2, part 3: training loop and loss curve

- Learning rate `2.0`, `2,000` full-batch epochs; seed 42.
- Loss: `0.6839` (epoch 0) → `0.2658` (100) → `0.0762` (1,000) → `0.0442` (1,999); validation `0.1383`.
- Train accuracy `98.33%`; validation accuracy `95.00%`.
- Both curves fall smoothly; validation sits above train, as expected, and the gap is modest.

<img src="figures/loss_curve.png" alt="Two line charts of training and validation binary cross-entropy over 2,000 epochs: the training loss in blue and validation loss in orange both fall from about 0.68 to 0.044 and 0.138 respectively; the right panel uses a log scale." style="width: 72%;">

<!--
Speaker notes (1:18:00–1:22:00). Run the training cell and the loss-curve cell. Point at the log-scale panel: a straight line on a log plot would mean exponential decay, while here the curve bends and flattens. The validation loss has a small early plateau and then follows the training loss down. Ask: is the model overfitting? The gap is modest and both losses are still improving, so not badly on this dataset. But we should not choose the learning rate from training loss alone; that is the next slide.
-->

---

<!-- _class: compact -->

## Learning-rate comparison

- Same network, seed, and 2,000 epochs; five learning rates.
- `lr = 0.01`: val loss `0.4000`, val acc `85.00%` — underfits.
- `lr = 2.0`: val loss **`0.1383`**, val acc `95.00%` — selected on validation.
- `lr = 4.0`: lowest train loss `0.0349`, but val loss rises to `0.1566` — steps overshoot.
- Choosing on validation picks `2.0`; choosing on training loss would wrongly pick `4.0`.

<img src="figures/lr_comparison.png" alt="Two panels: left, validation loss curves on a log scale for learning rates 0.01, 0.1, 1.0, 2.0, and 4.0; right, bar chart of final validation accuracy at 85%, 85%, 95%, 95%, and 95%, with the lr=2.0 bar outlined and labelled selected." style="width: 72%;">

<!--
Speaker notes (1:22:00–1:27:00). Before opening the test set, run the comparison cell. The very small rates are still far from converged at 2,000 epochs. The rate 4.0 drives training loss lowest, but its validation loss is worse and its curves are less smooth. The selected rate is 2.0, with the lowest validation loss 0.1383. This is the payoff of keeping a validation split: the test split is still untouched, and the decision was made on data the model did not fit. Keep the test section closed until the next slide. Mention that in the assignment they will do a similar ablation or learning-rate comparison and explain it.
-->

---

<!-- _class: compact -->

## Demo 2, part 4: decision boundary and honest test evaluation

- Held-out test (opened once, after selection): **99.00%** (99/100); test loss `0.0306`.
- Confusion matrix: TP 49, TN 50, FP 0, FN 1; precision `1.00`, recall `0.98`.
- One mistake: a class-1 point predicted at probability `0.3722`.
- On 100 test points, **one error = 1 percentage point**; report the test size and error count, not just the percentage.

<img src="figures/decision_boundary.png" alt="Two panels showing the learned decision boundary as a black contour over a blue-to-orange probability field, with training points on the left and held-out test points on the right; the boundary curves between the two moons." style="width: 68%;">

<!--
Speaker notes (1:27:00–1:31:00). The learning rate is selected on validation at 2.0; the test split is still untouched. Now run the final test-evaluation cell. The model gets 99 of 100 unseen points right; the single error is a class-one point near the overlap, predicted at probability 0.3722. Show the decision boundary: it is curved, which a linear model could not do. Then make the honest-evaluation point: 99 out of 100 is not the same as 9,900 out of 10,000; one error moves the number by a full percentage point. Report the denominator and the error count, and treat the test split as a small sample. Remind students that the test set was opened only after the learning rate was chosen.
-->

---

<!-- _class: dense -->

## Common misconceptions and failure modes

| Myth | Reality |
|---|---|
| “Backpropagation is gradient descent.” | Backprop **computes** gradients; gradient descent **uses** them to update parameters. |
| “Lower training loss always means a better model.” | `lr = 4.0` had the lowest train loss (`0.0349`) but worse validation loss (`0.1566`) than `lr = 2.0` (`0.1383`). |
| “A gradient check is optional.” | Silent backprop bugs train slowly or wrongly; 33 parameters on 5 samples took milliseconds and gave `3.4 × 10⁻⁹` relative error. |
| “Tune hyperparameters on the test set.” | Use validation; evaluate test once at the end. On 100 test points, one error is 1 pp. |
| “Neural networks always need big data and GPUs.” | This 33-parameter network trains in about 2–3 s on a laptop CPU and scores 99.00% on 100 test points. |

<!--
Speaker notes (1:31:00–1:36:00). Ask students to restate each myth before revealing the reality. The first row is the distinction that shows up in the quiz. The second row uses the learning-rate table: training loss alone would pick 4.0, validation picks 2.0. The third row explains why we wrote the gradient check: a wrong dW shape or a missing sigmoid derivative may still run. The fourth row is the discipline of the three-way split. The fifth row is an honest note about scale: this result does not mean every network is tiny or easy.
-->

---

## Key takeaways and bridge to PyTorch

- **Loss:** MSE for regression; BCE for binary probability; softmax + cross-entropy for multi-class.
- **Backprop:** chain rule from output to input; `dZ2 = (A2 − Y)/m` for sigmoid + BCE; every gradient matches a parameter shape.
- **Gradient descent:** `θ ← θ − η ∇L`; choose `η` on validation; slow if too small, unstable if too large.
- **Honest evaluation:** train / validation / test; test once; report the test size and error count.
- **Verified result:** 33-parameter 2–8–1 network, 2,000 epochs, `lr = 2.0`; test accuracy **99.00%** (99/100).

| Week 4 NumPy | Week 5 PyTorch |
|---|---|
| `X @ W + b` | `nn.Linear` |
| sigmoid / ReLU | `torch.sigmoid` / `nn.ReLU` |
| BCE loss | `nn.BCEWithLogitsLoss` (more stable) |
| hand-written `backward` | `loss.backward()` (autograd) |
| `p -= lr * g` | `optimizer.step()` after `zero_grad()` |

<!--
Speaker notes (1:36:00–1:40:00). Recite the takeaway. Then point at the mapping table: every line of code you wrote this week has a PyTorch counterpart. The big difference is autograd: PyTorch records operations in the forward pass and calls backward for you. The benefit is convenience and speed of experimentation; the risk is that you can no longer see the mathematics. Because you wrote it by hand, you will know what optimizer.zero_grad, loss.backward, and optimizer.step actually do when something goes wrong in Week 5.
-->

---

<!-- _class: compact -->

## Homework, assignment briefing, and next week

**Before Week 5, Session 1**

- **Exercise 2 — Activations and losses (~25 min):** implement, plot, and compare MSE and BCE; stability checks.
- **Exercise 3 — Backpropagation and training (~30 min):** worked backward pass, gradient check, one update, XOR training loop.
- **Assignment (20 points):** build, train, and analyse your own NumPy network on two moons; forward/backprop, gradient check, loss curve, ablation or learning-rate comparison, honest test evaluation, 400–600 word report **with a “Tools used” disclosure**. Due before Week 5, Session 1.

**Next — Week 5: Deep Learning with PyTorch**

Tensors and CPU/GPU, reshaping, autograd, `nn.Module`, DataLoaders, loss and optimizer, an MNIST classifier, and save/load.

<!--
Speaker notes (1:40:00–1:45:00). Assign Exercises 2 and 3, about 55 minutes combined, then walk through the assignment at a high level: students may use the two-moons generator from the module or another approved synthetic binary dataset, but they must write forward, backward, and the training loop themselves, pass a gradient check, compare at least three learning rates or one ablation on validation data, and report on the test set once. The report is 400 to 600 words and must include the Tools used disclosure required by the assessment policy. Point to assignment.md and rubric.md. Preview Week 5: tensors, autograd, nn.Module, DataLoader, and an MNIST classifier. Answer final questions and stop recording.
-->
