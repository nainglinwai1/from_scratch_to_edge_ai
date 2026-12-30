---
marp: true
theme: week08
paginate: true
size: 16:9
footer: From Scratch to Edge AI · Week 4 · Session 1
---

<!-- _class: lead -->

# From neurons to predictions

## Week 4 · Session 1 — Neural Networks from Scratch

105 minutes · Laptop, paper, and NumPy · No board or GPU needed

> **Week 4 takeaway:** A neural network is a stack of simple, differentiable functions: forward propagation computes a prediction, and backpropagation computes how to change every weight to make it better.

<!--
Speaker notes (0:00:00–0:02:00). Welcome to Week 4. Last week you trained classical models: logistic regression, KNN, decision trees. Today we open up the neuron itself and build a forward pass by hand. Here is our compass for both sessions: “A neural network is a stack of simple, differentiable functions: forward propagation computes a prediction, and backpropagation computes how to change every weight to make it better.” Let me say that again. “A neural network is a stack of simple, differentiable functions: forward propagation computes a prediction, and backpropagation computes how to change every weight to make it better.” Today is predictions: weighted sums, activations, shapes. Session 2 is learning: loss, gradients, backpropagation, and a NumPy network trained from scratch. No board or GPU is needed.
-->

---

## Where we are: from classical ML to neural networks

| Week | What you learned | How it connects today |
|---|---|---|
| 2 | NumPy arrays and broadcasting | A batch is one array; a layer is `X @ W + b` |
| 3 | Logistic regression, train/test splits, metrics | One neuron with sigmoid **is** logistic regression |
| **4 (now)** | Neurons, activations, forward propagation, backpropagation | Build a neural network in pure NumPy |
| 5 | PyTorch tensors, autograd, `nn.Module` | Every step here becomes a library call |

> Session 1: how a network **computes**. Session 2: how a network **learns**.

<!--
Speaker notes (0:02:00–0:05:00). Point out the continuity. In Week 3, logistic regression computed a weighted sum and a sigmoid. A neuron does exactly that. A network stacks many neurons into layers, and the matrix multiplications you already know from Week 2 do the work. Today we build the forward pass; in Session 2 we add the training loop. In Week 5, PyTorch replaces our hand-written loops, but the concepts stay identical.
-->

---

## Session 1 at a glance

**By the end of this session you can:**

- **LO1** — Compute a neuron's weighted sum `z = w · x + b` and explain the roles of weights and bias.
- **LO2** — Compare sigmoid, tanh, ReLU, and softmax: formulas, ranges, derivatives, and uses.
- **LO3** — Trace shapes through a multi-layer network, count parameters, and run a forward pass in NumPy.
- **LO8 (preview)** — Name the PyTorch component that will replace each NumPy step next week.

**Agenda:** Welcome (7 min) → Neurons (22) → Activations (16) → Break (10) → Forward pass, shapes & Checkpoint 2 (22) → Demo 1 & softmax (8) → Misconceptions (5) → Wrap-up & exit ticket (15) — total 105 minutes

<!--
Speaker notes (0:05:00–0:07:00). Walk through the objectives quickly. Two checkpoints structure the session: Checkpoint 1 on neuron arithmetic at 0:23, and Checkpoint 2 on shapes and parameter counts at 1:10. The break is at 0:45, right after activations. Demo 1 comes at 1:17. If time runs short later, the softmax slide can be compressed; the checkpoints and Demo 1 cannot be skipped.
-->

---

## Why go beyond a linear model?

- One sigmoid neuron = logistic regression: one straight decision boundary.
- Two moons interleave; no straight line separates them.
- A hidden layer learns **new features**; a non-linear activation bends the boundary.

<img src="figures/two_moons.png" alt="Scatter plot of 500 two-moons points: class 0 blue circles form an upper crescent and class 1 orange triangles form an interleaving lower crescent, so no straight line separates the classes." style="width: 36%;">

<!--
Speaker notes (0:07:00–0:11:00). Ask: “If I gave you these 500 points and asked for a straight line, how well could you do?” Let students answer: about 88–89% (a least-squares line reaches 88.6% on these 500 points), well short of perfect; the moons interleave in the middle. A linear model underfits. The fix is not a more complicated line; it is a hidden layer that transforms the inputs into new features, and a non-linear activation that lets the boundary curve. This is the same dataset we train on in Session 2.
-->

---

<!-- _class: compact -->

## The artificial neuron: weights, bias, and a weighted sum

- **Weight** `w_i`: how strongly input `x_i` pushes the score; the sign gives direction.
- **Bias** `b`: shifts the threshold; it is not attached to any input.
- **Weighted sum (pre-activation):** `z = w · x + b = Σ w_i x_i + b`.
- **Activation:** `a = f(z)` squashes, gates, or normalises the score.

<img src="figures/artificial_neuron.png" alt="Diagram of an artificial neuron: several inputs x1 to xn each multiplied by a weight w1 to wn enter a summation node with bias b, then pass through an activation function to produce output a." style="width: 34%;">

<!--
Speaker notes (0:11:00–0:15:00). Use the diagram: inputs on the left, weights as multipliers, the cell body as a sum plus bias, and the activation as the output gate. Emphasise two distinct knobs: a weight changes how much one feature matters and in which direction; the bias moves the whole threshold. Ask students to predict what happens if every weight is zero: the output is the activation of the bias, the same for every input. That is why random initialisation matters later.
-->

---

## Dot products and batches: one matrix multiply

- A layer with `n_in` inputs and `n_out` neurons has `W` of shape `(n_in, n_out)` and `b` of shape `(n_out,)`.
- One sample as a row: `z = x @ W + b`.
- A batch of `m` samples in rows: `Z = X @ W + b` → `(m, n_in) @ (n_in, n_out) + (n_out,)` → `(m, n_out)`.
- NumPy **broadcasts** `b` across all `m` rows; one multiply replaces `m` loops.

```python
X = np.array([[3.0, 7.0],
              [1.0, 2.0]])           # (2, 2): two samples, two features
W = np.array([[ 0.5, -0.2,  0.1],
              [ 0.2,  0.4, -0.3]])   # (2, 3): two inputs, three neurons
b = np.array([-1.0, 0.5, 0.0])       # (3,)
Z = X @ W + b                        # (2, 3)
```

<!--
Speaker notes (0:15:00–0:19:00). Predict shapes before revealing the result: two samples by two features, times two features by three neurons, gives two by three. Then the bias of shape three is broadcast across both rows. Stress the convention: samples are rows. That is why the data matrix multiplies on the left. The loop and vectorised versions agree; we verify that in Demo 1. Ask: what if X had 50 samples? Only the first dimension changes, to 50 by 3.
-->

---

## Worked example: one neuron, four numbers

- Predict an exam score from hours studied `x1 = 3.0` and hours slept `x2 = 7.0`.
- Weights `w = [0.5, 0.2]`, bias `b = -1.0`.

```text
z = 0.5 × 3.0 + 0.2 × 7.0 − 1.0
  = 1.5 + 1.4 − 1.0
  = 1.9
```

- Step activation: `z ≥ 0` → `1`.
- Sigmoid activation: `1 / (1 + e^−1.9) = 0.8699`.
- Change the bias to `b = -2.0`: `z = 0.9`, sigmoid `= 0.7109`; the weights did not change, but the threshold did.

<!--
Speaker notes (0:19:00–0:23:00). Work the arithmetic on screen line by line. Ask students to compute 0.5 times 3, 0.2 times 7, and subtract 1. Point out that the dot product is just a compact way to write one multiply per feature plus a sum. Then change the bias: with the same inputs and weights, the score drops by 1.0, and the sigmoid falls from 0.8699 to 0.7109. Weights set the slope; bias sets the threshold.
-->

---

## Checkpoint 1 — neuron arithmetic

A neuron has inputs `x = [1.0, −2.0, 0.5]`, weights `w = [0.8, −0.4, 0.6]`, and bias `b = 0.2`.

1. Compute the pre-activation `z`.
2. Compute `sigmoid(z)`, `tanh(z)`, and `ReLU(z)` to four decimal places.
3. Repeat part 1 with `b = −2.0`. Does the step activation (`z ≥ 0`) fire? What is `sigmoid(z)` now?

> Three minutes on paper. Write the substitution, not just the answer.

<!--
Speaker notes (0:23:00–0:26:00). Give students two minutes of silent work and use the third minute to circulate. Watch for sign errors on the negative weight times negative input. Do not reveal the answers until most students have written a value for every part.
-->

---

## Checkpoint 1 — answers

**1.** `z = 0.8(1.0) + (−0.4)(−2.0) + 0.6(0.5) + 0.2 = 0.8 + 0.8 + 0.3 + 0.2 = 2.1`

**2.** `sigmoid(2.1) = 0.8909`; `tanh(2.1) = 0.9705`; `ReLU(2.1) = 2.1`

**3.** Changing the bias by `−2.2` lowers `z` from `2.1` to `−0.1`:
- Step activation: `−0.1 < 0` → **0**, it does not fire.
- `sigmoid(−0.1) = 0.4750`.

> The bias shifts the score; it does not rescale the inputs.

<!--
Speaker notes (0:26:00–0:29:00). Walk through each part. Common slips: dropping the sign on the second term, or applying ReLU before adding the bias. In part 3, the change in z is exactly the change in b, −2.2, because the weighted sum is unchanged. Note that the sigmoid output is still 0.475, close to a coin flip, while the step output flipped to zero.
-->

---

<!-- _class: compact -->

## Why activation functions are not optional

- Without an activation, a layer is **affine**: `Z = X W + b`.
- Stack two layers:

```text
A1 = X W1 + b1
Z2 = A1 W2 + b2 = (X W1 + b1) W2 + b2
   = X (W1 W2) + (b1 W2 + b2)
```

- That is still one affine transformation, with `W = W1 W2` and `b = b1 W2 + b2`.
- A hundred layers would collapse to the same single linear map.
- A non-linear activation **between layers** breaks the collapse and lets the boundary bend.

> No non-linearity → no hidden layer, no matter how many layers you write.

<!--
Speaker notes (0:29:00–0:33:00). Expand the two-layer expression live. The key line is that the product of two weight matrices is another matrix, so depth without non-linearity buys nothing. A non-linear activation between layers removes that simplification. If a student asks what “non-linear” means here: any function that is not of the form az + b, for example ReLU or sigmoid. This is also why a hidden layer can approximate complicated functions with enough units.
-->

---

## Sigmoid and tanh: bounded, smooth, saturating

| Property | Sigmoid | Tanh |
|---|---|---|
| Formula | `1 / (1 + e^−z)` | `(e^z − e^−z) / (e^z + e^−z)` |
| Range | `(0, 1)` | `(−1, 1)` |
| Derivative | `σ(z)(1 − σ(z))` | `1 − tanh²(z)` |
| Value at `z = 0` | `0.5` | `0.0` |
| Slope at `z = 0` | `0.25` (maximum) | `1.0` (maximum) |

- Both are smooth and **saturate** for large `|z|`: the derivative shrinks toward 0.
- Sigmoid is natural for a binary output probability; tanh is zero-centred for hidden layers.
- At `z = 1.9`: `σ'(1.9) = 0.8699 × 0.1301 = 0.1132`.

<!--
Speaker notes (0:33:00–0:37:00). Compare the two shapes: sigmoid maps to zero to one, tanh maps to minus one to one and is centred at zero. Both are S-shaped and flatten at the ends. Point at the derivative row: at z equals 1.9 the slope has dropped to 0.11 from its maximum of 0.25. That shrinking slope is the vanishing-gradient problem we will name in Session 2. Sigmoid is convenient for a probability output; tanh is often easier for hidden layers because it is zero-centred.
-->

---

<!-- _class: compact -->

## ReLU and softmax: hidden units and class probabilities

- **ReLU:** `ReLU(z) = max(0, z)`. Range `[0, ∞)`; derivative `1` for `z > 0`, `0` for `z ≤ 0`.
  - Cheap, no saturation for positive `z`; units stuck negative output zero (“dying ReLU”).
- **Softmax:** `softmax(z)_i = exp(z_i) / Σ_j exp(z_j)`. Range `(0, 1)`; the vector sums to 1.
  - Applied **across classes**, not neuron by neuron; input vector is called **logits**.
  - Numerically stable form: subtract `max(z)` before the exponential.
- Example: `softmax([2.0, 1.0, 0.1]) = [0.6590, 0.2424, 0.0986]`.

```python
def softmax(z):
    z = z - np.max(z)          # stabilise: no overflow for large logits
    e = np.exp(z)
    return e / e.sum()
```

<!--
Speaker notes (0:37:00–0:41:00). ReLU is the default hidden activation in modern networks: it is a simple maximum, fast to compute, and its slope stays one for positive inputs. Mention dying ReLU briefly: a unit whose pre-activations are always negative never recovers. Softmax is different in kind: it takes all class scores together and turns them into a probability distribution. Check the example: the three probabilities sum to one and preserve the ordering of the logits. Softmax is paired with cross-entropy in Session 2.
-->

---

## The four activations side by side

<img src="figures/activations.png" alt="Four-panel plot: sigmoid rises smoothly from 0 to 1, tanh rises from -1 to 1, ReLU is zero for negative inputs and linear for positive inputs, and a softmax bar chart gives probabilities 0.659, 0.242, and 0.099 for logits 2.0, 1.0, and 0.1." style="width: 56%;">

> Sigmoid and tanh saturate; ReLU is linear for positive inputs; softmax turns logits into a distribution.

<!--
Speaker notes (0:41:00–0:45:00). Use the figure to recap the shapes. Ask students to name which activation they would use for a binary output probability (sigmoid), a hidden layer in a modern network (ReLU), and a three-class output (softmax). Note that softmax is the odd one out: it is not applied elementwise, and its outputs depend on each other. This figure is generated by Demo 1 and saved as artifacts/activations.png. We come back to it in Session 2 when we take derivatives.
-->

---

<!-- _class: lead -->

# Break

## 10 minutes

Stretch, hydrate, and write down one question about activations.

<!--
Speaker notes (0:45:00–0:55:00). Break slide. Hold for ten minutes. Do not fill the silence; display the timer or the slide. When students return, we start with architecture and forward propagation.
-->

---

## Architecture: layers, widths, and notation

- **Input layer:** the raw features; no weights or activation live here.
- **Hidden layer:** learned features, computed as `A = f(X W + b)`.
- **Output layer:** the prediction — one sigmoid for binary, softmax for multi-class.
- **Width** = neurons in a layer; **depth** = number of weight layers.
- Notation: `W1 (n_in × n_h)`, `b1 (1 × n_h)`; `Z1 = X W1 + b1`; `A1 = f(Z1)`.

<img src="figures/neural_network_architecture.png" alt="Diagram of a fully connected feedforward neural network: an input layer connects to two hidden layers, which connect to an output layer; every neuron in one layer connects to every neuron in the next." style="width: 36%;">

<!--
Speaker notes (0:55:00–0:58:30). Label the input, hidden, and output layers on the diagram. Emphasise that the input layer is not a layer of neurons with weights: it is the data. Hidden neurons compute a weighted sum and an activation. Every neuron in one layer connects to every neuron in the next: that is a dense or fully connected layer. The output shape is one value per class or one probability for binary classification. We will use a 2-8-1 network in Session 2, which has 33 parameters.
-->

---

<!-- _class: compact -->

## Forward propagation: layer by layer

- Start with `A0 = X`. For each layer `ℓ`: `Zℓ = A(ℓ−1) Wℓ + bℓ`, then `Aℓ = fℓ(Zℓ)`.
- Hidden layers: ReLU or sigmoid. Output: sigmoid (binary) or softmax (multi-class).
- Cache every `Zℓ` and `Aℓ`: Session 2's backward pass reuses them.
- The last activation is the prediction — no learning happens yet.

<img src="figures/forward_propagation.png" alt="Diagram of forward propagation through a neural network, with inputs passed left to right through weighted connections and activations to produce an output." style="width: 30%;">

<!--
Speaker notes (0:58:30–1:02:00). Read the recurrence out loud: take the previous activation, multiply by the weight matrix, add the bias, apply the activation. Repeat. That is the entire forward pass. The only difference between layers is the activation at the end and the shapes. Mention that we deliberately keep the intermediate values: backpropagation needs them to compute derivatives without recomputing the forward pass.
-->

---

<!-- _class: dense -->

## Shape tracking: let the dimensions be your guide

| Step | Expression | Shape (batch `m = 4`) |
|---|---|---|
| Input | `X` | `(4, 2)` |
| Layer 1 | `Z1 = X @ W1 + b1` | `(4, 2) @ (2, 3) + (1, 3) → (4, 3)` |
| Activation | `A1 = ReLU(Z1)` | `(4, 3)` |
| Layer 2 | `Z2 = A1 @ W2 + b2` | `(4, 3) @ (3, 1) + (1, 1) → (4, 1)` |
| Output | `A2 = sigmoid(Z2)` | `(4, 1)` |

- The **batch dimension `m`** passes through unchanged; the **feature dimension** changes `n_in → n_out`.
- Parameter count per dense layer: `n_in × n_out` weights + `n_out` biases = `n_in × n_out + n_out`.

> Write the expected shape in a comment before you run the code.

<!--
Speaker notes (1:02:00–1:06:00). Walk down the table row by row. The two things that change are the feature dimension and, if the batch size changes, the first dimension. Ask: what if the batch is 32 instead of 4? Every shape starting with 4 becomes 32, and the parameter shapes stay the same. Parameter count is independent of batch size; weights are shared across samples. This formula gives 6 weights plus 3 biases equals 9 parameters for layer one, and 3 weights plus 1 bias equals 4 for layer two.
-->

---

<!-- _class: compact -->

## Worked forward pass: a 2 → 3 → 1 network

`X = [[1.0, 2.0]]`; `W1 = [[0.2, −0.5, 0.1], [0.8, 0.3, −0.4]]`; `b1 = [0.1, 0.2, 0.3]`; `W2 = [[0.5], [−0.1], [0.9]]`; `b2 = [−0.2]`.

**Layer 1 (ReLU):**

- `Z1 = X W1 + b1 = [1.9, 0.3, −0.4]`
- `A1 = ReLU(Z1) = [1.9, 0.3, 0.0]`

**Layer 2 (sigmoid):**

- `Z2 = A1 W2 + b2 = 1.9(0.5) + 0.3(−0.1) + 0(0.9) − 0.2 = 0.72`
- `A2 = sigmoid(0.72) = 0.6726`

**Parameters:** `(2×3 + 3) + (3×1 + 1) = 9 + 4 = 13`.

<!--
Speaker notes (1:06:00–1:10:00). Ask students for Z1 before revealing it. The first hidden neuron is 1 times 0.2 plus 2 times 0.8 plus 0.1, which is 1.9. The second is 0.3, and the third is minus 0.4. ReLU clips the third to zero. Then the output combines the three hidden values: 0.95 minus 0.03 minus 0.2 equals 0.72. Sigmoid of 0.72 is 0.6726, so the network gives about a 67 percent probability to class one for this input. Count the parameters: thirteen.
-->

---

## Checkpoint 2 — shapes and parameter counts

A batch `X` has shape `(32, 4)`. Layer 1 maps 4 inputs to 5 neurons with ReLU. Layer 2 maps 5 neurons to 3 outputs with softmax.

1. Give the shapes of `W1`, `b1`, `Z1`, `A1`, `W2`, `b2`, `Z2`, and `A2`.
2. How many trainable parameters does the network have in total?
3. The batch is reduced to one sample. Which shapes change, and which stay the same?
4. A different layer maps 7 inputs to 11 neurons. How many parameters does it have, including biases?

<!--
Speaker notes (1:10:00–1:14:00). Give four minutes. Hints: write each layer's parameter shapes first; `Z` has the batch size as its first dimension. For part 3, remember that weights do not depend on the batch. For part 4, do not forget the biases. Circulate and look for answers like `(32, 4)` for W1, which means the student multiplied in the wrong order.
-->

---

## Checkpoint 2 — answers

**1.** `W1 (4, 5)`, `b1 (1, 5)`, `Z1 (32, 5)`, `A1 (32, 5)`; `W2 (5, 3)`, `b2 (1, 3)`, `Z2 (32, 3)`, `A2 (32, 3)`.

**2.** `(4×5 + 5) + (5×3 + 3) = 25 + 18 = 43` parameters.

**3.** With one sample: `Z1` and `A1` become `(1, 5)`; `Z2` and `A2` become `(1, 3)`. `W1`, `b1`, `W2`, `b2` keep their shapes; the bias broadcasts.

**4.** `7×11 + 11 = 88` parameters.

> Shapes are a contract: if a matrix product raises a dimension error, check the order and the batch axis.

<!--
Speaker notes (1:14:00–1:17:00). Walk through each part. For part 2, note that the total is the sum of the two layer counts. For part 4, check that students add the eleven biases, giving 88 not 77. If a student wrote b1 as shape (5,) instead of (1,5), accept it with a note: both broadcast correctly, but the course convention stores biases as row vectors so shapes stay consistent in backprop.
-->

---

## Demo 1: from neuron to network in NumPy

`demos/week04_demo_1_neuron_forward.ipynb` — about 1–2 s, no downloads.

- Single neuron: `z = 1.9`, sigmoid `0.8699`, step `1`.
- Vectorised layer: `(4, 2) @ (2, 3) + (3,) → (4, 3)`; loop and matrix versions agree.
- Activation table and figure; `softmax([2, 1, 0.1]) = [0.6590, 0.2424, 0.0986]`.
- Forward pass: `A1 = [1.9, 0.3, 0.0]`, `Z2 = 0.72`, `A2 = 0.6726`; **13** parameters.
- Artifacts: `demos/artifacts/activations.png`, `demo1_results.json`.

> Run it live: predict each shape before executing the cell.

<!--
Speaker notes (1:17:00–1:21:00). Open the notebook and run the cells in order. Before the batch layer cell, ask the class for the shape of Z. Before the forward-pass cell, ask for the shape of Z1 and A1. Point out the loop-versus-vectorised check that prints True. Show the activation figure and the saved JSON. If you are recording, cut to the notebook for the forward pass and back to the slides for the summary.
-->

---

## Softmax and multi-class outputs

- A classifier with `C` classes outputs `C` **logits** `z = [z_1, …, z_C]`.
- `softmax(z)_i = exp(z_i) / Σ_j exp(z_j)` converts them to probabilities that sum to 1.
- `softmax([2.0, 1.0, 0.1]) = [0.6590, 0.2424, 0.0986]`.
- **Shift invariance:** adding a constant to every logit leaves the probabilities unchanged; subtract `max(z)` for stability.
- Binary case: one sigmoid output is equivalent to a two-class softmax.
- Training pairing (preview): softmax + cross-entropy; PyTorch's `CrossEntropyLoss` expects raw logits.

<!--
Speaker notes (1:21:00–1:25:00). Ask what happens to softmax if all logits are equal: every class gets the same probability, one over C. What happens if you add 1000 to every logit? Mathematically nothing, but without subtracting the maximum, exp of 1000 overflows. In Session 2 we pair softmax with cross-entropy, and in Week 5 PyTorch's CrossEntropyLoss will take the logits directly and do the softmax and log internally. For binary classification, one sigmoid is the two-class special case.
-->

---

<!-- _class: dense -->

## Common misconceptions

| Myth | Reality |
|---|---|
| “A neural network is a mysterious black box.” | It is matrix multiplications, additions, and simple non-linear functions. You just computed one by hand. |
| “Activation functions are optional.” | Without them, any stack of layers collapses into a single linear map. |
| “The bias is a minor detail.” | The bias shifts the threshold: changing `b` from `0.2` to `−2.0` moved `z` from `2.1` to `−0.1`. |
| “More layers always means a better model.” | Depth without non-linearity adds nothing; capacity must be validated on held-out data. |

<!--
Speaker notes (1:25:00–1:30:00). Ask students to restate each myth in their own words before revealing the reality. For the first row, emphasise that every number in the forward pass is something they can compute with a calculator. For the second, recall the algebra from the activation slide. For the third, use the checkpoint numbers. For the fourth, connect to Week 3's overfitting discussion: a bigger model is only better if validation loss says so.
-->

---

<!-- _class: compact -->

## Key takeaways

- **Neuron:** `z = w · x + b`, `a = f(z)`; weights scale inputs, bias shifts the threshold.
- **Batch:** `Z = X @ W + b`; `(m, n_in) @ (n_in, n_out) → (m, n_out)`; the bias broadcasts.
- **Activations:** sigmoid `(0, 1)`, tanh `(−1, 1)`, ReLU `[0, ∞)`, softmax (a distribution); non-linearity is essential.
- **Parameters per dense layer:** `n_in × n_out + n_out`. A 2–3–1 network has 13; a 2–8–1 network has 33.
- **Forward propagation:** `Zℓ = A(ℓ−1) Wℓ + bℓ`, `Aℓ = fℓ(Zℓ)`; cache `Z` and `A` for backpropagation.

> **Week 4 takeaway:** A neural network is a stack of simple, differentiable functions: forward propagation computes a prediction, and backpropagation computes how to change every weight to make it better.

<!--
Speaker notes (1:30:00–1:33:00). Recite the takeaway sentence together. Ask students to explain, in one sentence each, what a weight does, what a bias does, and why an activation is needed. Then preview Session 2: today we learned how the network computes; next we ask how wrong it is and how to change the 33 parameters of a 2-8-1 network to make it less wrong.
-->

---

## Homework and next session

**Before Session 2**

- **Exercise 1 — Neuron forward pass (~20 min):** weighted sum, activations, `X @ W + b` over a batch, shapes, parameter counts, 3–4–2 forward pass.
- **Install and verify:** `python -m pip install -r requirements.txt`; check NumPy 1.26.4 and Matplotlib 3.10.9 (no PyTorch yet).
- **Read:** `lessons/session-2.md` sections 1–3, or Nielsen chapters 1–2 and the CS231n neural-network notes in `references.md`.

**Next — Session 2**

Loss functions (MSE, binary cross-entropy) → gradients and backpropagation → gradient check → live-coded 2–8–1 NumPy network on two moons → learning-rate comparison → bridge to PyTorch.

<!--
Speaker notes (1:33:00–1:38:00). Assign Exercise 1, about 20 minutes. Ask students to submit the executed notebook with the reflection answers. Remind them to install the requirements into the same environment as their Jupyter kernel; if NumPy is a different major version, the notebook behaviour may differ. Tell them Session 2 is the lab: live coding, the gradient check, and a 99.00% test result on 100 held-out points — with the caveat that one error is one percentage point. Preview the PyTorch bridge for Week 5.
-->

---

<!-- _class: compact -->

## Wrap-up, check your understanding, and exit ticket

1. A layer has 5 inputs and 4 neurons. What are the shapes of `W` and `b`, and how many parameters does it have?
2. Why does a 10-layer network with no activation functions behave like a single linear model?
3. What does `softmax([1, 1, 1])` return, and why?
4. In `Z = X @ W + b`, which dimensions change if the batch grows from 4 to 40?

**Exit ticket (write one sentence and hand it in):** “One thing I can compute now that I could not compute 105 minutes ago is …”

<!--
Speaker notes (1:38:00–1:45:00). Answers: 1) W is (5, 4), b is (1, 4) or (4,); parameters are 5 times 4 plus 4 equals 24. 2) Composing affine maps gives another affine map, so the ten layers reduce to one matrix and one bias. 3) [1/3, 1/3, 1/3], because equal logits give equal exponentials and the vector is normalised to sum to one. 4) Only the first dimension: Z becomes (40, 4); W and b stay the same. Collect the exit ticket, answer final questions, and remind students the break in Session 2 is at 0:48 and Demo 2 is at 1:10. Thank them and stop recording.
-->
