# Week 4 · Session 1 — From neurons to predictions

| Field | Value |
|---|---|
| **Module** | Week 4 — Neural Networks from Scratch (From Scratch to Edge AI) |
| **Session** | 1 of 2 |
| **Duration** | 105 minutes (fits a 90–120 minute slot; includes a 10-minute break) |
| **Audience** | University students and hobbyists who completed Weeks 1–3 |
| **Prerequisites** | Weeks 1–3: Python, NumPy arrays and broadcasting, dot products, logistic regression, train/test splits, accuracy, precision, recall |
| **Materials** | Session 1 slides; paper and pen; `demos/week04_demo_1_neuron_forward.ipynb`; NumPy 1.26.4 and Matplotlib 3.10.9 (no PyTorch yet) |
| **Learning objectives addressed** | LO1, LO2, LO3; LO8 previewed |

> **Week 4 takeaway:** A neural network is a stack of simple, differentiable functions: forward propagation computes a prediction, and backpropagation computes how to change every weight to make it better.

## Session plan

| Time | Section | Content |
|---|---|---|
| 0:00–0:07 | 1. Welcome and roadmap | Week 3 → Week 4 → Week 5; why a hidden layer; session outcomes |
| 0:07–0:11 | 2. Why go beyond a linear model? | Two moons; logistic regression's straight boundary; learned hidden features |
| 0:11–0:23 | 3. The artificial neuron | Weights, bias, weighted sum, dot products, batches, worked example |
| 0:23–0:29 | 4. Checkpoint 1 | Neuron arithmetic on paper; answers |
| 0:29–0:45 | 5. Activation functions | Why non-linearity is required; sigmoid, tanh, ReLU, softmax; derivatives |
| 0:45–0:55 | Break | — |
| 0:55–1:10 | 6. Architecture and forward propagation | Layers, notation, shape tracking, worked 2–3–1 forward pass |
| 1:10–1:17 | 7. Checkpoint 2 | Shapes and parameter counts; answers |
| 1:17–1:25 | 8. Demo 1 and softmax | Live notebook walkthrough (1:17–1:21); multi-class outputs (1:21–1:25) |
| 1:25–1:30 | 9. Common misconceptions | Myths and corrections |
| 1:30–1:45 | 10. Wrap-up | Takeaways, homework, check-your-understanding, exit ticket |

The sections below follow this plan. Check your understanding boxes are for self-study; the session uses Checkpoints 1 and 2 for live feedback.

## 1. Welcome and roadmap (0:00–0:07)

Week 3 trained models that took features and produced predictions: logistic regression, K-nearest neighbours, decision trees. This week opens up the model itself. A **neural network** is a composition of simple functions arranged in layers. Session 1 answers the question *how does a network compute a prediction?* Session 2 answers *how does it learn from data?*

The connection to what you already know is direct. A single neuron with a sigmoid activation is logistic regression: it computes a weighted sum of the inputs plus a bias, then squashes the result into a probability. A neural network stacks such neurons into layers and lets each layer transform the inputs before the next layer sees them. The arithmetic is matrix multiplication and elementwise functions; NumPy already gives you both.

| Week | Idea | What it contributes to Week 4 |
|---|---|---|
| 2 | NumPy arrays, broadcasting, dot products | One batch is one array; a dense layer is `X @ W + b` |
| 3 | Logistic regression, train/test, metrics | One sigmoid neuron is logistic regression; evaluation discipline carries over |
| **4 (now)** | Neurons, activations, forward propagation, backpropagation | A network written from scratch in NumPy |
| 5 | Tensors, autograd, `nn.Module` | The same forward pass with library layers and automatic gradients |

**Session outcomes.** By the end of this session you can:

- **LO1** — compute a neuron's weighted sum `z = w · x + b` and explain the roles of weights and bias;
- **LO2** — compare sigmoid, tanh, ReLU, and softmax by formula, range, derivative, and use;
- **LO3** — trace shapes through a multi-layer network, count trainable parameters, and perform a forward pass in NumPy;
- **LO8 (preview)** — name the PyTorch component that will replace each NumPy step in Week 5.

**The one-sentence takeaway.** A neural network is a stack of simple, differentiable functions: forward propagation computes a prediction, and backpropagation computes how to change every weight to make it better. “Differentiable” matters because Session 2 trains the network with gradients. “Stack” matters because a single layer is too simple for many problems.

## 2. Why go beyond a linear model? (0:07–0:11)

Logistic regression computes `p = sigmoid(w · x + b)`. Its decision boundary, the set of points where `p = 0.5`, satisfies `w · x + b = 0`, which is a straight line (a hyperplane in higher dimensions). Some datasets cannot be separated by a straight line.

The **two-moons** dataset is the standard example. Class 0 lies on an upper half-circle and class 1 on a lower half-circle, and the two crescents interleave. No straight line separates them: on this generator, a least-squares linear boundary reaches only about 88.6% on the 500 points (88.7% train / 88.5% test on a 300/200 split), well short of perfect, because the interleaving middle forces errors. A linear model underfits. The dataset is plotted on slide 4 and again, with splits, in Session 2.

A hidden layer changes the representation. Instead of classifying the raw inputs directly, the network first computes new features:

```text
H = f(X W1 + b1)          hidden features, one per hidden neuron
p = sigmoid(H W2 + b2)    output layer combines those features
```

The activation `f` is non-linear. With it, the hidden layer can carve the input space into regions and the output layer can combine those regions into a curved decision boundary. Without it, the two layers collapse into one linear map; Section 5 proves that with algebra. This is the central idea of the session: **non-linearity is what makes depth useful.**

## 3. The artificial neuron (0:11–0:23)

### 3.1 Weights, bias, and the weighted sum

A neuron receives an input vector `x = [x1, …, xn]`, a weight vector `w = [w1, …, wn]`, and a scalar bias `b`. It computes

$$
z = w \cdot x + b = \sum_{i=1}^{n} w_i x_i + b, \qquad a = f(z).
$$

- A **weight** `w_i` says how strongly input `x_i` affects the score, and its sign says in which direction. A large positive weight means `x_i` strongly pushes the neuron toward firing; a negative weight pushes the other way.
- The **bias** `b` is a constant added after the weighted sum. It shifts the threshold at which the neuron becomes active and is not tied to any input.
- The **weighted sum** `z` is called the **pre-activation**.
- The **activation** `a = f(z)` is the neuron's output.

A useful analogy is a weighted vote. Each input votes for or against firing in proportion to its weight. The bias is a head start or handicap applied before voting begins. The activation decides how to report the result: as a 0/1 decision (step), a probability (sigmoid), or an unbounded number (ReLU).

The bias is not a minor detail. Changing it moves the decision boundary without changing the importance of any input. If all weights were zero, the neuron would output `f(b)` for every input and could not distinguish samples. That is why weights are initialised randomly rather than at zero (Session 2).

### 3.2 Dot products and batches

For a single sample stored as a row `x`, the weighted sum is `np.dot(w, x) + b` or `x @ w + b`. A layer with `n_in` inputs and `n_out` neurons stores its weights in a matrix `W` of shape `(n_in, n_out)` and its biases in `b` of shape `(n_out,)`. For a batch of `m` samples stored as rows in `X` of shape `(m, n_in)`:

$$
Z = X W + b, \qquad (m, n_{in}) @ (n_{in}, n_{out}) + (n_{out},) \to (m, n_{out}).
$$

NumPy **broadcasts** the bias vector across all `m` rows. No Python loop over samples is needed; the loop version and the matrix version agree, which Demo 1 verifies.

```python
import numpy as np

X = np.array([[3.0, 7.0],
              [1.0, 2.0]])           # 2 samples, 2 features
W = np.array([[0.5, -0.2, 0.1],
              [0.2,  0.4, -0.3]])    # 2 inputs, 3 neurons
b = np.array([-1.0, 0.5, 0.0])       # one bias per neuron
Z = X @ W + b                        # shape (2, 3)
```

Writing the layer as one matrix multiply matters for speed and for clarity. NumPy delegates the multiplication to compiled code, and the shape rule makes mistakes visible before the code runs: the number of columns of `X` must equal the number of rows of `W`. The convention throughout this course (and in PyTorch) is **samples in rows**: each row is one observation, each column is one feature or activation.

### 3.3 Worked example: one neuron, four numbers

Predict an exam score from two features: hours studied `x1 = 3.0` and hours slept `x2 = 7.0`. Let `w = [0.5, 0.2]` and `b = -1.0`.

```text
z = 0.5 × 3.0 + 0.2 × 7.0 − 1.0
  = 1.5 + 1.4 − 1.0
  = 1.9
```

- Step activation: `z ≥ 0` → `1`.
- Sigmoid activation: `1 / (1 + e^(−1.9)) = 1 / (1 + 0.14957) = 0.8699`.
- ReLU activation: `max(0, 1.9) = 1.9`.
- Tanh activation: `tanh(1.9) = 0.9562`.

Now change only the bias to `b = -2.0`: `z = 2.9 − 2.0 = 0.9`, and `sigmoid(0.9) = 0.7109`. The inputs and weights are unchanged, but the score is lower and the sigmoid probability falls from `0.8699` to `0.7109`. The weights control how inputs combine; the bias shifts the overall threshold.

The sigmoid output `0.8699` is a probability-like score, not yet a class. A binary classifier applies a threshold, typically `0.5`, to turn it into a prediction.

## 4. Checkpoint 1 (0:23–0:29)

**Question.** A neuron has inputs `x = [1.0, −2.0, 0.5]`, weights `w = [0.8, −0.4, 0.6]`, and bias `b = 0.2`.

1. Compute the pre-activation `z`.
2. Compute `sigmoid(z)`, `tanh(z)`, and `ReLU(z)` to four decimal places.
3. Repeat part 1 with `b = −2.0`. Does the step activation (`z ≥ 0`) fire? What is `sigmoid(z)` now?

**Answers.**

1. `z = 0.8(1.0) + (−0.4)(−2.0) + 0.6(0.5) + 0.2 = 0.8 + 0.8 + 0.3 + 0.2 = 2.1`.
2. `sigmoid(2.1) = 0.8909`; `tanh(2.1) = 0.9705`; `ReLU(2.1) = 2.1`.
3. Changing the bias by `−2.2` changes `z` by exactly `−2.2`, because the weighted sum is unchanged: `z = 2.1 − 2.2 = −0.1`. The step activation does not fire (`0`); `sigmoid(−0.1) = 0.4750`.

**Common slips.** Dropping the sign on `(−0.4)(−2.0)` gives `1.3` instead of `2.1`; rounding before adding gives values that differ in the fourth decimal; applying ReLU before adding the bias gives `1.9` instead of `2.1`.

## 5. Activation functions (0:29–0:45)

### 5.1 Why activations are required

Suppose a layer has no activation. It computes an affine transformation `Z = X W + b`. Stack two such layers:

```text
A1 = X W1 + b1
Z2 = A1 W2 + b2
   = (X W1 + b1) W2 + b2
   = X (W1 W2) + (b1 W2 + b2)
```

The product `W1 W2` is another matrix, and `b1 W2 + b2` is another bias vector. The composition is a single affine transformation `X W + b` with `W = W1 W2`. By induction, any number of linear layers collapses to one linear map. Depth without non-linearity adds parameters but no expressive power.

A non-linear activation applied to `Z` between layers breaks the collapse: `(X W1 + b1)` is passed through `f` before the second multiplication, and `f` of a linear function is generally not linear. Sigmoid, tanh, ReLU, and softmax are the four activations used in this course.

### 5.2 Sigmoid and tanh

**Sigmoid** maps any real number into `(0, 1)`:

$$
\sigma(z) = \frac{1}{1 + e^{-z}}, \qquad \sigma'(z) = \sigma(z)\,(1 - \sigma(z)).
$$

**Tanh** maps into `(−1, 1)`:

$$
\tanh(z) = \frac{e^{z} - e^{-z}}{e^{z} + e^{-z}}, \qquad \tanh'(z) = 1 - \tanh^2(z).
$$

| `z` | sigmoid | tanh | ReLU | sigmoid′ |
|---:|---:|---:|---:|---:|
| −2.0 | 0.1192 | −0.9640 | 0.00 | 0.1050 |
| −1.0 | 0.2689 | −0.7616 | 0.00 | 0.1966 |
| 0.0 | 0.5000 | 0.0000 | 0.00 | 0.2500 |
| 1.0 | 0.7311 | 0.7616 | 1.00 | 0.1966 |
| 2.0 | 0.8808 | 0.9640 | 2.00 | 0.1050 |
| 5.0 | 0.9933 | 0.9999 | 5.00 | 0.0066 |

Both functions are smooth and **saturate**: for large `|z|` the curve flattens and the derivative shrinks toward zero. At `z = 1.9`, `σ'(1.9) = 0.8699 × 0.1301 = 0.1132`, well below the maximum of `0.25` at zero. For `z = 5.0`, the sigmoid derivative is only `0.0066`. This saturation is the **vanishing-gradient problem**: in a deep stack of sigmoid layers, gradients shrink as they propagate backward. Session 2 shows why the derivative matters and why ReLU became popular.

Sigmoid is natural for a binary output because its range matches a probability. Tanh is zero-centred, which can help optimisation of hidden layers. Historically, sigmoid came first; modern hidden layers usually prefer ReLU.

### 5.3 ReLU

**ReLU** (rectified linear unit) is `max(0, z)`:

$$
\mathrm{ReLU}(z) = \max(0, z), \qquad \mathrm{ReLU}'(z) = \begin{cases} 1 & z > 0 \\ 0 & z \le 0 \end{cases}
$$

ReLU is cheap (one comparison), its derivative is trivial, and for positive inputs it does not saturate: the slope stays one no matter how large `z` is. Those properties made it the default hidden activation in modern networks. Its weakness is the **dying ReLU**: a unit whose pre-activations are always negative outputs zero and receives zero gradient, so it stops learning. In practice this is mitigated by careful initialisation and a small positive slope variant (Leaky ReLU), which is beyond this week's scope.

### 5.4 Softmax

**Softmax** takes a vector of `C` real scores, called **logits**, and returns a probability distribution:

$$
\mathrm{softmax}(z)_i = \frac{e^{z_i}}{\sum_{j=1}^{C} e^{z_j}}.
$$

Every output lies in `(0, 1)`, and the outputs sum to 1. Unlike the other three activations, softmax is not applied elementwise: it mixes all classes in the output layer. For logits `[2.0, 1.0, 0.1]`:

```text
exp(z) = [7.3891, 2.7183, 1.1052],  sum = 11.2126
probabilities = [0.6590, 0.2424, 0.0986]
```

Softmax is **shift-invariant**: adding a constant `c` to every logit multiplies every exponential by `e^c`, which cancels in the ratio. Numerically we exploit this by subtracting `max(z)` before exponentiating. Without the shift, `exp(1000)` overflows to infinity; with it, the largest exponent is `exp(0) = 1`. The mathematical result is unchanged.

For binary classification, one sigmoid output is equivalent to a two-class softmax: `softmax([z, 0]) = [σ(z), 1 − σ(z)]`. In multi-class training, softmax is paired with cross-entropy (Session 2); PyTorch's `CrossEntropyLoss` takes raw logits and performs the softmax and log internally.

```python
def softmax(z):
    z = np.asarray(z, dtype=float)
    shifted = z - np.max(z)        # numerical stability
    exps = np.exp(shifted)
    return exps / np.sum(exps)
```

### 5.5 Choosing an activation

| Layer | Typical choice | Why |
|---|---|---|
| Hidden layer, modern default | ReLU | Cheap, non-saturating for positive inputs, sparse activations |
| Hidden layer, historical or small | Sigmoid or tanh | Smooth, bounded; tanh is zero-centred |
| Binary output | Sigmoid | One probability in `(0, 1)` |
| Multi-class output | Softmax | Distribution over mutually exclusive classes |

## 6. Architecture and forward propagation (0:55–1:10)

### 6.1 Layers, width, depth, notation

A **feedforward** network passes information from left to right, with every neuron in one layer connected to every neuron in the next (**dense** or fully connected layers).

- The **input layer** is the data; it has no weights and no activation of its own.
- A **hidden layer** computes new features: an affine transform followed by an activation.
- The **output layer** produces the prediction: one sigmoid for binary probability, or `C` softmax outputs for `C` classes.
- **Width** is the number of neurons in a layer. **Depth** is the number of weight layers.

Notation for a two-layer network (one hidden layer):

```text
Layer 1:  Z1 = X  W1 + b1      W1 (n_in × n_h),  b1 (1 × n_h),  A1 = f1(Z1)
Layer 2:  Z2 = A1 W2 + b2      W2 (n_h × n_out), b2 (1 × n_out), A2 = f2(Z2)
```

The input is `A0 = X`. A dense layer with `n_in` inputs and `n_out` neurons has `n_in × n_out` weights and `n_out` biases, so `n_in × n_out + n_out` parameters. For example, a 2–3–1 network has `(2×3 + 3) + (3×1 + 1) = 9 + 4 = 13` parameters; a 2–8–1 network has `(2×8 + 8) + (8×1 + 1) = 24 + 9 = 33`.

### 6.2 Forward propagation

**Forward propagation** is the recurrence:

$$
A^{(\ell)} = f^{(\ell)}\!\left(A^{(\ell-1)} W^{(\ell)} + b^{(\ell)}\right), \qquad A^{(0)} = X.
$$

For each layer: multiply the previous activation by the weight matrix, add the bias, apply the layer's activation. The output of the last layer is the prediction. The forward pass is also the **inference pass**: deployment runs exactly this recurrence with fixed weights, no loss, and no backward step. During training we cache every `Z` and `A` because Session 2's backward pass reuses them.

### 6.3 Shape tracking

Shapes are the best debugging tool in deep learning. For a batch of `m = 4` samples through a 2–3–1 network:

| Step | Expression | Shapes |
|---|---|---|
| Input | `X` | `(4, 2)` |
| Layer 1 | `Z1 = X @ W1 + b1` | `(4, 2) @ (2, 3) + (1, 3) → (4, 3)` |
| Activation | `A1 = ReLU(Z1)` | `(4, 3)` |
| Layer 2 | `Z2 = A1 @ W2 + b2` | `(4, 3) @ (3, 1) + (1, 1) → (4, 1)` |
| Output | `A2 = sigmoid(Z2)` | `(4, 1)` |

Three rules cover almost every case:

1. The **batch dimension** `m` passes through unchanged; each sample is processed independently.
2. The **feature dimension** changes from `n_in` to `n_out` at each layer.
3. A **bias** has one entry per output neuron and broadcasts across the batch; parameter shapes do not depend on `m`.

If `X` has shape `(32, 4)` and a layer maps 4 inputs to 5 neurons, then `W1` is `(4, 5)`, `b1` is `(1, 5)`, and `Z1` and `A1` are `(32, 5)`. The parameter count is `4×5 + 5 = 25`. With a second layer `5 → 3`, `W2` is `(5, 3)`, `b2` is `(1, 3)`, the output is `(32, 3)`, and the second layer has `5×3 + 3 = 18` parameters, for 43 total. Reducing the batch to one sample changes only the first dimension: `(1, 5)` and `(1, 3)`.

### 6.4 Worked forward pass: a 2 → 3 → 1 network

One sample `X = [[1.0, 2.0]]`, with ReLU in the hidden layer and sigmoid at the output:

```text
W1 = [[0.2, -0.5,  0.1],
      [0.8,  0.3, -0.4]]      b1 = [[0.1, 0.2, 0.3]]
W2 = [[ 0.5],
      [-0.1],
      [ 0.9]]                 b2 = [[-0.2]]
```

**Layer 1.** `Z1 = X W1 + b1`:

- `z1_1 = 1.0(0.2) + 2.0(0.8) + 0.1 = 0.2 + 1.6 + 0.1 = 1.9`
- `z1_2 = 1.0(−0.5) + 2.0(0.3) + 0.2 = −0.5 + 0.6 + 0.2 = 0.3`
- `z1_3 = 1.0(0.1) + 2.0(−0.4) + 0.3 = 0.1 − 0.8 + 0.3 = −0.4`
- `Z1 = [[1.9, 0.3, −0.4]]`; applying ReLU: `A1 = [[1.9, 0.3, 0.0]]`.

**Layer 2.** `Z2 = A1 W2 + b2`:

- `z2 = 1.9(0.5) + 0.3(−0.1) + 0.0(0.9) + (−0.2) = 0.95 − 0.03 + 0 − 0.2 = 0.72`
- `A2 = sigmoid(0.72) = 1 / (1 + e^(−0.72)) = 0.6726`.

The network assigns probability `0.6726` to class 1 for this input. Parameters: `(2×3 + 3) + (3×1 + 1) = 13`.

## 7. Checkpoint 2 (1:10–1:17)

**Question.** A batch `X` has shape `(32, 4)`. Layer 1 maps 4 inputs to 5 neurons with ReLU. Layer 2 maps 5 neurons to 3 outputs with softmax.

1. Give the shapes of `W1`, `b1`, `Z1`, `A1`, `W2`, `b2`, `Z2`, and `A2`.
2. How many trainable parameters does the network have in total?
3. The batch is reduced to one sample. Which shapes change, and which stay the same?
4. A separate layer maps 7 inputs to 11 neurons. How many parameters does it have, including biases?

**Answers.**

1. `W1 (4, 5)`, `b1 (1, 5)`, `Z1 (32, 5)`, `A1 (32, 5)`; `W2 (5, 3)`, `b2 (1, 3)`, `Z2 (32, 3)`, `A2 (32, 3)`.
2. `(4×5 + 5) + (5×3 + 3) = 25 + 18 = 43`.
3. `Z1` and `A1` become `(1, 5)`; `Z2` and `A2` become `(1, 3)`. `W1`, `b1`, `W2`, `b2` keep their shapes; the bias broadcasts over one row.
4. `7×11 + 11 = 77 + 11 = 88`.

## 8. Demo 1 and softmax (1:17–1:25)

### 8.1 Demo 1 (1:17–1:21)

`demos/week04_demo_1_neuron_forward.ipynb` runs the same arithmetic in NumPy and adds a vectorised check:

- single neuron: `z = 1.9`, sigmoid `0.8699`, step `1`;
- a `(4, 2)` batch through a `(2, 3)` layer plus a `(3,)` bias gives `Z` of shape `(4, 3)`, and the loop version matches the vectorised version (`np.allclose` is `True`);
- activation table and figure (saved as `demos/artifacts/activations.png`);
- `softmax([2.0, 1.0, 0.1]) = [0.6590, 0.2424, 0.0986]`;
- the 2–3–1 forward pass: `A1 = [1.9, 0.3, 0.0]`, `Z2 = 0.72`, `A2 = 0.6726`, 13 parameters;
- a batch of four gives shapes `(4, 2) → (4, 3) → (4, 3) → (4, 1) → (4, 1)`.

The notebook has assertions so it fails loudly if any value or shape is wrong. Run it top to bottom and compare your hand calculations with the printed values.

### 8.2 Softmax and multi-class outputs (1:21–1:25)

A `C`-class classifier produces `C` logits. Softmax converts them into probabilities that sum to 1. For logits `[2.0, 1.0, 0.1]`, the probabilities are `[0.6590, 0.2424, 0.0986]`; the largest logit receives the largest probability, but all probabilities stay strictly between 0 and 1.

Two properties matter for implementation:

- **Shift invariance.** `softmax(z + c) = softmax(z)` for any constant `c`. Subtracting `max(z)` before exponentiating prevents overflow and leaves the result unchanged. In Demo 1, adding 1000 to every logit changes the probabilities by at most `2.0 × 10^-15`.
- **Binary special case.** With two logits `[z, 0]`, softmax returns `[σ(z), 1 − σ(z)]`. One sigmoid output is the two-class softmax.

In training, softmax is paired with cross-entropy, which Session 2 defines. In Week 5, PyTorch's `nn.CrossEntropyLoss` expects raw logits and applies the log-softmax internally; passing softmax probabilities to it would be a double application and an easy bug.

## 9. Common misconceptions (1:25–1:30)

| Myth | Reality |
|---|---|
| “A neural network is a mysterious black box.” | It is a composition of matrix multiplications, additions, and simple non-linear functions. Every operation in the 2–3–1 forward pass can be checked with a calculator. |
| “Activation functions are optional decoration.” | Without non-linear activations, any stack of layers collapses to a single affine map: `X W1 W2 + (b1 W2 + b2)`. Depth adds nothing. |
| “The bias is a minor detail.” | The bias shifts the threshold. Changing `b` from `0.2` to `−2.0` moved `z` from `2.1` to `−0.1` and flipped the step activation from 1 to 0. |
| “More layers always means a better model.” | Depth without non-linearity adds nothing; even with non-linearity, capacity must be validated on held-out data. A bigger model can overfit. |
| “Softmax is applied neuron by neuron like sigmoid.” | Softmax normalises across the class vector: the outputs depend on each other and sum to 1. |
| “Weights should start at zero.” | With all weights zero, every hidden neuron computes the same thing and receives the same gradient; the network cannot break symmetry. Random initialisation is used instead. |

## 10. Summary, check your understanding, homework, and preview (1:30–1:45)

### Summary

- A neuron computes `z = w · x + b` and `a = f(z)`.
- A dense layer is `Z = X W + b`; for `m` samples in rows, `(m, n_in) @ (n_in, n_out)` gives `(m, n_out)`, and the bias broadcasts across rows.
- Non-linear activations are required; otherwise depth collapses into one linear map.
- Sigmoid maps to `(0, 1)`, tanh to `(−1, 1)`, ReLU to `[0, ∞)`, softmax to a probability distribution. Sigmoid and tanh saturate; ReLU does not for positive inputs.
- A dense layer has `n_in × n_out + n_out` parameters. A 2–3–1 network has 13; a 2–8–1 network has 33.
- Forward propagation applies `Zℓ = A(ℓ−1) Wℓ + bℓ` and `Aℓ = fℓ(Zℓ)`, layer by layer, caching `Z` and `A` for backpropagation.

### Check your understanding

<details>
<summary>Show answer — 1. Neuron arithmetic</summary>

For `x = [2.0, −1.0]`, `w = [0.5, 0.3]`, `b = −0.1`:

- `z = 0.5(2.0) + 0.3(−1.0) − 0.1 = 1.0 − 0.3 − 0.1 = 0.6`.
- Step activation: `z ≥ 0`, so `1`.
- `sigmoid(0.6) = 1 / (1 + e^(−0.6)) = 0.6457`.
- `tanh(0.6) = 0.5370`; `ReLU(0.6) = 0.6`.

</details>

<details>
<summary>Show answer — 2. Collapsing a linear stack</summary>

With no activations, `Z2 = (X W1 + b1) W2 + b2 = X (W1 W2) + (b1 W2 + b2)`. The product of two weight matrices is a matrix and the combined bias is a vector, so both layers act as one affine map with `W = W1 W2` and `b = b1 W2 + b2`. By induction, any depth collapses the same way. A non-linear activation between layers prevents this simplification.

</details>

<details>
<summary>Show answer — 3. Shapes and parameter count</summary>

`X` is `(16, 5)`; the layer maps 5 inputs to 4 neurons. `W` is `(5, 4)`, `b` is `(1, 4)` (or `(4,)`), and `Z` is `(16, 4)`. Parameters: `5×4 + 4 = 24`. Only the first dimension of `Z` depends on the batch; the parameter shapes do not.

</details>

<details>
<summary>Show answer — 4. Softmax</summary>

`softmax([1, 1, 1]) = [1/3, 1/3, 1/3]`, because the three exponentials are equal and the sum is three. `softmax([2.0, 1.0, 0.1]) = [0.6590, 0.2424, 0.0986]`; the entries sum to 1 and preserve the ordering of the logits. Adding a constant to all logits leaves the probabilities unchanged.

</details>

<details>
<summary>Show answer — 5. Parameter count and forward pass</summary>

For a 2–3–1 network with the weights from Section 6.4, `(2×3 + 3) + (3×1 + 1) = 13` parameters. `Z1 = [[1.9, 0.3, −0.4]]`; ReLU gives `A1 = [[1.9, 0.3, 0.0]]`; `Z2 = 0.72`; `A2 = sigmoid(0.72) = 0.6726`. With a batch of 4, every first dimension becomes 4 and the parameter shapes stay the same.

</details>

### Homework before Session 2

1. **Exercise 1 — Neuron forward pass (~20 min).** Complete all `# TODO` cells in `exercises/exercise_1_neuron_forward.ipynb`, including the 3–4–2 forward pass and the reflection questions. Check your work against the self-check list at the end of the notebook.
2. **Install and verify.** Run `python -m pip install -r requirements.txt` from the module root. Confirm NumPy `1.26.4` and Matplotlib `3.10.9`. Do not install PyTorch yet; Week 5 uses it.
3. **Read ahead.** Read Sections 1–3 of `lessons/session-2.md` (loss functions, gradients, and the start of backpropagation). Optional background: Nielsen, *Neural Networks and Deep Learning*, chapters 1–2, and the CS231n neural-network notes, both linked in `references.md`.

### Preview: Session 2

Session 2 turns predictions into learning. You will define MSE and binary cross-entropy, derive their gradients, apply the chain rule through a two-layer network, verify analytic gradients with finite differences, and watch a 2–8–1 NumPy network (33 parameters) train on the two-moons dataset. The reference run reaches `98.33%` training, `95.00%` validation, and `99.00%` test accuracy (99/100); you will also see why that test number needs a caveat and how to choose a learning rate on validation data rather than on test data.
