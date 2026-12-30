# Week 5 · Session 1 — Tensors, autograd, and `nn.Module`

| Field | Value |
|---|---|
| **Module** | Week 5 — Deep Learning with PyTorch (From Scratch to Edge AI) |
| **Session** | 1 of 2 |
| **Duration** | 105 minutes (fits a 90–120 minute slot) |
| **Audience** | University students and hobbyists who completed Weeks 1–4 |
| **Prerequisites** | Week 4 neural networks in NumPy (layers, loss, backpropagation, gradient descent); Week 2 NumPy arrays; Python functions and classes |
| **Materials** | Session 1 slides (27); `demos/week05_demo_1_tensors_autograd.ipynb`; a laptop or Google Colab. No dataset and no hardware board are needed (a whiteboard or screen annotation is used). |
| **Learning objectives addressed** | LO1, LO2, LO3, LO4 |

> **Week 5 takeaway:** A PyTorch training run is five steps repeated honestly — zero
> gradients, forward, loss, backward, step — then evaluate on data the model never saw.

## Session plan

| Time | Section | Content |
|---|---|---|
| 0:00–0:06 | 1. Welcome, roadmap, and objectives | Week 4 → Week 5 → Week 6; what a framework gives you; session map and takeaway |
| 0:06–0:18 | 2. Tensors I | Creation, shape/dtype/device, CPU versus GPU, indexing and slicing |
| 0:18–0:28 | 3. Tensors II | Reshape/transpose, broadcasting, math and reductions, the NumPy bridge |
| 0:28–0:36 | 4. Checkpoint 1 | Shape, broadcasting, and transpose problems with answers |
| 0:36–0:45 | 5. Autograd | Computational graph, worked derivatives, accumulation, `no_grad`, `detach`, linear-regression check |
| 0:45–0:55 | Break | — |
| 0:55–1:12 | 6. `nn.Module` and first networks | Class anatomy, `nn.Linear`, parameter counting, `nn.Sequential`, forward shape trace, inspection |
| 1:12–1:20 | 7. Checkpoint 2 | Autograd and parameter-count problems with answers |
| 1:20–1:33 | 8. Misconceptions and discussion | Six common errors with corrections; live Demo 1 wrap-up |
| 1:33–1:38 | 9. Summary | Key rules and the five-step loop preview |
| 1:38–1:45 | 10. Homework and preview | Exercise 1, reading, Session 2 preview |

## 1. Welcome, roadmap, and objectives

In Week 4 you built a neural network from scratch in NumPy. You wrote the forward pass,
derived the gradients by hand, and updated every weight with your own loop. That was the
right way to see what learning is. It is also slow to write, easy to get subtly wrong,
and impossible to move to a GPU without rewriting it.

A **deep learning framework** takes over the bookkeeping while leaving the design
decisions to you. PyTorch gives you three things on top of NumPy-like arrays:

1. **Tensors** that can live on a CPU or a GPU and support batched, vectorized math.
2. **Autograd**, which records operations and computes derivatives automatically.
3. **`nn.Module`**, a standard way to package layers, parameters, and a forward pass.

What PyTorch does *not* do is hide the training loop. You will still write
`zero_grad → forward → loss → backward → step` yourself in Session 2. That is a feature:
you can see and control every step, which matters when you later profile a model on an
edge device.

| Week | What you built | What changes now |
|---|---|---|
| 4 | A NumPy network with hand-written gradients | You understand what must happen under the hood |
| **5 (now)** | The same ideas in PyTorch, then a full MNIST pipeline | Arrays become tensors; gradients come from autograd; layers become modules |
| 6 | Convolutional networks for images | We replace the flattened MLP with layers that respect image structure |

By the end of this session you can create and manipulate tensors with confidence,
compute gradients with autograd, and build a network as an `nn.Module`. You will also
be able to count a network's parameters by hand. Session 2 adds data loading, the
training loop, evaluation, and checkpointing.

**Demo 1** (`demos/week05_demo_1_tensors_autograd.ipynb`) is the lab for this session
(about 3 s, no data). We run it alongside the explanations.

## 2. Tensors I: creation, attributes, devices, and indexing

### 2.1 Creating tensors

A **tensor** is an n-dimensional array with a shape, a data type, and a device. The
constructor `torch.tensor` copies Python data into a tensor; factory functions create
common patterns directly:

```python
import torch

a = torch.tensor([[1, 2], [3, 4]])   # from Python data, shape (2, 2)
z = torch.zeros(2, 3)                # all zeros, shape (2, 3)
o = torch.ones(2, 3)                 # all ones
r = torch.arange(0, 10, 2)           # [0, 2, 4, 6, 8]
l = torch.linspace(0, 1, 5)          # [0.0, 0.25, 0.5, 0.75, 1.0]
torch.manual_seed(42)
p = torch.rand(2, 2)                 # uniform values in [0, 1)
n = torch.randn(2, 2)                # standard normal values
```

`torch.manual_seed(42)` makes random numbers reproducible: run it immediately before
`torch.rand` or `torch.randn` to get the same values every time.

### 2.2 Shape, dtype, and device

Every tensor exposes three attributes that explain almost every runtime error you will
meet:

```python
t = torch.tensor([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]])
t.shape      # torch.Size([2, 3])
t.ndim       # 2
t.numel()    # 6 = 2 x 3
t.dtype      # torch.float32
t.device     # device(type='cpu')
```

A tensor's **shape** is the size of each dimension; `numel()` is the product of those
sizes. The **dtype** determines how each value is stored and which operations are legal.
Python integer literals become `torch.int64`; decimal literals become `torch.float32`.
This matters because some operations require floating point: `torch.arange(12).mean()`
raises an error, while `torch.arange(12.0).mean()` works.

Casting produces a new tensor: `ints.float()`, `t.long()`, or `t.to(torch.float64)`.
Float-to-integer casts **truncate toward zero**, so `torch.tensor([1.7, 2.3, -1.7]).long()`
becomes `[1, 2, -1]`, not `[2, 2, -2]`.

### 2.3 CPU versus GPU

By default, tensors live in CPU memory. If a CUDA GPU is available, `.to(device)` returns
a copy on the GPU, and `.cpu()` brings it back:

```python
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
x = torch.tensor([1.0, 2.0, 3.0])   # on the CPU
x_device = x.to(device)              # on `device` (a copy on CUDA)
back = x_device.cpu()                # back on the CPU
```

Two rules prevent most device errors:

- A model and its inputs must be on the **same device**. Moving only one raises a
  `RuntimeError` about expected and actual devices.
- `.to(device)` is **not** in-place. Write `x = x.to(device)` or `model.to(device)`.
  For a CPU-only machine, `device` is `cpu` and the same code works unchanged.

Why bother? A GPU runs many matrix operations in parallel. For our small MLP the
saving is seconds; for later CNNs it is much larger.

### 2.4 Indexing and slicing

Indexing follows NumPy. An integer selects one position and removes that dimension; a
slice keeps a dimension; a colon keeps everything; a boolean mask keeps the `True`
positions:

```python
m = torch.arange(12).reshape(3, 4)
m[0]          # first row: tensor([0, 1, 2, 3])
m[1, 2]       # one element: tensor(6); .item() gives Python int 6
m[:, 1]       # second column: tensor([1, 5, 9])
m[1:3, 2:4]   # rows 1 and 2, columns 2 and 3: [[6, 7], [10, 11]]
m[m > 6]      # values greater than 6: tensor([7, 8, 9, 10, 11])
m[-1]         # last row: tensor([8, 9, 10, 11])
```

Assignment modifies a tensor in place: `m[0, 0] = 99`. Use `m.clone()` for an
independent copy; a plain slice shares storage with `m`.

## 3. Tensors II: reshaping, broadcasting, math, and the NumPy bridge

### 3.1 Reshaping and transposing

`reshape` changes the shape while keeping the same total number of elements, reading
values in row-major order:

```python
x = torch.arange(6)        # [0, 1, 2, 3, 4, 5]
x.reshape(2, 3)            # [[0, 1, 2], [3, 4, 5]]
x.view(2, 3)               # same result, shared storage
```

`view` is cheaper because it does not copy, but it only works when the desired shape is
compatible with the tensor's current memory layout. A transpose swaps axes without
copying and leaves the tensor **non-contiguous**; `m.T` has shape `(4, 3)` for a `(3, 4)`
matrix, and `m.T.view(12)` raises an error. `m.T.reshape(12)` makes a contiguous copy
and returns `[0, 4, 8, 1, 5, 9, 2, 6, 10, 3, 7, 11]`; alternatively
`m.T.contiguous().view(12)` makes the copy explicit.

`unsqueeze` adds a dimension of size 1 and `squeeze` removes it. For a single grayscale
image of shape `(1, 28, 28)`, `image.flatten()` gives `(784,)`, and `image.unsqueeze(0)`
gives a batch of one, `(1, 1, 28, 28)`.

### 3.2 Broadcasting

Broadcasting combines shapes that are not identical without copying data. Align the
shapes from the right; two dimensions are compatible if they are equal or one is `1`;
the output uses the larger size.

```python
col = torch.arange(3).reshape(3, 1)
row = torch.arange(4).reshape(1, 4)
col + row            # shape (3, 4): row is added to every row of col
features = torch.tensor([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]])  # (2, 3)
bias = torch.tensor([10.0, 20.0, 30.0])                       # (3,)
features + bias      # shape (2, 3): bias is reused for each row
```

Worked shape analysis:

- `(3, 1)` and `(1, 4)`: each dimension has a `1`, so both expand → `(3, 4)`.
- `(2, 3)` and `(3,)`: pad the right-aligned second shape with a leading `1` →
  `(1, 3)`; `3 == 3`, so the result is `(2, 3)`.
- `(4, 1, 3)` and `(2, 3)`: align as `(4, 1, 3)` and `(1, 2, 3)` → `(4, 2, 3)`.
- `(2, 3)` and `(2, 4)`: the last dimensions are `3` and `4`, neither is `1`, so
  broadcasting fails with a `RuntimeError`.

Broadcasting makes `x @ W.T + b` add a bias to every row of a batch in one operation.

### 3.3 Math operations and reductions

Elementwise operators (`+`, `*`, `**`), matrix products, and reductions behave as in
NumPy:

```python
a = torch.tensor([1.0, 2.0, 3.0])
b = torch.tensor([4.0, 5.0, 6.0])
a + b               # [5, 7, 9]
a * b               # [4, 10, 18]
a ** 2              # [1, 4, 9]
torch.dot(a, b)     # 32.0 (1*4 + 2*5 + 3*6)

A = torch.arange(6.0).reshape(2, 3)
B = torch.arange(12.0).reshape(3, 4)
A @ B               # shape (2, 4)
A.sum()             # 15.0
A.sum(dim=0)        # [3.0, 5.0, 7.0] — one value per column
A.sum(dim=1)        # [3.0, 12.0]     — one value per row
A.mean()            # 2.5
```

For `A @ B`:

```text
row 0: [0, 1, 2] · columns of B → [20, 23, 26, 29]
row 1: [3, 4, 5] · columns of B → [56, 68, 80, 92]
```

`torch.softmax(logits, dim=1)` turns each row of scores into probabilities that sum to
1. For `[[2.0, 1.0, 0.1], [0.0, 3.0, 1.0]]` it returns approximately
`[[0.6590, 0.2424, 0.0986], [0.0420, 0.8438, 0.1142]]`. We will use it for inference
confidence, never before `CrossEntropyLoss`.

### 3.4 The NumPy bridge

`torch.from_numpy(array)` wraps a NumPy array **without copying**, so on the CPU both
names share memory:

```python
import numpy as np
arr = np.array([1.0, 2.0, 3.0])
t = torch.from_numpy(arr)
t[0] = 99.0
arr               # [99., 2., 3.] — the NumPy array changed too
```

Going back uses `tensor.numpy()`. Use `.clone()` for an independent copy, and
`.cpu().numpy()` before converting a CUDA tensor — `.numpy()` only works on CPU tensors
and also fails if the tensor requires gradients unless you call `.detach()` first.


## 4. Checkpoint 1 — Check your understanding: tensors in practice

Attempt each item on paper before opening its answer.

**Check your understanding 1 (shape, numel, dtype).** Given
`m = torch.arange(12).reshape(3, 4)`:
(a) What are `m.shape` and `m.numel()`?
(b) What is `m[:, 1]`?
(c) What is `m[1, 2].item()`?
(d) What is `m.dtype`, and what happens if you call `m.mean()`?

<details>
<summary>Show answer</summary>

(a) `(3, 4)` and `12`. (b) `tensor([1, 5, 9])`. (c) `6`. (d) `torch.int64`; `m.mean()`
raises a `RuntimeError` because the input is an integer tensor and `mean` requires a
floating-point or complex dtype. Use `m.float().mean()`, which gives `5.5`.

</details>

**Check your understanding 2 (broadcasting).** `a` has shape `(2, 1, 3)` and `b` has
shape `(1, 4, 1)`.
(a) What is the shape of `a + b`, and how many elements does it have?
(b) What happens for shapes `(2, 3)` and `(2, 4)`, and why?

<details>
<summary>Show answer</summary>

(a) Align `(2, 1, 3)` and `(1, 4, 1)` → `(2, 4, 3)`, which has `2 × 4 × 3 = 24`
elements. (b) `(2, 3) + (2, 4)` fails: the last dimensions are `3` and `4`, neither is
`1`, so the shapes are not broadcastable and PyTorch raises a `RuntimeError`.

</details>

**Check your understanding 3 (transpose and reshape).** For
`x = torch.arange(6).reshape(2, 3)`, what is the shape of `x.T`? Why does `x.T.view(6)`
fail, and what are two ways to flatten `x.T`?

<details>
<summary>Show answer</summary>

`x.T` has shape `(3, 2)` and is non-contiguous, so `view(6)` cannot reinterpret its
strides. Use `x.T.reshape(6)` or `x.T.contiguous().view(6)`. Both read the transposed
values in row-major order: `[0, 3, 1, 4, 2, 5]`.

</details>

## 5. Autograd: derivatives without hand calculus

### 5.1 The computational graph

For a tensor with `requires_grad=True`, PyTorch records every operation applied to it
as a node in a **computational graph**. Each operation also knows how to compute its
local derivative. When you call `.backward()` on a scalar output, autograd walks the
graph backwards, multiplies local derivatives by the chain rule, and stores the result
in the `.grad` attribute of each leaf tensor.

```python
x = torch.tensor(2.0, requires_grad=True)
y = x**2 + 5 * x
y.backward()
x.grad          # tensor(9.)
```

The arithmetic is exactly Week 4's calculus. For `y = x² + 5x`:

- `y` at `x = 2` is `2² + 5·2 = 4 + 10 = 14`.
- `dy/dx = 2x + 5`; at `x = 2`, that is `2·2 + 5 = 9`.

Autograd agrees without you writing the derivative formula. A slightly longer chain:
for `f = (3x + 1)²`, the outer derivative is `2(3x + 1)` and the inner derivative is `3`,
so `df/dx = 6(3x + 1)`. At `x = 2`: `f = 7² = 49` and `df/dx = 6·7 = 42`.

For a vector input, the gradient has the same shape as the input. For
`z = sum(v²)` with `v = [1, 2, 3]`, `∂z/∂vᵢ = 2vᵢ`, so the gradient is `[2, 4, 6]`.

### 5.2 Accumulation, zeroing, `no_grad`, and `detach`

**Gradients accumulate.** Calling `.backward()` again after a **fresh forward pass**
adds to `.grad` instead of replacing it. (Calling `.backward()` twice on one graph
without `retain_graph=True` raises `RuntimeError` in PyTorch 2.13; the code below
recomputes `x**2` each time, and passing `retain_graph=True` on the first call is the
alternative.)

```python
x = torch.tensor(2.0, requires_grad=True)
(x**2).backward()
x.grad          # tensor(4.)
(x**2).backward()  # fresh forward pass -> new graph
x.grad          # tensor(8.) — 4 + 4, accumulated
x.grad.zero_()  # clear it
(x**2).backward()  # fresh forward pass
x.grad          # tensor(4.) again
```

This is why Session 2's training loop calls `optimizer.zero_grad()` before every
`loss.backward()`. Forgetting it means each update uses a growing sum of gradients from
past batches, and training misbehaves in a way that is hard to spot.

**Evaluate without a graph.** `with torch.no_grad():` disables recording. Operations
inside it return tensors with `requires_grad=False`. Use it for evaluation and
inference: no graph means less memory and faster computation. `.detach()` returns a
tensor that shares data but is cut off from the graph, useful when you want to log or
plot a value without dragging the graph along.

### 5.3 Worked example: linear-regression gradients

This is the smallest complete learning problem, and you can check every number by hand.
Let `x = [1, 2, 3]` and `y = [3, 4, 5]` (the line `y = x + 2`). Start from `w = 1.0`,
`b = 0.0`, and use mean squared error:

```text
pred   = w·x + b            = [1, 2, 3]
error  = pred − y           = [−2, −2, −2]
L      = mean(error²)       = (4 + 4 + 4) / 3 = 4.0
dL/dw  = mean(2·error·x)    = 2/3 · (−2·1 − 2·2 − 2·3) = −24/3 = −8.0
dL/db  = mean(2·error)      = 2/3 · (−6) = −4.0
```

With learning rate `0.1`, gradient descent moves opposite the gradient:

```text
w_new = 1.0 − 0.1·(−8.0) = 1.8
b_new = 0.0 − 0.1·(−4.0) = 0.4
```

The new predictions are `[1.8·1 + 0.4, 1.8·2 + 0.4, 1.8·3 + 0.4] = [2.2, 4.0, 5.8]`.
Errors are `[−0.8, 0.0, +0.8]`, and the new loss is `(0.64 + 0 + 0.64) / 3 = 0.4267`,
down from `4.0`. The same computation in PyTorch confirms the hand arithmetic (Demo 1,
Section 8).

## 6. `nn.Module`: packaging layers and a forward pass

### 6.1 The two methods

A network is a class that inherits from `torch.nn.Module`. It creates layers in
`__init__` — after calling `super().__init__()` — and defines `forward`:

```python
import torch.nn as nn

class TinyNet(nn.Module):
    def __init__(self):
        super().__init__()
        self.fc1 = nn.Linear(4, 3)
        self.relu = nn.ReLU()
        self.fc2 = nn.Linear(3, 1)

    def forward(self, x):
        x = self.fc1(x)
        x = self.relu(x)
        x = self.fc2(x)
        return x
```

Assigning a layer to `self` registers its parameters automatically. Calling
`model(x)` runs `forward(x)` through `nn.Module.__call__`, which also executes
registered hooks — the basis of the shape-tracing helper in Exercise 2. Call
`model(x)`, not `model.forward(x)`.

For `TinyNet`, `fc1` has `4 × 3 = 12` weights and `3` biases (15 parameters); `fc2` has
`3 × 1 = 3` weights and `1` bias (4 parameters); the total is **19**.

### 6.2 `nn.Linear` and its parameter count

`nn.Linear(in_features, out_features)` computes `y = x @ W.T + b` for a batch `x` of
shape `(N, in_features)`. It stores `weight` of shape `(out_features, in_features)` and
`bias` of shape `(out_features,)`. For `nn.Linear(4, 3)`, the weight is `(3, 4)` and the
bias is `(3,)`; a `(5, 4)` input becomes `(5, 3)`.

The parameter count of `nn.Linear(a, b)` is `a × b + b = b(a + 1)` when the bias is
enabled (the default). For the MNIST model used in Session 2:

```text
flatten:  (N, 1, 28, 28) -> (N, 784)            0 parameters
fc1:      Linear(784, 128)  784×128 + 128  = 100,480
fc2:      Linear(128, 64)   128×64  + 64   =   8,256
fc3:      Linear(64, 10)    64×10   + 10   =     650
Total                                        = 109,386
```

In FP32, each parameter uses 4 bytes, so the raw weights are
`109,386 × 4 = 437,544` bytes (0.438 MB). We will use that fact later when models have
to fit on a small board (Week 8).

### 6.3 Composing networks and tracing shapes

`nn.Flatten()` converts `(N, 1, 28, 28)` to `(N, 784)` by default: it keeps dimension 0
(the batch) and flattens the rest. `nn.Sequential` chains layers in order when the
forward pass is a straight line:

```python
model = nn.Sequential(
    nn.Flatten(),
    nn.Linear(28 * 28, 128),
    nn.ReLU(),
    nn.Linear(128, 64),
    nn.ReLU(),
    nn.Linear(64, 10),
)
```

`Sequential` names its layers by index (`"0.weight"`, `"1.weight"`, …), while a custom
class uses attribute names (`"fc1.weight"`, …). Both approaches register the same
parameters and can produce identical outputs if the weights are copied across; the
custom class is more flexible when the forward pass has branches or reused layers.
With an 8-image batch:

```text
input   (8, 1, 28, 28)
flatten (8, 784)
fc1     (8, 128)   after ReLU: (8, 128)
fc2     (8, 64)    after ReLU: (8, 64)
fc3     (8, 10)    logits: one score per digit
```

The output is **logits**, not probabilities. `CrossEntropyLoss` expects raw logits (it
applies log-softmax internally); at inference you apply `torch.softmax(logits, dim=1)`
when you want probabilities.

### 6.4 Inspecting a model

Four calls cover most inspection needs:

```python
model.parameters()              # iterator over all parameter tensors
model.named_parameters()        # (name, tensor) pairs
model.state_dict()              # ordered dict of parameters and buffers
model.train() / model.eval()    # switch training vs evaluation behavior
```

`state_dict()` is what you save and load in Session 2. `train()`/`eval()` toggles
layers such as dropout and batch normalization; `MNISTMLP` has neither, but the habit
prevents bugs in Week 6. `eval()` does **not** disable gradients; `torch.no_grad()`
does. Evaluation uses both.

## 7. Checkpoint 2 — Check your understanding: autograd and modules

**Check your understanding 4 (autograd and accumulation).** Let
`x = torch.tensor(3.0, requires_grad=True)` and `y = x**2 + 2*x`.
(a) What is `y`?
(b) What is `x.grad` after one `y.backward()`?
(c) If you recompute `y = x**2 + 2*x` and call `y.backward()` again without zeroing,
what is `x.grad`?
(d) After `x.grad.zero_()`, recompute `y` and call `y.backward()` once more; what is
`x.grad`? (Calling `y.backward()` twice on one graph without `retain_graph=True` raises
`RuntimeError`; each backward here uses a fresh forward pass.)

<details>
<summary>Show answer</summary>

(a) `y = 3² + 2·3 = 9 + 6 = 15`. (b) `dy/dx = 2x + 2 = 8.0`. (c) With `y` recomputed,
the second backward adds another `8.0`, so `x.grad = 16.0` (same result with
`retain_graph=True` on the first call). (d) Zeroing clears the sum, so one more fresh
backward leaves `8.0`.

</details>

**Check your understanding 5 (parameter count).** A network is
`Linear(10, 5) → ReLU → Linear(5, 2)`.
(a) How many parameters does it have?
(b) What is the output shape for a batch of 4 samples with 10 features each?

<details>
<summary>Show answer</summary>

(a) First layer: `10 × 5 + 5 = 55`; second layer: `5 × 2 + 2 = 12`; total **67**
parameters. The ReLU has none. (b) Input `(4, 10)` → first linear `(4, 5)` → ReLU
`(4, 5)` → second linear `(4, 2)`. The output is two logits per sample.

</details>

**Check your understanding 6 (softmax and loss).** Why is there no `softmax` between
`Linear(5, 2)` and the loss when using `nn.CrossEntropyLoss`? When would you add one?

<details>
<summary>Show answer</summary>

`CrossEntropyLoss` takes raw logits and combines `log_softmax` with negative
log-likelihood in one numerically stable operation. Applying softmax first would make
the loss treat probabilities as logits, effectively normalizing twice and weakening
gradients. Add `torch.softmax(logits, dim=1)` only at inference, when you want to report
probabilities or confidence.

</details>

## 8. Common misconceptions

1. **"Tensors are just NumPy arrays."** The API is similar, but tensors add device
   placement, GPU execution, autograd, and batched operations; NumPy arrays can do
   neither GPUs nor gradients. The bridge is useful, but they are not interchangeable.
2. **"`.to(device)` moves in place, and PyTorch moves models and data for you."**
   `.to()` returns a tensor on the target device; reassign it, and move both model and
   batch to the same device. A mismatch raises a runtime error.
3. **"`view` and `reshape` are always interchangeable."** `view` requires a compatible
   memory layout. A transpose is non-contiguous, so use `reshape` or
   `.contiguous().view(...)` after transposing.
4. **"Calling `.backward()` resets gradients."** Gradients accumulate. That is why the
   training loop calls `optimizer.zero_grad()` before each backward pass. After a fresh
   forward pass (or with `retain_graph=True`), a second backward without zeroing adds to
   `.grad`; reusing one graph without `retain_graph=True` raises `RuntimeError`.
5. **"Put softmax in `forward` for classification."** `CrossEntropyLoss` expects
   logits. Softmax belongs at inference; applying it before the loss double-normalizes
   and harms numerical stability.
6. **"`model.eval()` turns off gradients, and `no_grad()` turns off dropout."** They
   are different switches: `eval()` changes layer behavior (dropout, batch
   normalization), while `no_grad()` disables graph construction. Evaluation needs both.

## 9. Summary, homework, and preview

**Summary.** You can create and inspect tensors, move them between devices, index,
reshape, transpose, broadcast, and combine them, compute gradients with autograd, and
build networks from `nn.Module`, `nn.Linear`, `nn.Flatten`, and `nn.Sequential`. You
can count parameters by hand: `Linear(a, b)` contributes `a·b + b`, and `MNISTMLP` has
**109,386**.

**Homework.**

- **Exercise 1 — Tensor operations and autograd (about 25–30 minutes).** Complete the
  TODOs in `exercises/exercise_1_tensors_autograd.ipynb`: creation, indexing, reshaping,
  manual `broadcast_shape`, math, and autograd checks including the linear-regression
  example. Run the self-check cell. No dataset is needed.
- **Run Demo 1 top to bottom.** Confirm the checks pass and that you can explain each
  output.
- **Read.** In `references.md`, read the annotations for the PyTorch tensor and autograd
  tutorials and for `nn.Module`; skim the `torch.Tensor` and `torch.autograd` API pages.

**Preview of Session 2.** In the lab you load MNIST with `Dataset`/`DataLoader`,
preprocess it with `ToTensor` and `Normalize`, build the `109,386`-parameter `MNISTMLP`,
train it with `CrossEntropyLoss` and Adam for 3 epochs, and evaluate it on all 10,000
test images. The reference run reaches **97.07%** (9,707/10,000) with 293 errors; we will
inspect the confusion matrix, save and reload the checkpoint, and classify a single
image.

> **Week 5 takeaway:** A PyTorch training run is five steps repeated honestly — zero
> gradients, forward, loss, backward, step — then evaluate on data the model never saw.
