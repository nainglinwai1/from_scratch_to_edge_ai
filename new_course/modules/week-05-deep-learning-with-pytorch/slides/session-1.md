---
marp: true
theme: week08
paginate: true
size: 16:9
footer: From Scratch to Edge AI · Week 5 · Session 1
---

<!-- _class: lead -->

# Tensors, gradients, and modules

## Week 5 · Session 1 — Deep Learning with PyTorch

105 minutes · Laptop or Colab · No hardware board; whiteboard used

> **Week 5 takeaway:** A PyTorch training run is five steps repeated honestly — zero gradients, forward, loss, backward, step — then evaluate on data the model never saw.

<!--
Speaker notes (0:00–0:01:15). Welcome to Week 5. Week 4 built a neural network from scratch in NumPy; today we move the same ideas into PyTorch. Read the takeaway sentence once now and tell students we will repeat it at the end of both sessions. Today needs no data and no hardware board: a whiteboard or screen annotation is used, and Demo 1 runs in a few seconds (about 3 s).
-->

---

## Where we are: from NumPy to PyTorch

| Week | What you built | What changes now |
|---|---|---|
| 4 | A NumPy network: manual forward pass, gradients, updates | You understand what must happen underneath |
| **5 (now)** | PyTorch tensors, autograd, `nn.Module`, a full MNIST pipeline | Arrays become tensors; gradients come from autograd; layers become modules |
| 6 | Convolutional networks for images | Replace the flattened MLP with layers that respect image structure |

- Session 1 (today): tensors, autograd, `nn.Module`.
- Session 2: data loading, loss and optimizer, training and evaluation loops, checkpoints.
- PyTorch does **not** hide the training loop — you still write it, which is why you can control and later profile every step.

<!--
Speaker notes (0:01:15–0:02:45). Place the week on the timeline: Week 4 gave the mental model, Week 5 gives the tool, Week 6 gives the right architecture for images. Emphasise that PyTorch automates gradients and layer bookkeeping but leaves the training loop explicit. Contrast with libraries that hide training behind a single fit() call; here you will see every step, which matters when we optimize for edge hardware later.
-->

---

## Session 1 at a glance

**By the end of this session you can:**

- **LO1** — Create, inspect, cast, and move tensors with the right shape, dtype, and device.
- **LO2** — Index, reshape, transpose, broadcast, and apply math and reductions.
- **LO3** — Compute gradients with autograd and handle accumulation, `no_grad`, and `detach`.
- **LO4** — Build networks with `nn.Module` and `nn.Linear`, count parameters, and trace forward shapes.

**Agenda:** Welcome & roadmap (6 min) → Tensors (22) → Checkpoint 1 (8) → Autograd (9) → Break (10) → `nn.Module` (17) → Checkpoint 2 (8) → Misconceptions (13) → Wrap-up (12) — total 105 minutes

<!--
Speaker notes (0:02:45–0:04:00). Walk the four objectives quickly. Point out the break at 0:45 and the two checkpoints at 0:28 and 1:12. The demo notebook is Demo 1; we will run cells alongside the explanations. Session 2 turns these building blocks into a complete training run.
-->

---

## From NumPy to PyTorch: the mapping

| Week 4 (NumPy) | Week 5 (PyTorch) |
|---|---|
| `np.array` | `torch.Tensor` |
| Manual `grad = ...` | `loss.backward()` → `.grad` |
| Weights and biases as arrays | `nn.Linear` (registered parameters) |
| Hand-written layer math | `nn.Module` with `forward()` |
| A Python loop over data | `Dataset` and `DataLoader` |

> PyTorch removes the bookkeeping; you keep the design decisions.

<!--
Speaker notes (0:04:00–0:06:00). Go row by row. The biggest conceptual shift is autograd: instead of deriving and coding gradients, you describe the forward computation and PyTorch builds a graph. The second shift is nn.Module: layers become attributes that register their parameters automatically. The third is data loading, which we cover in Session 2. Ask: "Which Week 4 line of code do you most want to stop writing?" — usually the backward pass.
-->

---

## Creating tensors

```python
import torch

a = torch.tensor([[1, 2], [3, 4]])   # shape (2, 2), int64
z = torch.zeros(2, 3)                # float32
o = torch.ones(2, 3)
r = torch.arange(0, 10, 2)           # [0, 2, 4, 6, 8]
l = torch.linspace(0, 1, 5)          # [0, 0.25, 0.5, 0.75, 1]

torch.manual_seed(42)
p = torch.rand(2, 2)                 # reproducible randoms
```

- `torch.tensor` copies Python data; factories build common patterns.
- Seed immediately before a random call for reproducibility.
- **Demo 1, cells 1–3:** run and compare with the printed shapes.

<!--
Speaker notes (0:06:00–0:08:30). Run Demo 1 cells 1–3 live. Point out that zeros and ones default to float32 while torch.tensor([[1,2],[3,4]]) is int64 because the literals are integers. Show that seeding and calling rand twice gives the same numbers; reseeding resets the stream. Ask students to predict the shape and dtype of linspace before running it.
-->

---

## Shape, dtype, device

```python
t = torch.tensor([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]])
t.shape    # torch.Size([2, 3])
t.numel()  # 6 = 2 x 3
t.dtype    # torch.float32
t.device   # device(type='cpu')
```

- Integer literals → `torch.int64`; decimal literals → `torch.float32`.
- Casting returns a **new** tensor: `ints.float()`, `t.long()`.
- Float → int truncates toward zero: `[1.7, 2.3, -1.7]` → `[1, 2, -1]`.
- Integer tensors reject `mean()`: use `m.float().mean()`.

<!--
Speaker notes (0:08:30–0:10:30). Run Demo 1 cell 4. Most PyTorch runtime errors are shape, dtype, or device mismatches, so make inspecting these attributes a reflex. Demonstrate the truncation surprise: .long() on [1.7, 2.3, -1.7] gives [1, 2, -1], not rounded values. Mention that integer tensors cannot be averaged directly; this is a common error when students compute column means.
-->

---

## CPU vs GPU

```python
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
x = torch.tensor([1.0, 2.0, 3.0])   # on the CPU
x_device = x.to(device)              # copy on `device`
back = x_device.cpu()                # back to the CPU
```

- A model and its inputs must be on the **same device**.
- `.to(device)` is not in-place: reassign (`x = x.to(device)`).
- Same code works on a CPU-only laptop; `device` is simply `cpu`.
- **Demo 1, cell 5:** this machine prints `cuda`; a CPU machine prints `cpu`.

<!--
Speaker notes (0:10:30–0:13:30). Run Demo 1 cell 5. Explain why GPUs help: many matrix operations in parallel, so training large networks is much faster. For the small MLP in this module, a GPU shortens the reference run from about 21 s on CPU to about 14 s; later CNNs gain much more. Warn about device mismatch errors: moving the model but not the batch, or the reverse. .to(device) returns a tensor on the target device; on CPU-to-CPU it may return the same object, so always reassign for clarity.
-->

---

## Indexing and slicing

```python
m = torch.arange(12).reshape(3, 4)
m[0]          # row 0: tensor([0, 1, 2, 3])
m[1, 2]       # tensor(6); .item() gives Python int 6
m[:, 1]       # column 1: tensor([1, 5, 9])
m[1:3, 2:4]   # [[6, 7], [10, 11]]
m[m > 6]      # tensor([7, 8, 9, 10, 11])
m[-1]         # last row: [8, 9, 10, 11]
```

- An integer removes a dimension; a slice keeps it; `:` keeps everything.
- `m.clone()` copies; a plain slice shares storage with `m`.
- **Demo 1, cell 6:** run the examples and change `m_copy[0, 0]`.

<!--
Speaker notes (0:13:30–0:18:00). Run Demo 1 cell 6. This is a quick refresher from Week 2 with one PyTorch twist: .item() converts a one-element tensor to a Python scalar. Show boolean masking m[m > 6]. Ask students to predict the shape of m[:, 1] — (3,), because the column index selects one column and removes that dimension. Mention that assignment modifies in place and that clone() is needed for an independent copy.
-->

---

## Reshaping and transposing

```python
x = torch.arange(6)
x.reshape(2, 3)    # [[0, 1, 2], [3, 4, 5]]
x.view(2, 3)       # same values; shares storage

m = torch.arange(12).reshape(3, 4)
m.T.shape          # (4, 3)
m.T.reshape(12)    # works; copies if needed
# m.T.view(12)     -> RuntimeError: non-contiguous
```

- `reshape` keeps the element count; `view` requires a compatible layout.
- A transpose is non-contiguous: use `reshape` or `.contiguous().view(...)`.
- `unsqueeze(0)` adds a batch axis: `(1, 28, 28)` → `(1, 1, 28, 28)`.
- `image.flatten()` gives `(784,)` for one MNIST image.

<!--
Speaker notes (0:18:00–0:20:30). Run Demo 1 cell 7. Explain contiguity simply: memory stores elements in a linear order; view can only reinterpret that order, while transpose changes which logical axis maps to memory without moving data. reshape checks and copies when needed. This matters later when students write x.view(x.size(0), -1) after a transpose or pooling layer and get a cryptic error; the fix is reshape or contiguous(). Emphasise that flattening an image loses spatial structure, which we return to at the end of Session 2.
-->

---

## Broadcasting

```python
col = torch.arange(3).reshape(3, 1)
row = torch.arange(4).reshape(1, 4)
(col + row).shape            # (3, 4)

features = torch.tensor([[1., 2., 3.], [4., 5., 6.]])  # (2, 3)
bias = torch.tensor([10., 20., 30.])                   # (3,)
(features + bias).shape      # (2, 3)

torch.zeros(4, 1, 3) + torch.zeros(2, 3)  # -> (4, 2, 3)
# torch.zeros(2, 3) + torch.zeros(2, 4)  -> RuntimeError
```

- Align shapes from the **right**; dimensions match if equal or one is `1`.
- The output takes the larger size in each dimension.
- **Demo 1, cell 8:** watch `features + bias` reuse the bias row.

<!--
Speaker notes (0:20:30–0:23:30). Run Demo 1 cell 8. Work the shape examples on the whiteboard: (3,1) and (1,4) become (3,4); (4,1,3) and (2,3) align as (4,1,3) and (1,2,3), giving (4,2,3). The incompatible (2,3) and (2,4) error names the last dimensions 3 and 4. Explain why broadcasting matters: nn.Linear computes x @ W.T + b, adding a bias vector to every row of a batch without a loop, and normalization uses the same mechanism.
-->

---

## Math operations and reductions

```python
a = torch.tensor([1., 2., 3.]); b = torch.tensor([4., 5., 6.])
a + b               # [5, 7, 9]
a * b               # [4, 10, 18]
torch.dot(a, b)     # 32.0

A = torch.arange(6.).reshape(2, 3)
B = torch.arange(12.).reshape(3, 4)
C = A @ B           # shape (2, 4)
A.sum(dim=0)        # [3, 5, 7]  (one value per column)
A.sum(dim=1)        # [3, 12]    (one value per row)
```

- `torch.softmax(logits, dim=1)` turns each row into probabilities.
- Softmax is for **inference confidence**, not before `CrossEntropyLoss`.
- **Demo 1, cell 9:** check `C` and the row/column reductions.

<!--
Speaker notes (0:23:30–0:26:00). Run Demo 1 cell 9. Distinguish elementwise multiplication (*) from matrix multiplication (@). Walk the A @ B result row by row: [0,1,2] times the columns of B gives [20,23,26,29], and [3,4,5] gives [56,68,80,92]. Clarify dim semantics: sum(dim=0) collapses rows and leaves one value per column; sum(dim=1) collapses columns and leaves one value per row. Preview that CrossEntropyLoss expects logits, so we do not apply softmax in forward.
-->

---

## The NumPy bridge

```python
arr = np.array([1.0, 2.0, 3.0])
t = torch.from_numpy(arr)   # shares memory (CPU only)
t[0] = 99.0
arr                         # [99., 2., 3.]

clone = t.clone()           # independent copy
t.to(device).cpu().numpy()  # back to a NumPy array
```

- `from_numpy` and `.numpy()` **share memory** on the CPU.
- `.clone()` (or `.copy()`) when you need independence.
- A CUDA tensor needs `.cpu()` first; a gradient-tracked tensor needs `.detach()`.

<!--
Speaker notes (0:26:00–0:28:00). Run Demo 1 cell 10. Change t[0] and show the NumPy array changes too — that is shared memory. Then show clone is independent. This bridge lets students reuse NumPy preprocessing or plotting code. Warn that calling .numpy() directly on a CUDA tensor or a tensor that requires grad raises an error; the safe pattern is t.detach().cpu().numpy().
-->

---

## Checkpoint 1 — tensors in practice

**1. Shape and dtype.** `m = torch.arange(12).reshape(3, 4)`
(a) `m.shape` and `m.numel()`? (b) `m[:, 1]`? (c) `m[1, 2].item()`?
(d) What is `m.dtype`, and what happens if you call `m.mean()`?

**2. Broadcasting.** `a` has shape `(2, 1, 3)`, `b` has shape `(1, 4, 1)`.
(a) Shape of `a + b`, and number of elements? (b) What happens with `(2, 3)` and `(2, 4)`, and why?

**3. Transpose and reshape.** For `x = torch.arange(6).reshape(2, 3)`, what is `x.T.shape`?
Why does `x.T.view(6)` fail, and what are two ways to flatten `x.T`?

> Try each item on paper first — check the shape, then the values.

<!--
Speaker notes (0:28:00–0:32:00). Give students about three minutes on paper; circulate and listen for the integer-mean trap and for confusing (3,4) with (4,3). Do not reveal answers until most have attempted all three. Remind them that a transpose does not copy data.
-->

---

## Checkpoint 1 — answers

**1.** (a) `(3, 4)`, `12`. (b) `tensor([1, 5, 9])`. (c) `6`.
(d) `torch.int64`; `m.mean()` raises `RuntimeError` (integer input); `m.float().mean()` = `5.5`.

**2.** (a) `(2, 4, 3)` with `2 × 4 × 3 = 24` elements. (b) `(2, 3) + (2, 4)` fails: the last dimensions are `3` and `4`, neither is `1`.

**3.** `x.T` has shape `(3, 2)` and is non-contiguous. `x.T.view(6)` fails; use `x.T.reshape(6)` or `x.T.contiguous().view(6)` → `[0, 3, 1, 4, 2, 5]`.

<!--
Speaker notes (0:32:00–0:36:00). Walk each part. Part 1d is the trap: mean() on a LongTensor errors; casting to float first gives 5.5 because 0 through 11 average to 5.5. Part 2a: pad (1,4,1) and (2,1,3) on the left? Align from the right: (2,1,3) and (1,4,1) pair as 2 vs 1, 1 vs 4, 3 vs 1, giving (2,4,3). Part 3: transposed values read row-major are [0,3,1,4,2,5]; confirm with Demo 1 if time allows.
-->

---

## Autograd: the engine behind learning

```python
x = torch.tensor(2.0, requires_grad=True)
y = x**2 + 5 * x
y.backward()
x.grad          # tensor(9.)
```

- `requires_grad=True` records every operation on the tensor in a **computational graph**.
- `.backward()` walks the graph backwards with the chain rule and fills `.grad`.
- Worked arithmetic: `y = 2² + 5·2 = 14`; `dy/dx = 2x + 5 = 2·2 + 5 = 9`.
- This replaces the manual backward pass from Week 4.

<!--
Speaker notes (0:36:00–0:38:30). Run Demo 1 cell 11. Draw the tiny graph x -> x**2, 5x -> sum -> y on the whiteboard. Autograd stores the local derivative at each node and applies the chain rule. Ask students what y is before revealing 14; then what the derivative is before revealing 9. Stress that the graph is built dynamically during the forward pass, which is why Python control flow works naturally.
-->

---

## Autograd worked example

**Chain rule.** `f = (3x + 1)²` at `x = 2`: `f = 7² = 49`; `df/dx = 6(3x + 1) = 42`.

**Vector input.** `v = [1, 2, 3]`; `z = sum(v²) = 14`; `dz/dv = 2v = [2, 4, 6]`.

**Linear regression — hand-checkable.** `x = [1, 2, 3]`, `y = [3, 4, 5]`, `w = 1`, `b = 0`:
- `pred = [1, 2, 3]`; errors `[-2, -2, -2]`; `L = mean(error²) = 4.0`.
- `dL/dw = mean(2·error·x) = -24/3 = -8.0`; `dL/db = mean(2·error) = -4.0`.
- One step with `lr = 0.1`: `w = 1.8`, `b = 0.4`; new loss `0.4267`.

<!--
Speaker notes (0:38:30–0:41:30). Run Demo 1 cells 12 and 14. Work the linear-regression arithmetic on the whiteboard: predictions are w*x + b = [1,2,3], errors are [-2,-2,-2], and mean squared error is 4.0. Derive dL/dw = (2/3)(-2*1 - 2*2 - 2*3) = -8 and dL/db = 2(-2) = -4. One gradient-descent step gives w = 1 - 0.1(-8) = 1.8, b = 0.4; new predictions [2.2, 4.0, 5.8], new loss 0.4267. This is the exact update rule Week 4 implemented by hand.
-->

---

## Gradient accumulation, `no_grad`, and `detach`

```python
x = torch.tensor(2.0, requires_grad=True)
(x**2).backward()
x.grad             # 4.0
(x**2).backward()  # fresh forward pass -> new graph
x.grad             # 8.0  (accumulated!)
x.grad.zero_()
(x**2).backward()
x.grad             # 4.0

with torch.no_grad():
    y = x**2       # requires_grad False
y2 = (x**2).detach()   # shares data, no graph
```

- Gradients **accumulate**; clear them with `zero_grad()` each training step.
- `no_grad()` saves memory and time during evaluation and inference.
- Each `(x**2)` is a new graph; calling `backward()` twice on one graph without `retain_graph=True` raises `RuntimeError`.

<!--
Speaker notes (0:41:30–0:45:00). Run Demo 1 cells 13–14. Each `(x**2)` creates a fresh graph; two backward passes without zeroing give 8.0, not 4.0. Mention that PyTorch 2.13 raises RuntimeError if backward is called twice on one graph without retain_graph=True; recomputing the forward pass (as Demo 1 does) or passing retain_graph=True is required. This is why the training loop calls zero_grad before backward; we will see the bug in Session 2. Show no_grad returns requires_grad False. detach() is useful for logging or plotting values without keeping the graph. Mention that calling backward on a non-scalar output requires a gradient argument; our losses are scalars. Break next.
-->

---

## `nn.Module`: layers as attributes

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
        return self.fc2(x)
```

- `super().__init__()` first; layer attributes register their parameters.
- `forward` defines the computation; call `model(x)`, not `model.forward(x)`.
- `TinyNet` has `4×3+3 + 3×1+1 = 19` parameters.

<!--
Speaker notes (0:55:00–0:59:00). Run Demo 1 cell 15. Explain how assigning nn.Linear to self registers weight and bias, making model.parameters() and state_dict() work. Calling model(x) goes through nn.Module.__call__, which runs hooks; calling model.forward(x) skips them. Show the printed model structure and the parameter breakdown: fc1 has 12 weights and 3 biases, fc2 has 3 weights and 1 bias, total 19. Ask students to count before revealing.
-->

---

## `nn.Linear` and parameter counting

- `nn.Linear(in_features, out_features)` computes `y = x @ W.T + b`.
  `weight` has shape `(out_features, in_features)`; `bias` has shape `(out_features,)`.
- Parameters per linear layer (with bias): `in_features × out_features + out_features`.

| Layer | Configuration | Parameters |
|---|---|---:|
| `fc1` | `Linear(784, 128)` | `784×128 + 128 = 100,480` |
| `fc2` | `Linear(128, 64)` | `128×64 + 64 = 8,256` |
| `fc3` | `Linear(64, 10)` | `64×10 + 10 = 650` |
| **Total** | `MNISTMLP` | **109,386** |

- FP32 weights: `109,386 × 4 = 437,544` bytes (0.438 MB).

<!--
Speaker notes (0:59:00–1:02:00). Run Demo 1 cells 15–16 and show the weight shape (out, in). Work each row on the whiteboard: 784*128 = 100,352, plus 128 bias = 100,480; 128*64 = 8,192 plus 64 = 8,256; 64*10 = 640 plus 10 = 650; total 109,386. Ask students to compute Linear(4,3) and Linear(3,1) from TinyNet; they should get 15 + 4 = 19. Connect 109,386 * 4 bytes to model storage, which becomes important in Week 8.
-->

---

## Composing a network and tracing shapes

```python
model = nn.Sequential(
    nn.Flatten(),
    nn.Linear(28 * 28, 128), nn.ReLU(),
    nn.Linear(128, 64), nn.ReLU(),
    nn.Linear(64, 10),
)
x = torch.zeros(8, 1, 28, 28)
model(x).shape      # (8, 10)
```

- `nn.Flatten()` keeps the batch dimension: `(8, 1, 28, 28)` → `(8, 784)`.
- Shape trace: `(8,784)` → `(8,128)` → `(8,64)` → `(8,10)`.
- Outputs are **logits**, not probabilities; `CrossEntropyLoss` expects logits.
- `Sequential` keys are indices (`"1.weight"`); a custom class keeps names (`"fc1.weight"`).

<!--
Speaker notes (1:02:00–1:06:30). Run Demo 1 cells 17–18. Show the printed Sequential and the forward shape. Walk the shape trace: flatten keeps batch 8 and turns 1*28*28 into 784; fc1 to 128; ReLU preserves shape; fc2 to 64; fc3 to 10 logits. Warn against softmax here. Explain that Sequential and a custom class hold the same parameters; Exercise 2 copies weights between them to prove outputs match. Custom classes are better when forward has branches or shared layers.
-->

---

## Inspecting a model

```python
model.parameters()          # iterator of all parameter tensors
model.named_parameters()    # (name, tensor) pairs
model.state_dict()          # ordered dict for saving/loading
model.train()               # training behavior
model.eval()                # inference behavior
```

- `MNISTMLP` has **109,386** parameters and raw FP32 weights of **437,544 bytes** (0.438 MB).
- `state_dict()` is what we save in Session 2 — not the whole model object.
- `eval()` changes layer behavior (dropout, batch norm); it does **not** disable gradients.
- `torch.no_grad()` disables graph recording. Evaluation uses **both**.

<!--
Speaker notes (1:06:30–1:12:00). Run Demo 1 cells 17–18. Show named_parameters and state_dict keys for TinyNet and Sequential. Emphasise the separation: eval() toggles layer semantics, no_grad() toggles graph construction. For MNISTMLP (no dropout or batch norm) predictions do not change with eval(), but the habit prevents bugs in Week 6. Checkpoint 2 next: autograd and parameter counts.
-->

---

## Checkpoint 2 — autograd and modules

**1. Autograd.** `x = torch.tensor(3.0, requires_grad=True)`, `y = x**2 + 2*x`.
(a) What is `y`? (b) `x.grad` after one backward? (c) After recomputing `y`, a second backward without zeroing? (d) After `x.grad.zero_()` and a fresh backward?

**2. Parameters.** `Linear(10, 5) → ReLU → Linear(5, 2)`.
(a) How many parameters? (b) Output shape for a batch of 4 samples with 10 features?

**3. Softmax.** Why is there no `softmax` before `nn.CrossEntropyLoss`? When do you add one?

> Recompute `y` before each backward (or use `retain_graph=True`); reusing one graph raises `RuntimeError`.

<!--
Speaker notes (1:12:00–1:16:00). Give students three minutes. Tell them each backward uses a fresh forward pass (or retain_graph=True on the first); calling backward twice on one graph without it raises RuntimeError in PyTorch 2.13. Circulate and watch for the accumulation error: some will say the second gradient is 8 rather than 16. For parameter counting, remind them to add biases: 10*5 + 5 = 55 and 5*2 + 2 = 12. Part 3 is conceptual; ask what CrossEntropyLoss expects as its input.
-->

---

## Checkpoint 2 — answers

**1.** (a) `y = 3² + 2·3 = 9 + 6 = 15`. (b) `2x + 2 = 8.0`. (c) With `y` recomputed (or `retain_graph=True`), `8.0 + 8.0 = 16.0` (accumulated). (d) Zeroing clears the sum; one more fresh backward gives `8.0`.

**2.** (a) `10×5 + 5 = 55`; `5×2 + 2 = 12`; total **67** parameters. (b) `(4, 10) → (4, 5) → (4, 5) → (4, 2)`.

**3.** `CrossEntropyLoss` takes raw logits and fuses log-softmax with negative log-likelihood for numerical stability. Applying softmax first double-normalizes and weakens gradients. Add `torch.softmax(logits, dim=1)` only at inference for probabilities.

<!--
Speaker notes (1:16:00–1:20:00). Walk each answer. In part 1, write y = x^2 + 2x and dy/dx = 2x + 2; at x = 3, grad = 8. A second backward on a fresh graph (or with retain_graph=True) adds to the first, giving 16; calling backward twice on one graph without retain_graph=True raises RuntimeError. Zeroing resets it. Part 2: output is two logits per sample. Part 3: connect to Session 2's loss cell; CrossEntropyLoss expects logits of shape (N, C) and labels of shape (N,). Common mistake: softmax in forward.
-->

---

## Common misconceptions (1 of 2)

| Myth | Reality |
|---|---|
| "Tensors are just NumPy arrays." | Tensors add device placement, GPU execution, autograd, and batched operations. |
| "`.to(device)` moves the tensor in place; PyTorch moves the model and data for you." | `.to()` returns a tensor on the target device — reassign it. You must move both model and inputs to the same device. |
| "`view` and `reshape` are always interchangeable." | `view` needs a compatible memory layout; after a transpose use `reshape` or `.contiguous().view(...)`. |

<!--
Speaker notes (1:20:00–1:26:30). Ask students to restate each myth in their own words before revealing the reality. For the device row, demonstrate or describe the RuntimeError when the model is on CUDA and inputs are on CPU. For the view row, recall the m.T.view(12) failure from Demo 1. The bridge to NumPy is useful, but tensors carry extra state: dtype, device, and autograd metadata.
-->

---

## Common misconceptions (2 of 2)

| Myth | Reality |
|---|---|
| "Calling `.backward()` resets gradients." | Gradients **accumulate** into `.grad`. Clear them with `zero_grad()` before each backward pass. |
| "Put softmax in `forward` for classification." | `CrossEntropyLoss` expects logits; softmax belongs at inference. Double-normalizing weakens gradients. |
| "`eval()` disables gradients, and `no_grad()` disables dropout." | `eval()` changes layer behavior; `no_grad()` disables graph recording. Evaluation needs both. |

<!--
Speaker notes (1:26:30–1:33:00). These three mistakes cause most Session 2 bugs. Accumulation: connect to the checkpoint example where two backwards gave 16. Softmax: connect to the cross-entropy loss in Session 2. eval versus no_grad: they are independent switches; forgetting no_grad still works but wastes memory and time, while forgetting eval can change dropout behavior once models include it. Preview: the five-step loop in Session 2 uses zero_grad, backward, and eval/no_grad together.
-->

---

## Key takeaways

- **Tensor = shape + dtype + device.** Most errors are mismatches in one of these.
- **Reshape keeps the element count; `view` needs contiguous storage; a transpose is non-contiguous.**
- **Broadcasting** aligns shapes from the right; dimensions must be equal or `1`.
- **Autograd** records operations; `.backward()` accumulates into `.grad`; call `zero_grad()` each step; use `no_grad()` for evaluation.
- **`nn.Module`**: layers in `__init__`, computation in `forward`, call `model(x)`.
- **Parameters:** `Linear(a, b)` has `a×b + b`; `MNISTMLP` has **109,386**.

> **Week 5 takeaway:** A PyTorch training run is five steps repeated honestly — zero gradients, forward, loss, backward, step — then evaluate on data the model never saw.

<!--
Speaker notes (1:33:00–1:38:00). Recite the bullet rules and the takeaway together. Quick retrieval: if a transpose then flatten fails, what do you use? reshape or contiguous().view. If two backwards are called without zeroing after fresh forwards (or with retain_graph=True), what happens? grad doubles. If a model is on CUDA and inputs are on CPU? RuntimeError. If someone puts softmax in forward before CrossEntropyLoss? double normalization. If the model shows eval mode but gradients are still tracked? eval does not disable autograd; use no_grad.
-->

---

## Homework & next session

**Before Session 2**

- **Exercise 1 — Tensor operations and autograd (~25–30 min):** complete `exercises/exercise_1_tensors_autograd.ipynb`, including `broadcast_shape` by hand and the linear-regression gradient check. No data needed.
- **Run Demo 1 top to bottom:** confirm the final check cell prints "All demo checks passed."
- **Read:** `references.md` entries for tensors, autograd, and `nn.Module`.

**Next — Session 2 lab**

`Dataset`/`DataLoader` → `CrossEntropyLoss` + Adam → five-step loop → evaluate on 10,000 MNIST test images → confusion matrix → checkpoint → single-image inference. Reference: **97.07%** (9,707/10,000).

<!--
Speaker notes (1:38:00–1:45:00). Assign Exercise 1 (about 25–30 minutes). Ask students to run Demo 1 and make sure the checks pass; if the device cell prints cpu on their laptop that is expected. Point them to the annotated references for the tensor and autograd tutorials and nn.Module. Preview Session 2: we load MNIST, train the 109,386-parameter MNISTMLP for 3 epochs, and reach 97.07% (9,707/10,000) on the full test set. Ask them to bring one question about the five-step loop. End of Session 1.
-->
