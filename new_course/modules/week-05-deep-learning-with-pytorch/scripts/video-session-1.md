# Week 5 · Session 1 — Video recording script

## Tensors, gradients, and modules

| Field | Value |
|---|---|
| **Module** | Week 5 — Deep Learning with PyTorch (From Scratch to Edge AI) |
| **Session** | 1 of 2 — Tensors, gradients, and modules |
| **Target runtime** | 105 minutes (fits a 90–120 minute slot) |
| **Slide count** | 27 slides (1–27, deck order) |
| **Slide deck source** | `modules/week-05-deep-learning-with-pytorch/slides/session-1.md` (Marp Markdown; theme `slides/theme.css`) |
| **Exported deck** | `modules/week-05-deep-learning-with-pytorch/slides/export/session-1.html` · `slides/export/session-1.pptx` |
| **Recording assets** | Slides; `demos/week05_demo_1_tensors_autograd.ipynb` (19 executed code cells, about 3 s); no dataset |
| **Presenter** | Lead instructor, on camera (picture-in-picture) with 1080p slide screen-capture |
| **Format** | Recorded lesson: presenter camera + slide narration + live coding of Demo 1 + pause-and-attempt student activities; 10-minute break at 0:45 |

**Takeaway sentence (read twice at the open and twice at the close):** “A PyTorch training run is five steps repeated honestly — zero gradients, forward, loss, backward, step — then evaluate on data the model never saw.”

**Production notes**

- Screen-capture at 1080p (1920 × 1080, 30 fps); slides full-frame, presenter in a corner picture-in-picture. When running Demo 1, switch to the notebook at readable zoom (browser or Jupyter at 125–150%).
- Define each acronym on first spoken use: GPU (graphics processing unit), CUDA (NVIDIA’s GPU computing platform), dtype (data type), API (application programming interface). Say “row-major order”, “non-contiguous”, and “broadcast” clearly; spell the words “autograd”, “dtype”, “numel”.
- Do not read slide code line by line; run the matching Demo 1 cell, point at the printed output, then explain the rule. Demo 1 cell numbers below refer to the executed cell counts shown in Jupyter (`In [1]` … `In [19]`).
- Canonical numbers only: `y = x² + 5x` at `x = 2` gives `y = 14` and `dy/dx = 9.0`; `(3x + 1)²` at `x = 2` gives `49` and `42.0`; the linear-regression example gives loss `4.0`, `dL/dw = -8.0`, `dL/db = -4.0`, and after one step `w = 1.8`, `b = 0.4`, loss `0.4267`; `TinyNet` has `19` parameters; `MNISTMLP` has `109,386` parameters (`100,480 + 8,256 + 650`), raw FP32 weights `437,544` bytes.
- `[PAUSE]` cues are real silent holds; keep the slide or a timer card up and do not fill the silence.
- The scripted `[SAY]` narration is 3,826 words — roughly 27 minutes of continuous speech at 140 words per minute. The remaining time is for silent pauses, student work at the two checkpoints, live Demo 1 cells, whiteboard annotation, and the 10-minute break. Do not pad the narration to fill each segment.

---

## Run of show

| Timestamp range | Slide number(s) | Segment title | Mode |
|---|---|---|---|
| 0:00–0:06 | 1–4 | Welcome, roadmap, objectives, and the NumPy-to-PyTorch mapping | presenter camera + slide narration |
| 0:06–0:18 | 5–8 | Tensors I: creation, attributes, devices, indexing | slide narration + Demo 1 |
| 0:18–0:28 | 9–12 | Tensors II: reshape/transpose, broadcasting, math, NumPy bridge | slide narration + Demo 1 |
| 0:28–0:36 | 13–14 | Checkpoint 1 and answers | student activity + slide narration |
| 0:36–0:45 | 15–17 | Autograd: scalar, chain rule, linear regression, accumulation | slide narration + Demo 1 + whiteboard work |
| 0:45–0:55 | — | Break | break |
| 0:55–1:12 | 18–21 | `nn.Module`, `nn.Linear`, composing and inspecting networks | slide narration + Demo 1 |
| 1:12–1:20 | 22–23 | Checkpoint 2 and answers | student activity + slide narration |
| 1:20–1:33 | 24–25 | Common misconceptions | slide narration + discussion |
| 1:33–1:38 | 26 | Key takeaways | presenter camera + slide narration |
| 1:38–1:45 | 27 | Homework and Session 2 preview | presenter camera + slide narration |

**Timing notes.** Timestamps match the deck speaker notes and `instructor-guide.md`: roadmap 0:00–0:06; tensors 0:06–0:28; Checkpoint 1 0:28–0:36 (about 3 minutes of student work plus a walkthrough); autograd 0:36–0:45; break 0:45–0:55; `nn.Module` 0:55–1:12; Checkpoint 2 1:12–1:20; misconceptions 1:20–1:33; takeaways 1:33–1:38; homework 1:38–1:45. The spoken `[SAY]` lines total 3,826 words (about 27 minutes at 140 wpm); the remaining segment time is deliberately left for `[DO]` demo runs, silent `[PAUSE]` work, student answers, whiteboard arithmetic, and the break, not continuous talking.

---

## Detailed script

**[0:00–0:01:15] Slide 1 — Tensors, gradients, and modules**

[ON SCREEN] Title slide, session line, and the Week 5 takeaway box.

[SAY] Welcome to Week 5. Last week you built a neural network from scratch in NumPy: you wrote the forward pass, derived the gradients by hand, and updated every weight yourself. That was the right way to understand learning. Today we move the same ideas into PyTorch, the framework we use for the rest of the course. Here is our compass for both sessions. “A PyTorch training run is five steps repeated honestly — zero gradients, forward, loss, backward, step — then evaluate on data the model never saw.” Let me say that again. “A PyTorch training run is five steps repeated honestly — zero gradients, forward, loss, backward, step — then evaluate on data the model never saw.” Today needs no dataset and no hardware board. We will run Demo 1, which takes a few seconds, alongside the explanations. Session 2 turns today’s building blocks into a complete MNIST training run.

[DO] Read the takeaway twice; cut to presenter camera.

[TRANSITION] Let’s place Week 5 on the road from NumPy to convolutions.

**[0:01:15–0:02:45] Slide 2 — Where we are: from NumPy to PyTorch**

[ON SCREEN] Three-row table: Week 4 NumPy network, Week 5 PyTorch, Week 6 convolutions; session split.

[SAY] Read this as a progression, not a list. Week 4 gave you the mental model: a network is layers of weights, a forward pass, a loss, and gradients. Week 5 gives you the tool: tensors, automatic differentiation, and modules. Week 6 gives you the right architecture for images: convolutions. This session covers three of those pieces: tensors, autograd, and `nn.Module`. Session 2 adds data loading, the training and evaluation loops, checkpoints, and inference. Notice that PyTorch does not hide the training loop. Unlike libraries that offer a single `fit()` call, PyTorch leaves the loop explicit. That is a feature: you can see every step, debug it, and later profile it when the model runs on an edge device.

[DO] Point Week 4 → Week 5 → Week 6; underline “you still write it”.

[TRANSITION] Here is what you will be able to do by the end of today.

**[0:02:45–0:04:00] Slide 3 — Session 1 at a glance**

[ON SCREEN] LO1–LO4 bullets and the 105-minute agenda with the break at 0:45.

[SAY] Four outcomes today. You will create and move tensors with the right shape, dtype, and device; index, reshape, transpose, and broadcast them; compute gradients with autograd and handle accumulation and `no_grad`; and build a network from `nn.Module` while counting its parameters. Here is the shape of the session. We spend about twenty-two minutes on tensors, then eight minutes on Checkpoint 1. After that, nine minutes on autograd, and a ten-minute break at 0:45. We return for seventeen minutes on `nn.Module`, take Checkpoint 2, spend thirteen minutes on common misconceptions, and finish with takeaways and homework. Total: one hundred five minutes. The two checkpoints are on paper, so keep a notebook handy.

[DO] Walk the objectives, then the agenda; hold on “Break (10)”.

[TRANSITION] First, the mapping: what does PyTorch replace from Week 4?

**[0:04:00–0:06:00] Slide 4 — From NumPy to PyTorch: the mapping**

[ON SCREEN] Five-row mapping table; bottom rule “PyTorch removes the bookkeeping; you keep the design decisions.”

[SAY] Go row by row. A NumPy array becomes a `torch.Tensor`. Your hand-derived gradient becomes `loss.backward()`, which fills each tensor’s `.grad`. Separate weight and bias arrays become an `nn.Linear` layer that registers both as parameters. Hand-written layer math becomes an `nn.Module` with a `forward` method. A Python loop over samples becomes a `Dataset` and `DataLoader`. The big conceptual shift is autograd: instead of writing the derivative formula, you describe the forward computation and PyTorch records it. The second shift is the module: layers become attributes that know their own parameters. Ask yourself: which line of Week 4 code do you most want to stop writing? Usually it is the backward pass. That is exactly what autograd removes.

[DO] Point to each row; circle “`.grad`”; cut to Demo 1.

[TRANSITION] Let’s start with the object everything else is built on: the tensor.

**[0:06:00–0:08:30] Slide 5 — Creating tensors**

[ON SCREEN] Creation code block; note “Demo 1, cells 1–3”.

[SAY] A tensor is an n-dimensional array with three attributes: shape, dtype, and device. `torch.tensor` copies Python data into one. The factory functions build common patterns directly: zeros, ones, `arange` for a range with a step, and `linspace` for evenly spaced values. Let’s run Demo 1 cells one through three.

[DO] Run Demo 1 cells 1–3. Point at `torch.tensor([[1,2],[3,4]])`: shape `(2, 2)`, dtype `torch.int64`, because the literals are integers. Point at the printed output of zeros, ones, arange, linspace.

[SAY] Notice two details. First, `zeros` and `ones` default to `torch.float32`, while an integer literal tensor is `torch.int64`. Second, `torch.manual_seed(42)` makes `torch.rand` reproducible: run it and you get the same two-by-two matrix every time. The seed only affects later random calls; any random call in between advances the generator, so reseed right before the call you want to pin down. If you compare on another machine, the exact random values with the same seed and version will match; we will not rely on them for any graded number.

[PAUSE 30 s] Students predict the shape and dtype of `torch.linspace(0, 1, 5)` and `torch.arange(0, 10, 2)`.

[REVEAL] `linspace`: five float32 values `0, 0.25, 0.5, 0.75, 1`; `arange`: five int64 values `0, 2, 4, 6, 8`.

[DO] Point to the dtypes and shapes in the output.

[TRANSITION] Shape, dtype, and device explain almost every error you will hit, so let’s inspect them directly.

**[0:08:30–0:10:30] Slide 6 — Shape, dtype, device**

[ON SCREEN] Attribute code; casting and truncation bullets; “Demo 1, cell 4”.

[SAY] Here is a two-by-three tensor of decimals. Its shape is `(2, 3)`; `numel()` is six, the product of the dimensions; its dtype is `torch.float32`; its device is the CPU. Integer literals give `torch.int64`; decimal literals give `torch.float32`. Casting returns a new tensor, so `ints.float()` does not modify `ints`. Watch this truncation trap: converting `[1.7, 2.3, -1.7]` to a long tensor gives `[1, 2, -1]`. It truncates toward zero; it does not round. There is one more trap you will meet in Exercise 1: integer tensors reject `mean()`. `torch.arange(12).mean()` raises an error because the input is long. Cast to float first, `torch.arange(12.0).mean()`, and you get 5.5.

[DO] Run Demo 1 cell 4; point to `shape`, `numel`, `dtype`, and the truncation result.

[TRANSITION] Those tensors can also live on a GPU. What changes?

**[0:10:30–0:13:30] Slide 7 — CPU vs GPU**

[ON SCREEN] Device code; three rules; “Demo 1, cell 5”.

[SAY] By default tensors are on the CPU. If CUDA is available, `.to(device)` returns a tensor on the GPU; `.cpu()` brings it back. Two rules matter. First, the model and its inputs must be on the same device. If you move one and not the other, PyTorch raises a device mismatch error. Second, `.to(device)` is not in-place. Write `x = x.to(device)`, or `model = model.to(device)`, so you actually keep the moved object. On a machine without a GPU, `device` is `cpu` and the same code runs unchanged. Why use a GPU? Matrix operations run in parallel across thousands of cores. For our small MLP in Session 2, a GPU shortens the reference run from about twenty-one seconds on CPU to about fourteen seconds. For the CNNs and detectors later in the course, the difference is much larger. This code is the same either way.

[DO] Run Demo 1 cell 5. On this recording machine it prints `x.to(device) is on: cuda`; say that a CPU machine prints `cpu`.

[PAUSE 45 s] Students write the two rules and predict what `x.to(device) is x` would show on a CPU versus a GPU.

[REVEAL] On a GPU it is a new tensor (False); on a CPU `.to("cpu")` may return the same object (True). Always reassign for clarity.

[TRANSITION] Now that tensors have a home, let’s select data from them.

**[0:13:30–0:18:00] Slide 8 — Indexing and slicing**

[ON SCREEN] Six indexing examples; slicing rules note.

[SAY] Indexing follows NumPy. An integer selects one position and removes that dimension; a slice selects a range and keeps the dimension; a colon keeps everything; a boolean mask keeps the positions where the condition is true. Let’s run cell six and check each result.

[DO] Run Demo 1 cell 6. Point at `m[0]`, `m[1, 2]`, `m[:, 1]`, `m[1:3, 2:4]`, `m[m > 6]`, `m[-1]`.

[SAY] A few things to notice. `m[1, 2]` returns a zero-dimensional tensor; `.item()` converts it to the Python integer 6, which is what you want when printing or doing plain Python arithmetic. `m[:, 1]` returns the second column with shape `(3,)`, not `(3, 1)`, because the integer index selects that column and removes the dimension. `m[1:3, 2:4]` keeps two rows and two columns, giving a two-by-two block. Boolean masking `m[m > 6]` returns a one-dimensional tensor of the five values above six. Finally, `m[0, 0] = 99` changes `m` in place; if you clone first, the original is untouched. A basic slice such as `m[0]` shares storage with `m`; `clone()` copies. Remember that when you plan to edit a row.

[PAUSE 45 s] Students predict the shapes of `m[0]` and `m[:, 1]` and the values of `m[m > 6]`.

[REVEAL] `m[0]` shape `(4,)`; `m[:, 1]` shape `(3,)`; `m[m > 6]` is `[7, 8, 9, 10, 11]`.

[TRANSITION] Selecting is one way to change a tensor’s shape; reshaping and transposing change the arrangement.

**[0:18:00–0:20:30] Slide 9 — Reshaping and transposing**

[ON SCREEN] Reshape/view/transpose code; contiguity bullets.

[SAY] `reshape` changes the shape while keeping the same total number of elements, reading values in row-major order. `view` does the same, but only when the memory layout allows it; it is cheaper because it does not copy. Watch what happens after a transpose. For a three-by-four matrix `m`, `m.T` has shape `(4, 3)` and is non-contiguous, because the transpose changes the logical mapping to memory without moving data. Now `m.T.view(12)` fails: view cannot reinterpret that layout. `m.T.reshape(12)` works because reshape checks the layout and copies when needed. The result is `[0, 4, 8, 1, 5, 9, 2, 6, 10, 3, 7, 11]`: the transposed matrix read row by row. You can also write `m.T.contiguous().view(12)` to make the copy explicit. Rule of thumb: use `reshape` when you are unsure, and `view` only on tensors you know are contiguous.

[DO] Run Demo 1 cell 7; point at the caught `RuntimeError` message and the two successful flattenings.

[PAUSE 45 s] Students predict the 12 values of `m.T.reshape(12)` before revealing them.

[SAY] Also note the two helpers we will use with images: `unsqueeze(0)` adds a batch axis, turning one `(1, 28, 28)` image into `(1, 1, 28, 28)`, and `image.flatten()` turns one image into 784 values. We will revisit that flattening at the end of Session 2, because it is exactly what a convolutional network fixes.

[REVEAL] `[0, 4, 8, 1, 5, 9, 2, 6, 10, 3, 7, 11]`; `unsqueeze(0)` shape `(1, 1, 28, 28)`; `flatten()` shape `(784,)`.

[TRANSITION] Reshaping changes a tensor’s shape; broadcasting lets two different shapes combine.

**[0:20:30–0:23:30] Slide 10 — Broadcasting**

[ON SCREEN] Broadcasting code examples; right-alignment rule; “Demo 1, cell 8”.

[SAY] Broadcasting combines tensors of different shapes without copying data. Align the shapes from the right. Two dimensions are compatible if they are equal or if one of them is one; the output takes the larger size. Let’s work three examples. A `(3, 1)` column plus a `(1, 4)` row gives `(3, 4)`: the row is added to every row of the column. A `(2, 3)` batch of features plus a `(3,)` bias gives `(2, 3)`: the bias is reused for each row. And `(4, 1, 3)` plus `(2, 3)` aligns as `(4, 1, 3)` and `(1, 2, 3)`, giving `(4, 2, 3)`. Now the failure case: `(2, 3)` plus `(2, 4)`. The last dimensions are three and four; neither is one, so they are not broadcastable and PyTorch raises a `RuntimeError`. That error message names the two conflicting sizes, which is usually enough to find the bug.

[DO] Run Demo 1 cell 8; point at the printed shapes and the caught error.

[PAUSE 60 s] Students compute the result shape of `(4, 1, 3) + (2, 3)` and `(5, 1) + (3, 5)` on paper.

[REVEAL] `(4, 2, 3)` and `(5, 5)` respectively; `(2, 3) + (2, 4)` raises.

[SAY] Broadcasting is not just a convenience. `nn.Linear` computes `x @ W.T + b`, adding a bias vector to every row of a batch in one operation, and normalization subtracts a per-column mean using the same rule. When you write `(features - col_mean) / col_std`, you are relying on broadcasting.

[TRANSITION] Combining a bias is one small case of tensor math; let’s look at the full set of operations.

**[0:23:30–0:26:00] Slide 11 — Math operations and reductions**

[ON SCREEN] Elementwise, dot, matmul, reductions, softmax; “Demo 1, cell 9”.

[SAY] Elementwise operators work as in NumPy: `a + b`, `a * b`, `a ** 2`. `torch.dot` computes a one-dimensional dot product; here `1×4 + 2×5 + 3×6 = 32`. For matrices, `@` performs matrix multiplication: a `(2, 3)` times a `(3, 4)` gives `(2, 4)`. Let’s check the entries. Row one of A is `[0, 1, 2]`; multiplying by the columns of B gives `[20, 23, 26, 29]`. Row two is `[3, 4, 5]`; it gives `[56, 68, 80, 92]`. Reductions take a `dim` argument. `A.sum(dim=0)` collapses the rows, leaving one value per column: `[3, 5, 7]`. `A.sum(dim=1)` collapses the columns, leaving one value per row: `[3, 12]`. Getting `dim` backwards is a common bug in evaluation code, so check the shape of the result.

[DO] Run Demo 1 cell 9; point at `A @ B` and the two sums.

[SAY] Finally, `torch.softmax(logits, dim=1)` turns each row of scores into probabilities that sum to one. For the example logits it gives `[0.6590, 0.2424, 0.0986]` in the first row and `[0.0420, 0.8438, 0.1142]` in the second. Remember: softmax is for inference confidence. Do not put it in `forward` before `CrossEntropyLoss`; Session 2 explains why.

[PAUSE 60 s] Students compute `A.sum(dim=0)` and `A.sum(dim=1)` for `A` from the slide before revealing.

[REVEAL] `dim=0` → one value per column `[3, 5, 7]`; `dim=1` → one value per row `[3, 12]`.

[TRANSITION] If you already have NumPy arrays, you do not have to start from scratch.

**[0:26:00–0:28:00] Slide 12 — The NumPy bridge**

[ON SCREEN] `from_numpy` shared-memory demo and conversion bullets; “Demo 1, cell 10”.

[SAY] `torch.from_numpy` wraps a NumPy array without copying, so on the CPU both names share memory. Change the tensor and the NumPy array changes too. Going back uses `.numpy()`. If you need independence, call `.clone()` before editing. Two safety rules: a CUDA tensor must be moved with `.cpu()` before `.numpy()`, and a tensor that tracks gradients must be detached first. The safe pattern is `t.detach().cpu().numpy()`. This bridge lets you reuse NumPy preprocessing, plotting, or analysis code on tensor data without rewriting it.

[DO] Run Demo 1 cell 10; modify `t[0]`, show the NumPy array changed; show clone is independent.

[REVEAL] Shared memory; clone independent; `to(device).cpu().numpy()` returns the values.

[PAUSE 30 s] Students write the safe conversion from a gradient-tracked CUDA tensor to NumPy.

[TRANSITION] You now have the tensor toolkit. Let’s test it on paper.

**[0:28:00–0:32:00] Slide 13 — Checkpoint 1 — tensors in practice**

[ON SCREEN] Three problems: shape/dtype, broadcasting, transpose/reshape; “Try each item on paper first.”

[SAY] Three problems, paper only. Problem one: given `m = torch.arange(12).reshape(3, 4)`, give its shape and number of elements; give `m[:, 1]`; give `m[1, 2].item()`; give its dtype; and say what happens if you call `m.mean()`. Problem two: `a` has shape `(2, 1, 3)` and `b` has shape `(1, 4, 1)`. Give the shape of `a + b` and the number of elements; then say what happens with shapes `(2, 3)` and `(2, 4)` and why. Problem three: for `x = torch.arange(6).reshape(2, 3)`, give the shape of `x.T`, explain why `x.T.view(6)` fails, and give two ways to flatten it. You have about three minutes.

[PAUSE 3:00] Students work on paper; timer card “Checkpoint 1 — 3:00”; presenter silent. Do not reveal answers on this slide.

[DO] Advance after the timer; reveal nothing here.

[TRANSITION] Time’s up. Let’s work each answer.

**[0:32:00–0:36:00] Slide 14 — Checkpoint 1 — answers**

[ON SCREEN] Worked answers for parts 1–3.

[SAY] Problem one. Part a: shape `(3, 4)`, twelve elements. Part b: `[1, 5, 9]`, the second column. Part c: `6`. Part d: dtype `torch.int64`; `mean()` raises a `RuntimeError` because an integer tensor is not floating point. Cast first: `m.float().mean()` gives `5.5`, since zero through eleven average to 5.5. Problem two. Align from the right: two against one, one against four, three against one; each pair takes the non-one size, so `(2, 4, 3)`, which has twenty-four elements. For `(2, 3)` plus `(2, 4)`, the last dimensions are three and four; neither is one, so broadcasting fails with a `RuntimeError`. Problem three. `x.T` has shape `(3, 2)`. It is non-contiguous, so `view(6)` cannot reinterpret the strides. Use `reshape(6)` or `contiguous().view(6)`; both give `[0, 3, 1, 4, 2, 5]`. Why that order? The transposed matrix is `[[0, 3], [1, 4], [2, 5]]`; read row by row.

[REVEAL] Answers appear; point to each part. Optionally run Demo 1 cell 7 to confirm the values.

[DO] Point to (1a)–(1d), then (2), then (3); annotate the dtype trap.

[TRANSITION] With tensors under control, we turn to the engine that replaces Week 4’s manual gradients.

**[0:36:00–0:38:30] Slide 15 — Autograd: the engine behind learning**

[ON SCREEN] `y = x**2 + 5x` code; computational graph bullets.

[SAY] For a tensor with `requires_grad=True`, PyTorch records every operation applied to it as a node in a computational graph. Each operation stores how to compute its local derivative. When you call `.backward()` on a scalar output, autograd walks the graph backwards, applies the chain rule, and stores the result in the leaf tensor’s `.grad`. Let’s do the arithmetic first. For `y = x² + 5x` at `x = 2`, `y = 4 + 10 = 14`. The derivative is `2x + 5`, which is nine at `x = 2`. Now run the code.

[DO] Run Demo 1 cell 11; point at `y = 14.0` and `x.grad = 9.0`.

[SAY] Autograd agrees without you writing `2x + 5`. This replaces the manual backward pass from Week 4. The graph is built dynamically during the forward pass, which is why ordinary Python control flow works naturally. If you call `.backward()` on a tensor that is not a scalar, PyTorch asks for a gradient argument; our losses are always scalars, so `loss.backward()` is enough.

[PAUSE 30 s] Students write the derivative of `y = x² + 5x` and evaluate it at 2 before seeing the output.

[REVEAL] `y = 14`, `dy/dx = 9`.

[DO] Draw `x -> x², 5x -> sum -> y` on the whiteboard.

[TRANSITION] Let’s stretch that idea to a chain rule, a vector, and a learning problem.

**[0:38:30–0:41:30] Slide 16 — Autograd worked example**

[ON SCREEN] Chain rule `f = (3x + 1)²`; vector `z = sum(v²)`; linear-regression arithmetic.

[SAY] Three examples. First, the chain rule: `f = (3x + 1)²`. The outer derivative is `2(3x + 1)`; the inner derivative is three; multiply them: `6(3x + 1)`. At `x = 2`, `f = 7² = 49` and the derivative is `6 × 7 = 42`. Second, a vector input: `v = [1, 2, 3]`, `z = sum(v²) = 1 + 4 + 9 = 14`; the gradient has the same shape as `v` and each component is `2vᵢ`, so `[2, 4, 6]`. Third, linear regression, which is small enough to check every number. Let `x = [1, 2, 3]` and `y = [3, 4, 5]`. Start with `w = 1` and `b = 0`. Predictions are `[1, 2, 3]`; errors are `[-2, -2, -2]`; the mean squared error is `(4 + 4 + 4) / 3 = 4.0`. Now the gradients. `dL/dw` is the mean of `2 × error × x`, which is `2/3 × (-2×1 - 2×2 - 2×3) = 2/3 × (-12) = -8.0`. `dL/db` is the mean of `2 × error`, which is `2/3 × (-6) = -4.0`. One gradient-descent step with learning rate 0.1 gives `w = 1.0 - 0.1 × (-8) = 1.8` and `b = 0.0 - 0.1 × (-4) = 0.4`. The new predictions are `[2.2, 4.0, 5.8]`; errors `[-0.8, 0, 0.8]`; the new loss is `(0.64 + 0 + 0.64) / 3 = 0.4267`, down from 4.0.

[DO] Run Demo 1 cells 12 and 14; point at the printed loss, gradients, and new values. Write the gradient arithmetic on the whiteboard.

[PAUSE 60 s] Students recompute `dL/dw = -8.0` and the new `w = 1.8` from the formulas.

[REVEAL] Worked arithmetic appears in the output: loss `4.0`, grads `-8.0` and `-4.0`, new loss `0.4267`.

[TRANSITION] One detail in that code is easy to miss: gradients accumulate.

**[0:41:30–0:45:00] Slide 17 — Gradient accumulation, `no_grad`, and `detach`**

[ON SCREEN] Accumulation code; `no_grad` and `detach` code; bullets.

[SAY] Gradients accumulate into `.grad` until you clear them. Run backward once on `x²` at `x = 2`: the gradient is four. Recompute `x²` and run backward again without zeroing: the gradient is eight, because four plus four. Call `x.grad.zero_()` and run once more: back to four. Each fresh `x²` creates a new graph; calling backward twice on one graph without `retain_graph=True` raises `RuntimeError` in PyTorch 2.13. That is why every training iteration calls `optimizer.zero_grad()` before `loss.backward()`. Forgetting it is one of the most common training bugs, and it is hard to see because the loss may still decrease for a while. Next, `with torch.no_grad():` disables recording. Operations inside return tensors with `requires_grad` false. Use it for evaluation and inference: no graph means less memory and faster computation. Finally, `.detach()` returns a tensor that shares data with the original but is cut off from the graph; use it when logging or plotting a value without dragging the graph along. Break next, then we package these pieces into modules.

[DO] Run Demo 1 cells 13–14; point at 4.0 → 8.0 → 4.0 and the `no_grad`/`detach` flags.

[PAUSE 60 s] Students predict the second gradient before it is shown, then write the safe rule for cutting a tensor from the graph.

[REVEAL] `4.0 → 8.0 → 4.0`; `no_grad` result has `requires_grad=False`; detached tensor is disconnected.

[TRANSITION] Break time. When we return, we turn these operations into a network class.

---

[BREAK — 10 minutes]

[ON SCREEN — during the break] “Break — we return at 0:55” card, 10:00 countdown, two prompts: “1. Why does `backward()` twice after a fresh forward double the gradient? 2. What is the difference between `eval()` and `no_grad()`?” Week 5 takeaway at the bottom; low music.

[DO] Stop lecture capture and keep the break card running; resume recording at 0:55.

[RE-ENTRY] “Welcome back. We have tensors and gradients; now let’s package layers into a network.”

[TRANSITION] Continue at Slide 18 at 0:55.

---

**[0:55:00–0:59:00] Slide 18 — `nn.Module`: layers as attributes**

[ON SCREEN] `TinyNet` class code; five bullets including 19 parameters.

[SAY] A network is a class that inherits from `nn.Module`. Call `super().__init__()` first. In `__init__`, create layers and assign them to attributes. Assigning an `nn.Linear` to `self` registers its weight and bias automatically, which is how `parameters()`, `state_dict()`, and the optimizer find them. `forward` defines how an input moves through the layers. Call `model(x)`, not `model.forward(x)`: the call goes through `nn.Module.__call__`, which runs registered hooks. Tools and debugging helpers rely on those hooks; Exercise 2 uses a forward hook to trace shapes. Let’s count TinyNet. `fc1` is `Linear(4, 3)`: twelve weights and three biases, fifteen parameters. `fc2` is `Linear(3, 1)`: three weights and one bias, four parameters. Total: nineteen.

[DO] Run Demo 1 cell 15; point at the printed layers and parameter breakdown.

[PAUSE 45 s] Students count TinyNet’s parameters before the output is shown.

[REVEAL] 15 + 4 = 19 parameters.

[TRANSITION] The linear layer is the workhorse; let’s see its formula and how to count its parameters for the real model.

**[0:59:00–1:02:00] Slide 19 — `nn.Linear` and parameter counting**

[ON SCREEN] Linear formula; MNISTMLP parameter table totaling 109,386; FP32 bytes 437,544.

[SAY] `nn.Linear(in_features, out_features)` computes `y = x @ W.T + b`. The weight has shape `(out_features, in_features)` — output first — and the bias has shape `(out_features,)`. With a bias, the parameter count is `in_features × out_features + out_features`. Let’s do the MNIST model. `fc1` is `Linear(784, 128)`: `784 × 128 = 100,352`, plus 128 biases, gives 100,480. `fc2` is `Linear(128, 64)`: `128 × 64 = 8,192`, plus 64, gives 8,256. `fc3` is `Linear(64, 10)`: `64 × 10 = 640`, plus 10, gives 650. Add them: 100,480 + 8,256 + 650 = 109,386 parameters. In FP32 each parameter uses four bytes, so the raw weights are 109,386 × 4 = 437,544 bytes, about 0.438 decimal megabytes. We will not optimize this model, but that number matters later when models must fit on a small board.

[DO] Run Demo 1 cells 15–16 if useful; point at the weight shape `(3, 4)` for `Linear(4, 3)`. Work the three rows on the whiteboard.

[PAUSE 60 s] Students compute `Linear(784, 128)` and `Linear(128, 64)` parameter counts before the table is discussed.

[REVEAL] `784×128 + 128 = 100,480`; `128×64 + 64 = 8,256`; total `109,386`.

[TRANSITION] Stack the layers in order and trace a batch through them.

**[1:02:00–1:06:30] Slide 20 — Composing a network and tracing shapes**

[ON SCREEN] Sequential code; shape trace; logits note; state_dict key note; “Demo 1, cells 17–18”.

[SAY] `nn.Sequential` chains layers when the forward pass is a straight line. Here it flattens each image, applies two linear-plus-ReLU blocks, and finishes with ten outputs. `nn.Flatten()` keeps the batch dimension and flattens everything else: a batch of eight images of shape `(8, 1, 28, 28)` becomes `(8, 784)`. Trace the shapes: `(8, 784)` → `(8, 128)` → ReLU keeps `(8, 128)` → `(8, 64)` → ReLU keeps `(8, 64)` → `(8, 10)`. The output is ten logits per image, not probabilities. `CrossEntropyLoss` expects logits. `Sequential` names layers by index, so its state-dict keys look like `"1.weight"` and `"3.weight"`; a custom class keeps attribute names like `"fc1.weight"`. Both hold the same parameters; Exercise 2 copies weights between them to show outputs match.

[DO] Run Demo 1 cells 17–18; point at the printed Sequential, the shape trace, and the MNISTMLP forward output.

[PAUSE 45 s] Students write the output shape of `MNISTMLP` for a batch of 16 images.

[REVEAL] `(16, 10)` logits.

[TRANSITION] How do we inspect everything a model holds?

**[1:06:30–1:12:00] Slide 21 — Inspecting a model**

[ON SCREEN] Four inspection calls; MNISTMLP 109,386 and 437,544 bytes; eval vs no_grad bullets.

[SAY] Four calls cover most inspection needs. `model.parameters()` iterates over all parameter tensors. `named_parameters()` pairs each with its name. `state_dict()` returns an ordered dictionary of parameters and buffers — that is what we save and load in Session 2. `train()` and `eval()` switch between training and inference behavior. Let’s be precise about the last one. `eval()` toggles layers such as dropout and batch normalization; it does not disable gradients. `torch.no_grad()` disables graph recording; it does not change layer behavior. Evaluation uses both. Our `MNISTMLP` has no dropout or batch normalization, so its predictions do not change with `eval()`, but building the habit now prevents silent bugs when those layers appear in Week 6. `MNISTMLP` has 109,386 parameters and raw FP32 weights of 437,544 bytes. The state dict is what the checkpoint in Session 2 stores; the model class and the checkpoint load into it.

[DO] Run Demo 1 cells 17–18 outputs or point back; show `MNISTMLP` `named_parameters()` from cell 18. Ask students to predict `model.training` before and after each call.

[PAUSE 45 s] Students write the difference between `eval()` and `no_grad()` in one sentence.

[REVEAL] `eval()` changes layer behavior; `no_grad()` changes graph recording; evaluate with both.

[TRANSITION] Let’s test autograd and modules on paper.

**[1:12:00–1:16:00] Slide 22 — Checkpoint 2 — autograd and modules**

[ON SCREEN] Three problems: autograd accumulation at x = 3; parameter count for Linear(10,5)→ReLU→Linear(5,2); softmax and CrossEntropyLoss.

[SAY] Three problems, paper only. Problem one: `x = torch.tensor(3.0, requires_grad=True)` and `y = x**2 + 2x`. What is `y`? What is `x.grad` after one backward? After recomputing `y`, a second backward without zeroing? After `x.grad.zero_()` and a fresh backward? Each backward uses a fresh forward pass (or `retain_graph=True`); calling backward twice on one graph without it raises `RuntimeError`. Problem two: a network is `Linear(10, 5)`, ReLU, `Linear(5, 2)`. How many parameters? What is the output shape for a batch of four samples with ten features? Problem three: why is there no softmax before `nn.CrossEntropyLoss`, and when do you add one? You have about three minutes.

[PAUSE 3:00] Students work on paper; timer card “Checkpoint 2 — 3:00”; presenter silent.

[DO] Advance after the timer; reveal nothing here.

[TRANSITION] Let’s check the answers.

**[1:16:00–1:20:00] Slide 23 — Checkpoint 2 — answers**

[ON SCREEN] Worked answers for all three problems.

[SAY] Problem one. `y = 3² + 2 × 3 = 9 + 6 = 15`. The derivative is `2x + 2`, which is eight at `x = 3`. A second backward after recomputing `y` (or with `retain_graph=True`) adds another eight, because gradients accumulate, so `x.grad = 16.0`; calling backward twice on one graph without `retain_graph=True` raises `RuntimeError`. Zeroing clears the sum; one more fresh backward gives `8.0`. Problem two. First layer: `10 × 5 + 5 = 55`. Second layer: `5 × 2 + 2 = 12`. Total: 67 parameters. The ReLU has none. A batch of four ten-feature samples gives `(4, 10)` → `(4, 5)` → `(4, 5)` → `(4, 2)`. Problem three. `CrossEntropyLoss` expects raw logits and combines log-softmax with negative log-likelihood in a numerically stable way. If you apply softmax first, the loss treats probabilities as logits, normalizes again, and weakens the gradients. Add `torch.softmax(logits, dim=1)` only at inference, when you want confidence or probabilities. We will use exactly that in Session 2’s single-image inference.

[REVEAL] Worked answers appear.

[DO] Point to the accumulation result 16, the 67 parameters, and the logits explanation.

[TRANSITION] These answers address the errors students make most often, so let’s name six myths directly.

**[1:20:00–1:26:30] Slide 24 — Common misconceptions (1 of 2)**

[ON SCREEN] Three myth/reality rows: tensors vs NumPy; `.to(device)`; `view` vs `reshape`.

[SAY] Three myths. First, “tensors are just NumPy arrays.” The API is similar, but tensors add device placement, GPU execution, autograd, and batched operations. NumPy arrays can move neither to a GPU nor track gradients. The bridge is useful, but the objects are not interchangeable. Second, “`.to(device)` moves the tensor in place, and PyTorch moves the model and data for you.” `.to()` returns a tensor on the target device; reassign it. And you must move both the model and each batch to the same device yourself. A mismatch raises a device error. Third, “`view` and `reshape` are always interchangeable.” `view` requires a compatible memory layout; after a transpose the tensor is non-contiguous, so use `reshape` or `.contiguous().view(...)`. That is exactly the error we caught in Demo 1 cell 7.

[PAUSE 60 s] Cover the reality column; pairs restate one myth in their own words; then reveal.

[REVEAL] Reality column appears; point to the `m.T.view(12)` error and 109,386.

[DO] Point to each row; circle “returns a tensor” and “non-contiguous”.

[TRANSITION] Three more myths about training and modules.

**[1:26:30–1:33:00] Slide 25 — Common misconceptions (2 of 2)**

[ON SCREEN] Three myth/reality rows: `.backward()` resets gradients; softmax in forward; `eval()` vs `no_grad()`.

[SAY] Fourth, “calling `.backward()` resets gradients.” No: gradients accumulate into `.grad`. That is why the training loop clears them with `zero_grad()` before each backward pass. Our accumulation demo, with a fresh forward each time, went four, then eight, then four after zeroing. Fifth, “put softmax in `forward` for classification.” With `CrossEntropyLoss`, the model should return logits. Softmax belongs at inference or in a separate probability step; applying it before the loss normalizes twice and weakens gradients. Sixth, “`model.eval()` turns off gradients, and `torch.no_grad()` turns off dropout.” These are different switches. `eval()` changes layer behavior such as dropout and batch normalization; `no_grad()` disables graph construction. Evaluation needs both, and neither alone is enough. Quick check: if a model with dropout gives noisy predictions during evaluation, which switch did you forget? `model.eval()`. If evaluation runs out of memory on a large model, which switch did you forget? `torch.no_grad()`.

[PAUSE 60 s] Students answer the two quick-check questions with a neighbour; then reveal.

[REVEAL] Dropout noise → forgot `eval()`; memory → forgot `no_grad()`.

[DO] Reveal the reality column; underline “accumulate” and “logits”.

[TRANSITION] Let’s collect the rules of thumb.

**[1:33:00–1:38:00] Slide 26 — Key takeaways**

[ON SCREEN] Six takeaway bullets and the Week 5 takeaway box.

[SAY] Six rules to carry into Session 2. A tensor is shape, dtype, and device; almost every error is a mismatch in one of the three. Reshape keeps the element count; view needs contiguous storage; a transpose is non-contiguous. Broadcasting aligns from the right; dimensions must be equal or one. Autograd records operations and accumulates into `.grad`; call `zero_grad()` each step and use `no_grad()` for evaluation. An `nn.Module` declares layers in `__init__` and computation in `forward`, and you call `model(x)`. For parameters, `Linear(a, b)` contributes `a × b + b`; `MNISTMLP` has 109,386. Now our takeaway, twice. “A PyTorch training run is five steps repeated honestly — zero gradients, forward, loss, backward, step — then evaluate on data the model never saw.” Again: “A PyTorch training run is five steps repeated honestly — zero gradients, forward, loss, backward, step — then evaluate on data the model never saw.”

[DO] Walk the six bullets; read the takeaway twice; hold on presenter camera.

[TRANSITION] Here is what to do before Session 2.

**[1:38:00–1:45:00] Slide 27 — Homework & next session**

[ON SCREEN] Exercise 1; run Demo 1; reading; Session 2 preview with 97.07% (9,707/10,000).

[SAY] Before Session 2, do three things. First, Exercise 1, about twenty-five to thirty minutes: tensor operations and autograd, including implementing `broadcast_shape` by hand and checking the linear-regression gradients. No dataset is needed. Run the final check cell; it should print “All Exercise 1 checks passed.” Second, run Demo 1 top to bottom and make sure the final check cell prints “All demo checks passed.” If the device cell prints `cpu` on your laptop, that is expected; the same code works. Third, read the annotated references for the tensor and autograd tutorials and for `nn.Module`. Next time we load MNIST, train the 109,386-parameter `MNISTMLP` for three epochs, and evaluate on all 10,000 test images. The reference run reaches 97.07%, 9,707 out of 10,000. Bring one question about the five-step training loop. End of Session 1.

[DO] Show the exercise path and preview card: “Session 2 — Data, training loops, and honest evaluation.”

[TRANSITION] End of Session 1. In Session 2, the building blocks become a complete training run.
