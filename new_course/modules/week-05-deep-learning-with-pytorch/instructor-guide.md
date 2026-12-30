# Week 5 Instructor Guide — Deep Learning with PyTorch

**Course:** From Scratch to Edge AI
**Week:** 5 of 12
**Format:** 2 sessions × 105 minutes (planned for 90–120 min slots)
**Audience:** Students who completed Weeks 1–4 (Python, NumPy, classical ML, neural
networks from scratch)
**Hardware needed this week:** A laptop or Google Colab; CPU is sufficient, a CUDA
GPU is optional and runs Demo 2 faster. No hardware board (LicheeRV Nano) is required.
**Primary demo files:** `demos/week05_demo_1_tensors_autograd.ipynb`,
`demos/week05_demo_2_mnist_training_loop.ipynb`, `demos/week05_support.py`
**Reference run:** `demos/artifacts/metrics.json`

---

## 1. At a glance

| Item | Detail |
|---|---|
| Central task | Move from NumPy to PyTorch: tensors, autograd, `nn.Module`, then train and evaluate an MNIST classifier |
| Demo model | `MNISTMLP`: Flatten → Linear(784, 128) → ReLU → Linear(128, 64) → ReLU → Linear(64, 10); **109,386** parameters |
| Dataset | MNIST: 60,000 train / 10,000 test, 28×28 grayscale, 10 classes; `ToTensor()` + `Normalize((0.1307,), (0.3081,))` |
| Verified stack | Python 3.12.3, PyTorch 2.13.0+cu130, torchvision 0.28.0+cu130, NumPy 1.26.4, Matplotlib 3.10.9 |
| Training recipe | Seed 42, batch 64, Adam lr = 0.001, `CrossEntropyLoss`, 3 epochs, 938 train / 157 test batches |
| Reference accuracy (full 10k test set) | **97.07%** (9,707/10,000), 293 errors, test loss 0.0933 |
| CPU cross-check | **97.08%** (9,708/10,000) with the same recipe; 0.01 pp difference from floating-point ordering |
| Epoch history (train) | loss 0.2692 → 0.1112 → 0.0802; accuracy 92.06% → 96.62% → 97.56% |
| Confusion highlights | Per-class 94.66% (digit 8) to 99.12% (digit 1); largest confusions `8 → 3` (20), `9 → 4` (20), `9 → 7` (15) |
| Reference checkpoint | `demos/artifacts/mnist_mlp.pt`: 441,005 bytes (0.441 MB); raw FP32 weights 437,544 bytes |
| Single-image inference | Test index 0: true 7, predicted 7, confidence 99.99%; top-3 7 / 3 / 1 |
| Key tools | `torch.Tensor`, `autograd`, `nn.Module`, `nn.Linear`, `nn.Sequential`, `Dataset`, `DataLoader`, `transforms`, `CrossEntropyLoss`, `torch.optim.Adam`, `state_dict` |
| Assessment evidence | Demo notebooks, three exercises, 30-point quiz, 20-point assignment |
| Bridge | Week 6 replaces the flattened MLP with convolutions on CIFAR-10; the loops carry over |

### The one-sentence takeaway

> A PyTorch training run is five steps repeated honestly — zero gradients, forward,
> loss, backward, step — then evaluate on data the model never saw.

Repeat this sentence at the start and end of both sessions. Every loop, checkpoint,
and evaluation rule connects back to it.

---

## 2. Learning objectives and evidence

By the end of Week 5, students should be able to:

| # | Objective | Evidence in module | Instructor checks for |
|---|---|---|---|
| LO1 | Explain the NumPy-to-PyTorch mapping; create, inspect, cast, and move tensors with correct shape, dtype, and device | Lesson 1 §1–2, Demo 1 cells 1–5, Exercise 1 Task 1, Quiz A1 | Integer vs decimal dtype defaults; `.to(device)` is not in-place; model and inputs on the same device |
| LO2 | Index, slice, reshape, transpose, broadcast, and apply elementwise/reduction/matrix math | Lesson 1 §2–3, Demo 1 cells 6–9, Exercise 1 Tasks 2–4, Quiz A2/B1 | Right-aligned broadcast; `view` requires contiguity; integer mean needs cast |
| LO3 | Compute gradients with autograd; explain accumulation; use `backward`, `zero_grad`, `no_grad`, `detach` | Lesson 1 §5, Demo 1 cells 11–14, Exercise 1 Task 5, Quiz A3/B2/C1(c) | `x²+5x` grad 9; accumulation 4→8→4; why zero_grad is before backward |
| LO4 | Build networks with `nn.Module`/`nn.Linear`/`nn.Flatten`/`nn.Sequential`; count parameters; trace forward shapes | Lesson 1 §6, Demo 1 cells 15–18, Exercise 2, Quiz A4/C1(a–b) | 100,480 + 8,256 + 650 = 109,386; `Linear(a,b)` = a·b+b; logits shape (N,10) |
| LO5 | Load image data with datasets/transforms/`DataLoader`; explain batching, shuffling, normalization | Lesson 2 §2–3, Demo 2 cells 3–5, Exercise 3 Task 1, Quiz A7/B5 | 938/157 batches; last 32/16; seeded generator; normalization constants and parity |
| LO6 | Choose loss/optimizer and implement the five-step loop in order | Lesson 2 §4–5, Demo 2 cells 7–8, Exercise 3 Tasks 2–4, Quiz A5/A6/C2(a) | CE takes logits + int64 labels; zero_grad before backward before step; batch-size weighting |
| LO7 | Evaluate honestly with `eval()`/`no_grad()`, accuracy, confusion matrix, per-class; checkpoint save/load and single-image inference | Lesson 2 §5–8, Demo 2 cells 9–16, Exercise 3 Tasks 4–6, Quiz A8/A9/B3/B4/C2(b–d) | Both switches; test set touched once; matrix rows/columns; checkpoint `weights_only=True`; batch axis at inference |
| LO8 | Explain why flattening loses spatial structure and how it motivates CNNs | Lesson 2 §10, slide 24, Exercise 3 Task 7 Q6, Quiz A10, assignment report next step | 100,480/109,386 = 91.86% of params in `fc1`; shift changes input; local receptive fields and weight sharing |

A student who only runs the demo notebooks has not met the objectives. Ask them to
explain *why* each step exists and to predict shapes and outputs before running code.

---

## 3. Session 1 plan (105 minutes) — Tensors, autograd, and `nn.Module`

| Time | Slides | Section | Content | Instructor action | Materials |
|---|---|---|---|---|---|
| 0:00–0:06 | 1–4 | 1. Welcome, roadmap, objectives, mapping | Week 4 → Week 5 → Week 6; LO1–LO4; NumPy-to-PyTorch table | Read takeaway twice; state that PyTorch does not hide the loop | Slides 1–4 |
| 0:06–0:18 | 5–8 | 2. Tensors I | Creation, shape/dtype/device, CPU vs GPU, indexing/slicing | Run Demo 1 cells 1–6; ask for predictions before outputs | Slides 5–8; Demo 1 |
| 0:18–0:28 | 9–12 | 3. Tensors II | Reshape/view/transpose, broadcasting, math/reductions, NumPy bridge | Run Demo 1 cells 7–10; catch the `view` error live; whiteboard shape traces | Slides 9–12; Demo 1 |
| 0:28–0:36 | 13–14 | 4. Checkpoint 1 | Shape/dtype, broadcast, transpose/reshape | 3 min silent work; reveal answers; point out integer `mean()` trap | Slides 13–14; paper |
| 0:36–0:45 | 15–17 | 5. Autograd | Graph, `x²+5x`, chain rule, vector, linear-regression check, accumulation, `no_grad`/`detach` | Run Demo 1 cells 11–14; derive linear-regression gradients on the whiteboard | Slides 15–17; Demo 1; whiteboard |
| 0:45–0:55 | — | Break | — | Break card with two prompts | — |
| 0:55–1:12 | 18–21 | 6. `nn.Module` and first networks | Class anatomy, `nn.Linear` formula, parameter counting, `Sequential`, shape trace, inspection | Run Demo 1 cells 15–18; have students count TinyNet and MNISTMLP parameters | Slides 18–21; Demo 1 |
| 1:12–1:20 | 22–23 | 7. Checkpoint 2 | Autograd accumulation, `Linear(10,5)→Linear(5,2)` count, softmax/loss | 3 min silent work; reveal; correct accumulation misconception | Slides 22–23; paper |
| 1:20–1:33 | 24–25 | 8. Misconceptions | Six myth/reality pairs; discussion | Ask students to restate each myth first; connect to Demo 1 outputs | Slides 24–25 |
| 1:33–1:38 | 26 | 9. Summary | Six rules; takeaway | Recite takeaway twice; quick retrieval questions | Slide 26 |
| 1:38–1:45 | 27 | 10. Homework and preview | Exercise 1, run Demo 1, reading, Session 2 preview | Assign Exercise 1; preview 97.07% run | Slide 27 |

### Session 1 teaching notes

- **Start from what they know.** Week 4's manual backward pass is the motivation for
  autograd. Ask: "Which line of Week 4 code do you most want to stop writing?" The
  answer is the backward pass; autograd replaces it, but the training loop remains.
- **Device handling.** Demo 1 prints `cuda` on the reference machine and `cpu` on a
  laptop. Emphasise that the same code runs on both; `.to(device)` returns a tensor,
  so reassign it. Never claim a GPU is required for this week's small MLP.
- **Run Demo 1 live.** It has 19 executed code cells and takes about 3 s (including kernel startup). Cell map
  (execution counts `In [1]`…`In [19]`): 1 setup/seed; 2–3 creation; 4 attributes;
  5 device; 6 indexing; 7 reshape/transpose; 8 broadcasting; 9 math/reductions;
  10 NumPy bridge; 11 autograd scalar; 12 chain/vector; 13 accumulation and
  `no_grad`/`detach`; 14 linear regression; 15 TinyNet; 16 `nn.Linear` formula;
  17 `Sequential`/state dict/train-eval; 18 `MNISTMLP`; 19 checks.
- **Let the errors happen.** `m.T.view(12)` raises a `RuntimeError`; the notebook
  catches it and prints the first line. Point out that `reshape(12)` or
  `.contiguous().view(12)` fixes it. Similarly, `torch.arange(12).mean()` fails;
  `.float()` first.
- **Do the arithmetic on the whiteboard.** `y = x² + 5x` at 2 gives 14 and gradient 9;
  the linear-regression example gives loss 4.0, gradients −8 and −4, and after one
  step `w=1.8`, `b=0.4`, loss 0.4267. Have students verify with the notebook.
- **Gradient accumulation is the key training bug.** Show 4 → 8 → 4 with
  `zero_()`. Preview that Session 2's loop calls `optimizer.zero_grad()` before
  every backward.
- **Parameter counting connects to later weeks.** `MNISTMLP` has 109,386
  parameters and 437,544 bytes of raw FP32 weights. Do not turn this into an
  optimization lecture; simply note that size matters when models run on small
  hardware in Weeks 7–9.

---

## 4. Session 2 plan (105 minutes) — Data, training loops, and honest evaluation

| Time | Slides | Section | Content | Instructor action | Materials |
|---|---|---|---|---|---|
| 0:00–0:05 | 1–3 | 1. Welcome, roadmap, objectives | Session 1 → Session 2 → Week 6; LO5–LO8; pipeline | Read takeaway; state that the test set is the final exam | Slides 1–3 |
| 0:05–0:13 | 4–5 | 2. Pipeline, datasets, transforms | Dataset interface, MNIST, `ToTensor`, `Normalize`, pixel arithmetic | Run Demo 2 cells 2–3; work pixel 128 → 1.2050 | Slides 4–5; Demo 2 |
| 0:13–0:22 | 6–7 | 3. DataLoader and a batch | Batching, counts, seeded shuffle, batch shapes, sample grid | Run Demo 2 cells 4–5; ask students to compute batch counts | Slides 6–7; Demo 2 |
| 0:22–0:32 | 8–9 | 4. Loss and optimizer | `CrossEntropyLoss` worked softmax, MSE, SGD/Adam, `zero_grad`/`step` | Run Demo 2 cell 7; work logits example on the whiteboard | Slides 8–9; Demo 2; whiteboard |
| 0:32–0:45 | 10–12 | 5. Loops, metrics, honesty | Five-step loop, evaluation loop, accuracy, confusion matrix, held-out test | Run Demo 2 cells 8–9; walk 3×3 matrix; state three honesty rules | Slides 10–12; Demo 2 |
| 0:45–0:55 | — | Break | — | Break card with loop-order and eval/no_grad prompts | — |
| 0:55–1:10 | 13–17 | 6. MNIST end to end | Data, `MNISTMLP`, recipe, training history, test result, confusion matrix, error gallery | Run Demo 2 cells 6–13 (or show saved outputs); point at weak digits 8/9 | Slides 13–17; Demo 2 |
| 1:10–1:18 | 18–19 | 7. Checkpoint 3 | Loop order, 3-class confusion matrix | 3 min silent work; reveal; correct matrix arithmetic | Slides 18–19; paper |
| 1:18–1:30 | 20–21 | 8. Checkpoints and inference | `state_dict` + metadata, `weights_only`, reload verification, single-image steps | Run Demo 2 cells 14–16; point at 441,005 bytes and 0.0 diff | Slides 20–21; Demo 2 |
| 1:30–1:38 | 22–23 | 9. Misconceptions | Six evaluation/checkpoint myths | Pairs restate myths; connect to demo evidence | Slides 22–23 |
| 1:38–1:41 | 24 | 10. Bridge to Week 6 | Flattening loses spatial layout; 91.86% params in `fc1`; 19,267,712 params for 224×224 | Work the parameter arithmetic on the whiteboard | Slide 24; whiteboard |
| 1:41–1:43 | 25 | 11. Summary | Six rules; takeaway | Recite takeaway twice; quick retrieval | Slide 25 |
| 1:43–1:45 | 26 | 12. Homework and preview | Exercises 2–3, assignment, Week 6 preview | Assign exercises and 20-point assignment; mention "Tools used" | Slide 26 |

### Session 2 teaching notes

- **The demo must be run or clearly shown.** Demo 2 trains in about 14 s on the
  reference GPU or 21 s on the reference CPU (allow more on low-core laptops). If live time is tight, run cells 3–5, 8–9, 10–11, and
  14–16, and show the saved charts for the rest. Do not skip the printed confusion
  matrix and checkpoint comparison.
- **Be explicit about the device.** Reference run was executed on a CUDA GPU
  (NVIDIA GeForce RTX 5070 Ti Laptop GPU). A CPU run with the same seed reaches
  97.08% (9,708/10,000). The difference is floating-point ordering, not a
  different recipe. Students on CPU should expect 97.08%; do not mark it wrong.
- **Preprocessing parity.** The pixel 128 calculation (`→ 1.2050`) makes
  normalization concrete. If inference forgets `Normalize`, the input range is
  `[0, 1]` instead of `[−0.4242, 2.8215]`; accuracy drops. This is a recurring bug
  in the assignment; test it explicitly.
- **Loop order.** Write the five steps on the whiteboard and ask what breaks for each
  permutation: `zero_grad` between backward and step erases the update; `step` before
  backward has no current gradients; missing `zero_grad` accumulates gradients;
  clearing at the end of an iteration is not by itself a fault. The quiz and Exercise 3
  both test this.
- **DataLoader seeding.** Demo 2 gives both loaders private generators. Explain
  that creating a loader iterator can consume global randomness even when
  `shuffle=False`; a private generator makes the data order reproducible. This is
  subtle; a brief demonstration is enough.
- **Honest evaluation.** The recipe is fixed before seeing the test set (3 epochs,
  batch 64, Adam 0.001, seed 42). We touch the test set once after training. In
  the assignment, students who experiment must use a validation split from the
  training data; tuning on test is a validity threat.
- **Confusion matrix orientation.** Rows are true, columns predicted. Per-class
  accuracy divides the diagonal by the **row** total. Ask students to compute the
  3-class example (80%, classes 80/90/70) before showing the answer.
- **Checkpoint safety.** Save `state_dict` plus metadata, not the model object.
  Our checkpoints load with `weights_only=True`; this is why metadata uses plain
  types (strings, ints, floats, lists, dicts). A `TorchVersion` object would break
  `weights_only=True`; `week05_support.environment_info()` converts versions to
  strings.
- **The bridge arithmetic.** `100,480 / 109,386 = 91.86%` of parameters sit in
  `fc1` (100,352 weights plus 128 biases). For a 224×224 RGB input, flattening gives
  150,528 values, and `Linear(150,528, 128)` has `19,267,712` parameters = 77.07 MB
  in FP32. This is
  the motivation for convolutions; keep it to three minutes.

---

## 5. Core content and worked examples

### 5.1 Key definitions

- **Tensor:** n-dimensional array with shape, dtype, and device; supports batched math
  and autograd.
- **dtype:** data type; integer literals default to `torch.int64`, decimals to
  `torch.float32`.
- **Broadcasting:** combining shapes by aligning from the right; dimensions match if
  equal or one is `1`.
- **Contiguous:** memory layout where strides follow row-major order; required by
  `view`.
- **Autograd:** PyTorch's automatic differentiation engine; records operations on
  tensors with `requires_grad=True` and computes gradients on `.backward()`.
- **Gradient accumulation:** `.backward()` adds to `.grad`; clear with `zero_grad()`
  or `.grad.zero_()`.
- **`nn.Module`:** base class for networks; layers are registered as attributes;
  `forward` defines computation.
- **Logits:** raw class scores before softmax; `CrossEntropyLoss` expects logits.
- **Dataset / DataLoader:** per-sample access vs batched, shuffled iteration.
- **Epoch:** one full pass over the training set.
- **Confusion matrix:** counts by true and predicted class; rows true, columns
  predicted.
- **`state_dict`:** ordered mapping from parameter/buffer names to tensors.
- **Checkpoint:** a saved `state_dict` plus metadata needed to reconstruct and use
  the model.

### 5.2 Shapes and parameters

```text
Linear(in_features, out_features) with bias: parameters = in_features × out_features + out_features

MNISTMLP:
  flatten  (N, 1, 28, 28) -> (N, 784)          0 parameters
  fc1      Linear(784, 128)   784×128 + 128 = 100,480
  fc2      Linear(128, 64)    128×64  + 64  =   8,256
  fc3      Linear(64, 10)     64×10   + 10  =     650
  Total                                        = 109,386
  Raw FP32 weights: 109,386 × 4 = 437,544 bytes = 0.438 MB
```

`TinyNet` in Demo 1: `Linear(4,3)` = 12+3 = 15; `Linear(3,1)` = 3+1 = 4; total 19.
Exercise 2 `DigitNet`: `Linear(784,128)` = 100,480; `Linear(128,10)` = 1,290;
total 101,770; FP32 bytes `407,080` = 0.407 MB = 0.388 MiB.

### 5.3 Autograd worked examples

```text
y = x² + 5x at x = 2:  y = 4 + 10 = 14;  dy/dx = 2x + 5 = 9.0
f = (3x + 1)² at x = 2: f = 49;  df/dx = 6(3x + 1) = 42.0
v = [1, 2, 3], z = sum(v²): z = 14;  dz/dv = 2v = [2, 4, 6]
accumulation (fresh forward each time; or retain_graph=True):
  (x²).backward() -> 4.0; fresh (x²).backward() -> 8.0; grad.zero_(); fresh -> 4.0
x = 2, y = x² + 5x: first backward grad 9.0; recompute y, second without zero -> 18.0
  (calling backward twice on one graph without retain_graph=True raises RuntimeError)
```

Linear regression (`x = [1, 2, 3]`, `y = [3, 4, 5]`, `w = 1`, `b = 0`):

```text
pred  = [1, 2, 3];  error = pred − y = [−2, −2, −2]
L     = mean(error²) = (4 + 4 + 4)/3 = 4.0
dL/dw = mean(2·error·x) = 2/3·(−2−4−6) = −24/3 = −8.0
dL/db = mean(2·error)   = 2/3·(−6) = −4.0
step lr 0.1: w = 1.0 − 0.1(−8) = 1.8; b = 0.0 − 0.1(−4) = 0.4
new pred = [2.2, 4.0, 5.8]; errors [−0.8, 0, +0.8]; new loss = 1.28/3 = 0.4267
```

### 5.4 Cross-entropy worked example

Logits `[2.0, 1.0, 0.1]`:

```text
exp: [7.3891, 2.7183, 1.1052], sum 11.2125
softmax: [0.6590, 0.2424, 0.0986]
true class 0: −ln(0.6590) = 0.4170
true class 1: −ln(0.2424) = 1.4170
true class 2: −ln(0.0986) = 2.3170
```

### 5.5 Confusion-matrix examples

3-class (Session 2 slide 12 / quiz A8): `[[8,1,1],[0,9,1],[1,2,7]]`; diagonal 24 of
30 → **80.00%**; per-class 80%, 90%, 70%; weakest class 2; largest confusion
`2 → 1` (2 images).

4-class (quiz C2): `[[40,2,1,2],[1,38,3,3],[0,4,42,4],[2,1,5,52]]`; diagonal 172 of
200 → **86.00%**; per-class 88.89%, 84.44%, 84.00%, 86.67%; weakest class 2; largest
confusion `3 → 2` (5 images).

MNIST reference confusion matrix (rows = true, columns = predicted):

```text
[[ 962    0    0    1    5    2    1    5    1    3]
 [   0 1125    1    2    0    1    2    1    3    0]
 [   7    2  992   11    3    0    1   11    5    0]
 [   0    0    5  984    0    8    0    8    3    2]
 [   0    0    5    0  960    0    2    5    0   10]
 [   4    0    0    8    4  868    3    1    1    3]
 [   5    2    1    1   10    3  933    0    3    0]
 [   0    4    8    8    3    0    0 1002    0    3]
 [   3    0    4   20    7    7    1    6  922    4]
 [   2    4    0    7   20    2    0   15    0  959]]
```

Per-class: 98.16, 99.12, 96.12, 97.43, 97.76, 97.31, 97.39, 97.47, 94.66, 95.04 (%).
Most confused: `8 → 3` (20), `9 → 4` (20), `9 → 7` (15), `2 → 3` (11), `2 → 7` (11),
`4 → 9` (10).

### 5.6 Reference results and checkpoint

| Quantity | Value |
|---|---:|
| Parameters | 109,386 |
| Epoch 1 train loss / accuracy | 0.2692 / 92.06% |
| Epoch 2 train loss / accuracy | 0.1112 / 96.62% |
| Epoch 3 train loss / accuracy | 0.0802 / 97.56% |
| Test loss | 0.0933 |
| Test accuracy | 97.07% (9,707/10,000) |
| Errors | 293 |
| Checkpoint bytes | 441,005 |
| Raw FP32 weight bytes | 437,544 |
| Checkpoint overhead | 3,461 bytes |
| Reload max absolute logit difference | 0.0 |
| Single image index 0 | true 7, predicted 7, confidence 99.99%; top-3: 7 (99.99%), 3 (0.01%), 1 (0.00%) |
| CPU cross-check | 97.08% (9,708/10,000) |

### 5.7 Bridge arithmetic

```text
fc1 share = 100,480 / 109,386 = 0.9186 = 91.86%
224×224×3 = 150,528 inputs
Linear(150,528, 128) = 150,528×128 + 128 = 19,267,712 parameters
19,267,712 × 4 bytes = 77,070,848 bytes = 77.07 MB (decimal)
```

---

## 6. Demo and lab specification

### 6.1 Files

| File | Purpose |
|---|---|
| `demos/week05_support.py` | `MNISTMLP` (109,386 params), seeding, device selection, MNIST root resolution, transforms, loaders, train/eval helpers, confusion matrix, checkpoint save/load, single-image prediction, `environment_info` |
| `demos/week05_demo_1_tensors_autograd.ipynb` | 19 executed code cells: tensors, devices, indexing, reshape, broadcasting, math, NumPy bridge, autograd, linear regression, `nn.Module`, parameter counts, checks |
| `demos/week05_demo_2_mnist_training_loop.ipynb` | 17 executed code cells: MNIST transforms/loaders, batch inspection, `MNISTMLP`, loss/optimizer, training loop, evaluation, confusion matrix, plots, checkpoint save/load, single-image inference, `metrics.json` |
| `demos/artifacts/` | `mnist_mlp.pt`, `metrics.json`, `training_curves.png`, `confusion_matrix.png`, `sample_digits.png`, `single_prediction.png`, `misclassified.png` |

### 6.2 Data handling

`week05_support.resolve_mnist_root()` resolves in this order:

1. `W05_MNIST_ROOT` environment variable, if it points at a torchvision root with
   `MNIST/raw/`;
2. a sibling `week5/data` folder in the repository (searched upward from the demos
   or current directory), if it contains `MNIST/raw/`;
3. `demos/data/`, downloaded on first use.

The verification run set `W05_MNIST_ROOT` to the repository's `week5/data` so no
dataset was copied into the module. The helper prints only a safe source
label (`env W05_MNIST_ROOT`, `repo sibling week5/data`, or `demos/data
(downloads on first use)`), never an absolute path. The test split is never used
for training or calibration.

### 6.3 Demo 1 flow (execution counts)

1. Setup, versions, seed, preferred device.
2. `torch.tensor` from a list.
3. Factory functions (`zeros`, `ones`, `arange`, `linspace`, seeded `rand`/`randn`).
4. Attributes, dtype casting, truncation.
5. Device move (`.to(device)`, `.cpu()`).
6. Indexing and slicing.
7. Reshape/view, transpose, `view` failure, `unsqueeze`/`squeeze`, flatten.
8. Broadcasting (including incompatible-shape error).
9. Math, matmul, reductions, softmax.
10. NumPy bridge (shared memory, clone, conversion).
11. Autograd scalar `y = x²+5x` (gradient 9.0).
12. Chain rule (`42.0`) and vector gradient (`[2,4,6]`).
13. Gradient accumulation (`4 → 8 → 4`), `no_grad`, `detach`.
14. Linear regression (`loss 4.0`, grads `−8/−4`, step → `w=1.8, b=0.4`, `loss 0.4267`).
15. `TinyNet` class (19 parameters).
16. `nn.Linear` formula check (`x @ W.T + b`).
17. `nn.Sequential`, state-dict keys, `train()`/`eval()`.
18. `MNISTMLP` (109,386 parameters, forward `(8,10)`).
19. Assertion checks ("All demo checks passed.").

### 6.4 Demo 2 flow (execution counts)

1. Warning filter (suppresses a harmless Matplotlib import warning).
2. Imports, seed, device, versions.
3. MNIST datasets, counts, one sample, pixel range `[−0.4242, 2.8215]`.
4. Loaders, batch counts (938/157), last batch sizes (32/16), first test batch.
5. Sample-digits grid (`sample_digits.png`).
6. `MNISTMLP`, parameter breakdown, forward check.
7. `CrossEntropyLoss` + Adam (lr 0.001).
8. Three-epoch training loop; prints epoch loss/accuracy.
9. Evaluation loop; prints test loss/accuracy.
10. Confusion matrix text, per-class accuracy, most confused pairs.
11. Confusion matrix plot (`confusion_matrix.png`).
12. Training curves (`training_curves.png`).
13. Misclassified examples (`misclassified.png`).
14. Save checkpoint (`mnist_mlp.pt`).
15. Load checkpoint, compare logits (`max diff 0.0`).
16. Single-image inference (index 0).
17. Save `metrics.json`.

### 6.5 Reference results (verified)

Reference run: NVIDIA GeForce RTX 5070 Ti Laptop GPU (CUDA), Python 3.12.3,
PyTorch 2.13.0+cu130, torchvision 0.28.0+cu130, NumPy 1.26.4; seed 42, batch 64,
Adam lr 0.001, 3 epochs. Test on all 10,000 MNIST images.

| Epoch | Train loss | Train accuracy |
|---:|---:|---:|
| 1 | 0.2692 | 92.06% |
| 2 | 0.1112 | 96.62% |
| 3 | 0.0802 | 97.56% |

| Metric | Value |
|---|---:|
| Test loss | 0.0933 |
| Test accuracy | **97.07%** |
| Correct / total | 9,707 / 10,000 |
| Errors | 293 |
| Per-class range | 94.66% (digit 8) – 99.12% (digit 1) |
| Checkpoint size | 441,005 bytes (0.441 MB) |
| Raw FP32 weights | 437,544 bytes |
| Single image index 0 | true 7, predicted 7, confidence 99.99% |
| CPU cross-check | 97.08% (9,708/10,000) |

Runtime: Demo 1 about 3 s; Demo 2 about 14 s on the reference GPU / 21 s on the
reference CPU. Latency is
not a Week 5 metric. Accuracy differences between GPU and CPU are floating-point
ordering; do not treat them as a different model.

### 6.6 Troubleshooting

| Symptom | Likely cause | Fix |
|---|---|---|
| `mat1 and mat2 shapes cannot be multiplied` | Missing `nn.Flatten()` or wrong `in_features` | Flatten `(N,1,28,28)` → `(N,784)`; match `Linear(784, ...)` |
| `expected scalar type Long but found Float` / target dtype error | Labels are float or one-hot | Use `labels.long()` of shape `(N,)`; do not one-hot encode for `CrossEntropyLoss` |
| `mean(): could not infer output dtype` | Calling `mean()` on an integer tensor | Cast with `.float()` first |
| `view size is not compatible with input tensor's size and stride` | Tensor is non-contiguous (often after transpose) | Use `reshape(...)` or `.contiguous().view(...)` |
| `Expected all tensors to be on the same device` | Model and batch on different devices | Move both with `.to(device)` |
| `Trying to backward through the graph a second time` | Calling `backward()` twice on the same loss/graph | Recompute the forward pass for the second backward (as Demo 1 does) or use `retain_graph=True` only when intentional |
| `one of the variables needed for gradient computation has been modified by an inplace operation` | In-place edit on a tensor needed for gradients | Avoid `+=` on leaf tensors with `requires_grad`; update weights under `torch.no_grad()` or via optimizer |
| `ModuleNotFoundError: torch` / `torchvision` in Jupyter | Kernel is a different environment | Install `requirements.txt` into the kernel's environment; register the kernel |
| MNIST download fails or is blocked | No network or mirror blocked | Point `W05_MNIST_ROOT` at an existing torchvision root, or place files in `week5/data/MNIST/raw/`; the helper skips download when present |
| Accuracy stuck near 10% | Labels misaligned, wrong normalization, `zero_grad` missing/misplaced, learning rate extreme, or model not training | Print one batch's shapes/labels; verify CE on logits; check loop order; check `model.train()` |
| `weights_only=True` load fails with `UnpicklingError` | Checkpoint contains an unsupported Python/torch object (e.g., `TorchVersion`) | Store plain `str`/`int`/`float`/list/dict/tensors; our `environment_info()` casts versions to `str` |
| `ModuleNotFoundError: matplotlib` or `Axes3D` warning | Environment mismatch or duplicate Matplotlib install | Install requirements in the kernel env; the Demo 2 warning filter suppresses the harmless Axes3D message |
| `UnicodeEncodeError` / plot missing in headless run | Non-interactive backend | Use `%matplotlib inline` in notebooks; when exporting from scripts use `matplotlib.use("Agg")` |

---

## 7. Exercises (specification)

| Exercise | Goal | Time | Deliverable |
|---|---|---|---|
| Exercise 1 — Tensor operations and autograd | Create/inspect tensors; indexing; reshape/transpose; hand-written `broadcast_shape`; math/reductions; autograd, accumulation, linear-regression check | ~25–30 min | Completed notebook cells, reflection answers, self-check prints "All Exercise 1 checks passed." |
| Exercise 2 — Build an `nn.Module` and forward pass | Define `DigitNet` (101,770 params), count parameters, trace shapes with hooks, build equivalent `nn.Sequential`, transfer weights, compute FP32 bytes | ~20–25 min | Completed notebook, trace output, reflections, self-check passes |
| Exercise 3 — Complete training pipeline | Transforms/loaders, five-step training loop, evaluation loop, confusion matrix, checkpoint save/load, single-image inference, LO8 flattening/convolution reflection | ~35–45 min | Executed notebook, 97.07% reference (GPU) / 97.08% (CPU), CM and inference outputs, six reflections, self-check passes |

Solutions live in `exercises/solutions/` and are fully executed. Student notebooks
contain TODOs, zero outputs, and no solution code. Expected values in Exercise 2:
`101,770` parameters; `fc1` 100,480 + `fc2` 1,290; 407,080 bytes = 0.407 MB =
0.388 MiB. Exercise 3 reference on GPU: test loss 0.0933, accuracy 97.07%,
9,707/10,000; confusion matrix diagonal `[962, 1125, 992, 984, 960, 868, 933, 1002,
922, 959]`; image 0 true 7, predicted 7, confidence 99.99%. On CPU, accuracy is
97.08% (9,708/10,000); individual matrix cells can differ by several images (up to 16
in the documented CPU run; overall accuracy differs by 0.01 pp), and the self-check
accepts either weakest class 8 or 9.

---

## 8. Assessment summary

- **Quiz (30 points, 30 min, individual, closed-book):** 10 MCQ (1 point each), 5
  short answer (2 points each), 2 applied/calculation (5 points each). Topics:
  tensor shape/dtype and broadcasting, parameter counts, autograd gradient and
  accumulation, training-loop order, `CrossEntropyLoss` inputs, DataLoader counts,
  accuracy and per-class accuracy from confusion matrices, `eval()`/`no_grad()`,
  checkpointing, normalization parity, and the flattening limitation. Answer key
  includes LO map and marking guidance; all numbers verified with Python.
- **Exercises (formative):** three notebooks with solutions; self-checks; ~80–100
  minutes total.
- **Assignment — PyTorch image classifier with a complete training loop (20
  points):** Individual; MNIST or Fashion-MNIST; data pipeline, `nn.Module`,
  `CrossEntropyLoss` and optimizer, five-step loop for ≥3 epochs, full-test
  accuracy and 10×10 confusion matrix, per-class accuracy, checkpoint save/load
  with `weights_only=True`, single-image inference, and a 400–600 word report with
  a required "Tools used" disclosure. Rubric criteria: completeness &
  reproducibility (3), data pipeline (3), model & training loop (5), evaluation &
  error analysis (4), checkpoint/reload/inference (3), report & reflection (2) =
  20.

A student who only runs the demo notebooks has not met the objectives. Ask them
to explain why each step exists and to interpret their own numbers.

---

## 9. Bridge to Week 6 and the edge-AI path

Week 5 ends with a working MLP classifier, but the flattening step throws away the
image's spatial arrangement, and `fc1` holds 91.86% of the parameters. Week 6
replaces the flattened MLP with convolutional layers: images as arrays, channels,
convolution, stride and padding, pooling, output-size arithmetic, and a CIFAR-10
CNN with a confusion matrix, error analysis, and feature maps. The Week 5 training
and evaluation loops, checkpoint pattern, and honest-evaluation rules carry over
unchanged; only the model class and input shape change. Later, Week 8 exports a
trained CNN to ONNX and quantizes it, and Weeks 9–12 compile and run it on the
LicheeRV Nano (SG2002: 1 TOPS INT8 NPU, 256 MiB shared memory). The Week 5
parameter-counting arithmetic (`Linear(a,b)` = a·b+b, bytes = parameters × 4) is
the foundation for those size and memory budgets.

---

## 10. Source list

See `references.md` for the full annotated, verified list. Core sources used in
this guide:

- PyTorch tutorials — Tensors; Autograd; Build the Neural Network; Datasets &
  DataLoaders; Optimizing Model Parameters; Save and Load the Model.
- PyTorch API — `torch.Tensor`, `torch.autograd`, `torch.nn.Module`,
  `torch.utils.data`, `torch.nn.CrossEntropyLoss`, `torch.optim`,
  serialization and reproducibility notes (PyTorch 2.13 documentation).
- torchvision 0.28 documentation — Datasets, Transforms, `MNIST`.
- LeCun, Cortes, & Burges — *The MNIST Database of Handwritten Digits*.
- scikit-learn — `confusion_matrix` documentation (rows true, columns predicted).
- Xiao, Rasul, & Vollgraf — *Fashion-MNIST* repository (assignment alternative).
