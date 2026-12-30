# Week 5 — Deep Learning with PyTorch

**Course:** From Scratch to Edge AI (12 weeks)
**Week:** 5 of 12 · **Sessions:** 2 × 105 min (fits 90–120 min slots)
**Audience:** Learners who completed Weeks 1–4
**Language:** English

---

## What this week is about

Week 4 built a neural network from scratch in NumPy: manual forward passes, manual
gradients, and a hand-written gradient-descent loop. Week 5 moves the same ideas into
**PyTorch**, the framework used for the rest of the course. Session 1 covers the three
building blocks — **tensors**, **autograd**, and **`nn.Module`** — and maps each one to
the NumPy code students already wrote. Session 2 turns those blocks into a complete,
honest workflow for MNIST: `Dataset`/`DataLoader`, transforms, loss and optimizer, the
five-step training loop, evaluation with a confusion matrix, checkpoint save/load, and
single-image inference. The week ends by showing why a flattened MLP loses spatial
information, which is the bridge to convolutions in Week 6.

> **Takeaway:** A PyTorch training run is five steps repeated honestly — zero gradients,
> forward, loss, backward, step — then evaluate on data the model never saw.

## Learning objectives

By the end of this module, students can:

1. **LO1** — Explain the NumPy-to-PyTorch mapping and create, inspect, cast, and move
   tensors with the correct shape, dtype, and device.
2. **LO2** — Manipulate tensors with indexing and slicing, reshaping and transposing,
   broadcasting, and elementwise, reduction, and matrix operations.
3. **LO3** — Compute gradients with `autograd`, explain gradient accumulation, and use
   `backward()`, `zero_grad()`, `no_grad()`, and `detach()` correctly.
4. **LO4** — Build networks with `nn.Module`, `nn.Linear`, `nn.ReLU`, `nn.Flatten`, and
   `nn.Sequential`; count parameters and trace forward-pass shapes.
5. **LO5** — Load image data with `torchvision` datasets and `DataLoader`, compose
   preprocessing transforms, and explain batching, shuffling, and normalization.
6. **LO6** — Select a loss function and optimizer and implement the five-step training
   loop in the correct order.
7. **LO7** — Evaluate a classifier honestly with `eval()`/`no_grad()`, accuracy, a
   confusion matrix, and per-class accuracy; save/load checkpoints and run
   single-image inference.
8. **LO8** — Explain why flattening an image into an MLP loses spatial structure and how
   that motivates convolutional neural networks in Week 6.

## Session map

| Session | Focus | Key activities |
|---|---|---|
| **Session 1** | Tensors, autograd, and `nn.Module` | NumPy → PyTorch mapping; tensor creation, dtypes, devices, indexing, reshaping, broadcasting, math, NumPy bridge; autograd worked examples and gradient accumulation; `nn.Module`/`nn.Linear`/`nn.Sequential`; parameter counting; Demo 1; two checkpoints |
| **Session 2** | Data, training loop, and honest evaluation | `Dataset`/`DataLoader` and transforms; `CrossEntropyLoss` and Adam; five-step training loop and evaluation loop; confusion matrix and error analysis; checkpoint save/load; single-image inference; Demo 2; review and bridge to Week 6 |

## Verified reference results

`MNISTMLP`: Flatten → `Linear(784, 128)` → ReLU → `Linear(128, 64)` → ReLU →
`Linear(64, 10)`, **109,386 parameters**. MNIST, 60,000 training and 10,000 test
images, 28×28 grayscale; preprocessing `ToTensor()` then
`Normalize((0.1307,), (0.3081,))`. Seed 42, batch size 64, Adam with learning rate
0.001, `CrossEntropyLoss`, 3 epochs. Reference run executed on a CUDA GPU
(NVIDIA GeForce RTX 5070 Ti Laptop GPU) with Python 3.12.3, PyTorch 2.13.0+cu130,
torchvision 0.28.0+cu130, and NumPy 1.26.4.

| Epoch | Train loss | Train accuracy |
|---:|---:|---:|
| 1 | 0.2692 | 92.06% |
| 2 | 0.1112 | 96.62% |
| 3 | 0.0802 | 97.56% |

| Quantity | Verified value |
|---|---:|
| Test loss | 0.0933 |
| Test accuracy (full 10,000-image test set) | **97.07%** (9,707/10,000) |
| Errors | 293 |
| Per-class accuracy range | 94.66% (digit 8) to 99.12% (digit 1) |
| Confusion-matrix diagonal (digits 0–9) | 962, 1,125, 992, 984, 960, 868, 933, 1,002, 922, 959 |
| Largest confusions (true → predicted) | 8 → 3 (20), 9 → 4 (20), 9 → 7 (15) |
| Checkpoint (`mnist_mlp.pt`) | 441,005 bytes (0.441 MB); raw FP32 weights 437,544 bytes |
| Single-image inference (test index 0) | true 7, predicted 7, confidence 99.99% |
| CPU cross-check (same recipe and seed) | 97.08% (9,708/10,000) |

The complete confusion matrix, per-class accuracies, training history, and checkpoint
metadata are stored in `demos/artifacts/metrics.json` and reproduced by
`demos/week05_demo_2_mnist_training_loop.ipynb`. Accuracy differences between GPU and
CPU come from floating-point ordering; file sizes and parameter counts are exact.
Latency is not a Week 5 metric.

## Module contents

| Path | What it is |
|---|---|
| `instructor-guide.md` | Minute-by-minute plans, teaching notes, worked examples, demo/lab instructions, answers, troubleshooting |
| `lessons/session-1.md`, `lessons/session-2.md` | Complete written lessons for students and instructors |
| `scripts/video-session-1.md`, `scripts/video-session-2.md` | Recording scripts with per-slide timestamps, cues, and pauses |
| `slides/session-1.md`, `slides/session-2.md` | Marp decks (theme `week08`); shared `slides/theme.css` |
| `slides/export/` | Exported HTML and PPTX decks |
| `demos/` | Executed demo notebooks, `week05_support.py`, artifacts, and `demos/README.md` |
| `exercises/` | Three student notebooks, fully executed solutions in `exercises/solutions/`, and `exercises/README.md` |
| `examples/real-world-case-study.md` | Original illustrative case study on handwritten-digit recognition in an inspection workflow |
| `quiz/quiz.md`, `quiz/answer-key.md` | 30-point quiz and annotated, verified answer key |
| `assignment/assignment.md`, `assignment/rubric.md` | 20-point image-classifier assignment and rubric |
| `references.md` | Annotated, verified sources |

## Setup

```bash
cd modules/week-05-deep-learning-with-pytorch
python -m pip install -r requirements.txt
jupyter notebook demos/week05_demo_1_tensors_autograd.ipynb
```

Tested stack: Python 3.12, PyTorch 2.13.0, torchvision 0.28.0, NumPy 1.26.4,
Matplotlib 3.10.9. A CUDA GPU is optional; CPU works for every notebook. Install the
requirements into the same environment as the Jupyter kernel you use. The notebooks
detect CUDA automatically.

**Data handling.** MNIST is read through `torchvision.datasets.MNIST` with the course
preprocessing. `demos/week05_support.py` resolves the data root in this order:

1. the `W05_MNIST_ROOT` environment variable, if it points at a torchvision root that
   contains `MNIST/raw/`;
2. a sibling `week5/data` folder in the repository (searched upward from the notebook),
   if it contains `MNIST/raw/`;
3. `demos/data/`, downloaded on first use.

No absolute paths are hard-coded and no dataset is copied into the module. If you
already have the Week 5 data, point at it explicitly:

```bash
export W05_MNIST_ROOT=/path/to/week5/data
```

**Run order.** `demos/week05_demo_1_tensors_autograd.ipynb` (about 3 s including kernel startup, no
data) then `demos/week05_demo_2_mnist_training_loop.ipynb` (about 14 s on the reference
GPU or 21 s on the reference CPU; slower laptops may take longer; saves the checkpoint
and figures under `demos/artifacts/`). Exercises 1 and 2 need no
data; Exercise 3 uses the same MNIST helper.

## Assessment

- **Exercises (formative, solutions provided):** Exercise 1 tensor operations and
  autograd (~25–30 min); Exercise 2 build an `nn.Module` and forward pass (~20–25 min);
  Exercise 3 complete training, evaluation, checkpoint, and inference pipeline, plus
  the LO8 flattening/convolution reflection (~35–45 min).
- **Quiz (30 points, 30 min, individual, closed-book):** 10 multiple choice (1 point
  each), 5 short answer (2 points each), and 2 applied/calculation problems (5 points
  each). See `quiz/quiz.md` and `quiz/answer-key.md`.
- **Assignment (20 points):** "PyTorch image classifier with a complete training loop"
  on MNIST or Fashion-MNIST. Data loaders, model, loss/optimizer, train and evaluation
  loops, accuracy and confusion matrix, checkpoint save/load, single-image inference,
  and a 400–600 word report with a "Tools used" disclosure. See `assignment/assignment.md`
  and `assignment/rubric.md`.

## Status

Independently reviewed and **approved with minor revisions** (2026-12-30; see `new_course/review/week-05-quality-review.md`); all findings and residual editorial items are closed. Published in the course repository and on the course portal: https://nainglinwai1.github.io/from_scratch_to_edge_ai/
