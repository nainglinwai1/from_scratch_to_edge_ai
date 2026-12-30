# Week 4 — Neural Networks from Scratch

**Course:** From Scratch to Edge AI (12 weeks)
**Week:** 4 of 12 · **Sessions:** 2 × 105 min (fits 90–120 min slots)
**Audience:** Learners who completed Weeks 1–3
**Language:** English

---

## What this week is about

Week 3 trained classical models and evaluated them; Week 4 opens up the neuron itself.
Students compute weighted sums and activations by hand, compare sigmoid, tanh, ReLU, and
softmax, trace shapes through a forward pass, and then learn how a network learns:
loss functions, gradients, backpropagation, a finite-difference gradient check, and
gradient descent. In Session 2 they build and train a 2–8–1 NumPy network on two moons,
select a learning rate on validation data, and evaluate once on a held-out test set. Every
component maps directly to PyTorch in Week 5.

> **Takeaway:** A neural network is a stack of simple, differentiable functions: forward
> propagation computes a prediction, and backpropagation computes how to change every
> weight to make it better.

## Learning objectives

By the end of this module, students can:

1. **LO1** — Explain what an artificial neuron computes (weights, bias, weighted sum) and
   compute `z = w · x + b` and its activation.
2. **LO2** — Compare sigmoid, tanh, ReLU, and softmax (formulas, ranges, derivatives,
   uses) and explain why non-linear activations are required.
3. **LO3** — Trace shapes through a multi-layer network, count trainable parameters, and
   perform forward propagation by hand and in NumPy.
4. **LO4** — Compute MSE and cross-entropy losses and explain which fits regression and
   which fits classification.
5. **LO5** — Explain gradients, backpropagation (the chain rule), and gradient descent,
   and compute gradients and parameter updates for a small network.
6. **LO6** — Implement forward and backward propagation in NumPy and verify the analytic
   gradients with finite differences.
7. **LO7** — Train a NumPy network with a train/validation/test split, interpret loss
   curves, compare learning rates, and evaluate honestly with accuracy, confusion matrix,
   precision, and recall.
8. **LO8** — Map the NumPy neural-network components to PyTorch (`nn.Linear`,
   `BCEWithLogitsLoss`, `loss.backward()`, `optimizer.step()`) for Week 5.

## Session map

| Session | Focus | Key activities |
|---|---|---|
| **Session 1** | From neurons to predictions | Neurons, weights/bias, activations and derivatives, architecture, forward propagation, shape tracking, Demo 1, Checkpoints 1–2 |
| **Session 2** | Teaching a network to learn | MSE/BCE, gradients, backpropagation, gradient check, live-coded NumPy training on two moons, learning-rate selection on validation, honest test evaluation, PyTorch bridge, assignment briefing |

## Verified reference results

Run on the reference build machine (Linux, Python 3.12, NumPy 1.26.4, Matplotlib 3.10.9;
CPU only) with seed 42. Reproduce with the two demo notebooks; machine-readable records
are `demos/artifacts/demo1_results.json` and `demos/artifacts/metrics.json`.

**Demo 1 — neurons, activations, forward pass**

| Item | Verified value |
|---|---|
| Single neuron (`x = [3, 7]`, `w = [0.5, 0.2]`, `b = −1`) | `z = 1.9`; step `1`; sigmoid `0.8699` |
| Batch layer | `(4, 2) @ (2, 3) + (3,) → (4, 3)`; loop equals vectorised |
| `softmax([2.0, 1.0, 0.1])` | `[0.6590, 0.2424, 0.0986]`, sum `1.0` |
| 2–3–1 forward pass | `Z1 = [1.9, 0.3, −0.4]`, `A1 = [1.9, 0.3, 0.0]`, `Z2 = 0.72`, `A2 = 0.6726` |
| Parameters (2–3–1) | 13 |

**Demo 2 — 2–8–1 sigmoid network, two moons (500 points, noise 0.18), split 300/100/100**

| Item | Verified value |
|---|---|
| Parameters | 33 |
| Gradient check (5 samples, `eps = 1e-5`) | max relative error **3.379 × 10⁻⁹**; PASS |
| Training (`lr = 2.0`, 2,000 full-batch epochs) | loss `0.683903 → 0.044240`; accuracy **98.33%** |
| Validation | loss `0.138320`; accuracy **95.00%** |
| Test (100 points, touched once) | loss `0.030593`; accuracy **99.00%** (99/100) |
| Test confusion matrix | TP 49, TN 50, FP 0, FN 1; precision 1.00, recall 0.98 |

Learning-rate comparison on validation data (same seed, 2,000 epochs; selection by lowest
validation loss):

| `lr` | Train loss | Train acc | Val loss | Val acc | Outcome |
|---:|---:|---:|---:|---:|---|
| 0.01 | 0.379327 | 85.00% | 0.400041 | 85.00% | underfits |
| 0.1 | 0.265670 | 88.00% | 0.369380 | 85.00% | underfits |
| 1.0 | 0.076138 | 98.00% | 0.145342 | 95.00% | good |
| **2.0** | 0.044240 | 98.33% | **0.138320** | 95.00% | **selected** |
| 4.0 | 0.034899 | 98.33% | 0.156611 | 95.00% | overshoots |

**Honest-reporting note.** 99.00% is 99 of 100 test points; one error is 1 percentage
point. Report the test size and error count. Demo 1 takes about 1–2 s and Demo 2 about 2–3 s of computation on a laptop
CPU (nbclient end-to-end across reference runs: about 1.1–1.5 s and 2.8–3.8 s respectively,
including kernel start-up); runtime depends on the machine, while the numeric
results are deterministic for seed 42. No board or GPU is used in Week 4.

## Module contents

| Path | What it is |
|---|---|
| `instructor-guide.md` | Minute-by-minute plans, LO evidence map, teaching notes, worked answers, troubleshooting, assessment summary, Week 5 bridge |
| `lessons/session-1.md`, `lessons/session-2.md` | Complete written lessons with worked arithmetic, check-your-understanding items, misconceptions |
| `scripts/video-session-1.md`, `scripts/video-session-2.md` | Word-for-word recording scripts with exact slide timestamps and cues |
| `slides/session-1.md`, `slides/session-2.md` | Marp decks (26 and 25 slides); shared theme in `slides/theme.css`; generated HTML/PPTX in `slides/export/` |
| `demos/` | Executed demo notebooks, `week04_support.py`, diagrams in `assets/`, artifacts in `artifacts/`, `README.md` |
| `exercises/` | Three student exercise notebooks with TODOs + fully executed solutions in `solutions/` |
| `examples/real-world-case-study.md` | Original illustrative sensor-calibration case study with verified sources |
| `quiz/quiz.md`, `quiz/answer-key.md` | 30-point quiz (10 MCQ, 5 short answer, 2 calculations) and annotated key |
| `assignment/assignment.md`, `assignment/rubric.md` | 20-point “Build, train, and analyse a NumPy neural network” assignment and rubric |
| `references.md` | 27 annotated, verified sources |

## Setup

```bash
cd modules/week-04-neural-networks-from-scratch
python -m pip install -r requirements.txt
jupyter lab demos/week04_demo_1_neuron_forward.ipynb
```

Requirements: Python 3.10+ (tested on 3.12), NumPy 1.26.4, Matplotlib 3.10.9, and
Jupyter/ipykernel for notebooks. No PyTorch, no GPU, and no dataset downloads are needed;
the two-moons data are generated deterministically in NumPy with seed 42. Headless
execution for the build used `coursevenv` (`nbclient` + `ipykernel`); students may use any
Jupyter environment with NumPy and Matplotlib.

Run order:

1. `demos/week04_demo_1_neuron_forward.ipynb` — Session 1: neuron, activations, forward pass.
2. `demos/week04_demo_2_train_numpy_network.ipynb` — Session 2: gradient check, training, evaluation.
3. `exercises/exercise_1_neuron_forward.ipynb` — after Session 1.
4. `exercises/exercise_2_activations_loss.ipynb`, `exercises/exercise_3_backprop_training.ipynb` — after Session 2.

## Assessment

- **Exercises:** three formative notebooks (~75 min total), student TODOs with self-check;
  fully executed solutions provided for instructors.
- **Quiz:** 30 points = 10 MCQ (1 each) + 5 short answer (2 each) + 2 applied/calculation
  problems (5 each), 30 minutes, closed-book with formula sheet; answer key with LO map.
- **Assignment:** “Build, Train, and Analyse a NumPy Neural Network from Scratch”
  (20 points; rubric in `assignment/rubric.md`). Requires forward/backprop implementation,
  a finite-difference gradient check (`< 1e-6`), loss curve, honest test evaluation, a
  learning-rate comparison or ablation selected on validation data, and a 400–600 word
  report with a **“Tools used”** disclosure. Due before Week 5, Session 1.

## Status

Independently reviewed and **approved** (2026-12-30; see `new_course/review/week-04-quality-review.md`). All review findings are closed. Published in the course repository and on the course portal: https://nainglinwai1.github.io/from_scratch_to_edge_ai/
