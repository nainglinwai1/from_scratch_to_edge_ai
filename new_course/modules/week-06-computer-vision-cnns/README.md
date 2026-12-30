# Week 6 — Computer Vision & CNNs

**Course:** From Scratch to Edge AI (12 weeks)
**Week:** 6 of 12 · **Sessions:** 2 × 105 min (fits 90–120 min slots)
**Audience:** Learners who completed Weeks 1–5 (Python, data analysis, classical ML, neural networks from scratch, PyTorch)
**Language:** English

---

## What this week is about

Week 5 trained a neural network on digits in PyTorch. This week answers a new question: how does a computer see? Students turn photographs into normalized tensors, learn why fully connected networks are a poor fit for images, and build the intuition for convolution, stride, padding, pooling, and the CNN architecture. Session 2 then trains a **666,538-parameter CNN from scratch on CIFAR-10**, evaluates it honestly, analyses its mistakes, visualises what it learned, and saves an export-ready checkpoint that Week 8 optimizes for the LicheeRV Nano.

> **Takeaway:** A CNN learns compact, reusable feature detectors and composes them layer by layer into a hierarchy that maps pixels to class scores.

## Learning objectives

By the end of this module, students can:

1. **LO1** — Represent an image as a numeric array or tensor: pixels, RGB and grayscale, HWC/CHW/NCHW layouts, and normalization.
2. **LO2** — Explain why fully connected networks are inefficient for images and how locality, weight sharing, and hierarchy address this.
3. **LO3** — Explain convolution, filters, stride, and padding; compute output sizes and convolution parameter counts.
4. **LO4** — Explain pooling, flattening, and the fully connected head; trace tensor shapes through a CNN.
5. **LO5** — Implement and train a CNN in PyTorch with a correct train/validation/test split and augmentation.
6. **LO6** — Evaluate a CNN with accuracy, loss, a confusion matrix, and per-class precision, recall, and F1.
7. **LO7** — Visualise learned filters and feature maps and interpret them cautiously.
8. **LO8** — Save, reload, and run inference with matched preprocessing; prepare an export-ready checkpoint for Week 8.

## Session map

| Session | Focus | Key activities |
|---|---|---|
| **Session 1** | Seeing with numbers | Computer vision tasks; images as tensors; why MLPs fail; convolution by hand; stride, padding, output size; parameter counts; pooling; full architecture; checkpoint |
| **Session 2** | Train, evaluate, inspect (lab) | CIFAR-10 split and loaders; train 8 epochs; test evaluation; confusion matrix; per-class metrics; error analysis; filters and feature maps; save/load; inference; export-ready checkpoint |

## Verified reference results

Re-executed **2026-12-30** on the module's verified stack: Python 3.12, PyTorch 2.13.0, torchvision 0.28.0, NumPy 1.26.4, scikit-learn 1.9.0, NVIDIA GeForce RTX 5070 Ti Laptop GPU. Model: `CIFAR10CNN`, 666,538 trainable parameters, 32×32 RGB input, 10 classes. Training: 8 epochs, Adam learning rate 0.001, batch 64, augmentation random crop + horizontal flip, seed 42, 45,000 train / 5,000 validation / 10,000 test.

| Metric | Value |
|---|---:|
| Parameters | 666,538 |
| Training time (8 epochs, reference GPU) | 21.5 s |
| Final validation loss / accuracy | 0.6348 / 77.76% |
| Test loss | 0.6487 |
| Test accuracy | **77.66%** (7,766 / 10,000) |
| Largest ordered mistake | dog → cat, 143 images |
| Worst / best recall | cat 0.575 / ship 0.897 |
| Lowest / highest precision | bird 0.575 / automobile 0.910 |
| Inference on `sample_image.jpg` | airplane 89.85%, ship 5.64%, bird 2.11% |
| Checkpoint file | 2,673,097 bytes = 2.673 MB = 2.55 MiB |

The source Week 6 package's 2026-11-01 run reported 77.60% test accuracy; this re-executed run is the canonical set for this module. Training time is machine-dependent; accuracy and file sizes are reproducible from seed 42 on the verified stack. Machine-readable results: `demos/artifacts/metrics.json`; checkpoint: `demos/artifacts/cifar10_cnn.pth`.

## Module contents

| Path | What it is |
|---|---|
| `instructor-guide.md` | Minute-by-minute plans, teaching notes, worked examples, answers, troubleshooting |
| `lessons/session-1.md`, `lessons/session-2.md` | Full written lessons with worked arithmetic and check-your-understanding |
| `scripts/video-session-1.md`, `scripts/video-session-2.md` | Word-for-word recording scripts with slide timestamps and cues |
| `slides/session-1.md`, `slides/session-2.md` | Marp decks (25 slides each); theme in `slides/theme.css`; exports in `slides/export/` |
| `demos/` | Two executed demo notebooks, `week06_support.py`, artifacts, assets |
| `exercises/` | Three student exercises and fully executed solutions |
| `examples/real-world-case-study.md` | Original illustrative edge-vision inspection case study |
| `quiz/quiz.md`, `quiz/answer-key.md` | 30-point quiz and annotated key |
| `assignment/assignment.md`, `assignment/rubric.md` | 20-point applied assignment and rubric |
| `references.md` | Annotated, verified sources |

## Setup

```bash
cd modules/week-06-computer-vision-cnns
python -m pip install -r requirements.txt
jupyter lab demos/week06_demo_1_images_and_convolution.ipynb
```

Run the notebooks top to bottom. Demo 1 needs only `demos/assets/sample_image.jpg` and takes about 10–20 seconds on CPU. Demo 2 trains the CNN; it takes about 21 seconds on the reference RTX 5070 Ti Laptop GPU and several minutes on CPU. The shipped checkpoint in `demos/artifacts/` lets Exercise 3 and the assignment reload the model without retraining.

### Data and checkpoint

CIFAR-10 (~170 MB archive) is resolved by `demos/week06_support.py` in this order:

1. the `W06_DATA_ROOT` environment variable, if set;
2. a repo-local cached copy (`demos/data`, module `data/`, or the sibling `week6/data` of the original course material);
3. download into `demos/data/` through `torchvision.datasets.CIFAR10(download=True)`.

During module verification, `W06_DATA_ROOT` pointed at a temporary cache outside the course repository; no dataset files are shipped in the module. The shipped `demos/artifacts/cifar10_cnn.pth` is 2,673,097 bytes (2.55 MiB) and contains the `state_dict` plus metadata (class names, input shape, normalization, test accuracy, seed, `export_ready`).

## Assessment

- **Exercises:** three formative notebooks (~80 minutes total) with solutions.
- **Quiz:** 10 MCQ + 5 short answer + 2 applied calculation items (30 points; 30 minutes).
- **Assignment:** Train, evaluate, and explain a CIFAR-10 CNN (or approved alternative dataset) — 20 points with rubric, self-check, and "Tools used" disclosure.

## Status

Independently reviewed and **approved with minor revisions** (2026-12-30; see `new_course/review/week-06-quality-review.md`); all findings and residual editorial items are closed. Published in the course repository and on the course portal: https://nainglinwai1.github.io/from_scratch_to_edge_ai/
