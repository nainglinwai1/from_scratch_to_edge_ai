# Week 6 Quiz — Computer Vision & CNNs

**Course:** From Scratch to Edge AI (12 weeks)
**Week:** 6 of 12
**Time:** 30 minutes
**Total:** 30 points
**Work mode:** Individual, closed-book

**Materials:** This question paper and a basic calculator. No notes, textbooks, or internet access.

## Instructions

- Answer **all** questions. Part A is worth 10 points, Part B 10 points, and Part C 10 points.
- **Part A:** Each question has exactly one correct option (A–D). Write the letter of the best answer.
- **Part B:** Answer in 2–5 sentences or bullet points. Use course terminology; a small table or labelled sketch is acceptable where it helps.
- **Part C:** Show the formula, the substitution, the units, and the final answer. Carry full precision until the final rounding step.
- A formula sheet is provided below. No other formulas are required.
- Suggested pace: Part A about 6 minutes, Part B about 12 minutes, Part C about 12 minutes.

## Learning objectives assessed

- **LO1** — Represent an image as a numeric array or tensor: pixels, RGB and grayscale, HWC/CHW/NCHW, normalization.
- **LO2** — Explain why fully connected networks are inefficient for images and how locality, weight sharing, and hierarchy help.
- **LO3** — Explain convolution, filters, stride, and padding; compute output sizes and convolution parameter counts.
- **LO4** — Explain pooling, flattening, and the fully connected head; trace shapes through a CNN.
- **LO5** — Implement and train a CNN with a correct train/validation/test split and augmentation.
- **LO6** — Evaluate a CNN with accuracy, loss, a confusion matrix, and per-class precision, recall, and F1.
- **LO7** — Visualise learned filters and feature maps and interpret them cautiously.
- **LO8** — Save, reload, and run inference with matched preprocessing; prepare an export-ready checkpoint.

LO8 is assessed in depth by the Week 6 assignment; items B1, B4, and Part C also touch checkpoint and evaluation discipline.

## Formula sheet (provided)

```text
Image tensor layouts
  HWC: (height, width, channels) — NumPy / Pillow / Matplotlib
  CHW: (channels, height, width) — PyTorch convolution input
  NCHW: (batch, channels, height, width) — a mini-batch

Convolution output size (one spatial dimension)
  output = floor((input + 2 × padding − kernel_size) / stride) + 1

Convolution parameters (weights + bias)
  parameters = Cout × Cin × kernel_h × kernel_w + Cout

Fully connected parameters (weights + bias)
  parameters = fan_in × fan_out + fan_out

Pooling (2×2 window, stride 2)
  output = floor((input − 2) / 2) + 1 = floor(input / 2)   (equals input / 2 when input is even)

Accuracy, precision, recall
  accuracy  = (TP + TN) / all samples          (for multi-class: correct / total)
  precision = TP / (TP + FP)                   for one class
  recall    = TP / (TP + FN)                   for one class
  F1        = 2 × precision × recall / (precision + recall)

Confusion matrix
  rows = true class; columns = predicted class
  row i sum   = number of true class-i samples
  column j sum = number of samples predicted as class j
```

## Part A — Multiple choice (10 questions × 1 point = 10 points)

**A1.** A 32×32 RGB image is loaded with Pillow and converted to a NumPy array with `np.asarray`. What is its shape? *(1 point)*

A. `(32, 32, 3)`
B. `(3, 32, 32)`
C. `(32, 3, 32)`
D. `(1024, 3)`

**A2.** Which statement about normalization for a CIFAR-10 classifier is correct? *(1 point)*

A. Compute mean and standard deviation separately for each image, at training and at inference.
B. Estimate the mean and standard deviation from the test set to improve test accuracy.
C. Use the fixed training-set channel mean and standard deviation at both training and inference.
D. Normalization is only needed during training; inference uses raw 0–255 pixels.

**A3.** Why is a 3×3 convolution layer far more parameter-efficient than a fully connected layer on the same 32×32 image? *(1 point)*

A. It uses fewer input channels.
B. It removes the bias term.
C. It processes images in grayscale.
D. It shares the same small filter across all spatial positions.

**A4.** A 64×64 image passes through `Conv2d(kernel_size=5, padding=2, stride=2)`. What is the output spatial size? *(1 point)*

A. 31×31
B. 32×32
C. 33×33
D. 64×64

**A5.** How many parameters (weights + bias) are in `Conv2d(3, 16, kernel_size=5, padding=2)`? *(1 point)*

A. 1,200
B. 1,225
C. 1,216
D. 400

**A6.** Which statement about a 2×2 max-pooling layer with stride 2 is correct? *(1 point)*

A. It learns four weights per input channel.
B. It averages the four values in each window.
C. It doubles the number of channels.
D. It has no learnable parameters and keeps the largest value in each window.

**A7.** A feature extractor outputs a tensor of shape `(1, 128, 4, 4)`. After `Flatten`, what is the shape of that sample? *(1 point)*

A. `(1, 128)`
B. `(1, 512)`
C. `(1, 2048)`
D. `(1, 4096)`

**A8.** Which pair correctly prepares a trained model for validation? *(1 point)*

A. `model.eval()` and `torch.enable_grad()`
B. `model.train()` and `torch.no_grad()`
C. `model.train()` and `torch.enable_grad()`
D. `model.eval()` and `torch.no_grad()`

**A9.** On the CIFAR-10 test set, the true-cat row of the confusion matrix is
`[11, 4, 120, 575, 63, 105, 77, 30, 11, 4]`
(columns in class order: airplane, automobile, bird, cat, deer, dog, frog, horse, ship, truck).
What is the recall for cats? *(1 point)*

A. 0.575
B. 0.673
C. 0.854
D. 0.143

**A10.** A bright region in an intermediate feature map means: *(1 point)*

A. the model is highly confident that the class is present there.
B. the pixel labels for segmentation are correct there.
C. a particular filter produced a strong response there.
D. the image is misclassified.

## Part B — Short answer (5 questions × 2 points = 10 points)

**B1.** A colleague exports your CIFAR-10 model but normalizes inference images with mean 0.5 and standard deviation 0.5 instead of the CIFAR-10 training statistics. No error is raised. Explain what happens to the model's inputs and accuracy, and how the checkpoint format helps prevent this. *(2 points)*

**B2.** A 3×3 convolution has 16 input channels and 32 output channels.
(a) How many parameters does it have, including bias? Show the arithmetic.
(b) Explain why this parameter count does not change when the input image is 64×64 instead of 32×32. *(2 points)*

**B3.** What is a receptive field? How does it grow as layers are stacked, and why do deeper feature maps usually have lower spatial resolution but more channels? *(2 points)*

**B4.** Why is data augmentation applied only to the training split, and why do we evaluate with `model.eval()` and `torch.no_grad()`? *(2 points)*

**B5.** In the Week 6 confusion matrix, `dog → cat` is 143 and `cat → dog` is 105.
(a) What does each cell count?
(b) Which per-class metric does `dog → cat` hurt most directly for the cat class, and which does `cat → dog` hurt most directly for the cat class? *(2 points)*

## Part C — Applied calculations (2 problems × 5 points = 10 points)

**C1. Convolution arithmetic and shapes (5 points).**
A single image of shape `(1, 3, 64, 64)` passes through two convolution layers:

- **Conv1:** 16 filters, kernel 3×3, padding 1, stride 2
- **Conv2:** 32 filters, kernel 5×5, padding 0, stride 1

(a) Compute the output spatial size after Conv1 and after Conv2. Show the formula and substitution. *(2 points)*
(b) Compute the parameter count of Conv1 and of Conv2, including bias. Show the arithmetic. *(2 points)*
(c) State the shape of the output tensor after Conv2, for batch size 1. *(1 point)*

**C2. Reading a confusion matrix (5 points).**
A three-class defect classifier (good, scratch, missing clip) is evaluated on 1,000 images. The confusion matrix is:

| True \ Predicted | good | scratch | missing clip |
|---|---:|---:|---:|
| **good** (800) | 760 | 30 | 10 |
| **scratch** (150) | 20 | 120 | 10 |
| **missing clip** (50) | 2 | 0 | 48 |

(a) Compute the overall accuracy. *(1 point)*
(b) Compute recall and precision for the **scratch** class. Show the numerator and denominator. *(2 points)*
(c) Which class has the **lowest precision**? Compute it. *(1 point)*
(d) A missed missing-clip reaches a customer; a false alarm costs one extra manual inspection. Using the matrix, name one change you would prioritize and explain which cell(s) it targets. *(1 point)*

---

**End of quiz.** Check that you have answered all 10 MCQs, all 5 short-answer questions, and both applied problems. Hand in the paper with your name and student ID.
