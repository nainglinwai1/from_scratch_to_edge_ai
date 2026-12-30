# Case Study: Handwritten Batch Codes at a Small Packaging Line

**Week 5 — Deep Learning with PyTorch** · **Illustrative composite**

> **Read this first.** This is an original, illustrative composite built from the
> public facts in §7 and the verified Week 5 MNIST reference run. The company,
> volumes, targets, costs, and deployment details are scenario values, not a
> report of a specific deployment. Dataset facts and PyTorch behavior are sourced
> or reproducible from the module.

## 1. Scenario and constraints

A contract-packaging company fills sample vials for cosmetics and supplements. At
the end of a run, an operator writes a five-digit **batch code** (for example
`30714`) on each carton and on a paper intake card; a clerk later types the cards
into inventory. Transposed digits and misread 8s and 3s cause wrong lot
traceability — a compliance problem, not just a clerical one.

The company wants a line-side check: a fixed camera photographs the code, a model
reads each digit, and the operator confirms the result before the carton moves on.
It must run on a local laptop or small edge computer; images and lot codes stay on
site.

The task is **single-character digit classification**. A preprocessing step (a
camera pipeline in Week 10) crops each digit into a centered, normalized 28×28
grayscale image; the model returns ten class scores, 0–9.

## 2. Why start with a small PyTorch MLP?

The company has no GPU cluster and one Python developer. A small multilayer
perceptron is a sensible baseline: fast to train, easy to inspect, and
interpretable through a confusion matrix. The course's `MNISTMLP` —
flatten 784 pixels, hidden layers of width 128 and 64 with ReLU, ten output
logits — has **109,386 parameters** and trains in seconds. Its raw FP32 weights
occupy `109,386 × 4 = 437,544` bytes, small enough to ship with a desktop
application.

The public **MNIST** dataset supplies 60,000 training and 10,000 test images of
handwritten digits at 28×28 pixels [1][2]. It is not the company's data, but it
is a useful sanity check: if a pipeline cannot handle clean MNIST crops, it is
not ready for smudged carton codes. The team validates the code path on MNIST,
then collects in-house crops with the same preprocessing.

## 3. The data and training pipeline

The developer copies the Week 5 pattern rather than inventing a framework:

- **Dataset and transforms.** `torchvision.datasets.MNIST` loads images;
  `ToTensor()` produces a `(1, 28, 28)` float32 tensor scaled to `[0, 1]`;
  `Normalize((0.1307,), (0.3081,))` centers and scales pixels with training
  statistics [2][3]. The same transform is used for training, evaluation, and
  every later inference call.
- **DataLoader.** Batches of 64 are shuffled each epoch with a seeded generator;
  the 10,000-image test split is never shuffled and never used for training [3].
- **Loss and optimizer.** `nn.CrossEntropyLoss` takes raw logits and integer
  labels; Adam uses learning rate `0.001` [4]. `forward` does not apply softmax.
- **The five-step loop.** Each batch runs `optimizer.zero_grad()`, forward, loss,
  `loss.backward()`, `optimizer.step()`. Code review checks the order because a
  misplaced `zero_grad()` silently erases updates.
- **Honest evaluation.** After three epochs, the model is evaluated once with
  `model.eval()` and `torch.no_grad()` on the full held-out test set.

In the Week 5 reference run (seed 42, batch 64, Adam lr 0.001, 3 epochs), test
loss is **0.0933**, test accuracy **97.07%** (`9,707/10,000`), with **293
errors**. Training loss fell `0.2692 → 0.1112 → 0.0802`. These are MNIST numbers,
not the company's in-house accuracy.

## 4. Evaluation: accuracy is not the whole story

Overall accuracy is enough to sign off a demo, not to trust a traceability
system. The developer computes a 10×10 **confusion matrix** [6] (rows are true
digits, columns predictions) and per-class accuracy.

In the reference run, per-class accuracy ranged from **94.66%** for digit 8 and
**95.04%** for digit 9 up to **99.12%** for digit 1. The largest off-diagonal
cells were `8 → 3` (20 images), `9 → 4` (20 images), and `9 → 7` (15 images).
That matches operator experience: handwritten 8s and 9s close their loops or tilt
in ways that resemble 3, 4, or 7. The team sets a product rule: digits 8 and 9 get a
second look, and the line collects extra in-house examples of those shapes. The
confusion matrix turned one accuracy number into a focused data plan.

Two rules matter. The test split stays held out: compare learning rates or hidden
widths on a validation subset of the training split, and report the test set
once. And in-house crops are reported separately from MNIST; 97.07% on MNIST
shows the pipeline works, not that carton codes are solved.

## 5. Packaging the model for the line

For deployment the developer saves a **checkpoint**, not a pickled model object.
It holds the `state_dict` (parameter tensors keyed by layer name), architecture
name, seed, and test accuracy, and is loaded with
`torch.load(..., map_location="cpu", weights_only=True)` into a fresh `MNISTMLP`
[5]. In the reference run the file is **441,005 bytes** (0.441 MB), only 3,461
bytes more than the raw FP32 weights. Inference mirrors training: crop, resize to
28×28, transform with the same constants, add a batch axis with `unsqueeze(0)`,
call `model.eval()`, run under `torch.no_grad()`, apply softmax, and report the
top class and confidence. For test index 0 the model returns digit 7 with 99.99%
confidence; top-3 are 7 (99.99%), 3 (0.01%), and 1 (0.00%). The line application
adds a guard: if the top two probabilities are close, or the digit is 8 or 9, the
operator sees both candidates — a product rule on top of probabilities.

## 6. Lessons and limitations

- **Preprocessing parity is mandatory.** A model trained on normalized crops
  degrades if the line application forgets `Normalize` or changes the resize. The
  constants are stored beside the checkpoint.
- **Loop order is not cosmetic.** A misplaced `zero_grad()` or `step()` can make
  training look plausible while weights barely move; review checks the five steps.
- **The confusion matrix drives data work.** Overall accuracy hid the 8/9
  weakness.
- **A flattened MLP ignores spatial structure.** Shifting a digit changes every
  input coordinate, and `fc1` alone holds 91.86% of the parameters
  (`100,480 / 109,386`, including 128 biases). Tilt and stroke variation push
  toward a convolutional
  network (Week 6); the training and evaluation loops stay the same.

## 7. Sources

All URLs resolved on 2026-12-30.

1. LeCun, Y., Cortes, C., & Burges, C. J. C. *The MNIST Database of Handwritten
   Digits.* 60,000 training / 10,000 test images, 28×28, 10 classes.
   http://yann.lecun.com/exdb/mnist/.
2. PyTorch. *torchvision.datasets.MNIST* documentation.
   https://docs.pytorch.org/vision/stable/generated/torchvision.datasets.MNIST.html.
3. PyTorch. *Datasets & DataLoaders* tutorial.
   https://docs.pytorch.org/tutorials/beginner/basics/data_tutorial.html.
4. PyTorch. *torch.nn.CrossEntropyLoss* documentation.
   https://docs.pytorch.org/docs/stable/generated/torch.nn.CrossEntropyLoss.html.
5. PyTorch. *Save and Load the Model* tutorial.
   https://docs.pytorch.org/tutorials/beginner/basics/saveloadrun_tutorial.html.
6. scikit-learn. *sklearn.metrics.confusion_matrix* documentation.
   https://scikit-learn.org/stable/modules/generated/sklearn.metrics.confusion_matrix.html.

## 8. Discussion questions and instructor notes

**Q1. Why pretrain on MNIST and still collect in-house crops?**
*Answer:* MNIST validates the pipeline, but carton crops differ in lighting,
marker thickness, tilt, and noise. Report the deployment score separately.

**Q2. MNIST accuracy is 97.07%. Why inspect per-class accuracy?**
*Answer:* Errors concentrate in digits 8 and 9 (94.66% and 95.04%) versus 99.12%
for digit 1; the matrix shows what data to collect.

**Q3. Inference forgets `Normalize`. What happens?**
*Answer:* The model sees inputs near `[0, 1]` instead of the centered range
`[−0.4242, 2.8215]`, so activations are off-distribution and accuracy collapses.
Preprocessing must match training and be stored with the checkpoint.

**Q4. Why save `state_dict` and metadata instead of `torch.save(model)`?**
*Answer:* `state_dict` is a portable mapping of parameter tensors; the class is
reconstructed in code, and `weights_only=True` avoids arbitrary pickled objects.
Metadata records architecture, seed, accuracy, and preprocessing.

**Q5. Why consider a CNN next?**
*Answer:* Flattening destroys spatial layout, so shifts and tilts change the
input drastically, and the first dense layer holds 91.86% of parameters.
Convolutions add local receptive fields and weight sharing; the loop carries over.
