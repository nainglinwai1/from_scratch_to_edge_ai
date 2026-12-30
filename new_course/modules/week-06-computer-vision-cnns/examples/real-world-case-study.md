# Case Study: A From-Scratch CNN on a Visual Inspection Line

**Week 6 — Computer Vision & CNNs** · **Illustrative composite**

> **Read this first.** This is an original, illustrative composite built from public technical facts about edge vision and the Week 6 workflow. It is **not** a report of a specific company's deployment. Scenario numbers are illustrative unless marked as verified Week 6 results; hardware facts are cited in §1 and §8.

## 1. Scenario and constraints

A small plant moulds plastic housings for consumer electronics. At the end of the line, a camera looks down at each housing and must sort it into one of three classes:

- **good** — no visible defect;
- **scratch** — a surface scratch above the acceptance limit;
- **missing clip** — an internal retaining clip is absent.

A missed defect (false negative) reaches a customer and causes a return; a false reject (false positive) sends a good part back for manual inspection and adds cost. The line runs at 20 parts per second, so one part must be classified in under 50 ms. Drawings and images are confidential, so the camera must process frames on site, without a cloud round trip.

The plant already uses a small edge board of the LicheeRV Nano class, built around the SG2002 system on chip (SoC): a 1 TOPS (trillion operations per second) 8-bit integer (INT8) neural processing unit (NPU), a 1 GHz main core selectable between RISC-V C906 and Arm Cortex-A53, and 256 MiB of DDR3 memory shared with Linux (vendor spec 2 Gbit, written "256 MB") [1]. The camera supplies 64×64 grayscale crops around the clip area; colour is not needed because lighting is controlled and defects are geometric.

## 2. Starting point: a from-scratch baseline

The team begins with the same recipe as Week 6: a small convolutional neural network (CNN) trained from scratch, no pretrained weights. The illustrative baseline is a three-block CNN with 1,412,610 parameters, 64×64 grayscale input, and 3 output classes. It is trained on 18,000 labelled crops from one week of production (12,000 good, 4,000 scratch, 2,000 missing clip) with a 3,000-image validation split and a held-out test set of 3,000 captures from a later day.

The illustrative baseline reaches **96.07% test accuracy** (2,882 of 3,000 test captures). The confusion matrix shows what that single number hides:

| True class | Predicted good | Predicted scratch | Predicted missing clip |
|---|---:|---:|---:|
| good (2,000) | 1,962 | 28 | 10 |
| scratch (700) | 49 | 635 | 16 |
| missing clip (300) | 6 | 9 | 285 |

Recall for **missing clip** is 285/300 = 95.0%, but that estimate rests on only 300 images. Worse, 49 of the 65 missed scratches are predicted as good (the other 16 are predicted missing clip). The team decides that **scratch recall** on the acceptance side matters more than aggregate accuracy. This is the same lesson as Week 6: read the confusion matrix row by row, not the single accuracy number.

## 3. Improving the data before the model

Three data changes are cheaper than a new architecture:

1. **Balance the rare class.** The training set has only 2,000 missing-clip images. The team collects 4,000 more from two weeks of production and uses class-weighted loss so the rare class is not ignored.
2. **Match the deployment distribution.** Validation images from the first week were sharper than later production images. The team adds captures from the night shift and a different lens, and checks per-class recall by shift.
3. **Add mild augmentation that preserves the label.** Small rotations, ±2-pixel translations, and brightness jitter are valid for scratches and missing clips. Horizontal flipping is **not** used because clip positions are asymmetric, a concrete example of checking whether an augmentation is semantically valid.

With the rebalanced data, illustrative scratch recall rises from 90.7% (635/700) to 94.1% (659/700) on the held-out day, and missing-clip recall from 95.0% to 97.0%. The team records every change in a validation table; the test set is touched only once at the end.

## 4. Fitting the edge budget

The illustrative baseline has 1,412,610 parameters. In 32-bit floating point (FP32) that is `1,412,610 × 4 = 5,650,440` bytes = **5.65 MB**. On the SG2002, the NPU runs INT8 weights, so the theoretical weight size is `1,412,610` bytes = **1.41 MB**, and the compiled model file will be somewhat larger because it carries scales, graph metadata, and operators.

The team prepares the model for deployment in this order:

- **Export to ONNX** (Open Neural Network Exchange) with a fixed batch-1 input and opset 17, then verify that ONNX Runtime reproduces the PyTorch logits within a small tolerance.
- **Quantize** with static post-training quantization (PTQ): 300 calibration images sampled from the **training** split with seed 42, using the same lighting and grayscale preprocessing as deployment. The calibration set is never drawn from test.
- **Compile** to the SG2002 NPU path with TPU-MLIR (`--processor cv181x`) to an INT8 `.cvimodel`, run by `cviruntime` on the board [2]. The exact toolchain behaviour is covered in Weeks 9–10; this case study is about the modelling decisions that lead to it.

On the illustrative board, end-to-end latency is **18 ms median and 23 ms p95** for a 64×64 input, inside the 50 ms budget. The INT8 model file is **1.62 MB**. On the test day, INT8 accuracy is **95.77%** against **96.07%** for FP32 (−0.30 percentage points; 9 fewer correct out of 3,000). These are scenario numbers, chosen to illustrate that a small accuracy change must be evaluated per class, not just overall.

> **Verified Week 6 anchor (measured, not scenario).** A separate, real course result: the 666,538-parameter `CIFAR10CNN` trained from scratch on CIFAR-10 for 8 epochs reaches **77.66%** test accuracy on 10,000 images, with test loss 0.6487. Its checkpoint is 2,673,097 bytes (2.55 MiB). The largest mistake is dog → cat (143 images); cat recall is 0.575 versus ship 0.897. Those numbers come from `demos/artifacts/metrics.json` and are reproducible from seed 42 on the verified stack.

## 5. Calibration, abstention, and human review

The illustrative model is confident on most defects, but confidence is not correctness. On 12 of the 3,000 test captures, the wrong class receives more than 95% probability. The plant introduces an **abstention band**: if the top probability is below 0.85, or if the top two classes are within 0.10, the part is routed to a manual inspection station instead of being accepted or rejected automatically.

On the illustrative test set, 4.1% of parts enter the abstention band, and the automatic path covers the remaining 95.9% with 97.1% accuracy. Because the threshold is chosen on validation data, the test estimate stays honest. The team also monitors the abstention rate per shift: a sudden rise is an early warning that lighting, material, or camera focus has drifted.

## 6. Lessons learned

- **Baseline first, then improve one thing at a time.** The from-scratch CNN established a valid floor and a working pipeline before any optimisation.
- **Accuracy hides the cost that matters.** Scratch recall and the good→scratch confusion determined the project; aggregate accuracy did not.
- **Data changes often beat model changes.** Rebalancing the rare class and matching the deployment distribution improved recall more than a larger architecture would have.
- **Validate the augmentation semantically.** A flip that is harmless on CIFAR-10 can be wrong when left and right carry meaning.
- **Measure on the target.** Calibration data must match the production camera, lens, and lighting; latency and memory must be measured on the board, not inferred from a desktop CPU.
- **Design for uncertainty.** Calibration, abstention, and human review are part of the system, not an afterthought.

## 7. Discussion Questions and Instructor Notes

**Q1. The team reports 96.07% test accuracy. Why is that not enough to ship?**
Suggested answer: the confusion matrix shows only 635/700 scratches found (90.7% recall); 49 scratches are predicted good and 16 are predicted missing clip. For an acceptance test, missed defects are more expensive than false rejects. Per-class recall and the confusion matrix, not aggregate accuracy, should drive the decision.

**Q2. Why is horizontal flipping valid for CIFAR-10 but not for this inspection task?**
Suggested answer: a mirrored airplane is still an airplane, so the label is unchanged. In this task, clip positions are asymmetric; flipping can turn a missing-clip sample into a pattern that does not occur in production, or change which side a scratch is expected on, so the label or distribution is no longer valid.

**Q3. The calibration set is sampled from the test split "because it is the real data". What is wrong?**
Suggested answer: using test images to choose activation ranges contaminates the held-out estimate. Calibration must come from the training split (or a deployment-like validation set) with the same preprocessing; the test set stays untouched.

**Q4. FP32 reaches 96.07% and INT8 reaches 95.77%. Is that an acceptable drop?**
Suggested answer: 0.30 percentage points (9 fewer correct out of 3,000) is small overall, but the decision depends on per-class recall and on the cost of errors. Check whether scratch or missing-clip recall changed; if the critical class dropped, increase calibration data, try per-channel weights, or use quantization-aware training. Report both overall and per-class effects.

**Q5. Why add an abstention band instead of lowering the acceptance threshold?**
Suggested answer: a threshold changes which class is predicted but still commits to an answer. Abstention lets uncertain parts go to a human, trading coverage for reliability. It also gives an operational signal (the abstention rate) that can detect camera or lighting drift.

## 8. Sources Consulted

All links verified on 2026-12-30. Sources support hardware, dataset, and evaluation facts; scenario numbers are illustrative.

1. Sipeed Wiki. "LicheeRV Nano." SG2002, 1 TOPS INT8 NPU, 2 Gbit (256 MiB, labelled "256 MB") DDR3 SiP, 1 GHz C906/Cortex-A53 main core. https://wiki.sipeed.com/hardware/en/lichee/RV_Nano/1_intro.html. Accessed 2026-12-30.
2. Sophgo. "TPU-MLIR." MLIR compiler for Sophgo TPUs; CV18xx/SG2002 `.cvimodel` path. https://github.com/sophgo/tpu-mlir. Accessed 2026-12-30.
3. MVTec Software GmbH. "MVTec Anomaly Detection Dataset (MVTec AD)." Benchmark for industrial visual inspection and anomaly detection. https://www.mvtec.com/company/research/datasets/mvtec-ad. Accessed 2026-12-30.
4. Krizhevsky, A. "Learning Multiple Layers of Features from Tiny Images." 2009. CIFAR-10/100 dataset documentation. https://www.cs.toronto.edu/~kriz/learning-features-2009-TR.pdf. Accessed 2026-12-30.
5. scikit-learn developers. "sklearn.metrics.confusion_matrix." https://scikit-learn.org/stable/modules/generated/sklearn.metrics.confusion_matrix.html. Accessed 2026-12-30.
