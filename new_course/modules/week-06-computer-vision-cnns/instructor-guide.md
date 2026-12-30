# Week 6 Instructor Guide — Computer Vision & CNNs

**Course:** From Scratch to Edge AI
**Week:** 6 of 12
**Format:** 2 sessions × 105 minutes (planned for 90–120 min slots)
**Audience:** Students who completed Weeks 1–5 (Python, data analysis, classical ML, neural networks from scratch, PyTorch)
**Hardware needed this week:** Laptop or Google Colab. A GPU is strongly recommended for Session 2; every notebook also runs on CPU (training takes minutes instead of about 21 seconds). No LicheeRV Nano board is needed.
**Primary demo files:** `demos/week06_demo_1_images_and_convolution.ipynb`, `demos/week06_demo_2_train_cifar10_cnn.ipynb`
**Reference run:** `demos/artifacts/metrics.json`; checkpoint `demos/artifacts/cifar10_cnn.pth`

---

## 1. At a glance

| Item | Detail |
|---|---|
| Central task | Build and train a 666,538-parameter CNN from scratch for 10-class CIFAR-10 classification, then evaluate and inspect it |
| Model | `CIFAR10CNN`: three convolution blocks (3→32→64→128), flatten 2,048, dense 2,048→256→10, Dropout(0.4) |
| Verified stack | Python 3.12, PyTorch 2.13.0, torchvision 0.28.0, NumPy 1.26.4, scikit-learn 1.9.0, Matplotlib 3.10.9 |
| Reference hardware | NVIDIA GeForce RTX 5070 Ti Laptop GPU (CPU path supported) |
| Reference run | 8 epochs, Adam, batch 64, seed 42, 45,000 train / 5,000 validation / 10,000 test; **21.5 s** training |
| Reference result | Test loss **0.6487**; test accuracy **77.66%** (7,766 / 10,000); final validation accuracy 77.76% |
| Largest mistake | dog → cat, 143 images; worst recall cat 0.575; best recall ship 0.897 |
| Checkpoint | 2,673,097 bytes = 2.673 MB = 2.55 MiB; metadata included; export-ready for Week 8 |
| Key tools | `nn.Conv2d`, `nn.MaxPool2d`, `nn.Linear`, `DataLoader`, `torchvision.datasets.CIFAR10`, `sklearn.metrics.confusion_matrix`, `classification_report`, forward hooks, `torch.save` / `torch.load(weights_only=True)` |
| Assessment evidence | Exercises 1–3, quiz, and the "Train, evaluate, and explain a CIFAR-10 CNN" assignment |
| Bridge | Week 7 motivates optimization for the SG2002 NPU (neural processing unit); Week 8 exports this checkpoint to ONNX (Open Neural Network Exchange) and quantizes it to INT8 (8-bit integer) |

### The one-sentence takeaway

> A CNN learns compact, reusable feature detectors and composes them layer by layer into a hierarchy that maps pixels to class scores.

Repeat this sentence at the start and end of both sessions. Every formula, demo, and exercise should connect back to it.

---

## 2. Learning objectives and evidence

By the end of Week 6, students should be able to:

| # | Objective | Evidence in module | Instructor checks for |
|---|---|---|---|
| LO1 | Represent an image as a numeric array or tensor: pixels, RGB and grayscale, HWC/CHW/NCHW, normalization | Lesson 1 §3; Demo 1; Quiz A1/A2, B1; Assignment | Correct shapes, dtype, range; explains why normalization uses fixed training statistics |
| LO2 | Explain why fully connected networks are inefficient for images and how locality, weight sharing, and hierarchy help | Lesson 1 §4; Demo 1; Quiz A3, B2; Assignment | Correct 3,072×512 arithmetic; can name all three inductive biases |
| LO3 | Explain convolution, filters, stride, and padding; compute output sizes and convolution parameter counts | Lesson 1 §4–5; Demo 1; Exercise 1; Quiz A4/A5, B2, C1; Assignment | Substitutes into the formula correctly; includes bias; keeps floor division |
| LO4 | Explain pooling, flattening, and the fully connected head; trace shapes through a CNN | Lesson 1 §5; Demo 1; Exercise 2; Quiz A6/A7, B3, C1; Assignment | Predicts shapes before running; knows pooling has zero parameters; traces flatten size |
| LO5 | Implement and train a CNN in PyTorch with a correct train/validation/test loop and augmentation | Lesson 2 §2–3; Demo 2; Quiz A8, B4; Assignment | Uses `train()`/`eval()`, `zero_grad`, weighted loss, split discipline, augmentation only on train |
| LO6 | Evaluate with accuracy, loss, confusion matrix, and per-class precision, recall, and F1 | Lesson 2 §4–5; Demo 2; Exercise 3; Quiz A9, B5, C2; Assignment | Reads rows vs columns; computes recall/precision from the matrix; interprets confident errors |
| LO7 | Visualise learned filters and feature maps and interpret them cautiously | Lesson 2 §6; Demo 2; Exercise 3; Quiz A10, B3; Assignment | Uses forward hooks correctly; does not overclaim causality or class localisation |
| LO8 | Save, reload, and run inference with matched preprocessing; prepare an export-ready checkpoint | Lesson 2 §7; Demo 2; Exercise 3; Quiz B1, B4 (partial); Assignment (in depth); Week 8 hand-off | Saves `state_dict` + metadata; verifies identical logits; matches normalization; names fixed input shape |

Running the demo notebooks is not enough to demonstrate mastery. Students should predict shapes, count parameters, and justify a metric's movement in their own words.

---

## 3. Before class checklist

### Technical setup

- [ ] Install `requirements.txt`; confirm the notebook kernel (`coursevenv` in the verified environment) imports torch 2.13.0 and torchvision 0.28.0.
- [ ] Run both demo notebooks end to end before class.
- [ ] Pre-download CIFAR-10 (~170 MB) if the classroom network is slow, and point `W06_DATA_ROOT` at it. Do not ship the dataset inside the module.
- [ ] Confirm `demos/artifacts/cifar10_cnn.pth` exists (2.55 MiB). If it is missing, run Demo 2 once; it recreates the checkpoint in about 21 seconds on the reference GPU.
- [ ] Confirm `demos/assets/sample_image.jpg` and the seven diagrams in `slides/figures/` are present.
- [ ] Decide whether Session 2 runs live on GPU or CPU. On CPU, reduce `NUM_EPOCHS` to 2–3 for the live demo and clearly label the output as shorter than the 8-epoch reference.
- [ ] Have the executed Demo 2 outputs as a fallback if the classroom GPU fails.

### Teaching setup

- [ ] Read the misconceptions section before each session.
- [ ] Prepare the 5×5 convolution grid and the 4×4 pooling matrix on the board or slide.
- [ ] Predict the checkbox: ask students for shapes before every shape-changing cell.
- [ ] Warn students that some 32×32 images are genuinely ambiguous to humans; 77.66% is a healthy baseline, not a broken model.

---

## 4. Session 1 plan (105 minutes) — Seeing with numbers

| Time | Section | Content | Instructor action | Materials |
|---|---|---|---|---|
| 0:00–0:06 | 1. Welcome & roadmap | Week 4 → Week 8 path; the 666,538-parameter CNN; Session 1 vs Session 2 | Show roadmap; state the takeaway twice | Slides 1–3 |
| 0:06–0:15 | 2. What computer vision is | Processing vs vision; task families; applications; learned hierarchy | Use the overview diagram; ask for the output of each task | Slides 4–6 |
| 0:15–0:30:30 | 3. Images as tensors | Pixels; RGB/gray; resize/crop; HWC/CHW/NCHW; normalization; pipeline slips | Run optional Demo 1 cells; ask width/height and shape predictions | Slides 7–11; Demo 1 |
| 0:30:30–0:45 | 4. Why MLPs fail; convolution | MLP arithmetic; inductive biases; convolution by hand; stride, padding, output-size formula | Work the 5×5 centre cell; drill the output-size table | Slides 12–15; whiteboard |
| 0:45–0:55 | Break | — | — | — |
| 0:55–1:14 | 5. Parameters, maps, pooling, architecture | Conv parameter counts; feature maps/receptive field; pooling; full layer trace to 666,538 | Derive 896 and 18,496 live; walk the layer table | Slides 16–20 |
| 1:14–1:33 | 6. Checkpoint & misconceptions | Output size, parameter count, pooling, padding; six myths | Give 5 minutes for the checkpoint; reveal answers; call on students for myths | Slides 21–23; paper |
| 1:33–1:45 | 7. Wrap-up | Key takeaways; Exercise 1 and 2; Session 2 preview | Assign exercises; check environment | Slides 24–25 |

### Session 1 teaching notes

- **Start with the concrete output.** Ask: "What is the output of classification, detection, segmentation?" Students should say label, boxes, mask. The task fixes the loss and metric.
- **Do not skip the MLP arithmetic.** Write `3,072 × 512 + 512 = 1,573,376` and ask why a 512-neuron layer is already expensive. Then ask what flattening loses: spatial arrangement. Introduce locality, weight sharing, and hierarchy as the three answers.
- **Work the convolution, do not just show it.** Compute the centre cell product by product: `(1−1)+(1−2)+(2−3) = −2`. Let students compute the top-left cell (0). Mention cross-correlation only briefly; the arithmetic matches PyTorch.
- **Drill the output-size formula.** Use the five rows on slide 15. Ask which setting preserves size (k=3, p=1, s=1) and which halves it (s=2). Emphasise `floor`; `//` in Python.
- **Separate parameters from image size.** Convolution parameters depend on `Cin`, `Cout`, and `k`, not on `H × W`. This is weight sharing.
- **Feature maps are not probabilities.** Say it explicitly and repeat it in Session 2. A bright map means a filter matched; it does not mean the model is confident in a class.
- **Pooling has zero parameters.** Ask "what does max pooling learn?" The answer is nothing; it is a fixed reduction.
- **Checkpoint pacing.** Give about four minutes for parts 1–3 and one minute for part 4. Circulate and listen for bias omissions and floor errors.

### Session 1 board work

**MLP first layer:** `3 × 32 × 32 = 3,072` inputs; `3,072 × 512 + 512 = 1,573,376`; total `1,578,506` with a 10-way output layer. At 224×224: `3 × 224 × 224 × 512 + 512 = 77,070,848 ≈ 77 million`.

**5×5 convolution:** input rows `[1,2,0,1,2]`, `[0,1,3,1,0]`, `[2,1,0,2,1]`, `[0,2,1,3,0]`, `[1,0,2,1,2]`; filter `[[1,0,-1],[1,0,-1],[1,0,-1]]`; stride 1; padding 0; output `[[0,0,0],[-2,-2,3],[0,-3,0]]`.

**Output size:** `(32+2×1−3)//1+1=32`; `(32+0−3)//1+1=30`; `(32+2−3)//2+1=16`; `(32+4−5)//1+1=32`; `(64+2−3)//2+1=32`.

**Parameters:** `Conv2d(3→32,3×3) = 32×3×9+32 = 896`; `Conv2d(32→64,3×3) = 64×32×9+64 = 18,496`; `Conv2d(64→128,3×3) = 128×64×9+128 = 73,856`; `Linear(2048→256) = 2048×256+256 = 524,544`; `Linear(256→10) = 2,570`. Total **666,538**.

---

## 5. Session 2 plan (105 minutes) — Train, evaluate, and inspect

| Time | Section | Content | Instructor action | Materials |
|---|---|---|---|---|
| 0:00–0:06 | 1. Welcome & roadmap | Architecture → evidence; checkpoint hand-off to Week 8; Session 2 objectives | Draw the workflow; state lab success criteria | Slides 1–3 |
| 0:06–0:16:30 | 2. Data | CIFAR-10; 45,000 / 5,000 / 10,000; two-view split; transforms; loaders; sanity batch | Run Demo 2 data cells; ask why horizontal flip is safe here | Slides 4–6; Demo 2 |
| 0:16:30–0:30 | 3. Model & training | Block parameter table; loss, optimizer, evaluation helper; training loop | Live-code/run the training cell; use the ~21 s wait to ask what each line does | Slides 7–9; Demo 2 |
| 0:30–0:47 | 4. Results | Curves; epoch table; test accuracy; confusion matrix | Read curves; run test evaluation; point to the dog→cat cell | Slides 10–13; Demo 2 |
| 0:47–0:57 | Break | — | — | — |
| 0:57–1:09:30 | 5. Metrics & errors | Per-class precision/recall/F1; confident mistakes; what errors teach | Show worst recall cat 0.575 vs ship 0.897; pick one error image and hypothesise | Slides 14–16; Demo 2 |
| 1:09:30–1:18 | 6. Inside the model | Learned filters; early vs deep feature maps; caution | Run filter and hook cells; ask which layer preserves location | Slides 17–18; Demo 2 |
| 1:18–1:29:30 | 7. Save, load, infer | Checkpoint metadata; reload verification; inference pipeline; parity and abstention | Run save/load/inference cells; point to 2.55 MiB and 89.85% | Slides 19–21; Demo 2 |
| 1:29:30–1:45 | 8. Lab close | Checkpoints; troubleshooting; misconceptions; takeaways; assignment and Week 7 preview | Walk checkpoints and rubric; assign Exercise 3 and assignment | Slides 22–25; Demo 2 |

### Session 2 teaching notes

- **The demo must be live when possible.** On the reference GPU, training takes about 21 s. Start the training cell and talk through the loop while it runs. If the GPU fails, use the executed outputs and model the debugging routine; do not hide the failure.
- **Protect the test set.** The split and all model-selection decisions use validation. Test is evaluated once after epoch 8. If a student asks "can we tune learning rate on test?", the answer is no.
- **Read the confusion matrix concretely.** Ask: "How many true cats were predicted as dogs?" (105). "How many true dogs were predicted as cats?" (143). "Which is the largest mistake?" (dog → cat).
- **Accuracy hides class gaps.** Cat recall 0.575 versus ship 0.897 is a 32.2-percentage-point gap. Precision for bird is the lowest (0.575), because many cats, dogs, and airplanes are predicted as bird.
- **Confidence is not correctness.** Show bird → frog at 100.0%. Ask what a calibration problem would look like; introduce abstention as a design option whose threshold is chosen on validation.
- **Do not oversell visualisations.** Filters and feature maps are diagnostic evidence. A bright map is not a localisation map; class-specific attribution needs a method such as Grad-CAM.
- **Checkpoint metadata is the bridge to Week 8.** Emphasise fixed input `(1, 3, 32, 32)`, class order, normalization, and `state_dict` keys. Week 8's ONNX exporter needs these; the Week 8 assignment expects this checkpoint.
- **Provenance of numbers.** The original Week 6 package's 2026-11-01 run reported 77.60% test accuracy. The re-executed run on this module's verified stack produces 77.66% (loss 0.6487) deterministically. Use **77.66%** everywhere as the canonical result and mention the difference only as provenance. The code and seed are deterministic on the verified stack; different hardware can still change floating-point details.
- **CPU fallback.** On CPU, training is several minutes. Reduce `NUM_EPOCHS` to 2–3 for a live demo and label the output; do not present a 2-epoch run as the reference. Accuracy and file sizes in the notebook outputs come from the 8-epoch run.

### Session 2 board work

**Parameter subtotals:** Block 1 `896 + 9,248 = 10,144`; Block 2 `18,496 + 36,928 = 55,424`; Block 3 `73,856`; Head `524,544 + 2,570 = 527,114`; total **666,538**.

**Test accuracy:** `7,766 / 10,000 = 0.7766 = 77.66%`; test loss 0.6487.

**Cat metrics from the confusion matrix:** cat recall `575 / 1,000 = 0.575`; cat precision `575 / 854 ≈ 0.673`; the predicted-as-cat column sums to 854.

**Checkpoint size:** raw FP32 weights `666,538 × 4 = 2,666,152` bytes; saved file **2,673,097 bytes** = 2.673 MB = 2.55 MiB; metadata overhead 6,945 bytes.

**Inference:** airplane 89.85%, ship 5.64%, bird 2.11% (top-3 sum 97.60%).

---

## 6. Demo and lab specification

### 6.1 Files

| File | Purpose |
|---|---|
| `demos/week06_support.py` | `CIFAR10CNN` (666,538 params), data-root resolution (`W06_DATA_ROOT` → repo-local cache → download), transforms, split and loaders, `evaluate`, `collect_predictions`, `denormalize`, checkpoint save/load, `predict_image` |
| `demos/week06_demo_1_images_and_convolution.ipynb` | Demo 1: image arrays, RGB/gray, resize/crop, HWC→CHW→NCHW, normalization, manual 5×5 convolution vs `F.conv2d`, output-size formula, pooling, 666,538-parameter table and shape trace |
| `demos/week06_demo_2_train_cifar10_cnn.ipynb` | Demo 2: CIFAR-10 load and split, class examples, transforms and loaders, model, loss/optimizer, 8-epoch training, curves, test evaluation, confusion matrix, per-class report, error galleries, filters, feature maps, checkpoint save/load, inference, metrics JSON |
| `demos/artifacts/` | `cifar10_cnn.pth`, `metrics.json`, and the figures used by slides and solutions |
| `demos/assets/` | `sample_image.jpg` and the seven course diagrams (reference copies; also in `slides/figures/`) |

### 6.2 Demo 1 flow

1. Print versions, device, seed; load `sample_image.jpg`; print PIL size, NumPy shape, dtype, range, sample pixel `[75, 145, 231]`.
2. Show a 16×16 pixel patch with nearest-neighbour interpolation.
3. Convert to grayscale, resize to `(128, 96)`, crop `(40, 32, 216, 208)`; print resulting shapes.
4. HWC→CHW→NCHW, verify `ToTensor` agreement, normalize with CIFAR statistics; print range −1.989 to 2.116.
5. Compute the 5×5 convolution by hand in NumPy; compare with `F.conv2d`; print centre-cell arithmetic and output `[[0,0,0],[-2,-2,3],[0,-3,0]]`.
6. Print six output-size configurations and check all six against `F.conv2d`.
7. Max/avg pool the 4×4 matrix: max `[[6,4],[4,8]]`, average `[[3.75,1.75],[1.75,5.75]]`.
8. Print per-layer parameter table for `CIFAR10CNN`; total 666,538; trace every shape from `(1,3,32,32)` to `(1,10)`; compare with the 1,578,506-parameter MLP baseline (ratio 2.37×).

Runtime: about 10–20 seconds on CPU. No dataset download.

### 6.3 Demo 2 flow

1. Locate the data root; load CIFAR-10; print split sizes, class names, and per-class counts; display one validation image per class.
2. Print train/eval transforms; create DataLoaders (704 / 40 / 79 batches); sanity-check one validation batch: `(128,3,32,32)`, float32, range −1.99 to 2.13, labels `[6,2,8,6,6]`.
3. Build `CIFAR10CNN` after reseeding; assert 666,538 parameters; print one row of logits.
4. Define loss, optimizer, `evaluate`; train 8 epochs, printing train/val loss and accuracy; record history.
5. Plot loss/accuracy curves; evaluate test: loss 0.6487, accuracy 0.7766, 7,766 correct.
6. Collect predictions and probabilities; print confusion matrix; top five ordered mistakes; per-class precision/recall/F1; worst recall cat 0.575, best ship 0.897.
7. Display 8 correct predictions and 8 most confident mistakes; print top five confident mistakes.
8. Visualise 32 first-layer filters; capture `features[3]` `(1,32,32,32)` and `features[11]` `(1,128,8,8)`; plot 8 channels each.
9. Save checkpoint with metadata (2,673,097 bytes); print keys; reload and verify max logit difference 0.0 and identical predictions.
10. Run inference on `sample_image.jpg`: airplane 89.85%, ship 5.64%, bird 2.11%; write `artifacts/metrics.json`.

Runtime: 21.5 s training on the reference RTX 5070 Ti Laptop GPU; about 28–30 s for the whole notebook including figures; several minutes on CPU.

### 6.4 Reference results (verified)

Executed 2026-12-30 on NVIDIA GeForce RTX 5070 Ti Laptop GPU, Python 3.12, PyTorch 2.13.0, torchvision 0.28.0, NumPy 1.26.4, scikit-learn 1.9.0. Dataset: CIFAR-10, 45,000 train / 5,000 validation / 10,000 test; 8 epochs, Adam 1e-3, batch 64, seed 42.

| Metric | Value |
|---|---:|
| Trainable parameters | 666,538 |
| Training time | 21.5 s |
| Final validation loss / accuracy | 0.6348 / 77.76% |
| Test loss | 0.6487 |
| Test accuracy | 77.66% (7,766 / 10,000) |
| Top ordered mistakes | dog → cat 143; cat → bird 120; cat → dog 105; dog → bird 103; airplane → bird 102 |
| Per-class recall range | cat 0.575 (worst) to ship 0.897 (best) |
| Per-class precision range | bird 0.575 (lowest) to automobile 0.910 (highest) |
| Macro average | precision 0.78, recall 0.78, F1 0.78 |
| Most confident mistakes | bird → frog 100.0%; truck → bird 99.8%; automobile → truck 99.7%; cat → dog 99.6%; cat → ship 99.6% |
| Feature-map shapes | early `(1, 32, 32, 32)`; deep `(1, 128, 8, 8)` |
| Reload check | max logit difference 0.0; identical predictions |
| Sample inference | airplane 89.85%; ship 5.64%; bird 2.11% |
| Checkpoint | 2,673,097 bytes (2.673 MB, 2.55 MiB) |

**Provenance:** the source Week 6 package's 2026-11-01 run reported test accuracy 77.60%; this re-executed run is the canonical set for the module. The full per-epoch history and confusion matrix are in `demos/artifacts/metrics.json`.

### 6.5 Data handling and checkpoint artifacts

- `demos/week06_support.py` resolves the data root as `W06_DATA_ROOT` → repo-local cached copy (`demos/data`, module `data/`, or `../week6/data`) → download into `demos/data`. Never commit the dataset; the archive is ~170 MB.
- The shipped checkpoint is small enough (2.55 MiB) to include in the module. Its metadata: `format_version`, `model_name`, `model_state_dict`, `class_names`, `num_classes`, `input_shape`, `normalization`, `preprocessing`, `dataset`, `params`, `test_accuracy`, `epochs`, `seed`, `library_versions`, `export_ready`, `training_config`.
- `torch.load(..., weights_only=True)` is used for reload; the checkpoint contains only tensors and simple Python data.

### 6.6 Troubleshooting

| What you see | Usual explanation | First thing to try |
|---|---|---|
| Validation accuracy stuck near 10% | model outputs and labels do not line up, or weights never update | print the ten-logit tensor; confirm `zero_grad()` and `step()` run each batch |
| Error about a four-dimensional input | a single image arrived without its batch or channel axis | format it as NCHW and call `unsqueeze(0)` for one image |
| Dense layer rejects the flattened vector | flatten width does not match `Linear.in_features` | multiply channels × height × width and update the layer |
| Loss turns to NaN | learning rate too high or malformed inputs | lower the learning rate; inspect min/max and transforms |
| GPU runs out of memory | the mini-batch is too large for the card | halve the batch size (32, then 16) |
| Training is slow on CPU | no GPU available | shorten the live demo, label the epoch count, and keep the executed outputs as reference |
| Training loss improves while validation loss worsens | the model is memorising the training split | strengthen augmentation or regularisation and stop earlier |
| Checkpoint will not load | class definition or torch version mismatch, or untrusted file | define `CIFAR10CNN` first; load with `weights_only=True`; trust the source |
| Inference accuracy differs from validation | preprocessing path differs | apply the same resize, RGB order, `ToTensor`, normalization, and NCHW layout |
| Dataset download fails | network or mirror issue | point `W06_DATA_ROOT` at a pre-extracted `cifar-10-batches-py/` cache |

### 6.7 Five-minute debugging routine

1. Inspect one batch: tensor shape, dtype, value range, and device.
2. Check the labels against the class-name list and confirm the model emits ten outputs.
3. Print the logits tensor and verify its shape is `(N, 10)`.
4. Try to overfit roughly twenty examples; failure here points to a pipeline fault, not a weak architecture.
5. Place the training and evaluation transforms side by side and look for augmentation leaking into evaluation.
6. Touch the model design only after steps 1–5 pass.

---

## 7. Exercises (specification)

| Exercise | Goal | Time | Deliverable |
|---|---|---|---|
| Exercise 1 — Convolutions by hand | Implement the output-size formula, a 5×5 convolution, manual 2×2 max pooling, and the seven-layer parameter table; answer four reflection questions | ~20 min | Completed notebook cells + written answers |
| Exercise 2 — Build and count | Implement `SmallCNN` (89,834 parameters), trace every shape, count parameters by hand and with PyTorch, compare with a 1,578,506-parameter MLP, and compute a no-pool variant | ~25 min | Completed notebook cells + written answers |
| Exercise 3 — Evaluate, diagnose, infer | Evaluate the shipped checkpoint on the test set, build the confusion matrix, find the top confused pairs, compute per-class recall, capture feature maps, and run inference on `sample_image.jpg` | ~35 min | Completed notebook cells + written answers |

Solutions live in `exercises/solutions/` and are fully executed. Key checks for Exercise 1: `conv_output_size(32,3,1,1)=32`, `(32,3,0,1)=30`, `(32,3,1,2)=16`, `(64,3,1,2)=32`; feature map `[[0,0,0],[-2,-2,3],[0,-3,0]]`; max pool `[[6,4],[4,8]]`, average `[[3.75,1.75],[1.75,5.75]]`; parameter total 666,538. Exercise 2: `SmallCNN` trace ends at `(1,10)`; PyTorch and manual totals are 89,834; MLP 1,578,506; ratio 17.57×; no-pool flatten 4,096, new `fc1` 262,208, new total 286,442. Exercise 3: test loss 0.6487, accuracy 77.66%; confusion matrix diagonal 7,766; top pair dog → cat 143; worst recall cat 0.575, best ship 0.897; feature shapes `(1,32,32,32)` and `(1,128,8,8)`; inference airplane 89.85%, ship 5.64%, bird 2.11%.

---

## 8. Assessment summary

- **Quiz:** 10 MCQ (1 pt each) + 5 short answer (2 pts each) + 2 applied calculations (5 pts each) = 30 points; 30 minutes; answer key with explanations and LO codes.
- **Assignment — Train, evaluate, and explain a CIFAR-10 CNN (20 points):** train a from-scratch CNN (CIFAR-10 or an approved alternative dataset) with a proper training/validation loop; report test accuracy and a confusion matrix; error analysis with misclassified examples; feature-map visualisation; save/load and single-image inference; a 400–600 word report with the required "Tools used" disclosure; self-check. Rubric criteria: training & data discipline (4), test evaluation & confusion matrix (4), error analysis (4), feature-map visualisation (3), save/load & inference (3), report & integrity (2) — total 20.
- **Exercises:** three formative notebooks (~80 minutes total) with solutions.

---

## 9. Bridge to Week 7 and the LicheeRV Nano final project

Week 6 produces a trained **666,538-parameter** CNN checkpoint (2.55 MiB) with class names, input shape, normalization, and test accuracy. Week 7 explains why that model must be optimized for the SG2002 on the LicheeRV Nano: a 1 TOPS (trillion operations per second) INT8 (8-bit integer) NPU (neural processing unit) with 256 MiB of memory (vendor label "256 MB") shared with Linux. In FP32, the weights alone are 2,666,152 bytes (2.67 MB); in INT8 they are 666,538 bytes (0.67 MB). Week 8 reads this checkpoint, exports it to ONNX with a fixed batch-1 input, validates numerical equivalence, quantizes it with dynamic and static post-training quantization, and benchmarks accuracy, size, and latency. In Week 9, TPU-MLIR compiles the FP32 ONNX model for the CV18xx/SG2002 path (`--processor cv181x`) to an INT8 `.cvimodel` loaded by `cviruntime` on the board. Keeping the graph simple — Conv, ReLU, MaxPool, Flatten, Linear, with Dropout inactive in `eval()` — reduces compilation risk later.

---

## 10. Source list

See `references.md` for the full annotated list. Core sources used in this guide:

- PyTorch documentation — `torch.nn.Conv2d`, `torch.nn.MaxPool2d`, `torch.utils.data.DataLoader`, saving/loading models, reproducibility notes.
- PyTorch CIFAR-10 tutorial and torchvision `CIFAR10` dataset documentation.
- Stanford CS231n notes — convolutional networks, stride/padding arithmetic, pooling.
- Krizhevsky (2009), *Learning Multiple Layers of Features from Tiny Images* — the CIFAR-10 dataset.
- LeCun et al. (1998), *Gradient-Based Learning Applied to Document Recognition* — LeNet, the archetypal CNN.
- Krizhevsky et al. (2012), *ImageNet Classification with Deep Convolutional Neural Networks* — AlexNet.
- He et al. (2016), *Deep Residual Learning for Image Recognition* — ResNet.
- scikit-learn documentation — `confusion_matrix`, `classification_report`, `accuracy_score`.
