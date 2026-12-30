---
marp: true
theme: week08
paginate: true
size: 16:9
footer: From Scratch to Edge AI · Week 6 · Session 1
---

<!-- _class: lead -->

# Seeing with numbers

## Week 6 · Session 1 — Computer Vision and Convolutional Neural Networks (CNNs)

105 minutes · Laptop or Colab · No board needed

> **Week 6 takeaway:** A CNN learns compact, reusable feature detectors and composes them layer by layer into a hierarchy that maps pixels to class scores.

<!--
Speaker notes (0:00–0:01:30). Welcome everyone. Week 5 gave us PyTorch tensors and training loops; Week 6 applies them to images. Read the Week 6 takeaway twice, slowly, and say that Session 1 builds concepts and shapes while Session 2 trains and evaluates the 666,538-parameter CIFAR-10 CNN. No board is needed today.
-->

---

## Where we are: from pixels to an edge-ready classifier

| Week | Question | What you build |
|---|---|---|
| 4 | How does a neuron learn? | A NumPy neural network |
| 5 | How do I train in PyTorch? | An MNIST classifier |
| **6 (now)** | How do I see with a network? | A CIFAR-10 CNN trained from scratch |
| 7 | Why edge AI? | The SG2002 memory and compute budget |
| 8 | How do I shrink it? | ONNX (Open Neural Network Exchange) export; INT8 (8-bit integer) quantization |

- Session 1 builds the **concepts and architecture**; Session 2 trains and evaluates the **666,538-parameter CNN**.
- The checkpoint you produce in Session 2 is the model Week 8 optimizes for the LicheeRV Nano's NPU (neural processing unit), rated at 1 TOPS (trillion operations per second).

<!--
Speaker notes (0:01:30–0:03:30). Walk the pipeline from Week 4 to Week 8. Emphasise that Week 6 keeps the PyTorch training loop from Week 5 but changes the input to 32x32 colour photographs and the architecture to a CNN. The saved checkpoint becomes the input to Week 8's optimization lab.
-->

---

## Session 1 at a glance

**By the end of this session you can:**

- **LO1** — Represent an image as a numeric array or tensor: pixels, colour and grayscale, height/width/channel layouts, normalization.
- **LO2** — Explain why a fully connected network is inefficient for images, and how locality, weight sharing, and hierarchy help.
- **LO3** — Explain convolution, filters, stride, and padding; compute output sizes and convolution parameter counts.
- **LO4** — Explain pooling, flattening, and the fully connected head; trace shapes through a CNN.

**Agenda:** Welcome 6 min → Computer vision 9 → Images as tensors 15.5 → Multilayer perceptrons (MLPs) and convolution 14.5 → **Break at 0:45 (10 min)** → Parameters to CIFAR CNN 19 → Checkpoint and misconceptions 19 → Wrap-up 12 — total 105 minutes

> Session 2 turns this architecture into a trained, evaluated, saved model.

<!--
Speaker notes (0:03:30–0:06). Walk the four objectives quickly. Mention the break at 0:45 and the checkpoint at 1:14. Say that Session 2 turns every shape into a measurement.
-->

---

## What is computer vision?

**Computer vision** turns pixels into meaning: a label, a box, a mask, or a decision. **Image processing** changes an image and returns another image; computer vision interprets it.

<img src="figures/computer_vision_overview.png" alt="Computer vision pipeline: capture an RGB image, read height times width times three numbers, learn visual features, and make a prediction; examples of classification, object detection, and semantic segmentation; application areas including autonomous vehicles, medical imaging, industrial inspection, robotics, security, and agriculture" style="width: auto; max-height: 430px;">

<!--
Speaker notes (0:06–0:08:30). Define computer vision and contrast it with image processing. Walk the four-step pipeline in the diagram: capture, read the numbers, learn features, predict. Point out the three task examples along the middle row; they reappear on the next slide.
-->

---

## The main vision tasks

| Task | Output | Example question |
|---|---|---|
| **Image classification** | one class label (or probability per class) | "Which of the ten classes does this picture belong to?" |
| **Object detection** | bounding boxes + class labels | "Where are pedestrians and vehicles located?" |
| **Semantic segmentation** | one class label per pixel | "Which pixels form the road, sky, or tree?" |
| **Instance segmentation** | a separate mask per object instance | "Which pixels belong to each individual car?" |
| **OCR** | characters, words, or structured text | "What text appears on this receipt?" |
| **Face recognition** | identity or "unknown" | "Whose face is this, if anyone?" |

- CIFAR-10, this week's project, is **image classification**: one image in, one of ten labels out.
- The task determines the output shape, the loss, and the metric. Ask: *what exactly is the output?*

<!--
Speaker notes (0:08:30–0:11:30). Go down the table and ask students to name the output for each task. Emphasise that classification is the simplest output format and that detection and segmentation add spatial outputs. Note that the loss and metric follow the task shape.
-->

---

## Applications, and why deep learning changed vision

| Domain | What the model provides | What the system must handle |
|---|---|---|
| Autonomous vehicles | lanes, signs, pedestrians, vehicles | real-time latency, rare hazards |
| Medical imaging | tumour flags, organ masks, cell counts | false-negative cost, human review |
| Industrial inspection | scratches, missing parts, misassembly | lighting variation, false rejects |
| Robotics | object recognition, grasp points | occlusion, pose change |
| Security | intrusion detection, face matching | privacy, consent, spoofing |
| Agriculture | disease labels, crop counts, yield estimates | field conditions, class imbalance |

- Earlier vision systems depended on handcrafted features built per problem. CNNs **learn a hierarchy**: edges and colours → textures and parts → objects and scenes.
- One architecture transfers across domains when it is trained or adapted with appropriate data.

<!--
Speaker notes (0:11:30–0:15). Give one concrete example per row, then ask students to weigh a false alarm against a missed case in medical screening and introduce asymmetric costs. Explain the learned hierarchy and caution that domain adaptation still matters.
-->

---

## An image is a grid of numbers

<img src="figures/sample_image.jpg" alt="A 256 by 256 colour photograph of a yellow airplane on grass under a blue sky, used throughout the module as a held-out test image" style="width: 300px; float: right; margin: 4px 0 12px 28px;">

- A **pixel** is one cell in a grid. A colour pixel stores **red, green, blue (RGB)** intensities, usually 0–255 (`uint8`).
- This image is **256 × 256** with 3 channels: `256 × 256 × 3 = 196,608` numbers.
- Pillow reports `(width, height)`; NumPy shape is `(height, width, channels)`.
- Pixel at row 105, column 170: `[75, 145, 231]` — a light blue.
- Same data, different layout: `(H, W, C)` → `(3, H, W)`.

> "Seeing" starts with numbers, not semantics. The network must learn which arrangements of numbers mean an edge, a wing, or a cat.

<!--
Speaker notes (0:15–0:18). Hold up the sample image and ask what it is and what numbers a computer receives. Walk the shape, dtype, and pixel value. Warn about Pillow's width-first size versus NumPy's height-first shape. If time allows, run Demo 1's loading cell to show the 16x16 pixel patch.
-->

---

## Colour, grayscale, resize, and crop

- **RGB → grayscale** (`convert("L")`): `(H, W, 3) → (H, W)`. It throws away colour; choose it only when colour is irrelevant.
- **Resize** changes the grid so every input has a fixed size: a classifier needs the same `H × W` for every image.
- **Crop** selects a rectangle with corner coordinates `(left, upper, right, lower)` — not `(x, y, width, height)`.

```python
gray = image.convert("L")                 # (256, 256)
small = image.resize((128, 96))           # array (96, 128, 3)
patch = image.crop((40, 32, 216, 208))    # (176, 176, 3)
```

- Resize with a smooth filter (`LANCZOS`) for display; for training, random crops create variation without changing labels.
- Different tasks need different preprocessing: colour matters for traffic lights, not always for scratch inspection.

<!--
Speaker notes (0:18–0:21). Explain grayscale as a task-dependent choice, not a default. Read the three code lines aloud: note the resize tuple is width-height while the array shape is height-width. Explain crop corner coordinates with the 176 result. Connect random cropping to augmentation in Session 2.
-->

---

## HWC, CHW, and NCHW

- NumPy and Pillow use **HWC** `(height, width, channels)`; PyTorch `Conv2d` wants **CHW** and a mini-batch → **NCHW** `(batch, channels, height, width)`.
- HWC → CHW is an axis **transpose** (`transpose(2, 0, 1)`), not a flattening; add the batch axis with `.unsqueeze(0)`.

<img src="figures/image_tensor_representation.png" alt="An RGB image shown as three separate 4 by 4 colour-channel grids; below, the same image as HWC shape 4,4,3, CHW shape 3,4,4, and NCHW shape N,3,4,4 with arrows showing the axis reorder" style="width: auto; max-height: 370px;">

<!--
Speaker notes (0:21–0:24). Use the diagram to show that an RGB image is three stacked 2-D grids. Explain transpose versus flatten: the same values, reordered axes. Stress that Conv2d always expects NCHW and that a missing batch axis is the most common beginner error.
-->

---

## Normalization: fixed statistics, used everywhere

```text
pixels: uint8 in [0, 255]
ToTensor():  float32 / 255  →  [0, 1],  HWC → CHW
Normalize:   (x - mean) / std,  per channel
```

- CIFAR-10 training statistics: `mean = (0.4914, 0.4822, 0.4465)`, `std = (0.2470, 0.2435, 0.2616)`.
- These are **dataset** constants, not per-image statistics. They must be identical at training and inference.
- For `sample_image.jpg`, normalized values range from about **−1.99 to +2.12** — outside `[0, 1]` is expected.
- Never compute normalization from the test set: that leaks evaluation information.
- To display a normalized tensor, reverse the transform (`x × std + mean`, clip to `[0, 1]`).

<!--
Speaker notes (0:24–0:27:30). Explain the two steps: scale to zero-one, then standardize per channel. Emphasise dataset constants and the silent failure when training and inference disagree. Ask why normalizing with test statistics is leakage.
-->

---

## The image pipeline: five steps and common slips

```python
image = Image.open(path).convert("RGB")           # 1. open, force 3 channels
image = image.resize((32, 32))                     # 2. fixed input size
tensor = transforms.ToTensor()(image)              # 3. uint8 → float32, HWC → CHW
tensor = transforms.Normalize(mean, std)(tensor)   # 4. fixed dataset statistics
batch = tensor.unsqueeze(0).to(device)             # 5. add batch axis, move to device
```

| Slip | Symptom | Fix |
|---|---|---|
| Width/height swapped | distorted crops or shapes | print shapes; NumPy is H-first |
| HWC fed to `Conv2d` | shape error or nonsense channels | `ToTensor()` or `.permute(2, 0, 1)` |
| No batch dimension | "expected 4-D input" | `.unsqueeze(0)` |
| Divided by 255 twice | tiny activations, poor training | check min/max after every transform |
| Different normalization at inference | silent accuracy drop | save mean/std with the model |

<!--
Speaker notes (0:27:30–0:30:30). Read the five steps as a checklist. Use the table for the common slips; ask students which slip is most dangerous and why (different normalization at inference, because nothing crashes). Recommend printing shape, dtype, min, max, device before debugging the model.
-->

---

## Why plain MLPs are inefficient for images

- Flattening `3 × 32 × 32` gives **3,072** inputs; a 512-neuron hidden layer needs `3,072 × 512 + 512 = 1,573,376` weights (a `3,072 → 512 → 10` MLP has **1,578,506** parameters).
- At 224×224 the same first layer would need **≈ 77 million** weights.
- Flattening destroys 2-D neighbourhoods. CNNs build in **locality**, **weight sharing**, and **hierarchy**.

<img src="figures/mlp_vs_cnn.png" alt="Comparison of an MLP that flattens a 3 by 32 by 32 image and connects every value to every neuron with a CNN that slides one 3 by 3 filter across the image and reuses its weights; the MLP has 1,578,506 parameters, the first CNN layer has 896" style="width: auto; max-height: 300px;">

<!--
Speaker notes (0:30:30–0:35). Do the parameter arithmetic live: 3,072 times 512 plus 512 equals 1,573,376. Ask what the MLP loses when it flattens: spatial arrangement. Introduce locality, weight sharing, hierarchy. Caution that a CNN is not automatically more accurate; it is a better inductive fit and far more parameter-efficient here.
-->

---

## Convolution: a small filter slides across the image

- A **filter** (kernel) is a small grid of weights. At each position, multiply filter × patch, sum the products, write one number.
- The result is a **feature map**: one number per window position. Many filters give many channels.
- PyTorch `Conv2d` computes cross-correlation (no kernel flip); deep-learning courses call it convolution.

<img src="figures/convolution_operation.png" alt="A 5 by 5 input, a 3 by 3 vertical-edge filter, and the resulting 3 by 3 feature map; the highlighted centre cell is computed from the centre patch as 1,0,-1 plus 1,0,-2 plus 2,0,-3 = -2" style="width: auto; max-height: 310px;">

<!--
Speaker notes (0:35–0:38). Walk the diagram: the orange 3x3 window moves over the 5x5 input, each window produces one number. Emphasise that filter weights are learnable and that a feature map is an activation map, not a probability. Note the cross-correlation terminology.
-->

---

## Worked example: one convolution by hand

Input 5×5, vertical-edge filter 3×3, stride 1, padding 0 → output 3×3.

| | col 0 | col 1 | col 2 |
|---|---:|---:|---:|
| row 0 | 0 | 0 | 0 |
| row 1 | −2 | **−2** | 3 |
| row 2 | 0 | −3 | 0 |

Centre patch `[[1,3,1],[1,0,2],[2,1,3]]` × filter `[[1,0,−1],[1,0,−1],[1,0,−1]]`:
`(1−1) + (1−2) + (2−3) = −2`.

<img src="figures/manual_convolution.png" alt="Heatmaps of the 5 by 5 input, the 3 by 3 vertical-edge filter, and the resulting 3 by 3 feature map" style="width: 650px; margin-top: 4px;">

<!--
Speaker notes (0:38–0:41). Work the centre cell aloud: list the three row contributions. Then show the full output grid and compare with PyTorch. Ask students to compute the top-left cell (0) and bottom-right cell (0) before revealing. Stress that this hand calculation matches F.conv2d because both use the same unflipped convention.
-->

---

## Stride, padding, and the output-size formula

```text
output = floor((input + 2 × padding − kernel) / stride) + 1
```

| Input | Kernel | Padding | Stride | Output |
|---:|---:|---:|---:|---:|
| 32 | 3 | 1 | 1 | **32** |
| 32 | 3 | 0 | 1 | **30** |
| 32 | 3 | 1 | 2 | **16** |
| 32 | 5 | 2 | 1 | **32** |
| 64 | 3 | 1 | 2 | **32** |

- **Padding** adds zeros around the border; `padding=1` with a 3×3 kernel keeps the size at stride 1.
- **Stride** is the step between windows; stride 2 roughly halves the size.
- The same formula applies to height and width; PyTorch uses `floor`.

> Check: `(32 + 2×1 − 3) // 1 + 1 = 32`.

<!--
Speaker notes (0:41–0:45). Drill the four 32x32 examples. Ask which setting preserves size and which halves it. Explain that padding prevents border information from being seen fewer times and keeps spatial size manageable. Point to the 64x64 row: it returns 32, which prepares the checkpoint.
-->

---

## Counting convolution parameters

```text
Conv2d(Cin → Cout, k×k):   Cout × Cin × k × k + Cout
weight shape: (Cout, Cin, k, k)     bias shape: (Cout,)
```

| Layer | Weight shape | Parameters |
|---|---:|---:|
| Conv2d(3 → 32, 3×3) | 32 × 3 × 3 × 3 | 896 |
| Conv2d(32 → 64, 3×3) | 64 × 32 × 3 × 3 | 18,496 |
| Conv2d(64 → 128, 3×3) | 128 × 64 × 3 × 3 | 73,856 |

- One filter is reused at every position → parameters independent of image size.
- Compare: the MLP's first layer on 32×32 RGB needed **1,573,376** parameters; the first conv layer needs **896**.
- More output channels = more filters = more feature maps.

> A 3×3 filter on 3 input channels has `3 × 3 × 3 = 27` weights plus 1 bias for each output channel.

<!--
Speaker notes (0:55–0:58:30). Derive the formula: each output channel has Cin x k x k weights and one bias. Work 3 to 32: 32 times 3 times 9 plus 32 equals 896. Contrast with the 1.5-million-parameter MLP first layer. Ask students to compute 32 to 64 before showing 18,496.
-->

---

## Feature maps, receptive fields, and hierarchy

- A **feature map** is a 2-D activation grid for one filter: high means the pattern matched strongly there; it is **not** a probability.
- **Receptive field** grows with depth: two 3×3 convolutions cover 5×5, three cover 7×7. Early layers learn edges and colours; deep layers learn parts and objects.

<img src="figures/feature_maps.png" alt="Source-run CIFAR-10 CNN feature maps for the held-out airplane image: eight early 32 by 32 maps showing local edges and colour boundaries, and eight deeper 8 by 8 maps with lower resolution and more abstract responses" style="width: auto; max-height: 320px;">

<p class="note">Source-run visualisation; the Session 2 demo reproduces the same early/deep pattern on the re-executed model.</p>

<!--
Speaker notes (0:58:30–1:02:00). Define feature map and receptive field. Use the source-run diagram: early 32x32 maps preserve detail; deep 8x8 maps have more channels and larger receptive fields. Note that Session 2's re-executed demo produces the same structure. Warn that feature maps are diagnostic evidence, not a causal explanation or a class-localisation map.
-->

---

## Pooling: smaller maps, no parameters

- **Max pooling** keeps the strongest response in each window; **average pooling** keeps the mean.
- 2×2 window, stride 2: 4×4 → 2×2. **No learnable parameters.**
- Benefits: less computation and memory, larger effective receptive field, small shift tolerance.
- Cost: loses precise location; heavy pooling hurts detection and segmentation.

<img src="figures/max_pooling.png" alt="A 4 by 4 feature map max-pooled with 2 by 2 windows and stride 2 to 6,4,4,8; average pooling on the same windows gives 3.75,1.75,1.75,5.75; no parameters are learned" style="width: auto; max-height: 310px;">

<!--
Speaker notes (1:02:00–1:05:30). Work the 4x4 example: four quadrants, max and average values. Ask how many parameters pooling learns (zero). Discuss the trade-off: shift tolerance versus loss of exact location; mention detection and segmentation need less aggressive downsampling.
-->

---

## From feature maps to class scores

- **Feature extractor:** Conv → ReLU (rectified linear unit) → Pool; ReLU adds non-linearity, pooling shrinks the map.
- **Classification head:** Flatten → Linear → ReLU → Dropout → Linear → **logits**; softmax only at inference.

<img src="figures/cnn_architecture.png" alt="The CIFAR-10 CNN architecture: input 3 by 32 by 32, two conv blocks, max pools, a third conv block, flatten to 2,048, dense head of 256, and 10 output scores; 666,538 trainable parameters" style="width: auto; max-height: 390px;">

<!--
Speaker notes (1:05:30–1:09:30). Walk the table and diagram: feature extractor on the left, classification head on the right. Explain ReLU non-linearity, flatten, and logits. Stress that CrossEntropyLoss expects logits; softmax is only for readable probabilities at inference.
-->

---

<!-- _class: dense -->

## The CIFAR-10 CNN: shapes and 666,538 parameters

| Stage | Output shape | Parameters |
|---|---:|---:|
| input | 3 × 32 × 32 | — |
| Conv 3→32, 3×3, p=1 + ReLU | 32 × 32 × 32 | 896 |
| Conv 32→32, 3×3, p=1 + ReLU | 32 × 32 × 32 | 9,248 |
| MaxPool 2×2 | 32 × 16 × 16 | 0 |
| Conv 32→64, 3×3, p=1 + ReLU | 64 × 16 × 16 | 18,496 |
| Conv 64→64, 3×3, p=1 + ReLU | 64 × 16 × 16 | 36,928 |
| MaxPool 2×2 | 64 × 8 × 8 | 0 |
| Conv 64→128, 3×3, p=1 + ReLU | 128 × 8 × 8 | 73,856 |
| MaxPool 2×2 | 128 × 4 × 4 | 0 |
| Flatten | 2,048 | 0 |
| Linear 2,048→256 + ReLU + Dropout(0.4) | 256 | 524,544 |
| Linear 256→10 | 10 logits | 2,570 |
| **Total** | | **666,538** |

<p class="note">Dropout has no parameters and is active only in train mode. The classifier holds 527,114 of the 666,538 parameters (79.1%).</p>

<!--
Speaker notes (1:09:30–1:14:00). Read the trace: every conv with padding 1 preserves spatial size; each pool halves it; channels double twice, 32 to 64 to 128. Point out that the classifier holds 527,114 of the 666,538 parameters, about 79 percent, while the convolutions use the rest. This is the model Session 2 trains.
-->

---

## Checkpoint: shapes, parameters, and pooling

**1. Output size.** A 64×64 grayscale image passes through:
(a) `Conv2d(kernel_size=3, padding=1, stride=2)` — output spatial size?
(b) `Conv2d(kernel_size=5, padding=0, stride=1)` — output spatial size?

**2. Parameter count.** How many parameters (weights + bias) are in `Conv2d(32, 64, kernel_size=3, padding=1)`?

**3. Pooling.** Max-pool and average-pool this 4×4 map with 2×2 windows, stride 2:
`[[1,3,2,4],[5,6,1,0],[2,1,7,3],[4,0,5,8]]`
Give both 2×2 outputs. How many parameters does pooling learn?

**4. Why padding?** In one sentence: why does `padding=1` with a 3×3 kernel keep a 32×32 image at 32×32?

> Try it on paper first. Show the substitution, not just the answer.

<!--
Speaker notes (1:14:00–1:19:00). Give students about four minutes for parts 1-3 and one minute for part 4. Circulate; listen for unit/formula slips. Do not reveal answers until most students have attempted all parts.
-->

---

## Checkpoint: answers

**1. Output size**
- (a) `(64 + 2×1 − 3) // 2 + 1 = 63 // 2 + 1 = 31 + 1 = 32` → **32×32**.
- (b) `(64 + 0 − 5) // 1 + 1 = 60` → **60×60**.

**2. Parameters**
- `64 × 32 × 3 × 3 + 64 = 18,432 + 64 = 18,496`.

**3. Pooling**
- Max: `[[6, 4], [4, 8]]`; average: `[[3.75, 1.75], [1.75, 5.75]]`.
- Learnable parameters: **0** — pooling is a fixed reduction.

**4. Padding**
- Padding adds 1 zero on each side → 34×34 padded input; `(34 − 3) // 1 + 1 = 32`. It preserves size and keeps border information.

<!--
Speaker notes (1:19:00–1:23:30). Walk through each answer, matching the question numbering. For part 1a, stress that floor division of 63 by 2 is 31, then plus 1 gives 32. For part 2, remind bias. For part 4, connect to border information and the network's ability to keep the 32x32 grid through many layers.
-->

---

<!-- _class: dense -->

## Common misconceptions

| Myth | Reality |
|---|---|
| "A CNN is merely an MLP with a few extra layers." | A CNN constrains connectivity: local patches, shared weights, spatial hierarchy. That is why it is parameter-efficient for images. |
| "Engineers write the filters by hand." | Engineers design the layer structure; filter weights are learned by backpropagation. Early filters often resemble edges, but that is emergent. |
| "Pooling chooses which value to keep by learning weights." | Max and average pooling are fixed reductions with **zero** parameters. |
| "A feature map pinpoints the class or gives a probability." | A feature map is one filter's activation. It is neither calibrated confidence nor a class-localisation map. |
| "Feed CrossEntropyLoss softmax outputs." | The loss takes raw **logits** and performs log-softmax itself; softmax first is a bug. |
| "Extra pooling always helps." | Every pooling step removes location detail; aggressive pooling hurts detection, segmentation, and small objects. |

<!--
Speaker notes (1:23:30–1:33:00). Ask students to restate each myth in their own words before revealing the reality. Use the 666,538-parameter model as evidence for the first row. Emphasise that visualisations are diagnostic, not a causal explanation.
-->

---

## Key takeaways

- **Images are tensors:** `(H, W, C)` in NumPy → `(N, C, H, W)` in PyTorch; normalize with fixed training statistics.
- **Why CNNs:** flattening destroys 2-D structure and multiplies parameters; locality, weight sharing, and hierarchy fit images.
- **Convolution:** `output = floor((input + 2p − k) / s) + 1`; parameters `= Cout × Cin × k × k + Cout`.
- **Pooling:** fixed 2×2 reduction, zero parameters, loses precise location.
- **Architecture:** feature extractor (conv + ReLU + pool) → flatten → dense head → 10 logits (666,538 parameters here).
- **Discipline:** predict shapes before running code; inspect shape, dtype, range, device.

> **Week 6 takeaway:** A CNN learns compact, reusable feature detectors and composes them layer by layer into a hierarchy that maps pixels to class scores.

<!--
Speaker notes (1:33:00–1:38:30). Recite the takeaway with the class. Ask students to name one thing they can now compute that they could not at the start. Preview Session 2: every shape prediction becomes code and every number becomes a measurement.
-->

---

## Homework and next session

**Before Session 2**

- **Exercise 1 — Convolutions by hand (~20 min):** output-size formula, manual convolution, max/avg pooling, and the layer parameter table.
- **Exercise 2 — Build and count (~25 min):** implement `SmallCNN`, trace every shape, and compare its parameter count with an MLP baseline.
- **Install & verify:** `python -m pip install -r requirements.txt`; confirm PyTorch and torchvision import in the `coursevenv` kernel.
- **Read:** CS231n CNN notes, PyTorch CIFAR-10 tutorial, and torchvision CIFAR-10 docs in `references.md`.

**Next — Session 2 lab**

CIFAR-10 split 45,000 / 5,000 / 10,000 → train `CIFAR10CNN` for 8 epochs → test accuracy, confusion matrix, error analysis → filters and feature maps → save/load → inference on `sample_image.jpg` → export-ready checkpoint for Week 8.

<!--
Speaker notes (1:38:30–1:45:00). Assign Exercise 1 (about 20 minutes) and Exercise 2 (about 25 minutes) before Session 2. Ask students to verify the environment in the same kernel they will use in class. Preview Session 2's lab and the export-ready checkpoint that feeds Week 7 and Week 8.
-->
