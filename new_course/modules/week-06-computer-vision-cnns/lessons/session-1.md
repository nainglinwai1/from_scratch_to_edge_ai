# Week 6 · Session 1 — Seeing with numbers

| Field | Value |
|---|---|
| **Module** | Week 6 — Computer Vision & CNNs (From Scratch to Edge AI) |
| **Session** | 1 of 2 |
| **Duration** | 105 minutes (fits a 90–120 minute slot) |
| **Audience** | University students and hobbyists who completed Weeks 1–5 |
| **Prerequisites** | Weeks 1–5: Python, NumPy, scikit-learn metrics, neural-network basics, PyTorch tensors and training loops. No prior computer-vision knowledge is assumed. |
| **Materials** | Session 1 slides; `demos/week06_demo_1_images_and_convolution.ipynb`; `demos/assets/sample_image.jpg`; paper for the checkpoint. No board is needed. |
| **Learning objectives addressed** | LO1, LO2, LO3, LO4 (LO5–LO8 previewed in Session 2) |

> **Week 6 takeaway:** A CNN learns compact, reusable feature detectors and composes them layer by layer into a hierarchy that maps pixels to class scores.

## Session plan

| Time | Section | Content |
|---|---|---|
| 0:00–0:06 | 1. Welcome and roadmap | Week 4 → Week 8; the 666,538-parameter CIFAR-10 CNN; Session 1 and Session 2 roles. |
| 0:06–0:15 | 2. What computer vision is | Image processing versus computer vision; task families; applications; learned hierarchies. |
| 0:15–0:30:30 | 3. Images as tensors | Pixels, RGB and grayscale, resize and crop, HWC/CHW/NCHW, normalization, pipeline slips. |
| 0:30:30–0:45 | 4. Why MLPs fail; convolution | MLP parameter arithmetic; inductive biases; convolution mechanics; worked 5×5 example; stride, padding, output-size formula. |
| 0:45–0:55 | Break | — |
| 0:55–1:14 | 5. Parameters, maps, pooling, architecture | Convolution parameter counts; feature maps and receptive fields; pooling; ReLU, flatten, dense head; full layer trace with 666,538 parameters. |
| 1:14–1:33 | 6. Checkpoint and misconceptions | Output-size and parameter arithmetic; pooling values; padding explanation; myth corrections. |
| 1:33–1:45 | 7. Wrap-up | Key takeaways; Exercise 1 and Exercise 2; Session 2 preview. |

## 1. Welcome and roadmap

Week 5 moved your neural networks into PyTorch and trained a classifier on 28×28 digit images. This week keeps the training-loop ideas but changes the input to **32×32 colour photographs** and the architecture to a **convolutional neural network (CNN)**.

Session 1 builds the concepts and the shape arithmetic. Session 2 trains the model on CIFAR-10, evaluates it on a held-out test set, inspects its mistakes, and saves a checkpoint. That checkpoint is not merely a course artefact: Week 7 explains why a 666,538-parameter model matters on a 1 TOPS (trillion operations per second) neural processing unit (NPU) with 256 MiB of shared memory, and Week 8 exports the checkpoint to ONNX (Open Neural Network Exchange), quantizes it to INT8 (8-bit integer), and benchmarks it.

By the end of today you should be able to read a CNN diagram and predict its tensor shapes, count its parameters, and explain why its design fits images better than a fully connected network. The model we are aiming at has **666,538 trainable parameters**; you will see where every one of them comes from.

## 2. What computer vision is (0:06–0:15)

### 2.1 Changing an image versus understanding it

**Computer vision** is the discipline concerned with deriving useful information from images and video. The output is meaning: a class label, a bounding box, a pixel mask, a measurement, or a decision.

It is useful to separate three related activities:

| Activity | Typical question | Output |
|---|---|---|
| Image processing | "What needs cleaning up in this image?" | Another image: blurred, denoised, cropped, rotated |
| Computer vision | "What is going on in this scene?" | A label, box, mask, or number |
| Deep learning for vision | "Can a model learn the pixel-to-meaning mapping from examples?" | A trained model |

Blurring a photograph is image processing. Deciding that the photograph contains an airplane is computer vision. A deep network changes the second task because we no longer write edge and texture detectors by hand; we show the network labelled examples and it learns the mapping.

### 2.2 The main task families

The task fixes the output shape, the loss, and the evaluation metric. When someone says "we need computer vision", ask what the output is.

| Task | Output | Example question |
|---|---|---|
| Image classification | One class label, or one probability per class | "Which of the ten classes does this picture belong to?" |
| Object detection | Bounding boxes plus class labels | "Where are pedestrians and vehicles located?" |
| Semantic segmentation | One class label per pixel | "Which pixels form the road, sky, or tree?" |
| Instance segmentation | A separate mask per object instance | "Which pixels belong to each individual car?" |
| OCR (optical character recognition) | Characters, words, or structured text | "What text appears on this receipt?" |
| Face recognition | Identity or "unknown" | "Whose face is this, if anyone?" |

CIFAR-10, our project, is classification: one image in, one of ten labels out.

### 2.3 Applications and why deep learning changed vision

Vision models appear in autonomous vehicles (lanes, signs, pedestrians), medical imaging (tumour flags, organ masks, cell counts), industrial inspection (scratches, missing parts), robotics (objects and grasp points), security (intrusion, face matching), and agriculture (disease labels, crop counts). In every case the model is part of a larger system. A medical screening model may rank images for a radiologist, and the cost of a missed tumour (a false negative) is usually higher than the cost of a false alarm. The system must handle lighting, rare classes, privacy, latency, and human review.

Earlier systems relied on handcrafted descriptors tailored to each problem: edges, corners, colour histograms. A CNN learns a **hierarchy**:

- early layers respond to edges, colour boundaries, and simple textures;
- middle layers combine them into textures, corners, and parts;
- deeper layers represent objects and scenes.

That learned hierarchy is why one architecture can be reused across crops, circuit boards, and road scenes, provided it is trained or adapted with suitable data.

## 3. Images as tensors (0:15–0:30:30)

### 3.1 Pixels, channels, and shapes

A digital image is a rectangular grid of **pixels**. A grayscale pixel stores one intensity, usually 0–255. A colour pixel stores three: red, green, and blue (RGB). A **channel** is one complete grid for one colour component.

The module's sample image `sample_image.jpg` is 256×256, RGB. In NumPy its shape is `(256, 256, 3)` and its dtype is `uint8`. It contains

```text
256 × 256 × 3 = 196,608 numbers
```

Pillow reports `(width, height)`; NumPy shape is `(height, width, channels)`. This order mismatch is a classic bug source. The pixel at row 105, column 170 is `[75, 145, 231]`: a light blue. "Seeing" starts with numbers, not semantics.

### 3.2 Colour, grayscale, resize, crop

- `image.convert("L")` produces a grayscale image with shape `(H, W)`: the channel axis disappears. Colour is discarded, so use grayscale only when colour is irrelevant.
- `image.resize((width, height))` changes the grid. A classifier needs every input at the same resolution, so CIFAR-10 uses 32×32. Resizing the 256×256 sample to `(128, 96)` gives an array of shape `(96, 128, 3)`.
- `image.crop((left, upper, right, lower))` selects a rectangle without resampling. Cropping `(40, 32, 216, 208)` gives 176×176.

### 3.3 HWC, CHW, and NCHW

NumPy, Pillow, and Matplotlib use **HWC**: `(height, width, channels)`. PyTorch convolution layers expect **CHW**: `(channels, height, width)`. A mini-batch adds the batch axis: **NCHW**, `(N, C, H, W)`.

HWC → CHW is an axis **permutation**, not a flattening: the same numbers, reordered.

```python
chw = hwc.transpose(2, 0, 1)          # NumPy: (H, W, C) -> (C, H, W)
batch = chw_tensor.unsqueeze(0)       # (1, C, H, W)
```

`transforms.ToTensor()` converts `uint8` to `float32`, divides by 255, and moves channels first. For a single image, `.unsqueeze(0)` adds the batch dimension; `Conv2d` always expects four dimensions, even when `N = 1`.

### 3.4 Normalization

Training behaves better when the inputs occupy a compact, roughly centred range. Two steps are common:

1. Scale pixels to `[0, 1]` (done by `ToTensor`).
2. Standardize each channel with fixed dataset statistics:

```text
x_normalized = (x - mean) / std
mean = (0.4914, 0.4822, 0.4465)
std  = (0.2470, 0.2435, 0.2616)
```

These are CIFAR-10 training constants, not per-image values. For `sample_image.jpg`, normalized values range from about −1.99 to +2.12; values outside `[0, 1]` are expected. The same constants must be used at inference, and they must never be estimated from the test set: that leaks evaluation information. To display a normalized tensor, reverse the transform and clip to `[0, 1]`.

### 3.5 The five-step pipeline

```python
image = Image.open(path).convert("RGB")           # 1. open, force 3 channels
image = image.resize((32, 32))                     # 2. fixed input size
tensor = transforms.ToTensor()(image)              # 3. uint8 -> float32, HWC -> CHW
tensor = transforms.Normalize(mean, std)(tensor)   # 4. fixed dataset statistics
batch = tensor.unsqueeze(0).to(device)             # 5. add batch axis, move to device
```

Common slips:

| Slip | Symptom | Fix |
|---|---|---|
| Width/height swapped | distorted crops or shapes | print shapes; NumPy is H-first |
| HWC fed to `Conv2d` | shape error or nonsense channels | `ToTensor()` or `.permute(2, 0, 1)` |
| No batch dimension | "expected 4-D input" | `.unsqueeze(0)` |
| Divided by 255 twice | tiny activations, poor training | inspect min/max after every transform |
| Different normalization at inference | silent accuracy drop | save mean/std with the model |

Check an input's `shape`, `dtype`, `min`, `max`, and `device` before changing model code.

## 4. Why MLPs fail, and how convolution helps (0:30:30–0:45)

### 4.1 The cost of flattening

Flatten a 3×32×32 image and you have 3,072 inputs. A single hidden layer of 512 neurons needs

```text
3,072 × 512 + 512 = 1,573,376 weights
```

Adding an output layer of 10 gives a total of `1,573,376 + 512 × 10 + 10 = 1,578,506` parameters. At 224×224 RGB, the same first layer would need

```text
3 × 224 × 224 × 512 + 512 ≈ 77 million weights
```

The cost is large, but the deeper problem is conceptual: flattening destroys the two-dimensional arrangement. Pixels that were neighbours become unrelated vector positions, and the network must learn from scratch that they belong together.

A CNN builds in three **inductive biases**:

- **locality** — each neuron sees a small patch of the previous layer;
- **weight sharing** — one small filter is reused at every spatial position;
- **hierarchy** — simple patterns are combined into more complex ones by stacking layers.

These constraints match the structure of images. The 1,578,506-parameter MLP baseline has about 2.37× as many parameters as the 666,538-parameter CIFAR-10 CNN, and the CNN's first convolution layer needs only 896 parameters instead of 1.57 million.

### 4.2 Convolution mechanics

A **filter** (or kernel) is a small grid of learnable weights, typically 3×3. At each position:

1. Place the filter over a patch of the input.
2. Multiply each filter weight by the corresponding value.
3. Sum all products.
4. Write the single number into the **feature map**.
5. Move the filter to the next patch and continue until every position has a value.

The output is a feature map with one number per window position. A layer with 32 filters produces 32 feature maps (32 output channels). Deep-learning libraries call this operation convolution, but PyTorch's `Conv2d` computes **cross-correlation** (it does not flip the kernel). Our arithmetic uses the same convention, so it matches PyTorch exactly.

### 4.3 A worked example

Take the 5×5 input below, a 3×3 vertical-edge filter, stride 1, and no padding.

```text
Input                Filter
1 2 0 1 2            1  0 -1
0 1 3 1 0            1  0 -1
2 1 0 2 1            1  0 -1
0 2 1 3 0
1 0 2 1 2
```

The top-left output uses rows 1–3 and columns 1–3:

```text
1·1 + 2·0 + 0·(-1) + 0·1 + 1·0 + 3·(-1) + 2·1 + 1·0 + 0·(-1) = 0
```

The centre output uses the patch `[[1, 3, 1], [1, 0, 2], [2, 1, 3]]`:

```text
(1 - 1) + (1 - 2) + (2 - 3) = -2
```

Sliding over all nine positions gives the 3×3 feature map:

```text
 0   0  0
-2  -2  3
 0  -3  0
```

With positive weights on the left column and negative weights on the right, the kernel reacts to vertical brightness steps. In a CNN, these nine numbers are learned by backpropagation; here we chose them by hand to build intuition.

### 4.4 Stride, padding, and output size

For one spatial dimension:

```text
output = floor((input + 2 × padding − kernel) / stride) + 1
```

| Input | Kernel | Padding | Stride | Output |
|---:|---:|---:|---:|---:|
| 32 | 3 | 1 | 1 | 32 |
| 32 | 3 | 0 | 1 | 30 |
| 32 | 3 | 1 | 2 | 16 |
| 32 | 5 | 2 | 1 | 32 |
| 64 | 3 | 1 | 2 | 32 |

- **Padding** adds zeros around the border. `padding=1` with a 3×3 kernel keeps the spatial size when stride is 1 and lets border pixels participate as often as centre pixels.
- **Stride** is the step between windows. Stride 2 roughly halves each dimension.
- The same formula applies to height and width.

Let us check the four main cases:

```text
(32 + 2×1 − 3) // 1 + 1 = 32
(32 + 2×0 − 3) // 1 + 1 = 30
(32 + 2×1 − 3) // 2 + 1 = 31 // 2 + 1 = 16
(32 + 2×2 − 5) // 1 + 1 = 32
```

## 5. Parameters, feature maps, pooling, and architecture (0:55–1:14)

### 5.1 Counting convolution parameters

For a convolution with `Cin` input channels, `Cout` output channels, and a `k × k` kernel:

```text
parameters = Cout × Cin × k × k + Cout
weight shape = (Cout, Cin, k, k)
bias shape   = (Cout,)
```

| Layer | Weight shape | Parameters |
|---|---:|---:|
| `Conv2d(3 → 32, 3×3)` | 32 × 3 × 3 × 3 | 896 |
| `Conv2d(32 → 64, 3×3)` | 64 × 32 × 3 × 3 | 18,496 |
| `Conv2d(64 → 128, 3×3)` | 128 × 64 × 3 × 3 | 73,856 |

Check the first layer: `32 × 3 × 9 = 864` weights plus 32 biases = 896. The parameter count does not depend on the image height or width because the same filter is reused at every position. More output channels means more filters and more feature maps.

### 5.2 Feature maps, receptive fields, hierarchy

A **feature map** is a two-dimensional activation grid for one filter. A high value means "this filter's pattern produced a strong response here". It is **not** a class probability and not a localisation map.

The **receptive field** is the region of the input that can affect one activation:

- two stacked 3×3 convolutions cover 5×5 of the input;
- three cover 7×7;
- pooling enlarges the effective receptive field further.

Early maps (for example 32 channels at 32×32) keep high spatial resolution and respond to local edges and colour boundaries. Deeper maps (for example 128 channels at 8×8) have lower resolution but more channels, and each cell combines evidence from a larger region. This resolution-down, channel-up shift is the core CNN hierarchy.

### 5.3 Pooling

**Max pooling** keeps the largest value in each window; **average pooling** keeps the mean. For a 4×4 map with 2×2 windows and stride 2:

```text
Input                 Max pool          Average pool
1 3 | 2 4             6 4               3.75 1.75
5 6 | 1 0             4 8               1.75 5.75
----+----
2 1 | 7 3
4 0 | 5 8
```

Pooling has **no learnable parameters**; it is a fixed reduction. Benefits: less computation and memory, a larger effective receptive field, and small tolerance to shifts. Cost: it discards precise location, which hurts detection and segmentation if used too aggressively.

### 5.4 From feature maps to class scores

A CNN classifier has two parts:

```text
FEATURE EXTRACTOR                          CLASSIFICATION HEAD
Input → [Conv → ReLU → Pool] × n → Flatten → Linear → ReLU → Dropout → Linear → logits
```

- **ReLU** (`max(0, x)`) adds the non-linearity that lets stacked layers learn complex boundaries.
- **Flatten** unrolls a `C × H × W` block into a fixed-length vector. For the CIFAR-10 CNN: `128 × 4 × 4 = 2,048`.
- **Linear** layers combine the features into class scores. The final layer returns **logits** (raw scores).
- **Softmax** converts logits to probabilities at inference. Pass raw logits to `nn.CrossEntropyLoss`; it performs log-softmax itself, so applying softmax beforehand is a bug.

### 5.5 The CIFAR-10 CNN layer by layer

| Stage | Output shape | Parameters |
|---|---:|---:|
| input | 3 × 32 × 32 | — |
| Conv 3→32, 3×3, padding=1 + ReLU | 32 × 32 × 32 | 896 |
| Conv 32→32, 3×3, padding=1 + ReLU | 32 × 32 × 32 | 9,248 |
| MaxPool 2×2 | 32 × 16 × 16 | 0 |
| Conv 32→64, 3×3, padding=1 + ReLU | 64 × 16 × 16 | 18,496 |
| Conv 64→64, 3×3, padding=1 + ReLU | 64 × 16 × 16 | 36,928 |
| MaxPool 2×2 | 64 × 8 × 8 | 0 |
| Conv 64→128, 3×3, padding=1 + ReLU | 128 × 8 × 8 | 73,856 |
| MaxPool 2×2 | 128 × 4 × 4 | 0 |
| Flatten | 2,048 | 0 |
| Linear 2,048→256 + ReLU + Dropout(0.4) | 256 | 524,544 |
| Linear 256→10 | 10 logits | 2,570 |
| **Total** | | **666,538** |

The classifier head holds `524,544 + 2,570 = 527,114` parameters, about **79.1%** of the total. The five convolutions hold the remaining 139,424. Dropout has no parameters and is active only in `train()` mode.

## 6. Checkpoint and misconceptions (1:14–1:33)

### 6.1 Checkpoint

Try these on paper before reading the answers:

1. A 64×64 grayscale image passes through (a) `Conv2d(kernel_size=3, padding=1, stride=2)` and (b) `Conv2d(kernel_size=5, padding=0, stride=1)`. What is the output spatial size in each case?
2. How many parameters are in `Conv2d(32, 64, kernel_size=3, padding=1)`?
3. Max-pool and average-pool `[[1,3,2,4],[5,6,1,0],[2,1,7,3],[4,0,5,8]]` with 2×2 windows and stride 2. How many parameters does pooling learn?
4. In one sentence, why does `padding=1` with a 3×3 kernel keep a 32×32 image at 32×32?

**Answers.**

1. (a) `(64 + 2×1 − 3) // 2 + 1 = 63 // 2 + 1 = 31 + 1 = 32` → **32×32**. (b) `(64 + 0 − 5) // 1 + 1 = 60` → **60×60**.
2. `64 × 32 × 3 × 3 + 64 = 18,432 + 64 = 18,496`.
3. Max: `[[6, 4], [4, 8]]`; average: `[[3.75, 1.75], [1.75, 5.75]]`. Learnable parameters: **0**.
4. Padding adds one zero on each side, so the padded input is 34×34; `(34 − 3) // 1 + 1 = 32`. It preserves the spatial size and keeps border information.

### 6.2 Common misconceptions

| Myth | Reality |
|---|---|
| "A CNN is just an MLP with extra layers." | A CNN constrains connectivity: local patches, shared weights, spatial hierarchy. That is why it is parameter-efficient for images. |
| "Engineers write the filters by hand." | Engineers design the layer structure; the filter weights are learned by backpropagation. Early filters often resemble edges, but that is emergent. |
| "Pooling chooses which value to keep by learning weights." | Max and average pooling are fixed reductions with no weights at all. |
| "A feature map pinpoints the class or gives a probability." | A feature map is one filter's activation. It is neither calibrated confidence nor a class-localisation map. |
| "Feed CrossEntropyLoss softmax outputs." | The loss takes raw logits and performs log-softmax itself; softmax first is a bug. |
| "Extra pooling always helps." | Every pooling step removes location detail; aggressive pooling hurts detection, segmentation, and small objects. |

## 7. Check your understanding

**Q1.** Distinguish image processing from computer vision, giving one example of each.

<details><summary>Show answer</summary>
Image processing transforms an image and returns another image, such as blurring or cropping. Computer vision interprets an image and returns meaning, such as the label "airplane". Blurring is image processing; classifying the photo as an airplane is computer vision.
</details>

**Q2.** Explain why a convolution uses so many fewer weights than a dense layer over the same image.

<details><summary>Show answer</summary>
A convolution reuses the same small filter at every spatial position, so its parameter count depends on channel counts and kernel size, not on the image area. A fully connected layer has a separate weight for every input–output pair. For 3×32×32 inputs and 512 hidden units, the MLP's first layer needs 1,573,376 parameters; a first 3×3 convolution from 3 to 32 channels needs 896.
</details>

**Q3.** A 64×64 image passes through `Conv2d(kernel_size=3, padding=1, stride=2)`. What is the output size? Show the substitution.

<details><summary>Show answer</summary>
`(64 + 2×1 − 3) // 2 + 1 = 63 // 2 + 1 = 31 + 1 = 32`, so the output is 32×32.
</details>

**Q4.** Contrast a feature map with a probability map, and explain why the distinction matters.

<details><summary>Show answer</summary>
A feature map is one filter's activation grid: a high value means the filter's pattern matched strongly at that location. It is not calibrated confidence in a class and is not a localisation map. Treating a bright feature map as "the model is 90% sure this is a cat" overstates what the visualisation proves. Probabilities come only from the final classifier plus softmax.
</details>

**Q5.** How many parameters does `Conv2d(16, 32, kernel_size=5, padding=2)` have?

<details><summary>Show answer</summary>
`32 × 16 × 5 × 5 + 32 = 32 × 16 × 25 + 32 = 12,800 + 32 = 12,832`.
</details>

**Q6.** Why does `padding=1` with a 3×3 kernel preserve a 32×32 input? What would happen without it?

<details><summary>Show answer</summary>
Padding adds one zero on each side, making the padded input 34×34; `(34 − 3) // 1 + 1 = 32`. Without padding, a 3×3 kernel at stride 1 shrinks the output to 30×30 and border pixels are seen fewer times than centre pixels, so information near the edges is lost.
</details>

## 8. Summary, homework, and preview

### Key ideas

- Images are numeric tensors: HWC in NumPy, NCHW in PyTorch, normalized with fixed training statistics.
- Flattening destroys 2-D structure and inflates parameter counts; CNNs add locality, weight sharing, and hierarchy.
- Convolution output size is `floor((input + 2p − k) / s) + 1`; convolution parameters are `Cout × Cin × k × k + Cout`.
- Pooling is fixed and parameter-free; it trades location for compactness and receptive field.
- The CIFAR-10 CNN has 666,538 parameters, of which 527,114 are in the classifier head.

### Homework

- **Exercise 1 — Convolutions by hand (~20 min):** output-size formula, manual convolution, max/avg pooling, and the layer parameter table.
- **Exercise 2 — Build and count (~25 min):** implement `SmallCNN`, trace every shape, and compare its parameter count with an MLP baseline.
- **Setup check:** install `requirements.txt`, confirm PyTorch and torchvision import in the `coursevenv` kernel.
- **Read:** CS231n CNN notes, the PyTorch CIFAR-10 tutorial, and the torchvision CIFAR-10 documentation in `references.md`.

### Preview: Session 2

Session 2 loads CIFAR-10 with a 45,000 / 5,000 / 10,000 train/validation/test split, trains `CIFAR10CNN` for 8 epochs, and evaluates it once on the 10,000-image test set. You will build a confusion matrix, inspect per-class metrics and confident errors, visualise learned filters and feature maps, save and reload the model, run inference on `sample_image.jpg`, and confirm the checkpoint is ready for Week 8.
