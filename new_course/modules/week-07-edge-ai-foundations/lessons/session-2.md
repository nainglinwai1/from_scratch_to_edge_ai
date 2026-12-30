# Week 7 · Session 2 — Thinking like an edge engineer: budgets, levers, and the pipeline

| Field | Value |
|---|---|
| **Module** | Week 7 — Edge AI & Hardware Foundations (From Scratch to Edge AI) |
| **Session** | 2 of 2 |
| **Duration** | 105 minutes (fits a 90–120 minute slot) |
| **Audience** | Learners who finished Session 1 and Weeks 1–6 (students and hobbyists) |
| **Prerequisites** | Session 1; Week 5 (PyTorch); Week 6 (CNNs); `exercises/exercise_1_cloud_vs_edge.ipynb`; no board needed |
| **Materials** | Session 2 slides; `demos/week07_demo_1_edge_budget.ipynb`; `demos/week07_demo_2_deployment_pipeline_checklist.ipynb`; `demos/artifacts/edge_budget_results.json`; `demos/artifacts/pipeline_readiness.json`; paper or notes |
| **Learning objectives addressed** | LO4, LO5, LO6, LO7, LO8 (LO1–LO3 revisited) |

> **Week 7 takeaway:** Edge AI trades a network round trip for a local computation budget: know which constraint binds — latency, bandwidth, privacy, power, memory, or compute — and check it with arithmetic.

## Session plan

| Time | Section | Content |
|---|---|---|
| 0:00–0:04 | 1. Recap and session map | From constraints to budgets; the four questions an edge engineer answers. |
| 0:04–0:25:30 | 2. Measuring a model | Parameter memory, FLOPs/MACs, latency/FPS, median/p95; Checkpoint 3. |
| 0:25:30–0:47 | 3. Resolution and the memory budget | Input resolution; 120 MiB working budget; activation estimates; Checkpoint 4. |
| 0:47–0:57 | Break | — |
| 0:57–1:15:30 | 4. Optimization levers | Quantization (dynamic/static PTQ/QAT), pruning, distillation, resolution; ordering and measurement; Checkpoint 4 answers. |
| 1:15:30–1:32 | 5. Operator compatibility and the pipeline | Fallback costs; readiness gates; PyTorch → ONNX → TPU-MLIR CV18xx → `.cvimodel` → `cviruntime`. |
| 1:32–1:40:30 | 6. Benchmark planning and the capstone brief | Protocol; deadline misses; LicheeRV Nano final-project brief and kit check. |
| 1:40:30–1:45 | 7. Assignment, wrap-up, preview | Feasibility brief (20 points); exercises; Week 8 preview. |

## 1. Recap and session map

Session 1 established why edge AI exists and what the SG2002 can do: a 1 TOPS INT8 NPU (BF16 supported), 256 MiB shared with Linux, a pin-selectable 1 GHz C906/A53 big core, a 700 MHz C906 coprocessor, an 8051 low-power core, 4-lane MIPI CSI, and Wi-Fi 6/BLE or 100M Ethernet variants. It also set the discipline: **ultra-low latency**, not zero; the Three Ls; and RAM, storage, power, and thermal limits.

Today an edge engineer answers four questions:

1. **Does it fit?** Model weights plus activations plus runtime plus OS must fit 256 MiB — for planning, a **120 MiB** working budget.
2. **Is it fast enough?** FLOPs, utilization, latency, and p95 must meet the frame or decision budget.
3. **What do we change?** Quantization, pruning, distillation, or resolution — chosen by which budget binds.
4. **How do we ship it?** PyTorch → ONNX → operator audit → calibration → TPU-MLIR → `.cvimodel` → `cviruntime`, with a fair benchmark and a kit that works.


## 2. Measuring a model

### 2.1 Parameters and weight memory

**Parameters** are a model's learned weights and biases; training fixes them and a saved model stores them. **Activations** are temporary tensors created while the model runs, so their footprint follows the input dimensions and batch size rather than the trained weights. Weight memory is:

```text
weight_bytes = parameters x bytes_per_parameter
FP32 = 4 bytes   FP16 = 2 bytes   INT8 = 1 byte
MB = bytes / 1,000,000        MiB = bytes / 1,048,576
```

| Model | Parameters | FP32 | FP16 | INT8 |
|---|---:|---:|---:|---:|
| TinyCNN (MNIST) | 105,866 | 423,464 B = 0.423 MB = 0.404 MiB | 0.212 MB = 0.202 MiB | 0.106 MB = 0.101 MiB |
| CIFAR10CNN | 666,538 | 2,666,152 B = 2.666 MB = 2.543 MiB | 1.333 MB = 1.271 MiB | 0.667 MB = 0.636 MiB |
| Detector-D (illustrative 30M) | 30,000,000 | 120,000,000 B = 120.000 MB = 114.441 MiB | 60.000 MB = 57.220 MiB | 30.000 MB = 28.610 MiB |

The decimal/binary gap matters: 120.000 MB is 114.441 MiB, because a MiB is 1,048,576 bytes rather than 1,000,000. A model file is slightly larger than raw weights (graph metadata, scales, names), but raw weight bytes are the first estimate.

### 2.2 FLOPs and MACs

A **MAC** (multiply–accumulate) computes `a × b + c`; **1 MAC = 2 FLOPs**. For a dense convolution with `Cin` input channels, `Cout` output channels, kernel `Kh × Kw`, and output `H × W`:

```text
MACs  = H x W x Cout x Cin x Kh x Kw
FLOPs = 2 x MACs
```

Bias additions are negligible in this estimate; bias parameters still count. For the course models:

- **TinyCNN:** conv1 `28×28×16×1×3×3 = 112,896` MACs; conv2 `14×14×32×16×3×3 = 903,168`; convolution total **1,016,064**; dense layers 100,992; total **1,117,056 MACs = 2,234,112 FLOPs = 2.234 MFLOPs**.
- **CIFAR10CNN:** conv layers 884,736 + 9,437,184 + 4,718,592 + 9,437,184 + 4,718,592 = **29,196,288 MACs**; dense layers 526,848; total **29,723,136 MACs = 59,446,272 FLOPs = 59.446 MFLOPs**.
- **Detector-D:** given 23.6 GMACs = **47.2 GFLOPs**.

The **peak floor** at 1 TOPS (`10^12` FLOPs/s) is `FLOPs / 10^12` seconds:

```text
TinyCNN:      2.234 x 10^6 / 10^12 s = 2.234 us
CIFAR10CNN:   59.446 x 10^6 / 10^12 s = 59.45 us = 0.0594 ms
Detector-D:   47.2 x 10^9 / 10^12 s  = 47.2 ms
```

At 50% utilization these double; at 25% they quadruple (Detector-D: 94.4 ms and 188.8 ms). FLOPs compare architectures; they do not predict latency. TinyCNN's 2.234 µs floor is negligible next to camera capture and overhead; Detector-D's 47.2 ms floor already exceeds a 30 FPS inference budget.

### 2.3 Latency, throughput, median, and p95

**Latency** measures the wall-clock cost of one forward pass at batch 1; **throughput in FPS** is its reciprocal, `1000 / latency_ms`, and ignores capture, preprocessing, and post-processing. A 30 FPS target is a **33.333 ms** frame period; with 8 ms of capture/pre/post overhead, the inference budget is **25.333 ms**.

A single timing proves nothing. Time many runs and report the **median** (the typical case) together with the **p95** (the 95th percentile: 95% of measurements fall at or below it, so 5% are slower). Example: a model with 24.0 ms median and 28.0 ms p95, plus 8 ms overhead, gives:

```text
median: 24.0 + 8.0 = 32.0 ms -> 1000 / 32.0 = 31.25 FPS  (meets 30)
p95:    28.0 + 8.0 = 36.0 ms -> 1000 / 36.0 = 27.78 FPS  (misses 30)
```

The median passes, the p95 misses. Real-time products fail on the tail, not the average.

### 2.4 Checkpoint 3 — estimate before you benchmark

1. CIFAR10CNN (666,538 parameters): FP32/INT8 weight bytes, MB, and MiB; total MACs/FLOPs; peak floor at 1 TOPS in µs.
2. TinyCNN (1,117,056 MACs): peak floor at 1 TOPS; time at 10% utilization.
3. A model has 24.0 ms median and 28.0 ms p95 inference, 8 ms overhead. What end-to-end FPS does each give, and which meets 30 FPS?

<details><summary>Show answer</summary>

1. (a) FP32: `666,538 × 4 = 2,666,152 B = 2.666 MB = 2.543 MiB`; INT8: `666,538 B = 0.667 MB = 0.636 MiB`. (b) 29,723,136 MACs → 59,446,272 FLOPs = 59.446 MFLOPs. (c) `59,446,272 / 10^12 = 59.45 µs = 0.0594 ms`.
2. `2,234,112 / 10^12 = 2.234 µs`; at 10% utilization `2.234 / 0.10 = 22.34 µs = 0.0223 ms`.
3. Median: 32.0 ms → 31.25 FPS (meets). p95: 36.0 ms → 27.78 FPS (misses).

</details>

## 3. Resolution and the memory budget

### 3.1 Input resolution is quadratic

Convolution work scales with the number of output positions, so halving both dimensions cuts pixel positions and convolution FLOPs by **4×**. For Detector-D, 640×640 → 320×320 moves 409,600 → 102,400 pixels and 47.2 → 11.8 GFLOPs:

| Resolution | Pixels | GFLOPs | Peak | 25% utilization | 50% utilization |
|---|---:|---:|---:|---:|---:|
| 640×640 | 409,600 | 47.2 | 47.2 ms | 188.8 ms | 94.4 ms |
| 320×320 | 102,400 | 11.8 | 11.8 ms | 47.2 ms | 23.6 ms |

At 30 FPS the inference budget is 25.333 ms. The 640×640 model misses even at 100%; the 320×320 model misses at 25% (47.2 ms) but fits at 50% (23.6 ms). Resolution buys headroom; high utilization and INT8 are still needed to turn it into speed. The risk is accuracy: small or distant objects lose pixels and may become undetectable.

### 3.2 A 256 MiB memory budget

The SG2002 shares 256 MiB with Linux. The planning budget is:

```text
256 MiB total
- 64 MiB OS + services
- 24 MiB runtime + driver + application
- 16 MiB camera + I/O buffers
- 32 MiB safety headroom
= 120 MiB working budget for weights + activations
```

We approximate peak activations as **2 × the largest feature map** — room for an input and an output buffer at that size — at the target precision: a first-order check, not a measured peak. The largest maps are 12,544 elements for TinyCNN (its first convolution produces 16×28×28; the second produces 32×14×14 = 6,272), 32,768 for CIFAR10CNN (32×32×32), and 3,276,800 for Detector-D (32×320×320).

| Model | Dtype | Weights | Activations | Total | Verdict (120 MiB) |
|---|---|---:|---:|---:|---|
| TinyCNN | INT8 | 0.101 | 0.024 | 0.125 MiB | Fits |
| TinyCNN | FP32 | 0.404 | 0.096 | 0.500 MiB | Fits |
| CIFAR10CNN | INT8 | 0.636 | 0.062 | 0.698 MiB | Fits |
| CIFAR10CNN | FP32 | 2.543 | 0.250 | 2.793 MiB | Fits |
| Detector-D | INT8 | 28.610 | 6.250 | 34.860 MiB | Fits |
| Detector-D | FP32 | 114.441 | 25.000 | 139.441 MiB | Over by 19.441 MiB |

Detector-D FP32 is the lesson: 114.441 MiB of weights look as if they fit, but 25.000 MiB of activations push the total to 139.441 MiB. Without the 32 MiB headroom, only `256 - 104 - 139.441 = 12.559 MiB` remains — no usable margin. INT8 total is 34.860 MiB, 85.140 MiB under budget; quantization is the enabling lever.

### 3.3 Checkpoint 4 — the warehouse budget decision

A warehouse robot scenario scores **7/10 → edge** on the worksheet (latency 2, bandwidth 2, privacy 1, autonomy 1, scale 1). Its baseline is Detector-D at 640×640, 30 FPS, with 8 ms overhead and a 120 MiB working budget.

1. Does the baseline fit? Does it meet the compute floor for 30 FPS at 1 TOPS?
2. What changes the fit verdict? What is the new runtime memory?
3. At 320×320, does it meet 25.333 ms at 25% utilization? At 50%?
4. The worksheet says edge but the baseline does not fit. What do you recommend?

<details><summary>Show answer</summary>

1. No: FP32 runtime is 139.441 MiB, 19.441 MiB over budget. No: the compute floor is 47.2 ms at 100%, above 25.333 ms.
2. INT8: weights 28.610 MiB + activations 6.250 MiB = 34.860 MiB, fitting with 85.140 MiB to spare.
3. At 25% utilization, 11.8 / 0.25 = 47.2 ms — misses. At 50%, 11.8 / 0.50 = 23.6 ms — fits.
4. Edge, but only after optimization: static INT8 PTQ plus resolution 320×320, with a measured utilization check. The decision is sound; the baseline is not deployable as-is.

</details>

## 4. Optimization levers

Four levers change the budget in different ways. Change one factor at a time so any accuracy change is attributable.

| Lever | What it changes | Main benefit | Main risk / requirement |
|---|---|---|---|
| **Quantization** | Narrows the precision of weights and activations (FP32 → FP16/INT8) | Roughly 4× less weight storage, integer kernels, lighter memory traffic | Accuracy loss; calibration; operator support; INT8 hardware needed |
| **Pruning (unstructured)** | Drops scattered low-magnitude weights | Sparse storage can hold fewer values | Dense kernels still process zeros; little NPU speedup; accuracy loss |
| **Pruning (structured)** | Drops whole filters or channels | Dense tensors genuinely shrink; speedup on ordinary hardware | Coarser accuracy hit; fine-tuning usually required |
| **Knowledge distillation** | A compact student is trained to reproduce a larger teacher | Stronger small model than training it alone | Needs a teacher and a longer training pipeline |
| **Input resolution** | Feeds smaller H×W images | Convolution FLOPs and activations fall ~4× when both sides halve | Small or distant objects can disappear |

### 4.1 Quantization preview

INT8 gives 256 integer levels (0–255 unsigned or −128–127 signed) and one byte per value. **Static post-training quantization (PTQ)** fixes activation ranges from a small calibration set of representative inputs (the CV18xx guidance suggests about 100–1,000 images; the course plan uses 300) and produces a fixed-point graph that an INT8 NPU can execute with symmetric quantization. **Dynamic quantization** quantizes weights ahead of time but computes activation scales at runtime; it needs no calibration data and is a useful CPU baseline, but it is **not** the NPU path. **Quantization-aware training (QAT)** simulates quantization during training so weights adapt to rounding error; it is the accuracy fallback when static PTQ drops too far.

Week 8 does the lab. Its TinyCNN reference on 10,000 MNIST test images: FP32 98.49%, static INT8 98.44% (−0.05 percentage points, pp); dynamic INT8 was **slower** than FP32 on a desktop CPU (0.0592 vs 0.0394 ms median), static faster (0.0236 ms). Lower precision is not automatically faster; datapath and kernels decide.

### 4.2 Pruning, distillation, and resolution

**Pruning.** Unstructured pruning sets individual small weights to zero. Dense hardware still multiplies those zeros, and the stored tensor stays the same size unless a sparse format is adopted. Structured pruning deletes entire filters or channels, so the remaining dense tensors are genuinely smaller and can run faster; the trade-off is a coarser accuracy hit and usually some fine-tuning. Han and colleagues' Deep Compression (2015) stacked three techniques — dropping small weights, quantizing/sharing them, and entropy coding — taking AlexNet from 240 MB to 6.9 MB; the combination did the work.

**Knowledge distillation.** A compact student is trained alongside a larger teacher. Instead of learning only from one-hot labels, it imitates the teacher's class-probability distribution, which exposes similarities between classes. The payoff is a stronger small model; the price is a teacher and a two-model training setup, while deployment uses only the student (Hinton et al., 2015).

**Input-resolution reduction.** Feeding half-width, half-height images cuts convolution FLOPs and activation memory about 4× with no new hardware. Check small objects and per-class recall; a fixed flattened input (TinyCNN's `Flatten` → dense) may need retraining.

**Choosing and ordering.** Match the lever to the pressure: memory over budget → quantize and count activations; latency over budget → INT8 where the hardware accelerates it, then structured pruning or smaller inputs; file size only → quantization; a small model that underfits → distillation. Many teams try distillation first, then pruning, then quantization, but any order works if you change a single factor, re-evaluate on the same held-out split, and record the accuracy movement in pp.

## 5. Operator compatibility and the deployment pipeline

### 5.1 Operator audit and CPU fallback

The NPU runs the operations its compiler supports; an unsupported operator may fall back to the CPU, splitting the graph and adding copies. Two planning profiles show the arithmetic:

- **Profile A (TinyCNN-MNIST):** 10 nodes — Conv ×2, Relu ×3, MaxPool ×2, Flatten ×1, Gemm ×2. All standard; **10/10 = 100.00%** NPU-eligible.
- **Profile B (Detector-320, illustrative):** 12 nodes — Conv ×4, Relu ×4, MaxPool ×2, GridSample ×1, NonMaxSuppression ×1. **10/12 = 83.33%** eligible; `GridSample` is a fallback risk and `NonMaxSuppression` should be moved to CPU post-processing.
- **Profile B after fixes:** 10 NPU nodes, **10/10 = 100.00%**.

For a 320×320 detector-class NPU profile (illustrative median 18.0 ms, p95 21.5 ms), two CPU operators costing 6.0 ms + 4.0 ms plus two boundary transfers at 1.5 ms add **13.0 ms**:

| Case | Inference median | Inference p95 | End-to-end median | End-to-end p95 | FPS median | FPS p95 |
|---|---:|---:|---:|---:|---:|---:|
| Clean NPU graph | 18.0 ms | 21.5 ms | 26.0 ms | 29.5 ms | 38.46 | 33.90 |
| With fallback | 31.0 ms | 34.5 ms | 39.0 ms | 42.5 ms | 25.64 | 23.53 |

The clean graph meets 30 FPS at median and p95; fallback misses both — a budget decision, not a footnote. Five readiness gates follow: input contract; ONNX parity plan; operator coverage; calibration plan; benchmark plan. A passes 5/5 (READY); B 4/5 (NOT READY); the fixed profile 5/5 (READY).

### 5.2 PyTorch → ONNX → TPU-MLIR → `.cvimodel` → `cviruntime`

The deployment pipeline has seven stages:

| # | Stage | Artifact | Owner |
|---:|---|---|---|
| 1 | Train and freeze in PyTorch | `model.pt` + model card | Week 6 / Week 7 plan |
| 2 | Export to ONNX and validate parity | `model.onnx` (opset 17, batch 1) | Week 8 |
| 3 | Audit operators and plan fallback | operator inventory + risk list | Week 7 / Week 9 |
| 4 | Prepare calibration images | image folder, ~100–1,000 train images | Week 8 / Week 9 |
| 5 | Compile with TPU-MLIR (CV18xx) | `.cvimodel` (symmetric INT8) | Week 9 |
| 6 | Run with `cviruntime` on the SG2002 | edge application | Week 10 |
| 7 | Benchmark and validate on target | `metrics.json` + report | Weeks 10–12 |

The **SG2002 uses the CV18xx path**. The appendix illustrates with `cv183x`; `model_deploy.py` supports `cv181x`, the course target:

```text
model_transform --model_name edge_model --model_def model.onnx \
  --input_shapes [[1,3,32,32]] --mean 0.0,0.0,0.0 --scale 0.0039216,0.0039216,0.0039216 \
  --mlir edge_model.mlir

run_calibration edge_model.mlir --dataset calibration/images --input_num 300 \
  -o edge_model_cali_table

model_deploy --mlir edge_model.mlir --quantize INT8 \
  --calibration_table edge_model_cali_table --processor cv181x \
  --model edge_model_cv181x_int8_sym.cvimodel

```

Replace `--mean`/`--scale` with your training preprocessing (shown: RGB `[0, 255] × 1/255`). On the board, `cviruntime` loads the `.cvimodel`, gets tensors, runs inference, and cleans up:

```c
CVI_MODEL_HANDLE model;
CVI_NN_RegisterModel("edge_model_cv181x_int8_sym.cvimodel", &model);
CVI_NN_GetInputOutputTensors(model, &inputs, &input_num, &outputs, &output_num);
CVI_NN_Forward(model, inputs, input_num, outputs, output_num);
CVI_NN_CleanupModel(model);
```

Week 7 plans these commands; Week 9 runs TPU-MLIR and Week 10 the runtime. Check the supported-ops list for your installed version rather than assuming support.

## 6. Benchmark planning, the capstone brief, and misconceptions

### 6.1 A fair benchmark is a protocol

On the board: one fixed preprocessed input, batch 1; warm up (≥20 runs; reference 100); time many runs (≥200; reference 1,000); report **median, p95, p99, max**, and frames that miss the inference budget; hold machine, power mode, and load constant; measure end-to-end; and soak for 30 minutes at 30 FPS (**54,000 frames**).

A deterministic simulator (seed 42; synthetic, not hardware) shows why:

```text
naive first-10 mean (includes warm-up): 34.241 ms -> 29.20 FPS
warm-up mean:                           28.475 ms
steady median:                          18.042 ms -> 55.43 FPS
steady p95:                             19.490 ms -> 51.31 FPS
steady p99:                             30.161 ms -> 33.16 FPS
frames over the 25.333 ms budget:       37 of 1,000 = 3.70%
end-to-end (+8 ms): median 26.042 ms (38.40 FPS), p95 27.490 ms (36.38 FPS),
                    p99 38.161 ms (26.20 FPS)
```

The median looks excellent, and p95 hides the 4% spike tail (p99 exposes it); 37 frames still miss the deadline. Report all of it. A 1,000-run benchmark leaves about 50 runs above p95 (200 runs: about 10); sample size and soak time are part of the plan.

### 6.2 The LicheeRV Nano final-project brief

The capstone is an edge vision application on the LicheeRV Nano: **camera → preprocessing → INT8 `.cvimodel` on the NPU → post-processing → output** (label, overlay, alert, or actuation). Deliverables over Weeks 8–12: proposal, dataset card, calibration set, conversion log, on-device benchmark, source code, report, live demo.

**Kit check.** Before Week 8, confirm: a LicheeRV Nano in the right variant (**B**, **E** 100M Ethernet, **W** Wi-Fi 6 + BLE, or **WE** both); a **4-lane MIPI CSI camera module** (22-pin; Sipeed's 3754 is one option); USB Type-C power/data and a 5 V supply; a **TF card** (or SD NAND) with the Buildroot or Debian image; and a network path (Wi-Fi 6, 100M Ethernet, or USB RNDIS for setup). Optional: display, enclosure, mount. Check the revision: **beta PCB 70405 is limited to 0.5 TOPS**. Plan a thermal soak in the enclosure, and collect calibration images from the deployment camera and lighting early. Week 11 covers Label Studio and Ultralytics YOLO; a small classification project can start from an existing dataset.

### 6.3 Assignment briefing — Edge Deployment Feasibility Brief (20 points)

The Week 7 assignment is an individual feasibility brief due **before Week 8, Session 1**. Choose one scenario: (1) a warehouse safety camera with Detector-D (30M parameters, 640×640, 30 FPS), (2) a solar crop-monitoring camera with CIFAR10CNN (666,538 parameters, one image every 10 minutes, 0.1 Mbit/s link), or (3) your own application/model with approval. Deliver `feasibility/budget.py` (or `.ipynb`), `budget.json`, `pipeline.md`, `brief.md` (400–600 words, with the **"Tools used"** disclosure), and `assumptions.md`. The 20-point rubric covers completeness/reproducibility (4), model budget (5), cloud-vs-edge and levers (4), pipeline/calibration/benchmark (4), and risks/kit/communication (3). See `assignment/assignment.md`.

### 6.4 Common misconceptions

1. **"Dynamic quantization is the NPU path."** Dynamic quantization computes activation ranges at runtime; an INT8 NPU needs fixed scales from static PTQ (or QAT weights). Dynamic is a CPU baseline, not the deployment route.
2. **"Lower precision always means lower latency."** In Week 8's reference, dynamic INT8 was slower than FP32 on a desktop CPU (0.0592 vs 0.0394 ms); static INT8 was faster (0.0236 ms). Kernels and hardware decide; INT8 wins on an INT8 datapath.
3. **"A smaller file means less runtime memory."** Saved weights are only one line item. At run time the board also allocates activation tensors, runtime/driver space, camera and I/O buffers, and operating-system memory. Detector-D's FP32 weights (114.441 MiB) sit below the 120 MiB working budget, yet its estimated total is 139.441 MiB — over budget.
4. **"320×320 at 1 TOPS is fast enough."** 11.8 GFLOPs is 11.8 ms only at 100% utilization; at 25% it is 47.2 ms and misses 25.333 ms. Utilization must be measured.
5. **"One median proves 30 FPS."** The simulator's median is 18.042 ms (55.43 FPS), yet 37/1,000 frames miss the 25.333 ms budget. Report median, p95, p99, misses, and a soak.

## 7. Assignment, wrap-up, and preview

**Summary.** Edge decisions are budgets. Weight memory is `parameters × 4/2/1` bytes; convolution is `H × W × Cout × Cin × Kh × Kw` MACs and twice that in FLOPs; 1 TOPS is a peak. 30 FPS with 8 ms overhead leaves 25.333 ms; median can pass while p95 fails. The 120 MiB budget: Detector-D FP32 139.441 MiB (over); INT8 34.860 MiB (fits). Resolution cuts FLOPs and activations ~4× but risks small objects. Static PTQ is the NPU path, QAT the fallback; fallback adds 13.0 ms (38.46 → 25.64 FPS). Pipeline: PyTorch → ONNX → audit → calibration → TPU-MLIR CV18xx (`--processor cv181x`) → `.cvimodel` → `cviruntime` → benchmark.

**Homework before Week 8.**

1. Complete **Exercise 2** and **Exercise 3** (about 30 minutes each), before opening the solutions.
2. Finish the **Edge Deployment Feasibility Brief** (20 points) and submit before Week 8, Session 1.
3. Complete the kit check; read `references.md` entries 9–14 and 18–23.

**Next — Week 8: Model Optimization in Practice.** You will export a PyTorch classifier to ONNX, validate parity, quantize with dynamic and static PTQ (QDQ, 300 calibration images), and benchmark accuracy, size, median, and p95 latency.

## Check your understanding

<details><summary><strong>1. TinyCNN has 105,866 parameters. What are its FP32 and INT8 weight sizes?</strong></summary>

FP32: `105,866 × 4 = 423,464 B = 0.423 MB = 0.404 MiB`; INT8: `105,866 B = 0.106 MB = 0.101 MiB`.

</details>

<details><summary><strong>2. Detector-D at 640×640 is 47.2 GFLOPs. Does it meet 25.333 ms at 25%? What about at 320×320 and 50%?</strong></summary>

640×640 at 25%: `188.8 ms` — misses. 320×320 at 50%: `11.8 / 0.5 = 23.6 ms` — fits; at 25%: 47.2 ms — misses.

</details>

<details><summary><strong>3. Why does Detector-D FP32 not fit, even though its 114.441 MiB of weights is below the 120 MiB working budget?</strong></summary>

Activations add `2 × 3,276,800 × 4 B = 25.000 MiB`, so `114.441 + 25.000 = 139.441 MiB`, 19.441 over. INT8: 28.610 + 6.250 = 34.860 MiB, which fits.

</details>

<details><summary><strong>4. Why is static PTQ the NPU path, and when would you use QAT?</strong></summary>

Static PTQ fixes activation ranges from a representative calibration set, producing the fixed-point graph an INT8 NPU executes; dynamic quantization computes ranges at runtime and is a CPU baseline. QAT simulates quantization during training and is the fallback when static PTQ loses too much accuracy; validate it on the held-out test set.

</details>
