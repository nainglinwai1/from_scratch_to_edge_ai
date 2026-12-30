---
marp: true
theme: week08
paginate: true
size: 16:9
footer: From Scratch to Edge AI · Week 7 · Session 2
---

<!-- _class: lead -->

# Thinking like an edge engineer

## Week 7 · Session 2 — Budgets, levers, and the deployment pipeline

105 minutes · Laptop · No board needed

> **Week 7 takeaway:** Edge AI trades a network round trip for a local computation budget: know which constraint binds — latency, bandwidth, privacy, power, memory, or compute — and check it with arithmetic.

<!--
Speaker notes (0:00–0:01:30). Welcome back. Session 1 explained why edge AI exists and what is inside the SG2002. Today we turn that into engineering: measure memory and compute, check fit, choose levers, and map the pipeline to the NPU. Read the takeaway again. No board is needed today; Week 8 starts the lab.
-->

---

## Recap and Session 2 at a glance

**By the end of this session you can:**

- **LO4** — Compute parameter memory (FP32/FP16/INT8; bytes, MB, MiB) and convolution MACs/FLOPs.
- **LO5** — Compute latency, FPS, and frame budgets; interpret median vs p95.
- **LO6** — Build a memory/compute budget against the 120 MiB working budget.
- **LO7** — Compare quantization, pruning, distillation, and resolution levers.
- **LO8** — Map the pipeline, plan calibration and benchmarking, and diagnose fallback risk.

**Agenda:** Welcome and metrics (25.5 min) → Memory budget (21.5) → Break (10) → Answers and levers (18.5) → Fallback and pipeline (16.5) → Benchmark and capstone (8.5) → Assignment and wrap-up (4.5)

<!--
Speaker notes (0:01:30–0:04:00). Walk the five objectives; they are the Session 2 half of the module LOs. Mention Checkpoint 3 at 0:18:30 and Checkpoint 4 at 0:40. The break is at 0:47; we return at 0:57. Point out that everything today comes from the two demo notebooks and the course spec sheet.
-->

---

## The edge engineer's four questions

1. **Does it fit?** Weights + activations + runtime + OS ≤ 256 MiB; planning budget **120 MiB**.
2. **Is it fast enough?** FLOPs, utilization, latency, and p95 against the frame or decision budget.
3. **What do we change?** Quantization, pruning, distillation, or resolution — chosen by which budget binds.
4. **How do we ship it?** PyTorch → ONNX → operator audit → calibration → TPU-MLIR → `.cvimodel` → `cviruntime`, benchmarked fairly.

> A feasibility brief answers these four questions with numbers.

<!--
Speaker notes (0:04:00–0:07:00). Keep this slide up and map the session to the four questions. Ask students which question they find hardest; most say "is it fast enough" because they have never counted MACs or measured p95. Promise that by 1:00 they will have all four answered for the warehouse and crop scenarios.
-->

---

## Parameters and weight memory

```text
weight_bytes = parameters x bytes_per_parameter
FP32 = 4 bytes   FP16 = 2 bytes   INT8 = 1 byte
MB = bytes / 1,000,000        MiB = bytes / 1,048,576
```

- **Parameters** — the weights and biases training learns; frozen and saved in the model file.
- **Activations** — temporary tensors created while the model runs; their size follows the input shape and batch.
- Raw weight bytes are the first estimate; graph metadata and names add a little more.
- Watch the units: `120,000,000 B` = **120.000 MB** = **114.441 MiB**.

<!--
Speaker notes (0:07:00–0:11:00). Derive the formula quickly. Ask students to predict TinyCNN's INT8 size: 105,866 x 1 byte = 105,866 B = 0.106 MB = 0.101 MiB. Emphasise MB vs MiB: 1 MiB = 1,048,576 B, so MiB is about 4.6% smaller than the same byte count in decimal MB. Tell them every number in the quiz and assignment needs a unit.
-->

---

## Worked example: three models' weight memory

| Model | Params | FP32 | FP16 | INT8 |
|---|---:|---:|---:|---:|
| TinyCNN (MNIST) | 105,866 | 423,464 B = 0.423 MB = 0.404 MiB | 0.212 MB = 0.202 MiB | 0.106 MB = 0.101 MiB |
| CIFAR10CNN | 666,538 | 2,666,152 B = 2.666 MB = 2.543 MiB | 1.333 MB = 1.271 MiB | 0.667 MB = 0.636 MiB |
| Detector-D (illustrative 30M) | 30,000,000 | 120,000,000 B = 120.000 MB = 114.441 MiB | 60.000 MB = 57.220 MiB | 30.000 MB = 28.610 MiB |

- FP32 → INT8 cuts weight bytes **4×**; FP16 cuts them 2×.
- Detector-D FP32 weights alone are 45% of the 256 MiB board.
- Measured files are slightly larger than raw weights; report measured bytes in Week 8.

<!--
Speaker notes (0:11:00–0:14:00). Ask students to compute Detector-D INT8 mentally: 30,000,000 B = 30 MB = 28.610 MiB. Point to CIFAR10CNN 2.666 MB vs 2.543 MiB: the same bytes, two units. Tell them the 30M model is an illustrative spec used for budgets, not a specific published detector; Week 8 uses TinyCNN for the measured lab.
-->

---

## FLOPs and MACs

```text
MACs  = H x W x Cout x Cin x Kh x Kw     (dense conv, output H x W)
FLOPs = 2 x MACs                          (1 MAC = 2 FLOPs)
peak_ms = FLOPs / 10^12 x 1000            (1 TOPS = 10^12 FLOPs/s)
```

| Model | MACs | FLOPs | Peak floor at 1 TOPS |
|---|---:|---:|---:|
| TinyCNN | 1,117,056 | 2,234,112 (2.234 MFLOPs) | 2.234 µs |
| CIFAR10CNN | 29,723,136 | 59,446,272 (59.446 MFLOPs) | 59.45 µs |
| Detector-D | 23,600,000,000 | 47,200,000,000 (47.2 GFLOPs) | 47.2 ms |

- TinyCNN convs: 112,896 + 903,168 = 1,016,064 MACs; dense layers add 100,992.
- CIFAR convs: 29,196,288 MACs; dense layers add 526,848.
- FLOPs compare architectures; they do not predict latency.

<!--
Speaker notes (0:14:00–0:18:30). Work one convolution: 14 x 14 x 32 x 16 x 3 x 3 = 903,168 MACs. Work CIFAR total: five convs sum to 29,196,288 MACs; twice that is 59,446,272 FLOPs; divide by 10^12 = 59.45 microseconds. Point out the huge gap between TinyCNN's 2.2 us floor and any real latency: overhead dominates small models. Announce Checkpoint 3.
-->

---

## Checkpoint 3 — estimate before you benchmark

1. **CIFAR10CNN (666,538 parameters):** (a) FP32 and INT8 weight bytes, MB, and MiB; (b) total MACs and FLOPs; (c) peak floor at 1 TOPS in µs.
2. **TinyCNN (1,117,056 MACs):** peak floor at 1 TOPS; time at 10% utilization.
3. **Latency:** 24.0 ms median and 28.0 ms p95 inference, 8 ms overhead. What end-to-end FPS does each give, and which meets 30 FPS?

> Three minutes on paper. Check units before checking arithmetic.

<!--
Speaker notes (0:18:30–0:23:00). Give students 3 minutes individually; circulate and look for MB/MiB slips and forgotten factors of 2. Do not reveal answers until most have attempted all three. Hint for part 3: add overhead first, then divide 1000 by milliseconds.
-->

---

## Checkpoint 3 — answers

1. **CIFAR10CNN**
   - (a) FP32: `666,538 × 4 = 2,666,152 B = 2.666 MB = 2.543 MiB`; INT8: `666,538 B = 0.667 MB = 0.636 MiB`.
   - (b) 29,723,136 MACs → 59,446,272 FLOPs = 59.446 MFLOPs.
   - (c) `59,446,272 / 10^12 = 59.45 µs = 0.0594 ms`.
2. **TinyCNN:** `2,234,112 / 10^12 = 2.234 µs`; at 10%: `2.234 / 0.10 = 22.34 µs = 0.0223 ms`.
3. **Latency:** median `32.0 ms → 31.25 FPS` (meets 30); p95 `36.0 ms → 27.78 FPS` (misses 30).

> The median passes, the tail fails. Real-time products fail on the tail.

<!--
Speaker notes (0:23:00–0:25:30). Walk each answer. In part 3, ask why p95 matters: 5% of frames are slower than p95, so a 30 FPS product drops frames even if the median is fast. Bridge: "Now we know size and arithmetic; how do we decide whether it fits the board?"
-->

---

<!-- _class: compact -->

## Latency, throughput, median, and p95

- **Latency** — time per inference at batch 1, in ms. **FPS** — `1000 / latency_ms`, excluding capture and post-processing.
- **30 FPS** → frame period **33.333 ms**; with 8 ms overhead the inference budget is **25.333 ms**.
- **Example:** 24.0 ms median / 28.0 ms p95 + 8 ms overhead:
  - median: 32.0 ms → **31.25 FPS** (meets 30);
  - p95: 36.0 ms → **27.78 FPS** (misses 30).
- Report **median** (typical) and **p95** (95% of runs at or below it; 5% slower). One timing is not a measurement.
- Keep machine, runtime, batch size, and threads constant; warm up before timing.

> A model can pass at the median and still miss the frame deadline at p95.

<!--
Speaker notes (0:25:30–0:29:00). Emphasise that 24 ms and 28 ms are inference-only; overhead is added before computing FPS. Ask what a 30 FPS product experiences when p95 is 36 ms: roughly 1 in 20 frames is late. Note that warm-up matters because the first runs include initialization and clock ramp.
-->

---

<!-- _class: dense -->

## Resolution: the quadratic lever

| Resolution | Pixels | GFLOPs | Peak | 25% utilization | 50% utilization |
|---|---:|---:|---:|---:|---:|
| 640×640 | 409,600 | 47.2 | 47.2 ms | 188.8 ms | 94.4 ms |
| 320×320 | 102,400 | 11.8 | 11.8 ms | 47.2 ms | 23.6 ms |

- Halving both dimensions cuts pixel positions and convolution FLOPs **4×** (not 2×).
- At 30 FPS the inference budget is **25.333 ms**: 640×640 misses even at 100%; 320×320 misses at 25% but fits at **50%** (23.6 ms).
- **Risk:** small or distant objects lose pixels; check per-class recall, not just overall accuracy.
- A fixed flattened input (TinyCNN's `Flatten` → dense) needs retraining if the input shape changes.

<!--
Speaker notes (0:29:00–0:32:30). Ask why cutting width and height in half cuts area by four. Show that resolution alone is not enough: at 25% utilization the 320 model still takes 47.2 ms. It buys headroom that quantization and efficient kernels convert into speed. Connect to the warehouse scenario: small defects may vanish at 320.
-->

---

## The 256 MiB memory budget

![SG2002 memory budget: 64 MiB OS, 24 MiB runtime, 16 MiB camera and I/O, 32 MiB headroom, 120 MiB working budget; fit check showing TinyCNN INT8 0.125 MiB, CIFAR10CNN INT8 0.698 MiB, Detector-D INT8 34.860 MiB fit, Detector-D FP32 139.441 MiB over budget](figures/memory-budget.svg)

<p class="note">Activation estimate = 2 × largest feature map (input and output buffer). It is a planning estimate; measure peak memory on the board. Reserves: 64 + 24 + 16 + 32 = 136 MiB; 256 − 136 = 120 MiB.</p>

<!--
Speaker notes (0:32:30–0:36:30). Read the left panel: 256 - 64 - 24 - 16 - 32 = 120 MiB working budget. On the right, TinyCNN (largest map 16 x 28 x 28 = 12,544; INT8 runtime 0.125 MiB) and CIFAR10CNN fit easily; Detector-D INT8 fits at 34.860 MiB. Ask: "Why is the FP32 bar over?" The weights alone are 114.441 MiB, but the 25.000 MiB of activations push the total to 139.441 MiB. Ask what else consumes memory; list OS, runtime, camera buffers, headroom.
-->

---

## Does it fit? The Detector-D verdict

| Model / dtype | Weights | Activations | Total | Verdict (120 MiB) |
|---|---:|---:|---:|---|
| TinyCNN INT8 | 0.101 | 0.024 | 0.125 MiB | Fits |
| CIFAR10CNN INT8 | 0.636 | 0.062 | 0.698 MiB | Fits |
| Detector-D INT8 | 28.610 | 6.250 | **34.860 MiB** | Fits (85.140 MiB spare) |
| Detector-D FP32 | 114.441 | 25.000 | **139.441 MiB** | Over by 19.441 MiB |

- FP32 weights alone (114.441 MiB) look as if they fit; activations break the budget.
- Full-board check ignoring the 32 MiB headroom: `256 − 104 − 139.441 = 12.559 MiB` left — no usable margin.
- INT8 reduces total runtime memory 4× to **34.860 MiB**; quantization is the enabling lever.
- Activation estimate: 2 × largest map. TinyCNN: largest map 16×28×28 = 12,544 elements; 2 × 12,544 = 25,088 elements → 0.024 MiB INT8 / 0.096 MiB FP32. Detector-D: `2 × 3,276,800 × 4 B = 25.000 MiB` (FP32); `× 1 B = 6.250 MiB` (INT8).

<!--
Speaker notes (0:36:30–0:40:00). This is the heart of the session. Ask students to compute the FP32 activation size: 2 x 3,276,800 x 4 = 26,214,400 B = 25.000 MiB. Then the total: 114.441 + 25.000 = 139.441 MiB. Point out that 139.441 is over by 19.441. Ask what they would recommend; do not answer yet. Announce Checkpoint 4.
-->

---

## Checkpoint 4 — the warehouse budget decision

A warehouse robot scenario scores **7/10 → edge** (latency 2, bandwidth 2, privacy 1, autonomy 1, scale 1). Baseline: Detector-D at 640×640, 30 FPS, 8 ms overhead, 120 MiB working budget.

1. Does the baseline fit? Does it meet the compute floor for 30 FPS at 1 TOPS?
2. What changes the fit verdict? What is the new runtime memory?
3. At 320×320, does it meet 25.333 ms at 25% utilization? At 50%?
4. The worksheet says edge but the baseline does not fit. What do you recommend?

> Two minutes on your own; we will resolve after the break.

<!--
Speaker notes (0:40:00–0:47:00). Give 2 minutes for individual answers and 1 minute to compare; do not reveal. Remind students that "edge" is a placement decision and "it fits" is a separate budget check. Tell them the break is 10 minutes and we return at 0:57 with the answers and then the optimization levers.
-->

---

<!-- _class: lead -->

# Break — 10 minutes

We return at **0:57**

Think about: if the Detector-D baseline does not fit, which lever would you pull first — and what would you measure to know it worked?

<!--
Speaker notes (0:47:00–0:57:00). Break. Keep a countdown visible. Do not narrate over the break. Resume at 0:57.
-->

---

## Checkpoint 4 — answers

1. **Fit?** No: FP32 runtime is 139.441 MiB, 19.441 MiB over the 120 MiB budget. **Compute?** No: the floor is 47.2 ms at 100%, above 25.333 ms.
2. **INT8:** weights 28.610 MiB + activations 6.250 MiB = **34.860 MiB**, fitting with 85.140 MiB to spare.
3. **320×320:** 11.8 GFLOPs. At 25%: `11.8 / 0.25 = 47.2 ms` — misses. At 50%: `11.8 / 0.50 = 23.6 ms` — fits.
4. **Recommendation:** edge, but only after static INT8 PTQ plus resolution 320×320, with a measured utilization check. The decision is sound; the baseline is not deployable as-is.

<!--
Speaker notes (0:57:00–1:00:00). Walk each answer. Ask: "What if accuracy drops too much at 320x320?" Answer: check per-class recall; try calibration improvements then QAT; or keep 640 and accept lower FPS. There is no free lever; every change is a trade measured on held-out data. Bridge to the levers table.
-->

---

<!-- _class: dense -->

## Optimization levers: four trade-offs

| Lever | What it changes | Main benefit | Main risk / requirement |
|---|---|---|---|
| **Quantization** | Fewer bits for weights and activations (FP32 → INT8) | ~4× less weight storage, integer kernels, lighter traffic | Accuracy loss; calibration; operator support; INT8 hardware needed |
| **Pruning — unstructured** | Drops scattered small weights | Sparse storage can hold fewer values | Dense kernels still process zeros; little NPU speedup; accuracy loss |
| **Pruning — structured** | Drops whole filters or channels | Dense tensors really shrink; speedup on ordinary hardware | Coarser accuracy hit; fine-tuning usually required |
| **Knowledge distillation** | A compact student reproduces a larger teacher | Stronger small model than training it alone | Needs a teacher and a longer training pipeline |
| **Input resolution** | Feeds smaller H×W images | Convolution FLOPs and activations fall ~4× when both sides halve | Small or distant objects can disappear |

<!--
Speaker notes (1:00:00–1:04:00). Use one concrete example per row. Pruning: removing weights does not speed up dense NPU kernels unless the format or hardware exploits sparsity. Distillation: the student learns soft class relationships, not just hard labels; no special inference hardware. Resolution: quadratic savings, accuracy risk on small objects. Tell students they will compare at least two levers in the assignment.
-->

---

## Quantization preview: dynamic, static PTQ, QAT

| Method | Weights | Activations | Calibration? | Typical use |
|---|---|---|---|---|
| **Dynamic** | Weights pre-quantized | Sized at run time | No | CPU baseline; not for the NPU |
| **Static PTQ** | Weights pre-quantized | Ranges calibrated and frozen | Yes, ~100–1,000 images | **Starting point for an INT8 NPU** |
| **QAT** | Precision loss simulated in training | Simulated in training | Training data | When static PTQ loses too much accuracy |

- INT8 has 256 levels; 1 byte per value; the SG2002 NPU is rated for INT8.
- Static PTQ fixes activation ranges using a representative calibration set (course plan: **300 training-split images**, 30 per class, seed 42).
- Week 8 reference on TinyCNN: FP32 98.49% → static INT8 98.44% (**−0.05 pp**); dynamic INT8 was **slower** than FP32 on a desktop CPU (0.0592 vs 0.0394 ms), static faster (0.0236 ms).
- Lower precision is not automatically faster; the datapath and kernels decide.

<!--
Speaker notes (1:04:00–1:08:00). Define PTQ and QAT. Explain why static PTQ is the NPU path: fixed activation scales become constants in the compiled graph; dynamic computes them every inference. The Week 8 numbers preview the lab honestly: dynamic INT8 got slower on a desktop CPU while static got faster; the NPU is the target where INT8 is native. Mention that calibration data must come from the training split, not the test split.
-->

---

## Pruning, distillation, and resolution

- **Unstructured pruning** — deletes scattered small weights. Dense kernels still process the zeros, and the file only shrinks if you switch to a sparse format.
- **Structured pruning** — deletes whole filters or channels, so the remaining dense tensors are genuinely smaller and faster; fine-tuning is usually required.
- **Deep Compression** (Han et al., 2015) — stacked pruning, weight quantization, and Huffman coding to take AlexNet from 240 MB to 6.9 MB; the combination did the work.
- **Knowledge distillation** (Hinton et al., 2015) — a compact student copies a larger teacher's class probabilities; only the student is deployed, but training needs the teacher.
- **Input resolution** — feeding half-width, half-height images cuts convolution work and activation memory about 4×; check recall on small objects.

<!--
Speaker notes (1:08:00–1:12:00). Ask students why a zeroed weight still costs time: the NPU array still steps through dense tensors; a sparse format would be needed. Structured pruning changes tensor shapes, which is why it can speed up. Deep Compression stacked three techniques — no single one explains the 240 MB to 6.9 MB drop. For distillation, clarify that the teacher is used only in training, not on the board.
-->

---

<!-- _class: figure-sm -->

## Choosing levers and measuring

- Change **one factor at a time** so any accuracy change is attributable.
- A common order: distillation → pruning → quantization; check held-out accuracy after each change and report deltas in **percentage points (pp)**.
- Does not fit → quantize and budget activations. Too slow → INT8 where accelerated, then structured pruning or resolution. File size only → quantization. Small-model accuracy low → distill.

![Week 8 optimization workflow preview: FP32 baseline, ONNX export and validation, INT8 quantization, benchmark, readiness package](figures/optimization-workflow.svg)

<!--
Speaker notes (1:12:00–1:15:30). Point at the workflow: baseline, export, quantize, benchmark, package. Week 7 is the theory and planning; Week 8 is the measured lab. Emphasise "measure before and after" and pp not percent. Ask: "If you change resolution and quantization at the same time and accuracy drops 2 pp, which change caused it?" You cannot tell; that is why one factor at a time.
-->

---

<!-- _class: compact -->

## Operator compatibility and CPU fallback

- **Profile A — TinyCNN-MNIST:** Conv ×2, Relu ×3, MaxPool ×2, Flatten ×1, Gemm ×2 → **10/10 = 100.00%** NPU-eligible.
- **Profile B — Detector-320 (illustrative):** Conv ×4, Relu ×4, MaxPool ×2, GridSample ×1, NonMaxSuppression ×1 → **10/12 = 83.33%**; risky: GridSample (fallback), NMS (keep on CPU post-processing).
- **Profile B after fixes:** 10/10 = 100.00%.
- **Illustrative** fallback cost for a 320×320 detector-class profile (median 18.0 ms, p95 21.5 ms): GridSample 6.0 ms + NMS 4.0 ms + 2 boundary transfers × 1.5 ms = **+13.0 ms**.

| Case (illustrative) | Inference median | Inference p95 | End-to-end median | End-to-end p95 | FPS median | FPS p95 |
|---|---:|---:|---:|---:|---:|---:|
| Clean NPU graph | 18.0 ms | 21.5 ms | 26.0 ms | 29.5 ms | 38.46 | 33.90 |
| With fallback | 31.0 ms | 34.5 ms | 39.0 ms | 42.5 ms | 25.64 | 23.53 |

> Fallback is a budget decision: +13.0 ms turns 38.46 FPS into 25.64 FPS and misses 30 FPS.

<!--
Speaker notes (1:15:30–1:19:30). Explain that unsupported ops may run on the CPU, splitting the graph and adding memory copies. Stress that the 18.0/21.5 ms profile and these FPS figures are illustrative planning numbers, not an SG2002 measurement. Work the fallback arithmetic: 6 + 4 + 3 = 13 ms. Clean graph: 26 ms = 38.46 FPS. Fallback: 39 ms = 25.64 FPS. Ask students what to do with NMS: leave it outside the NPU graph as CPU post-processing; and replace GridSample or budget its fallback. Mention that the exact supported-ops list is version-specific.
-->

---

## The deployment pipeline

![Edge AI deployment pipeline from PyTorch to LicheeRV Nano: train, export to ONNX, compile with TPU-MLIR using calibration into an INT8 cvimodel, run with cviruntime on the SG2002 NPU](figures/deployment-pipeline.svg)

<p class="note">Seven stages: train/freeze → export ONNX → operator audit → calibration folder → TPU-MLIR CV18xx → `.cvimodel` → `cviruntime` → benchmark. Week 7 plans; Weeks 8–10 execute.</p>

<!--
Speaker notes (1:19:30–1:24:00). Trace the figure: Week 8 covers stages 1–2 and produces the calibration set; Week 9 compiles; Week 10 runs on the board; Week 12 is the capstone. Emphasise dependencies: an operator audit before calibration saves a recompile; calibration images must exist before run_calibration; benchmark after on-device execution because laptop latency does not predict NPU latency. Ask why you cannot skip ONNX and feed PyTorch directly to the NPU.
-->

---

<!-- _class: code-sm -->

## TPU-MLIR CV18xx path and `cviruntime`

```bash
# ONNX -> MLIR (example preprocessing: RGB [0,255] x 1/255)
model_transform --model_name edge_model \
  --model_def model.onnx --input_shapes [[1,3,32,32]] \
  --mean 0,0,0 --scale 0.0039216,0.0039216,0.0039216 \
  --mlir edge_model.mlir
# Calibration table (~100-1,000 images from a folder)
run_calibration edge_model.mlir --dataset calibration/images \
  --input_num 300 -o edge_model_cali_table
# Symmetric INT8 cvimodel for the SG2002 / CV181x path
model_deploy --mlir edge_model.mlir --quantize INT8 \
  --calibration_table edge_model_cali_table \
  --processor cv181x --model edge_model.cvimodel
```

- `cviruntime` on the board: `CVI_NN_RegisterModel` → `CVI_NN_GetInputOutputTensors` → `CVI_NN_Forward` → `CVI_NN_CleanupModel`.
- **Plan only.** Week 9 runs TPU-MLIR; Week 10 runs the runtime. Confirm `cv181x` and supported ops for your installed version.

<!--
Speaker notes (1:24:00–1:28:30). Read the command flow as a pipeline, not as syntax to memorize. The official CV18xx appendix uses cv183x in its example; model_deploy.py supports cv181x, the course target. Replace mean/scale with your training preprocessing. Calibration is symmetric INT8 from an image folder of about 100-1,000 images. On the board, cviruntime loads the .cvimodel and runs CVI_NN_Forward. Be explicit: we are not running these commands today; Week 9 does.
-->

---

<!-- _class: compact -->

## Readiness gates and the two profiles

Five planning gates: (1) fixed input contract; (2) ONNX export and parity plan; (3) operator coverage; (4) calibration plan; (5) benchmark plan.

| Profile | Operator coverage | Gates passed | Verdict |
|---|---:|---:|---|
| **A — TinyCNN-MNIST** | 10/10 = 100.00% | 5/5 | **READY** |
| **B — Detector-320** | 10/12 = 83.33% | 4/5 | **NOT READY** |
| **B after fixes** | 10/10 = 100.00% | 5/5 | **READY** |

- Fixes for B: move `NonMaxSuppression` to CPU post-processing; replace `GridSample` with a supported operator.
- Calibration plan: 300 training-split images, 30 per class, seed 42, preprocessing matched to inference.
- The gates are a paper audit in Week 7; Week 8 executes export and quantization, Week 9 compiles.

<!--
Speaker notes (1:28:30–1:32:00). Walk the five gates. Note that Profile A's 10 nodes are the Week 8 TinyCNN reference graph (Conv x2, Relu x3, MaxPool x2, Flatten, Gemm x2). Profile B is an illustrative risky graph: two CPU-bound ops split the NPU graph and add 13 ms. The fixed profile has 10 NPU nodes. Ask students which gate fails for B and what evidence would change the verdict.
-->

---

<!-- _class: compact -->

## Benchmark planning

- **Protocol:** one fixed preprocessed input, batch 1; warm up (≥20; reference 100); time many runs (≥200; reference 1,000); report **median, p95, p99, max**, deadline misses; same machine, power mode, threads; end-to-end stages; sustained soak (30 min at 30 FPS = **54,000 frames**).
- **Simulator (seed 42, synthetic):** naive first-10 mean 34.241 ms → **29.20 FPS**; steady median 18.042 ms → **55.43 FPS**; p95 19.490 ms → 51.31 FPS; p99 30.161 ms → 33.16 FPS.
- **Deadline misses:** 37 of 1,000 frames exceed the 25.333 ms inference budget (**3.70%**); p95 hides the spike tail, p99 exposes it.
- End-to-end (+8 ms): median 26.042 ms (**38.40 FPS**), p95 27.490 ms (36.38), p99 38.161 ms (26.20).

> Report the distribution and the misses, not just the median.

<!--
Speaker notes (1:32:00–1:36:00). Stress that the simulator is not an SG2002 measurement; it teaches the protocol. The first-10 mean includes warm-up and is misleading (29.20 FPS vs 55.43 median). p95 (19.49 ms) hides the 4% spike tail; p99 (30.16 ms) reveals it; 37 frames still miss. A 1,000-run benchmark has about 50 runs above p95; 200 runs about 10. Tell students the assignment requires the benchmark plan, not a fabricated measurement.
-->

---

<!-- _class: compact -->

## Final project brief and kit check

**Capstone:** camera → preprocessing → INT8 `.cvimodel` on the SG2002 NPU → post-processing → meaningful output (label, overlay, alert, actuation).

**Kit check before Week 8**

- **Board variant:** B (basic), E (100M Ethernet), W (Wi-Fi 6 + BLE), or WE (both).
- **Camera:** 4-lane MIPI CSI module (22-pin); Sipeed camera 3754 is one option.
- **Power:** USB Type-C cable and 5 V supply.
- **Storage:** TF card (or SD NAND) with Buildroot or Debian image.
- **Network:** Wi-Fi 6, 100M Ethernet, or USB RNDIS for setup.
- **Optional:** display, enclosure, mount; plan a thermal soak in the enclosure.

**Check the revision:** beta PCB **70405** is limited to **0.5 TOPS**. Collect calibration images from the deployment camera and lighting.

<!--
Speaker notes (1:36:00–1:40:30). Walk the kit list; ask students which variant they need. Remind them the camera is a separate accessory and the 4-lane MIPI CSI connector is 22-pin. Warn about beta revision 70405 (0.5 TOPS). Mention that labelled data is needed; Week 11 covers Label Studio and Ultralytics YOLO for detection, while a classification project can start from an existing dataset.
-->

---

## Assignment briefing and homework

**Edge Deployment Feasibility Brief — 20 points** · due before Week 8, Session 1

- Choose: warehouse safety camera (Detector-D), solar crop camera (CIFAR10CNN), or your own application with approval.
- Submit `feasibility/`: `budget.py`/`.ipynb`, `budget.json`, `pipeline.md`, `brief.md` (400–600 words + **"Tools used"**), `assumptions.md`.
- Rubric: completeness/reproducibility (4), model budget (5), cloud-vs-edge and levers (4), pipeline/calibration/benchmark (4), risks/kit/communication (3).

**Homework before Week 8**

1. **Exercise 2 — Model budget** (~30 min) and **Exercise 3 — Deployment pipeline** (~30 min).
2. Finish and submit the feasibility brief.
3. Complete the kit check; read `references.md` entries 9–14 and 18–23.

<!--
Speaker notes (1:40:30–1:43:00). Walk the assignment deliverables and the rubric weights. Stress the "Tools used" disclosure and the 400–600 word brief. Tell students the two exercises are the rehearsal; solutions are available after a full attempt. Remind them the brief is a planning document, not a deployment; no board is needed to complete it.
-->

---

## Summary, exit ticket, and Week 8

- **Fit:** 120 MiB budget; Detector-D FP32 139.441 MiB over; INT8 34.860 MiB fits.
- **Fast:** 30 FPS = 25.333 ms inference budget; 24/28 ms example → 31.25/27.78 FPS; median passes, p95 misses.
- **Change:** quantization (static PTQ is the NPU path), pruning, distillation, resolution; operator fallback +13.0 ms turns 38.46 into 25.64 FPS.
- **Ship:** PyTorch → ONNX → audit → calibration → TPU-MLIR CV18xx (`--processor cv181x`) → `.cvimodel` → `cviruntime` → benchmark.

**Exit ticket (one minute):** name the first lever you would pull for the warehouse robot and the measurement that proves it worked.

**Next — Week 8:** ONNX export, dynamic and static INT8 quantization, full-test accuracy, and a fair latency benchmark.

<!--
Speaker notes (1:43:00–1:45:00). Recite the takeaway once more. Give one minute for the exit ticket; ask two students to share. Preview Week 8: TinyCNN, opset 17 export, parity check, 300 calibration images, dynamic and static INT8, 10,000-image accuracy, median/p95 latency. Remind them the Week 7 budgets tell them what to expect; Week 8 measures it. End on time.
-->
