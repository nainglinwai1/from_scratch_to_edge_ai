# Week 7 Instructor Guide — Edge AI & Hardware Foundations

**Course:** From Scratch to Edge AI
**Week:** 7 of 12
**Format:** 2 sessions × 105 minutes (planned for 90–120 min slots)
**Audience:** Students who completed Weeks 1–6 (Python, data analysis, classical ML, neural networks from scratch, PyTorch, CNNs)
**Hardware needed this week:** Laptop (CPU is sufficient). **No LicheeRV Nano board is required** until Week 10; no TPU-MLIR or gateware is run this week.
**Primary demo files:** `demos/week07_demo_1_edge_budget.py`, `demos/week07_demo_1_edge_budget.ipynb`, `demos/week07_demo_2_deployment_pipeline_checklist.ipynb`
**Reference results:** `demos/artifacts/edge_budget_results.json`, `demos/artifacts/pipeline_readiness.json`, `demos/artifacts/memory_budget_chart.png`
**Slide decks:** `slides/session-1.md` (27 slides), `slides/session-2.md` (27 slides)

---

## 1. At a glance

| Item | Detail |
|---|---|
| Central task | Decide whether an application belongs at the edge, and defend a memory/compute/latency budget and deployment plan |
| Models | TinyCNN (105,866 params, MNIST 28×28), CIFAR10CNN (666,538 params, CIFAR-10 32×32), Detector-D (illustrative 30,000,000 params, 640×640, 47.2 GFLOPs) |
| Verified stack | Python 3.12, NumPy 1.26.4, Matplotlib 3.10.9 (chart only), Jupyter/ipykernel |
| Verified hardware facts | SG2002: pin-selectable 1 GHz RISC-V C906 or Arm Cortex-A53 big core, 700 MHz C906 coprocessor, 8051 low-power core, 1 TOPS INT8 NPU (BF16 supported), 256 MiB DDR3 SiP (2 Gbit; vendor label "256 MB"), 4-lane MIPI CSI, Buildroot/Debian, Wi-Fi 6/BLE on W, 100M Ethernet on E; beta PCB rev 70405 limited to 0.5 TOPS |
| Reference budgets | 120 MiB working budget (256 − 64 OS − 24 runtime − 16 I/O − 32 headroom); 30 FPS = 33.333 ms period; 8 ms overhead → 25.333 ms inference budget |
| Reference fit | TinyCNN INT8 0.125 MiB; CIFAR10CNN INT8 0.698 MiB; Detector-D INT8 34.860 MiB (fits); Detector-D FP32 139.441 MiB (over by 19.441 MiB) |
| Reference bandwidth | 1080p30 JPEG 10:1: 622,080 B/frame, 149.299 Mbit/s per camera, 1.194 Gbit/s for 8; 10 Mbit/s link → 497.664 ms transfer, 562.664 ms cloud round trip vs 33 ms edge (17.05×) |
| Reference fallback | +13.0 ms turns a clean 38.46/33.90 FPS profile into 25.64/23.53 FPS (misses 30) |
| Reference benchmark simulator | Synthetic, seed 42: median 18.042 ms (55.43 FPS), p95 19.490, p99 30.161; 37/1,000 deadline misses (3.70%) |
| Key tools | Pure Python/NumPy; no ONNX, ONNX Runtime, TPU-MLIR, or `cviruntime` execution this week |
| Assessment evidence | Three exercises (formative), 30-point quiz, 20-point Edge Deployment Feasibility Brief |
| Bridge | Week 8 exports to ONNX, quantizes (dynamic + static PTQ), and benchmarks accuracy/size/latency on TinyCNN; Week 9 compiles for the SG2002 NPU |

### The one-sentence takeaway

> Edge AI trades a network round trip for a local computation budget: know which constraint binds — latency, bandwidth, privacy, power, memory, or compute — and check it with arithmetic.

Repeat this sentence at the start and end of both sessions. Every formula, example, and exercise connects back to it.

---

## 2. Learning objectives and evidence

By the end of Week 7, students should be able to:

| # | Objective | Evidence in module | Instructor checks for |
|---|---|---|---|
| LO1 | Compare cloud and edge AI across latency, bandwidth, privacy, and power; use "ultra-low latency", not "zero latency" | Session 1 §§2–3; Checkpoint 1; Exercise 1; Quiz A1–A3, C2(b) | Correct arithmetic; correct phrase; names the binding constraint; recognises hybrid |
| LO2 | Explain embedded constraints (RAM, storage, power, thermal) and match workloads to CPU, GPU, or NPU | Session 1 §§4–5; Checkpoint 2; Quiz A4, B1 | 120 MiB budget; thermal throttling; 3 W vs 0.345 W duty-cycle example; correct processor for each job |
| LO3 | Describe SG2002/LicheeRV Nano subsystems with correct facts and limits | Session 1 §7; Quiz A5, B2; kit check | Pin-selectable big core (not simultaneous), 700 MHz C906, 8051, 1 TOPS INT8/BF16, 256 MiB (2 Gbit), 4-lane MIPI CSI, W/E variants, beta 0.5 TOPS |
| LO4 | Compute parameter memory (FP32/FP16/INT8; bytes, MB, MiB) and convolution MACs/FLOPs | Session 2 §§2.1–2.2; Checkpoint 3; Exercise 2; Quiz A6, A7, C1(a–b) | Bytes per value; MB vs MiB; 1 MAC = 2 FLOPs; output-size formula; bias counting |
| LO5 | Compute latency, throughput (FPS), and frame budgets; interpret median vs p95 | Session 2 §§2.3, 3.1; Checkpoint 4; Exercise 2; Quiz A8, C1(c) | Adds overhead; median passes/p95 fails; 25.333 ms budget; resolution 4× |
| LO6 | Build a memory/compute budget against 120 MiB, including reserves and activations | Session 2 §§3.2–3.3; Checkpoints 3–4; Exercise 2; Quiz B3, C2(a) | Weights + 2 × largest activation; Detector FP32 over; INT8 fits; full-board check |
| LO7 | Compare quantization (dynamic/static PTQ/QAT), pruning, distillation, resolution | Session 2 §4; Exercise 2 Task 7(c); Assignment Step 5; Quiz A9, B4, C2(c) | Static PTQ is NPU path; unstructured vs structured; distillation; resolution risk; ordering |
| LO8 | Map the pipeline, plan calibration/benchmark, diagnose fallback and readiness | Session 2 §§5–6; Demo 2; Exercise 3; Quiz A10, B5, C2(c) | Stage order; ONNX + calibration → TPU-MLIR CV18xx → `.cvimodel` → `cviruntime`; 100–1,000 train images; median/p95/soak; fallback budget |

A student who only reads the slides has not met the objectives. Ask them to **calculate**, **decide**, and **defend** with numbers.

---

## 3. Session 1 plan (105 minutes) — Why edge AI? Constraints, chips, and the SG2002

| Time | Section | Content | Instructor action | Materials |
|---|---|---|---|---|
| 0:00–0:05 | 1. Welcome & roadmap | Weeks 1–6 → Week 7 → Week 8; Session 1 objectives; agenda | Read the takeaway; state that no board is needed; show the roadmap | Slides 1–3 |
| 0:05–0:16:30 | 2. Why edge AI? | Definitions; cloud round trip; four-axis comparison; Three Ls | Use one product example per axis; derive 33 ms local path; correct "zero latency" | Slides 4–7 |
| 0:16:30–0:29:30 | 3. Worked example & Checkpoint 1 | Eight cameras on 10 Mbit/s; when cloud still wins; Checkpoint 1 and answers | Work the frame/rate/transfer arithmetic live; give 2 min silent + 1 min pair; reveal answers | Slides 8–11 |
| 0:29:30–0:36:00 | 4. Embedded constraints | RAM, storage, power, thermal; interaction; energy example | Write 256 − 64 − 24 − 16 − 32 = 120 MiB; work 37 Wh / 0.345 W | Slides 12–13 |
| 0:36:00–0:47:00 | 5. Processors & Checkpoint 2 | CPU vs GPU vs NPU; inside an NPU; Checkpoint 2 | Use job-matching; give 2 min individual + 1 min compare; do not reveal before break | Slides 14–16 |
| 0:47–0:57 | Break | — | Keep break card; resume at 0:57 | Slide 17 |
| 0:57–1:03:00 | 6. Answers & TOPS | Checkpoint 2 answers; peak vs sustained; 47.2 ms → 188.8 ms | Reveal answers; correct "CPU runs PyTorch" slip; do the 1 TOPS arithmetic | Slides 18–19 |
| 1:03–1:19:30 | 7. SG2002 & LicheeRV Nano | SoC specs; block diagram; board variants/interfaces/OS; design implications | Flag the draft-PDF corrections; point to every block; beta 0.5 TOPS | Slides 20–23; `slides/figures/sg2002-block.svg` |
| 1:19:30–1:33:00 | 8. Applications, misconceptions, takeaways | Six application areas; five myths; key takeaways | Ask "which L binds?"; cover the Reality column; recite takeaway | Slides 24–26 |
| 1:33–1:45:00 | 9. Wrap-up | Exercise 1, reading, kit check, exit ticket, Session 2 preview | Give 1 min exit ticket; take two volunteers; hold for questions | Slide 27 |

### Session 1 teaching notes

- **Start with the board, not a definition.** "The LicheeRV Nano has a 1 TOPS INT8 NPU and 256 MiB of memory shared with Linux. Our Week 6 CIFAR-10 CNN has 666,538 parameters — 2.666 MB in FP32. A 30-million-parameter detector needs 120 MB in FP32, 114.441 MiB. Why is that a problem?" Let students discover that weights plus activations plus OS must fit.
- **Use the word "activation" carefully.** Parameters are fixed; activations grow with input and batch. The model file never contains activation buffers; Session 2 makes this explicit.
- **Correct the draft-PDF facts explicitly.** The SG2002 has a **pin-selectable** 1 GHz big core (RISC-V C906 *or* Arm Cortex-A53), a separate **700 MHz C906 coprocessor**, and an **8051 low-power core**. It is not "a RISC-V core combined with an Arm core". Memory is **256 MiB DDR3 SiP (2 Gbit; vendor label "256 MB")**. Beta PCB revision **70405** is limited to **0.5 TOPS**.
- **"Zero latency" is banned.** The local path is 33 ms in the course plan; call it **ultra-low latency**. If a student writes "zero latency", ask them to account for capture, inference, and post-processing.
- **Do not skip the arithmetic.** Work 6,220,800 B → 6.221 MB / 5.933 MiB; 149.299 Mbit/s × 8 = 1.194 Gbit/s; 622,080 × 8 / 10^7 = 497.664 ms; + 40 + 25 = 562.664 ms; 562.664 / 33 = 17.05×. Have students predict before revealing.
- **Thermal throttling is a sustained limit.** Short benchmarks can overstate performance; the Week 10 benchmark plan includes a soak. A sealed enclosure traps heat.
- **TOPS is a peak.** 47.2 GFLOPs at 1 TOPS is 47.2 ms at 100% utilization, 188.8 ms at 25%; 320×320 is 11.8 ms peak, 47.2 ms at 25%, 23.6 ms at 50%. Peak does not predict latency.
- **Keep the tone practical.** Every hardware fact should answer "so what does it mean for my model?" (120 MiB, INT8 `.cvimodel`, CPU does preprocessing, revision 70405).

---

## 4. Session 2 plan (105 minutes) — Thinking like an edge engineer

| Time | Section | Content | Instructor action | Materials |
|---|---|---|---|---|
| 0:00–0:07 | 1. Welcome & four questions | Recap; LO4–LO8; fit / fast / change / ship | State the four questions; map the session | Slides 1–3 |
| 0:07–0:18:30 | 2. Weight memory and FLOPs | Parameter memory; MB/MiB; three-model table; MAC/FLOP formula; peak floors | Derive 903,168 MACs and 59.45 µs live; predict TinyCNN INT8 | Slides 4–6 |
| 0:18:30–0:25:30 | 3. Checkpoint 3 | Three calculations and answers | 3 min individual; reveal step by step; catch MB/MiB slips | Slides 7–8 |
| 0:25:30–0:40:00 | 4. Latency, resolution, memory fit | 33.333/25.333 ms; median/p95; 640→320; 120 MiB budget; Detector-D verdict | Write 256 − 136 = 120; work 25.000 MiB activations; reveal FP32 overflow | Slides 9–12; `slides/figures/memory-budget.svg`; Demo 1 outputs |
| 0:40–0:47:00 | 5. Checkpoint 4 | Warehouse budget decision | 2 min individual + 1 min pair; do not reveal before break | Slides 13 |
| 0:47–0:57 | Break | — | Keep break card; resume at 0:57 | Slide 14 |
| 0:57–1:04:00 | 6. Answers & levers | Checkpoint 4 answers; four optimization levers | Resolve; ask "what if accuracy fails?"; introduce trade-off table | Slides 15–16 |
| 1:04–1:15:30 | 7. Quantization and lever choice | Dynamic/static PTQ/QAT; pruning; distillation; resolution; ordering; Week 8 preview | Preview numbers honestly; stress static PTQ is NPU path; one factor at a time | Slides 17–19; `slides/figures/optimization-workflow.svg` |
| 1:15:30–1:32:00 | 8. Fallback and pipeline | Operator audit; +13 ms; pipeline; TPU-MLIR commands; readiness gates | Walk Demo 2 outputs; show the command plan but say it is not executed; stress NMS on CPU | Slides 20–23; `slides/figures/deployment-pipeline.svg`; Demo 2 outputs |
| 1:32–1:40:30 | 9. Benchmark and capstone | Benchmark protocol/simulator; 37/1,000 misses; final-project brief; kit check | Distinguish simulated from measured; walk kit list; beta warning | Slides 24–25 |
| 1:40:30–1:45:00 | 10. Assignment and wrap-up | 20-point feasibility brief; homework; exit ticket; Week 8 preview | Walk deliverables and rubric; 1 min exit ticket | Slides 26–27 |

### Session 2 teaching notes

- **Demo 1 and Demo 2 are pre-executed.** Show the notebooks/outputs rather than running long code; each notebook runs in about 1 s if you do run it. The JSON files are the canonical record. Do not let students think the simulator is an SG2002 measurement.
- **Use the 120 MiB budget consistently.** 256 − 64 OS − 24 runtime − 16 I/O − 32 headroom = 120 MiB. Activation estimate = 2 × largest feature map (input + output buffer); it is a planning estimate, not a measured peak. TinyCNN's largest map is its first convolution, 16×28×28 = 12,544 elements: 2 × 12,544 × 1 B = 0.024 MiB of INT8 activations, total 0.125 MiB with 0.101 MiB of weights. Detector-D FP32 activations are `2 × 3,276,800 × 4 B = 25.000 MiB`; total 139.441 MiB, over by 19.441 MiB. INT8 activations are 6.250 MiB; total 34.860 MiB.
- **Separate the two decisions.** Edge vs cloud is a placement decision (worksheet); "does it fit" is a memory budget; "is it fast enough" is compute/latency. A scenario can be edge and still need optimization. The warehouse robot is exactly that: score 7/10 edge, but FP32 does not fit and the 640×640 peak floor is 47.2 ms.
- **Static PTQ is the NPU path.** Dynamic quantization computes activation ranges at runtime; it is a CPU baseline. Static PTQ fixes them with a representative calibration set (about 100–1,000 images; course 300 train images, 30 per class, seed 42). QAT is the accuracy fallback. Use Week 8's honest preview: static INT8 lost 0.05 pp on TinyCNN; dynamic INT8 was slower on a desktop CPU.
- **Pruning alone does not guarantee faster inference.** Dense NPU kernels continue multiplying zeros, and a dense file stays the same size unless sparse storage is used. Removing whole filters can speed up dense hardware, but typically requires fine-tuning.
- **Fallback arithmetic.** 6.0 + 4.0 + 2 × 1.5 = 13.0 ms. Clean: 18 + 8 = 26 ms (38.46 FPS), p95 21.5 + 8 = 29.5 ms (33.90 FPS). Fallback: 31 + 8 = 39 ms (25.64 FPS), p95 34.5 + 8 = 42.5 ms (23.53 FPS). Keep NMS on the CPU as post-processing; replace `GridSample` or budget its fallback. These numbers are illustrative, not an SG2002 measurement.
- **Pipeline order.** Train/freeze → export ONNX → operator audit → calibration → TPU-MLIR CV18xx → `.cvimodel` → `cviruntime` → benchmark. The official CV18xx appendix illustrates `cv183x`; `model_deploy.py` supports `cv181x`, the course target. Do not invent flags; Week 9 confirms against the installed toolchain.
- **Benchmark like a scientist.** The simulator's first-10 mean (34.241 ms, 29.20 FPS) includes warm-up and misleads; the steady median is 18.042 ms (55.43 FPS), p95 19.490 ms (51.31 FPS), p99 30.161 ms (33.16 FPS). 37/1,000 frames (3.70%) exceed the 25.333 ms inference budget. Report median, p95, p99, misses, and soak; do not report only the median.
- **Capstone and kit.** The final project is camera → preprocess → INT8 `.cvimodel` → NPU → post-process → output. Confirm board variant (B/E/W/WE), 4-lane MIPI CSI camera, USB-C power/data, TF card, and network; check beta revision 70405 (0.5 TOPS); plan a thermal soak.

---

## 5. Core content and worked examples

### 5.1 Key definitions

- **Edge AI:** inference on or near the data source; **cloud AI:** inference in a remote data centre.
- **Latency:** time per inference at batch 1 (ms). **Throughput (FPS):** `1000 / latency_ms` at batch 1.
- **Median / p95:** typical run / threshold 95% of runs meet or beat (5% are slower).
- **Parameter / activation:** fixed learned weights / runtime intermediate tensor that scales with input and batch.
- **MAC / FLOPs:** multiply–accumulate (`a*b + c`) / floating-point operations; **1 MAC = 2 FLOPs**.
- **TOPS:** trillions of operations per second; `1 TOPS = 10^12 FLOPs/s` in this course.
- **SoC / NPU / CPU / GPU:** system-on-chip / neural processing unit / central processing unit / graphics processing unit.
- **PTQ / QAT:** post-training quantization / quantization-aware training. **Calibration:** small representative sample used to fix activation ranges for static PTQ.
- **Runtime memory:** weights + activations + runtime/driver + OS + I/O buffers + headroom.
- **Thermal throttling:** clock/power reduction when the chip reaches a temperature limit.
- **Operator fallback:** an unsupported operator executes on the CPU, potentially splitting the NPU graph and adding copies.

### 5.2 Size, compute, latency formulas

```text
weight_bytes = parameters x bytes_per_parameter     (FP32 4, FP16 2, INT8 1)
MB = bytes / 10^6              MiB = bytes / 2^20
MACs = H x W x Cout x Cin x Kh x Kw     (dense conv, groups = 1; H x W = output)
linear MACs = fan_in x fan_out
FLOPs = 2 x MACs
peak_ms = FLOPs / 10^12 x 1000
time_ms(u) = peak_ms / u
FPS = 1000 / latency_ms
frame_period_ms = 1000 / target_FPS
inference_budget_ms = frame_period_ms - overhead_ms
runtime_bytes = weights_bytes + 2 x largest_activation_elements x bytes_per_value
transfer_ms = nbytes x 8 / (link_mbps x 10^6) x 1000
cloud_ms = transfer_ms + RTT_ms + cloud_inference_ms
```

### 5.3 Reference arithmetic (all verified in Demo 1)

- TinyCNN: 105,866 params; FP32 423,464 B = 0.423 MB = 0.404 MiB; FP16 0.212 MB; INT8 0.106 MB = 0.101 MiB; 1,117,056 MACs = 2.234 MFLOPs; peak 2.234 µs.
- CIFAR10CNN: 666,538 params; FP32 2,666,152 B = 2.666 MB = 2.543 MiB; INT8 0.667 MB = 0.636 MiB; 29,723,136 MACs = 59.446 MFLOPs; peak 59.45 µs.
- Detector-D: 30,000,000 params; FP32 120.000 MB = 114.441 MiB; INT8 30.000 MB = 28.610 MiB; 23.6 GMACs = 47.2 GFLOPs; peak 47.2 ms; 50% 94.4 ms; 25% 188.8 ms; 320×320 → 11.8 GFLOPs / 11.8 ms peak / 23.6 ms at 50%.
- 120 MiB working budget: 256 − 64 − 24 − 16 − 32.
- Runtime memory: TinyCNN INT8 0.125 MiB, FP32 0.500; CIFAR10CNN 0.698 / 2.793; Detector-D INT8 34.860, FP32 139.441 (over by 19.441). Largest activation elements: 12,544 (TinyCNN first conv, 16×28×28) / 32,768 / 3,276,800.
- Eight 1080p30 cameras: raw 6,220,800 B/frame → 1.493 Gbit/s per camera → 11.944 Gbit/s; JPEG 10:1 622,080 B → 149.299 Mbit/s per camera → 1.194 Gbit/s. 10 Mbit/s link: transfer 497.664 ms; round trip 562.664 ms; raw transfer 4,976.64 ms, round trip 5,041.64 ms; edge 33 ms; speedups 17.05× and 152.78×.
- Energy: 10,000 mAh × 3.7 V = 37 Wh; 3 W → 12.3 h; 10% duty (3 W 1 min/10 min + 0.05 W) → 0.345 W → 107.2 h = 4.47 days.
- Benchmark simulator: first-10 mean 34.241 ms (29.20 FPS); median 18.042 ms (55.43 FPS); p95 19.490 (51.31); p99 30.161 (33.16); 37/1,000 > 25.333 ms; e2e median 26.042 (38.40), p95 27.490 (36.38), p99 38.161 (26.20).
- Fallback: +13.0 ms; clean 38.46/33.90 FPS; fallback 25.64/23.53 FPS.

### 5.4 SG2002 / LicheeRV Nano facts to state exactly

- Big core: **1 GHz RISC-V Xuantie C906 or Arm Cortex-A53, pin-selectable**; not simultaneous.
- Coprocessor: **700 MHz RISC-V C906**.
- Low-power core: **8051** (25–300 MHz per Sipeed wiki).
- NPU: **1 TOPS INT8**, **BF16 supported**.
- Memory: **256 MiB DDR3 SiP** (2 Gbit; vendor label "256 MB").
- Camera: **4-lane MIPI CSI (22-pin)**, dual CSI split; display 2-lane MIPI DSI (31-pin); USB 2.0 OTG Type-C; TF card / SD NAND.
- Network: **Wi-Fi 6 + BLE on W**, **100M Ethernet on E**; variants B/E/W/WE.
- OS: **Buildroot Linux or Debian**; size 22.86 × 35.56 mm.
- Beta PCB revision **70405** is limited to **0.5 TOPS**.

---

## 6. Demo, lab, and exercise instructions

### 6.1 Demo 1 — `week07_demo_1_edge_budget`

- **Run:** from the module root, `python demos/week07_demo_1_edge_budget.py` (under 1 s), or open `demos/week07_demo_1_edge_budget.ipynb` and run top to bottom (~1 s).
- **Show:** the SG2002 constants; layer tables for TinyCNN/CIFAR10CNN; weight memory table; FLOPs and peak floors; frame budgets and median/p95 example; resolution scaling; 120 MiB budget and fit verdict; bandwidth/transfer table; energy example; worksheet; chart; self-check.
- **Key talking points:** weights alone are not runtime memory (Detector-D FP32); MB vs MiB; peak vs utilization; median vs p95; 1.194 Gbit/s vs a 10 Mbit/s link.
- **Outputs:** `artifacts/edge_budget_results.json`, `artifacts/memory_budget_chart.png`. If Matplotlib is missing, the JSON is still written.
- **Do not claim:** these are SG2002 measurements. They are exact arithmetic from specs plus labelled planning assumptions.

### 6.2 Demo 2 — `week07_demo_2_deployment_pipeline_checklist`

- **Run:** open `demos/week07_demo_2_deployment_pipeline_checklist.ipynb` and run top to bottom (~1 s).
- **Show:** the seven stages; operator audit for Profiles A, B, B_fixed; calibration plan and sizes; TPU-MLIR command plan (plan only); `cviruntime` skeleton (plan only); benchmark simulator; fallback cost; readiness gates; self-check.
- **Key talking points:** 10/10 vs 10/12 coverage; NMS on CPU post-processing; +13.0 ms fallback; `--processor cv181x`; 100–1,000 calibration images; 37/1,000 deadline misses; 5/5 vs 4/5 gates.
- **Outputs:** `artifacts/pipeline_readiness.json`.
- **Do not claim:** ONNX export, TPU-MLIR compilation, or `.cvimodel` execution happened. Week 8 does the export, Week 9 compiles with TPU-MLIR, and Week 10 executes the `.cvimodel` with `cviruntime`.

### 6.3 Exercises

| Exercise | Time | In-class use | Key checks |
|---|---:|---|---|
| `exercise_1_cloud_vs_edge.ipynb` | ~25 min | Assign at end of Session 1; start in class if time | 6,220,800 B raw; 497.664 ms transfer; 562.664 ms round trip; 17.05×; worksheet 7/8/5/0 |
| `exercise_2_model_budget.ipynb` | ~30 min | Assign at end of Session 2 | 105,866/666,538 params; 0.125/0.698/34.860/139.441 MiB; 24/28 ms → 31.25/27.78 FPS |
| `exercise_3_deployment_pipeline.ipynb` | ~30 min | Assign at end of Session 2 / homework | order; 10/10, 10/12, 10/10; +13.0 ms; 37/1,000; 5/5, 4/5, 5/5 |

Fully executed solutions are in `exercises/solutions/`; key values are in `exercises/README.md`. Student notebooks have zero outputs; do not distribute the solutions before the due date.

---

## 7. Troubleshooting

| Symptom | Likely cause | Fix |
|---|---|---|
| `ModuleNotFoundError: numpy` or `matplotlib` in Jupyter | Kernel not the environment where requirements were installed | Install into the kernel's environment or register the `coursevenv` kernel |
| Matplotlib `Axes3D` warning | Environment contains multiple Matplotlib installs | Harmless; Demo 1 filters this specific warning. Chart still writes. |
| Chart not created | Matplotlib missing | Optional; JSON is still written; install `matplotlib` for the chart |
| Notebook cannot import `week07_support` | Run from another directory | Run from `demos/` or the module root; the notebook searches both |
| Student gets a number 4.86% larger in "MB" than the key | Used decimal MB for MiB | Recheck `bytes / 1,048,576`; label MB vs MiB |
| Student's FLOPs are half the key | Forgot `1 MAC = 2 FLOPs` | Multiply MACs by 2; state the convention |
| Student's latency FPS is ~41.67 instead of 31.25 | Divided 1000 by 24 ms and forgot overhead | Add 8 ms first: 32 ms → 31.25 FPS |
| Student says "zero latency" | Repeated the draft wording | Correct to **ultra-low latency**; the local path still takes 33 ms |
| Student says SG2002 runs RISC-V and Arm together | Draft wording | Big core is **pin-selectable**; 700 MHz C906 is a separate coprocessor |
| Student says 256 MB = 256 million bytes | Vendor label confusion | 2 Gbit = 256 MiB = 268,435,456 bytes |
| Student expects `.pt` to run on NPU | Missed the pipeline | PyTorch/ONNX are converted to `.cvimodel` by TPU-MLIR; `cviruntime` runs it |
| Student treats simulator as SG2002 data | Confused synthetic with measured | Repeat: seed-42 simulator is for protocol; board measurements happen in Week 10 |
| TPU-MLIR command run fails | Week 7 does not run it; flags/version may differ | Do not run it this week; Week 9 verifies against installed toolchain. Official appendix uses `cv183x`; `cv181x` is in `model_deploy.py` choices. |
| Assignment brief is under/over word count | Ignored exclusions | 400–600 words excluding headings, tables, code |

---

## 8. Assessment summary

| Component | Format | Points | LOs | Evidence / notes |
|---|---|---:|---|---|
| Exercises (formative) | 3 notebooks, solutions provided | — | LO1, LO4–LO8 | Not graded summatively; completion/participation |
| Quiz | 10 MCQ (1) + 5 short answer (2) + 2 applied calculations (5) | 30 | LO1–LO8 | 30 min, individual, closed-book, formula sheet; key in `quiz/answer-key.md` |
| Assignment | Edge Deployment Feasibility Brief (scenario choice, budget, cloud-vs-edge, levers, pipeline, risks/kit) | 20 | LO1–LO8 | Rubric in `assignment/rubric.md`; 400–600 words + `budget.json`, `pipeline.md`, `assumptions.md`; "Tools used" disclosure |

- **Quiz item map:** A1–A3 LO1; A4 LO2; A5 LO3; A6–A7 LO4; A8 LO5; A9 LO7; A10 LO8; B1 LO2; B2 LO3; B3 LO6; B4 LO7; B5 LO8; C1 LO4/LO5; C2 LO1/LO6/LO7/LO8. LO totals sum to 30 (see answer key).
- **Assignment rubric weights:** completeness/reproducibility 4; model memory/compute/latency budget 5; cloud-vs-edge and optimization levers 4; pipeline/calibration/benchmark/fallback 4; hardware risks/kit/communication 3. Total 20.
- **No single correct answer** for the assignment's latency, link, or optimization choices; grade method, explicit assumptions, internal consistency, and reasoning. Reference anchors are in `assignment/rubric.md`.
- **"Tools used" disclosure is required** in `brief.md`; missing disclosure caps Criterion 1 at Proficient.
- **Common quiz traps:** MB vs MiB; forgetting the 8 ms overhead; forgetting 2× for FLOPs or activations; "zero latency"; simultaneous RISC-V+Arm; "256 MB = 256 million bytes"; 30M INT8 = 120 MB; dynamic quantization for NPU; unstructured pruning speeds up dense NPU; calibrating on test data.

---

## 9. Bridge to Week 8

Week 7 produces the **plan**; Week 8 produces the **measurements**:

| Week 7 concept | Week 8 execution |
|---|---|
| Weight memory table; FP32 vs INT8 | Measure ONNX FP32, dynamic INT8, and static INT8 file sizes; compare with raw weight bytes |
| FLOPs and latency budget | Measure median/p95 latency on CPU with warm-up and 1,000 runs; interpret why dynamic INT8 can be slower on CPU |
| Static PTQ + calibration (100–1,000 train images) | Build a 300-image MNIST calibration set (or 200-image CIFAR set for the assignment) from the training split with seed 42 |
| Detector-D memory budget | TinyCNN (105,866 params) and CIFAR10CNN (666,538 params) fit easily; Week 8 quantizes TinyCNN, and Week 9 compiles TinyCNN end to end for the SG2002 path |
| Operator audit | Week 8 extracts the actual ONNX operator list; Week 9 compares it with TPU-MLIR support and fixes fallbacks |
| Pipeline stages and `.cvimodel` | Week 8 exports `model.onnx` (opset 17, batch 1), validates parity, quantizes; Week 9 compiles to `.cvimodel`; Week 10 runs `cviruntime` |
| Benchmark plan (median/p95/soak) | Week 8 benchmarks accuracy, size, latency on the full test set; Week 10 benchmarks on the board |

**Handoff artifacts students should carry into Week 8:** a chosen model/checkpoint, a model card with input shape and preprocessing, a memory/compute budget, a calibration plan (train split, count, seed), and a pipeline/risk list. The Week 7 assignment is designed to be that handoff.

---

## 10. Source list

All URLs were resolved on 2026-12-30; full annotations are in `references.md`.

- **Hardware / board:** Sipeed LicheeRV Nano wiki (Introduction, Unboxing, Images, Peripheral, MMF Development Guide); SG2002 TRM v1.02; SG2002 Preliminary Datasheet V1.0-alpha; Sipeed LicheeRV-Nano-Build.
- **Toolchain:** Sophgo TPU-MLIR repository; TPU-MLIR Quick Start Appendix 02 (CV18xx Guidance); `model_deploy.py` source (processor choices); TPU-MLIR Appendix 07 (supported operations); `cviruntime` repository and `cviruntime.h`; Hu et al. (2022) TPU-MLIR paper; Seeed reCamera FastDepth walkthrough (third-party).
- **Concept papers:** Jacob et al. (2018) affine quantization; Han et al. (2015) Deep Compression; Han et al. (2015) pruning weights and connections; Hinton et al. (2015) knowledge distillation; Li et al. (2017) filter pruning; Krishnamoorthi (2018) quantization whitepaper; Nagel et al. (2021); Gholami et al. (2021).
- **Benchmarking and exchange:** Reddi et al. (2019) MLPerf Inference; MLCommons MLPerf Inference page; ONNX introduction; ONNX Runtime quantization guide; PyTorch `torch.onnx` documentation; Ultralytics export documentation.

**Source-status note:** hardware facts and toolchain command names were verified against vendor sources; the SG2002 datasheet is preliminary; the Sipeed wiki's BLE version differs between pages, so the course says "Wi-Fi 6 + BLE" without a version; the CV18xx guide's worked example uses `cv183x`, while `cv181x` is in the supported processor list and is the course target for Week 9. Nothing in Week 7 is a board or toolchain execution.
