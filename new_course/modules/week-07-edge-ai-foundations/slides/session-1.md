---
marp: true
theme: week08
paginate: true
size: 16:9
footer: From Scratch to Edge AI · Week 7 · Session 1
---

<!-- _class: lead -->

# Why edge AI? Constraints, chips, and the SG2002

## Week 7 · Session 1 — Edge AI & Hardware Foundations

105 minutes · Laptop · No board needed

> **Week 7 takeaway:** Edge AI trades a network round trip for a local computation budget: know which constraint binds — latency, bandwidth, privacy, power, memory, or compute — and check it with arithmetic.

<!--
Speaker notes (0:00–0:01:30). Welcome to Week 7. Weeks 1–6 built models that run on a laptop; today we ask what changes when the model must run on a small, fanless board in the physical world. Read the takeaway slowly. Say that Session 1 is concepts and hardware; Session 2 turns them into budgets and a deployment plan. No board is needed today.
-->

---

## Where we are: from model to edge

| Week | Question | What you build |
|---|---|---|
| 1–6 | How do I build and train a model? | Python, data analysis, classical ML, neural nets, PyTorch, CNNs |
| **7 (now)** | **Why run AI at the edge, and what has to fit?** | **A cloud-vs-edge decision and a memory/compute budget** |
| 8 | How do I measure and shrink a model? | ONNX export, INT8 quantization, a fair benchmark |
| 9 | How does the NPU run it? | TPU-MLIR compiler, `.cvimodel` |
| 10 | Does it work on the board? | Camera → NPU → output on the LicheeRV Nano |
| 11–12 | Can I ship an application? | Custom dataset, YOLO, capstone |

<!--
Speaker notes (0:01:30–0:03:30). Walk the table as a pipeline: Week 6 gave us an export-ready CNN; Week 7 names the constraints; Week 8 measures and quantizes; Week 9 compiles; Week 10 runs on the board; Week 12 is the capstone. Point out that Week 7 is a planning week, not a coding week.
-->

---

## Session 1 at a glance

**By the end of this session you can:**

- **LO1** — Compare cloud and edge AI across latency, bandwidth, privacy, and power; use "ultra-low latency", not "zero latency".
- **LO2** — Explain embedded constraints (RAM, storage, power, thermal) and match workloads to CPU, GPU, or NPU.
- **LO3** — Describe the SG2002 and LicheeRV Nano subsystems with the correct facts and limits.

**Agenda:** Welcome (5 min) → Why edge AI (24.5) → Constraints and processors (17.5) → Break (10) → TOPS and SG2002 (22.5) → Applications, misconceptions, takeaways (13.5) → Wrap-up (12) — total 105 minutes

<!--
Speaker notes (0:03:30–0:05:00). Read the three objectives; they are the Session 1 half of the module LOs. Mention the break at 0:47 and the two checkpoints at 0:23 and 0:43. Tell students the exit ticket at the end asks them to name the binding constraint for a scenario.
-->

---

## What is edge AI?

- **Edge AI** — inference on or near the device that produces the data: camera, robot, phone, field sensor.
- **Cloud AI** — the model runs in a remote data centre; the device sends data and waits for a result.
- The question is **where computation happens and what crosses the network** — not "no cloud anywhere".
- A doorbell that detects a wake word locally and uploads only an event clip is an **edge design with a cloud component**.
- An app that uploads every frame is a **cloud design**, even if it runs on a phone.

> Edge AI is a placement decision, not a slogan.

<!--
Speaker notes (0:05:00–0:08:00). Ask students to name one edge and one cloud AI product they used today; listen for phones, cameras, smart speakers, cloud photo search. Clarify that "edge" includes the device and the local gateway/network edge. Introduce inference as "running a trained model on new input". Emphasise that edge is not anti-cloud: training and updates usually stay in the cloud.
-->

---

## The cloud round trip

`capture → encode → uplink → RTT → cloud inference → downlink → action`

- **Five latency components:** capture/encode, uplink transfer, network round-trip time (RTT), cloud inference (queue + preprocess + model + post-process), downlink and action.
- **Only one of them is "the model".** The network can dominate.
- The local path still has capture, preprocessing, inference, and post-processing, but **removes transfer, RTT, and downlink**.
- Course planning numbers: **25 ms inference + 8 ms overhead = 33 ms** locally.
- That is **ultra-low latency** — not zero latency.

<!--
Speaker notes (0:08:00–0:11:00). Walk the chain left to right. Ask: "If the model takes 25 ms and the network adds 500 ms, what does optimizing the model buy you?" Very little for latency, though it may reduce bandwidth or cost. Stress the phrase "ultra-low latency"; "zero latency" is wrong because computation and capture still take time.
-->

---

<!-- _class: dense -->

## Cloud vs edge: four axes

| Aspect | Cloud AI | Edge AI |
|---|---|---|
| **Latency** | Link + RTT + queuing; hundreds of ms to seconds | Local computation only; ultra-low and predictable, but not zero |
| **Bandwidth** | Must carry raw or compressed sensor data to the data centre | Carries results, alerts, or small events; can run offline |
| **Privacy / law** | Data leaves the device and site; regulated data is hard to move | Data can stay on-device; the device itself must be secured |
| **Power** | Data-centre cost, not battery; the device still spends energy on radio | Battery, solar, or PoE; energy must be budgeted |
| **Best at** | Training, large models, batch analytics, central data, updates | Real-time decisions, constrained links, offline operation, data localisation |

<!--
Speaker notes (0:11:00–0:14:00). Use one concrete example per axis: a robot safety stop (latency), eight cameras on a 10 Mbit/s link (bandwidth), patient images (privacy), a solar field node (power). Point out that edge moves complexity to the device: memory, thermal, compiler, and field maintenance become your problem. That is the trade.
-->

---

## The Three Ls

- **Latency** — a robot that must stop before hitting a person cannot wait for a network round trip plus a cloud queue. Local processing removes the network from the critical path.
- **Limits of bandwidth** — eight 1080p cameras at 30 FPS need about **1.19 Gbit/s** even with 10:1 JPEG, and **11.94 Gbit/s** raw. A 10 Mbit/s uplink carries neither.
- **Law and privacy** — medical images, identity documents, factory drawings, and personal video may be regulated or sensitive. Keep raw data on-site; send features or alerts instead.
- **A fourth driver: power and autonomy** — solar field nodes and battery robots must work when mains or the network is absent.

<!--
Speaker notes (0:14:00–0:16:30). Ask students to map each L to the scenarios they will see in Checkpoint 1. Note that the Ls often point the same way, but not always: a clinic may want local capture and cloud specialist review, which is hybrid. The cloud remains valuable for training, updates, and batch analysis.
-->

---

## Worked example: eight cameras on a 10 Mbit/s uplink

![Cloud upload path versus local edge path for one 1080p30 JPEG frame: cloud total 562.664 ms, edge total 33 ms, 17.05 times lower](figures/edge-vs-cloud.svg)

<p class="note">Planning numbers: 1080p RGB = 6,220,800 B = 6.221 MB = 5.933 MiB; JPEG 10:1 = 622,080 B. 30 FPS: raw 1.493 Gbit/s, JPEG 149.299 Mbit/s per camera. Edge: 25 + 8 = 33 ms.</p>

<!--
Speaker notes (0:16:30–0:20:30). Work the arithmetic live from the figure. Frame: 1920 x 1080 x 3 = 6,220,800 B; JPEG 10:1 = 622,080 B. At 30 FPS, JPEG is 149.299 Mbit/s per camera; eight are 1.194 Gbit/s. Transfer over 10 Mbit/s: 622,080 x 8 / 10^7 = 497.664 ms; add 40 ms RTT and 25 ms cloud inference = 562.664 ms. Edge is 33 ms: 17.05x faster. Raw is 5,041.640 ms: 152.78x. Ask: "Why is the raw path even worse? What does that imply for uploading video?"
-->

---

## When the cloud still wins

| Scenario | L | B | P | R | S | Total | Decision |
|---|---:|---:|---:|---:|---:|---:|---|
| Warehouse safety camera, 20 mobile robots | 2 | 2 | 1 | 1 | 1 | 7 | Edge |
| Solar crop-monitoring camera, 200 field nodes | 1 | 2 | 1 | 2 | 2 | 8 | Edge |
| Clinic image triage, 5 sites, sensitive images | 1 | 1 | 2 | 0 | 1 | 5 | Hybrid |
| Archived drone imagery analytics | 0 | 0 | 0 | 0 | 0 | 0 | Cloud |

- Worksheet: L, B, P, R, S each 0–2; **≥ 7 edge**, **4–6 hybrid**, **≤ 3 cloud**.
- The worksheet is a discussion aid; the hardware fit check and the accuracy requirement still decide.

<!--
Speaker notes (0:20:30–0:23:00). Point to the archive row: batch, non-sensitive, latency-tolerant data belong on a central GPU cluster. The clinic row is hybrid: privacy pushes local capture or pre-screening, while specialist review and model updates push a cloud component. Stress that the worksheet is not a law; it makes assumptions visible. Ask which row they would challenge and why.
-->

---

## Checkpoint 1 — cloud, edge, or hybrid?

1. A factory detects missing grommets on a conveyor moving **20 parts per second**; drawings are confidential; the line runs 24/7.
2. A research group analyzes **50,000 archived drone images** for a monthly crop-yield report; the images are public and already in the cloud.
3. A clinic network triages **500 images per day**; patient images are regulated, and specialist review happens centrally.

> Decide each one, and name the strongest reason. Two minutes on your own, then compare with a neighbour.

<!--
Speaker notes (0:23:00–0:27:00). Give 2 minutes silent thinking, 1 minute pair discussion, then take two or three responses. Listen for "real-time", "bandwidth", "private", "batch", "hybrid". Do not reveal answers until the next slide. Push students to say which L is binding.
-->

---

## Checkpoint 1 — answers

1. **Edge (or mostly edge).** Hard real-time at 20 parts/s, confidential drawings, and a continuous stream favor local inference; only counts and defect records leave the line.
2. **Cloud.** Latency-tolerant, batch, non-sensitive, and central compute scales more cheaply than 200 small boards.
3. **Hybrid.** Regulation favors local capture or pre-screening; central specialist review and model updates justify a cloud component. Raw sensitive images should not be uploaded.

> If you answered "edge" for everything, re-read the archive case; if "cloud" for everything, re-read the factory case.

<!--
Speaker notes (0:27:00–0:29:30). Walk each answer and name the binding constraint. Ask students who changed their mind to say what number or fact did it. Bridge: "Now that we know why edge exists, what makes an edge device different from a laptop?"
-->

---

<!-- _class: compact -->

## Embedded constraints: the four walls

- **RAM** — the SG2002 has **256 MiB DDR3 SiP** (2 Gbit; vendor label "256 MB") shared with Linux. Planning reserves: 64 MiB OS, 24 MiB runtime, 16 MiB camera/I/O, 32 MiB headroom → **120 MiB** for weights + activations.
- **Storage** — TF card or SD NAND. A 30M-parameter FP32 model needs **120 MB** of raw weights (30 MB in INT8); datasets, logs, and model versions compete for space.
- **Power** — USB Type-C (5 V typical), battery, or solar. Energy per inference and average power matter, not just peak current.
- **Thermal** — no fan in a sealed enclosure. When the chip reaches its limit, **thermal throttling** lowers clocks and power; short bursts overstate sustained performance.

<!--
Speaker notes (0:29:30–0:33:00). Make the four walls concrete. For RAM, write 256 - 64 - 24 - 16 - 32 = 120 MiB. For storage, compare 120 MB FP32 with 30 MB INT8; the vendor's "256 MB" is 256 MiB, not 256 million bytes. For power, mention the 37 Wh battery example coming next. For thermal, ask why a benchmark measured for 10 seconds could be misleading.
-->

---

<!-- _class: compact -->

## Constraints interact

- **Energy is duty cycle, not just peak power.** 10,000 mAh at 3.7 V = **37 Wh**.
  - At 3 W continuously: `37 / 3 = 12.3 h`.
  - At 10% duty (3 W for 1 min per 10 min, 0.05 W asleep): `0.1 × 3 + 0.9 × 0.05 = 0.345 W` → **107.2 h ≈ 4.47 days**.
- **Memory is shared.** Weights + activations + runtime + OS compete; a model file alone is not a memory budget.
- **Thermal limits are sustained limits.** A sealed box keeps out rain and dust but traps heat; soak-test in the enclosure.
- **Power and thermal can force a design change**: lower resolution, a smaller model, or a lower frame rate.

> The binding constraint is rarely the one students expect. Compute the budget before choosing the model.

<!--
Speaker notes (0:33:00–0:36:00). Work the energy arithmetic line by line. Emphasise these are illustrative planning numbers, not board measurements; students will measure duty cycle in the field. Connect back to the solar crop camera: waking the camera and radio dominates energy, not the multiply-accumulates. Ask which two constraints interact most on a fanless solar node.
-->

---

<!-- _class: dense -->

## CPU, GPU, NPU: three designs, three jobs

| Processor | Design | Strength | Weakness | Role on the LicheeRV Nano |
|---|---|---|---|---|
| **CPU** | Few complex cores, branch prediction, large caches | Sequential logic, control, general-purpose code, OS | Lower parallel throughput for dense math | Linux, camera pipeline, preprocessing, post-processing, networking |
| **GPU** | Many simple parallel cores (SIMT) | High throughput for training and parallel workloads | High power and area; too large for a tiny board | Training in the cloud; larger edge boards |
| **NPU** | Fixed-function MAC arrays, local SRAM, reduced precision | Efficient dense tensor operations, especially INT8 | Narrow operator support; needs a compiler and converted model | Executes the compiled `.cvimodel` |

<!--
Speaker notes (0:36:00–0:40:00). Ask students to place each computation: training a 10M-parameter model (GPU cluster), running Linux and resizing frames (CPU), classifying a frame at 30 FPS (NPU), listening for a button press at low power (8051 low-power core). Stress that NPUs trade flexibility for efficiency; an unusual operator may not run on the NPU.
-->

---

## Inside the NPU

- **MAC arrays** — a multiply–accumulate computes `a × b + c`; a 2D array computes many dot products in parallel, exactly what convolution and dense layers need.
- **Local SRAM and data reuse** — avoid main-memory traffic. Most energy in a large model goes to moving data, not arithmetic.
- **Precision** — the SG2002 NPU is rated **1 TOPS INT8** (8-bit integer) and supports **BF16** (16-bit brain float). The 1 TOPS rating is for INT8, not every precision.
- **Operator support** — the NPU runs what its compiler knows. An unsupported activation or custom layer may fall back to the CPU, splitting the graph and adding copies.

> The CPU still does real work: capture, resize, normalize, NMS, display, network.

<!--
Speaker notes (0:40:00–0:43:00). Explain MAC as one multiply and one add. Use the data-movement point: a 30M-parameter INT8 model is 30 MB; reading it is already a bandwidth cost. Clarify that BF16 is supported but the 1 TOPS rating is INT8 throughput; do not invent a BF16 TOPS number. Mention that operator support becomes a checklist in Session 2 and a compiler job in Week 9.
-->

---

## Checkpoint 2 — match the processor

Which processor class should do each job on the LicheeRV Nano?

1. Run Linux, handle SSH, and preprocess camera frames.
2. Execute a 30 FPS CNN classifier on the 1 TOPS INT8 NPU.
3. Train a 10-million-parameter model on a large image dataset.
4. Stay alive at very low power and detect a button press while the big cores sleep.

> Write your answers; we will check them after the break.

<!--
Speaker notes (0:43:00–0:47:00). Give 2 minutes to answer individually and 1 minute to compare. Do not reveal answers before the break. Note that job 2 uses the NPU for the model, but the CPU still does capture and post-processing. Tell students the break is 10 minutes and we return at 0:57.
-->

---

<!-- _class: lead -->

# Break — 10 minutes

We return at **0:57**

Think about: which constraint binds in your final-project idea — latency, bandwidth, privacy, power, memory, or compute?

<!--
Speaker notes (0:47:00–0:57:00). Break. Keep a countdown visible. Do not narrate over the break. Resume at 0:57 with the Checkpoint 2 answers.
-->

---

## Checkpoint 2 — answers

1. **CPU big core** — the 1 GHz RISC-V C906 or Arm Cortex-A53 runs Linux and general-purpose control and preprocessing.
2. **NPU** — dense INT8 tensor operations; the CPU handles capture, preprocessing, and post-processing.
3. **GPU cluster (cloud)** — training needs high throughput and flexible precision; the embedded NPU is an inference device.
4. **8051 low-power core** — simple always-on tasks at low power while the main cores sleep.

<!--
Speaker notes (0:57:00–0:59:30). Reveal each answer and ask for a quick reason. Correct the common slip "the CPU runs the model because PyTorch is Python": on this board the NPU runs the compiled `.cvimodel`, while Python/C++ application code runs on the CPU. Bridge to TOPS: "If the NPU is rated 1 TOPS, why can't I just divide my FLOPs by one trillion?"
-->

---

## TOPS is a peak, not a promise

- **1 TOPS = 10^12 operations/s**; course convention: **1 MAC = 2 FLOPs**. State the convention.
- **Peak floor:** `FLOPs / 10^12 × 1000` ms.
- Detector-D, 47.2 GFLOPs: **47.2 ms** at peak; **94.4 ms** at 50%; **188.8 ms** at 25%.
- At 30 FPS with 8 ms overhead, the inference budget is **25.333 ms**; 640×640 misses even at 100%.
- At 320×320: 11.8 GFLOPs → 11.8 ms peak; 47.2 ms at 25%; **23.6 ms at 50%** — fits only at high utilization.
- TinyCNN 2.234 MFLOPs → **2.234 µs**; CIFAR10CNN 59.446 MFLOPs → **59.45 µs**. Real latency is dominated by capture, preprocessing, and overhead.

> FLOPs compare architectures; they do not predict latency.

<!--
Speaker notes (0:59:30–1:03:00). Do the 47.2 ms calculation: 47.2 x 10^9 / 10^12 = 0.0472 s. At 25%, divide by 0.25: 188.8 ms. For the small CNNs, the floors are microseconds, so any measured millisecond latency is overhead, memory, or framework cost. Warn against vendor TOPS comparisons with different conventions.
-->

---

## SG2002 at a glance

- **Big core** — 1 GHz RISC-V Xuantie C906 **or** Arm Cortex-A53, **pin-selectable** (not simultaneous).
- **Coprocessor** — 700 MHz RISC-V Xuantie C906.
- **Low-power core** — 8051 (25–300 MHz per the Sipeed wiki).
- **NPU** — 1 TOPS INT8; BF16 supported.
- **Memory** — 256 MiB DDR3 SiP (2 Gbit; vendor label "256 MB"), shared with Linux.
- **Camera** — 4-lane MIPI CSI (22-pin), dual CSI split supported.
- **Network** — Wi-Fi 6 + BLE on W variants; 100M Ethernet on E variants.
- **OS** — Buildroot Linux or Debian.
- **Beta caveat** — PCB revision **70405** is limited to **0.5 TOPS**.

<!--
Speaker notes (1:03:00–1:07:00). Read the list as a datasheet, then flag the two corrections students often get wrong: the big core is selectable, not a simultaneous RISC-V + Arm pair; and "256 MB" is 2 Gbit = 256 MiB. Mention the 8051 low-power core and the beta 70405 limit. Tell students the next slide shows how the blocks connect.
-->

---

## Inside the SG2002

![SG2002 block diagram: pin-selectable 1 GHz C906 or Cortex-A53 big core, 700 MHz C906 coprocessor, 8051 low-power core, 1 TOPS INT8 and BF16 NPU, 256 MiB DDR3 SiP, 4-lane MIPI CSI, Wi-Fi 6/BLE or 100M Ethernet](figures/sg2002-block.svg)

<!--
Speaker notes (1:07:00–1:11:30). Trace the diagram: three CPU classes at the top, NPU and memory in the middle, OS below; the board panel on the right adds camera, display, storage, USB, and network. Point out that the NPU runs the compiled `.cvimodel` while the CPU runs Linux and pre/post-processing. Re-check the beta 70405 warning. Note that the 22.86 x 35.56 mm board still has two 14-pin headers for sensors and actuators.
-->

---

<!-- _class: compact -->

## LicheeRV Nano: variants, interfaces, OS

| Variant | Network | Notes |
|---|---|---|
| **B** | None onboard | Basic; use USB RNDIS or add a module |
| **E** | 100M Ethernet RJ45 | Wired deployment |
| **W** | Wi-Fi 6 + BLE | Wireless deployment |
| **WE** | Wi-Fi 6 + BLE + 100M Ethernet | Both paths |

- **Camera:** 4-lane MIPI CSI (22-pin), dual CSI split; Sipeed camera model 3754 is one option.
- **Display:** 2-lane MIPI DSI (31-pin); optional 3/5/7/10-inch screens.
- **Storage / USB:** TF card or SD NAND; one USB 2.0 OTG Type-C.
- **Size:** 22.86 × 35.56 mm; two 14-pin headers; reset and boot buttons.
- **OS:** Buildroot Linux or Debian.

<!--
Speaker notes (1:11:30–1:15:30). Ask students which variant matches their final-project network path. For a fixed lab bench, E or WE is convenient; for a field node, W or WE with Wi-Fi. Point out that the camera is a separate accessory: the 22-pin 4-lane MIPI CSI camera is required for the capstone. Mention that the kit check becomes an assignment item in Session 2.
-->

---

<!-- _class: compact -->

## From datasheet to design

1. **Memory is shared and modest.** Keep the **120 MiB** working budget in mind; INT8 weights are 4× smaller than FP32, and activations must be estimated, not ignored.
2. **The NPU is the fast path, but INT8-centric.** A symmetric INT8 `.cvimodel` can use the 1 TOPS NPU; an arbitrary FP32 PyTorch checkpoint cannot. The path runs through ONNX, TPU-MLIR, and `cviruntime`.
3. **The CPU still does real work.** Capture, resize, normalize, NMS, display, and networking run on the CPU or specialized blocks. A fast NPU does not rescue slow preprocessing, and one CPU-fallback operator can consume the latency budget.
4. **The board revision matters.** Beta 70405 is 0.5 TOPS; benchmark the exact board that ships.

> Do not ask "how many TOPS?" alone. Ask "which op runs where, with what memory, at what sustained utilization?"

<!--
Speaker notes (1:15:30–1:19:30). This is the bridge from hardware facts to design. Ask students to restate the three implications in their own words. Preview Session 2: we will compute the memory and FLOP budgets, check the 120 MiB budget, compare optimization levers, and map the pipeline. Emphasise that "1 TOPS" is not an answer to "will my model run at 30 FPS?".
-->

---

## Real-world edge AI applications

- **Smart cameras and security** — detect people or events on-device; upload clips or metadata, not 24/7 video.
- **Industrial inspection** — catch defects on a moving line in real time; latency and reliability bind.
- **Robotics, drones, automotive** — obstacle avoidance and driver assistance need ultra-low latency and offline operation.
- **Agriculture** — solar field nodes classify leaves or spot weeds; bandwidth, power, and autonomy bind.
- **Wearables and health** — heart-rhythm or fall detection keeps sensitive data local and saves radio energy.
- **Retail, warehouses, smart home** — shelf inspection, barcode reading, safety monitoring, wake-word detection.

> The binding constraint — not the fashion — determines the architecture.

<!--
Speaker notes (1:19:30–1:23:30). Pick two or three and ask which L binds: security camera (privacy/bandwidth), industrial inspection (latency), crop camera (power/bandwidth), wearable (privacy/power). Tell students the Week 7 case study is a solar crop camera, distinct from Week 8's inspection camera. Ask for an application from their own interest and which constraint it faces.
-->

---

<!-- _class: compact -->

## Common misconceptions

| Myth | Reality |
|---|---|
| "Edge AI means zero latency." | Local work still takes time: capture + inference + pre/post = 33 ms in the course plan. Say **ultra-low latency**; never "zero". |
| "Edge AI is always better than cloud." | Batch analytics, large-model training, central data, elastic scale, and updates favor the cloud; hybrid designs are common. |
| "The SG2002 runs RISC-V and Arm cores together." | The 1 GHz big core is **pin-selectable** (C906 or A53); the 700 MHz C906 is a separate coprocessor; an 8051 handles low-power tasks. |
| "256 MB means 256 million bytes." | It is 2 Gbit = **256 MiB** = 268,435,456 bytes = 268.4 decimal MB. |
| "1 TOPS means my 47 GFLOP model runs in 47 ms." | 47.2 ms is the peak floor at 100%; at 25% utilization it is 188.8 ms. Beta board 70405 is limited to 0.5 TOPS. |

<!--
Speaker notes (1:23:30–1:28:30). Read each myth, pause, and ask students to correct it before revealing the reality. Spend most time on "zero latency" and the core myth; both are corrected facts from the draft material. Remind students the quiz uses "ultra-low latency" and expects the pin-selectable wording.
-->

---

<!-- _class: compact -->

## Key takeaways

- **Three Ls:** latency, limits of bandwidth, law/privacy — plus power/autonomy as a fourth driver.
- **Constraints:** RAM, storage, power, thermal; 256 MiB shared with Linux → **120 MiB** working budget; thermal throttling is a sustained limit.
- **Processors:** CPU for control and sequential work; GPU for parallel throughput at higher power; NPU for dense low-precision MACs.
- **SG2002:** pin-selectable 1 GHz C906/A53 big core, 700 MHz C906 coprocessor, 8051 low-power core, 1 TOPS INT8 NPU (BF16), 256 MiB DDR3 SiP, 4-lane MIPI CSI; beta 70405 = 0.5 TOPS.
- **TOPS is a peak:** 47.2 GFLOPs → 47.2 ms at 100%, 188.8 ms at 25%; FLOPs do not predict latency.

> **Week 7 takeaway:** Edge AI trades a network round trip for a local computation budget: know which constraint binds — and check it with arithmetic.

<!--
Speaker notes (1:28:30–1:33:00). Recite the takeaway together. Ask students to name the binding constraint for a warehouse robot, a solar crop camera, and an archive analytics job. Tell them the next slide assigns the homework and previews Session 2.
-->

---

## Homework, exit ticket & next session

**Before Session 2**

- **Exercise 1 — Cloud or edge? Latency and bandwidth** (`exercises/exercise_1_cloud_vs_edge.ipynb`, ~25 min).
- Read `references.md` entries 1, 2, 6, 7, 10.
- Start the kit check: which LicheeRV Nano variant (B/E/W/WE), camera, power, storage, and network?

**Exit ticket (one minute, on paper):** name one application, state edge/cloud/hybrid, and name the binding constraint.

**Next — Session 2: Thinking like an edge engineer.** Memory and latency budgets; optimization levers; the pipeline from PyTorch to `.cvimodel` and `cviruntime`; the final-project brief.

<!--
Speaker notes (1:33:00–1:45:00). Assign Exercise 1 and the reading. Give two minutes for the exit ticket, then collect or ask for three volunteers. Preview Session 2: three models, four budgets, four levers, one pipeline. Remind students no board is needed until Week 10 and the kit check is for planning. Hold the last minutes for questions.
-->
