# Week 7 · Session 1 — Why edge AI? Constraints, chips, and the SG2002

| Field | Value |
|---|---|
| **Module** | Week 7 — Edge AI & Hardware Foundations (From Scratch to Edge AI) |
| **Session** | 1 of 2 |
| **Duration** | 105 minutes (fits a 90–120 minute slot) |
| **Audience** | University students and hobbyists who completed Weeks 1–6 |
| **Prerequisites** | Weeks 1–6, especially Week 5 (PyTorch) and Week 6 (CNNs); no board needed |
| **Materials** | Session 1 slides; paper or notes; `demos/week07_demo_1_edge_budget.py` for reference; the LicheeRV Nano wiki and SG2002 references |
| **Learning objectives addressed** | LO1, LO2, LO3 (LO4–LO8 previewed in Session 2) |

> **Week 7 takeaway:** Edge AI trades a network round trip for a local computation budget: know which constraint binds — latency, bandwidth, privacy, power, memory, or compute — and check it with arithmetic.

## Session plan

| Time | Section | Content |
|---|---|---|
| 0:00–0:05 | 1. Welcome and roadmap | Weeks 1–6 → Week 7 → Week 8; what edge AI is and is not. |
| 0:05–0:16:30 | 2. What is edge AI? | Cloud vs edge definitions; the cloud round trip; four-axis comparison; the Three Ls. |
| 0:16:30–0:29:30 | 3. Worked example and Checkpoint 1 | Eight cameras on a 10 Mbit/s uplink; when cloud still wins; worksheet. |
| 0:29:30–0:36:00 | 4. Embedded constraints | RAM, storage, power, thermal, and how they interact. |
| 0:36:00–0:47:00 | 5. CPU, GPU, NPU | Three designs, three jobs; inside an NPU; Checkpoint 2. |
| 0:47–0:57 | Break | — |
| 0:57–1:03 | 6. Checkpoint 2 answers and TOPS | Peak versus sustained; why 1 TOPS is a ceiling. |
| 1:03–1:19:30 | 7. SG2002 and LicheeRV Nano | Core complex, NPU, memory, camera, connectivity, OS, beta revision. |
| 1:19:30–1:23:30 | 8. Real-world applications | Where edge AI is used and which constraint drives each case. |
| 1:23:30–1:28:30 | 9. Common misconceptions | Corrections, including "zero latency" and the SG2002 core myth. |
| 1:28:30–1:45 | 10. Takeaways, homework, preview | Exercise 1, kit check, Session 2 preview. |

## 1. Welcome and roadmap

Weeks 1–6 built the model: Python, data analysis, classical machine learning, neural networks, PyTorch, and convolutional neural networks (CNNs). Week 7 asks what changes when it must run on a small, cheap, fanless board in the physical world rather than on a laptop or in a data centre.

Session 1 explains why edge AI exists, embedded constraints, how CPUs, GPUs, and neural processing units (NPUs) differ, and what is inside the LicheeRV Nano's SG2002 system-on-chip (SoC). Session 2 turns these ideas into budgets, optimization choices, and a deployment plan.

| Week | Question | What you build |
|---|---|---|
| 1–6 | How do I build and train a model? | Python, data analysis, classical ML, neural networks, PyTorch, CNNs |
| **7 (now)** | **Why run AI at the edge, and what has to fit?** | **A cloud-vs-edge decision and a memory/compute budget** |
| 8 | How do I measure and shrink a model? | ONNX export, INT8 quantization, fair benchmark |
| 9 | How does the NPU run it? | TPU-MLIR compiler, `.cvimodel` |
| 10 | Does it work on the board? | Camera → NPU → output on the LicheeRV Nano |
| 11–12 | Can I ship an application? | Custom dataset, YOLO, capstone |

The course's final target is the **LicheeRV Nano**, a postage-stamp-sized board built around the **Sophgo SG2002**. Its key numbers are a **1 TOPS INT8 NPU** and **256 MiB of memory** shared with Linux (vendor label "256 MB"); they shape every decision for the rest of the course.

## 2. What is edge AI?

**Edge AI** means running inference on or near the device that produces the data — a camera, a robot, a phone, a field sensor — instead of sending the data to a remote data centre and waiting for a result. **Cloud AI** puts the model in a data centre and exposes it as a service.

The distinction is not "no computers at the edge" or "no cloud anywhere". It is a question of **where the computation happens** and **what crosses the network**. A doorbell that runs a wake-word model locally and sends only an event clip to the cloud is an edge design with a cloud component; an app that uploads every frame is a cloud design.

### 2.1 The cloud round trip

A cloud inference path has more latency components than students expect: **capture and encode** on the device; **uplink transfer**; **network round-trip time (RTT)**; **cloud inference** (queuing, preprocessing, model execution, post-processing); and **downlink and action**. Only the fourth step is "the model"; the network can dominate. The local edge path still has capture, preprocessing, inference, and post-processing, but removes the transfer, RTT, and downlink. That is why edge latency is **ultra-low**, not zero: the course planning path is 25 ms of inference plus 8 ms of capture/pre/post = **33 ms**.

### 2.2 A four-axis comparison

| Aspect | Cloud AI | Edge AI |
|---|---|---|
| **Latency** | Depends on link, RTT, and queuing; can be hundreds of ms to seconds | Local computation only; ultra-low and predictable, but not zero |
| **Bandwidth** | Must carry raw or compressed sensor data to the data centre | Carries results, alerts, or small events; can run offline |
| **Privacy / law** | Data leaves the device and site; regulated or confidential data is hard to move | Data can stay on-device; reduces exposure, but the device itself must be secured |
| **Power** | Constrained by data-centre cost, not battery; the device still spends energy on radio | Constrained by battery, solar, or Power over Ethernet; energy must be budgeted |
| **Hardware** | Large GPU clusters, elastic scale, easy updates | NPUs, embedded SoCs, microcontrollers; fixed resource envelope |
| **Best at** | Training, large models, batch analytics, centralised data, updates | Real-time decisions, constrained links, offline operation, data localisation |

Edge AI is not free. It moves complexity from the data centre to the device: memory limits, thermal limits, operator support, model conversion, and field maintenance all become your problem. A useful engineer asks **which constraint binds** before choosing an architecture.

### 2.3 The Three Ls

The **Three Ls** explain most edge decisions:

- **Latency.** A robot that must stop before hitting a person cannot wait for a network round trip plus a cloud queue. Local processing removes the network from the critical path.
- **Limits of bandwidth.** Streaming many high-resolution cameras to the cloud is expensive or impossible. In the worked example, eight 1080p cameras at 30 FPS need about **1.19 Gbit/s** even with 10:1 JPEG, and about **11.94 Gbit/s** raw; a 10 Mbit/s uplink cannot carry either.
- **Law and privacy.** Medical images, identity documents, factory drawings, and personal video may be regulated or commercially sensitive. Keeping raw data on-site reduces legal risk and data volume; sending only features or alerts is a middle path.

A fourth practical driver is **power and autonomy**: a solar field node or battery robot must work when mains power or the network is absent. In many deployments, power, connectivity, latency, and privacy push the same way, while the cloud remains useful for training, updates, and batch analysis.

## 3. Worked example and Checkpoint 1

### 3.1 Eight cameras on a 10 Mbit/s uplink

Take eight 1080p RGB cameras at 30 FPS, a 10 Mbit/s uplink, 40 ms RTT, and 25 ms cloud inference, and compare an upload path with a 33 ms local edge path. Frame sizes:

```text
raw frame = 1920 x 1080 x 3 bytes = 6,220,800 B
          = 6.221 MB (decimal) = 5.933 MiB (binary)
JPEG 10:1 = 6,220,800 / 10 = 622,080 B = 0.622 MB
```

Rates at 30 FPS:

```text
raw:  6,220,800 x 30 x 8 = 1,492,992,000 bit/s = 1.493 Gbit/s per camera
      8 cameras = 11.944 Gbit/s
JPEG: 622,080 x 30 x 8   = 149,299,200 bit/s = 149.299 Mbit/s per camera
      8 cameras = 1.194 Gbit/s
```

The link delivers **1.25 MB/s**. One compressed frame takes:

```text
transfer_ms = 622,080 x 8 / (10 x 10^6) x 1000 = 497.664 ms
cloud total = 497.664 + 40 + 25 = 562.664 ms
```

One raw frame takes `6,220,800 x 8 / 10^7 x 1000 = 4,976.64 ms` of transfer and `4,976.64 + 40 + 25 = 5,041.64 ms` round trip. Eight JPEG cameras need **119.4×** the link; raw needs **1,194×**. Compare with the local edge path:

```text
edge = 25 ms inference + 8 ms overhead = 33 ms
speedup vs cloud JPEG = 562.664 / 33 = 17.05x
speedup vs cloud raw  = 5,041.64 / 33 = 152.78x
```

Continuous recording is enormous: one camera produces `622,080 x 30 x 86,400 = 1,612,431,360,000 B/day ≈ 1,612.4 GB/day`; eight produce **12,899.5 GB/day**. A 30 MB INT8 model upload takes 24.0 s at 10 Mbit/s (2.4 s at 100 Mbit/s). Edge systems therefore upload **decisions and events**, not raw streams.

### 3.2 When the cloud still wins

The worksheet used in the demos scores five criteria (L, B, P, R, S) from 0 to 2; total ≥ 7 recommends edge, 4–6 hybrid, ≤ 3 cloud:

| Scenario | L | B | P | R | S | Total | Decision |
|---|---:|---:|---:|---:|---:|---:|---|
| Warehouse safety camera, 20 mobile robots | 2 | 2 | 1 | 1 | 1 | 7 | Edge |
| Solar crop-monitoring camera, 200 field nodes | 1 | 2 | 1 | 2 | 2 | 8 | Edge |
| Clinic image triage, 5 sites, sensitive images | 1 | 1 | 2 | 0 | 1 | 5 | Hybrid |
| Archived drone imagery analytics | 0 | 0 | 0 | 0 | 0 | 0 | Cloud |

The archive case is the counterweight: latency-tolerant batch analytics on non-sensitive data are better served by a central GPU cluster than by 200 small boards. The clinic case is hybrid: privacy and sensitivity push local capture or local pre-screening, while central review and model updates push a cloud component. The decision is not ideological; it follows the binding constraint.

### 3.3 Checkpoint 1 — cloud, edge, or hybrid?

For each scenario, decide edge, hybrid, or cloud and name the strongest reason.

1. A factory wants to detect missing grommets on a conveyor moving 20 parts per second; drawings are confidential; the line runs 24/7.
2. A research group has 50,000 archived drone images and wants a monthly crop-yield report; the images are public and already stored in the cloud.
3. A clinic network wants to triage 500 images per day; patient images are regulated, but specialist review happens centrally.

<details><summary>Show answer</summary>

1. **Edge (or mostly edge).** Hard real-time latency, high per-part rate, confidential drawings, and a continuous stream favor local inference; only counts/defects need to leave the line. This resembles Week 8's inspection camera.
2. **Cloud.** Latency-tolerant, batch, non-sensitive, and central compute is cheaper and easier to scale; no real-time constraint.
3. **Hybrid.** Regulation and privacy favor local capture/pre-screening or de-identification; central specialist review and model updates justify a cloud component. The sensitive data should not be uploaded raw.

</details>

## 4. Embedded constraints

An embedded AI device is defined by what it lacks: a mains-powered GPU, a cooling fan, gigabytes of RAM, and on-site engineers. The four walls are RAM, storage, power, and thermal.

### 4.1 RAM

The SG2002 has **256 MiB of DDR3 in the package** (2 Gbit; vendor label "256 MB"), shared by Linux, the runtime, camera buffers, the application, weights, and activations. The course budget reserves 64 MiB for OS/services, 24 MiB for runtime/driver/app, 16 MiB for camera/I/O buffers, and 32 MiB of headroom, leaving **120 MiB** for weights plus activations:

```text
256 MiB - 64 - 24 - 16 - 32 = 120 MiB working budget
```

Weights are only part of the bill. Activations grow with input size and batch: a 640×640 RGB FP32 input is `640 x 640 x 3 x 4 = 4,915,200 B ≈ 4.69 MiB`; a 32-channel FP32 map at 320×320 is `13,107,200 B = 12.5 MiB`. Several maps can dominate a small model; Session 2 budgets them.

### 4.2 Storage

Boards boot from a TF card or SD NAND, which limits model size, datasets, logs, and stored model versions. A 30-million-parameter FP32 model needs 120 MB of raw weights (30 MB in INT8). Storage is cheaper than RAM but not unlimited, and flash wear matters for devices that log constantly.

### 4.3 Power

The LicheeRV Nano is powered over USB Type-C (5 V USB is typical), or from a battery or solar panel, so energy per inference and average power matter. A 10,000 mAh battery at 3.7 V stores `10,000 / 1000 x 3.7 = 37 Wh`: at 3 W continuously it lasts `37 / 3 = 12.3 h`; with a 10% duty cycle (3 W active for 1 minute every 10 minutes, 0.05 W asleep) the average is `0.1 x 3 + 0.9 x 0.05 = 0.345 W`, lasting `37 / 0.345 = 107.2 h ≈ 4.47 days`. Duty cycling can matter more than shaving milliseconds.

### 4.4 Thermal

A small board in a sealed enclosure has no fan. When the chip reaches its temperature limit, **thermal throttling** reduces clock frequency and/or power to protect it, so performance in the first 10 seconds can exceed performance after 30 minutes. A credible benchmark includes a sustained soak. A sealed box keeps out rain and dust but traps heat.

## 5. CPU, GPU, and NPU

### 5.1 Three designs, three jobs

| Processor | Design | Strength | Weakness | Typical role |
|---|---|---|---|---|
| **CPU** | Few complex cores, branch prediction, large caches | Sequential logic, control flow, general-purpose code, OS | Lower parallel throughput for dense matrix math | Runs Linux, camera pipeline, preprocessing, post-processing, networking |
| **GPU** | Many simple parallel cores (SIMT) | High throughput for training and parallel workloads | High power and area; usually too large for a small embedded board | Training in the cloud; inference on larger edge boards |
| **NPU** | Fixed-function arrays of multiply–accumulate (MAC) units, local SRAM, reduced precision | High efficiency for dense tensor operations, especially INT8 | Narrow operator support; less flexible; needs a compiler and converted model | CNN and dense-layer inference on the edge |

A CPU is general-purpose; a GPU trades flexibility for parallel throughput; an NPU trades flexibility for efficiency on a narrow class of operations. On the LicheeRV Nano the CPU complex runs Linux and the application, the NPU executes the compiled `.cvimodel`, and the **8051 low-power core** can handle simple always-on tasks while the big cores sleep.

### 5.2 Inside an NPU

An NPU is built around arrays of **multiply–accumulate (MAC)** units. A MAC computes `a × b + c`; a 2D array computes many dot products in parallel, exactly what a convolution or dense layer needs. Local SRAM and weight/activation reuse avoid main-memory traffic, which is why an NPU delivers throughput at low power: most energy goes to moving data, not arithmetic.

Two consequences follow. First, **precision matters**: the SG2002 NPU is rated at **1 TOPS for INT8** (8-bit integer) and supports **BF16** (16-bit brain floating point). INT8 uses one byte and integer MACs; BF16 uses two bytes and a wider exponent range. The 1 TOPS rating is for INT8, not every precision. Second, **operator support matters**: the NPU executes what its compiler knows. An unusual activation or custom layer may fall back to the CPU, which is much slower and can split the graph; Week 9's operator audit exists for this reason.

### 5.3 Checkpoint 2 — match the processor

Which processor class should do each job on the LicheeRV Nano?

1. Run Linux, handle SSH, and preprocess camera frames.
2. Execute a 30 FPS CNN classifier on a 1 TOPS INT8 NPU.
3. Train a 10-million-parameter model on a large image dataset.
4. Stay alive at very low power and detect a button press while the big cores sleep.

<details><summary>Show answer</summary>

1. **CPU big core** (the 1 GHz C906 or Cortex-A53) — general-purpose control and sequential work.
2. **NPU** — dense INT8 tensor operations; the CPU handles capture, preprocessing, and post-processing.
3. **GPU cluster (cloud)** — training needs high throughput and flexible precision; an embedded NPU is an inference device.
4. **8051 low-power core** — simple always-on tasks at low power while the main cores sleep.

</details>

## 6. TOPS is a peak, not a promise

**TOPS** means trillions of operations per second. Course convention: `1 TOPS = 10^12 FLOPs/s` and `1 MAC = 2 FLOPs`; state it, because vendors sometimes count a MAC as one operation. The **peak floor** is:

```text
peak_time_ms = FLOPs / 10^12 x 1000
```

For the illustrative 30-million-parameter Detector-D at 640×640 with 47.2 GFLOPs:

```text
peak floor   = 47.2 x 10^9 / 10^12 x 1000 = 47.2 ms
at 50% util  = 47.2 / 0.50 = 94.4 ms
at 25% util  = 47.2 / 0.25 = 188.8 ms
```

At 30 FPS the frame period is 33.333 ms and, with 8 ms overhead, the inference budget is 25.333 ms. The 640×640 detector misses it even at 100% utilization. Reducing to 320×320 cuts pixels and convolution FLOPs 4× to 11.8 GFLOPs: 11.8 ms at peak, 47.2 ms at 25%, 23.6 ms at 50% — it fits only at high utilization. The small CNNs have tiny floors (TinyCNN 2.234 MFLOPs → 2.234 µs; CIFAR10CNN 59.446 MFLOPs → 59.45 µs); their real latency is dominated by capture, preprocessing, overhead, and post-processing. FLOPs compare architectures; they do not predict latency.

## 7. SG2002 and LicheeRV Nano

### 7.1 The SoC at a glance

The **SG2002** is a system-on-chip built for cost-sensitive edge vision. Its subsystems, verified against the Sipeed wiki and SG2002 documentation, are:

- **Big core:** a 1 GHz **RISC-V Xuantie C906** *or* an **Arm Cortex-A53**, **pin-selectable** at design time. It is not a simultaneous heterogeneous pair; the board build chooses one. (The LicheeRV-Nano-Build repository shows separate defconfigs for the C906 and A53 builds.)
- **Coprocessor / minor core:** a 700 MHz RISC-V Xuantie C906.
- **Low-power core:** an 8051 core (the Sipeed wiki gives 25–300 MHz).
- **NPU:** 1 TOPS INT8, with BF16 support.
- **Memory:** 256 MiB DDR3 SiP (2 Gbit; vendor label "256 MB"), shared with Linux.
- **Storage, display, USB:** boot from TF card or SD NAND; 2-lane MIPI DSI output (31-pin); one USB 2.0 OTG Type-C port.
- **Camera:** 4-lane MIPI CSI input (22-pin), supporting dual CSI split.
- **Network:** Wi-Fi 6 and BLE on W variants; 100M Ethernet RJ45 on E variants.
- **Operating system:** Buildroot Linux or Debian.
- **Beta caveat:** beta PCB revision **70405** is limited to **0.5 TOPS**; 1.0 TOPS is not guaranteed stable on that revision.

The board measures 22.86 × 35.56 mm. Variants are **B** (basic), **E** (Ethernet), **W** (Wi-Fi/BLE), and **WE** (both); choose the network variant before ordering.

### 7.2 What this means for your model

Three implications matter:

1. **Memory is shared and modest.** Keep the 120 MiB working budget in mind; INT8 weights are 4× smaller than FP32, and activations must be estimated.
2. **The NPU is the fast path, but INT8-centric.** A symmetric INT8 `.cvimodel` can use the 1 TOPS NPU; an arbitrary FP32 PyTorch checkpoint cannot. The path runs through ONNX, TPU-MLIR, and `cviruntime`.
3. **The CPU still does real work.** Camera capture, resizing, normalization, non-maximum suppression, display, and networking run on the CPU or specialized blocks. A fast NPU does not rescue slow preprocessing, and one CPU-fallback operator can consume the latency budget.

## 8. Real-world applications

Edge AI appears wherever data is produced faster than it can be shipped or where a decision must be local:

- **Smart cameras and security.** Detect people or events on-device and upload clips or metadata instead of 24/7 video; privacy and bandwidth drive the design.
- **Industrial inspection.** Catch defects on a moving line in real time; latency and reliability drive the design (Week 8's case study).
- **Robotics, drones, and automotive.** Obstacle avoidance and driver assistance need ultra-low latency and offline operation; safety certification adds requirements beyond this course.
- **Agriculture.** Solar field nodes classify leaves or spot weeds; bandwidth, power, and autonomy drive the design (this week's case study).
- **Wearables, retail, and smart home.** Heart-rhythm or fall detection keeps sensitive data local; shelf inspection, barcode reading, safety monitoring, and wake-word detection run on-device at low power.

The pattern: the binding constraint — latency, bandwidth, privacy, power, or memory — determines the architecture, and the hardware follows.

## 9. Common misconceptions

1. **"Edge AI means zero latency."** No. Local processing removes the network round trip, but inference, capture, preprocessing, and post-processing still take time. The course planning path is 33 ms; call it **ultra-low latency**. Never write "zero latency".
2. **"Edge AI is always better than cloud."** No. Batch analytics, large-model training, centralised data, elastic scale, and frequent updates often favor the cloud; hybrid designs are common.
3. **"The SG2002 runs RISC-V and Arm cores together."** No. The 1 GHz big core is pin-selectable between the RISC-V C906 and the Arm Cortex-A53; the separate 700 MHz C906 is a coprocessor, and there is an 8051 low-power core.
4. **"256 MB means 256 million bytes."** The SG2002 has 2 Gbit = **256 MiB** = 268,435,456 bytes = 268.4 decimal MB. The vendor label "256 MB" is a rounded label; use 256 MiB and keep headroom.
5. **"1 TOPS means my 47 GFLOP model runs in 47 ms."** 47.2 ms is the peak floor at 100% utilization. Real kernels reach a fraction of peak; at 25% utilization the same model takes 188.8 ms. Also check the board revision: beta PCB revision 70405 is limited to 0.5 TOPS.


## 10. Summary, homework, and next session

**Summary.** Edge AI trades a network round trip for a local resource budget. The Three Ls — latency, limits of bandwidth, and law/privacy — explain most decisions, with power and autonomy as a fourth driver. Devices are constrained by RAM, storage, power, and thermal limits; CPUs handle control, GPUs parallel throughput, and NPUs dense low-precision tensor operations. The SG2002 combines a pin-selectable 1 GHz C906/A53 big core, a 700 MHz C906 coprocessor, an 8051 low-power core, a 1 TOPS INT8 NPU (BF16 supported), 256 MiB DDR3, and Wi-Fi 6/BLE or 100M Ethernet variants; beta revision 70405 is limited to 0.5 TOPS. TOPS is a peak, not a promise.

**Homework before Session 2 (about 30 minutes).**

1. Complete **Exercise 1 — Cloud or edge? Latency and bandwidth arithmetic** (`exercises/exercise_1_cloud_vs_edge.ipynb`, about 25 minutes).
2. Read `references.md` entries 1, 2, 6, 7, and 10 (Sipeed wiki, SG2002 TRM/datasheet, TPU-MLIR CV18xx guide).
3. Start the final-project kit check: which variant (B/E/W/WE), camera, power, storage, and network will you need?

**Next — Session 2: Thinking like an edge engineer.** You will build memory and latency budgets, compare optimization levers, map the pipeline from PyTorch to `.cvimodel` and `cviruntime`, plan a benchmark, and receive the final-project brief.

## Check your understanding

<details><summary><strong>1. A 1080p RGB frame at 30 FPS uncompressed: bytes per frame, MB/s, and Mbit/s?</strong></summary>

`1920 × 1080 × 3 = 6,220,800 B = 6.221 MB = 5.933 MiB`. At 30 FPS: `186.624 MB/s = 1,492.992 Mbit/s` per camera; eight cameras = 11.944 Gbit/s.

</details>

<details><summary><strong>2. A JPEG 10:1 frame over a 10 Mbit/s link with 40 ms RTT and 25 ms cloud inference: round trip vs a 33 ms edge path?</strong></summary>

622,080 B → transfer `497.664 ms`; total `497.664 + 40 + 25 = 562.664 ms`. Edge is 33 ms, so cloud is `17.05×` slower (raw: 5,041.64 ms, 152.78×).

</details>

<details><summary><strong>3. A 640×640 model needs 47.2 GFLOPs. Peak floor at 1 TOPS? At 25% utilization? Does it fit 25.333 ms?</strong></summary>

Peak = `47.2 × 10^9 / 10^12 × 1000 = 47.2 ms`; at 25% = `188.8 ms`. Neither fits 25.333 ms. At 320×320: 11.8 GFLOPs → 11.8 ms peak, 47.2 ms at 25%, 23.6 ms at 50%.

</details>

<details><summary><strong>4. Name the SG2002 processor classes and one job each.</strong></summary>

A pin-selectable 1 GHz big core (RISC-V C906 or Arm Cortex-A53) runs Linux and the application; a 700 MHz C906 coprocessor adds compute; an 8051 low-power core handles simple always-on tasks; the 1 TOPS INT8 NPU (BF16 supported) executes compiled tensor operations.

</details>

