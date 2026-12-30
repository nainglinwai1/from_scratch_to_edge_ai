# Week 7 Quiz — Edge AI & Hardware Foundations

**Course:** From Scratch to Edge AI (12 weeks)
**Week:** 7 of 12
**Time:** 30 minutes
**Total:** 30 points
**Work mode:** Individual, closed-book

**Name:** ______________________  **Date:** ____________

**Materials:** This question paper and a basic calculator. No notes, textbooks, or internet access.

## Instructions

- Answer **all** questions. Part A is worth 10 points, Part B 10 points, and Part C 10 points.
- **Part A:** Each question has exactly one correct option (A–D). Write the letter of the best answer.
- **Part B:** Answer in 2–5 sentences or bullet points. Use course terminology; a small table or labelled sketch is acceptable where it helps.
- **Part C:** Show the formula, the substitution, the units, and the final answer. Carry full precision until the final rounding step; round sizes to three decimals where asked and use the units named in the question.
- A reference data and formula sheet is provided at the end. No other formulas are required.
- Suggested pace: Part A about 6 minutes, Part B about 14 minutes, Part C about 10 minutes.

## Learning objectives assessed

- **LO1** — Compare cloud and edge AI across latency, bandwidth, privacy, and power, using the accurate term "ultra-low latency" rather than "zero latency".
- **LO2** — Explain embedded constraints (RAM, storage, power, thermal) and match workloads to CPU, GPU, or NPU architectures.
- **LO3** — Describe the SG2002 and LicheeRV Nano subsystems (cores, NPU, memory, camera, connectivity, OS, beta revision limit).
- **LO4** — Calculate parameter memory (FP32, FP16, INT8; bytes, MB, MiB) and convolutional MACs/FLOPs.
- **LO5** — Calculate latency, throughput (FPS), and frame budgets, and interpret median versus p95.
- **LO6** — Build a memory and compute budget for a target board, including runtime reserves and activation estimates.
- **LO7** — Compare quantization (dynamic, static PTQ, QAT), pruning, knowledge distillation, and input-resolution reduction.
- **LO8** — Map the deployment pipeline (PyTorch → ONNX → TPU-MLIR CV18xx → `.cvimodel` → `cviruntime`), plan calibration and benchmarking, and diagnose operator-fallback risk.

**Coverage:** A1–A3, C2(b) (LO1); A4, B1 (LO2); A5, B2 (LO3); A6, A7, C1(a–b) (LO4); A8, C1(c) (LO5); B3, C2(a) (LO6); A9, B4, C2(c) (LO7); A10, B5, C2(c) (LO8).

## Part A — Multiple choice (10 questions × 1 point = 10 points)

**A1.** Which statement best describes edge AI? *(1 point)*

A. Inference runs in a remote data centre; the device only sends raw frames.
B. Inference runs on or near the device, reducing dependence on the network and keeping data local.
C. Edge AI removes all memory and power limits because the model is local.
D. Edge AI eliminates inference latency completely.

**A2.** Eight 1080p cameras each stream 30 frames per second as JPEG at a 10:1 compression ratio (about 149.3 Mbit/s per camera). The site has a 10 Mbit/s uplink. Which conclusion is best? *(1 point)*

A. The link can carry all eight streams because JPEG compression is used.
B. One stream already exceeds the link by about 15×, and eight streams need about 1.19 Gbit/s; local filtering at the edge is needed.
C. The link is sufficient because uplink capacity does not depend on the number of cameras.
D. Only raw video exceeds the link; JPEG streams all fit comfortably.

**A3.** Which phrase accurately describes the latency advantage of edge processing? *(1 point)*

A. Zero latency, because no network is involved.
B. Ultra-low latency: local computation still takes time, but the network round trip is removed.
C. Higher latency but lower cost.
D. Identical latency to the cloud because inference dominates.

**A4.** Which pairing best matches a processor to its strength? *(1 point)*

A. CPU: dense matrix-multiply arrays; NPU: complex branching and general-purpose logic.
B. GPU: always-on low-power sensing; NPU: graphics rendering.
C. CPU: sequential control and general-purpose work; NPU: dense low-precision multiply–accumulate (MAC) arrays.
D. NPU: training large models in the cloud; GPU: INT8 inference on a 256 MiB board.

**A5.** Which statement about the SG2002 system-on-chip (SoC) is correct? *(1 point)*

A. It has a single 1 GHz RISC-V core and no Arm option.
B. It has a 1 TOPS INT8 NPU (BF16 supported), 256 MiB DDR3 SiP memory, and a pin-selectable 1 GHz RISC-V C906 or Arm Cortex-A53 big core, plus a 700 MHz C906 coprocessor.
C. It has 256 GB of DDR memory and a 10 TOPS NPU.
D. It runs two 1 GHz big cores, one RISC-V and one Arm, simultaneously as a heterogeneous pair.

**A6.** A model has 30,000,000 parameters stored as INT8 weights. Ignoring file-format overhead, what is the weight memory in decimal MB and binary MiB? *(1 point)*

A. 30.000 MB and 28.610 MiB
B. 120.000 MB and 114.441 MiB
C. 30.000 MB and 30.000 MiB
D. 7.500 MB and 7.153 MiB

**A7.** A dense 3×3 convolution has `Cin = 16`, `Cout = 32`, and produces a 14×14 output map. How many multiply–accumulate (MAC) operations does it perform? *(1 point)*

A. 903,168
B. 451,584
C. 1,806,336
D. 112,896

**A8.** A model has median inference latency 24.0 ms and p95 inference latency 28.0 ms. Capture, preprocessing, and post-processing together take 8.0 ms. The target is 30 frames per second (FPS). Which statement is correct? *(1 point)*

A. Both median and p95 meet 30 FPS because 28.0 ms is less than 33.333 ms.
B. The median meets 30 FPS (32.0 ms end-to-end = 31.25 FPS), but p95 misses (36.0 ms = 27.78 FPS).
C. Neither meets 30 FPS because 24.0 + 28.0 = 52.0 ms exceeds 33.333 ms.
D. The p95 meets 30 FPS but the median misses.

**A9.** Which method is the standard starting point for producing a fixed-point INT8 model for a neural processing unit (NPU)? *(1 point)*

A. Dynamic quantization, because activation ranges are computed for each inference.
B. Static post-training quantization (PTQ) with a representative calibration set, which fixes activation ranges.
C. Unstructured pruning alone, because zero weights remove MACs on dense hardware.
D. Input-resolution reduction alone, because it removes the need for INT8.

**A10.** During an operator audit, an ONNX graph contains one `NonMaxSuppression` node inside the graph. What is the best plan? *(1 point)*

A. Assume the NPU executes it at no cost and ignore it.
B. Keep non-maximum suppression outside the NPU graph as CPU post-processing; if it stays inside, budget CPU fallback time and boundary copies.
C. Replace the whole model with a cloud API because one node is present.
D. Delete the node; detection accuracy is unaffected.

## Part B — Short answer (5 questions × 2 points = 10 points)

**B1.** Explain what thermal throttling is and why a benchmark for a fanless edge board should include a sustained soak test rather than only short bursts. *(2 points)*

**B2.** Describe the three processor classes in the SG2002 CPU complex (big core, coprocessor, low-power core) and state one implication of the 256 MiB memory being shared with Linux for model design. *(2 points)*

**B3.** A classmate says: "The INT8 weights are only about 0.64 MiB (0.667 MB), so the model easily fits on a 256 MiB board." Explain why this argument is incomplete. Name at least three memory consumers besides model weights and explain why activation memory matters. *(2 points)*

**B4.** Compare unstructured pruning and structured pruning for an edge NPU. Which is more likely to produce a real speedup on standard dense NPU kernels, and what accuracy risk must be checked? *(2 points)*

**B5.** Static INT8 quantization needs a calibration set. Explain why calibrating on the test split is a mistake, and describe two properties of a good calibration set for an SG2002 deployment. *(2 points)*

## Part C — Calculations (2 questions × 5 points = 10 points)

**C1.** A CIFAR-10 classifier has **666,538** parameters, input `(1, 3, 32, 32)`, and **29,723,136 MACs** per image.

(a) Ignoring file-format overhead, compute the FP32 and INT8 weight memory in bytes, decimal MB (`10^6` bytes), and binary MiB (`2^20` bytes). Give MB and MiB to three decimals. *(2 points)*

(b) Compute the model's total FLOPs and its peak compute floor at 1 TOPS (one trillion FLOPs per second). Give the floor in microseconds and milliseconds. *(1.5 points)*

(c) A deployment profile measures **24.0 ms** median and **28.0 ms** p95 inference latency; capture, preprocessing, and post-processing add **8.0 ms**. Compute the end-to-end median and p95 throughput in FPS. Does each meet a 30 FPS target? *(1.5 points)*

**C2.** A 640×640 detector has **30,000,000** parameters and **23.6 GMACs** per frame (23,600,000,000 MACs). Its largest feature map has **3,276,800** elements. The target is the LicheeRV Nano: 1 TOPS INT8 NPU, 256 MiB DDR3 SiP, and a **120 MiB** working budget for weights plus activations after operating-system and runtime reserves.

(a) Compute the detector's FP32 and INT8 weight memory in MB and MiB. Using the planning estimate `runtime = weights + 2 × largest_activation_elements × bytes_per_value`, compute the INT8 and FP32 runtime memory in MiB and decide whether each fits the 120 MiB working budget. *(2 points)*

(b) A 640×640 RGB frame is sent to the cloud over a 10 Mbit/s uplink as JPEG 10:1. Compute the raw and JPEG frame sizes in bytes, the transfer time in milliseconds for each, and the total cloud round trip adding 40 ms RTT and 25 ms cloud inference. Compare each with a 33 ms local edge path (ratio cloud/edge). *(1.5 points)*

(c) The team proposes "dynamic quantization, then deploy to the NPU". Is that appropriate? State why or why not and name the preferred path. Then list the remaining deployment stages in order after a validated ONNX model: which tool consumes the ONNX model and calibration data, what artifact it produces, and what runtime executes that artifact on the SG2002. *(1.5 points)*

**End of quiz.**

---

## Reference data and formula sheet

```text
Units and memory
  1 byte = 8 bits
  MB  = 10^6 bytes          MiB = 2^20 = 1,048,576 bytes
  FP32 = 4 bytes/parameter or activation
  FP16 = 2 bytes/parameter or activation
  INT8 = 1 byte/parameter or activation
  weight_bytes = parameters × bytes_per_parameter

Compute and convolution (dense, groups = 1)
  MACs  = H × W × Cout × Cin × Kh × Kw     (H × W = output spatial size)
  FLOPs = 2 × MACs                          (1 MAC = 2 FLOPs)
  peak_time_ms = FLOPs / 10^12 × 1000
  time_ms = peak_time_ms / utilization_fraction
  Bias additions are omitted from MAC estimates; bias parameters count.

Latency, throughput, frame budget
  FPS = 1000 / latency_ms
  frame_period_ms = 1000 / target_FPS
  inference_budget_ms = frame_period_ms − overhead_ms

Runtime memory planning estimate
  runtime_bytes = weights_bytes + 2 × largest_activation_elements × bytes_per_value
  working_budget = 120 MiB (after 64 MiB OS, 24 MiB runtime, 16 MiB I/O, 32 MiB headroom)

Network transfer
  transfer_ms = nbytes × 8 / (link_mbps × 10^6) × 1000
  cloud_roundtrip_ms = transfer_ms + RTT_ms + cloud_inference_ms
  raw RGB frame bytes = width × height × 3;  JPEG 10:1 = raw / 10

Decisions
  Edge worksheet: L, B, P, R, S each 0–2; total ≥ 7 edge, 4–6 hybrid, ≤ 3 cloud.
```

**Reference facts for this quiz**

- SG2002 / LicheeRV Nano: 1 TOPS INT8 NPU with BF16 support; 256 MiB DDR3 SiP (2 Gbit; vendor label "256 MB"); big core 1 GHz RISC-V C906 or Arm Cortex-A53 (pin-selectable); 700 MHz C906 coprocessor; 8051 low-power core; 4-lane MIPI CSI; Wi-Fi 6/BLE on W variants; 100M Ethernet on E variants; Buildroot or Debian; beta PCB revision 70405 limited to 0.5 TOPS.
- Calibration guidance: about 100–1,000 representative training-split images, deployment-matched preprocessing, stratified.
- SG2002 toolchain path: ONNX → TPU-MLIR CV18xx (`--processor cv181x`) → symmetric INT8 `.cvimodel` → `cviruntime` (`CVI_NN_*` API).
- 1 TOPS = 10^12 FLOPs/s (course convention: 1 MAC counts as 2 FLOPs).
