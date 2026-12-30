# Case Study: A Solar-Powered Crop-Monitoring Camera That Decides Locally

**Week 7 — Edge AI & Hardware Foundations** · **Illustrative composite**

> **Read this first.** An original, illustrative composite built from public technical facts about the SG2002, the LicheeRV Nano, TPU-MLIR, and quantization. It is not a report of a specific company's deployment. Scenario numbers are illustrative unless marked as verified hardware facts or course calculations; sources are listed in §8.

## 1. Scenario and constraints

An orchard cooperative monitors 200 remote blocks with solar-powered camera nodes built around a **LicheeRV Nano** (SG2002): a 1 TOPS INT8 NPU, 256 MiB DDR3 SiP shared with Linux, and a 4-lane MIPI CSI camera input [1][2]. Every ten minutes during daylight, a node captures a 640×640 RGB image, resizes it to 32×32, and classifies it into one of ten leaf-health classes. A positive detection should alert the farm within **2 seconds**. A missed outbreak is costly; a false alarm sends a technician to the wrong block. Nodes share a **0.1 Mbit/s** low-power gateway link, and leaf images are commercially sensitive.

Unlike Week 8's conveyor inspection camera, the binding constraint here is **bandwidth and autonomy**, not frame rate. The Three Ls — latency, limits of bandwidth, and law/privacy — apply with a 2-second alert target. It tests whether we recommend edge AI for the right reason.

## 2. The naive cloud design

Uploading every JPEG rules itself out. A 640×640 RGB frame is `640 × 640 × 3 = 1,228,800` bytes; at JPEG 10:1, 122,880 bytes. Each node produces 144 images per day:

- one node: `144 × 122,880 B = 17.695 MB/day`;
- 200 nodes: `28,800 × 122,880 B = 3.539 GB/day`;
- fleet average: `200 × (122,880 × 8 / 600) = 0.32768 Mbit/s`, **3.28×** the shared 0.1 Mbit/s link before overhead.

One JPEG frame takes `122,880 × 8 / 100,000 = 9.8304 s` to transfer. Adding 100 ms RTT and 25 ms cloud inference gives **9.9554 s**; the raw frame takes 98.304 s and 98.429 s end to end. The 2-second target is missed and the link is oversubscribed on average; raw upload is ten times worse.

## 3. The edge design

The node classifies locally and uploads a small record: label, confidence, timestamp, and a thumbnail on positives. At 100 bytes per image, the fleet uploads `28,800 × 100 B = 2.88 MB/day` — 266.7 bit/s (0.000267 Mbit/s), roughly **1,229× less** than the JPEG stream. The local path takes the illustrative **33 ms** (25 ms inference + 8 ms capture/pre/post), about 302× faster than the 9.9554 s cloud round trip. Images stay on the node, and it works when the gateway is down.

The model is a 666,538-parameter CNN with the same architecture as the course's CIFAR10CNN, retrained on ten leaf-health classes. Weights are 2.666 MB (2.543 MiB) in FP32 and 0.667 MB (0.636 MiB) in INT8; the INT8 runtime estimate is 0.698 MiB, well inside the 120 MiB working budget. It fits in FP32 too, so quantization is not what makes it fit; INT8 is still the NPU's native datapath, enabling the 1 TOPS accelerator and lowering energy. The compute floor is `59,446,272 / 10^12 = 59.45 µs` per image — 8.56 ms per node per day at peak for 144 images, negligible next to the camera and radio. Energy dominates: a 10,000 mAh, 3.7 V battery (37 Wh) with 3 W active 1 minute per 10 minutes and 0.05 W sleep averages **0.345 W**, lasting 107.2 h (4.47 days) without solar.

| Item | Illustrative value |
|---|---:|
| Input / model | 640×640 captured → 32×32; 666,538 params; 59.45 MFLOPs |
| Weights | 2.543 MiB FP32; 0.636 MiB INT8 |
| Runtime memory (INT8) | 0.698 MiB |
| Local decision path | 33 ms |
| Cloud round trip (JPEG, 0.1 Mbit/s) | 9.9554 s |
| Fleet upload: all JPEGs / alerts only | 3.539 GB/day / 2.88 MB/day |
| Battery | 37 Wh; 0.345 W average; 107.2 h |

## 4. Deployment pipeline and calibration

The path is the Week 7 pipeline. Export the PyTorch checkpoint to ONNX (opset 17, batch 1, fixed shape) and validate parity. Audit the graph: standard convolution, activation, pooling, flatten, and dense operators are expected to be 100% NPU-eligible; unusual ops would be replaced or budgeted as CPU fallback. Static INT8 quantization uses **300 training-split images**, 30 per class, fixed seed, preprocessed as the field node does (32×32, RGB, same normalization). The test split stays held out. TPU-MLIR takes the ONNX graph and calibration folder on the CV18xx path (`--processor cv181x`), runs symmetric INT8 calibration, and produces a `.cvimodel`; `cviruntime` loads it on the SG2002 [4][5][6]. The benchmark fixes one input, warms up, reports median and p95, and includes a 30-minute fanless soak. Acceptance is quality: hold out a season from different blocks and lighting, and report per-class recall with latency and memory.

## 5. Field realities and risks

- **Calibration drift.** Lab or previous-season images may not match field lighting, leaf angle, or exposure; clipped highlights can cost more accuracy than quantization. Inspect calibration images and recalibrate when the lens or season changes.
- **Rare-class recall.** Overall accuracy hides rare diseases; report per-class recall and confusion pairs, and tune the threshold against missed outbreaks.
- **Power and weather.** The 4.47-day estimate assumes 10% duty and a healthy battery; cold nights, cloud cover, and retries shrink it. Measure duty cycle and energy in a field trial.
- **Connectivity.** A 0.1 Mbit/s gateway can be intermittent; queue alerts locally and never lose model or calibration state on a power cut.
- **Board revision and enclosure.** Beta PCB 70405 is limited to 0.5 TOPS [1]; benchmark the revision that ships. A sealed fanless enclosure keeps out rain but traps heat, so soak-test it at the hottest expected ambient temperature.

## 6. What to take away

- **Choose edge for the right reason.** Bandwidth and autonomy decide here; the model was never too large. In the warehouse robot assignment, memory binds — the same worksheet can recommend edge for different reasons.
- **Do the arithmetic first.** 3.539 GB/day, a 3.28× link overload, and 9.9554 s per cloud frame persuade better than "edge is faster".
- **Quantize for the datapath, not only size.** INT8 enables the NPU and cuts energy even when FP32 already fits.
- **Calibration and validation are part of the product.** Model, calibration set, test split, and field conditions must line up.

## 7. Discussion questions and instructor notes

**Q1. The alert target is 2 s; the cloud JPEG path takes 9.9554 s. Which term dominates, and what would you change first?**
*Answer:* Transfer dominates (9.8304 s of 9.9554 s). A 1 Mbit/s uplink cuts transfer to 0.983 s and total to 1.108 s, meeting 2 s on average — but the fleet still averages 0.32768 Mbit/s, about one-third of the shared link. Edge sends records.

**Q2. Why is the 0.698 MiB INT8 runtime estimate not the main argument for edge processing?**
*Answer:* It fits in FP32 too (2.793 MiB) inside 120 MiB. Link, privacy, and offline autonomy drive the decision; INT8 helps the NPU datapath and energy.

**Q3. A colleague proposes calibrating with last season's 300 images and checking accuracy on the current test split. What is wrong?**
*Answer:* Last season's images may not match current lighting, lens, or leaves, so activation ranges clip or coarsen; tuning on the test split contaminates the holdout. Calibrate from the current training split, keep test untouched, record seed/indices.

**Q4. Compute is 59.45 µs per image (8.56 ms per day), yet the node needs a battery and solar panel. Why?**
*Answer:* Waking the camera, capturing, preprocessing, radio, and sleep leakage dominate; duty cycling (0.345 W vs 3 W active) matters more than inference microseconds.

**Q5. What does "ultra-low latency" mean here, and why is "zero latency" wrong?**
*Answer:* The local path still takes 33 ms (25 + 8). Edge removes the network round trip, not computation; "zero latency" hides overhead and p95.

## 8. Sources consulted

All links resolved on 2026-12-30; sources support hardware/toolchain facts, not scenario numbers.

1. Sipeed Wiki. "LicheeRV Nano — Introduction." https://wiki.sipeed.com/hardware/en/lichee/RV_Nano/1_intro.html. Accessed 2026-12-30.
2. Sophgo. "SG2002 Technical Reference Manual v1.02." https://github.com/sophgo/sophgo-doc/releases/tag/sg2002-trm-v1.02. Accessed 2026-12-30.
3. Sipeed Wiki. "LicheeRV Nano — Unboxing Experience." https://wiki.sipeed.com/hardware/en/lichee/RV_Nano/2_unbox.html. Accessed 2026-12-30.
4. Sophgo. "TPU-MLIR Quick Start, Appendix 02: CV18xx Guidance." https://github.com/sophgo/tpu-mlir/blob/master/docs/quick_start/source_en/Appx.02_cv18xx_guide.rst. Accessed 2026-12-30.
5. Jacob, B., et al. (2018). "Quantization and Training of Neural Networks for Efficient Integer-Arithmetic-Only Inference." https://arxiv.org/abs/1712.05877. Accessed 2026-12-30.
6. Krishnamoorthi, R. (2018). "Quantizing Deep Convolutional Networks for Efficient Inference: A Whitepaper." https://arxiv.org/abs/1806.08342. Accessed 2026-12-30.
