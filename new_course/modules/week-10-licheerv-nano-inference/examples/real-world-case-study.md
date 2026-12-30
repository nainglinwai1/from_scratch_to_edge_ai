# Case Study: A Warehouse Robot's Tote-Vision Node on the LicheeRV Nano

**Week 10 — Running Inference on the LicheeRV Nano** · **Illustrative composite**

> **Read this first.** This is an original, illustrative composite built from public technical facts about the LicheeRV Nano, SG2002, and `cviruntime`. The company, robot, and measurements are fictional. Numbers marked *illustrative* are invented; hardware facts are cited in §7; Week 9 package numbers are real simulator results, not board measurements.

## 1. Scenario and constraints

A warehouse automation start-up, *Northline Robotics* (fictional), builds a low-profile robot that drives along shelving aisles. Before lifting a tote, it checks whether the tote is present, its top is clear, and a person's hand is in the pick zone.

The compute node is a **LicheeRV Nano W**: SG2002 with a **1 TOPS INT8 NPU** (BF16 also supported), **256 MiB DDR3** shared with Linux, **4-lane MIPI CSI** on a 22-pin connector, **WiFi 6 + BLE**, and USB 2.0 OTG Type-C [1][2][5]. A Sipeed camera (model 3754) connects to CSI [2]; battery power makes compute and wake-ups costly.

The target is **30 fps** during a pick approach with a 40 ms budget for capture → preprocess → NPU → postprocess → stop/go signal. The signal is safety-relevant, so tail latency matters. The stop decision stays on the robot. The stock boot demo must be disabled before timing, and production units must be checked for the beta PCB revision that halves NPU throughput.

## 2. Why edge inference here

Cloud inference would add network latency and fail while WiFi roams. The decision is narrow — a few classes from a small crop — and the NPU is already on the robot. The binding constraint is **deterministic latency and thermal stability in a moving, warm environment**, more than bandwidth.

The team starts with the course **TinyCNN INT8 cvimodel** (111,984 bytes, Week 9 verified package) as a stand-in for their 4-class tote classifier. TinyCNN classifies digits, not totes, so it lets them validate the runtime, preprocessing, logging, and thermal behaviour on the target before their model is ready — a common de-risking pattern.

## 3. Bring-up and the first honest measurement

The first benchmark reported *illustrative* 6.8 ms mean and 9.9 ms P95 — poorer and more variable than expected. The failure log found the stock `/etc/rc.local` still launching `/opt/stress-test/stress-test-all.sh`, which starts camera, TPU, audio, and network stress at boot [4]. After clearing `/etc/rc.local` and rebooting, the same run gave *illustrative* 2.8 ms mean and 3.0 ms P95. They logged the demo state thereafter.

The second surprise was the input contract. Their first host script fed raw 0–255 pixels; host accuracy dropped only slightly, but the Week 9 simulator report showed raw pixels dropping accuracy from 99.5% to 94.5% on the first 200 images. They added a parity gate: one golden frame is preprocessed on host and board, and the float32 tensors must agree to `1e-6` before any accuracy or latency run is accepted. The runner log prints the runtime contract: `input` FP32 `[1,1,28,28]`; `logits_Gemm_f32` FP32 `[1,10,1,1]` (ONNX: `logits` `[1,10]`).

## 4. Pipeline budget and profiling

The team's *illustrative* stage means on the LicheeRV Nano were:

| Stage | Mean (ms, illustrative) |
|---|---:|
| Capture (camera dequeue + copy) | 9.5 |
| Preprocess (crop, BGR→gray, resize, normalize) | 5.0 |
| NPU inference (`CVI_NN_Forward`) | 2.8 |
| Postprocess (argmax + threshold) | 0.9 |
| Output (stop/go GPIO + log) | 1.3 |
| **Serial total** | **19.5** |

At 30 fps the period is 33.33 ms; the pipeline uses 58.5%, leaves 13.83 ms headroom, and tops out at 51.3 fps. Capture, at nearly half the pipeline, is the bottleneck — not the NPU. Overlapping capture of the next frame with preprocessing and inference raised throughput toward the slowest stage while single-frame latency stayed 19.5 ms. The stop/go output stayed synchronous; logging moved to a background task. The numbers are illustrative; the method matches the course: monotonic timers, warm-up, many runs, percentiles.

## 5. Thermal, power, and the 30-minute soak

Warehouse ambient was *illustrative* 32°C inside a sealed mast. A 30-minute soak at 30 fps showed block means rising from *illustrative* 19.2 ms to 20.4 ms (+6.3%) while the thermal zone rose from 52°C to 66°C (+14°C). They recorded the thermal-zone path, sample count, and block analysis, added a heatsink, and reduced approach speed to 20 fps outside the final pick. A repeat soak showed drift below 2%.

They also hit a power fault: during a combined WiFi upload and NPU benchmark, the USB-C supply browned out and the board rebooted. The reboot appeared as a missing log tail, so they logged "board rebooted under combined load; suspect supply; move to dedicated 5 V regulator" and fixed it with a dedicated 5 V rail and a shorter, thicker cable. The soak plan follows the course pattern: at least 30 minutes, periodic logging, three blocks, and drift/temperature/RSS/failure reporting. Seeed's reCamera guide reports a stable 30-minute soak on a different SG2002/CV181x board [6]; the team treats that as a target, not a guarantee.

## 6. What they would do next

Before shipping, the team would replace TinyCNN with their 4-class model: collect a calibration set under warehouse lighting, compile with TPU-MLIR for `cv181x`, verify FP32 and INT8 accuracy, and repeat parity, benchmark, and soak. They would test the camera path end to end: the verified Sipeed pages document the vendor MMF path (`sample_vio`, `sensor_test`), not V4L2 on the stock image [3][4], so they would use MMF or verify V4L2 on their exact image. They would keep the failure log and provenance labels because the safety case depends on knowing exactly what was measured.

## 7. Sources

1. Sipeed Wiki, *LicheeRV Nano — Introduction*. https://wiki.sipeed.com/hardware/en/lichee/RV_Nano/1_intro.html. Accessed 2026-12-30.
2. Sipeed Wiki, *LicheeRV Nano — Unboxing Experience*. https://wiki.sipeed.com/hardware/en/lichee/RV_Nano/2_unbox.html. Accessed 2026-12-30.
3. Sipeed Wiki, *LicheeRV Nano — Peripheral*. https://wiki.sipeed.com/hardware/en/lichee/RV_Nano/5_peripheral.html. Accessed 2026-12-30.
4. Sipeed GitHub, *LicheeRV-Nano-Build* (SDK) and 20240124 stock image. https://github.com/sipeed/LicheeRV-Nano-Build and https://github.com/sipeed/LicheeRV-Nano-Build/releases/download/20240124/licheervnano-20230124.img.xz. Accessed 2026-12-30.
5. Sophgo GitHub, *cviruntime*. https://github.com/sophgo/cviruntime. Accessed 2026-12-30.
6. Seeed Studio Wiki, *Deploy Monocular Depth Estimation on reCamera (FastDepth, INT8)* (different board). https://wiki.seeedstudio.com/recamera_deploy_monocular_depth/. Accessed 2026-12-30.

## 8. Discussion questions

1. The first benchmark was 6.8 ms mean because the stock boot demo was running. Should they report it? What belongs in the failure log?
2. Inference is 2.8 ms but the pipeline is 19.5 ms. Where should they optimise first, and why does overlap not reduce single-frame latency?
3. Raw pixels dropped host accuracy only from 99.5% to 98.0%, but the INT8 simulator dropped to 94.5%. Why might the target be more sensitive?
4. The soak showed +6.3% drift and +14°C. What would you report, change, and use as the unsuitability criterion?

## 9. Instructor answers

1. Keep the 6.8 ms log as a measurement under competing stress workloads, but do not present it as the quiet-pipeline benchmark. Log stage = benchmark, symptom = high mean/variance, hypothesis = stock demo, check = `/etc/rc.local` and processes, result = stress-test-all.sh running, fix = clear `/etc/rc.local` and reboot, evidence = before/after logs.
2. Optimise capture first: 9.5 ms is about 48.7% of the pipeline; inference is about 14.4%. Overlap raises throughput, but every frame passes through every stage, so latency remains the sum.
3. INT8 activations are calibrated on normalized inputs; a distribution shift can move them outside calibrated ranges and increase quantisation error. Add an input-parity gate: compare host/board tensors (max abs diff ≤ `1e-6`), verify `INPUT` metadata, then compare logits/top-1 before running the subset.
4. Report block means, drift (+6.3%), temperature change (+14°C), thermal-zone path, duty cycle, enclosure, and RSS. Confirm the demo is disabled and power is stable, then cool or reduce duty cycle and rerun. If drift persists or P95/P99 crosses the 40 ms budget, the board/enclosure is unsuitable and needs a thermal redesign or lower-power model.
