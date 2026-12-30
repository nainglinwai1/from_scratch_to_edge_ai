# Week 10 · Session 2 — Camera → NPU pipeline and profiling

| Field | Value |
|---|---|
| **Module** | Week 10 — Running Inference on the LicheeRV Nano (From Scratch to Edge AI) |
| **Session** | 2 of 2 |
| **Duration** | 105 minutes (fits a 90–120 minute slot) |
| **Audience** | University students and hobbyists who completed Session 1 |
| **Prerequisites** | Session 1 (bring-up, cviruntime runner, first inference); Week 9 `.cvimodel` and contract; Week 8 preprocessing/metrics |
| **Materials** | LicheeRV Nano with camera (for the full lab), laptop; `week10_demo_1_camera_to_npu_pipeline.ipynb`, `week10_demo_2_benchmark_log_analysis.ipynb`, `demos/board/` runner/logs; Session 2 slides |
| **Learning objectives addressed** | LO3, LO4, LO5, LO6, LO7; LO8 supported through provenance and report practice (LO1–LO2 recapped in profiling) |

> **Week 10 takeaway:** a model only counts as deployed when the board reproduces the host's predictions under a documented input contract, and you can show the latency distribution, memory, and thermal behaviour of that exact setup.

## Session plan

| Time | Section | Content |
|---|---|---|
| 0:00–0:05 | 1. Welcome and roadmap | From one inference to a camera pipeline. |
| 0:05–0:14 | 2. Camera capture | MIPI CSI, MMF vs V4L2/OpenCV, pixel formats. |
| 0:14–0:20 | 3. Checkpoint 1 and colour order | BGR/RGB/YUV/gray conversions. |
| 0:20–0:28:30 | 4. Preprocessing parity | Contract, traps, Demo 1 failure table, audit method. |
| 0:28:30–0:35 | 5. Postprocessing and outputs | Argmax/top-k/NMS; file, stream, display, GPIO. |
| 0:35–0:47 | 6. Latency budget and profiling | Serial vs overlapped, per-stage timers; Checkpoint 3 (slide Checkpoint 2). |
| 0:47–0:57 | Break | — |
| 0:57–1:03 | 7. Soak and thermal throttling | Drift, temperature, power; Checkpoint 4. |
| 1:03–1:13 | 8. Common board pitfalls | Resources, permissions, camera, power, software. |
| 1:13–1:29 | 9. Guided lab | Demo 1 host pipeline + board adaptation. |
| 1:29–1:40 | 10. Debrief and bridge | Failure log, Weeks 11–12. |
| 1:40–1:45 | 11. Wrap-up | Homework and preview. |

## 1. From one inference to a pipeline

Session 1 ran one preprocessed frame through `cviruntime_runner`. An application does more: it captures a frame from a camera, preprocesses it, runs the model, turns logits into a decision, and outputs that decision. Where the single-inference numbers looked comfortable, the pipeline adds stages that often dominate the frame period.

| Stage | Input | Output | Typical failure |
|---|---|---|---|
| Capture | sensor / MIPI CSI | BGR or YUV frame | wrong resolution, colour order, dropped frames |
| Preprocess | camera frame | model tensor | wrong crop/resize, dtype, layout, mean/std |
| Inference | tensor | logits | wrong tensor contract, TPU busy |
| Postprocess | logits | class/boxes/score | wrong threshold, missing NMS |
| Output | decision | file/stream/display/GPIO | blocking I/O, slow logging |

The host demo `week10_demo_1_camera_to_npu_pipeline.ipynb` implements all five stages on a laptop with a **simulated camera frame** and ONNX Runtime; every timing it prints is labelled **host simulator**, not board latency. The board runner supplies the inference stage; the rest you build and measure on the board.

## 2. Camera capture on the LicheeRV Nano

### 2.1 Hardware and the documented path

The board has a **4-lane MIPI CSI** input on a 22-pin connector, supporting dual CSI split, and a **2-lane MIPI DSI** output on a 31-pin connector [1]. Sipeed lists the camera accessory as model 3754 [2]. The stock SDK image ships camera scripts and binaries [5][7][8]:

- `/opt/camera.sh 1` — initializes the sensor and copies `sensor_cfg.ini` into `/mnt/data` if missing.
- `/opt/camera2lcd.sh` — runs `camera.sh` and then `sample_vio 6` (the wiki describes `sample_vio 6` as a real-time camera preview on the screen; type `255` to exit).
- `/mnt/system/usr/bin/sample_vio` and `/mnt/system/usr/bin/sensor_test` — the wiki's paths for the MMF preview and a single-frame YUV dump; binary locations vary by image, so list `/bin`, `/opt`, and `/mnt/system/usr/bin` on yours.
- On revision 70405, run `touch /boot/alpha` and copy `sensor_cfg.ini.alpha` to `sensor_cfg.ini` before camera use [5].

The MMF (Multimedia Framework) is the vendor path: a unified API for video input/output, image signal processing, and hardware encode/decode [7]. The MMF development guide shows how to compile `sample_vio` against the SDK and run it on the board [7]. Because MMF accesses hardware directly, the wiki warns that incorrect usage can crash the system; start from the shipped examples [7].

**What about V4L2 and OpenCV?** Mainline Linux exposes cameras through V4L2 (`/dev/video*`), and OpenCV's `VideoCapture` uses it on ordinary Linux systems [15][16]. However, the Sipeed pages verified for this module document the **MMF/sample_vio** path, not a V4L2/OpenCV capture path on the stock LicheeRV Nano image. Treat V4L2/OpenCV capture on this board as **unverified** until you test it on your image and camera SKU: check whether a `/dev/video*` node exists, which pixel formats it reports, and whether the sensor is configured by the vendor scripts first. Do not write board instructions that assume `cv2.VideoCapture(0)` works out of the box.

### 2.2 V4L2 and OpenCV concepts you still need

Even if your image uses MMF for capture, the vocabulary transfers:

- **Device node** (`/dev/video*`): a V4L2 camera interface. A board with ISP/statistics nodes may expose several; the capture node is the one that supports video capture.
- **Pixel format (fourcc)**: the in-memory layout, for example `NV12` (YUV 4:2:0 semi-planar), `YUYV` (packed 4:2:2), or `RGB3`/`BGR3`. The format determines how you convert to the model's expected input.
- **Buffer exchange**: V4L2 uses `VIDIOC_REQBUFS`, `VIDIOC_QBUF`, `VIDIOC_DQBUF` and `mmap`; the kernel documentation's capture example is the canonical reference [15].
- **OpenCV**: `cv2.VideoCapture` wraps those ioctls; `cap.read()` returns a BGR `uint8` array (OpenCV's convention), and `cap.set(cv2.CAP_PROP_FRAME_WIDTH, ...)` requests a size. Always check `cap.isOpened()` and the actual returned shape rather than trusting the requested size [16].

The `cviruntime.h` header also defines pixel-format enums such as `CVI_NN_PIXEL_BGR_PACKED`, `CVI_NN_PIXEL_RGB_PLANAR`, `CVI_NN_PIXEL_YUV_NV12`, `CVI_NN_PIXEL_YUV_NV21`, and `CVI_NN_PIXEL_GRAYSCALE` [9]. Those describe tensor/frame formats for video paths; our TinyCNN runner uses a plain **FP32 tensor**, so the conversion happens before `CVI_NN_Forward`.

## 3. Colour order and pixel formats

**OpenCV's BGR convention** is the most common silent bug. `cv2.imread` and `cv2.VideoCapture.read()` return channels in B, G, R order. A model trained on RGB expects R, G, B. Fix it explicitly:

```python
rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)     # 3-channel RGB model
gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)  # TinyCNN (1-channel gray)
```

Skipping the conversion does not crash; it feeds the network a colour-swapped image and quietly changes predictions. For TinyCNN, which is grayscale, `BGR2GRAY` is correct for BGR input (the weights are `0.114 B + 0.587 G + 0.299 R`).

**YUV** is what many sensors produce before conversion. `NV12` stores a full-resolution Y plane followed by interleaved U/V at half resolution; `NV21` swaps U and V; `YUV420` planar stores three separate planes. Converting YUV to RGB with the wrong matrix or wrong U/V order shifts colours; converting with wrong stride crops or skews the image. If your pipeline takes MMF/YUV frames, convert using the documented format and verify on a colour test image.

**Grayscale** simplifies colour order but not geometry, dtype, or normalization. TinyCNN's input is `(1, 1, 28, 28)` float32; the 28×28 image is single-channel. Demo 1 synthesises a 160×120 bgr frame, crops a centred 112×112 region, converts BGR→gray, and resizes with `INTER_AREA`; the result matches the direct 28×28 path exactly (max abs diff 0.0 over 200 frames).

> **Checkpoint 1.** A camera frame arrives as `NV12` at 640×480. The model expects RGB `(1, 3, 224, 224)`. List the conversions in order and one check for each that catches a mistake.

<details><summary>Show answer</summary>

(1) Split or convert `NV12` → RGB using the correct YUV matrix and U/V order; check on a colour chart that red stays red. (2) Resize to 224×224 while preserving aspect ratio (letterbox) or following the training recipe; check the output shape and that the object is not stretched. (3) Convert to float32 and apply the model's documented mean/scale (for example `/255` only); compare a known frame's tensor or logits with a reference. (4) Arrange as NCHW `(1, 3, 224, 224)` and confirm dtype float32 before `Forward`.

</details>

## 4. Preprocessing parity

### 4.1 The contract includes calibration and inference

Week 9 compiled TinyCNN with `mean = 33.3285`, `scale = 0.012728233`, `pixel_format gray`, so that the normalized input `(p/255 - 0.1307)/0.3081` is reproduced by `(p - mean) × scale` [11][17]. The Week 9 simulator measured **99.5%** with normalized inputs and **94.5%** with raw 0–255 pixels on the first 200 MNIST images [17]. The input contract is therefore not cosmetic: the calibration set, the compile-time preprocessing declaration, and the runtime tensor must describe the same thing.

Three places must agree:

1. **Training/calibration preprocessing** — `ToTensor()` + `Normalize((0.1307,), (0.3081,))` on 28×28 grayscale.
2. **Compile-time declaration** — TPU-MLIR `--mean 33.3285 --scale 0.012728233 --pixel_format gray`, producing the cvimodel's input contract [11][17].
3. **Runtime preprocessing** — the board code that fills `inputs[0]` with 784 float32 values in `[1, 1, 28, 28]`.

If any one differs in crop, resize, colour, dtype, layout, or statistics, the NPU still runs and still returns logits — they are just the wrong logits.

### 4.2 Quantifying the traps

Demo 1 runs the FP32 ONNX model on the 200 held-out frames with deliberately broken preprocessing. Results from the executed notebook:

| Preprocessing variant | Correct | Accuracy | Delta vs contract |
|---|---:|---:|---:|
| correct contract | 199/200 | 99.50% | — |
| raw 0–255 | 196/200 | 98.00% | −1.50 pp |
| divide by 255 only | 192/200 | 96.00% | −3.50 pp |
| wrong stats (0.5, 0.5) | 148/200 | 74.00% | −25.50 pp |
| transpose H and W | 21/200 | 10.50% | −89.00 pp |
| horizontal flip | 81/200 | 40.50% | −59.00 pp |

Geometry errors (transpose, flip) destroy the spatial pattern and are catastrophic; scale/statistics errors are subtler on FP32 but matter more on INT8. The Week 9 simulator's raw-pixel drop (99.5% → 94.5%) is larger than ORT FP32's raw-pixel drop (99.50% → 98.00%), which is why the contract must be verified on the target. Note also that a 200-frame accuracy difference of one image is 0.5 pp; use enough frames (the assignment asks for a held-out subset, and Week 9 used 2,000 for its reference) before making fine-grained claims.

### 4.3 A practical parity audit

1. Pick a golden frame and save the 28×28 source.
2. On the host, compute the tensor and logits/top-1.
3. On the board, preprocess the same frame; print or dump the first few input floats and compare (max abs diff ≤ 1e-6 for an exact path).
4. Run the cvimodel on that tensor; compare top-1 (and logits if possible) with the host.
5. Only then evaluate on the full held-out subset.

Check the runner's `INPUT` line: `name=input fmt=FP32 count=784 shape=[1,1,28,28]`. If that does not match, stop before debugging accuracy.

> **Checkpoint 2.** Your host preprocessing uses `cv2.resize(gray, (28, 28))` on a full 160×120 frame, while training cropped a centred digit first. What class of error is this, and what symptom would you see?

<details><summary>Show answer</summary>

It is a geometry error: squashing a 4:3 frame into a square changes the digit's aspect ratio and includes background. It is not fixed by normalization. Expect a broad accuracy drop (especially on wide or off-centre digits) and mismatched logits; Demo 1's `camera_frame_to_tensor_whole` helper exists to show this. Fix the crop/letterbox to match training.

</details>

## 5. Postprocessing and output actions

TinyCNN outputs ten raw logits. Postprocessing turns them into a decision:

- **argmax** — the predicted class; cheap and sufficient for single-label classification.
- **softmax** — converts logits to probabilities `exp(z_i) / Σ exp(z_j)` for a confidence score; subtract the max first for numerical stability.
- **top-k** — the k highest-scoring classes; useful for logs and for rejecting ambiguous frames.
- **threshold** — route low-confidence frames to a fallback (skip, re-capture, or alert).
- **NMS (non-maximum suppression)** — for detection models (Week 11), merge overlapping boxes of the same class; not needed for TinyCNN.

Then choose an output action:

| Action | How | Watch out for |
|---|---|---|
| File / JSONL log | append one record per frame | slow storage or unbounded log growth; flush policy |
| Network stream | TCP/UDP/RTSP/MQTT over Ethernet/WiFi | blocking sends; backpressure; network down |
| Display | MIPI DSI / framebuffer (`sample_vio`, `/opt/fb_load.sh`) | display pipeline may hold buffers and add latency |
| GPIO / alert | header pins via GPIO/sysfs/libgpiod | pin mux, permissions, debouncing; check the board's pinout |

Output actions can easily cost more than TinyCNN inference. Time them as part of the pipeline and decide what must be synchronous (the alert) versus asynchronous (the log upload). On this board, UART1/UART2 pins are shared with the Bluetooth chip by default, and UART3 is muxed with SDIO; reconfiguring pin mux requires explicit register writes from the wiki's peripheral page [5]. Do not assume every header pin is free.

## 6. Latency budget and profiling

### 6.1 Serial versus overlapped pipelines

For a **serial** pipeline, stage times add:

```text
L_serial = L_capture + L_preprocess + L_inference + L_post + L_output
max_serial_rate = 1000 / L_serial   (batch-1 frames per second)
```

For an **overlapped** pipeline (stage k+1 works on frame i while stage k handles frame i+1), steady-state throughput is set by the slowest stage: `max_rate ≈ 1000 / max(stage)`, while per-frame latency is still the sum of stage latencies. Overlap raises throughput, not single-frame latency.

Worked example (illustrative stage means, not measurements): capture 9.5 ms, preprocess 5.0 ms, inference 2.8 ms, postprocess 0.9 ms, output 1.3 ms. Serial total = `9.5 + 5.0 + 2.8 + 0.9 + 1.3 = 19.5` ms. At 30 fps the frame period is `1000 / 30 = 33.33` ms; the pipeline uses `19.5 / 33.33 = 58.5%`, leaving `13.83` ms headroom, and the maximum serial rate is `1000 / 19.5 = 51.3` fps. At 60 fps the period is 16.67 ms; the same pipeline overruns by `19.5 - 16.67 = 2.83` ms and drops to 51.3 fps at best. If stages overlapped perfectly, the bottleneck would be capture (9.5 ms) and ideal throughput would be `1000 / 9.5 = 105.3` fps, but single-frame latency would remain 19.5 ms.

The cited reCamera serial example behaves the same way: `18.38 + 35.51 = 53.89` ms, measured serial mean 53.90 ms, 18.5 fps [13]. That agreement is a useful sanity check when you sum your own stages.

### 6.2 Using percentiles in the budget

Use mean for capacity planning and P95/P99 for tail risk. A pipeline that fits on the mean can still miss deadlines when a slow frame hits. Check `mean + margin ≤ frame period`, and inspect whether P95 or P99 crosses the period. In the illustrative log (`demos/board/sample_board_log.txt`): mean 2.80 ms, P50 2.78 ms, P95 2.96 ms, P99 3.44 ms, FPS(mean) 357.0 — about 8.4% of a 33.33 ms frame. The sample log is synthetic; it teaches the calculation, not board performance.

> **Checkpoint 3.** A serial pipeline has stage means 12.0, 4.0, 3.0, and 1.0 ms. What is the 25 fps frame period, the total latency, the utilisation, and the ideal overlapped throughput?

<details><summary>Show answer</summary>

Frame period = `1000 / 25 = 40.0` ms. Total = `12.0 + 4.0 + 3.0 + 1.0 = 20.0` ms. Utilisation = `20.0 / 40.0 = 50%`, headroom 20.0 ms. Ideal overlapped throughput is limited by the slowest stage: `1000 / 12.0 = 83.3` fps, while single-frame latency stays 20.0 ms.

</details>

### 6.3 Profiling per stage

Protect each stage with a monotonic timer and log the elapsed time; in C use `clock_gettime(CLOCK_MONOTONIC)`, in Python `time.perf_counter_ns()`. Time the stage, not the `printf` that reports it. Warm up, run many frames, and report mean/P50/P95 per stage. Demo 1's executed host run shows the structure at the median: capture (simulated) ≈ 0.036 ms, preprocess ≈ 0.010 ms, ONNX Runtime inference ≈ 0.042 ms, postprocess ≈ 0.008 ms, total ≈ 0.095 ms; means can be higher when scheduling spikes occur. Those are host-simulator numbers; on the board, capture and conversion may dominate and the NPU inference will be milliseconds rather than microseconds.

On the board, measure separately: camera capture/dequeue time, colour/resize/normalize, the time to copy into `inputs[0]`, `CVI_NN_Forward`, postprocessing, and output. If you use `--fuse_preprocess` in TPU-MLIR, preprocessing moves into the NPU and the stage boundary changes; the CV18xx guide describes this option in its deployment FAQ [11]. For the default Week 9 model, preprocessing is on the CPU and must be measured there.

Seeed's reCamera runs show that a well-behaved TPU can be very stable: P95 − P50 of 0.03–0.11 ms across the rounded rows (0.10, 0.04, 0.03, 0.11 ms; the guide writes ≤ 0.1 ms), and a 30-minute combined soak with no latency drift [13]. Your LicheeRV Nano result may differ; measure.

## 7. Soak testing and thermal throttling

A short benchmark answers “how fast is it now?”. A soak answers “does it stay that way?”. Run the pipeline continuously for at least 30 minutes (the assignment asks for a soak observation), logging latency and temperature periodically. Analyze in blocks: split the timed runs into three equal blocks and compare block means and P95. Record the temperature at the start and end.

Indicators to report:

- **Latency drift**: last-block mean vs first-block mean, in percent, and P95 change.
- **Temperature change**: first/last reading and the thermal-zone path used.
- **Memory**: RSS change; a steady climb suggests a leak.
- **Failures**: crashes, reboots, dropped frames, `Forward` errors.
- **Power**: whether the board browned out; try a better supply before blaming software.

Worked example (illustrative): first block 18.2 ms, last block 20.6 ms, temperature 45 °C → 68 °C. Drift = `(20.6 - 18.2) / 18.2 = +13.2%`; temperature rise = +23 °C. That is consistent with thermal throttling; report both numbers, check that the stock demo is disabled, improve cooling, and rerun. Do not average the slow tail away.

The cited reCamera example reports “no crashes, no latency drift, memory stable” over a 30-minute combined run [13]. That is a finding from a different board; treat it as a target to test, not a promise. Note also that a 30-minute run at 54.4 fps is 97,920 inferences, while at 18.5 fps it is 33,300 [13]; report the frame count too.

> **Checkpoint 4.** Your 30-minute soak shows first-block mean 18.2 ms, last-block mean 20.6 ms, temperature 45 → 68 °C, and RSS 18,240 → 18,312 kB. What do you report, and what do you check next?

<details><summary>Show answer</summary>

Report +13.2% block drift and +23 °C with the thermal-zone source, RSS +72 kB (stable), and the protocol (runs, warm-up, input). The drift plus temperature rise is consistent with throttling; check that the stock boot demo and camera preview are not consuming resources, confirm the power supply, improve airflow, let the board cool, and rerun. Do not present only the first-block mean.

</details>

## 8. Common board pitfalls

Four misconceptions first. “V4L2/OpenCV capture is documented on this image” — the verified Sipeed path is MMF/`sample_vio`; treat V4L2 as unverified on the stock image [5][7]. “Higher throughput means lower per-frame latency” — overlap raises throughput while single-frame latency stays the sum of stages. “P95 means 95% of frames are slower” — P95 is the value at or below which 95% of frames fall. “The camera frame goes straight into the NPU” — this model takes a normalized float32 tensor, and the host/board preprocessing must match the contract [17].

| Pitfall | Symptom | Fix / check |
|---|---|---|
| Stock stack holds TPU/ION | `Forward` fails, `device_init` assertion | Clear `/etc/rc.local` and reboot on LicheeRV Nano; on reCamera stop `S93sscma-supervisor` [5][8][22][13] |
| Permissions / not root | register or forward fails; device nodes inaccessible | Run as root on images that expect it; check file permissions [8] |
| Missing libraries | loader error (`libcviruntime... not found`) | Use the SDK-matched libraries; static-link like Seeed's example [13] |
| Wrong/uppercase file extension | host toolchain rejects `.JPG` test input | Rename to lowercase `.jpg` [13] |
| Camera ribbon / sensor config | black image, sensor init errors | Power off, reseat ribbon; check beta `/boot/alpha` + `sensor_cfg.ini.alpha` [5] |
| Under-voltage / weak cable | reboots under NPU load | Stable USB-C supply, short good cable, disconnect peripherals [8] |
| Beta 70405 | lower/unstable throughput, slower WiFi | Treat as 0.5 TOPS; record revision [1] |
| Wrong input contract | plausible logits, poor accuracy | Check `INPUT` metadata, normalize `(p/255-0.1307)/0.3081`, compare host [17] |
| Stock boot demo during benchmark | high/noisy latency | Disable `/etc/rc.local`, confirm processes gone [8][22] |
| Thermal enclosure | rising latency in long runs | Ventilation/heatsink, temperature log, block analysis [13] |

## 9. Guided lab

**On the host (everyone).** Run `week10_demo_1_camera_to_npu_pipeline.ipynb` top to bottom and record: parity max abs diff, accuracy on 200 frames, the six preprocessing variants, and the host stage timings. Run `week10_demo_2_benchmark_log_analysis.ipynb` and record the illustrative log's mean/P50/P95/P99/FPS, 30/60 fps budget check, block drift, and temperature change. Label both as host/illustrative.

**On the board (if attached).** Adapt the host pipeline to your capture path: use the vendor `sample_vio`/MMF path or a verified V4L2 path, save one frame, preprocess it with the TinyCNN contract, and run `cviruntime_runner` on the resulting `.bin`. Compare its `PRED` line with the host. Then time capture, preprocess, inference (`Forward`), and postprocess separately. Run a 30-minute soak with the stock demo disabled. Record everything in a failure log: what failed, the exact error text, the stage, the hypothesis, and the fix.

**Without a board (as in this build environment).** Produce the host results, the board integration plan (which capture API, which pixel format, which preprocessing function, which output action), and a failure log for the host path (for example, the wrong-preprocessing variants). Do not claim board measurements.

## 10. Debrief and bridge to Weeks 11–12

A good debrief answers four questions: where did the time go, does the pipeline fit the frame period, did predictions match the host, and did the result drift over time? If the answer to any is “we did not measure it”, the report is incomplete.

Week 11 takes this pipeline and replaces the MNIST classifier with a custom detector: collect and label images (Label Studio), fine-tune a small Ultralytics YOLO model, export ONNX, compile with TPU-MLIR, and deploy on the LicheeRV Nano. The same disciplines apply: calibration set representativeness, input contract parity, postprocessing (NMS/thresholds), and honest latency reporting. Week 12 turns it into a capstone with a live demo, benchmark, and report. The camera and `cviruntime` skills from today are the foundation for both.

## 11. Summary, homework, and preview

Today: capture path and pixel formats; the preprocessing contract and its failure modes; postprocessing and output actions; serial versus overlapped latency budgets; per-stage profiling; soak and thermal evidence; and a pitfall checklist.

**Homework**

- Finish the guided-lab host outputs and write a 150–250-word lab note comparing host stage timings with the illustrative board log. State clearly what is measured and what is simulated.
- On a board: complete the 30-minute soak and bring the log.
- Read the assignment brief (`assignment/assignment.md`) and rubric; choose the board track or the instructor-approved host-simulator + board-plan track.
- Preview: next week, the model stops being TinyCNN and becomes your own dataset and detector.
