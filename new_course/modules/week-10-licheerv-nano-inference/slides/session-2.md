---
marp: true
theme: week08
paginate: true
size: 16:9
footer: From Scratch to Edge AI · Week 10 · Session 2
---

<!-- _class: lead -->

# Camera → NPU pipeline and profiling

## Week 10 · Session 2 — Running Inference on the LicheeRV Nano

105 minutes · Host simulator for everyone · Camera lab needs a board

> **Week 10 takeaway:** a model only counts as deployed when the board reproduces the host's predictions under a documented input contract, and you can show the latency distribution, memory, and thermal behaviour of that exact setup.

<!--
Speaker notes (0:00–0:01:30). Welcome back. Session 1 ran one preprocessed frame; today we connect a camera, check preprocessing parity end to end, turn logits into actions, and profile the pipeline. The host demo runs everywhere; the board camera path needs hardware. Repeat the takeaway.
-->

---

## From one inference to a pipeline

| Stage | Input | Output | Typical failure |
|---|---|---|---|
| Capture | sensor / MIPI CSI | BGR or YUV frame | resolution, colour order, drops |
| Preprocess | camera frame | model tensor | crop/resize, dtype, layout, stats |
| Inference | tensor | logits | contract mismatch, TPU busy |
| Postprocess | logits | class / boxes / score | threshold, missing NMS |
| Output | decision | file / stream / display / GPIO | blocking I/O |

- Session 1 covered **Inference**. Today covers the other four stages and how they fit a frame period.
- Demo 1 implements all five stages on the host with a simulated camera and ONNX Runtime.

<!--
Speaker notes (0:01:30–0:03:30). Read the table across. Session 1's runner is only the inference row. The camera can easily cost more than TinyCNN inference, so we time every stage. Demo 1 is a host simulator: it teaches the structure and the parity checks, not board latency. Ask students which stage they expect to be slowest on the board; most will guess inference, and the point is to measure.
-->

---

## Session 2 at a glance

**By the end of this session you can:**

- **LO6** — Describe camera capture options, pixel formats, and colour order on the board.
- **LO3** — Audit preprocessing parity from capture to tensor and explain failure modes.
- **LO4** — Build a latency budget against the frame period and profile each stage.
- **LO5** — Run and interpret a soak test with thermal, memory, and power checks.
- **LO7** — Diagnose common camera, runtime, and benchmark problems.
- **LO8** — Report honestly: provenance labels, measured vs simulated, Tools used.

**Also covered:** postprocessing (argmax/top-k/NMS) and output actions — session skills, not a separate LO.

**Agenda:** Welcome (5) → Capture (9) → Pixel formats (3) → Checkpoint 1 (3) → Parity (9) → Post/output (6) → Budget (12) → Break (10) → Soak (6) → Pitfalls (10) → Lab (16) → Debrief/bridge (11) → Wrap (5) = 105 min

<!--
Speaker notes (0:03:30–0:05:30). Walk the objectives and note the break at 0:47. LO8 here is the canonical one: honest reporting with provenance labels and a Tools used disclosure; postprocessing and output actions are session skills, not an LO. The agenda adds a 3-minute pixel-formats block and still sums to 105. The lab at 1:13 uses Demo 1 and Demo 2 on the host; board owners also adapt the pipeline to their capture path. The assignment's on-device evidence depends on measuring these stages and a soak, or on a clearly labelled host-simulator plus board-plan track.
-->

---

<!-- _class: figure-md -->

## What a camera pipeline does

![Camera to NPU pipeline stages](assets/camera-pipeline.svg)

- Every stage has a **contract**; a mismatch shows up as wrong predictions, not a crash.
- **Two parity checks:** compare float32 inputs (max abs diff) and compare logits/top-1 for a known frame.

<!--
Speaker notes (0:05:30–0:08:00). Walk the seven boxes: capture, crop, colour, resize, normalize, NPU inference, postprocess, then output actions. The diagram shows the TinyCNN path: 160x120 BGR synthetic frame, 112x112 centred ROI, BGR to gray, resize to 28, normalize to float32 NCHW, cvimodel. Emphasise the two parity checks: inputs first, then logits. If inputs differ, do not bother running the model.
-->

---

## Camera hardware on the LicheeRV Nano

- **4-lane MIPI CSI**, 22-pin input, supports dual CSI split.
- **2-lane MIPI DSI**, 31-pin output, supports a 6-pin capacitive touchscreen.
- Camera accessory listed as **model 3754**; confirm your SKU and ribbon orientation.
- Stock image paths (wiki and SDK): `/opt/camera.sh`, `/opt/camera2lcd.sh`, `sample_vio 6`, `sensor_test` (YUV dump).
- `sample_vio 6` previews camera on screen; type `255` to exit (wiki).
- Beta 70405: `touch /boot/alpha` + `sensor_cfg.ini.alpha` → `sensor_cfg.ini`.

<!--
Speaker notes (0:08:00–0:10:30). The board's CSI interface is the 22-pin connector; the DSI is the 31-pin one. The Sipeed unboxing page lists camera model 3754. The stock SDK image ships camera.sh and camera2lcd.sh; camera2lcd calls camera.sh then sample_vio. The wiki also documents sensor_test for a single YUV dump. Beta boards need /boot/alpha and the alpha sensor config. No camera was attached in the build environment, so sensor-specific behaviour is unverified here. Remind students to power off before reseating a ribbon.
-->

---

## Capture paths: MMF, sensor_test, V4L2/OpenCV

- **MMF (Multimedia Framework)** — the vendor path documented by Sipeed: unified video/ISP/codec API; `sample_vio` is the example [MMF guide].
- **sensor_test** — dumps a YUV frame; useful for checking sensor and ribbon.
- **V4L2 / OpenCV** — standard Linux camera API (`/dev/video*`, `VideoCapture`), but **not documented for the stock LicheeRV Nano image** in the pages we verified.
- Treat V4L2/OpenCV capture as **unverified** on this board until you test your image and SKU.
- Whatever the path: save one frame, check shape and pixel format, then preprocess.

> MMF accesses hardware directly; the wiki warns that incorrect usage can crash the system. Start from the shipped examples.

<!--
Speaker notes (0:10:30–0:14:00). This is a key honesty point. The Sipeed pages we verified document MMF and sample_vio, not a V4L2 capture path on the stock image. V4L2 and OpenCV VideoCapture are standard on Linux and worth testing, but students must not assume cv2.VideoCapture(0) works out of the box. Check for /dev/video*, the reported fourcc, and whether the vendor sensor scripts need to run first. The MMF guide warns that direct hardware access can crash the system.
-->

---

## Pixel formats and colour order

| Format | Layout | Where you see it |
|---|---|---|
| **BGR** | packed 3-channel, blue first | OpenCV `imread` / `VideoCapture` |
| **RGB** | packed 3-channel, red first | many training pipelines and models |
| **NV12 / NV21** | Y plane + interleaved U/V at half resolution; U/V swapped | camera/ISP output, MMF |
| **YUV420 planar** | separate Y, U, V planes | video pipelines |
| **Grayscale** | one channel | TinyCNN, 28×28 |

```python
rgb  = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
```

- `cviruntime.h` defines pixel enums such as `CVI_NN_PIXEL_BGR_PACKED`, `CVI_NN_PIXEL_YUV_NV12`, `CVI_NN_PIXEL_GRAYSCALE`; our runner uses an FP32 tensor instead.

<!--
Speaker notes (0:14:00–0:17:00). BGR versus RGB is the classic silent bug: OpenCV returns BGR, many models expect RGB. For TinyCNN, BGR2GRAY is correct. YUV is common from sensors: NV12 is Y plus interleaved U/V; NV21 swaps U and V; planar keeps three planes. Wrong U/V order or wrong matrix shifts colours; wrong stride crops or skews. cviruntime's pixel-format enum exists because video paths can feed frames directly, but our TinyCNN runner takes a float32 tensor, so conversion happens on the CPU.
-->

---

## Checkpoint 1 — BGR, RGB, YUV, gray

A camera frame arrives as **NV12 at 640×480**. The model expects **RGB `(1, 3, 224, 224)`** with `/255` scaling only.

- List the conversions in order.
- Give one check for each that catches a mistake.
- What would you see if you skipped the colour conversion?

<!--
Speaker notes (0:17:00–0:20:00). Give 90 seconds. [REVEAL] Convert NV12 to RGB with the correct YUV matrix and U/V order; check a colour chart (red stays red). Resize to 224x224 preserving aspect ratio (letterbox) or following the training recipe; check shape and that objects are not stretched. Convert to float32 and divide by 255; compare a known frame with a reference. Arrange NCHW and check dtype/shape. Skipping colour conversion feeds swapped channels and quietly changes predictions; it does not crash.
-->

---

## Preprocessing parity: the contract

Three places must describe the same input:

1. **Training / calibration** — `ToTensor()` + `Normalize((0.1307,), (0.3081,))` on 28×28 gray.
2. **Compile-time declaration** — TPU-MLIR `--mean 33.3285 --scale 0.012728233 --pixel_format gray`.
3. **Runtime preprocessing** — board code fills `inputs[0]` with 784 float32 values, `[1, 1, 28, 28]`.

```text
(0.1307 × 255 = 33.3285)   1 / (0.3081 × 255) = 0.012728233
y = (p - 33.3285) × 0.012728233 = (p/255 - 0.1307) / 0.3081
```

- The `.cvimodel` does not know your dataset or your resize function.

<!--
Speaker notes (0:20:00–0:23:00). Re-derive the mean and scale: 0.1307 times 255 is 33.3285; 1 over (0.3081 times 255) is 0.012728233. TPU-MLIR multiplies by scale. The runtime receives normalized float32 values for this model. If training, compile-time declaration, and runtime disagree on crop, resize, colour, dtype, layout, or statistics, the NPU still runs and still returns logits — just the wrong ones. The cvimodel has no idea what a camera is.
-->

---

## Parity traps: geometry and resize

- **Crop vs squash:** training cropped a centred digit; resizing the full 4:3 frame changes aspect ratio and adds background.
- **Interpolation:** pick a method and keep it consistent with the calibration set; Demo 1's synthetic 4× upscale is exactly inverted by `INTER_AREA`.
- **Transpose / flip:** catastrophic. Demo 1: transpose → **10.50%**, horizontal flip → **40.50%** (vs 99.50%).
- **Wrong layout:** HWC vs CHW for multi-channel models; for 1-channel TinyCNN, H/W transposition is the visible failure.
- **Resolution:** `[1, 1, 28, 28]`, not 32×32 or 28×28×1 with a different memory order.

<!--
Speaker notes (0:23:00–0:25:30). Geometry errors are the most destructive. Demo 1 numbers on 200 frames: correct 99.50%, transpose 10.50% (near the 10% chance level), horizontal flip 40.50%. The synthetic camera frame uses a 4x nearest-neighbour upscale of the 112x112 ROI; INTER_AREA downsampling recovers the original 28x28 exactly, so parity max abs diff is 0.0. In a real camera, you must match the training crop/letterbox and interpolation policy, not just any resize to 28x28. Ask: why does a horizontal flip hurt a digit classifier so much? Spatial features are mirrored; the model never saw mirrored digits.
-->

---

## Parity traps: colour, dtype, layout, stats

| Variant (200 frames, FP32 ORT) | Correct | Accuracy |
|---|---:|---:|
| correct contract | 199/200 | **99.50%** |
| raw 0–255 | 196/200 | 98.00% |
| divide by 255 only | 192/200 | 96.00% |
| wrong stats (0.5, 0.5) | 148/200 | 74.00% |
| transpose H and W | 21/200 | 10.50% |
| horizontal flip | 81/200 | 40.50% |

- Scale/statistics errors are subtle on FP32 but worse on INT8: Week 9 simulator **99.5% normalized vs 94.5% raw** (first 200).
- A 200-frame difference of one image is 0.5 pp; use enough frames before fine claims.

<!--
Speaker notes (0:25:30–0:28:30). Read the table: the correct contract is 99.5 percent; raw 0-255 loses 1.5 pp; divide by 255 only loses 3.5 pp; wrong mean/std loses 25.5 pp; transpose collapses to chance; horizontal flip 40.5 percent. Raw was less damaging on FP32 than on the INT8 simulator (94.5 percent on the first 200), which is why target-side parity matters. Also warn: one image on 200 frames is 0.5 percentage points, so do not over-interpret a single-frame difference; Week 9 used 2,000 images for its reference.
-->

---

## Postprocessing: argmax, top-k, softmax, NMS

- **argmax** — predicted class; cheap; enough for single-label classification.
- **softmax** — `exp(z_i) / Σ exp(z_j)`; subtract the max for stability; gives a confidence score.
- **top-k** — k highest classes; useful for logs and ambiguity handling.
- **threshold** — low confidence → skip, re-capture, or alert.
- **NMS (non-maximum suppression)** — merge overlapping boxes of the same class for detectors (Week 11); not needed for TinyCNN.

> Postprocessing is part of the measured pipeline. Time it, and make its policy explicit in the report.

<!--
Speaker notes (0:28:30–0:32:00). TinyCNN emits 10 raw logits; argmax gives the class. Softmax is optional and should be numerically stable: subtract the max before exp. Top-k and confidence thresholds are application choices; write them down. NMS is for detection in Week 11, not for this classifier. Remind students that postprocessing code can be slow or blocking too — it belongs in the per-stage timing.
-->

---

## Output actions: file, stream, display, GPIO

| Action | How | Watch out for |
|---|---|---|
| **File / JSONL** | append one record per frame | slow storage, unbounded growth, flush policy |
| **Network stream** | TCP/UDP/RTSP/MQTT over Ethernet/WiFi | blocking send, backpressure, network down |
| **Display** | MIPI DSI / framebuffer (`sample_vio`, `fb_load.sh`) | display buffers add latency |
| **GPIO / alert** | header pins via GPIO/sysfs/libgpiod | pin mux, permissions, debounce |

- UART1/UART2 pins are shared with the Bluetooth chip by default; UART3 is muxed with SDIO (wiki peripheral page).
- Decide what is synchronous (the alert) and what can be asynchronous (the log upload).

<!--
Speaker notes (0:32:00–0:35:00). Output actions often cost more than TinyCNN inference. A file log is easy but can block or grow without bound; a network stream can block; a display holds buffers; a GPIO alert must be wired and permissions configured. On this board pin mux matters: the wiki says UART1/UART2 connect to the UART Bluetooth chip by default and UART3 is SDIO by default, so check before assigning pins. The design question is what must happen before the next frame and what can be queued.
-->

---

<!-- _class: figure-md -->

## Where time goes: the latency budget

![Pipeline latency budget against 30 fps and 60 fps](assets/pipeline-budget.svg)

- Illustrative: 9.5 + 5.0 + 2.8 + 0.9 + 1.3 = **19.5 ms**.
- 30 fps period 33.33 ms → **58.5%** used, **13.83 ms** headroom, max serial **51.3 fps**.
- 60 fps period 16.67 ms → overrun by **2.83 ms**.
- **Illustrative stage means, not board measurements.**

<!--
Speaker notes (0:35:00–0:38:30). Walk the bar: capture 9.5, preprocess 5.0, inference 2.8, postprocess 0.9, output 1.3, total 19.5 ms. At 30 fps the period is 33.33 ms, so the pipeline uses 58.5 percent and leaves 13.83 ms; maximum serial rate is 1000 over 19.5, which is 51.3 fps. At 60 fps the period is 16.67 ms and the same pipeline misses by 2.83 ms. The stage values are illustrative, chosen to make the arithmetic clear; replace them with measured values. Ask which stage dominates: capture, at 9.5 ms, nearly half the pipeline.
-->

---

## Serial vs overlapped pipelines

```text
Serial:     L = L_capture + L_pre + L_infer + L_post + L_out
            rate = 1000 / L
Overlapped: rate ≈ 1000 / max(stage)
            per-frame latency still = sum of stages
```

- Illustrative: serial 19.5 ms → 51.3 fps; ideal overlap limited by capture 9.5 ms → **105.3 fps**, latency still 19.5 ms.
- Seeed reCamera serial check: 18.38 + 35.51 = **53.89 ms**, measured **53.90 ms**, 18.5 fps (different board).
- Overlap raises throughput; it does not reduce single-frame latency.

<!--
Speaker notes (0:38:30–0:41:00). Serial pipelines add; overlapped pipelines are limited by the slowest stage. With the illustrative stages, perfect overlap would raise throughput from 51.3 to 105.3 fps, but a frame still takes 19.5 ms from capture to output. The Seeed serial check is a real cited example on reCamera: 18.38 + 35.51 = 53.89 ms and the measured serial mean is 53.90 ms. That agreement is a useful sanity check for your own sums. Overlap is a throughput tool, not a latency fix.
-->

---

## Profiling per stage

- Timer: `clock_gettime(CLOCK_MONOTONIC)` in C, `time.perf_counter_ns()` in Python.
- Time the stage, **not** the `printf`/logging that reports it.
- Warm up, run many frames, report mean/P50/P95 per stage.
- Demo 1 host simulator (laptop CPU, NOT board) P50: capture ≈ 0.036 ms, preprocess ≈ 0.010, ORT ≈ 0.042, post ≈ 0.008, total ≈ 0.095 ms. Means rise with scheduler spikes.
- Board stages to time: capture/dequeue, colour/resize/normalize, copy into `inputs[0]`, `CVI_NN_Forward`, postprocess, output.
- `--fuse_preprocess` in TPU-MLIR moves preprocessing into the NPU; then the stage boundary changes (CV18xx FAQ).

<!--
Speaker notes (0:41:00–0:44:00). Give the exact host numbers from the executed demo, clearly labelled host simulator. On the board, the stage list matters more than the exact host values. Time capture separately from conversion, and time the copy into the input tensor separately from Forward. If you use TPU-MLIR fuse_preprocess, preprocessing moves into the NPU and you must re-profile; the CV18xx FAQ mentions it. Report mean/P50/P95 per stage so a slow tail is visible.
-->

---

## Checkpoint 2 — budget arithmetic

A serial pipeline has stage means **12.0, 4.0, 3.0, 1.0 ms**. The camera target is **25 fps**.

- What is the frame period?
- What is the total pipeline latency and utilisation?
- What is the ideal overlapped throughput?
- Does the single-frame latency change with overlap?

<!--
Speaker notes (0:44:00–0:47:00). Give 90 seconds. [REVEAL] Period = 1000/25 = 40.0 ms. Total = 12 + 4 + 3 + 1 = 20.0 ms, utilisation 50 percent, headroom 20.0 ms. Ideal overlapped throughput = 1000/12.0 = 83.3 fps, limited by the 12 ms stage. Single-frame latency stays 20.0 ms even when overlapped. If students say 83.3 ms or confuse latency with throughput, revisit the definitions. This is the same arithmetic as the illustrative 19.5 ms pipeline at 30 fps.
-->

---

<!-- _class: lead -->

# Break

## 10 minutes · 0:47–0:57

Check your board temperature if it has been running; note the thermal-zone path.

<!--
Speaker notes (0:47:00–0:57:00). Ten-minute break. If a board is running, ask students to check its temperature and processes; after the break we cover soak and thermal evidence, then pitfalls and the lab.
-->

---

## Soak testing and thermal throttling

- Run the pipeline continuously for **at least 30 minutes**; log latency and temperature periodically.
- Split timed runs into **three equal blocks**; compare means and P95.
- Record: latency drift %, temperature start/end, thermal-zone path, RSS, failures, reboots.
- A 30-minute run at 54.4 fps = **97,920 inferences**; at 18.5 fps = **33,300**.
- Thermal throttling: rising temperature with rising latency; report both, check cooling, rerun cooled.
- Under-voltage: reboots under load look like crashes, not slow runs.

<!--
Speaker notes (0:57:00–1:00:30). A short benchmark answers how fast it is now; a soak answers whether it stays that way. Thirty minutes at 54.4 fps is about 97,920 inferences; at 18.5 fps it is 33,300. Split the timed runs into three blocks and compare means and P95. Report temperature with the path used. If temperature and latency both rise, that is consistent with throttling; check the stock demo, power supply, and cooling before blaming the model. Under-voltage causes reboots, which can masquerade as crashes.
-->

---

## Reading a soak: drift and evidence

Illustrative sample log (`demos/board/sample_board_log.txt`, **NOT board data**):

- n = 300 timed runs after 20 warm-up; mean **2.80 ms**, P50 **2.78**, P95 **2.96**, P99 **3.44**, FPS(mean) **357.0**.
- Blocks: **2.748 → 2.784 → 2.872 ms**; last vs first **+4.51%**.
- Temperature **41.6 → 57.4 °C** (+15.8 °C); RSS 18,252 → 18,312 kB (+60 kB); drift flag true.
- Cited reCamera FastDepth soak: 30 minutes, no crashes, no latency drift, memory stable (different board).

> Report the method and the numbers; replace the illustrative log with `cviruntime_runner` output before citing anything.

<!--
Speaker notes (1:00:30–1:03:30). Walk the illustrative log results, repeatedly labelling them illustrative. Mean 2.80, P50 2.78, P95 2.96, P99 3.44, FPS 357. Block means 2.748, 2.784, 2.872, a 4.51 percent drift; temperature 41.6 to 57.4, up 15.8 degrees; RSS plus 60 kB, stable. The teaching flag triggers on 5 percent block drift or 10 degrees rise. Contrast with Seeed's real reCamera 30-minute combined soak: no crashes, no latency drift, memory stable — a different board. Demo 2 computes all of this from the shipped log.
-->

---

## Board pitfalls I: resources and permissions

- **Stock stack holds TPU/ION:** `Forward` fails or `device_init` asserts → clear `/etc/rc.local` and reboot; on reCamera `sudo /etc/init.d/S93sscma-supervisor stop`.
- **Permissions / not root:** register or forward fails; check file and device permissions; run as root where the image expects it.
- **Missing libraries:** loader error (`libcviruntime... not found`) → use SDK-matched libraries; static-link as in Seeed's example.
- **Uppercase extension:** host toolchain rejects `test.JPG` → rename to lowercase `.jpg`.
- **Wrong model file:** check `ls -l` for 111,984 bytes and the exact path/case.

<!--
Speaker notes (1:03:30–1:07:00). Start with the most common runtime failure: the stock stack holds the TPU or ION memory, so Forward fails or a device_init assertion appears. On LicheeRV Nano clear rc.local and reboot; on reCamera the documented command stops S93sscma-supervisor. Permissions: images may expect root. Missing libs: you linked against the wrong SDK; the Seeed example shows static libraries. Uppercase .JPG is a cited TPU-MLIR troubleshooting item from Seeed. Check the model size and path.
-->

---

## Board pitfalls II: camera, power, thermal

- **Camera black/absent:** power off, reseat the 22-pin ribbon; check sensor config; on 70405 check `/boot/alpha` and `sensor_cfg.ini.alpha`.
- **Camera SKU:** Sipeed lists model 3754; confirm the sensor and connector; the stock image references GC4653 test binaries.
- **Under-voltage:** reboots during NPU load → stable 5 V USB-C supply, short good cable, disconnect camera/display for isolation.
- **Charge-only USB-C cable:** board does not enumerate serial/RNDIS at all.
- **Thermal:** enclosure/soak raises temperature and latency → ventilation, temperature log, block analysis.
- **Beta 70405:** 0.5 TOPS and slower WiFi; record revision.

<!--
Speaker notes (1:07:00–1:10:00). Camera problems are usually mechanical or configuration: ribbon seating, sensor config, beta flags. The camera SKU is a check-your-kit item; the wiki lists model 3754 and the stock camera script references a GC4653 test binary. Power problems look like crashes: use a stable supply and a data-capable cable. Thermal drift shows up in long runs. Beta 70405 is limited to 0.5 TOPS and its WiFi is slower. These are all checks with observable evidence.
-->

---

## Board pitfalls III: software and toolchain

- **Input contract:** raw vs normalized, BGR vs RGB, HWC vs CHW, wrong shape/dtype → check `INPUT` metadata, apply `(p/255 - 0.1307)/0.3081`, compare host.
- **Stock boot demo during benchmark:** stress-test-all.sh perturbs latency → disable and reboot.
- **Credentials:** board README root/cvitek vs wiki RNDIS example root/root → check image notes.
- **V4L2/OpenCV capture:** documented for generic Linux, **unverified** on the stock LicheeRV Nano image → check `/dev/video*`, fourcc, sensor scripts.
- **Host/board confusion:** never label host-simulator or illustrative-log numbers as board measurements.

<!--
Speaker notes (1:10:00–1:13:00). Software failures: the input contract is the big one, followed by the stock demo contaminating the benchmark, credential confusion, and assuming V4L2 capture is documented on this image. The last bullet is about integrity: Demo 1 and the sample log are labelled host/illustrative, and the assignment rubric checks provenance. If you did not measure it on the board, say so.
-->

---

## Guided lab: build a simulated camera→NPU pipeline

**Host (everyone):**

1. Run `week10_demo_1_camera_to_npu_pipeline.ipynb`; record parity, accuracy, six variants, stage timings.
2. Run `week10_demo_2_benchmark_log_analysis.ipynb`; record stats, budgets, drift, temperature.
3. State clearly: host simulator / illustrative log, not board results.

**Board (if attached):**

4. Capture one frame with the vendor path (or a verified V4L2 path).
5. Save it as 28×28 gray, preprocess to a 3,136-byte `.bin`, run the runner.
6. Compare `PRED` with the host; then time capture, preprocess, inference, postprocess separately.
7. Optional: 30-minute soak with the stock demo disabled.

<!--
Speaker notes (1:13:00–1:29:00). Host students work through both notebooks and record their own outputs. Board pairs capture one frame, produce the input bin, run the runner, and compare the PRED line with the host. Then time each stage with a monotonic clock. The important deliverable is a failure log and a labelled evidence table. Circulate: check that the `.bin` is 3,136 bytes, the `INPUT` line matches, and students are not calling host stage timings board latency. If a camera path fails, treat it as a failure-log entry with the exact symptom and the next check.
-->

---

## Lab debrief and failure log

| Field | Example entry |
|---|---|
| Stage | runtime / camera / preprocess / benchmark |
| Symptom | exact error or observation |
| Hypothesis | what you think caused it |
| Check | command or measurement that tests it |
| Result | what happened |
| Fix / next step | change and rerun |
| Evidence | log line, file size, photo, output |

- Debrief questions: where did time go, does it fit the frame period, did predictions match, did it drift?
- “We did not measure it” is an honest answer; make it a next step, not a conclusion.

<!--
Speaker notes (1:29:00–1:35:00). Collect 3-4 failure-log entries from pairs and discuss. Common entries: 3,136-byte mismatch, wrong INPUT format, camera ribbon, stock demo running, login credentials, or host/board mislabelling. Use the four debrief questions to structure the discussion. Emphasise that a failure log with exact symptoms and checks is good engineering evidence and can earn marks in the assignment.
-->

---

## Bridge to Weeks 11 and 12

- **Week 11:** replace TinyCNN with a custom detector — collect and label images (Label Studio), fine-tune a small Ultralytics YOLO model, export ONNX, compile with TPU-MLIR, deploy on the LicheeRV Nano.
- Same disciplines: representative calibration set, input-contract parity, postprocessing (NMS/thresholds), honest latency.
- **Week 12:** capstone — integrate camera + NPU + output, benchmark, document, rehearse, demo.
- The camera path and `cviruntime` runner from today are the foundation for both.

> Next week the model stops being TinyCNN and becomes your own dataset and detector.

<!--
Speaker notes (1:35:00–1:40:00). Frame the bridge: Week 11 is the full data-to-NPU loop with a YOLO detector; the same parity, calibration, postprocessing, and profiling rules apply, plus NMS and thresholds. Week 12 is the capstone with a live demo and report. Today's runner, log format, and pipeline budget carry forward. Encourage students to keep their board notes and failure log; they save time next week.
-->

---

## Wrap-up, homework, and preview

- Today: capture paths and formats → preprocessing parity → postprocessing/outputs → latency budget → per-stage profiling → soak and thermal → pitfalls.
- **Homework:** finish the host lab outputs and write a 150–250-word note comparing host stage timings with the illustrative board log; label what is measured vs simulated.
- With a board: complete a 30-minute soak and bring the log.
- Read `assignment/assignment.md` and `rubric.md`; choose board track or host-simulator + board-plan track.
- **Next:** Week 11 — custom dataset, YOLO, TPU-MLIR, on-device detector.

<!--
Speaker notes (1:40:00–1:45:00). Summarise the pipeline and the evidence required: contract, parity, metrics, budget, soak, failures. Remind students that the assignment has two tracks and that the host track has a lower ceiling for on-device evidence; the rubric is explicit. Preview Week 11. Restate the takeaway and take final questions.
-->
