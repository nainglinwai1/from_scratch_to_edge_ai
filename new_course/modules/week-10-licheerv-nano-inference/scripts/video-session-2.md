# Video Script — Week 10, Session 2: Camera → NPU pipeline and profiling

**Course:** From Scratch to Edge AI (12 weeks)
**Module:** Week 10 — Running Inference on the LicheeRV Nano
**Session:** 2 of 2 · 105 minutes (including a 10-minute break)
**Slides:** `slides/session-2.md` (27 slides)
**Recording format:** screen capture of slides + presenter camera + host demo capture; optional board camera b-roll

## Production notes

- **Host simulator vs board.** `week10_demo_1_camera_to_npu_pipeline.ipynb` runs on a laptop with a synthetic camera frame and ONNX Runtime. Its stage timings are host-simulator numbers, not LicheeRV Nano latency. Say this every time a timing appears.
- **Illustrative log.** `demos/board/sample_board_log.txt` is a synthetic teaching template, not board data. The Seeed reCamera FastDepth numbers are real cited measurements on a different board, always attributed as such. Never merge the two into a “LicheeRV Nano result”.
- No camera was attached in the course build environment; the V4L2/OpenCV capture path on the stock LicheeRV Nano image is explicitly unverified. Do not record b-roll that implies a verified V4L2 pipeline.
- Pronunciation: BGR = “B-G-R”; NV12 = “N-V twelve”; NMS = “N-M-S”; cviruntime = “C-V-I runtime”; cvimodel = “C-V-I model”.
- The break is at 0:47–0:57. Stop narration for ten minutes.
- **Spoken length:** the `[SAY]` narration totals **3,260 words**. At 130–150 spoken words per minute that is about **22–25 minutes of speech**; the rest is the 10-minute break, the guided lab, checkpoint pauses, and demonstration time. Do not fill every minute with narration.

## Run of show

| Time | Slides | Segment | Notes |
|---|---|---|---|
| 0:00–0:05 | 1–3 | Welcome, pipeline overview, objectives | State the takeaway. |
| 0:05–0:14 | 4–6 | Pipeline stages; camera hardware; capture paths | Stress V4L2 unverified. |
| 0:14–0:20 | 7–8 | Pixel formats; Checkpoint 1 | BGR/RGB/YUV examples. |
| 0:20–0:28:30 | 9–11 | Preprocessing contract; geometry and stats traps | Use the Demo 1 table. |
| 0:28:30–0:35 | 12–13 | Postprocessing; output actions | Tie to frame budget. |
| 0:35–0:47 | 14–17 | Latency budget; overlap; profiling; Checkpoint 2 | Work the 19.5 ms example. |
| 0:47–0:57 | 18 | Break | 10 minutes. |
| 0:57–1:03:30 | 19–20 | Soak, throttling, reading a soak | Label the sample log illustrative. |
| 1:03:30–1:13 | 21–23 | Pitfalls I–III | Invite lab failures. |
| 1:13–1:29 | 24 | Guided lab | Demo 1 + Demo 2 + board adaptation. |
| 1:29–1:40 | 25–26 | Debrief/failure log; Weeks 11–12 bridge | Collect entries. |
| 1:40–1:45 | 27 | Wrap-up and homework | Restate takeaway. |

## Slide-by-slide script

**[0:00–0:01:30] Slide 1 — Camera → NPU pipeline and profiling**

[ON SCREEN] Title slide, Session 2, takeaway quote.

[SAY] Welcome to Session 2. Session 1 ran one preprocessed frame through the cviruntime runner. Today we connect a camera to that runner, check that the whole chain from sensor frame to tensor is consistent, turn logits into an action, and profile where the milliseconds go. The host demo runs on every laptop; a board and camera are needed for the full lab. The takeaway is the same as Session 1: deployment is evidence — predictions that match the host under a documented contract, plus measured latency, memory, and thermal behaviour. Today we add the pipeline around the inference that Session 1 isolated.

[DO] Show a board with camera only if available and clearly labelled as b-roll.

[PAUSE 3 seconds]

[TRANSITION] Start by seeing the whole pipeline at once.

---

**[0:01:30–0:03:30] Slide 2 — From one inference to a pipeline**

[ON SCREEN] Five-stage table.

[SAY] An application has five stages. Capture turns light into a frame, usually BGR or YUV from a sensor. Preprocess crops, converts colour, resizes, normalizes, and lays out the tensor. Inference runs the cvimodel on the NPU. Postprocess turns logits into a class, boxes, or a score. Output writes a file, sends a stream, draws on a display, or drives a GPIO alert. Session 1 covered inference in isolation. In practice capture and preprocessing often cost more than TinyCNN inference, so we must time every stage. Demo 1 implements all five stages on the host with a synthetic camera frame and ONNX Runtime. It is a simulator: it teaches structure and parity, not board latency. Ask which stage you expect to dominate; measure before you answer.

[DO] Point along the table.

[TRANSITION] Here is what we will cover today.

---

**[0:03:30–0:05:30] Slide 3 — Session 2 at a glance**

[ON SCREEN] Objectives LO3–LO8, postprocessing/output as session skills, and agenda.

[SAY] By the end of this session you can describe camera capture options and colour formats on the board, audit preprocessing parity from capture to tensor, build a latency budget against the frame period and profile stages, run and interpret a soak with thermal and memory checks, diagnose common camera and benchmark problems, and report honestly with provenance labels and a Tools used disclosure. We also cover postprocessing and output actions as session skills, not a separate LO. The break is at 0:47. The lab at 1:13 uses Demo 1 and Demo 2 on the host; board pairs adapt the pipeline to their capture path. The assignment asks for on-device evidence or a clearly labelled host-simulator plus board-plan track, and the rubric is explicit about the ceiling for each.

[DO] Read the agenda; note the break.

[TRANSITION] First, what a camera pipeline actually looks like.

---

**[0:05:30–0:08:00] Slide 4 — What a camera pipeline does**

[ON SCREEN] Camera-to-output diagram.

[SAY] Follow the diagram. A 160 by 120 BGR frame is captured; we crop a centred region of interest; convert BGR to grayscale; resize to 28 by 28; normalize with the TinyCNN contract; run the cvimodel; postprocess ten logits; and choose an output action. Every box has a contract, and a mismatch does not crash — it returns plausible wrong logits. So we do two parity checks. First, compare the float32 input tensor from the board path with the host path; the maximum absolute difference should be at or below one times ten to the minus six for an exact path. Second, compare logits or top-one for a known frame. Only after both agree do we evaluate a held-out subset.

[DO] Walk the seven boxes; highlight the two parity checks.

[TRANSITION] Start with the hardware that produces the frame.

---

**[0:08:00–0:10:30] Slide 5 — Camera hardware on the LicheeRV Nano**

[ON SCREEN] CSI/DSI specs, camera model 3754, stock scripts, beta config.

[SAY] The board has a four-lane MIPI CSI input on a 22-pin connector supporting dual CSI split, and a two-lane MIPI DSI output on a 31-pin connector that supports a 6-pin capacitive touchscreen. The camera accessory is listed as model 3754 on the Sipeed unboxing page; confirm your SKU, connector, and ribbon orientation. The stock SDK image ships camera scripts: slash opt slash camera dot sh initializes the sensor and copies the sensor configuration; slash opt slash camera2lcd dot sh runs that and then sample_vio six, which the wiki describes as a real-time preview on the screen; sensor_test dumps a single YUV frame. On beta revision 70405, you also need the alpha boot flag and sensor config. No camera was attached in the build environment, so treat sensor-specific behaviour as unverified. Always power off before reseating the ribbon.

[DO] Point at CSI and DSI connectors on b-roll if available.

[TRANSITION] Which software path captures the frame?

---

**[0:10:30–0:14:00] Slide 6 — Capture paths: MMF, sensor_test, V4L2/OpenCV**

[ON SCREEN] MMF, sensor_test, V4L2/OpenCV; unverified warning.

[SAY] This slide is about honesty as much as technology. The Sipeed pages we verified document the vendor MMF path — the Multimedia Framework with a unified video, ISP, and codec API, and sample_vio as its example. sensor_test is useful for checking the sensor and ribbon with a single YUV dump. V4L2 and OpenCV are the standard Linux camera APIs: device nodes under slash dev slash video, fourcc pixel formats, buffer queues, and cv2.VideoCapture. They are well documented in general Linux references. However, the Sipeed pages we verified do not document a V4L2 or OpenCV capture path on the stock LicheeRV Nano image. So treat it as unverified until you test it on your image and camera SKU: check whether the device node exists, which format it reports, and whether the vendor sensor scripts must run first. Do not write board instructions that assume VideoCapture zero works out of the box. Also note the MMF guide's warning: direct hardware access can crash the system, so start from the shipped examples.

[DO] Show the three-path list; pause on “unverified”.

[TRANSITION] Whatever path you use, the frame has a pixel format.

---

**[0:14:00–0:17:00] Slide 7 — Pixel formats and colour order**

[ON SCREEN] Format table and cvtColor snippet.

[SAY] OpenCV returns BGR: blue, green, red. Many training pipelines expect RGB. Converting is one line, cvtColor with COLOR_BGR2RGB, and skipping it is the classic silent bug: the model runs, the accuracy drops, and nothing crashes. TinyCNN is grayscale, so BGR2GRAY is correct for BGR input; the weights are 0.114 blue plus 0.587 green plus 0.299 red. YUV is what many sensors produce: NV12 has a full-resolution Y plane followed by interleaved U and V at half resolution; NV21 swaps U and V; planar YUV420 keeps three planes. Wrong U/V order or the wrong matrix shifts colours; wrong stride crops or skews the image. The cviruntime header defines pixel-format enums such as BGR packed, YUV NV12, and grayscale, because video paths can feed frames directly. Our TinyCNN runner takes a float32 tensor, so conversion happens before Forward.

[DO] Show the format table; demonstrate cvtColor if a demo window is open.

[TRANSITION] Let us test this with a checkpoint.

---

**[0:17:00–0:20:00] Slide 8 — Checkpoint 1 — BGR, RGB, YUV, gray**

[ON SCREEN] NV12 640×480 to RGB 224×224 scenario.

[SAY] A camera frame arrives as NV12 at 640 by 480. The model expects RGB, one by three by 224 by 224, with divide-by-255 scaling only. Take ninety seconds and list the conversions in order, give one check for each that catches a mistake, and say what you would see if you skipped colour conversion. Think about shape, aspect ratio, and dtype as well as colour.

[PAUSE 90 seconds]

[REVEAL] First, convert NV12 to RGB with the correct YUV matrix and U/V order; check a colour chart so red stays red. Second, resize to 224 by 224 preserving aspect ratio, by letterboxing or the training recipe; check the output shape and that objects are not stretched. Third, convert to float32 and divide by 255; compare a known frame with a reference. Fourth, arrange as NCHW and confirm dtype and shape. If you skip colour conversion, channels are swapped, predictions change quietly, and nothing crashes.

[DO] Take one answer per sub-question before revealing.

[TRANSITION] Colour is one part of the preprocessing contract.

---

**[0:20:00–0:23:00] Slide 9 — Preprocessing parity: the contract**

[ON SCREEN] Three places that must agree; mean/scale formula.

[SAY] Three places must describe the same input. Training and calibration used ToTensor and Normalize with mean 0.1307 and standard deviation 0.3081 on 28 by 28 grayscale. Week 9's compile-time declaration used TPU-MLIR mean 33.3285, scale 0.012728233, pixel format gray. The runtime must fill inputs zero with seven hundred eighty-four float32 values in one by one by twenty-eight by twenty-eight layout. Re-derive it: 0.1307 times 255 is 33.3285; one over 0.3081 times 255 is 0.012728233; and the formula y equals x minus mean times scale is the same arithmetic as p over 255 minus 0.1307 over 0.3081. If crop, resize, colour, dtype, layout, or statistics disagree, the NPU still runs and still returns logits — the wrong logits. The cvimodel has no idea what a camera is; your preprocessing code is the contract.

[DO] Work the two multiplications on screen or whiteboard.

[TRANSITION] Geometry mistakes are the most dramatic.

---

**[0:23:00–0:25:30] Slide 10 — Parity traps: geometry and resize**

[ON SCREEN] Crop vs squash, interpolation, transpose/flip numbers, layout.

[SAY] Geometry errors are the most destructive. If training cropped a centred digit and deployment squashes a full 4:3 frame into a square, the aspect ratio changes and background enters. Pick an interpolation method and keep it consistent with the calibration set; in the synthetic demo, a 4× nearest-neighbour upscale is exactly inverted by INTER_AREA, so parity is zero. Transpose and flip are catastrophic: on 200 frames Demo 1 measured 10.50 percent for transposed images, near the 10 percent chance level for ten classes, and 40.50 percent for horizontal flips, against 99.50 percent for the correct path. Why does a flip hurt so much? The model never saw mirrored digits, so the spatial features are wrong. For multi-channel models, HWC versus CHW layout matters; for one-channel TinyCNN, transposing height and width is the visible failure. Always check the shape: one by one by twenty-eight by twenty-eight.

[DO] Show the Demo 1 numbers; ask why a flip hurts.

[TRANSITION] Statistics and dtype are subtler.

---

**[0:25:30–0:28:30] Slide 11 — Parity traps: colour, dtype, layout, stats**

[ON SCREEN] Demo 1 variant table; Week 9 raw vs normalized.

[SAY] Here is the executed Demo 1 table on the 200 held-out frames. Correct contract: 199 out of 200, 99.50 percent. Raw 0 to 255: 98.00 percent, a 1.5 percentage point drop. Divide by 255 only: 96.00 percent. Wrong mean and standard deviation of 0.5: 74.00 percent, down 25.5 points. Transpose: 10.50. Horizontal flip: 40.50. Scale and statistics errors are subtle on FP32 but can be worse on INT8: the Week 9 simulator reported 99.5 percent normalized versus 94.5 percent raw on the first 200 images. Also be careful with small samples: one image out of 200 is 0.5 percentage points, so do not make fine claims from a single frame; Week 9 used two thousand images for its reference. The assignment asks for a held-out subset for exactly this reason.

[DO] Read the table; note the 200-frame granularity.

[TRANSITION] The model outputs logits; now turn them into an answer.

---

**[0:28:30–0:32:00] Slide 12 — Postprocessing: argmax, top-k, softmax, NMS**

[ON SCREEN] Definitions of argmax, softmax, top-k, threshold, NMS.

[SAY] Argmax gives the predicted class and is cheap, which is enough for single-label classification. Softmax converts logits into probabilities using exp of z i over the sum of exp of z j; subtract the maximum first for numerical stability, otherwise large logits overflow. Top-k returns the k highest classes for logs or ambiguity handling. A confidence threshold routes low-confidence frames to a fallback such as skip, re-capture, or alert. NMS, non-maximum suppression, merges overlapping boxes of the same class for detectors in Week 11; TinyCNN does not need it. Two rules: postprocessing is part of the measured pipeline, so time it; and its policy, threshold, top-k, fallback, belongs in the report. A confidence score without a policy is not a decision.

[DO] Show the softmax formula; mention numerical stability.

[TRANSITION] Then the decision has to go somewhere.

---

**[0:32:00–0:35:00] Slide 13 — Output actions: file, stream, display, GPIO**

[ON SCREEN] Action table; pin-mux note.

[SAY] Four output families. A file or JSON Lines log is easy to inspect but can block or grow without bound, and you need a flush policy. A network stream over TCP, UDP, RTSP, or MQTT is flexible but can block, face backpressure, or lose the network. Display over MIPI DSI or the framebuffer is useful for demos, but the display pipeline holds buffers and adds latency. A GPIO or alert is a physical action; check pin mux, permissions, and debouncing. On this board, the wiki notes that UART1 and UART2 pins connect to the UART Bluetooth chip by default, and UART3 is muxed with SDIO, so not every header pin is free. Decide what is synchronous, such as the alert, and what can be asynchronous, such as the log upload. Output actions often cost more than TinyCNN inference; time them.

[DO] Point to the GPIO/UART note; mention `fb_load.sh`.

[TRANSITION] Which brings us to the budget.

---

**[0:35:00–0:38:30] Slide 14 — Where time goes: the latency budget**

[ON SCREEN] Pipeline budget diagram.

[SAY] Let us add up illustrative stage means: capture 9.5 milliseconds, preprocess 5.0, inference 2.8, postprocess 0.9, output 1.3. The serial total is 19.5 milliseconds. At 30 frames per second the frame period is 1000 over 30, which is 33.33 milliseconds. The pipeline uses 19.5 over 33.33, about 58.5 percent, leaving 13.83 milliseconds of headroom. The maximum serial rate is 1000 over 19.5, which is 51.3 frames per second. At 60 frames per second the period is 16.67 milliseconds, and the same pipeline overruns by 19.5 minus 16.67, which is 2.83 milliseconds. Notice which stage dominates: capture at 9.5 milliseconds is nearly half of the 19.5-millisecond pipeline. These stage values are illustrative — chosen to make the arithmetic clear. Replace them with your measured values before drawing conclusions.

[DO] Walk the two bars; highlight the 2.83 ms overrun.

[TRANSITION] Adding stages assumes no overlap.

---

**[0:38:30–0:41:00] Slide 15 — Serial vs overlapped pipelines**

[ON SCREEN] Formulas; 105.3 fps ideal overlap; Seeed serial check.

[SAY] In a serial pipeline, latency is the sum of stages and rate is 1000 over that sum. In an overlapped pipeline, stage k plus one works on one frame while stage k works on the next, so steady-state rate approaches 1000 over the slowest stage. Single-frame latency still equals the sum of all stages. With our illustrative values, ideal overlap would raise throughput from 51.3 to 1000 over 9.5, about 105.3 frames per second, while a frame still takes 19.5 milliseconds from capture to output. Seeed's reCamera serial example is a useful sanity check: 18.38 plus 35.51 is 53.89 milliseconds, and the measured serial mean is 53.90 milliseconds, about 18.5 frames per second. That is a different board, cited as an example. Overlap is a throughput tool, not a latency fix.

[DO] Point to the formulas; pause on “latency still = sum”.

[TRANSITION] To improve any of this, you need per-stage numbers.

---

**[0:41:00–0:44:00] Slide 16 — Profiling per stage**

[ON SCREEN] Timer APIs, Demo 1 host timings, board stage list, fuse_preprocess note.

[SAY] Protect each stage with a monotonic timer: clock_gettime with CLOCK_MONOTONIC in C, or time dot perf_counter_ns in Python. Time the stage, not the print that reports it. Warm up, run many frames, and report mean, P50, and P95 per stage. Demo 1's executed host run gives the structure at the median, which is robust to scheduler spikes: capture about 0.036 milliseconds, preprocess 0.010, ONNX Runtime inference 0.042, postprocess 0.008, total about 0.095 milliseconds; the mean can be higher when the laptop scheduler injects spikes. Those are host-simulator numbers, not board latency. On the board, time capture and dequeue, colour, resize and normalize, the copy into the input tensor, Forward, postprocess, and output. If you use TPU-MLIR's fuse_preprocess option, preprocessing moves into the NPU and the stage boundary changes; the CV18xx FAQ mentions it. Re-profile after changing the pipeline.

[DO] Show the host numbers with the “host simulator” label prominent.

[TRANSITION] Let us check the arithmetic with a checkpoint.

---

**[0:44:00–0:47:00] Slide 17 — Checkpoint 2 — budget arithmetic**

[ON SCREEN] 12, 4, 3, 1 ms stages at 25 fps.

[SAY] A serial pipeline has stage means 12.0, 4.0, 3.0, and 1.0 milliseconds. The camera target is 25 frames per second. Take ninety seconds: what is the frame period, the total latency, the utilisation, the ideal overlapped throughput, and does single-frame latency change with overlap?

[PAUSE 90 seconds]

[REVEAL] The period is 1000 over 25, which is 40.0 milliseconds. Total latency is 12 plus 4 plus 3 plus 1, which is 20.0 milliseconds; utilisation is 20 over 40, 50 percent, leaving 20 milliseconds headroom. Ideal overlapped throughput is limited by the slowest stage, 1000 over 12, or 83.3 frames per second. Single-frame latency stays 20.0 milliseconds even when overlapped. If you said 83.3 milliseconds or mixed up throughput and latency, revisit the definitions: latency is milliseconds per frame, throughput is frames per second.

[DO] Work it step by step after the pause.

[TRANSITION] We are at the break.

---

**[0:47:00–0:57:00] Slide 18 — Break**

[ON SCREEN] Break card, 10 minutes.

[BREAK — 10 minutes]

[SAY] Ten-minute break. If a board has been running, check its temperature and processes. When we return: soak testing, thermal drift, pitfalls, and the lab.

[DO] Stop narration. Resume at 0:57.

[TRANSITION] Welcome back. Short runs are not enough.

---

**[0:57:00–1:00:30] Slide 19 — Soak testing and thermal throttling**

[ON SCREEN] Soak protocol, inference counts, throttling and under-voltage.

[SAY] A short benchmark answers how fast it is now; a soak answers whether it stays that way. Run the pipeline continuously for at least thirty minutes and log latency and temperature periodically. Split the timed runs into three equal blocks and compare block means and P95. Record latency drift as a percentage, temperature start and end, the thermal-zone path, RSS, failures, and reboots. Thirty minutes at 54.4 frames per second is 97,920 inferences; at 18.5 frames per second it is 33,300. That is enough to expose leaks, power problems, or throttling. Thermal throttling shows as rising temperature with rising latency; report both, check cooling, and rerun cooled. Under-voltage from a weak supply causes reboots under load, which look like crashes rather than slow runs. Check the supply before blaming code.

[DO] Show the inference counts; mention the stock demo again.

[TRANSITION] What does a soak log actually look like?

---

**[1:00:30–1:03:30] Slide 20 — Reading a soak: drift and evidence**

[ON SCREEN] Illustrative sample log stats; Seeed soak contrast.

[SAY] The shipped sample log is an illustrative template, not board data. It has 300 timed runs after 20 warm-up. Mean 2.80 milliseconds, P50 2.78, P95 2.96, P99 3.44, and FPS from the mean about 357. Block means are 2.748, 2.784, and 2.872 milliseconds, a 4.51 percent drift from first to last. Temperature rises from 41.6 to 57.4 degrees, up 15.8 degrees; RSS goes from 18,252 to 18,312 kilobytes, a 60-kilobyte change, which is stable. The teaching flag triggers on five percent block drift or ten degrees rise, so it reports drift. Contrast that with Seeed's real reCamera 30-minute combined soak: no crashes, no latency drift, memory stable — on a different board. Demo 2 computes all of this from the log. Replace the sample log with your runner output before citing anything.

[DO] Show the numbers, repeatedly labelled illustrative.

[TRANSITION] Now the pitfalls that produce these failures.

---

**[1:03:30–1:07:00] Slide 21 — Board pitfalls I: resources and permissions**

[ON SCREEN] Stock stack, permissions, missing libs, uppercase extension, model file.

[SAY] The most common runtime failure is resource ownership. The stock stack holds TPU or ION memory, so Forward fails or a device_init assertion appears. On LicheeRV Nano, clear rc dot local and reboot; on reCamera, the documented command stops S93sscma-supervisor. Next, permissions: images may expect root for device access; check file and device permissions. Missing libraries show up as a loader error; you linked against the wrong SDK. Seeed's example links static cviruntime, kernel, and math libraries. Uppercase extensions are a cited TPU-MLIR troubleshooting item: a test file named dot J-P-G is rejected, so rename to lowercase dot j-p-g. And check the model itself: the INT8 file should be 111,984 bytes at the exact path and case. Each of these has a quick observable check.

[DO] Show the checklist; link each to the Exercise 3 triage.

[TRANSITION] Some failures are physical.

---

**[1:07:00–1:10:00] Slide 22 — Board pitfalls II: camera, power, thermal**

[ON SCREEN] Camera ribbon/config, SKU, under-voltage, cable, thermal, beta.

[SAY] Camera failures are usually mechanical or configuration. A black or absent image: power off, reseat the 22-pin ribbon, check the sensor config; on 70405 check the alpha boot flag and sensor config. Camera SKUs vary: Sipeed lists model 3754, and the stock camera script references a GC4653 test binary, so confirm your sensor and connector. Power: reboots during NPU load suggest under-voltage; use a stable 5-volt USB-C supply and a short good cable, and disconnect camera or display for isolation. A charge-only USB-C cable will not enumerate serial or RNDIS at all. Thermal: an enclosure or a long soak raises temperature and latency; improve airflow, log temperature, and analyze blocks. And remember beta 70405 is 0.5 TOPS with slower WiFi.

[DO] Show the list; remind students to power off before ribbon work.

[TRANSITION] Finally, software and toolchain pitfalls.

---

**[1:10:00–1:13:00] Slide 23 — Board pitfalls III: software and toolchain**

[ON SCREEN] Input contract, stock demo, credentials, V4L2 unverified, provenance.

[SAY] Software pitfalls. The input contract is the big one: raw versus normalized, BGR versus RGB, HWC versus CHW, wrong shape or dtype. Check the INPUT line, apply the documented normalization, and compare with the host. The stock boot demo during a benchmark perturbs latency; disable it and reboot. Credentials: the board README says root and cvitek, the wiki RNDIS example says root and root; check the image notes. V4L2 and OpenCV capture are standard on Linux but unverified on the stock LicheeRV Nano image; check the device node, format, and sensor scripts. And a provenance rule: never label host-simulator or illustrative-log numbers as board measurements. The assignment rubric checks this. If you did not measure it on the board, say so and say what you measured instead.

[DO] Emphasise the provenance sentence.

[TRANSITION] Time for the lab.

---

**[1:13:00–1:29:00] Slide 24 — Guided lab: build a simulated camera→NPU pipeline**

[ON SCREEN] Host steps 1–3; board steps 4–7.

[SAY] Everyone starts on the host. Run Demo 1 top to bottom and record parity, accuracy, the six preprocessing variants, and the stage timings. Run Demo 2 and record the statistics, the 30 and 60 fps budget checks, the block drift, and the temperature change. State clearly that these are host simulator and illustrative-log results. If you have a board, capture one frame with the vendor path or a verified V4L2 path, save it as 28 by 28 grayscale, preprocess it to a 3,136-byte binary, and run the runner. Compare the PRED line with the host, then time capture, preprocessing, inference, and postprocessing separately. If time allows, start a 30-minute soak with the stock demo disabled. Circulate: check the binary size is 3,136 bytes, the INPUT line matches, and nobody is calling host timings board latency. If the camera path fails, log the exact symptom and your next check.

[DO] Start the lab timer. Walk between pairs. Check artifacts.

[PAUSE — lab activity, 14 minutes]

[TRANSITION] Let us debrief with failure logs.

---

**[1:29:00–1:35:00] Slide 25 — Lab debrief and failure log**

[ON SCREEN] Failure-log fields table and debrief questions.

[SAY] A failure log is a table: stage, symptom, hypothesis, check, result, fix or next step, and evidence. For example: stage runtime; symptom Forward fails; hypothesis the stock demo holds the TPU; check is rc dot local and running processes; result is the demo was running; fix is clear rc dot local, reboot, rerun; evidence is the new PRED line. Give me three or four entries from the room. Common ones: a binary that is not 3,136 bytes, a wrong INPUT format, a camera ribbon, a running stock demo, login credentials, or host and board results mixed up. Then answer the four debrief questions: where did time go, does it fit the frame period, did predictions match the host, and did it drift over time? “We did not measure it” is an honest answer; make it a next step, not a conclusion.

[DO] Collect entries; write two on the board; discuss.

[TRANSITION] Where does this lead next week?

---

**[1:35:00–1:40:00] Slide 26 — Bridge to Weeks 11 and 12**

[ON SCREEN] Week 11 YOLO workflow; Week 12 capstone; same disciplines.

[SAY] Week 11 replaces TinyCNN with a custom detector. You will collect and label images with Label Studio, fine-tune a small Ultralytics YOLO model, export ONNX, compile with TPU-MLIR, and deploy on the LicheeRV Nano. The same disciplines carry over: a representative calibration set, input-contract parity, postprocessing with NMS and thresholds, and honest latency reporting. Week 12 is the capstone: integrate camera, NPU, and output; benchmark, document, rehearse, and demo. The camera path, the cviruntime runner, the log format, and the pipeline budget from today are your foundation for both. Keep your board notes and failure log; they save time next week.

[DO] Point to the Week 11/12 rows in the course map if shown.

[TRANSITION] Wrap up.

---

**[1:40:00–1:45:00] Slide 27 — Wrap-up, homework, and preview**

[ON SCREEN] Summary, homework, preview.

[SAY] Today we covered capture paths and formats, preprocessing parity, postprocessing and outputs, the latency budget, per-stage profiling, soak and thermal evidence, and pitfalls. Homework: finish the host lab outputs and write a 150 to 250 word note comparing host stage timings with the illustrative board log. Label what is measured and what is simulated. If you have a board, complete a 30-minute soak and bring the log. Read the assignment brief and rubric; choose the board track or the instructor-approved host-simulator plus board-plan track. Next week we start Week 11 with a custom dataset and YOLO. Remember the takeaway: a model is deployed only when the board reproduces host predictions under a documented contract, with measured latency, memory, and thermal behaviour. Thank you.

[DO] Restate takeaway. Take questions. End recording.

[PAUSE 5 seconds]
