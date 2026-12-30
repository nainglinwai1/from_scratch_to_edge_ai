# Week 10 Instructor Guide — Running Inference on the LicheeRV Nano

**Course:** From Scratch to Edge AI
**Week:** 10 of 12
**Format:** 2 sessions × 105 minutes (fits 90–120 min slots)
**Audience:** Students who completed Weeks 1–9 (Python, data analysis, classical ML,
neural networks, PyTorch, CNNs, edge AI foundations, ONNX/ORT, TPU-MLIR)
**Hardware needed this week:** LicheeRV Nano + camera for the full lab; no board is
attached in the course build environment. Session 1 can run with a host fallback;
Session 2's host lab runs on any laptop.
**Primary demo files:** `demos/week10_demo_1_camera_to_npu_pipeline.ipynb`,
`demos/week10_demo_2_benchmark_log_analysis.ipynb`, `demos/board/`
**Reference results:** `demos/artifacts/demo1_results.json`,
`demos/artifacts/demo2_results.json`

---

## 1. At a glance

| Item | Detail |
|---|---|
| Central task | Bring up the LicheeRV Nano, run the Week 9 TinyCNN INT8 `.cvimodel`, verify predictions, and measure the camera→NPU pipeline |
| Target hardware | LicheeRV Nano (SG2002): 1 TOPS INT8 NPU (+BF16), 256 MiB DDR3, 4-lane MIPI CSI 22-pin, 2-lane MIPI DSI 31-pin, USB-C; beta PCB 70405 = 0.5 TOPS |
| Model | `tinycnn_cv181x_int8.cvimodel`, 111,984 bytes; FP32 ONNX 425,503 bytes; BF16 217,624 bytes |
| Input contract | FP32 `(1,1,28,28)`, `(p/255 − 0.1307)/0.3081`; TPU-MLIR mean 33.3285, scale 0.012728233 |
| Output contract | ONNX `logits` `(1,10)`; cvimodel runtime `logits_Gemm_f32` FP32 `[1,10,1,1]` (count 10, 40 B); argmax/top-k in postprocessing |
| Week 9 reference (simulator, not board) | 97.75% INT8 vs 97.80% FP32 (2,000 MNIST images); first 200: 99.5% normalized vs 94.5% raw |
| Host Demo 1 (executed) | 200 frames, 199/200 = 99.50%; parity max abs diff 0.0; variants 98.00/96.00/74.00/10.50/40.50%; total ≈ 0.095 ms P50 host (NOT board) |
| Demo 2 (illustrative log, NOT board) | mean 2.801 ms, P50 2.782, P95 2.963, P99 3.435, FPS 357.0; block drift +4.51%; 41.6→57.4 °C |
| Cited reCamera example (different board) | FastDepth INT8 18.38 ms mean / 18.46 ms P95 / 54.4 fps; serial 53.90 ms / 18.5 fps; 30-min soak stable |
| Key tools | `cviruntime` C API, TPU-MLIR `.cvimodel`, OpenCV, ONNX Runtime (host demo), board log parser |
| Assessment | 3 exercises; 30-point quiz; 20-point assignment (two tracks, Track B capped at 13) |
| Bridge | Week 11 custom dataset + YOLO on the LicheeRV Nano; Week 12 capstone |

### The one-sentence takeaway

> A model only counts as deployed when the board reproduces the host's predictions under
> a documented input contract, and you can show the latency distribution, memory, and
> thermal behaviour of that exact setup.

Repeat it at the start and end of both sessions. Every checkpoint and lab step should
connect back to evidence rather than assertion.

---

## 2. Learning objectives and evidence

| # | Objective | Taught in | Practised in | Assessed in | Instructor checks for |
|---|---|---|---|---|---|
| LO1 | Identify LicheeRV Nano hardware, variants, and revision limits, and bring the board up | Lesson 1 §2–3; Slides 4–12 | Exercise 3 Part A; board lab | Quiz A1–A3, B1; Assignment Step 1 | Records 70405 as 0.5 TOPS beta; UART0 115200; safe bring-up order |
| LO2 | Explain the `cviruntime` lifecycle and run a C runner | Lesson 1 §5–6; Slides 15–17, 20–21 | Board lab; runner inspection | Quiz A4, B2; Assignment Step 2/3 | Register → GetInputOutputTensors → fill → Forward → Cleanup; memory lifecycle |
| LO3 | Verify the TinyCNN input contract and preprocessing parity | Lesson 1 §5.3, Lesson 2 §4; Slides 18, 9–11 (S2) | Demo 1; Exercise 1 | Quiz A6–A7, B3; Assignment Step 3 | Correct mean/std, shape, dtype; parity check; raw vs normalized |
| LO4 | Measure latency with warm-up, repeated runs, mean/P50/P95/P99 | Lesson 1 §7.1, Lesson 2 §6; Slides 23, 14–17 (S2) | Demo 2; Exercise 2 | Quiz A8, B4, C1–C2; Assignment Step 4/6 | 20 warm-up, ≥300 runs, batch 1, timed region, tail metrics |
| LO5 | Record memory and thermal/soak observations | Lesson 1 §7.2–7.3, Lesson 2 §7; Slides 24, 19–20 (S2) | Demo 2; Exercise 2 Part C | Quiz A9; Assignment Step 5 | RSS, temperature path, 3-block drift, under-voltage awareness |
| LO6 | Describe camera capture options, pixel formats, colour order | Lesson 2 §2–3; Slides 5–8 (S2) | Demo 1 (BGR→gray/format handling); lab board-integration plan; Exercise 3 camera setup step | Quiz A10; Assignment README | BGR/RGB, NV12/NV21, MMF vs unverified V4L2 |
| LO7 | Diagnose common bring-up and runtime failures | Lesson 1 §9, Lesson 2 §8; Slides 21–23 (S2), 26 (S1) | Exercise 3 Parts B–E | Quiz A5, B5; Assignment failure log | Symptom → stage → check → fix; stock stack/ION, power, permissions |
| LO8 | Produce an on-device inference and benchmark report | Lessons; Demo 1/2; Assignment | Assignment | Assignment rubric; Quiz A7/B3 support | 400–600 word report, Tools used, provenance labels |

A student who only runs the demo has not met LO1/LO2/LO5/LO6/LO7. Ask them to explain
what runs on the board, what is simulated, and what they would check on hardware.

---

## 3. Session 1 plan (105 minutes) — Board bring-up and first NPU inference

| Time | Slides | Section | Content | Instructor action |
|---|---|---|---|---|
| 0:00–0:05 | 1–3 | Welcome & roadmap | Week 8→9→10→11/12; objectives; agenda | State takeaway; clarify board-only vs host fallback |
| 0:05–0:15:30 | 4–8 | LicheeRV Nano hardware | Specs, SG2002 diagram, variants, camera, revision 70405, Checkpoint 1 | Show labelled board b-roll if available; ask revision question |
| 0:15:30–0:25:30 | 9–12 | OS image to network | Image families, flashing, serial, network paths | Emphasise image/board specifics; demonstrate the 3 paths |
| 0:25:30–0:31 | 13–14 | Stock demo & transfer | Stock boot demo, smoke tests, 111,984 B model, 3,136 B inputs | Emphasise disabling `/etc/rc.local`; check byte sizes live |
| 0:31–0:45 | 15–18 | Runtime, API, tensors, preprocessing | Shared pipeline, lifecycle, metadata, mean/scale arithmetic | Work arithmetic on board; pause for pixel-33 question |
| 0:45–0:55 | 19 | **Break** | — | Stop recording; 10 minutes |
| 0:55–1:03:30 | 20–22 | Runner, first run, verification | Cross-compile, success log format, host comparison | Label board-only status; show subset command |
| 1:03:30–1:11:30 | 23–24 | Latency, memory, thermal | Protocol, percentiles, model bytes vs RSS, soak, power | Work 12.4 ms example; distinguish protocol from board result |
| 1:11:30–1:26 | 25 | Guided practice | Eight-step first-run lab; host fallback with Demo 2 | Circulate; check `INPUT` line, 3,136 B, correct/total |
| 1:26–1:35 | 26 | Pitfalls & misconceptions | Stock demo, contract, credentials, power, beta | Collect lab failures; map to checklist |
| 1:35–1:45 | 27 | Wrap-up & homework | Summary, Demo 2 homework, Session 2 preview | Restate takeaway |

### Session 1 teaching notes

- **Start with the revision.** Ask every student to read their PCB revision (or the
  planned revision) before anything else. A 70405 board is a 0.5 TOPS beta unit; a
  benchmark from it is not comparable to a 1 TOPS board. This single fact prevents many
  misleading reports.
- **Do not rush the mean/scale arithmetic.** Write `0.1307 × 255 = 33.3285` and
  `1 / (0.3081 × 255) = 0.012728233` on the board. Then ask for pixel 0 and 255:
  `−0.42421` and `2.82149`. Students who can derive this can debug any preprocessing
  mismatch.
- **Peak TOPS is not latency.** The 1 TOPS rating is a ceiling. Latency depends on the
  model, operator lowering, memory, host overhead, and revision. Do not let “1 TOPS”
  stand in for a prediction.
- **Board-only honesty.** No board was attached in the build environment. If you have a
  classroom board, show real output and label it; if not, use `sample_board_log.txt` as a
  format example and say so. Never let students photograph illustrative values as their
  own measurements.
- **Credentials and paths vary by image.** The SDK board README says root/cvitek; the
  wiki RNDIS example says root/root. UART0 is 115200; the wiki CDC ACM snippet shows
  9600. Camera binaries may be under `/bin`, `/opt`, or `/mnt/system/usr/bin`. Teach
  students to verify, not to memorise one image's details.
- **The stock boot demo is the silent benchmark killer.** In the 20240124 image its `rc.local` starts
  `stress-test-all.sh`, which runs network/audio/TPU stress and the camera demo [22]. Clearing
  it is the first step of any measurement. Show the file and the reboot, not just the
  command.
- **Host fallback.** If no board is available, the lab still has value: students run
  Demo 1 for the preprocessing contract (199/200 = 99.50%) and Demo 2 for log metrics,
  then write a board plan with exact commands and evidence. This supports the Track B
  assignment (capped at 13/20).

### Session 1 checkpoints (answers in Lesson 1)

- Checkpoint 1: 70405 is 0.5 TOPS beta; not a valid 1 TOPS measurement.
- Checkpoint 2: pixel 33 ≈ −0.0042, pixel 34 ≈ +0.0085; zero is at 33.33, not 33.
- Checkpoint 3: `GetInputOutputTensors` allocates I/O buffers and must precede Forward;
  `CleanupModel` frees model/ION resources.
- Checkpoint 4: mean 11.2 ms → 89.3 fps; P50 10.9 → 91.7 fps; 60 fps period 16.67 ms;
  fits with 5.47 ms left; P99 14.1 fits but leaves little margin.

---

## 4. Session 2 plan (105 minutes) — Camera → NPU pipeline and profiling

| Time | Slides | Section | Content | Instructor action |
|---|---|---|---|---|
| 0:00–0:05 | 1–3 | Welcome & roadmap | Five-stage pipeline; objectives; agenda | State takeaway; label host vs board |
| 0:05–0:14 | 4–6 | Camera & capture paths | Pipeline diagram; CSI/DSI; MMF, sensor_test, V4L2/OpenCV unverified | Stress V4L2 unverified on stock image; no fake b-roll |
| 0:14–0:20 | 7–8 | Pixel formats & Checkpoint 1 | BGR/RGB/YUV/gray; NV12 640×480 → RGB 224×224 | Pause 90 s; reveal conversion checklist |
| 0:20–0:28:30 | 9–11 | Preprocessing parity | Contract, geometry traps, Demo 1 failure table | Read table; ask why flip hurts; note 200-frame granularity |
| 0:28:30–0:35 | 12–13 | Postprocessing & outputs | Argmax/top-k/softmax/NMS; file/stream/display/GPIO | Tie output cost to budget; mention pin mux |
| 0:35–0:47 | 14–17 | Budget, overlap, profiling, Checkpoint 2 | 19.5 ms pipeline, 30/60 fps, timers, Checkpoint 2 | Work 19.5 ms and 105.3 fps; pause for checkpoint |
| 0:47–0:57 | 18 | **Break** | — | Stop recording; 10 minutes |
| 0:57–1:03 | 19–20 | Soak & thermal | 30-min soak, blocks, temperature; illustrative log; Seeed contrast | Label sample log illustrative; show drift arithmetic |
| 1:03–1:13 | 21–23 | Board pitfalls I–III | Resources, permissions, camera, power, software, provenance | Invite lab failures; distinguish board/image-specific fixes |
| 1:13–1:29 | 24 | Guided lab | Demo 1 + Demo 2; board capture adaptation | Circulate; check labels and 3,136 B inputs |
| 1:29–1:40 | 25–26 | Debrief & bridge | Failure-log table; Weeks 11–12 | Collect 3–4 entries; answer debrief questions |
| 1:40–1:45 | 27 | Wrap-up & homework | Summary, homework, assignment tracks | Assign report note; restate takeaway |

### Session 2 teaching notes

- **The demo is a simulator.** Demo 1 uses ONNX Runtime and a synthetic 160×120 BGR
  frame; its total stage time (~0.095 ms P50; mean rises with scheduler spikes on the build laptop) is not board latency. Demo 2
  analyzes a synthetic log. Say “host simulator” and “illustrative” explicitly every time
  a number appears. Seeed's reCamera numbers are real but for a different board.
- **V4L2 needs a careful sentence.** Linux V4L2 and OpenCV `VideoCapture` are standard
  and documented in general references, but the verified Sipeed pages document the MMF
  path (`sample_vio`, `sensor_test`). Do not tell students that `cv2.VideoCapture(0)`
  works on the stock LicheeRV Nano image; ask them to verify device nodes and formats.
- **Parity table is the lab's core.** Demo 1 gives a concrete, reproducible failure table:
  99.50 / 98.00 / 96.00 / 74.00 / 10.50 / 40.50%. Geometry errors are dramatic; statistics
  errors are subtler on FP32 and larger on INT8 (Week 9: 99.5% vs 94.5%). Have students
  explain which is which before moving to postprocessing.
- **Budget arithmetic must be worked.** 9.5 + 5.0 + 2.8 + 0.9 + 1.3 = 19.5 ms; 30 fps
  period 33.33 ms; 58.5% used; 13.83 ms headroom; 51.3 fps serial max; 60 fps overrun
  2.83 ms. Also show overlap: ideal 105.3 fps limited by capture, latency still 19.5 ms.
- **Profiling traps.** Do not time logging; warm up; report P95. On the board, time the
  copy into `inputs[0]` separately from `Forward`. If `--fuse_preprocess` is used, the
  stage boundary changes.
- **Soak is where thermal and power appear.** A 300-run burst is seconds; a 30-minute run
  at 54.4 fps is 97,920 inferences. Report drift and temperature together; under-voltage
  reboots look like crashes.
- **Pitfalls are checklists, not folklore.** Every pitfall maps to a stage, a symptom,
  and an observable check (Exercise 3 provides the structured version). The reCamera
  supervisor command is an example for a different image; on LicheeRV Nano, clear
  `/etc/rc.local` and reboot.

### Session 2 checkpoints (answers in Lesson 2)

- Lesson Checkpoint 1 (also Slide 8): NV12 → RGB (matrix and U/V order; colour chart),
  resize/letterbox to 224×224, float32 `/255`, NCHW; skipping colour swaps channels silently.
- Lesson Checkpoint 2 (no slide): full-frame resize vs training crop is a geometry error;
  fix the crop/letterbox to match training.
- Lesson Checkpoint 3 (also Slide 17, labelled Checkpoint 2): 25 fps period 40.0 ms;
  total 20.0 ms; 50% utilisation; ideal overlapped 83.3 fps; latency remains 20.0 ms.
- Lesson Checkpoint 4 (no slide): +13.2% drift, +23 °C, RSS +72 kB; report all, check
  demo/power/cooling, rerun cooled.

---

## 5. Worked examples (canonical numbers)

### 5.1 Preprocessing arithmetic

```text
mean  = 0.1307 × 255 = 33.3285
scale = 1 / (0.3081 × 255) = 1 / 78.5655 = 0.012728233
p = 0   -> (0 - 33.3285) × 0.012728233 = -0.42421
p = 255 -> (255 - 33.3285) × 0.012728233 = 2.82149
input bytes = 784 × 4 = 3,136; output bytes = 10 × 4 = 40
```

### 5.2 Accuracy references

| Quantity | Value | Source |
|---|---|---|
| PyTorch FP32, 2,000 MNIST test images | 97.80% (1,956/2,000) | Week 9 verified package |
| TPU-MLIR INT8 simulator, same 2,000 | 97.75% (1,955/2,000) | Week 9 verified package |
| Delta | −0.05 pp (1 image) | Arithmetic |
| First 200, normalized | 99.5% (199/200) | Week 9 simulator; Demo 1 host also 199/200 |
| First 200, raw 0–255 | 94.5% (189/200) | Week 9 simulator |
| Demo 1 host contract | 99.50% | `demo1_results.json` |
| Raw / `/255` only / 0.5,0.5 / transpose / flip | 98.00 / 96.00 / 74.00 / 10.50 / 40.50% | `demo1_results.json` |

### 5.3 Latency and budget

- Seeed reCamera (different board), 20 warm-up + 300 runs: FastDepth INT8 mean 18.38 ms →
  `1000 / 18.38 = 54.4` fps; P95 18.46 ms; BF16 19.55 → 51.2; YOLO11n 35.51 → 28.2;
  serial 53.90 → 18.5. Serial sum check: `18.38 + 35.51 = 53.89` ms.
- Illustrative pipeline: `9.5 + 5.0 + 2.8 + 0.9 + 1.3 = 19.5` ms. 30 fps period
  = 33.33 ms; utilisation 58.5%; headroom 13.83 ms; max serial 51.3 fps; 60 fps period
  16.67 ms → overrun 2.83 ms; ideal overlap limited by capture 9.5 ms → 105.3 fps,
  latency still 19.5 ms.
- Illustrative sample log (not board): mean 2.801 ms, P50 2.782, P95 2.963, P99 3.435;
  FPS(mean) 357.0; 30 fps utilisation 8.4%; blocks 2.748/2.784/2.872 ms (+4.51%);
  temperature 41.6 → 57.4 °C (+15.8 °C); RSS +60 kB.
- Quiz calculations: see `quiz/answer-key.md` (C1 total 30.0 ms, 90.0%, 3.33 ms headroom,
  33.3 fps; doubled inference 39.8 ms, over 6.47 ms, 25.1 fps. C2 FPS 344.8/357.1; 8.7%/
  10.8%; end-to-end 9.90 ms → 101.0 fps, 29.7%).

---

## 6. Demo and lab instructions

### Demo 1 — `week10_demo_1_camera_to_npu_pipeline.ipynb` (host, ~10–20 s)

Run from `demos/` or the module root. Participants: Session 2 lab; can be previewed in
Session 1 host fallback. Steps: load 200 frames; synthesize 160×120 BGR frames; parity
check (0.0); ORT accuracy (199/200); six preprocessing variants; JSONL output log; host
stage timing (≈ 0.095 ms P50, labelled host; means rise with scheduling spikes). Expected outputs saved in
`artifacts/demo1_*`. Key teaching point: every timing is host simulator, not board.

### Demo 2 — `week10_demo_2_benchmark_log_analysis.ipynb` (host, ~5 s)

Run from `demos/`. Participants: Session 1 lab (host fallback) and Session 2 lab.
Parses `board/sample_board_log.txt` (illustrative); checks 20/300 protocol; computes
mean/P50/P95/P99/FPS; 30/60 fps budgets; plots histogram and thermal trace; block drift
and flag; illustrative 10-sample predictions; reproduces cited Seeed table; illustrative
5-stage budget. Expected outputs in `artifacts/demo2_*`.

### Session 1 lab (Slide 25) — first-run lab (15 min)

- Board pairs: eight-step checklist in `demos/board/README.md`, §1. Check revision,
  demo disabled, smoke test, transfer, one frame, subset, benchmark, log.
- Host pairs: Demo 2 on the illustrative log; write a board plan with exact commands and
  expected evidence.
- Instructor circulating checks: `INPUT` line (FP32, 784, `[1,1,28,28]`); 3,136-byte bins;
  `PRED` top-1; `correct/total`; 300 timed lines; no host/simulated values claimed as
  board data.
- Board runner build is not verified here; if students cannot compile, have them read
  `demos/board/README.md` §2 and document the SDK/library check they would run.

### Session 2 lab (Slide 24) — camera→NPU pipeline (16 min)

- Everyone: Demo 1 + Demo 2, record parity, accuracy, variants, stats, budgets, drift.
- Board pairs: capture one frame (vendor MMF path or verified V4L2), save 28×28 gray,
  convert with `make_inputs.py` to a 3,136-byte bin, run the runner, compare `PRED` with
  host, time stages. Optional soak if hardware available.
- Without board: board integration plan (capture API, format, preprocessing function,
  output action) + host failure log.
- Debrief (Slides 25–26): collect 3–4 failure-log entries; answer the four questions
  (where time went, fit frame period, predictions match, drift).

### Exercises and solutions

- Exercise 1 (preprocessing parity): reference 99.50% correct; 98.00 raw; 96.00 `/255`;
  74.00 wrong stats; 10.50 transpose; 40.50 flip. One misclassified: index 18, label 3,
  pred 8.
- Exercise 2 (latency budget): same illustrative-log stats as Demo 2; 25 fps pipeline
  total 19.50 ms, 48.8% of 40 ms, headroom 20.50 ms, max 51.3 fps; 60 fps misses by
  2.83 ms; doubled inference 22.30 ms still fits 25 fps.
- Exercise 3 (bring-up/troubleshooting): 13-step order (A,B,C,D,E,F,G,I,J,H,K,M,L) passes
  14 precedence checks; 12 symptom mappings; `triage()`; 12-item checklist; escalation
  note. See `exercises/README.md`.

---

## 7. Troubleshooting (instructor)

| Symptom | Likely cause | Resolution |
|---|---|---|
| Board not enumerated (no serial/RNDIS) | charge-only cable, port not data-capable, bad image | Try a data cable/port; check power LED; re-flash from a verified release |
| Serial silent or garbled | UART wiring, baud 115200 vs 9600, GND missing | Check GND/A16 TX/A17 RX; try both baud rates; use USB-C SBU adapter |
| SSH fails | wrong RNDIS IP/mDNS, credentials, network path | Inspect host interface/routes; `avahi-browse`; check image notes (root/cvitek vs root/root) |
| Camera black | ribbon, sensor config, beta flag | Power off, reseat; 70405 `/boot/alpha` + `sensor_cfg.ini.alpha` |
| `CVI_NN_RegisterModel` fails | path/case/permissions, truncated model | `ls -l` 111,984 bytes; run from model directory; re-copy |
| `Forward` fails / `device_init` | stock demo or other process holds TPU/ION | Clear `/etc/rc.local`, reboot; on reCamera stop supervisor; run as root |
| Model runs, accuracy poor | input contract, colour/layout, wrong file | Check `INPUT` (FP32/784/`[1,1,28,28]`), normalize, parity golden frame |
| Latency high/noisy | stock demo, power, thermal, background WiFi | Disable demo; stable supply; cool; re-benchmark; check log |
| Board reboots under load | under-voltage / weak cable | Stable 5 V supply, short good cable, disconnect peripherals |
| Loader error `libcviruntime...` | wrong SDK libs / dynamic path | Link SDK-matched or static libs (Seeed pattern) |
| No `THERMAL` line | thermal zone path differs/unreadable | Find zone in `/sys/class/thermal/`, pass `--temp-path` |
| Notebook can't find `week10_support.py` | wrong working directory | Run from `demos/` or module root; setup cells search parents |

---

## 8. Assessment summary

| Component | Points | What |
|---|---:|---|
| Exercises 1–3 | Formative | Preprocessing parity; latency/budget; bring-up and troubleshooting triage; solutions provided |
| Quiz | 30 | 10 MCQ (10), 5 short answer (10), 2 applied/calculation (10); 30 min, individual, closed-book; key + LO map in `quiz/answer-key.md` |
| Assignment — On-device inference and benchmark report | 20 | Track A (board) full 20; Track B (instructor-approved host simulator + board plan) capped at 13. Folder: logs, summaries, stage timings, failure log, 400–600-word report with Tools used; rubric in `assignment/rubric.md` |

Assignment rubric criteria (Track A max / Track B max): evidence package & provenance
(3/3), prediction verification (4/2), benchmark protocol & metrics (4/2), pipeline stages
& budget (3/2), memory/thermal/soak (3/1), report/failure log/Tools used (3/3); total
20/13. Brief the assignment at the end of Session 2 (or during Session 1 wrap-up if
time allows); remind students that fabricating board results or presenting the
illustrative log as their own is an integrity violation.

---

## 9. Bridge to Week 11 and beyond

Week 11 replaces TinyCNN with a custom detector: data collection, Label Studio
annotation, fine-tuning a small Ultralytics YOLO model, ONNX export, TPU-MLIR
compilation, and deployment on the LicheeRV Nano. The Week 10 skills that carry forward
are:

- the `cviruntime` runner pattern (register once, forward many, clean up);
- the input-contract and parity discipline (golden frame, tensor diff, logits/top-1);
- benchmark protocol and log format (warm-up, ≥ 300 runs, mean/P50/P95/P99, conditions);
- pipeline budget and stage profiling (capture/preprocess/inference/postprocess/output);
- soak, thermal, power, and failure-log practice;
- honest provenance and Tools used disclosure.

Week 12 is the capstone: integrate camera + NPU + output, benchmark, document, rehearse,
and demo. The Week 10 board runner, stage timing, and failure log are the foundation.

---

## 10. Source list (full annotations in `references.md`)

1. Sipeed wiki — LicheeRV Nano Introduction [1]
2. Sipeed wiki — Unboxing [2]
3. Sipeed wiki — Images [3]
4. Sipeed wiki — Flashing [4]
5. Sipeed wiki — Peripheral [5]
6. Sipeed wiki — System Development (stub on access) [6]
7. Sipeed wiki — MMF Development Guide [7]
8. Sipeed GitHub — LicheeRV-Nano-Build [8]
9. Sophgo GitHub — cviruntime (`cviruntime.h`) [9]
10. Sophgo GitHub — SG2002 TRM v1.02 [10]
11. Sophgo GitHub — TPU-MLIR CV18xx guide [11]
12. Sophgo GitHub — TPU-MLIR ONNX chapter [12]
13. Seeed Wiki — reCamera FastDepth INT8 (different board) [13]
14. Seeed GitHub — sscma-example-sg200x [14]
15. Linux V4L2 docs [15]
16. OpenCV `imgcodecs` source [16]
17. Week 9 companion module (TinyCNN cvimodel/verified numbers) [17]
18. MLPerf Inference Benchmark paper [18]
19. MLCommons MLPerf Inference page [19]
20. Sipeed datasheet share [20]
21. Sophgo GitHub — cviruntime classifier sample [21]
22. Sipeed GitHub — LicheeRV-Nano-Build releases (20240124 stock image inspection) [22]
23. Sophgo GitHub — TPU-MLIR repository [23]

All URLs checked on 2026-12-30. Board-only files were not executed in this build
environment; see `demos/board/README.md`.
