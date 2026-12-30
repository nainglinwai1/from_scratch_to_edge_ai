# Week 12 · Session 1 — Capstone studio: integrate, measure, document

| Field | Value |
|---|---|
| **Module** | Week 12 — Final Project & Showcase (From Scratch to Edge AI) |
| **Session** | 1 of 2 |
| **Duration** | 105 minutes (fits a 90–120 minute slot) |
| **Audience** | University students and hobbyists who completed Weeks 1–11 |
| **Prerequisites** | Weeks 7–11: edge constraints, ONNX export and quantization, TPU-MLIR compilation, LicheeRV Nano inference; a capstone project; a laptop with `numpy`, `matplotlib`, `onnxruntime`, and `opencv` |
| **Materials** | Session 1 slides; `demos/week12_demo_1_integration_checklist_and_simulator.ipynb`; `demos/week12_demo_2_benchmark_report_generator.ipynb`; `capstone/` templates; the student's project files |
| **Learning objectives addressed** | LO1 (scope and plan), LO2 (integration contract), LO3 (benchmark evidence), LO4 (documentation), LO5 (rehearsal and fallback), LO6 (limitations, risks, responsible use; triage practised as an activity); LO7–LO8 previewed |

> **Week 12 takeaway:** A capstone is not a model that works once; it is a pipeline you can explain, measure, document, and repeat.

## Session plan

| Time | Section | Content |
|---|---|---|
| 0:00–0:08 | 1. Welcome and the capstone map | The one-page contract, milestones, and weights. |
| 0:08–0:45 | 2. Integration and evidence | Requirements, SG2002 budget, data/calibration, compilation recap, integration contract, parity, evidence levels, benchmark protocol, worked example. |
| 0:45–0:55 | Break | — |
| 0:55–1:28 | 3. Documentation and rehearsal | Seven-artifact package, cards, calibration record, conversion log, benchmark report, demo and fallback, team management, clinic triage. |
| 1:28–1:36 | 4. Studio sweep | Eight minutes of student work against the checklist; exit ticket. |
| 1:36–1:45 | 5. Wrap-up, submission, and preview | What to submit before Session 2; showcase run of show. |

## 1. Welcome and the capstone map

Weeks 7–11 built the pieces: edge constraints and a benchmark plan (Week 7); ONNX export, INT8 quantization, and a latency protocol (Week 8); TPU-MLIR compilation of the CV18xx path (`--processor cv181x`) into a `.cvimodel` (Week 9); `cviruntime` and a camera pipeline on the LicheeRV Nano (Week 10); and a Label Studio → Ultralytics YOLO → ONNX workflow (Week 11). This week asks a different question: **does the whole application work, and can you prove it?**

The capstone goal is a small edge vision application:

```text
camera frame -> preprocessing -> INT8 .cvimodel on the SG2002 NPU
  -> postprocessing -> meaningful output (label, overlay, alert, or actuation)
```

The target is the LicheeRV Nano. Its SG2002 system-on-chip (SoC) has a 1 TOPS (trillion operations per second) INT8 neural processing unit (NPU) that also supports BF16, 256 MiB of DDR3 system-in-package memory shared with Linux (the vendor spec writes "256 MB"), a pin-selectable 1 GHz big core (RISC-V C906 or Arm Cortex-A53), and a 700 MHz C906 coprocessor. Sipeed documents beta PCB revision **70405** as limited to **0.5 TOPS**; record your board revision and core selection, because a result at 0.5 TOPS is a different condition.

The capstone carries **50 points**:

| Milestone | Due | Points |
|---|---|---:|
| Proposal and checkpoints | End of Week 10 | 10 |
| Working artifact + on-device benchmark | Week 12 Session 1 | 20 |
| Technical report | Week 12 Session 1 | 10 |
| Demo and presentation | Week 12 Session 2 | 10 |

Ten plus twenty plus ten plus ten is fifty. You are not graded on matching an instructor's accuracy number; you are graded on complete, honest, reproducible, well-presented evidence.

### 1.1 Scope before code

A **scope canvas** has seven fields: problem, user, input, output or action, measurable success, constraints, and non-goals. "Detects defects" cannot be tested; rewrite it as a number with a condition: "at least 90% accuracy on the held-out test set, and median end-to-end latency at most 33.3 ms on the board at batch 1." A requirement names the metric, split, condition, and evidence level. Keep one project, one claim, and one baseline: the unoptimized FP32 model measured on the same held-out split.

## 2. Design under the SG2002 budget

The 256 MiB of memory is shared by Linux, the runtime, weights, activation buffers, camera buffers, and your application. Weights are a fixed cost; activations grow with input resolution and batch size.

**Worked example — frame memory.** A 224×224 RGB image has

```text
224 × 224 × 3 = 150,528 values
uint8  : 150,528 × 1 B = 150,528 B  = 0.150528 MB ≈ 0.15 MB
float32: 150,528 × 4 B = 602,112 B  = 0.602112 MB ≈ 0.60 MB
```

That is one frame before any layer runs. A 96×96 RGB uint8 frame is 27,648 B; as float32 it is 110,592 B. Lower resolution reduces activation memory and convolution arithmetic — roughly quadratically in pixel count — but can erase the fine detail your task needs.

**Worked example — frame budget.** At 30 frames per second (FPS), one frame lasts

```text
1000 ms / 30 = 33.333... ms
```

A plausible split is 2 ms capture, 3 ms preprocessing, 25 ms inference, and 3 ms postprocessing plus output: 2 + 3 + 25 + 3 = 33 ms, leaving 0.3 ms. A measured P99 end-to-end latency above 33.3 ms misses the budget even if the mean is inside it.

Write the reason for three choices in a design log: input resolution, model size and class count, and output cadence. "The course used 28×28" is not a reason; "objects are at least 20 pixels wide at 96×96 and median latency at 224×224 exceeded the budget" is.

## 3. Data, model, and calibration

A **dataset card** records motivation, composition, collection, preprocessing, uses, distribution, and maintenance; for this course add source, license, consent, privacy, class balance, split rule, and known biases. A **model card** records details, intended use, factors, metrics, evaluation and training data, ethical considerations, and caveats; add the input/output contract, parameter count, hash, artifact size, and preprocessing. Templates for both are in the capstone package.

Calibration fixes activation ranges for TPU-MLIR, so it needs its own record:

- Draw calibration images from the **training split**, never the test split.
- Match deployment: same camera, lens, lighting, and preprocessing.
- Cover all classes, roughly 100–1,000 images. The verified Week 9 run used **120** raw 28×28 grayscale PNGs with `--input_num 100`.
- Store raw images as files in a folder (TPU-MLIR reads an image folder) and record count, split, seed or indices, class counts, and the exact command.

The Week 11 workflow supplies deployment-like frames: collect, annotate in Label Studio, fine-tune a small YOLO model, export to ONNX, and compile. Calibrate from the training portion of those frames, not from an unrelated dataset.

## 4. What you already have: the compilation recap

```text
PyTorch model.pt
  -> FP32 ONNX (opset 17, batch 1, fixed names and shapes)
  -> TPU-MLIR: ONNX -> MLIR -> symmetric INT8 calibration -> .cvimodel
  -> cviruntime on the SG2002 NPU (CVI_NN_* API)
```

The verified Week 9 reference ran on the host, not a board: `sophgo/tpuc_dev:v3.4`, TPU-MLIR v1.28.1, Week 8 `TinyCNN` ONNX (425,503 B, input `(1,1,28,28)` gray, output logits `(1,10)`), 120 calibration PNGs. Commands:

```bash
model_transform.py --model_name tinycnn --model_def tinycnn_fp32.onnx \
  --input_shapes [[1,1,28,28]] --mean 33.3285 --scale 0.012728233 \
  --pixel_format gray --test_input test_0.png --test_result tinycnn_top.npz \
  --mlir tinycnn.mlir

run_calibration.py tinycnn.mlir --dataset calib --input_num 100 -o tinycnn_cali_table

model_deploy.py --mlir tinycnn.mlir --quantize INT8 \
  --calibration_table tinycnn_cali_table --processor cv181x \
  --test_input tinycnn_in_f32.npz --test_reference tinycnn_top.npz \
  --tolerance 0.85,0.45 --model tinycnn_cv181x_int8.cvimodel
```

| Artifact | Bytes | Arithmetic |
|---|---:|---|
| `tinycnn_fp32.onnx` | 425,503 | baseline |
| `tinycnn_cv181x_int8.cvimodel` | 111,984 | 425,503 / 111,984 = 3.80× smaller; 26.3% of ONNX bytes |
| `tinycnn_cv181x_bf16.cvimodel` | 217,624 | 1.94× larger than INT8; 51.1% of ONNX bytes |

These are file sizes, not runtime memory: a `.cvimodel` also stores scales, biases, and metadata, so it is not exactly one quarter of the ONNX size.

Simulator accuracy on the first **2,000** MNIST test images:

| Model | Correct | Accuracy |
|---|---:|---:|
| PyTorch FP32 | 1,956 / 2,000 | 97.80% |
| TPU-MLIR INT8 `.cvimodel` (TPU simulator) | 1,955 / 2,000 | 97.75% |
| TPU-MLIR BF16 `.cvimodel` (TPU simulator) | 1,955 / 2,000 | 97.75% |

All three are host results. The simulator does **not** give board latency, memory, or temperature. The preprocessing contract is `(pixel − mean) × scale`, with the scale a **multiplier**:

```text
(p − 33.3285) × 0.012728233  =  (p / 255 − 0.1307) / 0.3081
p = 0:   -0.424213 = -0.424213
p = 255:  2.821487 =  2.821487
```

On the Demo 1 frame the two forms differ by at most 2.384 × 10⁻⁷. ONNX Runtime QDQ scales from Week 8 are **not** reused; TPU-MLIR derives its own symmetric INT8 calibration.

## 5. The integration contract

| Stage | Input → output | Check |
|---|---|---|
| 1. Capture | Camera → frame + timestamp | Frame decodes; expected shape and format |
| 2. Preprocess | Frame → tensor `(1, C, H, W)` float32 | Shape, dtype, finite; **numeric parity**; negative control fails |
| 3. Load model | Artifact → runtime handle and tensors | Names, shapes, formats; `.cvimodel` or ONNX labelled |
| 4. Inference | Tensor → logits or detections | Finite outputs; warm-up + timed protocol complete |
| 5. Postprocess | Raw outputs → labels, boxes, scores | Label in range; confidence valid; top-k sorted; threshold applied |
| 6. Output/action | Result → user-visible or physical action | Output emitted and logged; evidence tag present |

A stage is done when its check passes, not when the code runs without an exception. The host simulator replaces stages 3 and 4 with ONNX Runtime and an FP32 ONNX file; the other stages and checks stay the same. Demo 1 implements ten checks (C1–C10) on a synthetic frame and passes 10/10 in the reference run.

### 5.1 Preprocessing parity

Write preprocessing twice: the pipeline implementation and an independent reference (for example, float64 arithmetic). Compare tensors, not labels, with `max |pipeline − reference| ≤ 1e-5`. Demo 1 reports 2.384 × 10⁻⁷. Then run a **negative control**: feed raw 0–255 pixels; it must fail parity. On the Demo 1 frame the difference is about 236 (raw pixels reach 251 while the normalized input expects at most about 2.82). The reason for insisting on numbers: the raw-pixel input *still predicted class 7* on that easy synthetic frame, so a label-only check would have passed. In the Week 9 record, raw pixels scored 94.5% and normalized inputs 99.5% on the first 200 images — a 5.0 pp gap.

```python
import numpy as np

def parity_report(pipeline_tensor, reference_tensor, tol=1e-5):
    diff = float(np.max(np.abs(pipeline_tensor - reference_tensor)))
    return {"max_abs_diff": diff, "passed": diff <= tol}
```

If you change resize interpolation, channel order, crop, mean, or scale, rerun the parity check and the negative control.

### 5.2 Three evidence levels

| Level | Produced by | Proves | Does not prove |
|---|---|---|---|
| **Host-simulated** | Laptop, ONNX Runtime, FP32 ONNX | Stages connect; parity; protocol; shapes | NPU latency, `.cvimodel` load, board memory/thermal |
| **TPU simulator** | Host TPU-MLIR compile and simulation | Compiler path, operators, accuracy proxy | On-board latency, memory, temperature |
| **Board-verified** | LicheeRV Nano, `cviruntime`, camera | On-device accuracy, latency, memory, thermal | Anything on another board revision or image |

Report both simulator and board results when both exist: the simulator explains the model, the board proves the device. Never write "the board runs at 51 FPS" when the number came from a synthetic or laptop log.

## 6. Benchmark protocol

### 6.1 Accuracy and the delta in percentage points

Evaluate baseline and compiled model on the same held-out split with the same preprocessing. State the metric (accuracy; mAP@0.5 or mAP@0.5:0.95), split size, calibration source, runtime, and evidence level.

```text
delta_pp = accuracy_quantized - accuracy_FP32        (in %)
delta_pp = 97.75 - 97.80 = -0.05 percentage points
relative change = (-0.05 / 97.80) × 100 = -0.05%
one image on 2,000 = (1 / 2,000) × 100 = 0.05 pp
```

The difference is one prediction. Percentage points are an absolute difference between percentages; "0.05%" would be a relative change. A positive delta can occur; report it honestly if measured under the same protocol.

### 6.2 Latency, percentiles, and FPS

Protocol: warm up at least 20 runs; time at least 200 (Demo 2's log has 300); batch 1; one fixed input; same device, runtime, and thread settings. Report mean, P50, P95, P99 and name what you timed — inference only or end-to-end. NumPy's default percentile uses linear interpolation: with `n` sorted values, position = `(n − 1) × p / 100`. For `n = 300`, `p = 95`, position = 284.05, interpolated between the 285th and 286th values.

```text
FPS = 1000 / mean_latency_ms        (batch 1, one stream)
```

Demo 2's synthetic log, labelled `SYNTHETIC-ILLUSTRATIVE` and **not** board data:

| Metric | Inference latency (ms) | End-to-end latency (ms) |
|---|---:|---:|
| Mean | 19.489 | 24.818 |
| P50 | 19.279 | 24.606 |
| P95 | 19.995 | 25.877 |
| P99 | 25.081 | 30.526 |
| Min / max | 18.262 / 28.842 | 23.378 / 34.002 |
| FPS from mean | 1000 / 19.489 = 51.31 | 1000 / 24.818 = 40.29 |

At 30 FPS the budget is 33.3 ms. End-to-end mean (24.818 ms) and P99 (30.526 ms) fit, but the max (34.002 ms) exceeds it: the tail crosses the deadline. The log has 300 timed samples every 2 s across a 600 s soak, with 20 warm-up runs excluded.

### 6.3 Memory, thermal, and the soak

Report peak resident set size (RSS) in MiB with min, mean, max, and share of 256 MiB. Demo 2's synthetic log: 61.1 / 65.3 / 66.9 MiB, and

```text
66.9 / 256 × 100 = 26.1%
```

For thermal, report start, end, max, mean, and soak duration. The same log runs from 42.2 °C to 60.2 °C, max 60.6 °C, mean 56.3 °C:

```text
60.2 - 42.2 = +18.0 °C  across a 600 s (10-minute) soak
```

State whether temperature plateaued and whether throttling appeared. These values are synthetic; on hardware, measure the same fields on the board and label them board-verified.

## 7. The documentation package

A reader should be able to rerun your commands and reproduce your accuracy and file sizes without asking a question. Seven artifacts:

1. **`README.md`** — what it does, hardware, setup, exact run commands, file map.
2. **Model card** — intended use, architecture, input/output contract, metrics, limitations, version/hash.
3. **Dataset card** — source, license, consent, classes, splits, collection, labels.
4. **Calibration record** — count, split, seed/indices, preprocessing, command, date, class counts.
5. **Conversion log** — ONNX hash, TPU-MLIR commands and versions, `.cvimodel` bytes and hash, tensor info, simulator check.
6. **Benchmark report** — protocol, accuracy, latency, memory/thermal, limitations, pointer to the raw log.
7. **Tools used** — every AI assistant, library, dataset, and external code, with what each contributed. This disclosure is required. AI tools are allowed as tutors, but submitted code, measurements, and prose must be your own and you must be able to explain every part.

For the Week 9 reference, the tensor information reported an INT8 input `1×1×28×28` with qscale 0.022216 and a final FP32 output `logits_Gemm_f32` of shape `1×10`. Copy that line: on the board you must fill the input tensor according to its real format.

The benchmark report order is protocol, accuracy (delta in pp), latency and throughput (mean/P50/P95/P99), memory and thermal, limitations, next step. Generate tables from the raw log so they cannot drift; Demo 2 writes its Markdown section directly from the CSV. Limitations are graded: a small test set, one lighting condition, simulator-only accuracy, a 10-minute soak, or a beta 70405 board at 0.5 TOPS are real limitations to state.

## 8. Demo rehearsal and fallback

Session 2 uses **5 minutes demo + 3 minutes Q&A**:

| Beat | Time | Content |
|---|---:|---|
| Problem and user | 30 s | Task, constraint, success metric |
| Pipeline | 45 s | Camera → preprocess → `.cvimodel` → postprocess → output; evidence per stage |
| Live run | 120 s | One easy and one hard case; say what is real and what is simulated |
| Evidence | 60 s | Accuracy with pp delta; latency mean/P50/P95/P99; memory/thermal; evidence level |
| Limitations and next step | 45 s | What failed; next measurement; fallback readiness |

Check the arithmetic: 30 + 45 + 120 + 60 + 45 = 300 seconds = 5 minutes. Rehearse out loud with a visible timer at least twice.

The **fallback ladder** has four rungs: live board demo; recorded video of the same run; static images plus saved logs; host simulator. Rehearse every rung. Record the video 48 hours before, store all files on local disk, and run the pre-flight checklist at T−30 and T−5. If the live run stalls for more than 30 seconds, switch down the ladder without commentary.

## 9. Time, team, and triage

The critical path is dataset → calibration → compile → integrate → benchmark → document → rehearse. Work backwards from the due dates, add a 20% buffer, and freeze features 24 hours before the showcase. A 10-minute daily stand-up asks what passed, what is blocked, and who owns the next step. In teams, split data, model/compile, application/board, and documentation/demo; keep a shared evidence log and an individual contribution statement.

| Symptom | Likely cause | First checks |
|---|---|---|
| `.cvimodel` fails to load | Wrong target or runtime/SDK mismatch | `--processor cv181x`, model info tool, board runtime error, image/SDK version |
| Camera frame black, rotated, or wrong size | Sensor SKU or capture format/rotation | Test with the board's known-good camera tool; check format and rotation |
| Accuracy collapses on board | Preprocessing or calibration mismatch | Parity check; mean/scale; channel order; recalibrate with in-domain images |
| Latency far above expectation | CPU fallback or pipeline stall | TPU-MLIR operator assignment; time each stage separately |
| Demo dies on stage | Cable/power/network or an untested change | Switch to the fallback rung; never debug live |

Two timeboxing rules: if no progress in 20 minutes, switch to the host simulator and bring the problem to the clinic; log each hypothesis and change one thing at a time.

## 10. Check your understanding

**Check 1.** A pipeline's mean inference latency is 25.0 ms at batch 1. What is the FPS? Does it meet a 30 FPS target?

<details><summary>Show answer</summary>

FPS = 1000 / 25.0 = 40.0 FPS. The 30 FPS frame budget is 1000 / 30 = 33.3 ms; 25.0 ms ≤ 33.3 ms, so the mean inference latency fits. This says nothing about the tail: you still need P95/P99 and end-to-end latency.
</details>

**Check 2.** FP32 accuracy is 97.80% and INT8 accuracy is 97.75% on 2,000 images. Compute the delta in percentage points, the relative change, and the number of images the delta represents.

<details><summary>Show answer</summary>

Delta = 97.75 − 97.80 = −0.05 percentage points. Relative change = (−0.05 / 97.80) × 100 = −0.05% (about −0.051%). One image is 100 / 2,000 = 0.05 pp, so the delta is 1 image.
</details>

**Check 3.** A 160×120 RGB frame arrives as uint8. How many bytes is it? How many as float32? If the model input is 96×96 RGB float32, what must happen first?

<details><summary>Show answer</summary>

160 × 120 × 3 = 57,600 values; uint8 = 57,600 B; float32 = 230,400 B. The model input is 96 × 96 × 3 = 27,648 values, or 110,592 B in float32. The frame must be resized (and possibly cropped) to 96×96; the wrong shape fails the input contract, and the right shape with a different resize or channel order fails preprocessing parity.
</details>

**Check 4.** Your pipeline tensor and reference differ by `max |diff| = 3.0e-7`, but raw 0–255 pixels produce the same predicted label. Is preprocessing verified? Explain.

<details><summary>Show answer</summary>

The pipeline matches the reference (3.0e-7 ≤ 1e-5), so the implementation is consistent with the contract. The raw-pixel negative control must still fail parity, and label agreement is not evidence: an easy frame can produce the right label with wrong input scaling. Confirm the negative control fails numerically (about 236 on the Demo 1 frame) before treating the check as complete.
</details>

**Check 5.** A benchmark log has 300 timed samples: mean 19.489 ms, P99 25.081 ms, max 28.842 ms. The project claims "every frame runs in under 25.1 ms". What is wrong, and how would you rewrite it?

<details><summary>Show answer</summary>

P99 is the value at or below which 99% of the 300 samples fall; 1% are slower, and the maximum is 28.842 ms. The claim overstates the tail. Rewrite: "P99 inference latency was 25.081 ms over 300 timed samples (20 warm-up excluded); 3 samples exceeded P99 and the maximum was 28.842 ms. The log is synthetic, not board data."
</details>

## 11. Common misconceptions

1. **"The simulator accuracy is the board accuracy."** The TPU simulator evaluates the compiled graph on the host. It is an accuracy proxy, not an on-board measurement; board accuracy can differ because of preprocessing, camera input, and runtime behaviour.
2. **"If the label is right, preprocessing is right."** A wrong normalization can still yield the right label on an easy sample. Compare tensors with a tolerance and include a negative control that must fail.
3. **"P99 is optional; the mean is enough."** Latency is a distribution. A mean inside a frame budget can hide a tail that misses it; report mean, P50, P95, P99 with the sample count and protocol.
4. **"INT8 always makes latency lower."** On a desktop CPU, dynamic INT8 was slower than FP32 for the tiny model in Week 8; speedups depend on hardware kernels and memory movement. On the SG2002 the INT8 datapath is why you quantize, but the latency claim is measured on the board.
5. **"The test set is fine for calibration; it is representative."** Using test images for calibration or threshold tuning contaminates the held-out evaluation. Calibrate from the training split; leave the test split untouched until the final measurement.

## 12. Summary, homework, and preview

A capstone is not a model that works once; it is a pipeline you can explain, measure, document, and repeat. The six-stage contract (capture, preprocess with parity, load model, inference, postprocess, output/action) keeps the pipeline honest. The benchmark protocol turns measurements into evidence: held-out split, delta in percentage points, warm-up and timed runs, mean/P50/P95/P99, FPS, memory, thermal, and an explicit evidence level.

**Homework before Session 2:**

1. Finish the working artifact: pipeline, compiled `.cvimodel`, and a runnable entry point documented in the README.
2. Produce or finalize the benchmark log (CSV/JSON) and generate report tables from it; label every row `BOARD-VERIFIED`, `SIMULATOR`, or `HOST-SIMULATED`.
3. Complete README, model card, dataset card, calibration record, conversion log, benchmark report, limitations, and Tools used.
4. Write your five demo beats with timings; record the fallback video and save fallback files locally.
5. Rehearse once with a timer and submit the artifact and technical report before Session 2.

**Next session:** the final showcase — a 5-minute live demo and 3-minute Q&A, peer review, the course arc, a 30-day next-step plan, and a portfolio/publishing checklist.
