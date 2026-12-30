---
marp: true
theme: week08
paginate: true
size: 16:9
footer: From Scratch to Edge AI · Week 12 · Session 1
---

<!-- _class: lead -->

# Capstone studio: integrate, measure, document

## Week 12 · Session 1 — Final Project & Showcase

105 minutes · Capstone studio · LicheeRV Nano (host demos need no board)

> **Week 12 takeaway:** A capstone is not a model that works once; it is a pipeline you can explain, measure, document, and repeat.

<!--
Speaker notes (0:00–0:01:30). Welcome to the capstone studio. Today is not a new algorithm; it is the week where the pieces from Weeks 7–11 become one application with evidence. State the takeaway sentence and say it will return at the end. Make the two evidence rules explicit now: every number is labelled by where it came from, and board measurements are never replaced by laptop numbers. No board is required for the host demo notebooks, but bring your board if you have it for the studio clinic.
-->

---

## Where we are: the last mile

| Week | You built | What carries into the capstone |
|---|---|---|
| 7 | Edge AI constraints, benchmark plan | Latency, memory, and power budgets |
| 8 | ONNX export, INT8 quantization, latency protocol | FP32 ONNX, calibration images, fair benchmarking |
| 9 | TPU-MLIR CV18xx compile → `.cvimodel` | INT8 `.cvimodel`, conversion log, simulator check |
| 10 | `cviruntime` + camera pipeline on LicheeRV Nano | Inference, preprocessing parity, board measurement |
| 11 | Label Studio → YOLO → ONNX → `.cvimodel` | Custom dataset workflow and deployment sprint |
| **12 (now)** | **Capstone** | **Integrate → benchmark → document → present** |

<!--
Speaker notes (0:01:30–0:03:30). Point at the table as a pipeline. Weeks 7 and 8 produced the constraints and the optimization evidence; Week 9 compiled the ONNX model into a `.cvimodel` with TPU-MLIR on the CV18xx path; Week 10 ran it with `cviruntime` on the LicheeRV Nano; Week 11 added the custom Label Studio and YOLO workflow. None of those weeks asked you to connect everything and defend it. That is today: integration, evidence, documentation, and rehearsal.
-->

---

## Session 1 at a glance

**By the end of this session you can:**

- **LO1** — Scope the capstone with measurable requirements, milestones, and a risk register.
- **LO2** — Verify the six-stage integration contract, including numeric preprocessing parity.
- **LO3** — State and execute a benchmark protocol with accuracy, latency, memory, and thermal evidence.
- **LO4** — Assemble a reproducible documentation package.
- **LO5** — Rehearse a 5-minute demo and prepare a fallback plan.
- **LO6** — Evaluate limitations, risks, and responsible-use requirements; triage common integration failures under time pressure.

**Agenda:** Welcome & capstone map (8 min) → Integration & evidence (37) → Break (10) → Documentation & rehearsal (33) → Studio sweep (8) → Wrap-up (9)

<!--
Speaker notes (0:03:30–0:05:30). Walk the objectives quickly; they map to the module's capstone learning outcomes. The session has two halves. Before the break we build the mental model: scope, design, the integration contract, evidence levels, and the benchmark protocol. After the break we assemble the documentation package, rehearse the demo with a fallback ladder, and use the last part as studio time with the instructor clinic. The break is at 0:45.
-->

---

<!-- _class: compact -->

## The capstone in one page

- **Goal:** camera → preprocess → INT8 `.cvimodel` on the SG2002 NPU → postprocess → meaningful output (label, overlay, alert, or actuation).
- **Target:** LicheeRV Nano / SG2002 — 1 TOPS INT8 NPU (BF16), 256 MiB shared (vendor label "256 MB"), pin-selectable 1 GHz C906 or Cortex-A53 + 700 MHz C906. Beta PCB **70405** is limited to **0.5 TOPS**; record your revision.
- **Due:** proposal (end Week 10) · artifact + on-device benchmark and report (Session 1) · demo and defense (Session 2).

![Capstone milestones and assessment weights](assets/capstone-milestones.svg)

<!--
Speaker notes (0:05:30–0:08:00). Read the goal as a contract: camera input, preprocessing, the compiled INT8 model on the NPU, postprocessing, and an output that matters. Mention the SG2002 facts and the beta 70405 0.5 TOPS caveat; ask students to note their board revision in the benchmark log. Walk the milestone strip: proposal 10 points, artifact and on-device benchmark 20, technical report 10, demo and presentation 10 — 50 points total. Today's submission is the artifact plus the technical report; Session 2 is the demo.
-->

---

## From idea to requirements

- **Scope canvas:** problem · user · input · output/action · measurable success · constraints · non-goals.
- **Make the target measurable:** "≥ 90% accuracy on the held-out test set"; "median end-to-end latency ≤ 33.3 ms (30 FPS) on the board"; "false-alert rate in the demo scenario".
- **Set the baseline before optimizing:** FP32 PyTorch model, then compiled INT8 model, same split.
- **One project, one claim, one baseline.** Non-goals prevent scope creep.
- **Checkpoint:** write your requirement as a number with a condition.

<!--
Speaker notes (0:08:00–0:11:00). A capstone fails most often at scoping, not at coding. Ask students to write one sentence for each scope-canvas field. Then push on measurability: "detects defects" is not a requirement; "reaches at least 90% accuracy and 25 FPS median end-to-end on the board on the held-out test set" is. Set the baseline first and keep the test split untouched. Non-goals matter too: for example, "not multi-camera, not battery-powered". Give 60 seconds for students to draft their success metric, then take two examples.
-->

---

## Design under the SG2002 budget

- **Shared memory:** weights + activations + runtime + Linux all live in 256 MiB. Keep headroom.
- **Frame size matters:** a 224×224 RGB uint8 frame is 150,528 B (0.15 MB); as float32 it is 602,112 B (0.60 MB).
- **Design levers:** input resolution · class count · model size · inference cadence · output form.
- **Latency budget:** at 30 FPS a frame lasts 33.3 ms — split it across capture, preprocess, inference, postprocess, output.
- **Record the decision:** why this resolution, this model, this threshold. That is your design log.

<!--
Speaker notes (0:11:00–0:14:00). Make the budget concrete. Weights are fixed; activations scale with resolution and batch size; Linux and the runtime take their share. Show the frame arithmetic: 224 by 224 by 3 is 150,528 uint8 values, 0.15 decimal MB; float32 multiplies by four to 602,112 bytes. Then split the 33.3 ms frame budget at 30 FPS. The design levers are resolution, class count, model size, cadence, and output form. Ask students which lever they used and whether they recorded why. Design decisions should be written down, not remembered.
-->

---

## Dataset, model, and calibration plan

- **Dataset card:** source and license, consent/privacy, classes, collection conditions, train/validation/test split, label rules.
- **Model card:** architecture, parameters, input contract, training data, metrics, intended use, limitations, version/hash.
- **Calibration set:** drawn from the **training split**, representative of deployment (same camera, lighting, preprocessing), roughly 100–1,000 images; never the test split.
- **Week 9 reference:** 120 raw 28×28 grayscale PNGs, calibration run with `--input_num 100`.
- **Week 11 workflow:** Label Studio annotations → YOLO fine-tune → ONNX export.

<!--
Speaker notes (0:14:00–0:17:00). Introduce the documentation seeds now, because they take time to write. The dataset card captures source, license, consent, classes, split, and collection conditions; the model card captures architecture, input contract, metrics, intended use, and limits. Calibration data must come from the training split and resemble deployment: same camera, lens, lighting, and preprocessing. The Week 9 reference used 120 calibration PNGs and `--input_num 100`; the range in the TPU-MLIR docs is roughly 100–1,000 images. Remind students that the test split stays held out for evaluation.
-->

---

<!-- _class: compact figure-sm -->

## Optimization and compilation: what you already have

![Deployment pipeline: PyTorch model exported to ONNX, compiled by TPU-MLIR with calibration into an INT8 cvimodel, then executed by cviruntime on the SG2002 NPU](../../../shared/diagrams/deployment-pipeline.svg)

- **Verified Week 9 (host/TPU simulator, not board):** TinyCNN FP32 ONNX 425,503 B → INT8 `.cvimodel` **111,984 B** (BF16 217,624 B); simulator **97.75%** vs **97.80%** on 2,000 MNIST test images (**−0.05 pp**).
- **Contract:** `--processor cv181x`; `cviruntime` (`CVI_NN_*`) runs the `.cvimodel`; TPU-MLIR mean/scale `(p − 33.3285) × 0.012728233`; ORT QDQ scales are not reused.

<!--
Speaker notes (0:17:00–0:21:00). Recap the pipeline from Weeks 8–10: PyTorch to FP32 ONNX, TPU-MLIR lowers through MLIR, calibrates, and emits a `.cvimodel`; `cviruntime` loads it on the board. Give the verified Week 9 numbers with their evidence label: int8 cvimodel 111,984 bytes, BF16 217,624 bytes, FP32 ONNX 425,503 bytes; simulator accuracy 97.75% versus 97.80% on the first 2,000 MNIST test images, a delta of minus 0.05 percentage points. Say clearly these are host compiler and simulator results, not board measurements. The mean/scale form is the preprocessing contract; ORT QDQ scales are not reused.
-->

---

## The integration contract

![Capstone integration contract: capture, preprocess with parity, load model, inference, postprocess, output/action, each with a check](assets/integration-pipeline.svg)

- **Six stages:** capture → preprocess (parity) → load model → inference → postprocess → output/action; a stage is done when its check passes.
- **Host simulator:** stages 3–4 use ONNX Runtime + FP32 ONNX on a laptop; label that run `HOST-SIMULATED`.

<!--
Speaker notes (0:21:00–0:25:30). Draw attention to the six stages and their checks. Each stage has an input contract, an output contract, and a check. Capture: the frame decodes with the expected shape. Preprocess: the tensor has the expected shape, dtype, and numeric parity. Load: the artifact exposes the expected input and output names, shapes, and formats. Inference: outputs are finite and the latency protocol is complete. Postprocess: labels are in range and confidence is valid. Output: the action is emitted and the evidence is tagged. The host simulator replaces stages 3 and 4 only; everything else is the same discipline. Ask students to say which stage is currently weakest in their project.
-->

---

## Preprocessing parity: compare tensors, not labels

- **Training contract (TinyCNN):** resize 28×28 → `/255` → `(x − 0.1307) / 0.3081` → NCHW float32.
- **TPU-MLIR equivalent on raw pixels:** `(p − 33.3285) × 0.012728233`.
- **Parity check:** compare your pipeline tensor with an independent reference; require `max |diff| ≤ 1e-5`.
- **Negative control:** raw 0–255 pixels must **fail** parity; on the Demo 1 frame the difference is about 236, while the pipeline-vs-reference difference is 2.384 × 10⁻⁷.
- **Label agreement is not parity:** in the Week 9 record, raw pixels gave 94.5% vs 99.5% normalized on the first 200 images, yet a single easy frame can still print the "right" label.

<!--
Speaker notes (0:25:30–0:29:30). Preprocessing is where silent bugs live. The training contract for the TinyCNN example is resize to 28 by 28, divide by 255, then subtract 0.1307 and divide by 0.3081. TPU-MLIR expresses the same thing as pixel minus 33.3285 times 0.012728233; the scale is a multiplier, not a divisor. The host demo computes both and gets a maximum difference of 2.384 times ten to the minus seven. Then it feeds raw 0–255 pixels as a negative control: the difference is about 236 and the check fails — while the wrong input can still predict label 7 on this easy synthetic frame. Week 9 recorded 94.5% with raw pixels versus 99.5% normalized on 200 images. Compare tensors, not labels.
-->

---

<!-- _class: compact figure-sm -->

## Three evidence levels — never blur them

![Three evidence levels: host simulator proves pipeline wiring; TPU simulator proves compiler and accuracy proxy; board proves on-device behaviour](assets/evidence-levels.svg)

- **Host simulator** proves pipeline wiring and parity; **TPU simulator** proves the compiler and accuracy proxy; **only the board** proves on-device latency, memory, and thermal.
- Put the evidence level in every table caption, not only in the report footer.

<!--
Speaker notes (0:29:30–0:33:00). Introduce the three evidence levels because every table in the capstone report must state its level. The host simulator proves that stages connect and that parity and timing code work; it cannot prove anything about the SG2002 NPU. The TPU-MLIR simulator compiles and evaluates the INT8 cvimodel and gives an accuracy proxy; the Week 9 example is 97.75% versus 97.80%. It still does not give on-board latency, memory, or temperature. Only the board, running cviruntime with a compiled model and the camera, gives board-verified evidence. When both exist, report both: the simulator explains the model, the board proves the device.
-->

---

## Benchmark protocol I — accuracy and conditions

- **Same held-out test split** for baseline and compiled model; never used for training, calibration, or threshold tuning.
- **State the metric:** accuracy; or mAP@0.5 / mAP@0.5:0.95 for detection; include per-class or failure examples where useful.
- **Accuracy delta in percentage points:** `delta_pp = (acc_quantized − acc_fp32) × 100`.
- **Week 9 example:** 97.80% → 97.75% = **−0.05 pp**; on 2,000 images one image is **0.05 pp**.
- **Conditions block:** dataset + split size, preprocessing, calibration source, runtime, evidence level.

<!--
Speaker notes (0:33:00–0:36:00). A benchmark table without conditions is not evidence. Compare on the same held-out split, with the same preprocessing and the same metric. State whether the metric is accuracy or mAP and how many images it covers. Compute the delta in percentage points, not percent: 97.75 minus 97.80 is minus 0.05 percentage points. Point out the scale: on 2,000 images, one image is 0.05 points, so this difference is a single prediction. Always state the calibration source and whether the row is simulator or board. Add per-class results or a few failure examples when the metric alone hides a weakness.
-->

---

## Benchmark protocol II — latency, throughput, memory, thermal

- **Timing:** warm up ≥ 20 runs; time ≥ 200 runs (the Demo 2 log has 300); batch 1; one fixed input; same device, runtime, and thread settings.
- **Report mean, P50, P95, P99** — and name what you timed: inference only, or end-to-end.
- **FPS = 1000 / mean latency (ms)** for a single stream; state whether it is inference or end-to-end.
- **Memory:** peak RSS in MiB, plus share of 256 MiB; **thermal:** start/end/max °C and soak duration; note throttling.
- **A percentile without n and a protocol is not evidence.**

<!--
Speaker notes (0:36:00–0:39:30). Cover the timing protocol precisely: at least 20 warm-up runs, at least 200 timed runs, batch size 1, one fixed input, the same device and runtime settings. Report mean, P50, P95, and P99, and say whether the number is inference only or full end-to-end. FPS is 1000 divided by the mean latency in milliseconds; at batch 1 with one stream, 33.3 ms is 30 FPS. For memory report peak RSS in MiB and the share of 256 MiB; for thermal report start, end, maximum, and soak duration, and say whether it plateaued. A percentile without a sample count and protocol is not evidence.
-->

---

<!-- _class: compact -->

## Worked example: from a log to a claim (illustrative)

- **Source:** Demo 2 synthetic log — 20 warm-up + **300 timed samples** every 2 s across a **600 s** soak (tagged `SYNTHETIC-ILLUSTRATIVE`). Not board data.
- **Inference latency (ms):** mean **19.489** · P50 **19.279** · P95 **19.995** · P99 **25.081** · max 28.842 → **FPS = 1000 / 19.489 = 51.31**.
- **End-to-end (ms):** mean **24.818** · P95 **25.877** · P99 **30.526** · max **34.002** > 33.3 ms → **FPS = 40.29**.
- **Accuracy (verified Week 9 simulator):** 97.80% → 97.75% = **−0.05 pp** (one image of 2,000).
- **Memory/thermal (synthetic):** peak **66.9 MiB** = 26.1% of 256 MiB; **42.2 → 60.2 °C** (**+18.0 °C**), max 60.6 °C.

<!--
Speaker notes (0:39:30–0:45:00). Work the example with the students. First, the sample: 20 warm-up runs excluded and 300 timed samples every two seconds across a ten-minute soak; the rows are synthetic and labelled. Compute FPS: 1000 divided by 19.489 is 51.31 for inference, and 1000 divided by 24.818 is 40.29 for end-to-end. Notice the mean end-to-end latency is inside the 33.3 ms budget, and the end-to-end P95 is 25.877, but P99 is 30.526 and the max is 34.002 — the tail crosses the budget. Say that an average alone would hide this. Accuracy: 97.80 to 97.75 is minus 0.05 percentage points, one image in 2,000. Memory peaks at 66.9 MiB, 26.1% of 256 MiB; temperature rises 18.0 degrees and plateaus near 60. All of these are synthetic or simulator values; the claim must say so. Then take the break at 0:45.
-->

---

## After the break: what you leave with today

**By 1:36 you should have, for your own project:**

1. A **six-stage integration checklist** with pass/fail evidence (host or board).
2. A **benchmark log** (CSV/JSON) and a **report table** generated from it.
3. A **documentation package** skeleton: README, model card, dataset card, calibration record, conversion log, benchmark report, risks, Tools used.
4. A **rehearsed demo outline** and a **fallback ladder** with files saved locally.

> **Clinic rule:** bring one blocked stage with the error and what you tried — not "it doesn't work".

<!--
Speaker notes (0:55:00–0:57:30). Welcome back. Set the studio outcomes: by 1:36 each team should have a filled integration checklist, a benchmark log and report table, the documentation skeleton, and a rehearsed demo outline with fallback files. Keep the clinic rule visible: come with one blocked stage, the exact error, and what you tried. That makes the 20 minutes of clinic time useful. The next five slides go through the documentation artifacts and the rehearsal plan quickly; apply each one to your project as we go.
-->

---

## Documentation package: seven artifacts

| Artifact | Minimum contents |
|---|---|
| `README.md` | What it does, hardware, setup, exact run commands, file map |
| Model card | Intended use, architecture, input/output contract, metrics, limitations |
| Dataset card | Source, license, consent, classes, splits, collection, labels |
| Calibration record | Count, split, seed/indices, preprocessing, command, date |
| Conversion log | ONNX hash, TPU-MLIR commands/versions, `.cvimodel` bytes/hash, tensor info, simulator check |
| Benchmark report | Protocol, accuracy, latency, memory/thermal, **limitations**, raw log |
| Tools used | Every AI assistant, library, dataset, and external code, with what it did |

- **Reproducibility test:** a reader can rerun your commands and reproduce accuracy and file sizes without asking you a question.

<!--
Speaker notes (0:57:30–1:01:30). Walk the seven artifacts. The README is the entry point: what it does, which hardware, setup, exact commands, and a file map. The model card and dataset card capture intended use, contract, metrics, limitations, provenance, license, consent, and splits. The calibration record and conversion log make the compile reproducible. The benchmark report holds the protocol, the tables, the evidence labels, and the limitations, and points to the raw log. The Tools used disclosure is required by course policy: list AI assistants, libraries, datasets, and external code and what each contributed. The test is simple: could a reader rerun your commands and get your accuracy and file sizes without asking a question?
-->

---

## Model card and dataset card

**Model card (Mitchell et al., 2019):**
- Model details · intended use · factors · metrics · evaluation data · training data · quantitative analyses · ethical considerations · caveats and recommendations.
- Add: input/output contract, parameter count, file hash, artifact bytes, the exact preprocessing.

**Dataset card (Gebru et al., 2021):**
- Motivation · composition · collection process · preprocessing/cleaning · uses · distribution · maintenance.
- Add for this course: **consent**, **privacy**, **license**, class balance, split rule, and known biases.

> If you cannot state who could be harmed by a wrong prediction, you have not finished the model card.

<!--
Speaker notes (1:01:30–1:05:30). Model cards and dataset cards are the documentation backbone; both have established templates cited in the references. The model card covers intended use, factors, metrics, evaluation and training data, ethical considerations, and caveats; for this course add the input and output contract, parameter count, hashes, and exact preprocessing. The dataset card covers motivation, composition, collection, preprocessing, uses, distribution, and maintenance; for this course add consent, privacy, license, class balance, split rule, and known biases. Push students on the last line: if they cannot say who could be harmed by a wrong prediction and what is out of scope, the card is incomplete.
-->

---

## Calibration record and conversion log

- **Calibration record:** 120 raw 28×28 PNGs in Week 9; count, split, seed/indices, class counts, preprocessing, raw-PNG folder (for TPU-MLIR), and the exact `run_calibration.py ... --input_num 100` command.
- **Conversion log:** ONNX file + SHA-256, TPU-MLIR version and Docker image, `model_transform.py` mean/scale, `model_deploy.py --quantize INT8 --processor cv181x`, tolerance, `.cvimodel` bytes + hash.
- **Tensor info:** input fmt/shape/qscale/zero_point (Week 9: int8 1×1×28×28, qscale 0.022216); output (fp32 `logits_Gemm_f32`, 1×10).
- **Record failures:** which operators fell back to CPU, which settings you changed, and what the simulator said.

<!--
Speaker notes (1:05:30–1:09:30). Both records are short if you keep them while working and painful if you reconstruct them later. The calibration record should let someone rebuild the set: count, split, seed or indices, class counts, preprocessing, the raw PNG folder, and the command. Week 9 used 120 raw PNGs and `--input_num 100`. The conversion log records the ONNX hash, TPU-MLIR version and image, the model_transform mean and scale, the model_deploy command with INT8 and processor cv181x, the tolerance, and the output bytes and hash. Copy the tensor info line: for the Week 9 TinyCNN the input was int8 1×1×28×28 with qscale 0.022216 and the final output was fp32 1×10. Record failures too; they are part of the reproducibility story.
-->

---

## Benchmark report and evidence package

- **Structure:** protocol → accuracy → latency/throughput → memory/thermal → limitations/threats → next step.
- **Every table caption states the evidence level:** `HOST-SIMULATED`, `SIMULATOR (not board)`, or `BOARD-VERIFIED`.
- **Every number has four companions:** what it measures · where · how (protocol) · what it does not prove.
- **Generate tables from the raw log** (like Demo 2) so the report cannot drift; ship the log and the script.
- **Limitations are graded:** small test set, one lighting condition, simulator-only accuracy, short soak, board revision.

<!--
Speaker notes (1:09:30–1:13:30). The benchmark section has a fixed order: protocol, accuracy, latency and throughput, memory and thermal, limitations, next step. Put the evidence level in every table caption, not only in a footer. Every number needs four companions: what it measures, where it came from, how it was measured, and what it does not prove. Generate the tables from the raw log so the report cannot drift from the data; Demo 2 does this from a CSV. Limitations are graded, not hidden: a small test set, one lighting condition, simulator-only accuracy, a ten-minute soak, or beta board revision 70405 at 0.5 TOPS are all real limits to state.
-->

---

<!-- _class: compact figure-sm -->

## Demo rehearsal and fallback plan

![Demo fallback ladder: live board demo, recorded video, static images and logs, host simulator, plus a pre-flight checklist](assets/demo-fallback.svg)

- **Format:** 5-minute demo + 3-minute Q&A; rehearse out loud with a timer, twice.
- **Five beats:** problem (30 s) → pipeline (45 s) → live demo (2 min) → evidence (1 min) → limitations (45 s).
- **Fallback ladder:** live → recorded video → static images + logs → host simulator; record the video 48 h before; pre-flight at T−30 and T−5.

<!--
Speaker notes (1:13:30–1:18:30). The demo is a performance with an engineering safety net. Five minutes plus three minutes of questions; rehearse with a visible timer at least twice. Use five beats: the problem in thirty seconds, the pipeline in forty-five, the live demo in two minutes, the evidence in one minute, and limitations in forty-five seconds. The fallback ladder goes live board, recorded video, static images plus saved logs, then the host simulator, clearly labelled. Rehearse every rung: record the video forty-eight hours before, store all fallback files locally rather than streaming them, and run the pre-flight checklist at T minus thirty and T minus five.
-->

---

## Time and team management

- **Critical path:** dataset → calibration → compile → integrate → benchmark → document → rehearse.
- **Work backwards from the due dates**, add a 20% buffer, and freeze features 24 h before the showcase.
- **Daily 10-minute stand-up:** what passed, what is blocked, who owns the next stage.
- **One integration owner**; everyone runs the documented commands before submitting.
- **Teams:** split data, model/compile, app/board, docs/demo; keep a shared evidence log and an individual contribution statement.

<!--
Speaker notes (1:18:30–1:23:00). The critical path runs from dataset to calibration, compilation, integration, benchmarking, documentation, and rehearsal. Work backwards from the due dates, add a twenty percent buffer, and freeze features twenty-four hours before Session 2. A ten-minute daily stand-up catches blocked stages early: what passed, what is blocked, who owns the next step. Give one person ownership of integration and have everyone run the documented commands before submitting. For teams, split roles across data, model and compile, application and board, and documentation and demo; keep a shared evidence log and state individual contributions.
-->

---

<!-- _class: compact -->

## Instructor clinic and troubleshooting triage

| Symptom | Likely cause | First checks |
|---|---|---|
| `.cvimodel` fails to load | Wrong target or runtime/SDK mismatch | `--processor cv181x`; `model_tool --info`; board runtime error; image/SDK versions |
| Camera frame black, rotated, or wrong size | Sensor SKU or capture format/rotation | Test the camera with the board's known-good tool; check format and rotation settings |
| Accuracy collapses on board | Preprocessing or calibration mismatch | Run parity check; verify mean/scale and channel order; recalibrate with in-domain images |
| Latency far above expectation | CPU fallback or pipeline stall | Check TPU-MLIR operator assignment; inspect unsupported ops; time stages separately |
| Demo dies on stage | Cable/power/network or untested change | Switch to fallback rung; use pre-flight checklist; never debug live |

- **20-minute rule:** no progress in 20 minutes → switch to the host simulator and bring it to the clinic; log each attempt, change one thing at a time.

<!--
Speaker notes (1:23:00–1:28:00). Use this table as triage. A cvimodel that will not load is usually a target or runtime mismatch: check processor cv181x, inspect the model with model_tool info, and compare board images and runtime versions. A black or rotated camera frame is usually a sensor SKU or format and rotation issue; test with the board's known-good tool first. Accuracy collapsing points to preprocessing or calibration mismatch; run the parity check and recalibrate with in-domain images. Latency far above expectation suggests CPU fallback or a stall; inspect the TPU-MLIR operator assignment and time stages separately. If the demo dies, switch to the fallback rung. Enforce the twenty-minute rule and the three-attempt rule: log hypotheses, change one thing at a time.
-->

---

## Studio sweep and exit ticket

**8-minute sweep — tick every box you can support with a file:**

- [ ] Six-stage integration checklist with pass/fail evidence
- [ ] Benchmark log CSV/JSON and a report table generated from it
- [ ] README commands run from a clean shell
- [ ] Model card, dataset card, calibration record, conversion log
- [ ] Rehearsed demo outline + fallback video or static files saved locally
- [ ] Every number labelled `HOST-SIMULATED`, `SIMULATOR`, or `BOARD-VERIFIED`

> **Exit ticket:** What is the weakest evidence in your package today, and what will you do about it before Session 2?

<!--
Speaker notes (1:28:00–1:36:00). Give students eight minutes to sweep their own package against the checklist. They should not stop at "the code runs"; each box needs a file behind it. Walk the room and use the clinic table for blocked stages. The exit ticket is one sentence: what is the weakest evidence in your package today, and what will you do about it before Session 2? Typical answers are "accuracy only from the simulator" or "no thermal soak"; both are fine if they are labelled and have a plan.
-->

---

## Summary, submission, and Session 2 preview

- **Before Session 2:** submit the working artifact (source, `.cvimodel`, model card, dataset card, calibration record, conversion log) and the technical report with the on-device benchmark or clearly labelled host/simulator evidence.
- **Session 2:** 5-minute live demo + 3-minute Q&A, peer review, rubric assessment, course reflection, next-step roadmap.
- **Bring:** charged board and cable, camera, `.cvimodel`, fallback files on local disk, a timer.
- **Honesty rule:** submit what you measured, label every number, and state what you could not measure.

> **Week 12 takeaway:** A capstone is not a model that works once; it is a pipeline you can explain, measure, document, and repeat.

<!--
Speaker notes (1:36:00–1:45:00). Close by restating exactly what is due before Session 2: the working artifact and its documentation, plus the technical report with the benchmark. Then Session 2 is the demo with five minutes and three minutes of questions, peer review, rubric assessment, reflection, and next steps. Remind students what to bring and to store fallback files locally. Repeat the honesty rule: submit what you measured, label every number, and state what you could not measure. Read the takeaway sentence again and dismiss to studio time or office hours.
-->
