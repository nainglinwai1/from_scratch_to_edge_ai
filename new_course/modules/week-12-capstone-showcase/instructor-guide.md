# Week 12 Instructor Guide — Final Project & Showcase

**Course:** From Scratch to Edge AI
**Week:** 12 of 12
**Format:** 2 sessions × 105 minutes (planned for 90–120 min slots)
**Audience:** Students who completed Weeks 1–11
**Hardware needed this week:** LicheeRV Nano board and camera for students' own capstone evidence; a laptop is sufficient for Demos 1–2 and all exercises. No board is required for the host demos.
**Primary demo files:** `demos/week12_demo_1_integration_checklist_and_simulator.ipynb`, `demos/week12_demo_2_benchmark_report_generator.ipynb`
**Capstone package:** `new_course/capstone/` (templates, rubrics, starter code, demo-day guide)
**Reference run:** `demos/artifacts/host_sim_run.json`, `demos/artifacts/benchmark_report_section.md`

---

## 1. At a glance

| Item | Detail |
|---|---|
| Central task | Integrate, benchmark, document, rehearse, and present a capstone edge vision application |
| Target hardware | LicheeRV Nano (SG2002: 1 TOPS INT8 NPU, BF16 support, 256 MiB shared DDR3 SiP — vendor label "256 MB"; pin-selectable 1 GHz RISC-V C906 or Arm Cortex-A53 big core; 700 MHz C906 coprocessor; beta PCB 70405 limited to 0.5 TOPS) |
| Deployment chain | PyTorch → FP32 ONNX (opset 17, batch 1) → TPU-MLIR CV18xx (`--processor cv181x`) → INT8 `.cvimodel` → `cviruntime` (`CVI_NN_*`) |
| Week 9 verified reference (host + TPU simulator, **not board**) | ONNX 425,503 B → INT8 cvimodel 111,984 B (BF16 217,624 B); simulator 97.75% vs 97.80% on 2,000 MNIST test images (−0.05 pp); input tensor int8 1×1×28×28 qscale 0.022216, output fp32 `logits_Gemm_f32` 1×10 |
| Demo 1 reference (host simulation) | 10/10 integration checks (C10 asserts the record's actual host-simulation tags); parity 2.384 × 10⁻⁷; negative control 236.382; label 7, confidence 0.9722; host mean latency 0.0230 ms (machine-dependent) |
| Demo 2 reference (synthetic log + verified accuracy rows) | 20 warm-up + 300 timed samples; mean 19.489 ms, P50 19.279, P95 19.995, P99 25.081, FPS 51.31; end-to-end mean 24.818 ms, P99 30.526, max 34.002, FPS 40.29; memory max 66.9 MiB = 26.1% of 256 MiB; temp 42.2 → 60.2 °C (+18.0); accuracy 97.80% → 97.75% = −0.05 pp |
| Verified stack | Python 3.12, NumPy 1.26.4, Matplotlib 3.10.9, pandas 3.0.5, ONNX Runtime 1.20.1, OpenCV 4.6.0; Jupyter kernel `coursevenv` |
| Assessment evidence | Exercises (formative), 30-point quiz, 50-point capstone assignment, Session 2 demo and peer review |
| Bridge | After the course: 30-day next-step plan (TinyML, advanced NPU/RISC-V, MLOps, efficient edge generative AI) |

### The one-sentence takeaway

> A capstone is not a model that works once; it is a pipeline you can explain, measure, document, and repeat.

Repeat this sentence at the start and end of both sessions. Every checklist, table, and rehearsal connects back to it.

---

## 2. Learning objectives and evidence

By the end of Week 12, students should be able to:

| # | Objective | Evidence in module | Instructor checks for |
|---|---|---|---|
| LO1 | Scope a capstone with measurable requirements, milestones, and a risk register | Lesson 1 §1–2; Exercise 1; Quiz A10 + C2 (secondary) | Requirement names metric, split, condition; scope canvas complete; risk register has scores and mitigations |
| LO2 | Integrate the six-stage pipeline and verify it, including numeric preprocessing parity and the deployment chain | Lesson 1 §4–5; Demo 1; Session 1 integration contract studio/clinic; Assignment Criterion 2; Quiz A5/A6 + B2 | Six stages with pass/fail checks; parity ≤ 1e-5; negative control fails; correct ONNX → TPU-MLIR → `.cvimodel` → `cviruntime` order |
| LO3 | Design and execute a fair benchmark protocol with accuracy/mAP, latency mean/P50/P95/P99, FPS, memory, thermal/soak; distinguish host, simulator, and board evidence | Lesson 1 §6; Demo 2; Exercise 2; Quiz A1–A4 + B1 + C1 | Protocol fields present; pp delta; percentile method + n; evidence labels on every table |
| LO4 | Assemble a reproducible documentation package | Lesson 1 §7; Exercise 3; Quiz A9 + B5; Assignment | Seven artifacts present; README commands work; calibration record and conversion log reproducible; Tools used disclosure |
| LO5 | Rehearse and deliver a 5-minute demo with 3-minute Q&A, fallback ladder, and pre-flight checklist | Lesson 2 §1–4; Demo rehearsal in Session 1; Exercise 3; Session 2; Assignment | Rehearsed timing; live or fallback works; claims labelled; Q&A answers structured; fallback files local |
| LO6 | Evaluate limitations, risks, and responsible-use requirements (consent, privacy, license, honest claims) | Lesson 1 §3/§7; Lesson 2 §8; Exercise 1/3; Quiz A8 + B4 + C2 | Specific limitations with mitigations; consent/privacy/license checks; no overclaims; approval rule respected |
| LO7 | Reflect on the course arc and choose a next step | Lesson 2 §6–7; Session 2 reflection; exit tickets; Assignment self-assessment | Names what each phase gave; connects outcomes to evidence; 30-day plan has a measurable outcome |
| LO8 | Deliver an assessment-ready portfolio with explicit board-verified vs host-simulated evidence | Assignment; Session 2; Quiz A7 + B3 | Every number labelled; board and host evidence not conflated; submission checklist complete |

A student who only ran the demo notebooks has not met the objectives. Ask them to explain why each check exists, to interpret a trade-off with their own numbers, and to state the evidence level of every claim.

---

## 3. Session 1 plan (105 minutes) — Capstone studio: integrate, measure, document

| Time | Section | Content | Instructor action | Materials |
|---|---|---|---|---|
| 0:00–0:08 | 1. Welcome and capstone map | Roadmap Week 7 → 12; one-page contract; SG2002 facts; beta 70405 warning; milestone weights 10/20/10/10 | Show milestone diagram; state the takeaway; ask students to note their board revision | Slides 1–4 |
| 0:08–0:45 | 2. Integration and evidence | Scope canvas; frame budget arithmetic; data/model/calibration; compilation recap; six-stage contract; preprocessing parity; three evidence levels; benchmark protocol; worked example | Work the arithmetic live; run the 60 s drafting pauses; reveal the FPS answer; take the break at 0:45 | Slides 5–14; whiteboard; Demo 2 report |
| 0:45–0:55 | Break | — | — | — |
| 0:55–1:28 | 3. Documentation and rehearsal | Four studio deliverables; seven artifacts; model and dataset cards; calibration record and conversion log; benchmark report; demo beats and fallback ladder; time/team management; triage table | Use 60 s work intervals after Slides 16–20; open the clinic at Slide 22 | Slides 15–22; `capstone/` templates |
| 1:28–1:36 | 4. Studio sweep | Eight minutes of student work against the six-point checklist; exit ticket | Keep a visible timer; circulate; collect exit tickets at 1:35 | Slide 23 |
| 1:36–1:45 | 5. Wrap-up and preview | Submission requirements; Session 2 run of show; honesty rule; takeaway | Repeat the takeaway twice; confirm who brings what | Slide 24 |

### Session 1 teaching notes

- **Start with the board budget, not the rubric.** The SG2002 has 1 TOPS INT8, BF16
  support, and 256 MiB (vendor label "256 MB") shared with Linux. The beta PCB
  revision 70405 is limited to 0.5 TOPS; a result from that board is a different
  condition. Have students write their revision, core selection, and runtime version
  in the benchmark log.
- **Use the frame arithmetic.** 224×224×3 = 150,528 values; uint8 = 150,528 B
  (0.15 MB); float32 = 602,112 B (0.60 MB). At 30 FPS a frame is 33.3 ms. Ask
  students to split it: 2 + 3 + 25 + 3 = 33 ms leaves 0.3 ms.
- **Protect the evidence labels.** The Week 9 numbers are host compiler and TPU
  simulator results: 425,503 B ONNX → 111,984 B INT8 `.cvimodel` (3.80× smaller;
  26.3% of ONNX bytes); BF16 217,624 B (1.94× larger than INT8); simulator 97.75%
  vs 97.80% on 2,000 images (−0.05 pp). Never call them board measurements.
- **Parity is numeric, not a label check.** Demo 1 reports pipeline-vs-reference
  2.384 × 10⁻⁷, host-vs-TPU-MLIR 2.384 × 10⁻⁷, and negative control 236.382. Point
  out that raw pixels still predicted class 7 on the synthetic frame, so a label-only
  check would have passed; Week 9 recorded 94.5% raw vs 99.5% normalized on 200
  images.
- **Sandwich the benchmark example.** Demo 2's synthetic log is clearly labelled and
  not board data: mean 19.489 ms (51.31 FPS), P50 19.279, P95 19.995, P99 25.081;
  end-to-end mean 24.818 ms (40.29 FPS), P99 30.526, max 34.002 — which exceeds the
  33.3 ms budget; memory 61.1/65.3/66.9 MiB (26.1% of 256 MiB); temperature 42.2 →
  60.2 °C (+18.0 °C) over a 600 s soak; accuracy 97.80% → 97.75% = −0.05 pp.
- **Do not let "demo day" become a surprise.** Walk the 5 + 3 format in Session 1 and
  require students to write their five beats and record the fallback video before
  Session 2.

### Session 1 common misconceptions to correct

| Misconception | Correction |
|---|---|
| "The simulator accuracy is the board accuracy." | The TPU simulator is a host accuracy proxy. Board accuracy must be measured on the board through the real preprocessing and camera. |
| "If the label is right, preprocessing is right." | Easy samples survive wrong scaling. Compare tensors with a tolerance and include a failing negative control. |
| "Mean latency meets the budget, so we meet it." | P99/max can miss the deadline. Demo 2's end-to-end mean 24.818 ms fits 33.3 ms, but max 34.002 ms does not. |
| "The test set is fine for calibration." | Calibration from the test split contaminates the held-out evaluation. Use the training split. |
| "INT8 always lowers latency." | Week 8 showed dynamic INT8 slower than FP32 on a desktop CPU. Measure on the target; the NPU's INT8 datapath is the reason to quantize. |

---

## 4. Session 2 plan (105 minutes) — Final showcase: demo, defend, reflect

| Time | Section | Content | Instructor action | Materials |
|---|---|---|---|---|
| 0:00–0:20 | 1. Welcome, format, demo coaching | Purpose; run of show; 5 + 3 format; 50-point capstone table; four demo feedback dimensions; five demo beats; evidence levels; Q&A playbook | Show the rubric; name the four levels; set the fallback and no-debugging rules; cue the timer | Slides 1–8 |
| 0:20–0:48 | 2. Live demo block 1 | Slots 1–3: 5-minute demo + 3-minute Q&A each; buffer 0:46–0:48 | Stage manager times 4/5/8 min; watch for the fallback hand signal; audience completes peer-review forms | Slides 9–10; timer; stage camera |
| 0:48–0:58 | Break | — | — | — |
| 0:58–1:24 | 3. Live demo block 2 | Slots 4–6: 5-minute demo + 3-minute Q&A each | Same timing and fallback rules; hand off to peer review at 1:24 | Slides 11–12; timer |
| 1:24–1:30 | 4. Peer review | Form fields; 3-minute work block; exchange forms | Explain formative purpose; collect a sample; remind students to name observable evidence | Slides 13–14; `capstone/peer-review-form.md` |
| 1:30–1:45 | 5. Reflection, roadmap, portfolio, close | Course arc; CO1–CO8; four next-step directions; 30-day plan; publishing checklist; exit ticket | Lead the pair-share; hold on "nothing published without approval"; collect exit tickets | Slides 15–20; `slides/assets/course-arc.svg` |

### Session 2 teaching notes

- **The demo is evidence, not theatre.** A quieter demo with complete labelled tables
  and a rehearsed fallback can score higher than a flashy demo with no protocol.
  Enforce the 5-minute limit and the no-live-debugging rule; switch down the fallback
  ladder after a 30-second stall.
- **Timing.** Six slots of 8 minutes = 48 minutes; block 1 is 26 minutes including
  handoff buffer, block 2 is 24 minutes. For larger classes, use parallel rooms or
  extend the blocks as announced; record the decision in the run sheet.
- **Peer review is formative.** Students fill one form per assigned peer; the
  instructor assigns grades. Feedback must name something observable (a number, a
  slide, a file, a behaviour).
- **Reflection.** Use the course arc to make the twelve weeks visible. Ask for one
  thing each week gave and one change in thinking. Typical answers: "it works on my
  laptop" → "here is the protocol and the evidence level"; preprocessing is the
  hardest part; latency is a distribution.
- **Publishing.** Consent, privacy, IP/licenses, accuracy of claims, board facts, and
  explicit approval. Nothing is published or deployed without instructor/Course
  Director approval.

---

## 5. Core content and worked examples

### 5.1 Key definitions

- **Integration contract:** six stages (capture, preprocess, load model, inference,
  postprocess, output/action) each with an explicit check.
- **Preprocessing parity:** numeric comparison of the pipeline tensor with an
  independent reference; `max |diff| ≤ 1e-5`, plus a negative control that must fail.
- **Evidence level:** host-simulated, TPU simulator, or board-verified; every table
  states it.
- **Accuracy delta (pp):** `accuracy_quantized − accuracy_baseline` in percentage
  points; relative change is the ratio in percent.
- **P50/P95/P99:** percentiles of the latency distribution; P99 is the value at or
  below which 99% of samples fall.
- **FPS:** `1000 / mean_latency_ms` at batch 1, one stream; state inference or
  end-to-end.
- **Peak RSS:** peak resident set size in MiB, compared with the 256 MiB shared
  memory.
- **Soak:** a sustained run (e.g., 10 minutes) that records temperature and memory
  for throttling or leaks.
- **Model card / dataset card:** structured documentation following Mitchell et al.
  (2019) and Gebru et al. (2021).
- **Calibration record / conversion log:** reproducibility records for the
  TPU-MLIR pipeline.

### 5.2 Numbers and arithmetic

| Quantity | Arithmetic | Result |
|---|---|---:|
| 224×224×3 RGB uint8 | 150,528 × 1 B | 150,528 B = 0.15 MB |
| 224×224×3 RGB float32 | 150,528 × 4 B | 602,112 B = 0.60 MB |
| 160×160×3 RGB uint8 / float32 | 76,800 × 1 / × 4 | 76,800 B / 307,200 B |
| 30 FPS frame budget | 1000 / 30 | 33.3 ms |
| 1,250,000 INT8 parameters | 1,250,000 × 1 B | 1.25 MB |
| 25.0 ms mean latency | 1000 / 25.0 | 40.0 FPS |
| Week 9 accuracy delta | 97.75 − 97.80 | −0.05 pp |
| One image on 2,000 | 100 / 2,000 | 0.05 pp |
| Relative accuracy change | −0.05 / 97.80 × 100 | −0.05% |
| ONNX → INT8 cvimodel | 425,503 / 111,984 | 3.80× smaller |
| INT8 cvimodel share of ONNX | 111,984 / 425,503 × 100 | 26.3% |
| BF16 vs INT8 cvimodel | 217,624 / 111,984 | 1.94× larger |
| Demo 2 memory share | 66.9 / 256 × 100 | 26.1% |
| Demo 2 temperature rise | 60.2 − 42.2 | +18.0 °C |
| Demo 2 FPS (inference) | 1000 / 19.489 | 51.31 |
| Demo 2 FPS (end-to-end) | 1000 / 24.818 | 40.29 |
| Capstone weights | 10 + 20 + 10 + 10 | 50 |
| Demo beats | 30 + 45 + 120 + 60 + 45 | 300 s |

### 5.3 Worked example — Demo 2 report generation

The notebook reads `demos/artifacts/illustrative_benchmark_log.csv` (20 warm-up +
300 timed rows, every row tagged `SYNTHETIC-ILLUSTRATIVE`) and
`demos/artifacts/illustrative_accuracy_summary.csv` (2,000-image rows reproducing
the verified Week 9 simulator values). It computes:

```text
mean = 19.489 ms     P50 = 19.279 ms     P95 = 19.995 ms     P99 = 25.081 ms
FPS  = 1000 / 19.489 = 51.31
end-to-end: mean 24.818 ms, P50 24.606, P95 25.877, P99 30.526, max 34.002 (FPS 40.29)
accuracy delta = (97.75 - 97.80) = -0.05 pp, relative -0.05%, one image
memory: 61.1 / 65.3 / 66.9 MiB (min/mean/max); 66.9 / 256 = 26.1%
thermal: 42.2 -> 60.2 °C; max 60.6; mean 56.3; rise +18.0 °C over 600 s
```

The generated `demos/artifacts/benchmark_report_section.md` embeds the evidence
banner, protocol, tables, and limitations. The chart
`demos/artifacts/benchmark_chart.png` is a 2×2 panel (latency histogram, latency
over soak, temperature, memory) titled with the synthetic label. Use it to show how
the report is generated from the log rather than typed by hand.

### 5.4 Benchmark protocol checklist

- Held-out split; same preprocessing for baseline and compiled model.
- Metric (accuracy or mAP) and split size stated.
- Warm-up ≥ 20; timed ≥ 200; batch 1; fixed input; same device/runtime/threads.
- Mean, P50, P95, P99; name inference vs end-to-end; FPS from mean.
- Peak RSS in MiB and share of 256 MiB.
- Thermal start/end/max, soak duration, plateau/throttling note.
- Evidence level in every caption; raw log shipped; report generated from the log.

### 5.5 Demo rehearsal timing

| Beat | Seconds | Cumulative |
|---|---:|---:|
| Problem and user | 30 | 0:30 |
| Pipeline | 45 | 1:15 |
| Live run | 120 | 3:15 |
| Evidence | 60 | 4:15 |
| Limitations and next step | 45 | 5:00 |

The three-minute Q&A is 180 s: roughly five questions at 35 s each. Keep one slide
or log visible with the numbers under discussion.

---

## 6. Demo and lab specification

### 6.1 Files

| File | Purpose |
|---|---|
| `demos/week12_demo_1_integration_checklist_and_simulator.ipynb` | Host-simulated six-stage pipeline, parity checks, latency capture, ten pass/fail integration checks, JSON run record, chart |
| `demos/week12_demo_2_benchmark_report_generator.ipynb` | Read illustrative benchmark CSV, compute mean/P50/P95/P99, FPS, accuracy delta, memory/thermal, generate Markdown report section + 2×2 chart |
| `demos/generate_illustrative_assets.py` | Deterministically regenerates the synthetic frame, synthetic log, and accuracy summary |
| `demos/artifacts/tinycnn_fp32.onnx` | Week 8 reference classifier (425,503 B, FP32 ONNX, input `(1,1,28,28)`, output `(1,10)`) |
| `demos/artifacts/sample_frame_7.png` | Synthetic 64×64 grayscale frame (seed 42), not a camera capture |
| `demos/artifacts/illustrative_benchmark_log.csv` | 20 warm-up + 300 timed synthetic rows, tagged `SYNTHETIC-ILLUSTRATIVE` |
| `demos/artifacts/illustrative_accuracy_summary.csv` | Verified Week 9 simulator accuracy rows (2,000 images), tagged `VERIFIED-WEEK9-SIMULATOR (not board)` |
| `demos/artifacts/host_sim_run.json`, `host_sim_latency_log.csv`, `host_sim_latency_chart.png` | Demo 1 outputs from the executed run |
| `demos/artifacts/benchmark_report_section.md`, `benchmark_chart.png` | Demo 2 outputs from the executed run |

### 6.2 Demo 1 flow (host simulation)

1. Print versions, machine, seed 42, and the host-simulation banner.
2. Load the synthetic frame; print shape, dtype, min/mean/max and drawn label 7.
3. Preprocess: `INTER_AREA` resize 28×28 → `/255` → `(x − 0.1307)/0.3081` → NCHW
   float32. Compare against a float64 reference (2.384 × 10⁻⁷) and the TPU-MLIR
   mean/scale form (2.384 × 10⁻⁷); run raw 0–255 negative control (236.382).
4. Create an ONNX Runtime session (single thread), measure load (~2.11 ms), print
   input/output contract (`input` [1,1,28,28] → `logits` [1,10]).
5. Warm up 20 runs, time 100 runs; print mean/P50/P95/P99 and FPS; save
   `host_sim_latency_log.csv` (120 rows).
6. Softmax, top-3, threshold 0.90 → label 7, confidence 0.9722, action
   `ACCEPT_LABEL`.
7. Run ten integration checks C1–C10 → 10/10 PASS; save `host_sim_run.json` with
   `evidence_type: "host_simulated"`, `not_board_measurement: true`.
8. Draw the latency histogram with P50/P95/P99 lines; save the chart.

Reference host timings (machine-dependent, do not treat as board or canonical
latency): mean 0.0230 ms, P50 0.0229 ms, P95 0.0236 ms, P99 0.0261 ms, FPS 43,431.
Runtime about 1–2 s with the local environment.

### 6.3 Demo 2 flow

1. Load the two CSVs; validate columns, phases (20 warm-up, 300 timed), and every
   evidence label.
2. Exclude warm-up; compute mean/P50/P95/P99/min/max and FPS for inference and
   end-to-end latency.
3. Compute accuracies from counts (97.80%, 97.75%), delta (−0.05 pp), relative
   change (−0.05%), and image equivalent (1 image; 0.05 pp per image).
4. Summarize memory (61.1/65.3/66.9 MiB; 26.1% of 256 MiB) and thermal (42.2 → 60.2
   °C; max 60.6; mean 56.3; rise +18.0 °C; 600 s soak).
5. Generate `benchmark_report_section.md` from the computed values; print it.
6. Draw the 2×2 chart (histogram with percentiles, latency over soak, temperature,
   memory) and save `benchmark_chart.png`.
7. Work the claim-rewrite table: unsafe claims → evidence-backed rewrites.

Runtime about 1–2 s. Deterministic except for any library plotting metadata.

### 6.4 Synthetic data provenance

`generate_illustrative_assets.py` (seed 42) draws `sample_frame_7.png` and writes
the synthetic log with a base latency of 18.8 ms, a warm curve, occasional tail
spikes (every 41st sample +5.5 ms, every 97th +9.0 ms), memory from ~61.2 to 66.9
MiB, and temperature from 42 to ~60 °C. Every row is labelled
`SYNTHETIC-ILLUSTRATIVE`. The accuracy summary uses the verified Week 9 simulator
values (1,956/2,000 and 1,955/2,000) and is labelled
`VERIFIED-WEEK9-SIMULATOR (not board)`. Never present either as board evidence.

### 6.5 Troubleshooting the demos

| Symptom | Likely cause | Fix |
|---|---|---|
| `FileNotFoundError: week12...` | Notebook run outside `demos/` or module root | Run from `demos/` or the module root; path search walks parents |
| `Invalid rank for input: input Got: 2 Expected: 4` | Missing batch/channel dims | Use the notebook preprocessing `(1, 1, 28, 28)` |
| Matplotlib `Unable to import Axes3D` warning | Mixed system/pip Matplotlib | The notebook filters this specific warning; ignore text or install one Matplotlib |
| Package `not found` in Jupyter | Kernel is not the course environment | Register/select the environment with the requirements installed |
| Latency values differ from the reference | Machine load, CPU, thread settings | Expected; report your own numbers with conditions; never compare to board |
| `KeyError` reading the CSV | CSV edited or regenerated | Rerun `python demos/generate_illustrative_assets.py` (deterministic) |

---

## 7. Exercises (specification)

| Exercise | Goal | Time | Deliverable |
|---|---|---|---|
| Exercise 1 — Capstone scoping, risk register, milestone plan | Complete a scope canvas, compute weight/frame/latency budgets for the project, score and sort six risks, and build a milestone plan with exit criteria | ~25 min | Completed TODO cells and written feasibility verdict |
| Exercise 2 — Benchmark log analysis and report generation | Read the provided practice CSV (synthetic practice data), compute accuracy delta in pp, latency mean/P50/P95/P99, FPS, memory/thermal summaries, generate a Markdown report section | ~25 min | Working functions, printed tables, report section, answers to reflection questions |
| Exercise 3 — Demo readiness, pre-flight, and peer review | Complete a pre-flight checklist, compute a weighted readiness score, write structured peer feedback for a sample demo, and score your own project against the 50-point rubric | ~25 min | Completed checklist, readiness score, peer review form, self-assessment with actions |

Solutions live in `exercises/solutions/` and are fully executed. Each student notebook
states its goal, time estimate, what to submit, and a self-check.

---

## 8. Assessment summary

- **Quiz (30 points, 30 min, individual, closed-book):** 10 MCQ (1 pt) + 5 short
  answer (2 pts) + 2 applied/calculation (5 pts). Covers LO1–LO4, LO6, LO8; LO5 and
  LO7 are assessed via the demo and reflection. (B3 is an LO8 evidence-labelling
  item set in a demo scenario, not an LO5 delivery item.) Answer key includes LO map
  and marking.
- **Capstone Final Submission (50 points):** weighted rubric matching
  `docs/assessment-plan.md`:
  1. **Proposal and checkpoints — 10 pts** (20% of capstone; due end Week 10)
  2. **Working artifact + on-device benchmark — 20 pts** (40%; due Week 12 Session 1)
  3. **Technical report — 10 pts** (20%; due Week 12 Session 1)
  4. **Demo and presentation — 10 pts** (20%; Week 12 Session 2)

  Each criterion has four levels (Exemplary, Proficient, Developing, Beginning) with
  observable checks. Board-verified and host-simulated evidence must be explicitly
  distinguished; a host-only benchmark cannot reach the top levels of Criterion 2.
- **Peer review (Session 2):** formative; completed forms are part of participation
  and the portfolio reflection but do not replace instructor grading.
- **Exercises:** formative practice with solutions; completion and spot checks
  contribute to the 10% exercises and participation component.

---

## 9. Bridge and next steps

There is no Week 13. The bridge is the 30-day next-step plan in Session 2:

1. **TinyML and microcontrollers** — quantization for microcontrollers; a
   battery-powered sensor classifier with measured latency and energy.
2. **Advanced NPU and RISC-V** — board SDK and CV18xx runtime details, operator
   lowering, multi-model pipelines; profile two models sharing one NPU.
3. **MLOps and monitoring** — versioning, drift checks, evaluation harnesses,
   rollback; a benchmark dashboard generated from logs.
4. **Efficient generative AI at the edge** — efficient architectures, quantization,
   distillation, memory bandwidth; measure a compact model on an edge device.

Keep the habits that generalize: held-out split, preprocessing parity, warm-up plus
percentiles, evidence labels, and honest limitations. Point students to the capstone
package (`capstone/`) for templates, starter code, and the demo-day guide, and remind
them that nothing is published or deployed without approval.

---

## 10. Source list

See `references.md` for the full annotated list. Core sources used in this guide:

- Mitchell et al. (2019), *Model Cards for Model Reporting* — model card fields.
- Gebru et al. (2021), *Datasheets for Datasets* — dataset card fields.
- MLPerf Inference — benchmark methodology (latency, throughput, accuracy, scenarios).
- Sophgo TPU-MLIR and the CV18xx guidance appendix — ONNX → MLIR → symmetric INT8
  `.cvimodel` path, calibration, `--processor cv181x`, runtime samples.
- Sophgo `cviruntime` — `cviruntime.h` API (`CVI_NN_RegisterModel`,
  `CVI_NN_GetInputOutputTensors`, `CVI_NN_Forward`, `CVI_NN_CleanupModel`) and
  tensor metadata.
- Sipeed LicheeRV Nano wiki — SG2002 specifications, beta 70405 0.5 TOPS note,
  camera and board setup; `LicheeRV-Nano-Build` for images/SDK.
- ONNX and ONNX Runtime documentation — export, validation, quantization, session
  options.
- Ultralytics and Label Studio documentation — custom data workflow referenced in
  Week 11.
- NIST AI Risk Management Framework and OECD AI Principles — responsible-AI
  framing for limitations, risks, and publishing.
