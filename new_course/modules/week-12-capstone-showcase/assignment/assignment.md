# Week 12 Assignment — Capstone Final Submission

**Course:** From Scratch to Edge AI (12 weeks)
**Week:** 12 of 12
**Points:** 50 (capstone = 50% of the course grade)
**Work mode:** Individual or approved team (teams submit one package with an individual contribution statement)
**Estimated time:** 15–20 hours across Weeks 10–12
**Milestones:** Proposal due end of Week 10 · Week 11 checkpoint · Final artifact + report due before Week 12 Session 1 · Demo in Week 12 Session 2
**Submission:** One zip per team containing the capstone package, plus the live demo and peer review in Session 2

---

## 1. Purpose

The capstone is the course's final assessment: a small edge vision application that
runs on the LicheeRV Nano (or, where board access failed for a documented reason,
the strongest clearly labelled host-simulator evidence plus a validation plan). You
integrate the camera, preprocessing, an INT8 `.cvimodel` compiled with TPU-MLIR for
the SG2002/CV18xx path, postprocessing, and a meaningful output; measure accuracy,
latency, memory, and thermal behaviour; document the work reproducibly; and defend it
in a 5-minute demo with 3-minute Q&A.

The assignment is graded with the **50-point rubric** in
`assignment/rubric.md` (identical to `capstone/rubric.md`), matching the course
assessment plan:

| Component | Points | Weight of capstone | Due |
|---|---:|---:|---|
| 1. Proposal and checkpoints | 10 | 20% | Proposal end of Week 10; checkpoints through Week 12 |
| 2. Working artifact + on-device benchmark | 20 | 40% | Before Week 12 Session 1 |
| 3. Technical report | 10 | 20% | Before Week 12 Session 1 |
| 4. Demo and presentation | 10 | 20% | Week 12 Session 2 |
| **Total** | **50** | **100%** | |

The capstone is 50% of the overall course grade. Within that 50%, the four
components are weighted 20% / 40% / 20% / 20%.

## 2. Scenario and constraints

You are deploying an edge vision application on the LicheeRV Nano:

```text
camera frame -> preprocessing -> INT8 .cvimodel on the SG2002 NPU
  -> postprocessing -> meaningful output (label, overlay, alert, or actuation)
```

**Hardware and toolchain constraints**

- Target: LicheeRV Nano / SG2002 — 1 TOPS INT8 NPU with BF16 support, 256 MiB DDR3
  SiP memory shared with Linux (vendor label "256 MB"), pin-selectable 1 GHz RISC-V
  C906 or Arm Cortex-A53 big core, 700 MHz C906 coprocessor. Beta PCB revision
  **70405** is limited to **0.5 TOPS**; record your board revision.
- Deployment path: ONNX (opset 17, batch 1) → TPU-MLIR on the CV18xx path
  (`--processor cv181x`) → `.cvimodel` → `cviruntime`.
- Batch 1 for benchmarking; one fixed input; state device, runtime, and thread
  settings.
- You may use the Week 8 TinyCNN/MNIST reference, your Week 6 CIFAR-10 model, or a
  Week 11 YOLO/custom model. Model choice is free; consistency and evidence are
  graded.

**Data, licensing, privacy, and ethics**

- Use data you are allowed to use. Record the source, license, and any restrictions
  in the dataset card.
- Images of people require consent for this use; do not include faces, names, IDs, or
  personal data unless consented and necessary. Blur or exclude otherwise.
- Keep the test split held out: never train, calibrate, or tune thresholds on it.
- State intended use, out-of-scope uses, and who could be harmed by an error in the
  model card.
- External code and datasets must be cited with license information.
- Nothing is published or deployed outside the course without explicit approval from
  the instructor or Course Director.

**Individual and team policy**

- Individual work is the default. Teams of up to three are allowed only with
  instructor approval at proposal time.
- A team submits one package and one demo, with a clear **individual contribution
  statement** (who owned data, model/compile, application/board, documentation/demo)
  and a shared evidence log.
- Every student must be able to explain every part of the submission and rerun the
  benchmark live. Inability to explain the work voids credit for that component.

## 3. Learning objectives assessed

| LO | How the capstone assesses it |
|---|---|
| **LO1** | Proposal defines the problem, user, input, output, measurable success, constraints, non-goals, milestones, and a risk register. |
| **LO2** | Artifact integrates the six stages and documents passes/fails; preprocessing parity is checked numerically; conversion follows the ONNX → TPU-MLIR → `.cvimodel` → `cviruntime` path. |
| **LO3** | Benchmark follows the protocol: held-out split, accuracy/mAP, delta in pp, warm-up and timed runs, mean/P50/P95/P99, FPS, memory, thermal/soak, and evidence level. |
| **LO4** | Documentation package contains the seven artifacts with reproducible commands and a Tools used disclosure. |
| **LO5** | Demo delivers 5 minutes + 3 minutes Q&A with a rehearsed fallback ladder and pre-flight checklist. |
| **LO6** | Limitations, threats to validity, risks, and responsible-use requirements (consent, privacy, licenses) are stated with mitigations. |
| **LO7** | Reflection connects the course arc to the capstone and a 30-day next-step plan. |
| **LO8** | Every number is labelled `BOARD-VERIFIED`, `SIMULATOR`, or `HOST-SIMULATED`; the portfolio is complete and assessment-ready. |

## 4. Milestones and timeline

| Milestone | Due | Required content | Checkpoint feedback |
|---|---|---|---|
| **M1 — Proposal and dataset plan** | End of Week 10 | 1-page project brief (problem, user, input, output/action, measurable success, constraints, non-goals); dataset plan with source, license, consent/privacy notes, classes, and split; model and calibration plan; milestone plan; risk register (≥ 6 risks with likelihood × impact and mitigations) | Written feedback within 5 working days; scope changes recorded in the final report |
| **M2 — Week 11 checkpoint** | Week 11 Session 2 | Dataset card draft; data collected and split; model trained or workflow chosen; calibration set drafted from the training split; conversion attempt or plan with commands | Instructor sign-off on scope and evidence plan; issues logged |
| **M3 — Final artifact + technical report** | Before Week 12 Session 1 | Working artifact (source, `.cvimodel`, model card, dataset card, calibration record, conversion log), benchmark log and report tables, technical report | Graded with Criteria 1–3; feedback before the demo where possible |
| **M4 — Demo and presentation** | Week 12 Session 2 | 5-minute demo + 3-minute Q&A; peer-review form completed for the assigned peer | Graded with Criterion 4; peer forms inform discussion |

Checkpoints are part of Criterion 1. A missing or late proposal without prior
arrangement lowers Criterion 1; the final deadlines follow the course late policy
(10% per day up to 3 days; not accepted afterwards except by prior arrangement).

## 5. Deliverables

Name the submission folder `capstone_<lastname>_<firstname>/` (teams:
`capstone_team-<teamname>/`). The package contains:

### 5.1 Component 1 — Proposal and checkpoints (10 points)

- `proposal/proposal.md` (or PDF) with the scope canvas, dataset plan, model and
  calibration plan, milestone plan, risk register, and success metrics.
- `proposal/checkpoint_log.md` recording checkpoint dates, instructor feedback, and
  how each item was addressed (or why it changed).
- Evidence that M2 and M3 checkpoints were met (files with dates or a short log).

### 5.2 Component 2 — Working artifact + on-device benchmark (20 points)

```text
artifact/
  README.md                 # what it does, hardware, setup, exact commands, file map
  src/                      # application and pipeline code (board and/or host)
  models/
    model.onnx              # FP32 ONNX input to TPU-MLIR (opset 17, batch 1)
    model.cvimodel          # compiled artifact for cv181x (INT8; BF16 optional)
  calibration/
    images/                 # raw calibration PNGs (from the training split)
    calibration_record.md   # count, split, seed/indices, classes, preprocessing, command
  board/
    cviruntime_runner.c     # board runner (or your own board code)
  benchmark/
    benchmark_log.csv       # per-run rows: phase, latency, end-to-end, memory, temp, label
    benchmark_summary.json  # protocol, metrics, environment, evidence level
    benchmark_report.md     # tables + interpretation + limitations
  evidence/                 # optional: logs, photos, short video of the live run
```

**Artifact requirements**

- The source runs from a clean environment using the supplied requirements and seed;
  no undocumented paths or manual edits.
- The six-stage pipeline is implemented or explicitly scoped: capture → preprocess →
  load model → inference → postprocess → output/action. If any stage is host-simulated
  or omitted, label it and explain why in the report.
- The `.cvimodel` loads on the board with `cviruntime` and produces the expected
  output. Include the tensor information (input/output names, shapes, formats,
  qscale/zero_point where reported).
- The benchmark covers: accuracy/mAP on a held-out split; latency mean/P50/P95/P99;
  FPS; peak memory; thermal/soak (if on board); protocol fields (warm-up, timed runs,
  batch size, input, device, runtime, threads). If board access failed, provide
  host-simulated and TPU-simulator evidence, clearly labelled, and the validation
  plan; see §6 and the rubric's limits.

### 5.3 Component 3 — Technical report (10 points)

`report/report.md` (1,500–2,500 words excluding tables, references, and code) using
the structure of `capstone/report-template.md`:

1. Abstract
2. Problem, user, requirements, and success metrics
3. Dataset and preprocessing (with dataset card summary)
4. Model and training (or fine-tuning)
5. Optimization and compilation (calibration record, conversion log, tensor info)
6. Deployment and integration (six-stage contract, parity results)
7. Benchmark results (protocol, accuracy, latency, memory, thermal, evidence levels)
8. Limitations and threats to validity
9. Lessons learned and next steps
10. Tools used
11. References

Include the model card, dataset card, calibration record, and conversion log as
appendices or linked files. The report's numbers must match the benchmark log and
`benchmark_summary.json`.

### 5.4 Component 4 — Demo and presentation (10 points)

- **5-minute live demo + 3-minute Q&A** in Week 12 Session 2, using the five beats in
  Lesson 2 (problem 30 s, pipeline 45 s, live run 2 min, evidence 1 min, limitations
  45 s).
- **Fallback ladder ready:** live board demo → recorded video → static images + logs
  → host simulator, with files on local disk.
- **Slides or one-page demo sheet** (5–8 slides maximum) if used; numbers labelled.
- **Peer review:** complete `capstone/peer-review-form.md` for your assigned peer
  and submit it.
- **Reflection:** one paragraph in the report (or a separate `reflection.md`) on the
  course arc and your 30-day next-step plan (supports LO7).

## 6. Evidence policy: board-verified vs host-simulated

This distinction is graded explicitly. Every table caption, figure caption, and claim
names its level:

| Level | Definition | May claim | May not claim |
|---|---|---|---|
| `BOARD-VERIFIED` | Measured on the LicheeRV Nano with `cviruntime` (and camera where applicable), with revision/core/runtime recorded | On-device accuracy, latency, FPS, memory, temperature, soak behaviour | Anything measured on another board revision without qualification |
| `SIMULATOR` | Compiled with TPU-MLIR and evaluated in the TPU simulator on the host (e.g., Week 9: 97.75% vs 97.80% on 2,000 images) | Compiler path, operator coverage, accuracy proxy | On-board latency, memory, thermal |
| `HOST-SIMULATED` | Laptop pipeline with ONNX Runtime and an ONNX model (e.g., Demo 1 and Demo 2) | Pipeline wiring, preprocessing parity, protocol, report generation | NPU latency, `.cvimodel` load, board accuracy/memory/thermal |

**Rules**

1. Never mix levels in one table without a level column or explicit caption.
2. A host-simulated or simulator result must not be written as "on the board", "on
   device", or "the board runs at …".
3. If the board unavailable or a stage failed, submit the labelled host/simulator
   evidence and state the limitation and next measurement. Criterion 2's top levels
   require board-verified benchmark evidence; host-only work is capped at the
   Developing level per the rubric.
4. Accuracy deltas are in **percentage points**; one image on 2,000 images is 0.05 pp.
   Latency percentiles include the sample count and protocol.
5. Raw logs accompany summary tables; generated tables must match the logs.

Example of a correct caption: "Table 4. INT8 vs FP32 accuracy on the 2,000-image
MNIST test subset, TPU simulator (not board); −0.05 pp."

## 7. Tools used disclosure (required)

Every submission includes a **Tools used** section (in the report and/or
`docs/tools_used.md`) listing:

- AI assistants or code generators (name and what they were used for: explaining
  concepts, reviewing code, drafting text, generating tests).
- Libraries and frameworks with versions (PyTorch, ONNX, ONNX Runtime, OpenCV,
  pandas, TPU-MLIR, cviruntime, etc.).
- Datasets with source and license.
- External code, snippets, or tutorials with links and licenses.
- What you verified yourself: every measurement, every line of submitted code, and
  every claim must be understood and reproducible by you.

Example:

```text
Tools used
- AI assistant (name): explained the difference between row-major and channel-first
  tensor layouts and reviewed the parity-check function; all code was written and
  tested by the author.
- PyTorch 2.13.0, ONNX 1.17.0, ONNX Runtime 1.20.1, OpenCV 4.6.0, NumPy 1.26.4.
- Dataset: MNIST (Yann LeCun et al.; see license in dataset card); calibration
  images from the training split.
- TPU-MLIR v1.28.1 (sophgo/tpuc_dev:v3.4); cviruntime from the board SDK.
```

AI assistants are allowed as tutors and reviewers. Submitting AI-generated work as
your own without understanding it, fabricating benchmark results, or copying another
student's code or prose is a violation (see §8).

## 8. Academic integrity

- All submitted code, measurements, and prose must be your own work. Discussion of
  concepts and troubleshooting is allowed; shared code or numbers are not.
- Do not fabricate, cherry-pick, or relabel results. A wrong or missing number that
  is honestly reported and discussed is acceptable; a fabricated one is a violation.
- Cite datasets, models, and external code with licenses. Do not use data you are
  not permitted to use.
- You may be asked to explain any line of code or rerun the benchmark live; inability
  to explain the work voids credit for that component.
- Suspected violations follow the course academic integrity policy in
  `docs/assessment-plan.md` §5.

## 9. Submission instructions

1. Complete the self-check in §10.
2. Create one zip named `capstone_<lastname>_<firstname>.zip` (teams:
   `capstone_team-<teamname>.zip`) containing the package structure in §5. Exclude
   datasets larger than 10 MB, virtual environments, notebook checkpoints, and
   caches; include the calibration images and model artifacts needed to reproduce
   the results.
3. Submit the artifact and report before **Week 12 Session 1** (check the course
   platform for the exact cutoff).
4. Bring the demo and fallback files to **Week 12 Session 2**; submit the peer-review
   form and reflection as instructed.
5. Late submissions follow the course policy: 10% per day up to 3 days; not accepted
   afterwards except by prior arrangement. One resubmission within 7 days is allowed
   for assignments scoring below 60%, capped at 70% of the original points.

## 10. Self-check before submitting

Tick every box. If you cannot tick a box, fix it or state the limitation explicitly.

**Proposal and management**

- [ ] Proposal includes problem, user, input, output/action, measurable success,
      constraints, non-goals, milestones, and a risk register with scores.
- [ ] Checkpoint log shows M2 and M3 dates, feedback, and resolutions; scope changes
      are explained in the report.

**Artifact and pipeline**

- [ ] Source runs from a clean environment with documented commands and seed.
- [ ] Six-stage contract is implemented or explicitly scoped; each stage has a
      pass/fail check.
- [ ] Preprocessing parity is checked numerically (max |diff| ≤ 1e-5) with a negative
      control that fails; the preprocessing matches training and the `.cvimodel`
      contract.
- [ ] `model.onnx` is opset 17, batch 1; conversion used `--processor cv181x`;
      `.cvimodel` loads on the board with `cviruntime` and produces output.
- [ ] Calibration images come from the training split and match deployment; the
      count, split, seed/indices, classes, preprocessing, and command are recorded.
- [ ] The output/action is meaningful and tested (label, overlay, alert, or
      actuation).

**Benchmark**

- [ ] Accuracy/mAP is on a held-out split; the delta to FP32 is in percentage points
      with the image count.
- [ ] Latency protocol: warm-up ≥ 20, timed ≥ 200, batch 1, one fixed input, same
      device/runtime/threads; mean, P50, P95, P99 reported; inference vs end-to-end
      named.
- [ ] FPS computed from mean latency with the formula shown; the 30 FPS/33.3 ms
      budget comparison is stated where relevant.
- [ ] Peak RSS in MiB and share of 256 MiB reported; thermal start/end/max and soak
      duration reported (if on board); board revision/core/runtime/model hash
      recorded.
- [ ] Raw log CSV/JSON is included; tables match it; every table caption states the
      evidence level.

**Documentation and honesty**

- [ ] README, model card, dataset card, calibration record, conversion log,
      benchmark report, limitations, and Tools used are present.
- [ ] Every claim is labelled `BOARD-VERIFIED`, `SIMULATOR (not board)`, or
      `HOST-SIMULATED`; no host/simulator number is described as on-board.
- [ ] Limitations and threats are specific, with mitigations or next measurements.
- [ ] No test-split images were used for training, calibration, or tuning.
- [ ] Consent, privacy, license, and approval checks are complete; nothing is
      published or deployed without approval.

**Demo**

- [ ] Five demo beats are timed to 300 seconds; rehearsed at least twice with a
      timer.
- [ ] Fallback video, static images/logs, and host simulator are ready on local disk.
- [ ] Q&A answers follow "a number, a condition, and a limitation"; "we did not
      measure that" is prepared where relevant.
- [ ] Peer-review form is ready for the assigned peer.

**End of assignment.**
