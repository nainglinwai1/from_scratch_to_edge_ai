# Capstone Milestones and Checkpoints

**Course:** From Scratch to Edge AI (12 weeks)
**Applies to:** the 50-point Capstone Final Submission
**Companion files:** `project-brief.md`, `rubric.md`, `report-template.md`

---

## Timeline at a glance

| Milestone | Due | Evidence | Rubric link |
|---|---|---|---|
| **M1 — Proposal and dataset plan** | End of Week 10 | Proposal with scope canvas, measurable success metric, dataset plan, model and calibration plan, milestone plan, risk register | Criterion 1 (10 pts) |
| **M2 — Week 11 checkpoint** | Week 11 Session 2 | Dataset card draft; data collected and split; model trained or workflow chosen; calibration set drafted from the training split; conversion attempted or planned | Criterion 1 |
| **M3 — Final artifact + benchmark** | Before Week 12 Session 1 | Working pipeline, `.cvimodel`, calibration record, conversion log, raw benchmark log + summary, benchmark report | Criterion 2 (20 pts) + Criterion 3 (10 pts) |
| **M4 — Demo and presentation** | Week 12 Session 2 | 5-minute live demo or rehearsed fallback + 3-minute Q&A; peer-review form; reflection | Criterion 4 (10 pts) |

Checkpoints are graded as part of Criterion 1. Late work follows the course policy
(10% per day up to 3 days; not accepted afterwards except by prior arrangement).
Scope changes are allowed if they are recorded in the report and the success metric
is updated with a reason.

---

## M1 — Proposal and dataset plan (end of Week 10)

**Deliverable:** `proposal/proposal.md` (1–2 pages) plus any attachments.

### Checklist

- [ ] **Problem and user:** one concrete task, one user or operator, one decision or
      action the system supports.
- [ ] **Input and output:** camera source, input size/channels, and the output/action
      (label, overlay, alert, or actuation) stated specifically.
- [ ] **Success metric:** a number with a condition, for example "≥ 90% accuracy on a
      600-image held-out test set and median end-to-end latency ≤ 33.3 ms on the board
      at batch 1". Name the metric, split, condition, and evidence level.
- [ ] **Constraints:** LicheeRV Nano / SG2002 (1 TOPS INT8, 256 MiB shared), input
      resolution, batch 1, data collection capacity, time, and board availability
      (including the beta PCB 70405 0.5 TOPS caveat if relevant).
- [ ] **Non-goals:** at least two things you will not build.
- [ ] **Dataset plan:** source, license, consent/privacy position, classes, planned
      counts, train/validation/test split rule, and label rules. Never plan to
      calibrate or tune on the test split.
- [ ] **Model and calibration plan:** model family, parameter budget, input size,
      how you will export to ONNX (opset 17, batch 1), how you will compile with
      TPU-MLIR (`--processor cv181x`), and how you will draw 100–1,000 calibration
      images from the training split.
- [ ] **Milestone plan:** Week 10 proposal, Week 11 checkpoint, Week 12 artifact +
      report, Week 12 demo, plus any internal deadlines (calibration set, rehearsal).
- [ ] **Risk register:** at least six risks, each with likelihood 1–5, impact 1–5,
      score, mitigation, owner, and trigger.
- [ ] **Team (if approved):** member roles and an individual contribution plan; one
      integration owner; shared evidence log.

### Exit criteria

Instructor feedback received; scope, success metric, and dataset plan approved or
approved with changes; risks reviewed.

---

## M2 — Week 11 checkpoint (Week 11 Session 2)

**Deliverable:** evidence in the project folder plus a short `checkpoint_log.md`
entry (date, status, instructor notes).

### Checklist

- [ ] **Dataset:** images collected and stored; classes counted; train/validation/
      test split created (for example 60/20/20); split rule and seed/indices recorded.
      Aim for enough images per class; note any imbalance.
- [ ] **Dataset card draft:** source, license, consent/privacy, composition, label
      rules, known biases.
- [ ] **Model:** trained or fine-tuned (Week 8/Week 11 workflow); checkpoint saved;
      input contract fixed; measured on the held-out test split; baseline accuracy
      and/or mAP recorded with the split size.
- [ ] **Calibration set:** draft of 100–1,000 raw images from the **training** split,
      matching deployment camera/lighting/preprocessing; saved as an image folder.
      Record count, seed/indices, class counts, and preprocessing.
- [ ] **ONNX export:** opset 17, batch 1, input/output names and shapes printed;
      `onnx.checker` passes; PyTorch vs ONNX Runtime output difference reported.
- [ ] **Conversion attempt (or plan):** `model_transform`, `run_calibration`,
      `model_deploy` commands drafted; `--processor cv181x`, INT8 (BF16 optional);
      operator list inspected for risky or unsupported ops. If compilation failed,
      record the error and the next attempt.
- [ ] **Board access check:** board revision recorded; camera detected; image booted
      and runtime available (or a documented blocker with a plan).
- [ ] **Evidence plan:** what will be measured on the board (accuracy on the test
      split, latency inference and end-to-end, memory, thermal/soak), and what will
      remain host-simulated or simulator-only with labels.
- [ ] **Scope check:** any change from the proposal is recorded with a reason and an
      updated success metric.

### Exit criteria

Data split and calibration seed recorded; model evaluated on the held-out split;
compile attempted or conversion plan tested; no unresolved blocker without a
documented fallback plan.

---

## M3 — Final artifact and benchmark (before Week 12 Session 1)

**Deliverable:** the final package (see `modules/week-12-capstone-showcase/assignment/assignment.md`
§5) plus the raw benchmark log.

### Checklist — artifact

- [ ] `README.md` has hardware, setup, exact run commands, and a file map; commands
      run from a clean environment with the documented seed.
- [ ] Six-stage integration contract is implemented or explicitly scoped: capture →
      preprocess → load model → inference → postprocess → output/action.
- [ ] Preprocessing parity is numeric (max |diff| ≤ 1e-5) against an independent
      reference, with a negative control that fails.
- [ ] `model.onnx` is opset 17, batch 1; the `.cvimodel` was compiled for `cv181x`;
      it loads with `cviruntime` and produces the expected output.
- [ ] Tensor info recorded: input/output names, shapes, formats, qscale/zero_point
      where reported; input fill respects the compiled contract.
- [ ] Calibration images from the training split; count, split, seed/indices,
      classes, preprocessing, and command in the calibration record; raw PNG folder
      present.
- [ ] Output/action is meaningful and tested (label, overlay, alert, or actuation);
      failure behaviour (e.g., low-confidence review) is defined.

### Checklist — benchmark

- [ ] Accuracy or mAP on the held-out split, same preprocessing for baseline and
      INT8; correct counts, split size, delta in percentage points; relative change
      optional.
- [ ] Latency protocol: warm-up ≥ 20, timed ≥ 200 (or justified), batch 1, one fixed
      input, same device/runtime/threads; mean, P50, P95, P99; inference vs
      end-to-end named.
- [ ] FPS from mean latency with the formula shown; 30 FPS / 33.3 ms budget
      comparison where relevant.
- [ ] Peak RSS in MiB and share of 256 MiB; thermal start/end/max, mean, soak
      duration, plateau/throttling note (board only).
- [ ] Board facts: revision, core, runtime version, model hash; image/SDK version.
- [ ] Raw log CSV/JSON included; summary JSON/table generated from it; every table
      caption carries `BOARD-VERIFIED`, `SIMULATOR (not board)`, or `HOST-SIMULATED`.
- [ ] Negative results and failures recorded (dropped frames, rejected frames,
      failed runs, class confusions, unsupported ops) rather than hidden.

### Checklist — report

- [ ] Report follows `report-template.md`, 1,500–2,500 words excluding tables,
      references, and code.
- [ ] Model card, dataset card, calibration record, conversion log, benchmark
      report, limitations/threats, and Tools used are complete.
- [ ] Numbers match the raw log and summary; limitations are specific with
      mitigations/next measurements; references cite datasets/models/code with
      licenses.

### Exit criteria

Artifact runs; six-stage checks pass; benchmark evidence is complete and labelled;
documentation package is complete and internally consistent.

---

## M4 — Demo and presentation (Week 12 Session 2)

**Deliverable:** 5-minute live demo + 3-minute Q&A; peer-review form for the
assigned peer; reflection paragraph (in the report or `reflection.md`).

### Checklist

- [ ] Five beats timed to 300 s: problem 30 s, pipeline 45 s, live run 120 s,
      evidence 60 s, limitations/next step 45 s.
- [ ] Rehearsed at least twice with a visible timer (record both times).
- [ ] Fallback ladder ready on local disk: live → recorded video → static images +
      logs → host simulator; all files tested offline.
- [ ] Pre-flight at T−30 and T−5: power/cable, board boot, camera frame, model hash,
      timer, peer-review form, fallback files.
- [ ] Every claim labelled by evidence level; accuracy delta in pp, latency
      percentiles, memory/thermal ready on one slide or log.
- [ ] Q&A preparation: accuracy delta and n; P99 vs budget; why this model/resolution/
      calibration; top limitation; out-of-distribution behaviour. Use "a number, a
      condition, and a limitation"; "we did not measure that" is acceptable.
- [ ] Peer-review form completed and submitted.
- [ ] Reflection: one paragraph on the course arc and a 30-day next-step plan.

### Exit criteria

Demo or rehearsed fallback completes within 5 minutes; evidence is presented
honestly; peer-review form submitted; reflection included.

---

## Cross-milestone habits

- **Keep one evidence log** (date, what was measured, command, file, result, evidence
  level). It feeds the report and resolves disputes.
- **Change one thing at a time** and rerun the relevant check.
- **Never calibrate or tune on the test split.**
- **Label every number at the moment you write it down**, not at submission time.
- **If blocked for 20 minutes**, switch to the host simulator and bring the error and
  what you tried to the clinic.
