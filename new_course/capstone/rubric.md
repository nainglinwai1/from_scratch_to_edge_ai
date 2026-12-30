# Capstone Rubric — Final Submission (50 points)

**Course:** From Scratch to Edge AI (12 weeks)
**Week:** 12 of 12
**Total:** 50 points
**Applies to:** the capstone package described in `project-brief.md` and the Week 12 assignment brief

This rubric matches the course assessment plan: proposal and checkpoints 10 points
(20% of the capstone), working artifact + on-device benchmark 20 points (40%),
technical report 10 points (20%), and demo and presentation 10 points (20%).
The capstone is 50% of the course grade.

## How to use this rubric

This file is self-contained: it is the same rubric used in the Week 12 assignment, with the same criteria, levels, and observable checks.

- Grade each criterion independently from the submitted artifacts and the live demo.
  Open the files; do not grade from the report alone.
- Choose the performance level that best matches the **observable evidence**, then
  award the points shown for that level. When evidence sits between two levels, use
  the lower level unless it clearly meets the higher one.
- Point ranges within a level are shown; the maximum possible total is 50.
- There is no single correct accuracy, file size, or latency. Judge the method,
  internal consistency, honest evidence labelling, and interpretation, not whether
  the student matched a reference number.
- **Board-verified vs host-simulated evidence is graded explicitly.** A
  host-simulated-only benchmark cannot earn more than the Developing level for
  Criterion 2, however polished it is. If board access failed for a documented
  reason, that is reflected in the level and in the written feedback, not in an
  unlabelled substitution.

## At a glance

| Criterion | Max | Exemplary | Proficient | Developing | Beginning |
|---|---:|---:|---:|---:|---:|
| 1. Proposal and checkpoints | 10 | 9–10 | 7–8 | 4–6 | 0–3 |
| 2. Working artifact + on-device benchmark | 20 | 18–20 | 14–17 | 8–13 | 0–7 |
| 3. Technical report | 10 | 9–10 | 7–8 | 4–6 | 0–3 |
| 4. Demo and presentation | 10 | 9–10 | 7–8 | 4–6 | 0–3 |
| **Total** | **50** | | | | |

---

## 1. Proposal and checkpoints — 10 points

| Level | Points | Descriptor |
|---|---:|---|
| **Exemplary** | 9–10 | Proposal submitted on time with a complete scope canvas: problem, user, input, output/action, measurable success (metric, split, condition), constraints, and non-goals. Dataset plan covers source, license, consent/privacy, classes, and split. Model and calibration plan are feasible for the SG2002 budget (1 TOPS INT8, 256 MiB shared). Milestone plan has dates and exit criteria; risk register has at least six specific risks scored by likelihood × impact with mitigations. Week 11 checkpoint (dataset card draft, data split, model/workflow, calibration draft) and Week 12 checkpoint evidence are present and dated. Instructor feedback is addressed or scope changes are documented. |
| **Proficient** | 7–8 | All proposal sections exist with measurable success and a risk register, and both checkpoints are evidenced, but there is one gap: one scope field is thin, one or two risks lack scores/mitigations, a checkpoint is late with notice, or a scope change is not fully explained. The plan is still workable and aligned with the final project. |
| **Developing** | 4–6 | Proposal is present but incomplete: success metrics are vague ("fast", "accurate"), the dataset plan omits license/consent or split, risks are generic or fewer than four, or checkpoints are missing or undocumented. Scope and final project diverge substantially without explanation. |
| **Beginning** | 0–3 | Proposal missing or unusable; no measurable requirements, no dataset plan, no milestones or risk register; checkpoints not met and not communicated. |

**Observable checks:** open `proposal/proposal.md`; check the date; find the scope
canvas fields; verify the success metric is numeric with a condition; inspect the
risk table for likelihood × impact; open `checkpoint_log.md` and compare dates with
the milestone table; confirm the dataset plan names a license and consent/privacy
position.

---

## 2. Working artifact + on-device benchmark — 20 points

| Level | Points | Descriptor |
|---|---:|---|
| **Exemplary** | 18–20 | The artifact runs from a clean environment using the documented commands and seed. The six-stage pipeline (capture → preprocess → load model → inference → postprocess → output/action) works end to end on the LicheeRV Nano, or every host-simulated/omitted stage is explicitly labelled with a reason. The INT8 `.cvimodel` compiled for `cv181x` loads with `cviruntime` (tensor info recorded: input/output names, shapes, formats, qscale/zero_point as reported) and produces the expected output/action. Preprocessing parity is checked numerically against an independent reference (`max |diff| ≤ 1e-5`) with a negative control that fails. Calibration images come from the training split, match deployment, and are recorded (count, split, seed/indices, classes, command). The board benchmark is complete: accuracy/mAP on a held-out split with delta in percentage points; latency mean/P50/P95/P99 with warm-up ≥ 20, timed ≥ 200, batch 1, fixed input, recorded device/revision/core/runtime/threads; inference vs end-to-end named; FPS computed; peak RSS in MiB and share of 256 MiB; thermal start/end/max over a stated soak with throttling noted; raw log included and tables match it; every caption states `BOARD-VERIFIED`, `SIMULATOR`, or `HOST-SIMULATED`. |
| **Proficient** | 14–17 | The artifact runs and the pipeline is integrated with parity checked; the benchmark is board-verified and follows the protocol, but there is one gap: for example, one protocol field (threads or fixed input) is undocumented, thermal is absent or only a max temperature is given, the soak is short without comment, the accuracy split is a subset without justification, one percentile is missing, or one label is missing from a caption. Reproduction is possible with minor clarification. No claim contradicts the evidence level. |
| **Developing** | 8–13 | The artifact runs, but at least one of the following applies: the benchmark is **host-simulated or TPU-simulator only** (no board-verified evidence); the `.cvimodel` runs only with undocumented workarounds; the pipeline is missing stages or has no parity check; the benchmark is incomplete (e.g., no P99, no memory, no accuracy on a held-out split); measured numbers are inconsistent with the raw log; or some results are mislabelled as board when they are host/simulator. The work demonstrates partial capability but cannot support an on-device claim. |
| **Beginning** | 0–7 | No runnable artifact, or the artifact fails to load/produce output; no usable benchmark evidence; results are fabricated, copied, or internally contradictory; or the submission is missing core components (`.cvimodel`, benchmark log, or code). |

**Observable checks:** run the documented commands from a clean shell; inspect
`models/model.cvimodel` and the conversion log for `--processor cv181x`; load/run on
the board if available and compare the printed tensor contract with the log; inspect
the parity function and run the negative control; recompute accuracy from
`benchmark_log.csv`/`benchmark_summary.json`; verify warm-up/timed counts and batch
size in the timing loop; compare file sizes and hashes; check that every table
caption carries an evidence level; confirm calibration indices are from the training
split (e.g., MNIST train 60,000 vs test 10,000; CIFAR-10 train 50,000).

**Level limits for evidence type.** A complete host-simulated benchmark (for example,
the Demo 1/Demo 2 structure) with a compiled `.cvimodel` but no board execution is
evidence of integration and method, not of on-device performance; it is capped at
Developing for this criterion. A board-verified benchmark missing one field can reach
Proficient; two or more substantive gaps move it to Developing. Any claim of
`BOARD-VERIFIED` without board logs or with simulator/host numbers relabelled is
treated as a mislabel and reflected in both this criterion and Criterion 3.

---

## 3. Technical report — 10 points

| Level | Points | Descriptor |
|---|---:|---|
| **Exemplary** | 9–10 | Report follows the template (abstract, problem, dataset and preprocessing, model and training, optimization/compilation, deployment, benchmark results, limitations/threats, lessons learned, Tools used, references) in 1,500–2,500 words. Numbers match the benchmark log and summary JSON exactly; accuracy delta is correct in percentage points; latency is reported as a distribution with protocol; memory/thermal are interpreted; evidence labels appear in every table. Model card, dataset card, calibration record, and conversion log are complete and consistent with the artifact. Limitations are specific and paired with mitigations or next measurements. The Tools used disclosure is present and specific. References cite datasets, models, and external code with licenses. A reader can reproduce accuracy and file sizes from the report and README. |
| **Proficient** | 7–8 | All required sections are present and the report is internally consistent with the logs, but there is one weakness: a section is thin (e.g., lessons learned generic), the word count is outside range by a small margin, one table lacks an evidence label, a limitation is generic, or a reference/license is missing. The Tools used disclosure is present but brief. Reproduction is possible with minor clarification. |
| **Developing** | 4–6 | Report is missing sections or is largely descriptive. Numbers conflict with the logs or the accuracy delta is wrong/confused with percent; evidence levels are absent or wrong; calibration/conversion records are incomplete or missing; limitations are generic or absent; Tools used is missing or vague; external code/datasets are uncited. Claims overstate what the evidence shows. |
| **Beginning** | 0–3 | Report missing or unusable; essential sections absent; conclusions contradict the evidence or are fabricated; no documentation package; no limitations or Tools used; unsupported claims such as "the board runs at 51 FPS" from a host log with no correction. |

**Observable checks:** read `report/report.md` and count words excluding tables,
headings, references, and code; compare every table with `benchmark_log.csv`,
`benchmark_summary.json`, and `benchmark_report.md`; recompute the pp delta; check
the seven artifacts (README, model card, dataset card, calibration record, conversion
log, benchmark report, Tools used); verify references/licenses; check that the
evidence level appears on each table; read the limitations and confirm each has a
mitigation or next measurement.

---

## 4. Demo and presentation — 10 points

| Level | Points | Descriptor |
|---|---:|---|
| **Exemplary** | 9–10 | The live demo runs end to end (or switches to a rehearsed fallback rung without disruption) within the 5-minute limit; the five beats are evident (problem 30 s, pipeline 45 s, live run 2 min, evidence 1 min, limitations 45 s). Every claim is labelled by evidence level; accuracy delta (pp), latency percentiles, and memory/thermal are presented accurately with conditions; the live run includes a hard or failed case and the presenter knows why. Q&A answers use a number, a condition, and a limitation; "we did not measure that" is used honestly where needed. Fallback files are local and the pre-flight checklist was completed. The peer-review form is completed. Presentation is clear, professional, and on time. |
| **Proficient** | 7–8 | Demo runs (live or fallback) with one minor hitch or one timing slip; most claims are labelled; the evidence beat is complete but one detail is missing (e.g., P99, sample count, or evidence label); Q&A answers are sound with one vague answer; fallback is present; peer review completed. The audience can follow the problem, pipeline, and result. |
| **Developing** | 4–6 | Demo works only after live troubleshooting or uses an unlabelled substitute; the five-beat structure is unclear or runs well over 5 minutes; some claims are unsupported or mislabelled; the evidence beat is missing or vague; Q&A answers are weak or overclaim; fallback is improvised or absent; peer review incomplete. |
| **Beginning** | 0–3 | Demo does not run and no usable fallback exists; claims contradict evidence or are fabricated; presenter cannot explain the pipeline or numbers; no structure; significantly over time; no fallback or peer review. |

**Observable checks:** time the demo and Q&A; note whether the fallback was used and
whether it was pre-recorded/local; listen for evidence labels in claims; ask one
rubric question in Q&A (accuracy delta and n, P99 vs budget, calibration source, top
limitation, out-of-distribution behaviour); check the peer-review form was submitted;
verify the slide/one-page numbers match the benchmark tables.

**Feedback dimensions behind the level.** Instructors and peer reviewers consider
four dimensions when choosing the level: working demonstration and evidence; clarity
and structure; defense in Q&A; professionalism and fallback readiness. The level is
one of the four bands above; record one or two observable notes for feedback.

---

## Instructor grading notes

- **Grade the artifacts, not the story.** Open the folder and run or inspect the
  commands. If the artifact runs from the README without undocumented steps and
  reproduces accuracy and file sizes, the reproducibility aspect is met.
- **Board evidence is central but context matters.** Criterion 2's Exemplary and
  Proficient levels require board-verified benchmark evidence. If a team could not get
  board access for a documented reason (hardware fault, shipping, lab policy), score
  the host/simulator evidence fairly under Developing and explain in feedback what
  would be needed for Proficient: the on-board benchmark. Do not award board-level
  credit for laptop numbers.
- **No single correct accuracy or latency.** The Week 9 reference (97.75% vs 97.80%
  on 2,000 images, −0.05 pp) and Demo 2 synthetic values (mean 19.489 ms, P50 19.279,
  P95 19.995, P99 25.081; end-to-end mean 24.818, P99 30.526) are teaching examples,
  not targets. Check internal consistency and method. A project with lower accuracy
  and a complete, honest protocol can score higher than a high-accuracy project with
  a flawed protocol.
- **Accuracy delta.** Recompute: `(accuracy_quantized − accuracy_fp32) × 100` in
  percentage points. Verify the sign and that the images/scale match. One image on
  2,000 is 0.05 pp; a 0.5 pp delta on 1,000 images is 5 images. Confusing pp with
  percent is a Developing-level analysis error.
- **Evidence labels.** A single mislabelled board claim (e.g., presenting the 51.31
  FPS synthetic figure as a board result) is a substantive issue: reflect it in
  Criterion 2 and 3 levels and in Criterion 4 if repeated in the demo. Corrected,
  clearly labelled limitations are not penalised.
- **Parity.** The check must be numeric and include a failing negative control. A
  "labels matched" statement alone does not meet the Exemplary descriptor for LO2.
- **Calibration leakage.** Test-split images used for calibration or threshold tuning
  invalidate the held-out claim. Score Criterion 2 at Developing or lower and note the
  issue in Criterion 3. If it was hidden, treat it as an academic integrity concern.
- **Report word count.** 1,500–2,500 words excluding tables, references, and code.
  Deviations within about 10% are acceptable when content is complete.
- **Teams.** Grade the package and demo as a whole, then check the individual
  contribution statement and the live Q&A for each member. A member who cannot
  explain their part loses credit for that component.
- **Peer review.** Peer forms are formative and inform the discussion; they do not
  determine the grade. Check completion as part of participation.
- **Partial credit.** Award the level matching the majority of observable evidence.
  When between levels, use the lower unless the evidence clearly meets the higher.
  Record one or two notes per criterion for feedback.
- **Academic integrity.** Look for identical metrics across different machines,
  copied prose, unexplained reference numbers, or numbers that cannot be traced to
  the submitted log. Follow the course academic integrity policy when concerns arise.
