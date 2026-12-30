# Week 10 Assignment Rubric — On-device inference and benchmark report

**Course:** From Scratch to Edge AI (12 weeks)
**Week:** 10 of 12
**Total possible:** 20 points
**Applies to:** `assignment/assignment.md`

This rubric matches the assessment summary in the Week 10 instructor guide (§8):
evidence package & provenance (3), prediction verification (4), benchmark protocol &
metrics (4), pipeline stages & budget (3), memory/thermal/soak (3), and report, failure
log & Tools used (3).

## How to use this rubric

- Grade each criterion independently from the submitted folder. Open the files; do not
  grade from `report.md` alone.
- Select the performance level that best matches observable evidence. When evidence sits
  between two levels, use the lower level unless it clearly meets the higher one.
- **Track B cap.** Track B (instructor-approved host simulator + board plan) is capped
  per criterion as shown in the table below. Grade the descriptor, then apply the cap.
  The maximum Track B total is **13/20**. A Track B submission that presents host or
  illustrative results as on-device measurements must also lose marks under criterion 1
  (provenance) and may be referred for an academic-integrity review.
- There is no single correct latency or accuracy. Judge method, internal consistency,
  provenance, and interpretation, not whether the student matched a reference number.
- Observable checks are hints for the grader; missing evidence should be verified in the
  files, not assumed.

## At a glance

| Criterion | Track A max | Track B max | Exemplary | Proficient | Developing | Beginning |
|---|---:|---:|---:|---:|---:|---:|
| 1. Evidence package & provenance | 3 | 3 | 3 | 2 | 1 | 0 |
| 2. Prediction verification | 4 | 2 | 4 | 3 | 2 | 0–1 |
| 3. Benchmark protocol & metrics | 4 | 2 | 4 | 3 | 2 | 0–1 |
| 4. Pipeline stages & budget | 3 | 2 | 3 | 2 | 1 | 0 |
| 5. Memory, thermal & soak | 3 | 1 | 3 | 2 | 1 | 0 |
| 6. Report, failure log & Tools used | 3 | 3 | 3 | 2 | 1 | 0–1 |
| **Maximum** | **20** | **13** |  |  |  |  |

Track B caps: criterion 2 ≤ 2, criterion 3 ≤ 2, criterion 4 ≤ 2, criterion 5 ≤ 1.
Criteria 1 and 6 are uncapped because completeness, provenance, failure logging, and
report quality can be demonstrated without hardware.

---

## 1. Evidence package & provenance — 3 points

| Level | Points | Descriptor |
|---|---:|---|
| **Exemplary** | 3 | All required files exist at the specified paths: `README.md`, `prediction_log.txt`, `prediction_summary.json`, `benchmark_log.txt`, `benchmark_summary.json`, `pipeline_stages.json`, `failure_log.md`, `models/` (`tinycnn_cv181x_int8.cvimodel` or a README with path/size/SHA-256 plus `model_info.md`), `report.md`. The track (A or B) is stated in `README.md`, `benchmark_summary.json`, and `report.md`, and every result matches it. Track A records revision/variant/image/OS and whether the stock demo was disabled; Track B records host CPU, library versions, and instructor approval. Model size (111,984 bytes) and SHA-256 are recorded. No unmarked placeholders: unmeasured fields are `null` with a reason. JSON parses and is internally consistent with the logs. |
| **Proficient** | 2 | All core artifacts are present and the package is usable, but one minor gap: one metadata field missing (for example OS build or host library version), model hash absent, or a few unmeasured fields contain zero instead of `null` (but are explained in the report). Provenance is clear. Reproduction is possible with minor clarification. |
| **Developing** | 1 | Several required artifacts are missing or poorly documented, or provenance is ambiguous (for example a host result described as “on device” in one file but not another). JSON is incomplete or partly inconsistent with the logs. Reproduction requires guessing steps. |
| **Beginning** | 0 | Core artifacts (`benchmark_summary.json`, `report.md`, or `benchmark_log.txt`) are missing, or the submitted numbers cannot be traced to the logs. Silent mixing of Track A and Track B, or presenting `sample_board_log.txt` numbers as personal measurements, is a provenance failure: award 0 and flag for review. |

**Observable checks:** list the folder; parse both JSON files; check `track`/`provenance` fields; verify model size/hash; compare `benchmark_summary.json` latency fields with `benchmark_log.txt` lines; confirm `README.md` track matches.

---

## 2. Prediction verification — 4 points (Track B max 2)

| Level | Points | Descriptor |
|---|---:|---|
| **Exemplary** | 4 | At least 200 held-out frames evaluated (≥ 100 is the minimum; 200 recommended), with the input source and labels identified. `prediction_log.txt` contains one `PRED` line per frame (or host-simulator equivalent) with label, prediction, and correctness. `prediction_summary.json` reports subset size, correct, accuracy to two decimals, and every misclassified frame (index, label, prediction). The tensor contract is checked (FP32, 784, `[1,1,28,28]`) and the report compares the result with the Week 9 reference and Demo 1 host result (199/200 = 99.50%) or explains why the comparison differs. Track A: board `PRED` lines are real runner output; Track B: clearly labelled host-simulator predictions. |
| **Proficient** | 3 | At least 100 frames evaluated with correct/total and accuracy, and a contract check is present, but one required element is thin or missing: misclassified list missing, or the comparison with the Week 9/host reference is vague, or the frame source is underspecified. Results are still traceable. |
| **Developing** | 2 | Fewer than 100 frames, or accuracy is reported without correct/total or without a held-out subset description, or the log lacks per-frame labels/predictions. Track A evidence is partial (for example only a few `PRED` lines). Contract check missing. |
| **Beginning** | 0–1 | No prediction log or summary, or accuracy is claimed without supporting lines, or the evaluation uses training images without acknowledgement. Track A: predictions fabricated or copied from the illustrative log. |

**Observable checks:** count `PRED` lines; compare count with `prediction_summary.json`; recompute `correct/total`; check misclassified list against log; confirm `INPUT` line shows FP32/count 784/shape `[1,1,28,28]`; confirm labels match the manifest.

**Track B:** grade against the levels using host-simulator predictions on ≥ 100 held-out frames, then cap at **2**. The capped score reflects the absence of on-device evidence, not a missing host analysis.

---

## 3. Benchmark protocol & metrics — 4 points (Track B max 2)

| Level | Points | Descriptor |
|---|---:|---|
| **Exemplary** | 4 | Benchmark uses **≥ 20 warm-up and ≥ 300 timed runs at batch 1**, with the timed region stated (for example `CVI_NN_Forward` only, excluding file I/O and preprocessing). `benchmark_log.txt` has a `BENCH` line and 300 `RUN phase=timed` lines (or a clearly labelled simulator equivalent). `benchmark_summary.json` reports mean, P50, P95, P99, FPS from mean and P50, and the target frame budget check (P95 fits 30 fps 33.33 ms). Conditions are recorded (board revision/image or host, model bytes, demo state). An illustrative or host timing is never labelled on-device. Arithmetic is correct to rounding. |
| **Proficient** | 3 | Protocol has warm-up and ≥ 300 timed runs and the required metrics, but one detail is missing or imprecise: timed region not stated, FPS computed only one way, frame-budget check absent, or conditions incomplete. Arithmetic is correct. |
| **Developing** | 2 | Fewer than 300 timed runs, or no warm-up, or mean only, or the latency is not traceable to the log. Batch not stated or not 1. Some metrics correct. |
| **Beginning** | 0–1 | No benchmark log, or numbers are inconsistent with the log, or a single-run/best-run value is presented as the result. Track A: benchmark fabricated or copied from the illustrative template. |

**Observable checks:** count `RUN phase=timed` lines (≥ 300) and `warmup` lines (≥ 20); inspect `BENCH`; parse `benchmark_log.txt` and recompute mean/P50/P95/P99; compare to `benchmark_summary.json`; check `timed_region`, `batch`, and conditions fields; check P95 vs 33.33 ms.

**Track B:** grade the host-simulator protocol (warm-up, ≥ 300 timed runs, metrics) and
the explicit statement that it is not board latency, then cap at **2**. A Track B
benchmark without a board plan or with unlabelled numbers should additionally lose
criterion 1 marks.

---

## 4. Pipeline stages & budget — 3 points (Track B max 2)

| Level | Points | Descriptor |
|---|---:|---|
| **Exemplary** | 3 | `pipeline_stages.json` records means for capture, preprocessing, inference, postprocessing, and output (Track A measured; Track B simulated or assumed and clearly labelled, with nulls where unmeasured and reasons in the report). It includes target fps, frame period, total serial latency, utilisation %, headroom, max serial FPS, and the bottleneck stage. The report states whether the pipeline fits the target and names the largest stage and its share. Arithmetic is correct (for example, total 19.5 ms, 58.5% of 33.33 ms, 13.83 ms headroom, 51.3 fps). |
| **Proficient** | 2 | Stages and a budget calculation are present, but one element is missing or imprecise: output stage omitted, bottleneck not named, or utilisation/headroom arithmetic slightly off. Assumed values are labelled. |
| **Developing** | 1 | Only inference is timed; stages are listed without measurements, budget is incomplete, or measured and assumed values are mixed without labels. |
| **Beginning** | 0 | No stage timings or budget calculation, or the arithmetic is fundamentally wrong (for example using frame period as latency) without correction. |

**Observable checks:** inspect `pipeline_stages.json` keys; recompute `period = 1000/fps`, total, utilisation, headroom, `1000/total`; check the bottleneck equals the max stage; verify measured/assumed labels.

---

## 5. Memory, thermal & soak — 3 points (Track B max 1)

| Level | Points | Descriptor |
|---|---:|---|
| **Exemplary** | 3 | Track A: records process RSS before/after (VmRSS), temperature from a named thermal-zone path (or explains why unavailable), and soak observations. A soak of ≥ 30 minutes (or a shorter soak with the duration stated) is split into three blocks with block means, drift percent, and temperature change; failures/reboots/dropped frames recorded. Memory change reported in kB. A drift conclusion is evidence-based (for example +4.5% block drift and +15.8 °C in the illustrative example — but a student's own numbers). Track B: host repeated-run timing/RSS observations plus a complete board soak plan (duration, log fields, thermal-zone path, block criteria), clearly labelled as plan/host. |
| **Proficient** | 2 | Track A: memory and temperature recorded with a short soak (e.g. 5–15 minutes), block analysis present but thin, or RSS/temperature missing one of the two. Track B is capped at 1. |
| **Developing** | 1 | Only one of memory/temperature/soak is present, or observations are anecdotal without numbers; Track B plan is generic without fields or criteria. |
| **Beginning** | 0 | No memory, thermal, or soak evidence or plan; or fabricated values; or claims a 30-minute soak that was not run. |

**Observable checks:** read `benchmark_summary.json` memory/thermal/soak keys; check `THERMAL`/`MEMORY` lines in `benchmark_log.txt`; verify soak duration and block count; check drift arithmetic; for Track B, confirm the plan names duration, thermal-zone path, and block analysis.

**Track B:** grade the host observations + board plan, then cap at **1**. The cap reflects
that on-device memory/thermal/soak evidence is absent.

---

## 6. Report, failure log & Tools used — 3 points

| Level | Points | Descriptor |
|---|---:|---|
| **Exemplary** | 3 | `report.md` is 400–600 words (excluding headings/tables/code) and covers track, hardware/host, correctness, latency protocol and metrics with units, memory/thermal/soak (or plan), pipeline budget, and failure-log highlights. `failure_log.md` has at least three structured entries (stage, symptom, hypothesis, check, result, fix/next step, evidence) with specific observable checks. A **Tools used** section discloses libraries, external code/datasets with licences, and any AI assistant use (or states none). Claims match the data and caveats are explicit. |
| **Proficient** | 2 | Report is 400–600 words and covers most sections, with one gap: one required section thin, failure log has three entries but one is generic, Tools used present but vague, or a minor inconsistency with the JSON. |
| **Developing** | 1 | Report outside 400–600 words or missing multiple sections; fewer than three failure-log entries or entries lack checks/evidence; Tools used missing or boilerplate; claims overreach the evidence. |
| **Beginning** | 0–1 | No report, or report is a data dump without interpretation; no failure log; no Tools used disclosure; fabricated or unlabelled results; AI-generated text not understood on questioning. |

**Observable checks:** count words excluding headings/tables/code; grep for “Tools used”; read three failure entries and check each has a check and evidence; confirm report numbers match JSON and logs; confirm track caveats are stated.

---

## Score summary

| Criterion | Track A max | Track B max |
|---|---:|---:|
| 1. Evidence package & provenance | 3 | 3 |
| 2. Prediction verification | 4 | 2 |
| 3. Benchmark protocol & metrics | 4 | 2 |
| 4. Pipeline stages & budget | 3 | 2 |
| 5. Memory, thermal & soak | 3 | 1 |
| 6. Report, failure log & Tools used | 3 | 3 |
| **Total** | **20** | **13** |

Grade the descriptors first, apply the Track B caps per criterion, then sum. Record per
criterion: level, raw points, cap applied, final points, and one line of evidence
(file/line) for the grade. Return the rubric with the marked submission.
