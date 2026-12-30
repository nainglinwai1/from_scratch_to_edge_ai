# Week 10 Assignment — On-device inference and benchmark report

**Course:** From Scratch to Edge AI (12 weeks)
**Week:** 10 of 12
**Points:** 20
**Work mode:** Individual
**Estimated time:** 3–4 hours
**Due:** Before Week 11, Session 1
**Submission:** One zip containing the `week10_submission/` folder described below

---

## 1. Purpose

The purpose of this assignment is to produce an evidence package that answers a single
engineering question: **does the Week 9 TinyCNN INT8 `.cvimodel` run correctly and
predictably on the LicheeRV Nano, and what does its latency, memory, and thermal
behaviour look like under a stated protocol?**

You will run or plan the board workflow from Session 1, verify predictions on a held-out
subset, benchmark inference with warm-up and repeated runs, time the pipeline stages,
and record memory, thermal, and soak observations. The package must be honest about what
was measured on hardware and what was simulated.

## 2. Scenario and tracks

You are deploying `tinycnn_cv181x_int8.cvimodel` (111,984 bytes; Week 9 verified package)
on the LicheeRV Nano (SG2002, CV18xx NPU path). The model expects FP32
`(1, 1, 28, 28)` inputs normalized with `(p/255 - 0.1307)/0.3081` and returns ten raw
logits.

Choose **one** track and state it in `README.md`, `benchmark_summary.json`, and
`report.md`:

- **Track A — On-device (LicheeRV Nano required).** Run the shipped runner on the board,
  verify predictions on a held-out subset, benchmark with warm-up and at least 300 timed
  runs, time pipeline stages, and record memory/thermal/soak observations. This track
  can earn the full 20 points.
- **Track B — Instructor-approved host simulator + board plan (no board).** Use Demo 1
  and Demo 2 on the host, produce the same analysis structure with **clearly labelled
  non-board results**, and write a precise board execution plan (exact commands, expected
  log lines, evidence to capture, troubleshooting). Track B is capped at **13/20** by the
  rubric because on-device evidence is missing. You must obtain instructor approval to
  use Track B; it is intended for students without access to hardware, not as a shortcut.

**Never mix tracks silently.** A Track B result must never be described as on-device, and
the illustrative `sample_board_log.txt` must never be presented as your own measurement.

## 3. Learning objectives assessed

| LO | How this assignment assesses it |
|---|---|
| **LO1** | Record board revision/variant or the planned hardware, and follow/plan a safe bring-up order. |
| **LO2** | Run or specify the `cviruntime` lifecycle and the runner invocation; record the model/tensor contract. |
| **LO3** | Verify the input contract and preprocessing parity; explain any prediction disagreement. |
| **LO4** | Benchmark with warm-up, ≥ 300 timed runs, batch 1; report mean/P50/P95/P99 and FPS. |
| **LO5** | Record memory, temperature, and soak/drift observations (Track B: plan and host proxy, clearly labelled). |
| **LO6** | State the intended capture path and pixel format, or document why it is unverified. |
| **LO7** | Maintain a failure log with symptom, hypothesis, check, result, and fix. |
| **LO8** | Produce a 400–600-word report with a Tools used disclosure and honest provenance labels. |

## 4. What you will submit

Create this folder (names matter; the grader will look for these paths):

```text
week10_submission/
├── README.md                    # track, hardware/image details, how to reproduce
├── prediction_log.txt           # runner PRED lines (Track A) or host/simulated predictions (Track B)
├── prediction_summary.json      # subset size, correct, accuracy_percent, misclassified list
├── benchmark_log.txt            # BENCH/RUN/THERMAL/MEMORY lines (or labelled simulator log)
├── benchmark_summary.json       # protocol, mean/P50/P95/P99, FPS, memory, thermal, drift
├── pipeline_stages.json         # stage means, target fps, period, total, utilisation, headroom
├── failure_log.md               # at least 3 structured entries
├── models/
│   ├── tinycnn_cv181x_int8.cvimodel   # or a README noting the path + size + SHA-256
│   └── model_info.md            # size, hash, tensor contract, source (Week 9)
└── report.md                    # 400–600 words, includes Tools used
```

A starter `benchmark_summary.json` schema:

```json
{
  "track": "A_on_device or B_host_plus_plan",
  "hardware_or_host": "board revision/variant/image or host CPU description",
  "model": {"file": "tinycnn_cv181x_int8.cvimodel", "bytes": 111984, "sha256": "..."},
  "protocol": {"warmup_runs": 20, "timed_runs": 300, "batch": 1, "timed_region": "CVI_NN_Forward only"},
  "latency_ms": {"mean": 0.0, "p50": 0.0, "p95": 0.0, "p99": 0.0},
  "fps": {"from_mean": 0.0, "from_p50": 0.0},
  "frame_budget": {"target_fps": 30, "period_ms": 33.33, "mean_utilisation_percent": 0.0, "p95_fits": true},
  "memory": {"rss_first_kb": 0, "rss_last_kb": 0, "note": "..."},
  "thermal": {"first_c": 0.0, "last_c": 0.0, "thermal_zone_path": "...", "drift_evidence": "..."},
  "soak": {"duration_min": 0, "blocks_ms": [0, 0, 0], "drift_percent": 0.0, "failures": "..."},
  "provenance": "all numbers measured on board OR host simulator/illustrative, clearly labelled"
}
```

Fill every field with either a measured value or an explicit `null` plus a reason in
`report.md`. Do not leave placeholder zeros that look like measurements: use `null` for
unmeasured fields and explain. Track B values must be labelled `host_simulator` or
`illustrative_template` in the JSON (for example a `"provenance"` field).

## 5. Tasks

**Step 1 — Choose and document the track.**
State Track A or B in `README.md`. For Track A, record PCB revision (70405 = 0.5 TOPS),
variant, image name/date, OS build, model SHA-256, and whether the stock boot demo was
disabled. For Track B, record the host CPU, Python/ORT/OpenCV versions, and the
instructor approval note.

**Step 2 — Prepare assets and contract.**
Place or reference the INT8 cvimodel (111,984 bytes) and confirm the runtime tensor
contract (`INPUT`: FP32, count 784, `[1,1,28,28]`; `OUTPUT`: `logits_Gemm_f32`, FP32,
count 10, `[1,10,1,1]`; the ONNX output was `logits` `[1,10]`). Generate
or use the 200 raw inputs from `demos/board/sample_inputs/` (3,136 bytes each). Record
the SHA-256 of the model and note the input source.

**Step 3 — Verify predictions on a held-out subset.**
Use at least **100** frames (200 recommended, matching the shipped MNIST test indices
0–199). Track A: run `run_subset.sh` with the runner and a manifest; keep the `PRED`
lines. Track B: run the host ONNX model (Demo 1) on the same frames and label the result
host-simulator. Compute `correct/total` and accuracy to two decimals; list every
misclassified frame (index, label, prediction). Compare with the Week 9 reference
(simulator 97.75% vs 97.80% on 2,000 images; 99.5% normalized vs 94.5% raw on the first
200) and with Demo 1's host 199/200 = 99.50%. Explain any difference you observe; do not
tune the model before checking the input contract.

**Step 4 — Benchmark inference latency.**
Use **20 warm-up runs and at least 300 timed runs**, batch 1, timing only the inference
call (`CVI_NN_Forward` on the board; `sess.run` on the host). Save the log. Compute mean,
P50, P95, P99, and FPS from mean and P50. State the timing region and whether
preprocessing is included. Check P95 against a 30 fps frame period (33.33 ms) and, if
relevant, 60 fps (16.67 ms).

**Step 5 — Record memory, thermal, and soak observations.**
Track A: record RSS (VmRSS), temperature from a named thermal zone (or state why it is
unavailable), and soak behaviour. Run the benchmark continuously for at least 30 minutes
if your setup allows; otherwise run a shorter soak and say so. Split the timed series
into three blocks and report block means and drift percent. State failures, reboots, or
dropped frames. Track B: record host RSS/timing drift from a repeated host run and
provide a board soak plan (duration, log fields, thermal-zone path, block analysis
criteria). Label host observations as host.

**Step 6 — Time pipeline stages and compute the budget.**
Measure (Track A) or simulate and label (Track B) at least: capture, preprocessing,
inference, postprocessing, and output. Save means in `pipeline_stages.json` with a
target frame rate (for example 30 fps), period, total serial latency, utilisation,
headroom, maximum serial FPS, and the bottleneck stage. If a stage is not measured, use
`null` and explain; do not pretend an assumed value is measured.

**Step 7 — Keep a failure log.**
Write at least **three** entries in `failure_log.md` using the structure: stage,
symptom, hypothesis, check, result, fix or next step, evidence. Track A: real failures
and resolutions from bring-up/benchmarking (for example credential mismatch, stock demo
holding the TPU, input contract, camera ribbon). Track B: host-path failures (for
example wrong preprocessing, wrong shape, ORT errors) plus planned board risks with the
check you would run.

**Step 8 — Write the report.**
`report.md` must be **400–600 words** (excluding headings, tables, and code). Include:

- track and hardware/host description;
- correctness result and any disagreements;
- latency protocol and metrics, with units;
- memory/thermal/soak observations (or plan, clearly labelled);
- pipeline stage timings and budget conclusion;
- failure-log highlights;
- a **Tools used** section disclosing any AI assistants, libraries, or external code,
  and the licence of any external code/dataset used.

## 6. Tools used disclosure (required)

In `report.md`, include a short section such as:

> **Tools used.** Python 3.12, NumPy 1.26.4, OpenCV 4.6.0, ONNX Runtime 1.20.1,
> Matplotlib 3.10.9; course templates and `week10_support.py` (course material).
> AI assistant: [name/tool] used for [e.g. reviewing preprocessing code / explaining
> quantisation]; all measurements and final text verified by the author.

If you did not use an AI assistant, say so explicitly. Fabricated measurements, copied
`sample_board_log.txt` values presented as your own, or undisclosed AI-generated work
are academic-integrity violations (see `docs/assessment-plan.md` §5). You may be asked
to explain any line of code or rerun the benchmark live.

## 7. Submission

Zip the `week10_submission/` folder (do not include virtual environments, large logs
beyond what is needed, or `__pycache__`). Submit before Week 11, Session 1. Ensure the
zip opens cleanly and the JSON files parse.

## 8. Self-check

- [ ] `README.md` states the track, and every result matches that track (no silent
      host/board mixing).
- [ ] Model size/SHA-256 recorded; input contract stated; 3,136-byte inputs verified.
- [ ] ≥ 100 held-out frames evaluated; `correct/total` and accuracy printed; errors listed.
- [ ] Benchmark has 20 warm-up and ≥ 300 timed runs; mean/P50/P95/P99 and FPS shown with units.
- [ ] Memory/thermal/soak section states what was measured and what was not; Track B plan included.
- [ ] `pipeline_stages.json` has stage means (or nulls with reasons) and a budget calculation.
- [ ] `failure_log.md` has ≥ 3 structured entries.
- [ ] `report.md` is 400–600 words and includes the Tools used disclosure.
- [ ] `benchmark_summary.json` parses and contains no unmarked placeholders.

## 9. Grading

The 20-point rubric is in `assignment/rubric.md`. Track A can earn all 20 points; Track B
is capped at 13/20 because the on-device evidence (predictions, latency, memory/thermal/
soak) is simulated or planned. See the rubric for the per-criterion caps and observable
checks.
