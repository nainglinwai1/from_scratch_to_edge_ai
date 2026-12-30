# Week 12 Exercises

Three short, formative exercises for the capstone studio. Each notebook states its
goal, time estimate, what to submit, and a self-check. Fully executed solutions
live in [`solutions/`](solutions/).

| # | Notebook | Goal | Time | What to submit |
|---|---|---|---|---|
| 1 | `exercise_1_capstone_scoping_risk_register.ipynb` | Complete a scope canvas with a measurable success metric; implement memory/frame/latency budget functions; build and score a risk register; build a milestone plan with exit criteria | ~25 min | Completed TODO cells and the Task 5 feasibility verdict |
| 2 | `exercise_2_benchmark_log_analysis.ipynb` | Analyze the provided `SYNTHETIC-PRACTICE` benchmark CSV; compute mean/P50/P95/P99, FPS, accuracy delta in pp, memory/thermal summaries; generate a Markdown report section | ~25 min | Completed functions, printed tables, generated report section, Task 7 answers |
| 3 | `exercise_3_demo_readiness_peer_review.ipynb` | Fill a 12-item pre-flight checklist; compute a weighted readiness score; write a structured peer review of a sample demo; self-assess against the 50-point rubric; write a fallback plan | ~25 min | Completed checklist, readiness score, peer review, self-assessment, fallback plan, Task 6 reflection |

Total: about 75 minutes of guided practice. Exercises are formative; solutions are
provided after an attempt.

Solutions (fully executed with visible outputs):

- `solutions/exercise_1_capstone_scoping_risk_register_solution.ipynb`
- `solutions/exercise_2_benchmark_log_analysis_solution.ipynb`
- `solutions/exercise_3_demo_readiness_peer_review_solution.ipynb`

The solutions mirror the student notebooks with the TODOs completed. Attempt each
exercise before opening its solution.

## Setup

```bash
cd modules/week-12-capstone-showcase
python -m pip install -r requirements.txt
```

- Exercise 1 needs only Python.
- Exercise 2 needs pandas and NumPy and reads `data/practice_benchmark_log.csv` and
  `data/practice_accuracy_summary.csv`.
- Exercise 3 needs only Python.

No board, GPU, or downloads are needed. The notebooks work from `exercises/` or from
the module root; no absolute paths are hard-coded.

## Data provenance

`data/practice_benchmark_log.csv` (20 warm-up + 240 timed rows, 480 s soak) and
`data/practice_accuracy_summary.csv` (1,000-image rows) are **synthetic practice
data**, tagged `SYNTHETIC-PRACTICE` in every row. They are generated deterministically
by `data/generate_practice_data.py` (seed 2026):

```bash
python exercises/data/generate_practice_data.py
```

They are **not** LicheeRV Nano measurements and **not** the Demo 2 log; they are a
separate practice set so the exercise calculations are your own.

## Submission instructions

1. Work in your own copy of each student notebook (keep the task text).
2. Complete every cell marked `TODO`, run the notebook top to bottom, and save the
   outputs you want graded in the `.ipynb` file.
3. Replace the `*Your answer:* TODO` placeholders with full sentences; name units
   (ms, percentage points, MiB, °C) and conditions (split, evidence label).
4. Submit the executed `.ipynb` file(s) as instructed by your instructor (for example
   `exercise_1_<yourname>.ipynb`). Do not submit the solution notebooks.
5. Individual work is expected; discussion of concepts is fine, but the code and
   written answers must be your own. Include a short "Tools used" note if you used an
   AI assistant as a tutor.

## Self-check summaries

Use the checklist at the end of each notebook; the key checks are:

**Exercise 1 — Scoping and feasibility**

- `SCOPE_CANVAS` has no `TODO` remaining; the success metric names a metric, a split,
  a condition, and an evidence level.
- `weight_bytes(105_866, 32)` returns 423,464; `weight_bytes(1_250_000, 8)` returns
  1,250,000; `frame_bytes(224, 224, 3, 1)` returns 150,528; `frame_bytes(224, 224, 3,
  4)` returns 602,112; `latency_budget_ms(30)` is about 33.33; `fps_from_latency(25.0)`
  is 40.0.
- `validate_risks` returns `[]` with at least six risks; scores are likelihood ×
  impact; bands follow Low 1–6, Medium 7–12, High 13–25; the table is sorted by score
  descending.
- `validate_plan` returns `[]` with proposal, checkpoint, final artifact, report, and
  demo milestones (at least five total), valid dependencies, and observable exit
  criteria.
- Task 5 verdict names the budget numbers, the top risk with mitigation, and a
  cut/fallback.

**Exercise 2 — Benchmark log analysis**

- Task 1 assertions pass: 20 warm-up, 240 timed, all labels `SYNTHETIC-PRACTICE`.
- Inference: mean 24.588 ms, P50 24.404, P95 25.512, P99 29.635, FPS 40.67.
- End-to-end: mean 30.756 ms, P50 30.579, P95 32.157, P99 35.860, FPS 32.51.
- Accuracy: 94.20% (942/1,000) vs 93.70% (937/1,000); delta −0.50 pp; relative
  −0.53%; 5 images; one image = 0.10 pp.
- Memory/thermal: max RSS 73.2 MiB (28.6% of 256 MiB); temperature 44.4 →
  61.9 °C (+17.5 °C) over 480 s; mean 58.0 °C; max 62.7 °C.
- The generated report section is built from the variables (not hand-typed numbers)
  and contains the evidence banner, protocol, both tables, memory/thermal, and at
  least three limitations.
- Task 7 rewrites the claim with the `SYNTHETIC-PRACTICE` label and does not call it
  a board result.

**Exercise 3 — Demo readiness and peer review**

- `PREFLIGHT` has 12 filled items; `checklist_summary` returns counts and unresolved
  ids; statuses are valid.
- `readiness_score` returns a score out of 100, a band, and the largest weighted-gap
  category; the weights sum to 1.0. For the solution input the score is 75.0
  ("Nearly ready") with `benchmark_evidence` as the largest gap.
- `PEER_REVIEW` has exactly two specific strengths, one improvement tied to a
  criterion, one question, an evidence check, and four valid ratings;
  `review_quality` returns `[]`.
- `SELF_ASSESSMENT` covers all four criteria with a level and evidence;
  `projected_score` returns a total out of 50, a percent, and gaps sorted largest
  first. For the solution input it is 36.5/50 (73.0%).
- `FALLBACK_PLAN` has all six keys and `validate_fallback` returns `[]`.
- Task 6 answers name observable actions.
