# Week 10 exercises

Three formative exercises for **Week 10 — Running Inference on the LicheeRV Nano**.
Student notebooks contain prompts and `TODO` markers with **zero saved outputs**;
fully executed solutions live in `solutions/`.

| # | Notebook | Focus | Time | Submit |
|---|---|---|---:|---|
| 1 | `exercise_1_preprocessing_parity.ipynb` | Implement the TinyCNN preprocessing contract, audit parity with the camera-style path, and measure how six preprocessing variants change accuracy on 200 held-out frames. | 35–45 min | Executed notebook (or PDF) |
| 2 | `exercise_2_latency_budget.ipynb` | Parse the illustrative board log, compute mean/P50/P95/P99/FPS, compare with 25/30/60 fps budgets, detect thermal drift, and fit a five-stage pipeline into a 25 fps budget. | 30–40 min | Executed notebook (or PDF) |
| 3 | `exercise_3_bringup_troubleshooting.ipynb` | Order 13 bring-up steps, match 12 symptoms to cause/fix/stage, implement `triage()`, build an evidence checklist, and write an escalation note. | 35–45 min | Executed notebook (or PDF) |

Solutions:

- `solutions/exercise_1_preprocessing_parity_solution.ipynb`
- `solutions/exercise_2_latency_budget_solution.ipynb`
- `solutions/exercise_3_bringup_troubleshooting_solution.ipynb`

All three exercises are host-executable; Exercise 3 needs no artifacts. Exercise 1
reads `../demos/artifacts/sample_frames/` and `../demos/artifacts/tinycnn_fp32.onnx`;
Exercise 2 reads `../demos/board/sample_board_log.txt` via `../demos/week10_support.py`.
Run them from `exercises/` (or the module root); the setup cells locate `demos/`.

## Reference solution results

- **Exercise 1:** parity max abs diff 0.0 across 200 frames; correct contract 199/200 =
  99.50%; variants 98.00% (raw), 96.00% (`/255` only), 74.00% (0.5/0.5), 10.50%
  (transpose), 40.50% (horizontal flip); one misclassified frame: index 18, label 3,
  pred 8.
- **Exercise 2:** 300 timed runs after 20 warm-up; mean 2.8014 ms, P50 2.7822, P95
  2.9634, P99 3.4353, FPS(mean) 356.96; 25 fps utilisation 7.00%, 30 fps 8.40%, 60 fps
  16.81%; block means 2.7483 / 2.7837 / 2.8723 ms (+4.51%); temperature 41.6 → 57.4 °C
  (+15.8 °C); drift flag true; five-stage pipeline 19.50 ms = 48.8% of 40 ms at 25 fps,
  max serial 51.3 fps; misses 60 fps by 2.83 ms; doubles inference to 22.30 ms and
  still fits 25 fps.
- **Exercise 3:** 13-step order passes all 14 precedence checks; 12 symptom mappings use
  each cause and fix once; `triage()` raises `KeyError` on an unknown key; 12-item
  checklist with observable evidence; escalation note for TPU/ION contention.

All numbers above come from the executed solution notebooks.

## Self-check (common)

- [ ] Ran every cell top to bottom with no errors; outputs visible.
- [ ] Labels simulated/host/illustrative data where relevant.
- [ ] Did not claim board measurements that were not performed.
- [ ] Used units (ms, %, fps, pp) and stated where a number came from.

## Submission

Submit the executed notebook or a PDF export per exercise. For Exercise 3, the
structured answers in code cells are graded; prose alone is not sufficient. The
module assignment (`assignment/assignment.md`) is separate and has its own rubric.
