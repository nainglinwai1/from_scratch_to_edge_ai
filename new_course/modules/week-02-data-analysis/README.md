# Week 2 — Data Analysis with NumPy, Pandas, and Matplotlib

**Course:** From Scratch to Edge AI (12 weeks)
**Week:** 2 of 12 · **Format:** two 105-minute sessions (fits 90–120 minute slots)
**Audience:** Students who finished Week 1 (Python fundamentals)
**Language:** English

---

## What this week is about

Week 1 taught students to write Python; Week 2 teaches them to use it on messy
data. Students learn NumPy arrays (shape, dtype, reshaping, vectorisation,
statistics, boolean masks, seeded randomness), Pandas tables (loading,
inspecting, selecting, filtering, cleaning, calculated columns, `groupby`), and
Matplotlib (line, scatter, histogram, bar, subplots, saving figures). They apply
the full workflow to one 200-row sensor log and export a cleaned CSV, a summary,
and five figures. The cleaned table and the habits of inspecting, recording
decisions, and stating limitations feed directly into Week 3's classical machine
learning.

> **Takeaway:** Inspect before you compute: arrays carry a shape and a dtype, tables carry missing values and types, and every cleaning decision changes the summary.

## Learning objectives

On finishing this module, students can:

1. **LO1** — Create, inspect, reshape, index, and slice NumPy arrays; explain `shape`, `ndim`, `size`, and `dtype`.
2. **LO2** — Apply vectorised arithmetic, statistical reductions with `axis`, boolean indexing, and seeded random generation in NumPy.
3. **LO3** — Build and inspect Pandas Series and DataFrames from a CSV; select, filter, and sort rows; audit missing values and duplicates.
4. **LO4** — Clean tabular data with a justified missing-value policy, add calculated columns, and summarise with `groupby` and aggregation.
5. **LO5** — Create annotated Matplotlib line, scatter, histogram, and bar charts, including subplots and saved PNG figures.
6. **LO6** — Choose an appropriate chart type for a data question and interpret the plot accurately.
7. **LO7** — Complete an end-to-end sensor-data analysis: load, inspect, clean, compute, plot, and export a cleaned CSV and figures.
8. **LO8** — Communicate analysis decisions, results, and limitations in a short written report with a tools disclosure.

## Session map

| Session | Theme | Main work |
|---|---|---|
| **Session 1** | NumPy and Pandas fundamentals | Arrays, shapes, indexing, vectorisation, `axis`, masks, seeds; loading and cleaning the sensor CSV, calculated columns, `groupby`; Checkpoints 1 and 2; start Exercises 1–2 |
| **Session 2** | Matplotlib and the sensor mini-project | Line, scatter, histogram, bar, subplots, `savefig`, chart choice; end-to-end project with cleaned CSV, summary JSON, four figures plus dashboard; Exercise 3 and assignment briefing |

## Verified reference results

All numbers below were produced by executing `demos/week02_demo_1_numpy_pandas.ipynb`
and `demos/week02_demo_2_visualization_project.ipynb` top to bottom with the
course kernel on **2026-12-30**. Stack: Python 3.12, NumPy 1.26.4, Pandas 3.0.5,
Matplotlib 3.10.9. The machine-readable summary is
`demos/artifacts/analysis_summary.json`; the cleaned table is
`demos/artifacts/cleaned_sensor_data.csv`.

**Dataset:** `demos/data/week2_sensor_dataset.csv` — 200 readings at 15-minute
intervals from 2026-11-01 08:00 to 2026-11-03 09:45 (49.75 hours).

| Quantity | Verified result |
|---|---|
| Raw shape | 200 rows × 6 columns |
| Missing cells | 56 total: Temperature 22, Pressure 11, Voltage 23; Current 0, Power 0 |
| Rows with any missing value | 53 (50 rows with one missing cell, 3 with two) |
| Raw rows per day | 64 / 96 / 40 (day 3 ends at 09:45, so it is a partial day) |
| Duplicate rows / timestamps | 0 / 0 |
| `dropna()` policy | 147 rows kept (73.5%) |
| `ffill()` policy | 200 rows; Temperature mean 27.32 °C, median 27.34 °C |
| Clean Temperature | mean 27.21 °C, median 27.43 °C, min 20.07 °C, max 34.78 °C, sample std 4.17 °C |
| Clean Temperature filters | ≥ 30 °C: 41 readings (mean 32.45 °C); < 25 °C: 50 readings (mean 22.49 °C) |
| Raw Temperature filters | ≥ 30 °C: 49 readings (mean 32.47 °C); < 25 °C: 61 readings |
| `Power_Calculated` vs recorded `Power` | max absolute difference 0.005 W; mean 0.0023 W |
| Clean `Resistance` | mean 8.90 Ω, median 7.16 Ω, range 3.95–23.49 Ω |
| Clean Power | mean 20.02 W, median 19.55 W, range 6.11–36.73 W |
| Correlations (clean) | Current–Power 0.998; Voltage–Current −0.032; Temperature–Pressure 0.023 |
| `groupby("Day")` | 2026-11-01: 48 rows, temp mean 27.15 °C, power mean 20.64 W; 2026-11-02: 72 rows, 27.56 °C, 19.30 W; 2026-11-03: 27 rows, 26.40 °C, 20.84 W |

**Artifacts** in `demos/artifacts/`: `cleaned_sensor_data.csv` (147 rows × 8
columns), `analysis_summary.json`, and five figures:
`fig1_temperature_timeseries.png`, `fig2_voltage_current_scatter.png`,
`fig3_power_histogram.png`, `fig4_mean_power_by_day.png`,
`fig5_sensor_dashboard.png`, plus `matplotlib_basics_subplots.png`.

**Reproduce:** run the two demo notebooks from `demos/` with the module
environment. The random-number example uses `SEED = 42`; no network access is
needed.

## Module contents

| Path | Contents |
|---|---|
| `instructor-guide.md` | Minute-by-minute plans, LO→evidence map, teaching notes, troubleshooting, assessment summary |
| `lessons/session-1.md`, `lessons/session-2.md` | Complete written lessons with worked arithmetic, code, check-your-understanding items, misconceptions |
| `scripts/video-session-1.md`, `scripts/video-session-2.md` | Word-for-word recording scripts with timestamps, demo cues, pauses, and break |
| `slides/session-1.md`, `slides/session-2.md` | Marp decks (27 slides each) with speaker notes; shared theme in `slides/theme.css` |
| `slides/export/` | Generated HTML and PPTX exports (Marp CLI 4.2.3) |
| `demos/` | Two executed demo notebooks, dataset copy in `demos/data/`, artifacts in `demos/artifacts/` |
| `exercises/` | Three student notebooks (NumPy, Pandas, Visualization) and fully executed solutions |
| `examples/real-world-case-study.md` | Original illustrative composite case study on rooftop telemetry |
| `quiz/quiz.md`, `quiz/answer-key.md` | 30-point quiz and annotated answer key with LO map |
| `assignment/assignment.md`, `assignment/rubric.md` | Sensor Station Data Analysis Report (20 points) and five-criterion rubric |
| `references.md` | 21 annotated, verified sources |

## Setup

```bash
cd modules/week-02-data-analysis
python -m pip install -r requirements.txt
jupyter lab demos/week02_demo_1_numpy_pandas.ipynb
```

The dataset is shipped at `demos/data/week2_sensor_dataset.csv` and is loaded
through relative paths. No downloads are required. The notebooks declare the
`coursevenv` kernel in their metadata; select your own environment's kernel if
it has a different name.

## Assessment

- **Exercises** (formative, ~75 minutes total): Exercise 1 (NumPy, ~20 min),
  Exercise 2 (Pandas, ~25 min), Exercise 3 (Matplotlib, ~30 min); solutions
  provided.
- **Quiz** (30 points, 30 minutes, closed-book): 10 MCQ × 1, 5 short answer × 2,
  2 applied problems × 5.
- **Assignment** (20 points): Sensor Station Data Analysis Report — audit and
  cleaning decisions (4), NumPy & Pandas computations (5), figures (5), report
  and interpretation (4), reproducibility/disclosure/self-check (2). Rubric in
  `assignment/rubric.md`.

## Status

Independently reviewed and **approved with minor revisions** (2026-12-30; see `new_course/review/week-02-quality-review.md`); all findings and residual editorial items are closed. Published in the course repository and on the course portal: https://nainglinwai1.github.io/from_scratch_to_edge_ai/
