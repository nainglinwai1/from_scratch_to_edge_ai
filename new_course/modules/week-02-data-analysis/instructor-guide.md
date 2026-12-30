# Week 2 Instructor Guide — Data Analysis with NumPy, Pandas, and Matplotlib

**Course:** From Scratch to Edge AI
**Week:** 2 of 12
**Format:** 2 sessions × 105 minutes (planned for 90–120 min slots)
**Audience:** Students who completed Week 1 (Python variables, lists, dictionaries, loops, functions). No prior NumPy, Pandas, or Matplotlib.
**Hardware needed this week:** A laptop (CPU is sufficient) or Google Colab. No LicheeRV Nano board is required.
**Primary demo files:** `demos/week02_demo_1_numpy_pandas.ipynb`, `demos/week02_demo_2_visualization_project.ipynb`
**Reference run:** `demos/artifacts/analysis_summary.json`; `demos/artifacts/cleaned_sensor_data.csv`
**Verified stack:** Python 3.12, NumPy 1.26.4, Pandas 3.0.5, Matplotlib 3.10.9

---

## 1. At a glance

| Item | Detail |
|---|---|
| Central task | Audit, clean, summarise, plot, and report on a 200-row sensor log |
| Dataset | `demos/data/week2_sensor_dataset.csv`: 200 rows × 6 columns, 15-minute readings from 2026-11-01 08:00 to 2026-11-03 09:45 (49.75 h) |
| Missingness | 56 missing cells in 53 rows (Temperature 22, Pressure 11, Voltage 23; Current and Power complete); 0 duplicates |
| Cleaning reference | `dropna()` keeps 147 rows (73.5%); `ffill()` keeps 200 rows and moves the Temperature mean 27.21 → 27.32 °C |
| Clean Temperature | mean 27.21 °C, median 27.43 °C, min 20.07 °C, max 34.78 °C, sample std 4.17 °C; 41 readings ≥ 30 °C (mean 32.45 °C) |
| Power and Resistance | `Power_Calculated` vs recorded `Power`: max 0.005 W, mean 0.0023 W; Resistance mean 8.90 Ω, median 7.16 Ω, range 3.95–23.49 Ω |
| Correlations (clean) | Current–Power 0.998; Voltage–Current −0.032; Temperature–Pressure 0.023 |
| Daily summary | Raw rows 64 / 96 / 40 (day 3 ends 09:45); cleaned 48 / 72 / 27 (day 3 has the highest missing share, 32.5%); Temperature means 27.15 / 27.56 / 26.40 °C; Power means 20.64 / 19.30 / 20.84 W |
| Key tools | `np.array`, `reshape`, `mean`/`median`/`std(ddof=1)`, boolean masks, `default_rng`; `pd.read_csv`, `isna`, `dropna`, `ffill`, `groupby`, `to_datetime`, `to_csv`; `plt.subplots`, `plot`, `scatter`, `hist`, `bar`, `savefig` |
| Assessment evidence | Exercises 1–3, quiz (30 points), assignment (20 points) |
| Bridge | Week 3 uses the cleaned table as features and labels; the habits of auditing, recording decisions, and stating limits carry forward |

### The one-sentence takeaway

> Inspect before you compute: arrays carry a shape and a dtype, tables carry missing values and types, and every cleaning decision changes the summary.

Repeat this sentence at the start and end of both sessions. Every demo, checkpoint, and exercise should connect back to it.

---

## 2. Learning objectives and evidence

By the end of Week 2, students should be able to:

| # | Objective | Evidence in module | Instructor checks for |
|---|---|---|---|
| LO1 | Create, inspect, reshape, index, and slice NumPy arrays; explain `shape`, `ndim`, `size`, `dtype` | Lesson 1 §2.1–2.4; Demo 1 §1; Exercise 1 Tasks 1–3; Quiz A1, B1, C1 | Correct `(3, 4)` metadata; reshape preserves 12 elements; row/column indexing with a comma |
| LO2 | Apply vectorised arithmetic, statistics with `axis`, boolean indexing, and seeded random generation | Lesson 1 §2.5–2.8; Demo 1; Exercise 1 Tasks 4–8; Quiz A2–A5, B2, C1 | No Python loop for element-wise math; `axis=0` vs `axis=1`; parentheses with `&`; `default_rng(42)` reproducibility |
| LO3 | Build and inspect Series/DataFrames from a CSV; select, filter, sort; audit missing values and duplicates | Lesson 1 §3.1–3.5; Demo 1 §2; Exercise 2 Tasks 1–4; Quiz A6–A8, B3, C2 | `df["col"]` vs `df[["col"]]`; shape (200, 6); 56 missing cells in 53 rows; 0 duplicates; `.loc` inclusive |
| LO4 | Clean with a justified missing-value policy, add calculated columns, and summarise with `groupby` | Lesson 1 §3.5–3.7; Demo 1; Exercise 2 Tasks 3–6; Quiz A9, B3, B4, C2 | Compares at least two policies; states cost; 147 vs 200 rows; Power check 0.005 W; groupby counts and unequal sizes |
| LO5 | Create annotated line, scatter, histogram, and bar charts, subplots, and saved PNGs | Lesson 2 §2.1–2.9; Demo 2; Exercise 3; Quiz A10, B5, C2(d); assignment figures | Title + both axes with units; correct chart type; save before `show`; five PNGs in `figures/` |
| LO6 | Choose a chart for a data question and interpret it accurately | Lesson 2 §2.10, §3.7; Exercise 3 reflection; Quiz A10, B5; assignment interpretation | Histogram for distribution, line for time, scatter for relationship, bar for groups; correlation ≠ causation; unequal n caveat |
| LO7 | Complete the end-to-end analysis: load, inspect, clean, compute, plot, export | Lesson 2 §3; Demo 2; Exercise 3; assignment end-to-end package | Reloaded CSV is (147, 8); `analysis_summary.json`; all five PNGs exist; report numbers match artifacts |
| LO8 | Communicate decisions, results, and limitations in a short report with a tools disclosure | Lesson 2 §3.7; assignment report; rubric Criterion 4 | 400–600 words; cleaning decision and cost; two specific findings; two limitations; "Tools used" |

A student who only runs the demo notebook has not met the objectives. Ask them to explain *why* a cleaning rule was chosen, why a chart type fits a question, and what a figure does not show.

---

## 3. Session 1 plan (105 minutes) — NumPy and Pandas fundamentals

| Time | Section | Content | Instructor action | Materials |
|---|---|---|---|---|
| 0:00–0:05 | 1. Welcome and roadmap | Week 1 → Week 2 → Week 3; the three libraries; the 200-row sensor log; break at 0:40 | Show slides 1–3; state the takeaway sentence; confirm students can open the demo notebook | Slides 1–3 |
| 0:05–0:33 | 2. NumPy fundamentals | Arrays and dtypes, shape/reshape, indexing, vectorisation, statistics and `axis`, boolean masks, seeded random draws, the `np.genfromtxt` bridge | Work slides 4–11; call out the arithmetic; pause for predictions; run Demo 1 §1 alongside | Slides 4–11; Demo 1 |
| 0:33–0:40 | 3. Checkpoint 1 and answers | `arange(24).reshape(4, -1)`, mask mean, band expression, seed reproducibility | Hold a 4-minute timer; then work slides 12–13 with arithmetic | Slides 12–13 |
| 0:40–0:50 | Break | — | — | — |
| 0:50–1:18 | 4. Pandas fundamentals | Series/DataFrame, loading and inspecting, selecting, filtering and sorting, missing values (56 cells / 53 rows), dates, calculated columns, `groupby` | Work slides 14–21; run Demo 1 §2; use the 36.34 W row to teach clean-before-filter; show `dropna` vs `ffill` | Slides 14–21; Demo 1 |
| 1:18–1:26 | 5. Checkpoint 2 and answers | 147 rows; raw vs clean mean; expressions; clean top Power; ffill mean | Hold a 5-minute timer; then work slides 22–23 | Slides 22–23 |
| 1:26–1:31 | 6. Common misconceptions | Array semantics, reshape order, axis direction, `dropna` rows, pandas vs NumPy NaN/ddof, clean-before-filter | Correct the six items on slide 24; ask which surprised them | Slide 24 |
| 1:31–1:38 | 7. Guided practice | Start Exercise 1 (NumPy) and Exercise 2 (Pandas) | Circulate; point to dataset path and self-check; do not project solutions | Slide 25; Exercises 1–2 |
| 1:38–1:45 | 8. Wrap-up and homework | Key numbers; homework; Session 2 preview | Summarise slides 26–27; assign Demo 1 re-run, Exercises 1–2, two-sentence cleaning defence | Slides 26–27 |

### Session 1 teaching notes

- **Start with the audit, not the syntax.** Ask: "If a CSV has 200 rows and 56
  missing cells, how many rows can you use?" Let students guess before showing
  that the missing cells sit in 53 rows, leaving 147 complete rows. This makes
  the dataset concrete from minute five.
- **Predict before revealing.** On slide 5 ask for the dtype of an integer list;
  on slide 6 ask what `-1` must be; on slide 9 ask which axis returns four
  numbers; on slide 10 ask what the mask selects. The pauses are in the script
  and slides.
- **Say "axis zero collapses rows" every time.** Students who memorise "axis
  zero is columns" get the direction backwards. Draw arrows from the rows into a
  single mean per column.
- **Separate `ddof` explicitly.** NumPy `std()` defaults to 0; pandas
  `Series.std()` defaults to 1. On the four-voltage example the two differ by
  `sqrt(4/3) ≈ 1.155` (0.1139 vs 0.1315 V). The module calls sample std
  (`ddof=1`) "sample std" and states it in tables.
- **Pandas 3.0 facts.** `Timestamp` loads as `str`; `fillna(method="ffill")`
  raises `TypeError` — use `.ffill()`. Copy-on-write means assigning a column to
  a slice can fail or warn; use `clean = df.dropna().copy()` before adding
  columns. These are verified on the pinned stack.
- **The 36.34 W row is the best teaching prop in the session.** It has the
  second-highest raw Power and a missing Voltage. It appears in raw sorts and
  disappears after cleaning. Use it to make "clean first, then filter/sort" stick.
- **Do not declare `dropna()` the only correct answer.** The lesson presents
  both policies and their costs. The project chooses drop because of the
  per-row power check and to avoid inventing values; students may defend a fill in the
  assignment if they state its cost.
- **Keep Exercise 2 for after the break.** Students who have just seen
  `groupby` can complete it in the practice segment; those who start early can
  work ahead.
- **Optional live demo.** Run Demo 1 §1 after slide 5 and §2 after slide 15, or
  run the whole notebook at the start as a preview. The script assumes slide
  narration with short demo cut-ins; do not read code line by line.

---

## 4. Session 2 plan (105 minutes) — Matplotlib and the mini-project

| Time | Section | Content | Instructor action | Materials |
|---|---|---|---|---|
| 0:00–0:05 | 1. Welcome and recap | 200 → 147 rows; 27.19 vs 27.21 °C; why figures; break at 0:45 | Show slides 1–3; state the takeaway; state the four project questions | Slides 1–3 |
| 0:05–0:38 | 2. Matplotlib fundamentals | Figure/axes, line, labels, size/colour/pixels, scatter, histogram, bar, subplots, saving, chart choice | Work slides 4–13; run Demo 2 §1; use the pixel arithmetic and the misleading-chart list | Slides 4–13; Demo 2 |
| 0:38–0:45 | 3. Checkpoint 3 and answers | Chart choice, correlation interpretation, unequal group sizes | Hold a 3-minute timer; then work slides 14–15 | Slides 14–15 |
| 0:45–0:55 | Break | — | — | — |
| 0:55–1:27 | 4. Mini-project | Brief, workflow, load/inspect, cleaning decision, compute, four figures + dashboard, export, results, pitfalls | Work slides 16–24; run Demo 2 §2; pause at the dashboard and ask what each panel shows; point to `analysis_summary.json` | Slides 16–24; Demo 2; artifacts |
| 1:27–1:37 | 5. Guided lab and assignment briefing | Start Exercise 3; assignment 20-point rubric; self-check; "Tools used" | Circulate for ten minutes; brief the assignment; point to `assignment/rubric.md` | Slide 25; Exercise 3; assignment |
| 1:37–1:41 | 6. Key takeaways | Chart choice, labels, save order, pipeline, canonical numbers | Summarise slide 26; repeat the week takeaway | Slide 26 |
| 1:41–1:45 | 7. Homework and Week 3 preview | Exercise 3, assignment, optional bins experiment; features/labels, train/test split | Assign slide 27; state the due date | Slide 27 |

### Session 2 teaching notes

- **The demo should be live for the project half.** Students should see
  `savefig` run before `show`, the artifact list print, and the reloaded CSV
  shape `(147, 8)`. Pause on the dashboard and ask which panel answers which
  project question.
- **Chart choice is the core concept, not decoration.** Every chart in the
  project maps to one of the four questions. If a student asks "can I use a pie
  chart?", ask what question it answers and what the slices would be.
- **Interpreting the numbers honestly.** The day means (20.64, 19.30, 20.84 W)
  differ by less than 1.6 W, and the day counts are 48, 72, and 27. Students
  often want to say "power dropped on day 2". Ask: "By how much, and how many
  readings is that mean based on?" The correct conclusion is no established day
  effect from three days.
- **The Current–Power correlation 0.998 is partly definitional.** Recorded Power
  is Voltage × Current rounded to 2 decimals; the near-perfect correlation is
  expected. Ask what correlation would look like if Power were measured
  independently.
- **Resistance is unstable at low current.** The minimum current, 0.51 A, gives
  the maximum resistance, 23.49 Ω; the minimum resistance, 3.95 Ω, comes from
  11.82 V at 2.99 A. This is a concrete limitation for the report.
- **Save order and history.** Emphasise `fig.savefig` before `plt.show()`. Also
  remind students to rerun the whole notebook top to bottom before submitting so
  outputs are in cell order.
- **Matplotlib environment warning.** On the build machine, importing Matplotlib
  emits a `UserWarning` about `Axes3D` from a partially duplicated system
  package. It does not affect 2-D plots; the demo and exercise set-ups filter
  that specific message. If students see it, it is harmless; reinstalling a
  clean environment removes it.

---

## 5. Worked examples and canonical arithmetic

Use these derivations on the board; they match the lessons, slides, and demo
outputs.

### 5.1 Missing cells, missing rows, and retained rows

- Missing by column: Temperature 22 + Pressure 11 + Voltage 23 = **56 cells**.
- Rows with missing values: 50 rows with one missing cell + 3 rows with two
  missing cells = **53 rows**; cells = `50 × 1 + 3 × 2 = 56`.
- `dropna()`: `200 − 53 = 147` rows; `147 / 200 = 0.735` → **73.5%** kept,
  26.5% dropped.
- Day counts sum: `48 + 72 + 27 = 147`.

### 5.2 Temperature statistics (147 clean rows)

- Mean: sum of the 147 values = 4000.44; `4000.44 / 147 = 27.2139` → **27.21 °C**.
- Median: middle value of the sorted 147 (the 74th) = **27.43 °C**.
- Range: **20.07–34.78 °C**.
- Sample standard deviation: **4.17 °C** (`ddof=1`); population std
  (`ddof=0`) **4.15 °C**. State which one is used.
- Threshold checks: `Temperature >= 30` selects 41 rows, mean **32.45 °C**;
  `Temperature < 25` selects 50 rows, mean **22.49 °C**. On the raw 200 values,
  the counts are 49 and 61 because the incomplete rows are still present;
  the mean of the raw ≥ 30 group is 32.47 °C.

### 5.3 Power check and Resistance

- `Power_Calculated = Voltage × Current`; recorded `Power` is rounded to two
  decimals. For 12.03 V and 1.70 A: `12.03 × 1.70 = 20.451` → recorded 20.45 W,
  difference 0.001 W. Across the 147 rows the maximum absolute difference is
  **0.005 W** (the maximum rounding error at two decimals) and the mean is
  **0.0023 W**.
- `Resistance = Voltage / Current`: mean **8.90 Ω**, median **7.16 Ω**, range
  **3.95–23.49 Ω**. Maximum at 11.98 V / 0.51 A = 23.49 Ω; minimum at
  11.82 V / 2.99 A = 3.95 Ω.

### 5.4 `dropna()` vs `ffill()`

- `dropna()`: 147 rows; Temperature mean 27.21 °C, median 27.43 °C.
- `ffill()`: 200 rows, 0 missing cells; Temperature mean **27.32 °C**, median
  **27.34 °C**. Filling copies earlier readings into the gaps and shrinks the
  apparent spread; report its cost.

### 5.5 Figure pixels

- Saved pixels = `figsize × dpi`. A 9 × 3.6 inch figure at 150 dpi is
  `9 × 150 = 1350` px wide and `3.6 × 150 = 540` px tall before tight cropping.
  An 8 × 4 inch figure at 200 dpi is 1600 × 800 px.

### 5.6 Axis reductions

- `sensor_matrix` = `[[20, 21, 22, 23], [24, 25, 26, 27], [28, 29, 30, 31]]`:
  `mean(axis=1) = [21.5, 25.5, 29.5]` (per sensor);
  `mean(axis=0) = [24, 25, 26, 27]` (per reading position);
  overall mean = 25.5.
- Check: `(20+21+22+23)/4 = 86/4 = 21.5`; `(20+24+28)/3 = 72/3 = 24.0`.

### 5.7 ddof on four voltages

`actual = [12.2, 12.15, 12.1, 11.9]`: mean 12.0875 V; deviations
`0.1125, 0.0625, 0.0125, −0.1875`; squared sum 0.051875.
Population std = `sqrt(0.051875 / 4) = 0.1139`; sample std =
`sqrt(0.051875 / 3) = 0.1315`. The ratio is `sqrt(4/3) ≈ 1.155`.

---

## 6. Checkpoint answer guide

Full worked answers appear on slides 13, 23, and 15 and in the lesson
"Check your understanding" blocks.

**Checkpoint 1 (Session 1, slides 12–13).**
1. `np.arange(24).reshape(4, -1).shape` = `(4, 6)`; row means 2.5, 8.5, 14.5,
   20.5 (rows 0–5, 6–11, 12–17, 18–23).
2. `v = [11.5, 12.0, 12.5, 11.0]`: mask `[False, True, True, False]`; values
   12.0 and 12.5; mean 12.25.
3. `(temps >= 20) & (temps <= 30)`; parentheses around each comparison.
4. Seed fixes the start state; the calls are in the same order, so the sequence
   repeats. Reusing the same generator advances it.

**Checkpoint 2 (Session 1, slides 22–23).**
1. 147 rows; `147 / 200 = 73.5%`.
2. Raw mean uses 178 non-missing Temperature values; clean mean uses 147
   complete rows; the difference is 0.02 °C.
3. `clean["Resistance"] = clean["Voltage"] / clean["Current"]`;
   `clean["Day"].value_counts()` or `clean.groupby("Day").size()`.
4. 36.73 W at 2026-11-02 15:30:00. The raw 36.34 W row is dropped for missing
   Voltage.
5. Mean rises to 27.32 °C; median falls to 27.34 °C.

**Checkpoint 3 (Session 2, slides 14–15).**
1. Histogram; x-axis Pressure (hPa) in bins, y-axis number of readings.
2. Line plot; x-axis Timestamp, y-axis Power (W).
3. No meaningful linear relationship; it does not prove no relationship of
   another shape and says nothing about causation.
4. Groups are 48 / 72 / 27; the 27-reading mean is less precise; report counts
   and do not over-read small differences.

**Checkpoint 3B (Session 2, lesson).** Drop rows for per-row consistency and to
avoid invented values; the 0.998 Current–Power correlation is partly definitional;
`index=False` prevents an `Unnamed: 0` column; limitations include the 49.75 h
span, unequal day counts, small synthetic data, correlation vs causation, and
resistance at low current.

---

## 7. Demo and lab instructions

### Demo 1 — `demos/week02_demo_1_numpy_pandas.ipynb` (Session 1)

- Run from `demos/`; it loads `data/week2_sensor_dataset.csv` and prints
  `NumPy: 1.26.4`, `Pandas: 3.0.5`.
- Sections: array creation/dtypes → reshape → indexing → vectorisation →
  statistics/`axis` → boolean masks → seeded random draw → `np.genfromtxt` →
  Series/DataFrame → load/inspect → select → filter/sort → missing values →
  dates/new columns → `groupby` → key outputs.
- Verified anchors: 200 × 6; 56 missing / 53 rows; 147 vs 200 rows; 27.21 vs
  27.32 °C; Power check 0.005 W / 0.0023 W; Resistance mean 8.90 Ω; day table
  48/72/27 and 20.64/19.30/20.84 W; `np.genfromtxt` nanmean 27.19, 49 hot rows.
- Runtime measured with kernel start-up: 17.9 s.

### Demo 2 — `demos/week02_demo_2_visualization_project.ipynb` (Session 2)

- Run from `demos/`; it creates `artifacts/`, loads the CSV, and writes
  `cleaned_sensor_data.csv`, `analysis_summary.json`, and six PNGs (five project
  figures plus `matplotlib_basics_subplots.png`).
- Walk the fundamentals section first (line, scatter, histogram, bar, 1×2
  subplots), then the project: audit, `dropna`, compute, four figures, dashboard,
  export, artifact check.
- Verified anchors: `cleaned_sensor_data.csv` shape `(147, 8)`; artifacts list
  includes `analysis_summary.json` (1,226 bytes) and the five figures; the
  dashboard is 2×2 with a shared super-title.
- Runtime measured with kernel start-up: 27.9 s.

### Exercises

- **Exercise 1 (NumPy, ~20 min):** 8 tasks + reflection. Students create arrays,
  reshape `(3, 4)` to `(4, 3)` and `(2, -1)`, index, vectorise, use `axis`,
  mask, draw 12 integers with `default_rng(42)`, and load Temperature via
  `np.genfromtxt`.
- **Exercise 2 (Pandas, ~25 min):** 6 tasks + reflection. Audit (56/53/0),
  compare `dropna` (147) and `ffill` (200, mean 27.32), filter, sort, add
  columns, group by day.
- **Exercise 3 (Matplotlib, ~30 min):** 6 tasks + reflection. Save five PNGs:
  temperature line, Voltage–Current scatter, Power histogram, mean Power by day
  with counts, and a 1×2 subplot grid.
- Run student notebooks from `exercises/`; the setup cell locates
  `../demos/data/week2_sensor_dataset.csv`. Solutions run from
  `exercises/solutions/` and locate `../../demos/data/week2_sensor_dataset.csv`.
  Solution outputs are executed; student notebooks have zero outputs.

---

## 8. Troubleshooting

| Symptom | Likely cause | Fix |
|---|---|---|
| `FileNotFoundError: ... week2_sensor_dataset.csv` | Notebook run from the wrong folder | Run from `demos/` or `exercises/`, or let the setup locator find the file; set `DATA_PATH` if you moved the notebook |
| `ValueError: operands could not be broadcast together with shapes ...` | Arrays have incompatible shapes | Print `.shape`; use same-shape arrays or a scalar; remember a length-3 row broadcasts across 3 columns |
| `ValueError: cannot reshape array of size 12 into shape (5,2)` | New shape's product does not match the element count | Check `rows × cols = size`; use `-1` for one dimension |
| `ValueError: The truth value of an array with more than one element is ambiguous` | Used Python `and`/`or` on arrays | Use vectorized boolean operators (ampersand for AND, vertical bar for OR) with parentheses around each comparison |
| `TypeError: NDFrame.fillna() got an unexpected keyword argument 'method'` | Old pandas API on pandas 3.0 | Use `df.ffill()` (or `df.bfill()`) |
| `KeyError: 'Temperature'` | Column name typo, case, or hidden whitespace | Print `list(df.columns)`; copy the exact spelling |
| `AttributeError: Can only use .dt accessor with datetimelike values` | Timestamp column is still text | `df["Timestamp"] = pd.to_datetime(df["Timestamp"])` first |
| `ChainedAssignmentError` / copy-on-write warning when adding a column | Assigning into a slice of a DataFrame | `clean = df.dropna().copy()` and assign on `clean` |
| Line plot is crowded or out of order | Plotting string timestamps | Parse with `pd.to_datetime`, then `fig.autofmt_xdate()` or rotate ticks |
| Histogram or line has gaps / `NaN` warnings | Plotting the raw data with missing values | Plot `clean`; state the cleaning rule |
| Saved PNG is blank or missing the plot | `savefig` called after `plt.show()` | Call `fig.savefig(...)` before `plt.show()` |
| `Unnamed: 0` column after reloading a CSV | `to_csv` without `index=False` | Pass `index=False` |
| Bar chart exaggerates differences | y-axis does not start at zero | Set `ax.set_ylim(0, ...)`; mention the baseline in the report |
| `UserWarning: Unable to import Axes3D` | Environment has a duplicate Matplotlib install | Harmless for 2-D plots; the set-ups filter it; use a clean environment |
| `No module named numpy` / kernel not found | Wrong environment or kernel | Install `requirements.txt`; select the environment kernel (`coursevenv` on the build machine) |
| `StopIteration` from a path locator | Dataset missing from all candidate paths | Copy `demos/data/week2_sensor_dataset.csv` or set `DATA_PATH` explicitly |

---

## 9. Assessment summary

| Component | Points / time | Format | Where |
|---|---:|---|---|
| Exercises 1–3 | Formative (~75 min) | Student notebooks with TODOs; executed solutions provided | `exercises/` |
| Quiz | 30 points, 30 min | Part A 10 MCQ × 1; Part B 5 short answer × 2; Part C 2 applied × 5; closed-book; reference sheet | `quiz/quiz.md`, `quiz/answer-key.md` |
| Assignment | 20 points | Sensor Station Data Analysis Report: audit & cleaning (4), NumPy & Pandas computations (5), figures (5), report & interpretation (4), reproducibility/disclosure/self-check (2) | `assignment/assignment.md`, `assignment/rubric.md` |

**Quiz blueprint.** A1 LO1; A2–A5 LO2; A6–A8 LO3; A9 LO4 (A6 also LO4);
A10 LO6/LO5; B1 LO1; B2 LO2; B3 LO4; B4 LO4; B5 LO5/LO6; C1 LO1/LO2;
C2 LO3/LO4/LO5. LO7 is assessed by the assignment's end-to-end package; LO8 by
the report. The answer key includes distractors, arithmetic, marking guidance,
and an LO→item→points map.

**Assignment notes.** The reference `dropna()` results (147 rows, 27.21 °C) are
context, not targets. A student who justifies `ffill()` (200 rows, 27.32 °C) or
uses an approved CSV can earn full marks if the audit, computations, figures, and
report are internally consistent. Grade the artifacts, not the report alone.
The required "Tools used" disclosure follows `docs/assessment-plan.md` §5.

---

## 10. Bridge to Week 3 and source list

**Bridge to Week 3 — Classical machine learning.** Week 3 turns the cleaned
table into features (numeric columns or derived features) and labels, splits
rows into training and test sets, and fits logistic regression, k-nearest
neighbours, linear regression, and decision trees. The Week 2 habits are
prerequisites: if a row was cleaned silently or a timestamp was not parsed, the
feature table is wrong before any model is trained; if a figure lacks units or
the report hides unequal group sizes, evaluation claims become misleading. Point
students to the clean 147-row table as their first candidate dataset and ask
them to record the cleaning rule in the Week 3 experiment log.

**Source list.** Full annotated list in `references.md` (21 verified sources,
accessed 2026-12-30). Key entries used in this guide:

- NumPy: *Absolute basics for beginners*; *Array creation*; *Indexing on
  ndarrays*; *Broadcasting*; *Random Generator*.
- Pandas: *10 minutes to pandas*; *Intro to data structures*; *Indexing and
  selecting data*; *Working with missing data*; *Group by: split-apply-combine*;
  *IO tools*.
- Matplotlib: *Quick start guide*; *Pyplot tutorial*; *Introduction to Axes (or
  Subplots)*; *matplotlib.pyplot.savefig*; *Examples gallery*.
- Python and books: *statistics* module documentation; *The Python Tutorial*;
  McKinney, *Python for Data Analysis, 3rd ed.*; VanderPlas, *Python Data
  Science Handbook*.

**Version note.** Documentation sites track the latest releases (NumPy 2.5,
pandas 3.1.2, Matplotlib 3.11.2 on the access date); everything quoted here was
verified on the pinned course stack (NumPy 1.26.4, pandas 3.0.5, Matplotlib
3.10.9). Where the live docs and the pinned stack differ (for example,
`fillna(method=...)`), follow the installed package.
