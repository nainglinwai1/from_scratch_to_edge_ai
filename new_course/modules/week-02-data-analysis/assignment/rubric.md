# Week 2 Assignment Rubric — Sensor Station Data Analysis Report

**Course:** From Scratch to Edge AI (12 weeks)
**Week:** 2 of 12
**Total:** 20 points
**For:** `assignment/assignment.md`

The five criteria below mirror the Week 2 instructor guide: data audit and
cleaning decisions (4), NumPy and Pandas computations (5), figures (5), report
and interpretation (4), and reproducibility, disclosure, and self-check (2).

## How to use this rubric

- Read the student's project itself — notebook, CSV files, figures, and report —
  and score each criterion separately. A report alone is not enough.
- Match the evidence to the closest performance level and give the points listed
  there. If the work falls between two levels, choose the lower one unless it
  clearly satisfies the higher.
- No single set of numbers is correct. Using the provided dataset with
  `dropna()` should give 147 rows and a 27.21 °C mean; a justified `ffill()` gives
  200 rows and 27.32 °C. Judge the method, the internal consistency, and the
  explanation rather than whether the figures match the reference.
- Ranges mark the points available inside a level; the rubric totals 20.

## Score sheet

| Criterion | Points | Exemplary | Proficient | Developing | Beginning |
|---|---:|---:|---:|---:|---:|
| 1. Data audit & cleaning decisions | 4 | 4 | 3 | 2 | 0–1 |
| 2. NumPy & Pandas computations | 5 | 5 | 4 | 2–3 | 0–1 |
| 3. Figures | 5 | 5 | 4 | 2–3 | 0–1 |
| 4. Report & interpretation | 4 | 4 | 3 | 2 | 0–1 |
| 5. Reproducibility, disclosure & self-check | 2 | 2 | 1 | 0–1 | 0 |
| **Total** | **20** |  |  |  |  |

---

## 1. Data audit & cleaning decisions — 4 points

| Level | Points | Descriptor |
|---|---:|---|
| **Exemplary** | 4 | The audit reports the raw shape, missing count per column, total missing cells, rows with any missing value, duplicate count, and time span (when a timestamp exists); all match the dataset. At least two cleaning options are compared with printed row counts and at least one summary statistic. One rule is chosen and applied consistently; rows before and after (or the fill method and count) are stated in the notebook and report, and the cost of the choice is explained in the student's own words (for example, lost rows versus invented readings). For an approved alternative CSV, the same audit and cleaning logic is applied and the source/licence is stated. |
| **Proficient** | 3 | The audit and cleaning are sound, but one detail is missing or thin: for example, the duplicate count or time span is not reported, only one cleaning option is shown, the cost of the choice is asserted without explanation, or the row counts appear in only one of the notebook/report. The cleaned data still matches the stated rule. |
| **Developing** | 2 | The audit is partial (for example, only total missing cells, no per-column counts), or the cleaning rule is applied without comparing alternatives or stating its cost. The report's row counts disagree with the notebook, or the student uses `dropna()`/`ffill()` without noticing which rows or values are affected. The cleaned file is usable but the reasoning is weak. |
| **Beginning** | 0–1 | There is no meaningful audit or cleaning decision. Rows are dropped or filled silently, the cleaned CSV is missing or inconsistent with the notebook, or an alternative dataset is used without documenting its shape, missingness, or source. |

**Observable checks:** read the audit markdown/code and printed output; recompute
`df.shape`, `df.isna().sum()`, `df.isna().any(axis=1).sum()`,
`df.duplicated().sum()`; compare row counts in the notebook, CSV, and report; check
whether the chosen rule in the code is the rule described in the report.

---

## 2. NumPy & Pandas computations — 5 points

| Level | Points | Descriptor |
|---|---:|---|
| **Exemplary** | 5 | NumPy is used on a `.to_numpy()` array for `mean`, `median`, `min`, `max`, and sample standard deviation (`ddof=1`, or `ddof=0` explicitly stated); one boolean-filter count and mean is computed and explained. Pandas work includes at least one calculated column (for the sensor data, `Power_Calculated` with a maximum absolute difference from recorded `Power`, and/or `Resistance`), one filter or sort, and one `groupby` aggregation with group counts. `summary.csv` has the required columns and one row per analysed variable; every value matches the cleaned CSV and the report. Any seed is fixed and stated. |
| **Proficient** | 4 | All required computations are present and correct, but one weakness exists: for example, `summary.csv` omits `std` or uses the wrong `ddof` without saying so, one required Pandas operation is thin (a filter with no interpretation), or a value in the report is rounded differently from the CSV. The analysis is still usable and internally consistent. |
| **Developing** | 2–3 | Some computations are missing or wrong: for example, only pandas `.describe()` is used and no `.to_numpy()` NumPy statistics; the boolean filter is absent; the groupby lacks counts or is computed on the wrong column; `summary.csv` is missing or does not match the cleaned data; or the calculated column disagrees with the recorded values without comment. |
| **Beginning** | 0–1 | Required computations are largely absent, copied from the module reference, or untraceable to the data. `summary.csv` is missing or fabricated; the cleaned CSV and the summary contradict each other. |

**Observable checks:** run the notebook (or inspect its outputs); recompute
`mean`, `median`, `min`, `max`, and `std(ddof=1)` from `cleaned_sensor_data.csv`;
verify `summary.csv` columns and row values; compare the calculated column against
the recorded one; verify the groupby table's group counts; check the boolean-filter
count against the threshold used.

---

## 3. Figures — 5 points

| Level | Points | Descriptor |
|---|---:|---|
| **Exemplary** | 5 | At least two distinct PNG files are present in `figures/` and each is at least 150 dpi and non-trivial in size. One is a time-series line plot; the second is a different chart type (scatter, histogram, or bar) that answers a different question. Every figure has a title and both axes labelled, with units where applicable; date ticks are readable. Chart types are appropriate for the questions; bars start at zero; the figures are consistent with the cleaned data and are saved before `plt.show()`. The notebook shows the figures and prints the saved paths. |
| **Proficient** | 4 | Two appropriate figures are saved and labelled, but one minor issue exists: for example, a missing unit on one axis, a crowded or unreadable date axis, the second figure repeats the first chart type, or the saved files exist but the notebook does not display them. The figures still support the report. |
| **Developing** | 2–3 | Figures exist but have substantive problems: only one saved PNG; missing titles or axis labels; an inappropriate chart type (for example, a line chart for unordered categories); default index used instead of the timestamp; the bar chart's y-axis is truncated in a misleading way; figures do not match the cleaned data; or files are saved after `plt.show()` and are blank/placeholder. |
| **Beginning** | 0–1 | No saved figures, figures are unreadable or empty, or they are copied from the module reference/demo rather than produced from the student's cleaned data. |

**Observable checks:** list `figures/`; open each PNG; check dimensions/dpi and
file size; confirm titles and axis labels; compare plotted values with the cleaned
CSV; inspect the notebook order of `savefig` and `show`; check that the report
references the same filenames.

---

## 4. Report & interpretation — 4 points

| Level | Points | Descriptor |
|---|---:|---|
| **Exemplary** | 4 | The report is 400–600 words (excluding headings, tables, and code) and contains all five sections: data and cleaning, computed results with a table, interpretation, limitations, and the "Tools used" disclosure. It gives at least two findings tied to specific figures and numbers, references the saved figures by filename, states the sample size and `ddof`, notes unequal group sizes before comparing group means (if applicable), and gives at least two specific limitations plus a next measurement. Every number matches the artifacts; correlation is not presented as causation. |
| **Proficient** | 3 | The report covers the required content and is close to the word range, but one weakness exists: for example, one finding is generic, limitations are somewhat general, a figure is not referenced by filename, or one number is rounded inconsistently with the CSVs. The interpretation is still accurate and supported. |
| **Developing** | 2 | The report is mostly descriptive (restates the table without interpreting it), is well outside 400–600 words, omits a required section (for example, limitations), overstates what the data show (for example, claims a trend from day-to-day means with unequal samples), or contains numbers that contradict the artifacts. |
| **Beginning** | 0–1 | The report is missing or too short to assess; conclusions contradict the results; there are no limitations; or the prose is copied from another source or student. |

**Observable checks:** count words excluding headings, tables, and code; read each
required section; verify every numeric claim against `summary.csv`, the cleaned
CSV, and the notebook; confirm each figure filename appears in the interpretation;
check the "Tools used" section exists.

---

## 5. Reproducibility, disclosure & self-check — 2 points

| Level | Points | Descriptor |
|---|---:|---|
| **Exemplary** | 2 | `analysis.ipynb` runs top to bottom in a fresh kernel without errors; all paths are relative (no absolute paths in code or outputs); any randomness uses a fixed seed; the cleaned CSV and summary can be regenerated by running the notebook; `report.md` contains a specific "Tools used" disclosure; the self-check boxes are completed and accurate; the folder is packaged as requested without caches or environments. |
| **Proficient** | 1 | The notebook runs and the package is usable, but one small gap exists: for example, the "Tools used" disclosure is vague, one path requires a small manual fix, a seed is unstated, the self-check is unchecked, or an extra cache/checkpoint file is included. |
| **Developing** | 0–1 | The notebook fails partway or depends on an undocumented file/step; absolute paths or hard-coded local directories appear; the disclosure is missing; required files are missing from the zip. |
| **Beginning** | 0 | The submission cannot be opened or run, or files are missing such that the work cannot be evaluated. |

**Observable checks:** restart the kernel and run all cells; grep the notebook for
absolute paths (for example, a home-directory path); inspect the "Tools used" section;
compare regenerated CSVs with the submitted ones; open the zip and list contents.

---

## Instructor grading notes

- **Grade the artifacts.** Open `analysis.ipynb`, `summary.csv`,
  `cleaned_sensor_data.csv`, every PNG in `figures/`, and `report.md`. If the
  notebook runs in the grader's environment without undocumented steps and
  reproduces the cleaned CSV and summary, Criterion 5 is met.
- **The provided dataset reference values.** With `dropna()`: 200 raw rows,
  56 missing cells, 53 rows with at least one missing value, 147 clean rows;
  Temperature mean 27.21 °C, median 27.43 °C, min 20.07 °C, max 34.78 °C,
  sample std 4.17 °C; `Power_Calculated` versus `Power` maximum absolute difference
  0.005 W; Resistance mean 8.90 Ω; group sizes 48 / 72 / 27 and mean Power
  20.64 / 19.30 / 20.84 W. With `ffill()`: 200 rows and Temperature mean 27.32 °C.
  These are context, not targets. A different cleaning rule or an approved CSV
  legitimately produces different numbers; check consistency instead.
- **Do not require a specific cleaning rule.** Both `dropna()` and a documented
  fill can earn full marks if the comparison and cost are explained. A student who
  fills without acknowledging that values are invented should lose points under
  Criterion 1, not Criterion 2.
- **NumPy requirement.** The assignment explicitly asks for NumPy statistics on a
  `.to_numpy()` array. A submission that only calls `df.describe()` does not meet
  Criterion 2 at the Exemplary level even if the numbers are right. One Pandas
  `Series.std()` uses `ddof=1`; NumPy `array.std()` defaults to `ddof=0`. Accept
  either only if the student states which one they used and applies it
  consistently.
- **Word count.** The target is 400–600 words once headings, tables, and code
  are removed. A margin of roughly 10% either way is fine if every section is
  present; larger gaps belong in Criterion 4 feedback.
- **Figures.** A single dashboard PNG counts as one figure file; the brief requires
  at least two separate PNGs. If a student submits only a dashboard, award at most
  the Proficient level for figures and note the gap. Do not penalize an optional
  third figure.
- **Alternative datasets.** Confirm the instructor approval, source, licence, and
  that the dataset has at least 100 rows and two numeric columns. Apply the same
  criteria; adjust the reference checks to the student's dataset.
- **Integrity.** Look for copied reference numbers under a different dataset, prose
  that does not match the figures, identical packages across students, or an
  undisclosed AI-generated notebook. Discuss concepts is allowed; submitted code,
  calculations, and prose must be the student's own.
- **Connection to Week 3.** Week 3 uses features, labels, and train/test splits.
  A student who can justify cleaning and compute a trustworthy summary is ready;
  flag in feedback any habit (silent row deletion, missing units, unlabelled axes)
  that would contaminate a feature table or an evaluation metric.
