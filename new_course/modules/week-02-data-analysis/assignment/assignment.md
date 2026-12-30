# Week 2 Assignment — Sensor Station Data Analysis Report

**Course:** From Scratch to Edge AI (12 weeks)
**Week:** 2 of 12
**Points:** 20
**Collaboration:** Individual work
**Suggested effort:** 2–3 hours
**Due:** Before Week 3, Session 1
**Submission:** One zip containing the project folder described in Section 5

---

## 1. Purpose

The purpose of this assignment is to turn a raw sensor log into a small, defensible
analysis package: an audited and cleaned dataset, computed summaries, saved figures,
and a short written report that explains your decisions and their limits. You will
use the same three tools as the Week 2 sessions — NumPy for array computations,
Pandas for tabular work, and Matplotlib for figures — and you will practise the
habit that every later week depends on: **state what you did to the data and show
the evidence.**

This is the same workflow as the Session 2 mini-project, extended with a written
interpretation and a reproducibility check. You may use the provided sensor dataset
or a dataset you choose with instructor approval.

## 2. Scenario

You are a junior engineer at a small environmental monitoring company. A remote
station has returned a CSV log of sensor readings taken every 15 minutes over about
two days. Before the readings can be used to set alert thresholds for an edge
device, you must answer a few practical questions:

- How complete is the log, and what cleaning rule will you apply?
- What is the typical temperature and how wide is its range?
- Is the recorded power consistent with voltage and current?
- Does mean power differ between days?

Your manager will not read your notebook. She will read a 400–600 word report, look
at two figures, and check that the numbers in the report match the cleaned data.

## 3. Objectives covered

| LO | Evidence the task expects |
|---|---|
| **LO1** | Inspect array and table metadata (`shape`, dtypes, read counts) and use NumPy for the numeric summary. |
| **LO2** | Compute NumPy statistics (`mean`, `median`, `min`, `max`, sample standard deviation), a boolean-filter count and mean, and document any seed. |
| **LO3** | Load the CSV, audit missing values and duplicates, filter and sort rows, and report the cleaning outcome. |
| **LO4** | Make and justify a missing-value decision, add calculated columns, and summarise by group with `groupby` and aggregation. |
| **LO5** | Produce at least two saved PNG figures with titles, labelled axes with units, and an appropriate chart type for each question. |
| **LO6** | Interpret the figures and the computed values accurately, including limitations and what the data cannot show. |
| **LO7** | Deliver the end-to-end package: cleaned CSV, summary table, figures, and an executed notebook that reproduces them. |
| **LO8** | Write a clear 400–600 word report with a required "Tools used" disclosure. |

## 4. Choose your dataset

**Option A — provided dataset (recommended).** Use
`demos/data/week2_sensor_dataset.csv` from this module. It has 200 rows and 6
columns (`Timestamp`, `Temperature`, `Pressure`, `Voltage`, `Current`, `Power`)
and contains missing readings in three columns. Copy it into your project folder
before you start; do not edit the course copy.

**Option B — your own CSV (instructor approval required).** Choose a real CSV with
at least 100 rows, at least two numeric columns, and either a timestamp/ordered
column or a categorical grouping column. It should contain at least a few missing
values or duplicates so that a cleaning decision is meaningful; if it has none,
say so explicitly and still complete the audit. Send the instructor the file name,
source, licence, and a one-line description before starting. You must cite the
source and licence in the report. Do not use personal or confidential data.

State in `report.md` which option you used. Do not switch datasets halfway through.

## 5. What you will submit

Create a folder named `week02_<lastname>_<firstname>/` (follow your course
platform's naming convention if it differs) with these files:

```text
week02_<lastname>_<firstname>/
├── analysis.ipynb               # executed top to bottom, with visible outputs
├── cleaned_sensor_data.csv      # the cleaned table (one row per retained reading)
├── summary.csv                  # one row per numeric variable: count, mean, median, min, max, std
├── figures/
│   ├── fig1_<name>.png          # time-series figure (or approved equivalent)
│   └── fig2_<name>.png          # a second, different chart type
└── report.md                    # 400–600 words + "Tools used" disclosure
```

You may add a third figure or a dashboard; it will not hurt, but two distinct saved
figures are required. Keep the original CSV (copy) in the folder if you used
Option B; for Option A the grader already has the original.

### Required content by file

| File | Required content |
|---|---|
| `analysis.ipynb` | Runs top to bottom without errors from a clean kernel. Contains the load, audit, cleaning, NumPy and Pandas computations, figure code, and export code. Uses relative paths and a fixed seed if any randomness is used. |
| `cleaned_sensor_data.csv` | The table after your cleaning rule, with at least the original measurement columns and any calculated columns. Saved with `index=False` unless you deliberately keep a meaningful label as a column. |
| `summary.csv` | One row per numeric variable you analysed, with columns `variable,count,mean,median,min,max,std`. Values must match the report and the cleaned CSV. Use clean, readable column names. |
| `figures/fig1_*.png`, `figures/fig2_*.png` | At least two PNG files saved at 150 dpi or higher. Each has a title and both axes labelled, with units where applicable. One figure must show a variable over time (line); the second must use a different chart type (scatter, histogram, or bar). |
| `report.md` | 400–600 words excluding headings, tables, and code, with the sections listed in Step 7 and the required "Tools used" disclosure. |

## 6. Step-by-step task list

Suggested timing is shown. Read the whole brief before starting.

| Step | Task | Time |
|---|---|---:|
| 1 | Set up, load, and audit | 15 min |
| 2 | Choose and apply a cleaning rule | 20 min |
| 3 | Compute the NumPy summary and a boolean filter | 20 min |
| 4 | Do the Pandas work: calculated columns, sort/filter, groupby | 20 min |
| 5 | Build and save the figures | 25 min |
| 6 | Export the cleaned CSV and `summary.csv` | 10 min |
| 7 | Write `report.md` | 25 min |
| 8 | Self-check and package | 10 min |

### Step 1 — Set up, load, and audit (15 min)

Copy the provided CSV into your project folder (or place your approved CSV there).
Open a fresh notebook, import `numpy`, `pandas`, and `matplotlib.pyplot`, and load
the file with `pd.read_csv`. Record:

- the shape and column names;
- dtypes and non-null counts (`df.info()`);
- missing count per column (`df.isna().sum()`), total missing cells, and the number
  of rows with at least one missing value;
- duplicate rows (`df.duplicated().sum()`);
- the time span if there is a timestamp column (parse it with `pd.to_datetime` and
  print the minimum and maximum).

Write a short markdown cell in the notebook with these audit numbers. They will go
into your report.

### Step 2 — Choose and apply a cleaning rule (20 min)

Decide how to handle missing values. You must compare at least two options before
choosing, for example:

- `df.dropna()` — removes every row with at least one missing value;
- `df.ffill()` or `df.fillna(clean["Temperature"].mean())` — keeps the row and
  fills the gap.

Print the row count and one summary statistic (for example the mean Temperature)
under each option. Then choose one rule, apply it, and write 2–4 sentences in the
notebook explaining the choice and its cost. For the provided dataset, report how
many rows remain (or were filled) and which columns drove the decision. If you use
your own CSV, also check for duplicate timestamps/rows and describe how you handled
them.

A reasonable notebook pattern:

```python
clean = df.dropna().copy()          # example choice; justify it in your words
# or: clean = df.ffill().copy()
print("rows before:", len(df), "after:", len(clean))
```

Do not silently delete rows; the row counts before and after must appear in the
report.

### Step 3 — Compute the NumPy summary and a boolean filter (20 min)

Convert the main numeric column to a NumPy array with `.to_numpy()` and compute
with NumPy (not only pandas):

- `mean`, `median`, `min`, `max`, and the **sample** standard deviation
  (`arr.std(ddof=1)` — state which ddof you used);
- one boolean-filter result: choose a threshold, print the count of values that
  pass and the mean of those values, and explain why the threshold matters.

Then build `summary.csv` for at least the numeric variables you report. A loop is
fine:

```python
rows = []
for name in ["Temperature", "Pressure", "Voltage", "Current", "Power"]:
    arr = clean[name].to_numpy()
    rows.append({
        "variable": name,
        "count": int(arr.size),
        "mean": round(float(arr.mean()), 2),
        "median": round(float(np.median(arr)), 2),
        "min": round(float(arr.min()), 2),
        "max": round(float(arr.max()), 2),
        "std": round(float(arr.std(ddof=1)), 2),
    })
summary = pd.DataFrame(rows)
summary.to_csv("summary.csv", index=False)
```

Adjust the variable list to your dataset. If you use a different cleaning rule,
your counts and means will differ from the reference — that is expected; report
what you computed.

### Step 4 — Do the Pandas work (20 min)

On the cleaned DataFrame:

1. **Calculated column.** Add at least one new column from existing ones. For the
   sensor data, add `Power_Calculated = Voltage * Current` and compare it with the
   recorded `Power` (report the maximum absolute difference), and/or add
   `Resistance = Voltage / Current`.
2. **Filter and sort.** Print the number of rows passing one filter (for example
   `Current > 2.0`) and the top three rows by one variable (for example `Power`,
   descending) with the relevant columns.
3. **Group and aggregate.** If there is a date/time or category column, create a
   grouping column (for example `Day = Timestamp.dt.strftime("%Y-%m-%d")`) and use
   `groupby(...).agg(...)` to produce one row per group with a count and at least
   one mean or maximum. Print the table.

Write a markdown cell noting the group sizes. If group sizes differ, say so in the
report before comparing group means.

### Step 5 — Build and save the figures (25 min)

Create at least two figures with Matplotlib and save each as a PNG in `figures/`
at 150 dpi or higher. Every figure must have a title, an x-axis label, and a
y-axis label; include units where applicable.

Required figures for the provided dataset:

1. **Time series (line):** Temperature against Timestamp for the cleaned rows.
   Use `fig.autofmt_xdate()` or rotated tick labels so the dates are readable.
2. **A second chart type** that answers a different question. Choose one of:
   - scatter of Voltage vs Current (relationship between two variables);
   - histogram of Power with around 15 bins (distribution);
   - bar chart of mean Power by day, with the sample count per day in the tick
     labels (group comparison).

Optional: a 2×2 dashboard that combines the four views. If you include it, still
save at least two separate PNGs.

Save **before** `plt.show()`:

```python
fig, ax = plt.subplots(figsize=(9, 3.6))
ax.plot(clean["Timestamp"], clean["Temperature"])
ax.set_title("Temperature over time (cleaned data)")
ax.set_xlabel("Timestamp")
ax.set_ylabel("Temperature (°C)")
fig.autofmt_xdate()
fig.tight_layout()
fig.savefig("figures/fig1_temperature_timeseries.png", dpi=150, bbox_inches="tight")
plt.show()
```

Do not use `plt.savefig` after `plt.show()`; the figure may already be cleared.
Verify the files exist and are not empty.

### Step 6 — Export the cleaned data (10 min)

Save the cleaned table to `cleaned_sensor_data.csv` with `index=False`. If you
round calculated columns for readability, state that in the notebook or report.
Reload the file and print its shape to confirm it matches the in-memory table.
Check that `summary.csv` also exists and has one row per analysed variable.

### Step 7 — Write `report.md` (25 min)

Write **400–600 words**, excluding headings, tables, and code. Use these
sections:

1. **Data and cleaning decisions.** Dataset and source (Option A or B), raw shape
   (rows × columns), missing-value audit (counts and affected columns), duplicate
   check, the options you compared, the rule you chose, and rows remaining (or
   filled). Explain the cost of the choice in one or two sentences.
2. **Computed results.** Include a compact table (does not count toward the word
   limit) with the main statistics from `summary.csv`: count, mean, median, min,
   max, and sample standard deviation for the variables you discuss. State which
   row count the table uses and which `ddof` you used. Mention your boolean-filter
   result and one Pandas result (calculated column check, filter, or groupby
   table).
3. **Interpretation.** What do the figures and numbers show? Reference each saved
   figure by filename. Give at least two findings, for example the temperature
   range and its pattern, the relationship between current and power, or the
   comparison of daily means. If group sizes differ, say so before comparing them.
4. **Limitations.** Give at least two specific limitations: for example the
   missingness pattern, the small sample or short time span, the fact that the
   sensor readings were not independently calibrated, that a group mean uses
   different numbers of rows, or that correlation is not causation. State one
   thing you would measure next.
5. **Tools used (required disclosure).** Add one to three sentences naming any AI
   assistant, code generator, or outside resource you consulted and what you used
   it for (for example: "An AI assistant explained `groupby` syntax; I wrote,
   ran, and checked all code, figures, and prose myself."). The course assessment
   policy requires this disclosure. Tutoring tools are permitted; the submitted
   work must be yours, and you must be able to explain each part.

Use your own numbers from `summary.csv` and your notebook. If you used the provided
dataset and a different cleaning rule from the reference, your numbers may differ;
that is fine as long as the reasoning and the internal consistency are sound.

### Step 8 — Self-check and package (10 min)

Work through Section 10, fix any unchecked box, then zip the project folder as
described in Section 9.

## 7. Marking at a glance

`rubric.md` holds the full level descriptors. The table below lists the five
criteria and the evidence a grader looks for in your folder.

| Criterion | Max | Evidence the grader looks for | Files to inspect |
|---|---:|---|---|
| Data audit & cleaning decisions | 4 | Audit numbers correct for the chosen dataset; at least two options compared; rule applied consistently; row counts before/after; cost stated. | `analysis.ipynb`, `report.md` |
| NumPy & Pandas computations | 5 | NumPy mean/median/min/max/sample std and a boolean-filter count/mean; calculated column check, filter/sort, and groupby table; values match `summary.csv` and the cleaned CSV. | `analysis.ipynb`, `summary.csv`, `cleaned_sensor_data.csv` |
| Figures | 5 | At least two saved PNGs (≥150 dpi), correct chart types, titles and axis labels with units, readable dates, consistent with the cleaned data, saved before `show`. | `figures/`, `analysis.ipynb` |
| Report & interpretation | 4 | 400–600 words; all required sections; at least two findings tied to figures; two specific limitations; numbers match the artifacts. | `report.md` |
| Reproducibility, disclosure & self-check | 2 | Notebook runs top to bottom with relative paths; seed fixed if used; "Tools used" disclosure present; self-check completed; no absolute paths. | `analysis.ipynb`, `report.md` |
| **Total** | **20** |  |  |

## 8. Academic integrity

- Submit **individual** work. Talking through ideas or troubleshooting with
  classmates is fine, and you may read the official NumPy, Pandas, Matplotlib,
  and Python documentation.
- Your notebook, numbers, figures, and report must be your own. Do not take
  code, results, or writing from another student, and do not hand your package
  to anyone else.
- If you reuse a code snippet or dataset, give the source and its licence. You
  may reuse and adapt the course dataset; note that you did in the report.
- Never invent, edit by hand, or round a result to hit a number you expect. If
  your cleaning rule or dataset differs from the module reference, give your
  actual values and explain them.
- The **"Tools used"** section of `report.md` is compulsory under
  `docs/assessment-plan.md` §5. AI assistants may act as tutors, but the code,
  calculations, figures, and prose you submit must be your own, and you must be
  able to justify every part if asked.
- Suspected breaches go through the course academic integrity procedure.

## 9. How to submit

1. Run the self-check in Section 10.
2. Zip the folder `week02_<lastname>_<firstname>/` with a suggested name
   `week02_<lastname>_<firstname>_analysis.zip`.
3. Include `analysis.ipynb` (executed with outputs), `cleaned_sensor_data.csv`,
   `summary.csv`, `figures/`, and `report.md`. Do not include virtual
   environments, notebook checkpoints, or caches.
4. Verify the zip opens, the notebook runs, and `report.md` opens as plain text.
5. Submit before **Week 3, Session 1**. Late submissions follow the course policy.

## 10. Pre-submission checklist

Check each line. If one cannot be ticked, correct it before handing the folder in.

- [ ] My project folder contains `analysis.ipynb`, `cleaned_sensor_data.csv`,
      `summary.csv`, `figures/` with at least two PNGs, and `report.md`.
- [ ] `analysis.ipynb` runs top to bottom in a fresh kernel without errors and
      prints the audit numbers, the cleaning comparison, the NumPy statistics, the
      Pandas results, and the export checks.
- [ ] I compared at least two missing-value options before choosing a cleaning
      rule, and the report states the rows before and after (or the fill method
      and count).
- [ ] `summary.csv` has one row per analysed numeric variable with `count`, `mean`,
      `median`, `min`, `max`, and `std`; its values match `report.md` and the
      cleaned CSV.
- [ ] I computed the NumPy statistics with `ddof=1` (or stated `ddof=0`), and I
      reported one boolean-filter count and mean.
- [ ] I added at least one calculated column and ran one filter/sort and one
      `groupby` aggregation; the results appear in the notebook and report.
- [ ] Both required figures are saved as PNGs (≥150 dpi), have titles and axis
      labels with units, and were saved **before** `plt.show()`.
- [ ] `cleaned_sensor_data.csv` reloads to the expected shape and was written with
      `index=False`.
- [ ] `report.md` is 400–600 words excluding headings, tables, and code, and
      contains the five required sections, including at least two specific
      limitations and the "Tools used" disclosure.
- [ ] Every number in `report.md` matches the notebook, `summary.csv`, or
      `cleaned_sensor_data.csv`.
- [ ] The notebook uses relative paths only (no absolute paths such as a home-directory path
      or `C:\...`) and records a seed if any randomness is used.
- [ ] The work is my own; any external code or data is cited; I can explain every
      cell.

**End of assignment.**
