---
marp: true
theme: week08
paginate: true
size: 16:9
footer: From Scratch to Edge AI · Week 2 · Session 2
---

<!-- _class: lead -->

# Visualisation and a sensor-data mini-project

## Week 2 · Session 2 — From tables to figures and decisions

105 minutes · Laptop or Colab · Dataset: `week2_sensor_dataset.csv`

> **Week 2 takeaway:** Inspect before you compute: arrays carry a shape and a dtype, tables carry missing values and types, and every cleaning decision changes the summary.

<!--
Speaker notes (0:00–0:01:30). Welcome back. Session 1 produced 147 clean rows; today those rows become figures and a small end-to-end analysis. State the takeaway sentence and the goal: choose, label, save, and interpret. Mention the 10-minute break at 0:45 and the demo notebook.
-->

---

## From numbers to pictures

Last session ended with **147 complete rows**:

| Raw | Clean |
|---|---|
| 200 rows × 6 columns | 147 rows |
| 56 missing cells, 53 rows | `dropna()` keeps 73.5% |
| Temperature mean 27.19 °C (178 values) | mean 27.21 °C (147 rows) |

- A table of means cannot show a cluster, a gap, an outlier, or a shape. A figure can.
- Today: choose the chart for the question, label it, save it, and report what it does **not** show.

<!--
Speaker notes (0:01:30–0:03:00). Remind students of the 200 → 147 row cleaning and the 27.19 vs 27.21 °C difference. Explain that figures reveal pattern, gaps, outliers, and distribution shape that a summary table hides. Set up the day's two halves: Matplotlib basics, then the project.
-->

---

## Session 2 at a glance

**By the end of this session you can:**

- **LO5** — Build and annotate line, scatter, histogram, and bar charts; combine panels with subplots; save PNGs.
- **LO6** — Choose the right chart for a data question and interpret it accurately.
- **LO7** — Run the end-to-end project: load, inspect, clean, compute, plot, export.
- **LO8** — Report decisions, results, and limitations in a short written analysis.

**Agenda:** Welcome (5) → Matplotlib (40) → Break at 0:45 (10) → Project (32) → Lab & assignment (10) → Takeaways (4) → Homework (4) — total 105 min

<!--
Speaker notes (0:03:00–0:05:00). Walk the four objectives and the agenda. Point out Checkpoint 3 at 0:38 and the break at 0:45. Explain that the project in the second half reuses every number from Session 1 and produces the artifacts the assignment asks for.
-->

---

## Anatomy of a Matplotlib figure

- **Figure** — the whole canvas; what `savefig` writes.
- **Axes** — one plotting panel (x-axis, y-axis, data).
- `plt.*` acts on the current figure/axes; `fig, ax = plt.subplots()` is explicit.

```python
fig, ax = plt.subplots(figsize=(7, 3.5))
ax.plot([0, 1, 2, 3, 4, 5], [21.0, 22.4, 21.8, 23.5, 24.1, 23.2])
ax.set_title("Example: temperature over six readings")
ax.set_xlabel("Reading index")
ax.set_ylabel("Temperature (°C)")
plt.show()
```

<!--
Speaker notes (0:05:00–0:08:30). Explain the figure/axes split: the figure is the canvas, the axes is the panel. Show how the explicit `fig, ax` style makes saving and multi-panel labels unambiguous. Run the example and point out how the title and labels are attached to the axes.
-->

---

## Your first line plot

```python
fig, ax = plt.subplots(figsize=(9, 3.6))
ax.plot(clean["Timestamp"], clean["Temperature"],
        color="tab:red", linewidth=1.2)
ax.set_title("Temperature over 50 hours (cleaned data, n = 147)")
ax.set_xlabel("Timestamp (15-minute readings)")
ax.set_ylabel("Temperature (°C)")
ax.grid(True, alpha=0.3)
fig.autofmt_xdate()
fig.tight_layout()
plt.show()
```

- Range **20.07–34.78 °C**, mean **27.21 °C**, no simple trend over 49.75 h.
- Gaps in the line mark rows removed by cleaning.

<!--
Speaker notes (0:08:30–0:11:30). Draw the line plot live. Point out the 147 points on a datetime axis, the range 20.07–34.78 °C and mean 27.21 °C. Explain why a line is right for time-ordered data and why the gaps are evidence of removed rows, not a bug.
-->

---

## Titles, labels, legends, and grid

- **Title** states the question and sample size: "Temperature over 50 hours (cleaned data, n = 147)".
- **x-axis** and **y-axis** name the quantity **and unit**: `Power (W)`, `Timestamp`.
- **Legend** only when two or more series share an axes.
- **Grid**: light (`alpha=0.3`) and behind the data (`set_axisbelow(True)`).

```python
ax.set_title("...")
ax.set_xlabel("Voltage (V)")
ax.set_ylabel("Current (A)")
ax.legend(loc="best")
ax.grid(True, alpha=0.3)
ax.set_axisbelow(True)
```

> A missing unit is an error, not decoration: 20 W, 20 mV, and 20 °C are different claims.

<!--
Speaker notes (0:11:30–0:14:30). Go through the checklist: title states the question, both axes carry quantity and unit, legend only when needed, grid light and behind. Give the 20 W / 20 mV / 20 °C example. Ask students to spot the missing unit in a deliberately bad label.
-->

---

## Figure size, colours, markers, and styles

```python
fig, ax = plt.subplots(figsize=(9, 3.6))   # width, height in inches
ax.plot(x, y, color="tab:red", linewidth=1.2,
        marker="o", linestyle="--", alpha=0.8)
```

- Saved pixels = `figsize × dpi`: 9 × 3.6 in at 150 dpi → **1350 × 540 px** (before tight cropping).
- `alpha` (0–1) helps with overplotting; `tab:` colours are distinguishable.
- Do not rely on colour alone: add labels, markers, or line styles.
- Wide and short for time series; squarer for scatter and histograms.

<!--
Speaker notes (0:14:30–0:17:30). Do the pixel arithmetic on the board: 9 × 150 = 1350, 3.6 × 150 = 540. Show colour, marker, linestyle, and alpha options. Stress that colour cannot be the only carrier of meaning and that figure shape should match the chart type.
-->

---

## Scatter plots: relationships between variables

```python
fig, ax = plt.subplots(figsize=(6.2, 4.0))
ax.scatter(clean["Voltage"], clean["Current"],
           color="tab:purple", alpha=0.7)
ax.set_title("Voltage vs Current (cleaned data)")
ax.set_xlabel("Voltage (V)")
ax.set_ylabel("Current (A)")
ax.grid(True, alpha=0.3)
plt.show()
```

- One point per reading: **147 points**.
- Correlation **−0.03**: a diffuse cloud, no linear relationship.
- Zero correlation does not prove there is no relationship of another shape.

<!--
Speaker notes (0:17:30–0:20:30). Run the Voltage–Current scatter. Point out 147 points and the correlation −0.03; ask students to describe the cloud before giving the number. Explain that correlation measures linear association only and says nothing about causation.
-->

---

## Histograms: the shape of a distribution

```python
fig, ax = plt.subplots(figsize=(6.5, 4.0))
ax.hist(clean["Power"], bins=15, color="tab:green",
        edgecolor="black", linewidth=0.6)
ax.set_title("Distribution of Power (cleaned data, n = 147)")
ax.set_xlabel("Power (W)")
ax.set_ylabel("Number of readings")
ax.grid(True, axis="y", alpha=0.3)
ax.set_axisbelow(True)
plt.show()
```

- Power range **6.11–36.73 W**; mean **20.02 W**, median **19.55 W**.
- Bins are a choice: 15 is a starting point for 147 values; too few hide shape, too many show noise.

<!--
Speaker notes (0:20:30–0:23:30). Draw the Power histogram with 15 bins. Read the range 6.11–36.73 W, mean 20.02 W, median 19.55 W. Explain that bin count changes the picture and must be stated; ask what happens with 3 bins versus 60.
-->

---

## Bar charts: comparing groups

```python
by_day = clean.groupby("Day")["Power"].agg(["count", "mean"]).round(2)
labels = [f"{d}\n(n = {int(c)})" for d, c in by_day["count"].items()]
fig, ax = plt.subplots(figsize=(6.8, 4.0))
ax.bar(labels, by_day["mean"], edgecolor="black")
ax.set_title("Mean Power by Day (cleaned data)")
ax.set_xlabel("Day (number of complete readings)")
ax.set_ylabel("Mean Power (W)")
ax.set_ylim(0, 25)
```

- Means: **20.64**, **19.30**, **20.84 W**; counts **48**, **72**, **27**.
- Start bars at zero; show group sizes; differences under 1.6 W with unequal n are not a strong finding.

<!--
Speaker notes (0:23:30–0:27:00). Compute the daily means and counts, then draw the bars. Emphasise the zero baseline and the (n = ...) labels. Explain why 20.64 versus 19.30 W with 48 versus 72 rows is not evidence of a real day effect; smaller groups are noisier.
-->

---

## Subplots: several views, one figure

```python
fig, axes = plt.subplots(2, 2, figsize=(12, 7.5))

axes[0, 0].plot(clean["Timestamp"], clean["Temperature"])
axes[0, 0].set_title("Temperature over time")
axes[0, 0].set_xlabel("Timestamp")
axes[0, 0].set_ylabel("Temperature (°C)")

axes[1, 0].hist(clean["Power"], bins=15)
# ... panels [0, 1] scatter and [1, 1] bar ...

fig.suptitle("Week 2 sensor station — cleaned data (n = 147)")
fig.tight_layout(rect=[0, 0, 1, 0.97])
plt.show()
```

- `axes[r, c]` is the panel at row `r`, column `c`; label every panel.
- `fig.suptitle` titles the figure; `tight_layout` prevents overlaps.

<!--
Speaker notes (0:27:00–0:30:30). Show the 2×2 grid and the axes indexing. Explain that each panel gets its own title and labels, that a super-title names the whole figure, and that tight_layout prevents collisions. Tell students the demo saves this as fig5_sensor_dashboard.png.
-->

---

## Saving figures correctly

```python
fig, ax = plt.subplots(figsize=(9, 3.6))
ax.plot(clean["Timestamp"], clean["Temperature"])
ax.set_title("Temperature over 50 hours (cleaned data, n = 147)")
ax.set_xlabel("Timestamp")
ax.set_ylabel("Temperature (°C)")
fig.savefig("figures/fig1_temperature_timeseries.png",
            dpi=150, bbox_inches="tight")
plt.show()
```

- **Save before `show()`**: `show()` can clear the figure, leaving a blank file.
- `dpi=150` is sharp; `bbox_inches="tight"` trims whitespace.
- Print the path and verify the file exists and is not tiny.

<!--
Speaker notes (0:30:30–0:33:30). Walk through savefig: path, dpi 150, bbox_inches tight. Stress the order: save, then show; after show the current figure may be cleared. Tell students to print the path and check the file size. Mention that screenshots are not reproducible evidence.
-->

---

## Choosing the right chart

| Question | Chart | x-axis | y-axis |
|---|---|---|---|
| How does a value change over time? | line | time | value (unit) |
| Are two numeric variables related? | scatter | variable 1 (unit) | variable 2 (unit) |
| What is the distribution of one variable? | histogram | value (unit), binned | count |
| How do groups compare on a summary? | bar | group | summary (unit) |

**Misleading choices:** line across unordered categories; truncated bar axis; pie with many slices; no legend for two series; axes without units.

<!--
Speaker notes (0:33:30–0:38:00). Read the chart-selection table as four questions and four answers. Then list the misleading choices and ask why each is wrong: a line invents order, a truncated bar exaggerates, a pie with many slices is unreadable, a missing legend hides identity, and a missing unit changes the claim.
-->

---

## Checkpoint 3 — read and choose

**Work alone for 3 minutes.**

1. You want to show the distribution of Pressure across 147 readings. Which chart type, and what goes on each axis?
2. You want to show how Power changed over the 50 hours. Which chart type, and what goes on each axis?
3. A scatter of Voltage against Current has correlation −0.03. What does that tell you, and what does it **not** tell you?
4. A bar chart of mean Power by day has group sizes 48, 72, and 27. What caveat must accompany the comparison?

<!--
Speaker notes (0:38:00–0:41:00). Pose the four checkpoint questions and give three minutes. Circulate; listen for students confusing histogram and bar chart, and for claims that −0.03 proves no relationship. Do not reveal answers yet.
-->

---

## Checkpoint 3 — answers

1. **Histogram**: x-axis Pressure (hPa) in bins, y-axis number of readings.
2. **Line plot**: x-axis Timestamp, y-axis Power (W).
3. No meaningful *linear* relationship in this sample; it does **not** prove there is no other relationship, and it says nothing about causation.
4. The groups are unequal (27 vs 72), so the 27-reading mean is less precise; report the counts and do not over-read small differences.

<!--
Speaker notes (0:41:00–0:45:00). Work the answers and correct the two common confusions. Then take the 10-minute break at 0:45. When students return, they will apply these choices in the project.
-->

---

## Project brief: 50 hours at a sensor station

**Scenario:** a remote station logged readings every 15 minutes. Before setting alert thresholds for an edge device, answer four questions.

1. How complete is the log, and what cleaning rule should we apply?
2. What is the typical temperature and how wide is its range?
3. Is power explained by voltage and current?
4. Does mean power differ by day?

**Deliver:** cleaned CSV, JSON summary, four figures + dashboard, findings with limitations.

<!--
Speaker notes (0:55:00–0:58:00). Set the scenario and read the four questions. Frame the deliverable as an engineering handover: a manager reads the report and figures, not the notebook. Tell students the demo notebook implements the full pipeline and they will then adapt it in Exercise 3 and the assignment.
-->

---

## The project workflow

```text
load CSV → inspect → clean (record decision) → compute → plot → export
```

| Step | Action | Record |
|---|---|---|
| 1–2 | `read_csv`, shape, `isna`, duplicates | 200 × 6; 56 missing in 53 rows; 0 duplicates |
| 3 | choose `dropna()` or `ffill()` | rows before/after; cost of the choice |
| 4 | NumPy stats, Power check, `groupby` | means, std, 0.005 W, day table |
| 5 | four figures + dashboard | question → chart → file |
| 6 | `to_csv(index=False)`, `savefig` | 147 × 8 CSV; five PNGs; summary JSON |

<!--
Speaker notes (0:58:00–1:01:30). Walk the six-step workflow. Emphasise that every step leaves a recorded artifact: counts before and after cleaning, computed summary, named figure files, exported CSV. Tell students the order matters: clean before compute and plot, export after.
-->

---

## Steps 1–2: load and inspect

```python
df = pd.read_csv("data/week2_sensor_dataset.csv")
df.shape                      # (200, 6)
df.isna().sum()               # Temp 22, Pressure 11, Voltage 23
df.isna().any(axis=1).sum()   # 53
df.duplicated().sum()         # 0
```

- Raw: **200 rows × 6 columns**; **56 missing cells** in **53 rows**; **0 duplicates**.
- Time span **2026-11-01 08:00** → **2026-11-03 09:45** (49.75 h).
- Current and Power are complete; Temperature, Pressure, and Voltage are not.

<!--
Speaker notes (1:01:30–1:05:00). Run the load and audit. Read the numbers: 200 × 6, 56 missing cells in 53 rows, 0 duplicates, time span 49.75 h. Ask which columns are complete and which drive the row loss. Remind students that cleaning must be decided before plotting.
-->

---

## Step 3: make the cleaning decision

```python
clean = df.dropna().copy()   # 147 rows (73.5% kept)
# alternative: df.ffill()    # 200 rows
```

| Policy | Rows | Temperature mean | Cost |
|---|---:|---:|---|
| `dropna()` | **147** | **27.21 °C** | loses 53 rows (26.5%) |
| `ffill()` | 200 | 27.32 °C | invents 56 values; shrinks variance |

- Choose `dropna()` here: the per-row power check needs complete rows; filling would invent values.
- State rows before/after and the cost; unequal day counts (48/72/27) are a limitation.

<!--
Speaker notes (1:05:00–1:09:00). Compare the two policies using the table. Explain why the project chooses dropna: the per-row power check requires complete rows, and filling would invent 56 values. Repeat the cost: 53 rows lost and day counts of 48, 72, and 27. Tell students any justified policy is acceptable in the assignment if it is recorded.
-->

---

<!-- _class: compact -->

## Step 4: compute with NumPy and Pandas

| Temperature (NumPy) | Value |
|---|---:|
| count / mean | 147 / **27.21 °C** |
| median | **27.43 °C** |
| min–max | **20.07–34.78 °C** |
| sample std (`ddof=1`) | **4.17 °C** |
| ≥ 30 °C | **41** rows, mean **32.45 °C** |

- `Power_Calculated` vs `Power`: max abs diff **0.005 W**, mean **0.0023 W**.
- `Resistance`: mean **8.90 Ω**, median **7.16 Ω**, range **3.95–23.49 Ω**.
- Correlation Current–Power **0.998**; Voltage–Current **−0.032**.

| Day | rows | Temp mean | Power mean | Power max |
|---|---:|---:|---:|---:|
| 2026-11-01 | 48 | 27.15 | 20.64 | 35.34 |
| 2026-11-02 | 72 | 27.56 | 19.30 | 36.73 |
| 2026-11-03 | 27 | 26.40 | 20.84 | 34.66 |

<!--
Speaker notes (1:09:00–1:13:00). Walk the summary: NumPy temperature statistics (mean 27.21, median 27.43, range 20.07–34.78, std 4.17, 41 readings ≥ 30 °C), the Power check 0.005 W, Resistance 8.90 Ω, correlations, and the daily table. Note the 0.998 Current–Power correlation is partly definitional. Ask students which numbers belong in the report.
-->

---

<!-- _class: dense -->

## Step 5: four figures that answer four questions

| File | Chart | Question |
|---|---|---|
| `fig1_temperature_timeseries.png` | line | How did Temperature change? |
| `fig2_voltage_current_scatter.png` | scatter | Are Voltage and Current related? |
| `fig3_power_histogram.png` | histogram | What is the distribution of Power? |
| `fig4_mean_power_by_day.png` | bar | How does mean Power compare by day? |

<img src="../demos/artifacts/fig5_sensor_dashboard.png" alt="Four-panel dashboard of the cleaned sensor data: temperature time series, voltage-current scatter, power histogram, and mean power by day" style="width: 520px">

<!--
Speaker notes (1:13:00–1:17:00). Point to each file and its question. Then show the dashboard: four panels, shared super-title, each panel titled and labelled. Explain that the dashboard is a convenience view but the four separate PNGs are the report evidence. Ask students to describe what the scatter and histogram show before reading the next slide.
-->

---

## Step 6: export the cleaned data and figures

```python
cols = ["Timestamp", "Temperature", "Pressure", "Voltage",
        "Current", "Power", "Power_Calculated", "Resistance"]
export_df = clean[cols].copy()
export_df["Timestamp"] = export_df["Timestamp"].dt.strftime("%Y-%m-%d %H:%M:%S")
export_df["Power_Calculated"] = export_df["Power_Calculated"].round(2)
export_df["Resistance"] = export_df["Resistance"].round(2)
export_df.to_csv("artifacts/cleaned_sensor_data.csv", index=False)
reloaded = pd.read_csv("artifacts/cleaned_sensor_data.csv")
reloaded.shape   # (147, 8)
```

- `index=False` avoids an `Unnamed: 0` column on reload.
- Artifacts: `cleaned_sensor_data.csv`, `analysis_summary.json`, five PNGs.
- Reload and check the shape before writing the report.

<!--
Speaker notes (1:17:00–1:20:00). Show the export: eight columns, timestamp formatted, calculated columns rounded to 2 decimals, index=False. Reload and confirm (147, 8). List the artifacts in artifacts/ and stress that the report numbers must match the reloaded CSV and summary JSON.
-->

---

## Reading the results

- **Completeness:** 147 of 200 readings (73.5%); day counts 48 / 72 / 27.
- **Temperature:** mean 27.21 °C, median 27.43 °C, range 20.07–34.78 °C, std 4.17 °C; 41 readings ≥ 30 °C.
- **Power:** Current–Power correlation 0.998 (partly definitional: Power = V × I); Voltage–Current −0.03.
- **Days:** means 20.64, 19.30, 20.84 W; differences < 1.6 W with unequal n — no day effect claimed.
- **Consistency:** recorded Power matches V × I within 0.005 W.

**Limitations:** 49.75-hour span; day 3 is a partial day with the highest missing share (32.5%); small synthetic set; correlation is not causation; resistance unstable at low current (0.51 A → 23.49 Ω).

<!--
Speaker notes (1:20:00–1:23:30). Read the five findings and the limitations. Emphasise what is not claimed: no day effect from three days with unequal counts, no causation from correlation, no extrapolation beyond 50 hours. Ask students which limitation they would put first in a report.
-->

---

## Common pitfalls in the project

- **Saving after `show`:** `plt.savefig` after `plt.show()` can write a blank image.
- **Text timestamps:** parse with `pd.to_datetime` before plotting or grouping.
- **Plotting raw data:** use `clean`, so every figure matches the stated sample.
- **Index in the CSV:** pass `index=False`; otherwise `Unnamed: 0` appears.
- **Missing units / truncated bars:** label axes with units; start bars at zero.

<!--
Speaker notes (1:23:30–1:27:00). Run through the five pitfalls with quick fixes. Ask students to name one they have already hit in Exercises 1–2. Tell them the assignment self-check covers all five, so they should tick them before zipping.
-->

---

<!-- _class: compact -->

## Your turn: lab and assignment briefing

**Exercise 3 (~30 min):** `exercises/exercise_3_visualization.ipynb` — build and save five PNGs (line, scatter, histogram, bar, 1 × 2 subplots) in `figures/`.

**Assignment (20 points):** `assignment/assignment.md` — an analysis package on the sensor data or an approved CSV.

| Criterion | Points |
|---|---:|
| Data audit & cleaning decisions | 4 |
| NumPy & Pandas computations | 5 |
| Figures (≥2 PNGs, titled, labelled) | 5 |
| Report & interpretation (400–600 words) | 4 |
| Reproducibility, "Tools used", self-check | 2 |

> Reference numbers are context, not targets; justify your own cleaning rule.

<!--
Speaker notes (1:27:00–1:37:00). Start the lab: students open Exercise 3 and build the five figures while you circulate for ten minutes. Then brief the assignment: 20 points, five criteria, 400–600 word report with a Tools used disclosure, at least two saved figures and two limitations. Point to assignment/rubric.md and the self-check.
-->

---

## Key takeaways

- Choose the chart for the question: line for time, scatter for two variables, histogram for a distribution, bar for group summaries.
- Label both axes with quantity and unit; start bars at zero; show group sizes.
- Save with `savefig` before `show`; use `dpi=150`; verify the file.
- The pipeline: load → inspect → clean (record) → compute → plot → export → interpret with limitations.
- Canonical results: 147 complete rows; Temperature 27.21 °C mean; Power check 0.005 W; day counts 48/72/27.

<!--
Speaker notes (1:37:00–1:41:00). Summarise the five takeaways and repeat the week takeaway. Connect back to Session 1: the cleaning decision, the shape and axis rules, and the numbers all carry into the figures and the report.
-->

---

## Homework and Week 3 preview

**Before Week 3:**

1. Finish Exercise 3; confirm five PNGs in `figures/`.
2. Complete the assignment; pass the self-check; include the "Tools used" disclosure.
3. Optional: change histogram bins to 5 and 30; note how the picture changes.

**Week 3 — Classical machine learning:**

- Features and labels, train/test split, logistic regression, k-NN, decision trees.
- The habits from this week — inspect, clean, label, state limits — keep ML experiments honest.

<!--
Speaker notes (1:41:00–1:45:00). Assign Exercise 3 and the assignment. Preview Week 3: features and labels, train/test split, logistic regression, k-NN, decision trees. Close by repeating the takeaway and telling students the assignment is due before Week 3, Session 1.
-->
