# Week 2 · Session 2 — Matplotlib and the sensor-data mini-project

| Field | Value |
|---|---|
| **Module** | Week 2 — Data Analysis (From Scratch to Edge AI) |
| **Session** | 2 of 2 |
| **Duration** | 105 minutes (fits a 90–120 minute slot) |
| **Audience** | University students and hobbyists who completed Week 1 and Session 1 |
| **Prerequisites** | Session 1: NumPy arrays, Pandas DataFrames, missing-value cleaning, `groupby` |
| **Materials** | Session 2 slides; `demos/week02_demo_2_visualization_project.ipynb`; `demos/data/week2_sensor_dataset.csv`; `exercises/exercise_3_visualization.ipynb`; `assignment/assignment.md` |
| **Learning objectives addressed** | LO5, LO6, LO7, LO8 (LO1–LO4 revisited in the project) |

> **Week 2 takeaway:** Inspect before you compute: arrays carry a shape and a dtype, tables carry missing values and types, and every cleaning decision changes the summary.

## Session plan

| Time | Section | Content |
|---|---|---|
| 0:00–0:05 | 1. Welcome and recap | Session 1 numbers; why figures; today's goals. |
| 0:05–0:45 | 2. Matplotlib fundamentals | Figure and axes, line, labels, scatter, histogram, bar, subplots, saving, chart choice; Checkpoint 3 (0:38–0:45). |
| 0:45–0:55 | Break | — |
| 0:55–1:27 | 3. Mini-project | Load, clean, compute, plot four figures and a dashboard, export, read results, pitfalls. |
| 1:27–1:37 | 4. Guided lab and assignment briefing | Start Exercise 3; assignment requirements and rubric. |
| 1:37–1:41 | 5. Key takeaways | Summary of both sessions. |
| 1:41–1:45 | 6. Homework and Week 3 preview | Exercise 3, assignment start, bridge to machine learning. |

## 1. Welcome and recap

At the end of Session 1 we had a clean table. You loaded 200 rows and six columns, found 56 missing cells in 53 rows and no duplicates, compared `dropna()` (147 rows) with `ffill()` (200 rows), and saw that the Temperature mean moved from 27.21 °C to 27.32 °C depending on the policy. You also added `Power_Calculated`, checked it against recorded `Power` (largest difference 0.005 W), and grouped by day.

Today uses that table to answer questions with pictures. A list of means cannot show a cluster, a gap, an outlier, or the shape of a distribution; a figure can. The skill is not "make it pretty" — it is **choose the chart that answers the question, label it so a reader cannot misread it, and save it reproducibly.**

By the end of the session you will be able to:

- **LO5** — Build and annotate line, scatter, histogram, and bar charts, combine panels with subplots, and save PNG figures.
- **LO6** — Choose an appropriate chart for a data question and interpret it accurately.
- **LO7** — Complete the end-to-end analysis: load, inspect, clean, compute, plot, and export.
- **LO8** — Report your decisions, results, and limitations in a short written analysis.

The demo notebook is `demos/week02_demo_2_visualization_project.ipynb`; run it from `demos/`. Its outputs go to `demos/artifacts/`: `cleaned_sensor_data.csv`, `analysis_summary.json`, and five PNG figures.

## 2. Matplotlib fundamentals

### 2.1 Figure and axes

Matplotlib has two layers. A **Figure** is the whole canvas (the image you save). An **Axes** is one plotting panel inside it — the region with x- and y-axes where data is drawn. A figure can hold one axes or many.

You can drive Matplotlib through the `plt.*` functions, which act on the "current" figure and axes, or through explicit objects:

```python
import matplotlib.pyplot as plt

fig, ax = plt.subplots(figsize=(7, 3.5))
ax.plot([0, 1, 2, 3, 4, 5], [21.0, 22.4, 21.8, 23.5, 24.1, 23.2])
ax.set_title("Example: temperature over six readings")
ax.set_xlabel("Reading index")
ax.set_ylabel("Temperature (°C)")
plt.show()
```

For one panel, both styles produce the same picture. For subplots and saved figures, the explicit `fig, ax` style is clearer: you always know which axes you are labelling and which figure you are saving. Use `ax.set_title`, `ax.set_xlabel`, and `ax.set_ylabel` on an axes object; `plt.title`, `plt.xlabel`, and `plt.ylabel` act on the current axes.

### 2.2 Line plots

A line plot connects ordered points. Use it when the x-axis has an order that matters — usually time. On the cleaned sensor data (147 rows), plot Temperature against Timestamp:

```python
fig, ax = plt.subplots(figsize=(9, 3.6))
ax.plot(clean["Timestamp"], clean["Temperature"], color="tab:red", linewidth=1.2)
ax.set_title("Temperature over 50 hours (cleaned data, n = 147)")
ax.set_xlabel("Timestamp (15-minute readings)")
ax.set_ylabel("Temperature (°C)")
ax.grid(True, alpha=0.3)
fig.autofmt_xdate()
fig.tight_layout()
plt.show()
```

The series swings between **20.07 °C** and **34.78 °C** around a mean of **27.21 °C**; there is no simple upward or downward trend across the 49.75 hours. The line also shows where rows were removed: a gap between two timestamps is a clue that the cleaning rule dropped rows there. That is why a line plot of a time series is more informative than a bar chart of the same values.

### 2.3 Titles, labels, legends, and grid

A reader who sees only the picture must still know what it shows:

- **Title** states the question or subject, including the cleaned sample size when it matters.
- **x-axis label** names the quantity and unit: `Timestamp`, `Voltage (V)`, `Power (W)`.
- **y-axis label** names the quantity and unit: `Temperature (°C)`, `Current (A)`, `Number of readings`.
- **Legend** appears only when two or more series share an axes; one series is named by the title and y-label.
- **Grid** helps read values if it is light (`alpha=0.3`) and sits behind the data (`ax.set_axisbelow(True)`).

A missing unit is a real error, not a cosmetic one: `20` could be 20 W, 20 mV, or 20 °C.

### 2.4 Figure size, colours, markers, and styles

`figsize=(width, height)` is in inches; the saved pixel size is `figsize × dpi`. A 9 × 3.6 inch figure at 150 dpi is nominally `9 × 150 = 1350` pixels wide and `3.6 × 150 = 540` pixels tall (cropping with `bbox_inches="tight"` can trim a few pixels). Use a wide, short figure for a time series and a squarer figure for a scatter or histogram.

Useful options on `plot` and `scatter`: `color`, `linewidth`, `marker` (`"o"`), `linestyle`, and `alpha` (0 = transparent, 1 = opaque). Partial transparency helps when points overlap. The `tab:` colour names (`tab:blue`, `tab:red`, `tab:green`, `tab:purple`) are distinguishable in the default palette. Do not rely on colour alone to carry meaning: label series or use different markers and line styles too.

### 2.5 Scatter plots

A scatter plot places one point per observation at `(x, y)`. Use it for two numeric variables when you want to see a relationship, a cluster, or outliers.

```python
fig, ax = plt.subplots(figsize=(6.2, 4.0))
ax.scatter(clean["Voltage"], clean["Current"], color="tab:purple", alpha=0.7)
ax.set_title("Voltage vs Current (cleaned data)")
ax.set_xlabel("Voltage (V)")
ax.set_ylabel("Current (A)")
ax.grid(True, alpha=0.3)
plt.show()
```

On the cleaned data, the correlation between Voltage and Current is **−0.03**. The scatter is a diffuse cloud with no linear pattern, and that is the finding: in this log, Voltage and Current vary independently. Correlation measures the strength of a *linear* association; a value near zero does not prove "no relationship" of any kind, but here the scatter confirms the picture.

### 2.6 Histograms

A histogram groups one numeric variable into bins and draws a bar for the count in each bin. Use it for the distribution of a single variable: centre, spread, skew, and gaps.

```python
fig, ax = plt.subplots(figsize=(6.5, 4.0))
ax.hist(clean["Power"], bins=15, color="tab:green", edgecolor="black", linewidth=0.6)
ax.set_title("Distribution of Power (cleaned data, n = 147)")
ax.set_xlabel("Power (W)")
ax.set_ylabel("Number of readings")
ax.grid(True, axis="y", alpha=0.3)
ax.set_axisbelow(True)
plt.show()
```

Power ranges from **6.11 W** to **36.73 W**, with mean **20.02 W** and median **19.55 W**; the 15 bins spread the 147 readings across that range. The number of bins is a choice: too few bins hide shape, too many make noise look like structure. Fifteen is a reasonable starting point for 147 values; try a few values and describe what changes. Use `edgecolor="black"` with a light fill so adjacent bins stay distinguishable.

### 2.7 Bar charts

A bar chart compares one summary value across categories. Compute the summary *before* plotting:

```python
by_day = clean.groupby("Day")["Power"].agg(["count", "mean"]).round(2)

labels = [f"{day}\n(n = {int(count)})" for day, count in by_day["count"].items()]
fig, ax = plt.subplots(figsize=(6.8, 4.0))
bars = ax.bar(labels, by_day["mean"], color=["tab:blue", "tab:orange", "tab:green"],
              edgecolor="black", linewidth=0.6)
ax.set_title("Mean Power by Day (cleaned data)")
ax.set_xlabel("Day (number of complete readings)")
ax.set_ylabel("Mean Power (W)")
ax.set_ylim(0, 25)
ax.grid(True, axis="y", alpha=0.3)
ax.set_axisbelow(True)
plt.show()
```

The bars show mean Power of **20.64 W** (48 rows), **19.30 W** (72 rows), and **20.84 W** (27 rows). Two rules make bars honest: start the y-axis at **zero** (a truncated axis exaggerates differences), and show the group size when the groups differ, which they do here. The days differ by less than 1.6 W while the sample counts differ by almost 3×; that is not evidence of a real day effect.

### Check your understanding 1 — line or bar?

You have mean Power for three days (20.64, 19.30, 20.84 W) and 147 individual Power readings. Which chart would you use for each, and why?

<details>
<summary>Show answer</summary>

Daily means: a **bar chart** (three categories compared on one summary, y-axis from zero, counts shown). Individual readings: a **histogram** (distribution of one numeric variable). A line chart is wrong for the days because they are categories, not a continuous ordered sequence.

</details>

### 2.8 Subplots

`plt.subplots(rows, cols, figsize=...)` returns the figure and an array of axes. Index the axes object like an array and label each panel separately:

```python
fig, axes = plt.subplots(2, 2, figsize=(12, 7.5))

axes[0, 0].plot(clean["Timestamp"], clean["Temperature"], color="tab:red")
axes[0, 0].set_title("Temperature over time")
axes[0, 0].set_xlabel("Timestamp")
axes[0, 0].set_ylabel("Temperature (°C)")

axes[1, 0].hist(clean["Power"], bins=15, color="tab:green", edgecolor="black")
axes[1, 0].set_title("Distribution of Power")
axes[1, 0].set_xlabel("Power (W)")
axes[1, 0].set_ylabel("Number of readings")

# ... the other two panels ...
fig.suptitle("Week 2 sensor station — cleaned data (n = 147)")
fig.tight_layout(rect=[0, 0, 1, 0.97])
plt.show()
```

`fig.suptitle` gives the whole figure a title; each panel keeps its own. `tight_layout` fixes overlapping labels; the `rect` argument leaves room for the super-title. The demo saves this 2 × 2 grid as `fig5_sensor_dashboard.png`.

### 2.9 Saving figures

```python
fig.savefig("figures/fig1_temperature_timeseries.png", dpi=150, bbox_inches="tight")
```

`dpi=150` gives a sharp PNG without a huge file. `bbox_inches="tight"` trims excess whitespace. **Call `savefig` before `plt.show()`**: `show()` can clear the current figure, so a later `plt.savefig` may write an empty image. When you use the object interface, call `fig.savefig(...)`; with the pyplot interface, `plt.savefig(...)` acts on the current figure. Print the path after saving and verify that the file exists and is not tiny. A folder of saved figures plus an executed notebook is reproducible evidence; a screenshot is not.

### Check your understanding 2 — pixels and save order

1. A figure is 8 × 4 inches saved at 200 dpi. What is its nominal pixel size?
2. What can happen if `plt.savefig` is called after `plt.show()`?

<details>
<summary>Show answer</summary>

1. `8 × 200 = 1600` pixels wide and `4 × 200 = 800` pixels tall (before `bbox_inches="tight"` cropping).
2. `show()` can clear the current figure, so the saved file may be blank or missing the plotted data. Save before showing.

</details>

### 2.10 Choosing the right chart

| Question | Chart | x-axis | y-axis |
|---|---|---|---|
| How does a value change over time? | line | time | value with unit |
| Are two numeric variables related? | scatter | variable 1 (unit) | variable 2 (unit) |
| What is the distribution of one variable? | histogram | value (unit), binned | count or frequency |
| How do groups compare on one summary? | bar | group | summary with unit |
| How are parts of one whole split? | stacked bar or pie (few parts) | — | share |

Common misleading choices: a line chart across unordered categories (the line implies a sequence that does not exist); a bar chart with a truncated y-axis; a pie chart with a dozen slices; two series with no legend; and axes without units. A chart that misleads is worse than no chart.

### Check your understanding 3 — read and choose (Checkpoint 3)

1. You want to show the distribution of Pressure across 147 readings. Which chart type, and what goes on each axis?
2. You want to show how Power changed over the 50 hours. Which chart type, and what goes on each axis?
3. A scatter of Voltage against Current has correlation −0.03. What does that tell you, and what does it **not** tell you?
4. A bar chart of mean Power by day has group sizes 48, 72, and 27. What caveat must accompany a comparison of the bar heights?

<details>
<summary>Show answer</summary>

1. A histogram: x-axis Pressure (hPa) divided into bins, y-axis number of readings (frequency).
2. A line plot: x-axis Timestamp, y-axis Power (W). Time is ordered.
3. It shows no meaningful *linear* relationship between Voltage and Current in this sample. It does not prove there is no relationship of another shape, and it says nothing about causation.
4. The groups have different sample sizes, so a mean over 27 readings is less precise than one over 72. Report the counts and do not over-read small differences.

</details>

## 3. Mini-project: a 50-hour sensor log

### 3.1 The brief

A remote station logged temperature, pressure, voltage, current, and power every 15 minutes. Before setting alert thresholds for an edge device, answer four questions:

1. How complete is the log, and what cleaning rule should we apply?
2. What is the typical temperature and how wide is its range?
3. Is power explained by voltage and current?
4. Does mean power differ by day?

Deliver a cleaned CSV, a JSON summary, at least four figures (saved as PNGs), and a short set of findings with limitations.

### 3.2 Step 1 — Load and inspect

`df.shape` is `(200, 6)`. `df.isna().sum()` gives Temperature 22, Pressure 11, Voltage 23, Current 0, Power 0: **56 missing cells** in **53 rows** (50 rows with one missing cell and 3 rows with two). `df.duplicated().sum()` is **0**. The timestamps run from **2026-11-01 08:00** to **2026-11-03 09:45**, 200 readings at 15-minute spacing, a span of 49.75 hours.

### 3.3 Step 2 — Make and record the cleaning decision

The project chooses `dropna()`:

```python
clean = df.dropna().copy()
```

This keeps **147 of 200 rows** (`147 / 200 = 73.5%`). The alternative `ffill()` keeps 200 rows but moves the Temperature mean to **27.32 °C** (median 27.34 °C) and invents values in the gaps. The project needs per-row consistency for the power check, so dropping is the better fit; the loss of 53 rows and the unequal day counts are stated as limitations. Whatever you choose, record the row counts before and after and the reason.

### 3.4 Step 3 — Compute

After cleaning, parse the timestamp, add `Day`, and add `Power_Calculated` and `Resistance`. The NumPy statistics on the 147 Temperature values are:

| Statistic | Value |
|---|---:|
| count | 147 |
| mean | 27.21 °C |
| median | 27.43 °C |
| min | 20.07 °C |
| max | 34.78 °C |
| sample std (`ddof=1`) | 4.17 °C |
| readings ≥ 30 °C | 41 (mean 32.45 °C) |
| readings < 25 °C | 50 (mean 22.49 °C) |

Check `Power_Calculated = Voltage × Current` against the recorded `Power`: the maximum absolute difference is **0.005 W** and the mean is **0.0023 W**, consistent with two-decimal rounding. `Resistance` has mean **8.90 Ω**, median **7.16 Ω**, and range **3.95–23.49 Ω**. The correlation between Current and Power is **0.998**; between Voltage and Current it is **−0.032**.

The daily summary (cleaned) is:

| Day | rows | Temperature mean (°C) | Power mean (W) | Power max (W) |
|---|---:|---:|---:|---:|
| 2026-11-01 | 48 | 27.15 | 20.64 | 35.34 |
| 2026-11-02 | 72 | 27.56 | 19.30 | 36.73 |
| 2026-11-03 | 27 | 26.40 | 20.84 | 34.66 |

### 3.5 Step 4 — Four figures that answer four questions

| File | Chart | Question it answers |
|---|---|---|
| `fig1_temperature_timeseries.png` | line | How did Temperature change over 50 hours? |
| `fig2_voltage_current_scatter.png` | scatter | Are Voltage and Current related? |
| `fig3_power_histogram.png` | histogram | What is the distribution of Power? |
| `fig4_mean_power_by_day.png` | bar | How does mean Power compare by day? |
| `fig5_sensor_dashboard.png` | 2 × 2 subplots | All four views in one figure |

Each figure has a title and unit-labelled axes. The line plot uses 147 points on a datetime axis; the scatter uses 147 points with `alpha=0.7`; the histogram uses 15 bins; the bar chart starts at zero and puts `(n = 48)`, `(n = 72)`, `(n = 27)` in the tick labels. The dashboard repeats the four panels with a shared super-title.

### 3.6 Step 5 — Export

Save the cleaned table with eight columns — `Timestamp`, `Temperature`, `Pressure`, `Voltage`, `Current`, `Power`, `Power_Calculated`, `Resistance` — to `cleaned_sensor_data.csv` with `index=False`, rounding the two calculated columns to 2 decimals for readability. Reload the file and confirm the shape is `(147, 8)`. Save `analysis_summary.json` with the counts and summary numbers so the report can cite one source. Check every artifact exists and print its size.

### 3.7 Reading the results

- **Completeness.** 147 of 200 readings are complete (73.5%). Raw rows per day are 64, 96, and 40 (day 3 is a partial day ending at 09:45); `dropna()` removes 16, 24, and 13 rows (25.0%, 25.0%, 32.5%), leaving 48, 72, and 27. Daily means therefore rest on different sample sizes.
- **Temperature.** Mean 27.21 °C, median 27.43 °C, range 20.07–34.78 °C, sample std 4.17 °C. It swings between roughly 20 and 35 °C with no simple trend over the 50 hours.
- **Power.** Current and Power correlate at 0.998; Voltage and Current at −0.03. This is expected: recorded Power is derived from Voltage × Current, so the strong correlation is partly definitional, not an independent discovery. The scatter shows no linear Voltage–Current relationship.
- **Days.** Mean Power is 20.64, 19.30, and 20.84 W. The differences are under 1.6 W and the group sizes differ; do not claim a day effect from three days.
- **Consistency.** Recorded Power agrees with Voltage × Current within 0.005 W.

Limitations to state: the log covers only 49.75 hours; day 3 is a partial day and has the highest missing share (32.5%); daily means use 48, 72, and 27 rows; the data is a small synthetic teaching set; correlation does not establish causation; and resistance is unstable at low current (0.51 A gives 23.49 Ω).

### 3.8 Common pitfalls in the project

- **Saving after `show`.** `plt.savefig` after `plt.show()` can write a blank image; save first, then display.
- **Unparsed timestamps.** Plotting text timestamps gives crowded categorical ticks; parse with `pd.to_datetime`.
- **Using raw data after cleaning.** Plot and summarise `clean`, not `df`, so every figure matches the stated sample.
- **Index in the export.** `to_csv` without `index=False` adds an `Unnamed: 0` column on reload.

### Check your understanding 4 — project reasoning (Checkpoint 3B)

1. Why does the project drop rows instead of filling them?
2. Why is the Current–Power correlation 0.998 not surprising?
3. What does `index=False` prevent when exporting the CSV?
4. Name two limitations you would write in the report.

<details>
<summary>Show answer</summary>

1. The analysis needs per-row consistency for `Power = Voltage × Current`; filling would invent readings and change the summary (the Temperature mean moves from 27.21 to 27.32 °C). The cost is losing 53 rows, which is reported.
2. Recorded Power is computed from Voltage × Current (rounded to 2 decimals), so the two are nearly the same quantity; the correlation is partly definitional.
3. It stops pandas writing its row index as an extra column, which would reload as `Unnamed: 0`.
4. Any two of: short 49.75-hour span; unequal complete rows per day (48/72/27); small synthetic dataset; missingness may not be random; correlation is not causation; resistance unstable at low current; cleaning rule loses 26.5% of rows.

</details>

## 4. Common misconceptions

**"A fancier chart is a better chart."** 3-D bars, gradients, and shadows obscure values. A plain 2-D bar, scatter, or histogram with labelled axes communicates more. Use colour and decoration only when they carry meaning.

**"A line chart suits any x-axis."** Lines imply order and continuity. Temperature over time is a line; mean Power for three separate days is a bar. Connecting categories invents a path between them that the data does not contain.

**"Correlation of 0.998 proves one variable causes the other."** On this dataset, Power is calculated as Voltage × Current, so the near-perfect Current–Power correlation is partly definitional. Even for independent measurements, a strong correlation is not evidence of causation.

**"A bar chart can start at the smallest value to show the differences."** Truncating the y-axis makes a 1 W difference look like a 3× gap. Bars encode length, so their baseline must be zero; use a line or point plot if you need to zoom into small changes.

**"The number of histogram bins is neutral."** Too few bins merge distinct clusters; too many turn sampling noise into spikes. State the bin count, try a couple of values, and check that the shape you describe holds.

## 5. Guided lab and assignment briefing

Start **Exercise 3 — Matplotlib charts** (`exercises/exercise_3_visualization.ipynb`, about 30 minutes). The setup cell loads and cleans the data; you build and save five figures into `figures/`: a Temperature line, a Voltage–Current scatter, a Power histogram, a mean-Power-by-day bar chart with counts, and a 1 × 2 subplot grid. Check your axis labels, units, titles, and the order of `savefig` and `show`.

The **Week 2 assignment** (20 points, `assignment/assignment.md`) asks for a small analysis package on the provided sensor dataset or an instructor-approved CSV:

- an executed notebook with audit, cleaning comparison, NumPy and Pandas computations, figures, and exports;
- `cleaned_sensor_data.csv` and `summary.csv`;
- at least two saved PNG figures (one time series and one other chart type), each with titles and unit-labelled axes;
- a 400–600 word report with the required "Tools used" disclosure and at least two limitations.

The rubric in `assignment/rubric.md` has five criteria totaling 20 points: data audit and cleaning decisions (4), NumPy and Pandas computations (5), figures (5), report and interpretation (4), and reproducibility, disclosure, and self-check (2). The reference numbers in this lesson are context, not targets: if you choose `ffill()` or an approved dataset, your numbers will differ, and that is acceptable when the method and the reasoning are consistent.

## 6. Key takeaways

- A figure answers a question. Choose the chart from the question: line for time, scatter for two variables, histogram for a distribution, bar for group summaries.
- Label every axis with the quantity and unit; start bars at zero; show group sizes when they differ; name the cleaned sample size.
- Save with `savefig` before `show`, use `dpi=150` for a sharp PNG, and verify the file exists.
- The project pipeline is: load → inspect → clean (and record the decision) → compute → plot → export → interpret with limitations.
- Cleaning changes everything downstream: 147 complete rows, temperature mean 27.21 °C, Power check 0.005 W, and day counts 48/72/27.

## 7. Homework and Week 3 preview

**Homework (before Week 3):**

1. Finish Exercise 3 and confirm all five PNGs exist in `figures/`.
2. Complete the Week 2 assignment. Work through the self-check in `assignment.md` before zipping; include the "Tools used" disclosure.
3. Optional: re-run Demo 2 and change the histogram bins to 5 and 30; note in one sentence how the picture changes.
4. Read the assignment rubric once so you know how the 20 points are allocated.

**Week 3 — Classical machine learning.** The cleaned table from this week is the kind of input a model consumes. Next week you will define features and labels, split data into training and test sets, and train and evaluate models such as logistic regression, k-nearest neighbours, and decision trees. The habits you practised here — inspecting data, recording cleaning decisions, labelling axes, and stating limitations — are the same ones that keep a machine-learning experiment honest.
