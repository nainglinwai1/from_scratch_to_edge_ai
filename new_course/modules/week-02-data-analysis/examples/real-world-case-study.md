# Case Study: Three Days of Rooftop Telemetry

**Week 2 — Data Analysis with NumPy, Pandas, and Matplotlib** · **Illustrative composite**

> **Read this first.** This is an original, illustrative composite of a small
> environmental sensor deployment, **not** a report of a specific organisation's
> data. Scenario numbers are invented; software behaviour is supported by the
> sources in §8. The course's verified Week 2 numbers are in the module README
> and instructor guide.

## 1. The situation

A municipal office runs a weather and power-monitoring station on a library roof.
It measures temperature, pressure, voltage, current, and power every 15 minutes
and uploads a CSV at midnight. Before installing an edge device that alerts when
a reading crosses a threshold, the team must decide what "normal" looks like.

The file covers three days, **288 scheduled readings** (96 per day), exported
after a firmware update. Two questions: "Can we trust this file?" and "What
thresholds should we set?"

## 2. First, look at the file

The CSV has a text `Timestamp` and five numeric columns: `Temperature_C`,
`Pressure_hPa`, `Voltage_V`, `Current_A`, and `Power_W`. The audit:

- `df.shape` reports **288 rows × 6 columns**.
- `df.isna().sum()` shows **24 missing cells**: 14 in Temperature, 6 in Pressure,
  and 4 in Voltage; Current and Power have none.
- Those 24 cells sit in **21 rows**, because a few rows lost two readings at once.
- `df.duplicated().sum()` reports **1 duplicate row** from a radio retransmission;
  it is one of the 21 incomplete rows, so cleaning removes it too.
- Timestamps run from 00:00 on day 1 to 23:45 on day 3, with one repeat beside
  the duplicate.

This is the first lesson: "288 rows" is not "288 usable readings". The audit is
cheap and it changes the denominator of every later summary.

## 3. Cleaning is a decision, not a button

The team compares two policies:

| Policy | Rows kept | What happens | Main cost |
|---|---:|---|---|
| Drop rows with any missing value (also removes the duplicate) | 267 | Every retained row has all five readings and the timestamp appears once | 21 rows are lost; if missingness is not random, the sample can be biased |
| Forward-fill each column, then drop duplicates | 287 | No reading is lost | 21 values are invented by copying earlier readings; a firmware gap becomes a fake constant |

They choose **drop**: the power check needs a per-row `Voltage × Current`, and
most gaps cluster during the firmware window, so filling would copy a pre-update
value across a period when conditions may have changed. The cost is 21 rows;
**267 complete rows (92.7%)** remain.

Pandas makes each step explicit — `isna()`, `dropna()`, `duplicated()`,
`drop_duplicates()` [1] — but the record matters more than the method name: state
both row counts, the affected columns, and why one policy was chosen.

## 4. Compute before you plot

On the cleaned rows, NumPy [3] gives mean **18.4 °C**, median **18.7 °C**, min
**11.2 °C**, max **26.9 °C**, and sample std **3.5 °C**. Mean and median are
close, but the 15.7 °C range is wide enough that one temperature threshold would
fire often.

The power check compares `Power_W` with `Voltage_V × Current_A` on the 267 rows:
maximum absolute difference **0.01 W**, consistent with two-decimal rounding.
Current and Power correlate near **0.99** (expected for a mostly resistive load);
Voltage and Current near zero.

Grouping by `Day` [2] gives **84, 96, and 87 complete rows** and mean power
**15.1, 14.4, and 15.0 W**. The means differ by less than 1 W, the group sizes
differ, and the series is only three days long: report "no meaningful difference
established", not "power fell on day 2".

## 5. Figures that answer questions

The analyst saves four figures, each matched to a question:

- a **line plot** of temperature against timestamp, showing the daily rise and
  fall and the gap where rows were removed;
- a **scatter plot** of current against power, showing the tight linear band;
- a **histogram** of power, showing a broad spread from about 6 W to 25 W;
- a **bar chart** of mean power by day, with the row count written in each tick
  label so the reader sees the unequal samples.

Each has a title and unit-labelled axes and is saved before display; Matplotlib's
figure/axes model and `savefig` make that order explicit [4][5]. The report cites
figures by filename and matches the summary table.

## 6. What the team told the office

1. **The file is usable after cleaning, but not complete.** 267 of 288 scheduled
   readings survived; the missing readings cluster around the firmware update.
2. **Record the rule.** Repeating the analysis with `ffill()` gives different daily
   means; state the policy and row count.
3. **Do not set an alert threshold from three days.** The range and unequal
   samples support a monitoring display, not a safety limit. Collect at least two
   weeks, including a weekend, and log firmware windows.
4. **Check units and scaling first.** A second export had pressure in pascals
   instead of hectopascals — 100× too large. An axis label would have caught it.

## 7. Discussion questions and instructor notes

**Q1. Why is the number of rows with missing values (21) smaller than the number
of missing cells (24)?**  
*Answer:* a few rows have two missing cells. `isna().sum()` counts cells;
`isna().any(axis=1).sum()` counts rows. Conflating them gives the wrong denominator
(288 − 24 = 264 instead of 267).

**Q2. The team dropped rows instead of filling them. When would filling be the
better choice?**  
*Answer:* when the gap is short, the series is ordered, other columns are
valuable, and the analysis does not need a complete row — for example, plotting
one temperature series. Filled values are estimates, not measurements, and
variance is understated.

**Q3. Day 2 has the lowest mean power (15.1 → 14.4 → 15.0 W). Is that a real
effect?**  
*Answer:* not established: differences are under 1 W, groups are 84/96/87, and
the record covers three days. You would need more days, per-day variability, and
a check of when missing rows cluster.

**Q4. Why use a histogram for power and a bar chart for daily means?**  
*Answer:* a histogram shows the distribution of one numeric variable across
bins; a bar chart compares one summary value across categories. A line chart
would wrongly imply a continuous order between days, and a histogram of three
numbers would not be informative.

**Q5. What would you check before trusting `Power_W` as a feature for an edge
alert?**  
*Answer:* confirm `Power_W ≈ Voltage_V × Current_A` on cleaned rows (done:
0.01 W), check calibration and units, separate real load spikes from glitches,
and set the alert on a longer baseline.

## 8. Sources consulted

Software behaviour referenced above; scenario numbers are illustrative. All URLs
were opened and checked on 2026-12-30.

1. Pandas. *Working with missing data* (pandas documentation). https://pandas.pydata.org/docs/user_guide/missing_data.html. Accessed 2026-12-30. Describes `isna`, `dropna`, `fillna`, and `ffill`/`bfill` and the trade-offs of each.
2. Pandas. *Group by: split-apply-combine* (pandas documentation). https://pandas.pydata.org/docs/user_guide/groupby.html. Accessed 2026-12-30. Explains the groupby pattern and aggregation over groups.
3. NumPy. *NumPy: the absolute basics for beginners* (NumPy documentation). https://numpy.org/doc/stable/user/absolute_beginners.html. Accessed 2026-12-30. Introduces arrays, shape, dtype, indexing, and vectorised operations.
4. Matplotlib. *Quick start guide* (Matplotlib documentation). https://matplotlib.org/stable/users/explain/quick_start.html. Accessed 2026-12-30. Covers figures, axes, plotting calls, labels, and saving figures.
5. Matplotlib. *matplotlib.pyplot.savefig* (Matplotlib documentation). https://matplotlib.org/stable/api/_as_gen/matplotlib.pyplot.savefig.html. Accessed 2026-12-30. Documents `savefig` arguments such as `dpi` and `bbox_inches`.
6. Pandas. *10 minutes to pandas* (pandas documentation). https://pandas.pydata.org/docs/user_guide/10min.html. Accessed 2026-12-30. Quick reference for Series, DataFrame, selection, filtering, and groupby.
