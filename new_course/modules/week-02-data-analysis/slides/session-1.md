---
marp: true
theme: week08
paginate: true
size: 16:9
footer: From Scratch to Edge AI · Week 2 · Session 1
---

<!-- _class: lead -->

# Data analysis with NumPy and Pandas

## Week 2 · Session 1 — From Python lists to trustworthy tables

105 minutes · Laptop or Colab · Dataset: `week2_sensor_dataset.csv`

> **Week 2 takeaway:** Inspect before you compute: arrays carry a shape and a dtype, tables carry missing values and types, and every cleaning decision changes the summary.

<!--
Speaker notes (0:00–0:01:30). Welcome to Week 2. Week 1 gave you Python; today you meet NumPy and Pandas. State the takeaway sentence aloud and explain that every number today comes from the 200-row sensor log. Tell students the break is at 0:40 and that the demo notebook is `week02_demo_1_numpy_pandas.ipynb`.
-->

---

## Where we are: from Python to data

| Week | Question | What you build |
|---|---|---|
| 1 | How do I write Python? | Lists, loops, functions, a sensor script |
| **2 (now)** | How do I turn a raw file into trustworthy numbers? | Cleaned data, summaries, figures, a report |
| 3 | How do I learn a model from data? | Features, labels, a classifier, metrics |

- **Session 1 (today):** NumPy arrays and Pandas tables on `week2_sensor_dataset.csv`.
- **Session 2:** Matplotlib figures and an end-to-end mini-project on the same log.

<!--
Speaker notes (0:01:30–0:03:00). Place Week 2 between Python and machine learning. Session 1 builds arrays and tables; Session 2 draws figures and runs the project. Emphasise that cleaning decisions feed every later number.
-->

---

## Session 1 at a glance

**By the end of this session you can:**

- **LO1** — Create, inspect, reshape, index, and slice NumPy arrays; explain `shape`, `ndim`, `size`, `dtype`.
- **LO2** — Apply vectorised arithmetic, statistics with `axis`, boolean masks, and seeded random draws.
- **LO3** — Load and inspect a CSV with Pandas; select, filter, sort, and audit missing values.
- **LO4** — Clean with a justified policy, add calculated columns, and summarise with `groupby`.

**Agenda:** Welcome (5) → NumPy (35) → Break at 0:40 (10) → Pandas (28) → Checkpoint 2 (5) → Answers & misconceptions (8) → Practice (7) → Wrap-up (7) — total 105 min

<!--
Speaker notes (0:03:00–0:05:00). Walk the four objectives quickly and the agenda. Point out Checkpoint 1 at 0:33 and Checkpoint 2 at 1:18; both have answer slides. Mention the 10-minute break at 0:40.
-->

---

## Why NumPy? Lists versus arrays

| | Python list | NumPy array |
|---|---|---|
| Element types | can mix | one `dtype` |
| `a + b` | concatenates | element-wise |
| `a * 2` | repeats the list | doubles each value |
| Shape | not stored | `shape`, `ndim`, `size` |
| Speed | Python loop | compiled C loop |

> **Vectorisation:** write the operation on the whole array; NumPy applies it element by element.

<!--
Speaker notes (0:05:00–0:08:00). Contrast a list and an array: mixed types vs one dtype, concatenation vs element-wise `+`, and no shape vs shape, ndim, size. Explain vectorisation as the loop moving into compiled NumPy code.
-->

---

## Creating arrays and data types

```python
import numpy as np

readings = np.array([22.5, 23.1, 22.8, 24.0, 23.5])
print(readings.dtype)   # float64
print(readings.shape)   # (5,)

np.arange(0, 1, 0.25)   # [0.   0.25 0.5  0.75]
np.linspace(0, 1, 5)    # [0.   0.25 0.5  0.75 1.  ]
np.zeros((2, 3)); np.ones(4)
```

- Whole numbers → `int64`; decimals → `float64`; mixing promotes to float.
- `arange` excludes the stop; `linspace` includes both ends and fixes the count.

<!--
Speaker notes (0:08:00–0:11:30). Run the array creation examples. Ask students to predict the dtype of a list of decimals and of a list of whole numbers before revealing. Stress the difference between arange (exclusive stop) and linspace (inclusive, fixed count).
-->

---

## Shape, dimensions, and reshape

```python
matrix = np.array([[1, 2, 3, 4],
                   [5, 6, 7, 8],
                   [9, 10, 11, 12]])
matrix.shape   # (3, 4)
matrix.ndim    # 2
matrix.size    # 12
matrix.reshape(4, 3)         # 4 rows x 3 cols, row-major
matrix.reshape(2, -1).shape  # (2, 6)
```

- Element count is preserved: `3 × 4 = 4 × 3 = 2 × 6 = 12`.
- `-1` infers the missing dimension; a mismatched product raises `ValueError`.
- Reshape is not a transpose: use `matrix.T` for that.

<!--
Speaker notes (0:11:30–0:15:00). Draw the 3×4 matrix on the board. Show 3×4 = 12; reshape to 4×3 and to 2×-1. Ask what `-1` must be. Warn that reshape is row-major and not a transpose; a mismatched product raises ValueError.
-->

---

## Indexing and slicing

```python
matrix[1, 2]      # 7    row 1, column 2
matrix[1]         # row 1: [5 6 7 8]
matrix[:, 2]      # column 2: [3 7 11]
matrix[:2, :2]    # top-left 2 x 2 block

readings[0]       # 22.5
readings[-1]      # 23.5
readings[:3]      # first three: [22.5 23.1 22.8]
```

- Indices start at 0; `:` means all positions on that axis.
- Slices are **views**: use `.copy()` when you need an independent array.

<!--
Speaker notes (0:15:00–0:18:30). Demo the six indexing expressions live. Point out `matrix[:, 2]` as all rows of column 2. Mention that slices are views and `.copy()` makes an independent array; keep this brief for beginners.
-->

---

## Vectorisation and arithmetic

```python
base = np.array([12.1, 12.2, 11.9, 12.0])
noise = np.array([0.1, -0.05, 0.2, -0.1])

actual = np.round(base + noise, 2)
# [12.2  12.15 12.1  11.9 ]
actual * 1000
# [12200. 12150. 12100. 11900.]
```

- Same shape → element by element; a scalar broadcasts to every element.
- `[[1, 2, 3], [4, 5, 6]] + np.array([10, 20, 30])` adds to each row.

<!--
Speaker notes (0:18:30–0:22:30). Work the voltage example by hand: 12.1 + 0.1 = 12.2, 12.2 − 0.05 = 12.15, and so on; ×1000 gives millivolts. Show the 2-D + 1-D broadcasting example and ask which shape the 1-D array matches.
-->

---

## Statistics and the `axis` argument

```python
sensor_matrix = np.array([
    [20., 21., 22., 23.],   # sensor 1
    [24., 25., 26., 27.],   # sensor 2
    [28., 29., 30., 31.],   # sensor 3
])
sensor_matrix.mean(axis=1)   # [21.5 25.5 29.5]  per sensor
sensor_matrix.mean(axis=0)   # [24. 25. 26. 27.]  per reading
sensor_matrix.mean()         # 25.5
```

- `axis=0` collapses rows → one result per **column**; `axis=1` → per **row**.
- `np.std` defaults to `ddof=0`; pandas `.std()` defaults to `ddof=1`. State which you use.

<!--
Speaker notes (0:22:30–0:26:30). Show axis=0 versus axis=1 on the 3×4 matrix: 21.5, 25.5, 29.5 for rows and 24–27 for columns. Ask students to predict which axis gives four numbers. State the ddof difference between NumPy and pandas.
-->

---

## Boolean indexing

```python
high = actual > 12.0
# [ True  True  True False]
actual[high]              # [12.2  12.15 12.1 ]
int(high.sum())           # 3
actual[high].mean()       # 12.15

band = (actual >= 12.0) & (actual <= 12.15)   # parentheses!
actual[band]              # [12.15 12.1 ]
```

- Cleaned dataset: `Temperature >= 30` → **41** rows, mean **32.45 °C**; `< 25` → **50** rows.
- Use `&`, `|`, `~`; Python's `and`/`or` raise `ValueError` on arrays.

<!--
Speaker notes (0:26:30–0:30:00). Build the mask `actual > 12.0`, show it selects three values, and compute the mean 12.15. Emphasise parentheses in `(a >= 20) & (a <= 30)` and the difference from Python `and`. Quote the dataset counts 41 and 50.
-->

---

## Random numbers with a seed

```python
rng = np.random.default_rng(42)
humidity = rng.integers(50, 101, size=10)
# [54 89 83 72 72 93 54 85 60 54]
print(humidity.mean())          # 71.6
print(humidity[humidity >= 75]) # [89 83 93 85]

rng2 = np.random.default_rng(42)
repeated = rng2.integers(50, 101, size=10)
print(np.array_equal(humidity, repeated))   # True
```

- `high` is exclusive: `integers(50, 101)` gives 50–100.
- A fresh generator with the same seed repeats the sequence; the same generator advances.

<!--
Speaker notes (0:30:00–0:33:00). Create `default_rng(42)` and show the 10 integers. Explain that `high` is exclusive. Repeat with a fresh generator and show True; then explain that reusing the same generator advances it. Stress recording seeds.
-->

---

## Checkpoint 1 — NumPy

**Work alone for 4 minutes, then compare with a neighbour.**

1. `a = np.arange(24).reshape(4, -1)` — what is `a.shape`, and what is `a.mean(axis=1)`?
2. `v = np.array([11.5, 12.0, 12.5, 11.0])` — how many values are ≥ 12.0, and what is their mean?
3. Write a boolean expression for temperatures between 20 and 30 °C inclusive.
4. Why does `np.random.default_rng(42)` repeat the same draws when the snippet is run twice?

<!--
Speaker notes (0:33:00–0:37:00). Give students four minutes: `arange(24).reshape(4, -1)`, the mask and count for `v`, the band expression, and the seed question. Circulate; do not reveal answers yet. Start a timer.
-->

---

## Checkpoint 1 — answers

1. `shape = (4, 6)`; rows 0–5, 6–11, 12–17, 18–23 → means **2.5, 8.5, 14.5, 20.5**.
2. Mask `[False, True, True, False]`; values `[12.0, 12.5]`; mean `25 / 2 =` **12.25**.
3. `(temps >= 20) & (temps <= 30)` — each comparison in parentheses.
4. The seed fixes the starting state; the calls are made in the same order, so the sequence repeats. Reusing the same generator continues the sequence instead.

<p class="note">Units: temperature °C, voltage V, humidity %; check them before reporting a number.</p>

<!--
Speaker notes (0:37:00–0:40:00). Work each answer with the arithmetic: shape (4, 6), row means 2.5/8.5/14.5/20.5; mask selects 12.0 and 12.5, mean 12.25; parentheses; seed resets state. Ask one student to explain the seed answer. Then take the break at 0:40.
-->

---

## From arrays to tables: Series and DataFrame

```python
s = pd.Series([10, 20, 30], index=["A", "B", "C"], name="count")

df_mock = pd.DataFrame({
    "Sensor_ID": ["S1", "S2", "S3", "S4"],
    "Temperature": [22.1, 23.4, 21.0, 22.8],
    "Status": ["Active", "Active", "Error", "Active"],
})
df_mock.shape      # (4, 3)
```

- **Series** = one labelled column (values + index).
- **DataFrame** = table of columns sharing a row index; mixed dtypes allowed.
- Default index is `0, 1, 2, …`; labels can be strings or dates.

<!--
Speaker notes (0:50:00–0:53:30). Introduce Series as one labelled column and DataFrame as a table of columns. Run the small examples; point out mixed dtypes and the shared row index. Ask for the shape of the mock DataFrame before showing (4, 3).
-->

---

## Loading and inspecting the sensor log

```python
df = pd.read_csv("data/week2_sensor_dataset.csv")
df.shape        # (200, 6)
df.head(3)      # first three rows
df.info()       # non-null counts and dtypes
df.describe().round(2)
```

| Column | Non-null | Missing |
|---|---:|---:|
| Timestamp | 200 | 0 |
| Temperature | 178 | 22 |
| Pressure | 189 | 11 |
| Voltage | 177 | 23 |
| Current | 200 | 0 |
| Power | 200 | 0 |

<p class="note">Pandas 3.0 stores Timestamp as <code>str</code>; describe() skips missing values and uses ddof=1.</p>

<!--
Speaker notes (0:53:30–0:57:00). Load the real CSV. Read the shape (200, 6) and the non-null counts 178, 189, 177, 200, 200. Note that Pandas 3.0 shows Timestamp as `str`; describe skips NaN and uses ddof=1. Ask which columns are complete.
-->

---

## Selecting rows and columns

```python
temps = df["Temperature"]          # Series, shape (200,)
subset = df[["Timestamp", "Voltage", "Current"]]  # DataFrame (200, 3)

df.loc[0, "Timestamp"]             # 2026-11-01 08:00:00
df.iloc[0, 0]                      # same value
df.loc[0:2, ["Timestamp", "Temperature"]]  # rows 0, 1, 2
```

- One pair of brackets → Series; two pairs → DataFrame.
- `.loc` is label-based and **inclusive** on both ends; `.iloc` is position-based.
- `.loc[0:2]` returns 3 rows, unlike Python's `0:2` slice.

<!--
Speaker notes (0:57:00–1:00:30). Show the difference between `df['Temperature']` (Series) and `df[['Timestamp', ...]]` (DataFrame). Demo `.loc` and `.iloc`; stress that `.loc[0:2]` returns three rows, unlike a Python slice.
-->

---

## Filtering and sorting

```python
high_current = df[df["Current"] > 2.0]        # 73 raw rows
warm = df[(df["Temperature"] >= 30.0) &
          (df["Voltage"] > 12.0)]             # 21 raw rows

top = df.sort_values("Power", ascending=False).head(3)
```

| Timestamp | Voltage | Power |
|---|---:|---:|
| 2026-11-02 15:30:00 | 12.41 | 36.73 |
| 2026-11-02 19:15:00 | NaN | 36.34 |
| 2026-11-02 08:00:00 | 12.15 | 35.72 |

> The 36.34 W row has no Voltage. It disappears after cleaning; the clean top three are 36.73, 35.72, 35.68 W.

<!--
Speaker notes (1:00:30–1:04:00). Filter Current > 2.0 (73 raw rows) and the combined condition (21). Sort by Power and show the top three: 36.73, 36.34 with NaN Voltage, 35.72. Leave the question: what happens after cleaning? Answer: 36.34 disappears.
-->

---

<!-- _class: compact -->

## Missing values: 56 cells in 53 rows

```python
df.isna().sum()                # Temperature 22, Pressure 11, Voltage 23
df.isna().sum().sum()          # 56 missing cells
df.isna().any(axis=1).sum()    # 53 rows
df.duplicated().sum()          # 0

clean = df.dropna().copy()     # 147 rows (73.5% kept)
ffilled = df.ffill()           # 200 rows
```

- 50 rows miss one value, 3 rows miss two: `50 + 3 = 53` rows, `50 + 3 × 2 = 56` cells.
- `dropna()` → 147 rows, Temperature mean **27.21 °C**.
- `ffill()` → 200 rows, mean **27.32 °C** (median 27.34 vs 27.43 °C).
- Pandas 3.0: use `.ffill()`; `fillna(method="ffill")` raises `TypeError`.

<p class="note">Choose, apply, and record the cost: dropping loses rows; filling invents values.</p>

<!--
Speaker notes (1:04:00–1:08:00). This is the key slide. Show 22, 11, and 23 missing; total 56 cells across 53 rows (50 rows with one, 3 with two). Compare dropna (147 rows, 73.5%) and ffill (200 rows, mean 27.32 vs 27.21). Mention pandas 3.0 `.ffill()` and the TypeError from `fillna(method=...)`.
-->

---

## Duplicates, dtypes, and time

```python
df["Timestamp"].duplicated().sum()     # 0
clean["Timestamp"] = pd.to_datetime(clean["Timestamp"])
clean["Day"] = clean["Timestamp"].dt.strftime("%Y-%m-%d")
clean["Day"].value_counts().sort_index()
# 2026-11-01    48
# 2026-11-02    72
# 2026-11-03    27
```

- Time range: **2026-11-01 08:00** → **2026-11-03 09:45** (49.75 h, 15-minute spacing).
- 0 duplicate rows and 0 duplicate timestamps in the raw file.
- Always parse timestamps before plotting or grouping by date.

<!--
Speaker notes (1:08:00–1:10:30). Check duplicates (0) and parse the timestamp. Derive Day and show 48, 72, 27 rows. Explain that day 3 is a partial day (40 scheduled) and has the highest missing share. Ask why day 3 has only 27 complete rows.
-->

---

## New columns from existing ones

```python
clean["Power_Calculated"] = clean["Voltage"] * clean["Current"]
clean["Resistance"] = clean["Voltage"] / clean["Current"]

diff = (clean["Power_Calculated"] - clean["Power"]).abs()
diff.max()    # 0.005 W
diff.mean()   # 0.0023 W
clean["Resistance"].mean()   # 8.90 ohm
```

- Recorded Power is rounded to two decimals; a maximum difference of 0.005 W is exactly rounding.
- Resistance: mean **8.90 Ω**, median **7.16 Ω**, range **3.95–23.49 Ω**.
- Compute unrounded, then round only for display or export.

<!--
Speaker notes (1:10:30–1:14:00). Add Power_Calculated and Resistance. Compare Power_Calculated with recorded Power: max difference 0.005 W, mean 0.0023 W, consistent with two-decimal rounding. Resistance mean 8.90 Ω, range 3.95–23.49 Ω.
-->

---

<!-- _class: dense -->

## Groupby and aggregation

```python
by_day = clean.groupby("Day").agg(
    rows=("Power", "size"),
    temperature_mean=("Temperature", "mean"),
    power_mean=("Power", "mean"),
    power_max=("Power", "max"),
).round(2)
```

| Day | rows | temperature_mean | power_mean | power_max |
|---|---:|---:|---:|---:|
| 2026-11-01 | 48 | 27.15 | 20.64 | 35.34 |
| 2026-11-02 | 72 | 27.56 | 19.30 | 36.73 |
| 2026-11-03 | 27 | 26.40 | 20.84 | 34.66 |

> Raw rows are 64/96/40 (day 3 ends at 09:45); dropna removes 16/24/13, leaving 48/72/27. Day 3 has the highest missing share (32.5%).

<!--
Speaker notes (1:14:00–1:18:00). Run the groupby aggregation and read the table. Point out rows 48/72/27 summing to 147 and the unequal group sizes; caution against over-reading differences. Ask what `size` counts versus `count`.
-->

---

## Checkpoint 2 — Pandas

**Work with a neighbour for 5 minutes.**

1. After `clean = df.dropna()`, how many rows remain, and what fraction of 200 is that?
2. `df["Temperature"].mean()` is 27.19 °C but `clean["Temperature"].mean()` is 27.21 °C. Why?
3. Write the expressions to add `Resistance = Voltage / Current` and to count rows by `Day`.
4. What is the highest Power in the **cleaned** data, and on which timestamp?
5. If you chose `ffill()`, what happens to the Temperature mean?

<!--
Speaker notes (1:18:00–1:23:00). Pose the five checkpoint questions and give pairs five minutes. Circulate and listen for confusion about 27.19 vs 27.21 and the ffill mean. Remind students that the answers follow.
-->

---

## Checkpoint 2 — answers

1. **147 rows**; `147 / 200 = 73.5%`.
2. Raw mean uses the 178 non-missing Temperature values; the clean mean uses the 147 complete rows.
3. `clean["Resistance"] = clean["Voltage"] / clean["Current"]`; `clean["Day"].value_counts()` or `clean.groupby("Day").size()`.
4. **36.73 W** at **2026-11-02 15:30:00** (the raw 36.34 W row was dropped for missing Voltage).
5. Mean rises from **27.21 °C** to **27.32 °C**; filled values copy earlier readings.

<!--
Speaker notes (1:23:00–1:26:00). Work the answers: 147 rows and 73.5%; raw mean uses 178 values, clean uses 147 rows; expressions; 36.73 W at 2026-11-02 15:30; ffill mean 27.32. Clarify why the raw 36.34 W row vanished.
-->

---

<!-- _class: compact -->

## Common misconceptions

- **"An array is just a faster list."** One dtype, fixed shape, element-wise arithmetic; `list + list` concatenates.
- **"`reshape` reorders values."** It fills row-major and keeps the flat sequence; transpose is `.T`.
- **"`axis=0` means columns."** `axis=0` collapses rows, so it returns one value per column.
- **"`dropna()` drops columns."** It drops rows; columns need `dropna(axis=1)`.
- **"Pandas and NumPy compute the same mean and std."** Pandas skips NaN and uses `ddof=1`; NumPy propagates NaN and uses `ddof=0`.
- **"I can clean after filtering."** Raw filters include rows that cleaning removes (36.34 W).

<!--
Speaker notes (1:26:00–1:31:00). Correct the six misconceptions with quick examples: array semantics, row-major reshape, axis direction, dropna rows, pandas vs NumPy NaN/ddof, and clean-before-filter. Invite students to name the one that surprised them.
-->

---

## Guided practice: Exercises 1 and 2

| Notebook | Focus | Time |
|---|---|---:|
| `exercises/exercise_1_numpy.ipynb` | arrays, reshape, indexing, `axis`, masks, seed, `np.genfromtxt` | 20 min |
| `exercises/exercise_2_pandas.ipynb` | audit, `dropna` vs `ffill`, filters, columns, `groupby` | 25 min |

- Dataset: `../demos/data/week2_sensor_dataset.csv`; the setup cell locates it.
- Complete every `TODO`, then use the **Self-check** at the end of each notebook.
- Solutions are in `exercises/solutions/` — attempt first, compare after.

<p class="note">Ask: which cleaning policy would you defend, and what does it cost?</p>

<!--
Speaker notes (1:31:00–1:38:00). Point students to Exercises 1 and 2 (20 and 25 minutes), the dataset path, and the self-check. Circulate for the rest of the segment. Remind them that solutions are for comparison after attempting.
-->

---

## Key takeaways

- Arrays have **shape, dtype, size**; reshape preserves the element count.
- **Vectorisation** replaces loops; `axis` chooses the reduction direction.
- Inspect first: **200 rows × 6 columns**, **56 missing cells** in **53 rows**, **0 duplicates**.
- Cleaning is a decision: `dropna()` → **147 rows**, mean **27.21 °C**; `ffill()` → 200 rows, **27.32 °C**.
- Pandas adds calculated columns and `groupby`; `Power_Calculated` matches Power within **0.005 W**.

<!--
Speaker notes (1:38:00–1:41:30). Summarise the five takeaways with the canonical numbers: 200×6, 56 cells in 53 rows, 147 clean rows, 27.21 vs 27.32 °C, Power check 0.005 W. Repeat the week takeaway.
-->

---

## Homework and Session 2 preview

**Before Session 2:**

1. Run `demos/week02_demo_1_numpy_pandas.ipynb` and compare outputs.
2. Complete Exercises 1 and 2; pass each self-check.
3. Write two sentences defending your cleaning policy.

**Session 2 — Matplotlib and the mini-project:**

- Line, scatter, histogram, bar, subplots, `savefig`.
- End-to-end project on the same log: load → inspect → clean → compute → plot → export.
- Bring your cleaning policy; you will justify it in the report.

<!--
Speaker notes (1:41:30–1:45:00). Assign the demo re-run, Exercises 1–2, and the two-sentence cleaning defence. Preview Session 2: Matplotlib, subplots, saving figures, and the end-to-end project. Thank students and point to the next session.
-->
