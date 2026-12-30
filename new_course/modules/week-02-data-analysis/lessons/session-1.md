# Week 2 · Session 1 — NumPy and Pandas fundamentals

| Field | Value |
|---|---|
| **Module** | Week 2 — Data Analysis (From Scratch to Edge AI) |
| **Session** | 1 of 2 |
| **Duration** | 105 minutes (fits a 90–120 minute slot) |
| **Audience** | University students and hobbyists who completed Week 1 |
| **Prerequisites** | Week 1: variables, lists, dictionaries, loops, functions. No prior NumPy or Pandas. |
| **Materials** | Session 1 slides; `demos/week02_demo_1_numpy_pandas.ipynb`; `demos/data/week2_sensor_dataset.csv`; `exercises/exercise_1_numpy.ipynb`; `exercises/exercise_2_pandas.ipynb`; paper or notes |
| **Learning objectives addressed** | LO1, LO2, LO3, LO4 (LO5–LO8 previewed in Session 2) |

> **Week 2 takeaway:** Inspect before you compute: arrays carry a shape and a dtype, tables carry missing values and types, and every cleaning decision changes the summary.

## Session plan

| Time | Section | Content |
|---|---|---|
| 0:00–0:05 | 1. Welcome and roadmap | Week 1 → Week 2 → Week 3; the three libraries; the sensor dataset. |
| 0:05–0:40 | 2. NumPy fundamentals | Arrays and dtypes, shape and reshape, indexing, vectorisation, statistics and `axis`, boolean masks, random numbers, the CSV bridge; Checkpoint 1 (0:33–0:40). |
| 0:40–0:50 | Break | — |
| 0:50–1:23 | 3. Pandas fundamentals and Checkpoint 2 | Series and DataFrame, loading and inspecting, selecting, filtering and sorting, missing values and duplicates, calculated columns, `groupby`. |
| 1:23–1:26 | 4. Checkpoint 2 answers | Work through the Pandas checkpoint. |
| 1:26–1:31 | 5. Common misconceptions | Corrections and discussion. |
| 1:31–1:38 | 6. Guided practice | Start Exercises 1 and 2; instructor circulates. |
| 1:38–1:45 | 7. Wrap-up and homework | Summary, homework, Session 2 preview. |

## 1. Welcome and roadmap

Week 1 taught you to write Python: variables hold values, lists hold sequences, loops repeat work, and functions package logic. Today you meet the three libraries that turn Python into a data-analysis tool:

- **NumPy** (Numerical Python) gives you the `ndarray`, a fast, fixed-shape array of one data type, and vectorised operations that work on whole arrays.
- **Pandas** builds on NumPy and gives you labelled tables: `Series` for one column and `DataFrame` for a whole table, with tools for loading, filtering, cleaning, and grouping.
- **Matplotlib** draws figures from arrays and tables. Session 2 covers it.

Here is how the week fits the course:

| Week | Question | What you build |
|---|---|---|
| 1 | How do I write Python? | Lists, loops, functions, a sensor-reading script |
| **2 (now)** | How do I turn a raw file into trustworthy numbers and pictures? | Cleaned data, computed summaries, figures, a short report |
| 3 | How do I learn a model from data? | Training features and labels, a classifier, evaluation metrics |

The dataset for both sessions is `week2_sensor_dataset.csv`, a log with **200 rows** and **six columns**: `Timestamp`, `Temperature` (°C), `Pressure` (hPa), `Voltage` (V), `Current` (A), and `Power` (W). Readings are 15 minutes apart from **2026-11-01 08:00** to **2026-11-03 09:45** (49.75 hours); some cells are empty. Every number in this lesson comes from this file.

**Run the code.** Open `demos/week02_demo_1_numpy_pandas.ipynb` from `demos/` and run it top to bottom; the dataset is at `data/week2_sensor_dataset.csv` relative to that folder. The notebook sets `SEED = 42` for its random example.

## 2. NumPy fundamentals

### 2.1 Why an array instead of a list?

A Python list is flexible — it can mix types and each element is an object — but adding two lists with `+` concatenates them, and doubling every value needs a loop. A NumPy array stores values of **one dtype** in a contiguous block and knows its **shape**. Operations such as `a + b`, `a * 2`, and `a.mean()` apply to the whole array. The loop still runs, but inside compiled NumPy code. This is **vectorisation**: you write the operation on the array and NumPy applies it element by element.

### 2.2 Creating arrays and dtypes

```python
import numpy as np

sensor_readings = np.array([22.5, 23.1, 22.8, 24.0, 23.5])
print(sensor_readings.dtype)   # float64
print(sensor_readings.shape)   # (5,)
print(sensor_readings.ndim)    # 1
print(sensor_readings.size)    # 5
```

A list of decimals becomes `float64`; whole numbers become `int64` on the course's 64-bit Python; mixing promotes to float. You can be explicit with `dtype=float` or `dtype=int`.

```python
np.arange(0, 1, 0.25)   # array([0.  , 0.25, 0.5 , 0.75]) — stop is exclusive
np.linspace(0, 1, 5)    # array([0.  , 0.25, 0.5 , 0.75, 1.  ]) — 5 evenly spaced
np.zeros((2, 3))        # 2 x 3 of 0.0
np.ones(4)              # array([1., 1., 1., 1.])
```

`arange` works like `range` but accepts a float step and excludes the stop value. `linspace(start, stop, count)` includes both ends and fixes the count.

### 2.3 Shape, dimensions, and reshape

Consider a 3 × 4 matrix — for example, three sensors each taking four readings:

```python
matrix = np.array([
    [1, 2, 3, 4],
    [5, 6, 7, 8],
    [9, 10, 11, 12],
])
print(matrix.shape)   # (3, 4)
print(matrix.ndim)    # 2
print(matrix.size)    # 12
```

`shape` is a tuple of axis lengths (3 rows, 4 columns); `ndim` is the number of axes; `size` is the element count, `3 × 4 = 12`. `reshape` keeps the data and total count, reading and filling in **row-major order**:

```python
print(matrix.reshape(4, 3))
# [[ 1  2  3]
#  [ 4  5  6]
#  [ 7  8  9]
#  [10 11 12]]
print(matrix.reshape(2, -1).shape)   # (2, 6)
```

The product must match: `3 × 4 = 4 × 3 = 2 × 6 = 12`. Otherwise NumPy raises `ValueError`. Passing `-1` infers the missing axis: `12 / 2 = 6`, so `(2, -1)` becomes `(2, 6)`. Reshape is not a transpose (`matrix.T`).

### Check your understanding 1 — shape arithmetic

1. `np.arange(18).reshape(3, -1)` — what is its shape, and why can it not be reshaped to `(4, 5)`?
2. A `(2, 3, 4)` array — what are its `ndim` and `size`?

<details>
<summary>Show answer</summary>

1. Shape `(3, 6)`, because `18 / 3 = 6`. It cannot become `(4, 5)` because `4 × 5 = 20 ≠ 18`; reshape preserves the element count.
2. `ndim = 3` and `size = 2 × 3 × 4 = 24`.

</details>

### 2.4 Indexing and slicing

NumPy extends list brackets with a comma for multiple dimensions; indices start at 0 and negative indices count from the end.

```python
print(sensor_readings[0])       # 22.5
print(sensor_readings[-1])      # 23.5
print(sensor_readings[:3])      # array([22.5, 23.1, 22.8])
print(matrix[1, 2])             # 7  — row index 1, column index 2
print(matrix[1])                # array([5, 6, 7, 8]) — whole row
print(matrix[:, 2])             # array([3, 7, 11]) — whole column
print(matrix[:2, :2])           # top-left 2 x 2 block
```

The colon `:` means "all positions on this axis", so `matrix[:, 2]` takes column 2 from every row. `matrix[:2, :2]` stops before index 2 on both axes (rows 0–1, columns 0–1). Slices are **views**: copy with `.copy()` when you need an independent array.

### 2.5 Vectorisation and arithmetic

Two arrays of the same shape combine element by element. A scalar is **broadcast** to every element.

```python
base_voltage = np.array([12.1, 12.2, 11.9, 12.0])
noise = np.array([0.1, -0.05, 0.2, -0.1])

actual_voltage = np.round(base_voltage + noise, 2)
# array([12.2 , 12.15, 12.1 , 11.9 ])
print(actual_voltage * 1000)
# array([12200., 12150., 12100., 11900.])
print(actual_voltage > 12.0)
# array([ True,  True,  True, False])
```

Check by hand: `12.1 + 0.1 = 12.2`, `12.2 − 0.05 = 12.15`, `11.9 + 0.2 = 12.1`, `12.0 − 0.1 = 11.9`; multiplying by 1000 converts volts to millivolts. In binary floating point, `12.2 − 0.05` is stored as `12.149999999999999` and `0.1 + 0.2` as `0.30000000000000004`; `np.round(..., 2)` returns the intended two-decimal values.

Broadcasting also works across dimensions:

```python
two_d = np.array([[1, 2, 3], [4, 5, 6]])
print(two_d + np.array([10, 20, 30]))
# [[11 22 33]
#  [14 25 36]]
```

The length-3 array is added to each row. Incompatible shapes raise `ValueError`.

### 2.6 Statistics and the `axis` argument

NumPy has whole-array reductions: `min`, `max`, `mean`, `median`, `std`, `sum`, and `percentile`. For a 2-D array, **`axis` chooses the direction of the reduction**:

- `axis=0` collapses the rows, leaving one result per **column**.
- `axis=1` collapses the columns, leaving one result per **row**.

```python
sensor_matrix = np.array([
    [20.0, 21.0, 22.0, 23.0],   # sensor 1
    [24.0, 25.0, 26.0, 27.0],   # sensor 2
    [28.0, 29.0, 30.0, 31.0],   # sensor 3
])
print(sensor_matrix.mean(axis=1))   # array([21.5, 25.5, 29.5])
print(sensor_matrix.mean(axis=0))   # array([24., 25., 26., 27.])
print(sensor_matrix.mean())         # 25.5
```

The first row mean is `(20 + 21 + 22 + 23) / 4 = 86 / 4 = 21.5`. The first column mean is `(20 + 24 + 28) / 3 = 72 / 3 = 24.0`. The overall mean is `(21.5 + 25.5 + 29.5) / 3 = 76.5 / 3 = 25.5`, the same as averaging all 12 values.

For `actual_voltage`:

| Statistic | Arithmetic | Value |
|---|---|---:|
| max | `max(12.2, 12.15, 12.1, 11.9)` | 12.2 V |
| min | `min(12.2, 12.15, 12.1, 11.9)` | 11.9 V |
| mean | `(12.2 + 12.15 + 12.1 + 11.9) / 4 = 48.35 / 4` | 12.0875 V |
| median | sorted `[11.9, 12.1, 12.15, 12.2]`; middle two are 12.1 and 12.15: `(12.1 + 12.15) / 2` | 12.125 V |
| population std | deviations from 12.0875: `0.1125, 0.0625, 0.0125, −0.1875`; squares sum to 0.051875; `sqrt(0.051875 / 4)` | 0.1139 V |
| sample std | `sqrt(0.051875 / 3)` | 0.1315 V |

**ddof matters.** NumPy's `np.std()` defaults to `ddof=0` (population, divide by `n`); pandas' `Series.std()` defaults to `ddof=1` (sample, divide by `n − 1`). With `n = 4`, they differ by `sqrt(4/3) ≈ 1.155`. State which you used; course summaries use sample std (`ddof=1`) unless stated.

### Check your understanding 2 — axis

For `m = np.array([[2, 4, 6], [8, 10, 12]])`, compute `m.mean(axis=0)`, `m.mean(axis=1)`, and `m.mean()`.

<details>
<summary>Show answer</summary>

`axis=0` collapses rows: `[(2 + 8)/2, (4 + 10)/2, (6 + 12)/2] = [5, 7, 9]`. `axis=1` collapses columns: `[12/3, 30/3] = [4, 10]`. Overall mean: `42 / 6 = 7`.

</details>

### 2.7 Boolean indexing

A comparison returns a **boolean array** of the same shape; `arr[mask]` keeps the `True` positions.

```python
high_voltage_mask = actual_voltage > 12.0
# array([ True,  True,  True, False])
print(actual_voltage[high_voltage_mask])   # array([12.2 , 12.15, 12.1 ])
print(int(high_voltage_mask.sum()))        # 3 — True counts as 1
print(actual_voltage[high_voltage_mask].mean())   # 12.15
```

The mean of the selected values is `(12.2 + 12.15 + 12.1) / 3 = 36.45 / 3 = 12.15`. Combine conditions with `&` (and), `|` (or), and `~` (not), and wrap each comparison in parentheses because `&` binds more tightly than `>`:

```python
in_band = (actual_voltage >= 12.0) & (actual_voltage <= 12.15)
print(actual_voltage[in_band])   # array([12.15, 12.1 ])
```

Do not use Python's `and`/`or` on arrays: they raise `ValueError` because a multi-element array has no single truth value. On the cleaned dataset (147 rows), `Temperature >= 30` selects 41 readings with mean 32.45 °C; `Temperature < 25` selects 50 readings with mean 22.49 °C.

### 2.8 Random numbers with a seed

Graded work must be reproducible. NumPy's generator is created with `np.random.default_rng(seed)`:

```python
rng = np.random.default_rng(42)
humidity = rng.integers(50, 101, size=10)
# array([54, 89, 83, 72, 72, 93, 54, 85, 60, 54])
print(round(float(humidity.mean()), 2))   # 71.6
print(int(humidity.max()))                # 93
print(humidity[humidity >= 75])           # array([89, 83, 93, 85])
```

The upper bound in `integers(low, high)` is **exclusive**: `integers(50, 101)` gives 50–100. The mean is `716 / 10 = 71.6`. A generator advances with every call, so two calls on the same generator differ; a *fresh* `default_rng(42)` replays the sequence:

```python
rng_2 = np.random.default_rng(42)
print(np.array_equal(humidity, rng_2.integers(50, 101, size=10)))   # True
```

### 2.9 NumPy can read the CSV directly

`np.genfromtxt` reads a delimited text file and turns empty cells into `NaN` (not a number):

```python
temps_raw = np.genfromtxt("data/week2_sensor_dataset.csv",
                          delimiter=",", skip_header=1, usecols=1)
print(temps_raw.shape)                  # (200,)
print(int(np.isnan(temps_raw).sum()))   # 22
print(round(float(np.nanmean(temps_raw)), 2))     # 27.19
print(round(float(np.nanmedian(temps_raw)), 2))   # 27.26
print(float(np.nanmax(temps_raw)))                # 34.78
hot = temps_raw[temps_raw >= 30]
print(int(hot.size), round(float(hot.mean()), 2)) # 49 32.47
```

`np.mean` returns `nan` (any arithmetic with `NaN` is `NaN`); nan-aware functions skip missing entries. The 178 present values have mean 27.19 °C and median 27.26 °C; 49 readings are at or above 30 °C, averaging 32.47 °C. Pandas takes this column-wise approach by default.

### Check your understanding 3 — NumPy (Checkpoint 1)

Work alone for four minutes, then compare with a neighbour.

1. `a = np.arange(24).reshape(4, -1)`. What is `a.shape`, and what is `a.mean(axis=1)`?
2. For `v = np.array([11.5, 12.0, 12.5, 11.0])`, how many values are at least 12.0, and what is their mean?
3. Write a boolean expression that selects temperatures between 20 and 30 °C inclusive.
4. Why does `np.random.default_rng(42)` produce the same draws when the two-line snippet is run twice?

<details>
<summary>Show answer</summary>

1. `a.shape` is `(4, 6)` because `24 / 4 = 6`. The rows are 0–5, 6–11, 12–17, 18–23, with means 2.5, 8.5, 14.5, and 20.5.
2. The mask `v >= 12.0` is `[False, True, True, False]`; the values are `[12.0, 12.5]`; their mean is `(12.0 + 12.5) / 2 = 12.25`.
3. `(temps >= 20) & (temps <= 30)`, with parentheses around each comparison.
4. The seed fixes the generator's starting state, and the two calls are made in the same order, so the sequence is identical. Reusing the same generator would continue the sequence instead of restarting it.

</details>

## 3. Pandas fundamentals

### 3.1 Series and DataFrames

A **Series** is a one-dimensional labelled array (values plus an index). A **DataFrame** is a table of columns sharing a row index; each column is a Series.

```python
import pandas as pd

s = pd.Series([10, 20, 30], index=["A", "B", "C"], name="count")
print(s)

data = {
    "Sensor_ID": ["S1", "S2", "S3", "S4"],
    "Temperature": [22.1, 23.4, 21.0, 22.8],
    "Status": ["Active", "Active", "Error", "Active"],
}
df_mock = pd.DataFrame(data)
print(df_mock.shape)      # (4, 3)
print(list(df_mock.columns))   # ['Sensor_ID', 'Temperature', 'Status']
```

The default index is `0, 1, 2, …`. Unlike a NumPy array, a DataFrame can hold a different dtype in each column (text, integers, floats, datetimes).

### 3.2 Loading and inspecting the sensor log

```python
df = pd.read_csv("data/week2_sensor_dataset.csv")
print(df.shape)            # (200, 6)
print(df.head(3))
df.info()
print(df.describe().round(2))
```

`df.info()` shows each column's non-null count and dtype. On the course stack (pandas 3.0.5), `Timestamp` is `str` and the five measurements are `float64`; the non-null counts are Temperature 178, Pressure 189, Voltage 177, Current 200, Power 200.

`df.describe().round(2)` summarises the raw numeric columns:

| | Temperature | Pressure | Voltage | Current | Power |
|---|---:|---:|---:|---:|---:|
| count | 178 | 189 | 177 | 200 | 200 |
| mean | 27.19 | 998.94 | 11.98 | 1.67 | 20.03 |
| std | 4.13 | 11.22 | 0.28 | 0.71 | 8.56 |
| min | 20.07 | 980.20 | 11.51 | 0.51 | 6.11 |
| 25% | 23.56 | 989.10 | 11.72 | 1.06 | 12.62 |
| 50% | 27.26 | 998.90 | 11.98 | 1.64 | 19.50 |
| 75% | 30.38 | 1007.10 | 12.21 | 2.20 | 26.33 |
| max | 34.78 | 1019.30 | 12.49 | 2.99 | 36.73 |

Read the counts first: each column differs. `describe()` skips missing values and uses `ddof=1` for `std`, so the raw mean Temperature uses 178 values, not 200.

### 3.3 Selecting columns and rows

One pair of square brackets with a column name returns a **Series**; a list of names returns a **DataFrame**:

```python
temps = df["Temperature"]        # Series, shape (200,)
subset = df[["Timestamp", "Voltage", "Current"]]   # DataFrame, shape (200, 3)
```

`.loc` selects by label and `.iloc` by integer position. Both accept `[row, column]`:

```python
print(df.loc[0, "Timestamp"])    # 2026-11-01 08:00:00
print(df.iloc[0, 0])             # same value
print(df.loc[0:2, ["Timestamp", "Temperature"]])
```

`.loc[0:2]` is **inclusive** (rows 0, 1, 2), unlike a Python slice; off-by-one errors are common.

### 3.4 Filtering and sorting

A comparison on a Series gives a boolean Series; `df[mask]` keeps the `True` rows:

```python
high_current = df[df["Current"] > 2.0]
print(len(high_current))    # 73 rows on the raw data

warm = df[(df["Temperature"] >= 30.0) & (df["Voltage"] > 12.0)]
print(len(warm))            # 21 rows on the raw data
```

Sorting uses `sort_values`:

```python
top = df.sort_values("Power", ascending=False).head(3)
print(top[["Timestamp", "Voltage", "Power"]])
```

| Timestamp | Voltage | Power |
|---|---:|---:|
| 2026-11-02 15:30:00 | 12.41 | 36.73 |
| 2026-11-02 19:15:00 | NaN | 36.34 |
| 2026-11-02 08:00:00 | 12.15 | 35.72 |

The second row has the second-highest power (36.34 W) and no voltage. It appears in raw sorts, but cleaning removes it; the cleaned top three are 36.73, 35.72, and 35.68 W. **Clean first, then filter and sort.**

### 3.5 Missing values and duplicates

The audit:

```python
print(df.isna().sum())
print("rows with any missing:", int(df.isna().any(axis=1).sum()))
print("duplicates:", int(df.duplicated().sum()))
```

The results:

| Column | Missing cells |
|---|---:|
| Timestamp | 0 |
| Temperature | 22 |
| Pressure | 11 |
| Voltage | 23 |
| Current | 0 |
| Power | 0 |
| **Total** | **56** |

The missing cells sit in **53 rows**, and there are **0 duplicate rows**. Why is 53 smaller than 56? The per-row distribution is 147 rows with no missing values, 50 rows with one missing value, and 3 rows with two missing values: `50 + 3 = 53` rows, and `50 × 1 + 3 × 2 = 56` cells. 

Two common policies:

```python
clean = df.dropna().copy()      # 147 rows: drop any row with a missing cell
ffilled = df.ffill()            # 200 rows: copy each previous valid value forward
```

- `dropna()` keeps **147 of 200 rows** — `147 / 200 = 73.5%`, so 53 rows (26.5%) are lost.
- `ffill()` keeps all **200 rows** and leaves 0 missing cells. It changes the summary: Temperature mean becomes **27.32 °C** (median 27.34 °C) instead of **27.21 °C** (median 27.43 °C) on the complete-case rows.

Neither is universally right. Dropping suits internally consistent rows (for example, checking `Power = Voltage × Current`) or scattered gaps. Filling suits ordered series with short gaps; its cost is that filled values are estimates and the variance shrinks. The rule: **choose, apply, and record the cost.** Use `.ffill()` on pandas 3.0; the older `fillna(method="ffill")` was removed and raises `TypeError`.

Duplicates: `df.duplicated().sum()` (0 here); remove with `drop_duplicates()`. For time series, also check duplicate timestamps after parsing.

### 3.6 New columns from existing ones

`pd.to_datetime` converts text to a datetime dtype; `.dt` exposes date parts:

```python
clean["Timestamp"] = pd.to_datetime(clean["Timestamp"])
clean["Day"] = clean["Timestamp"].dt.strftime("%Y-%m-%d")
print(clean["Day"].value_counts().sort_index())
# 2026-11-01    48
# 2026-11-02    72
# 2026-11-03    27
```

New numeric columns are vectorised exactly like NumPy arrays:

```python
clean["Power_Calculated"] = clean["Voltage"] * clean["Current"]
clean["Resistance"] = clean["Voltage"] / clean["Current"]
```

Comparing `Power_Calculated` with recorded `Power`: the largest absolute difference is **0.005 W** and the mean is **0.0023 W**, consistent with rounding to two decimals. The recorded `Power` agrees with the other sensors.

`Resistance` (ohms, Ω) is `Voltage / Current`. On the cleaned data its mean is **8.90 Ω**, median **7.16 Ω**, and range **3.95–23.49 Ω**. The largest value, 23.49 Ω, comes from 11.98 V at 0.51 A; the smallest, 3.95 Ω, comes from 11.82 V at 2.99 A.

### 3.7 Groupby and aggregation

`groupby` splits rows by a key, aggregates each group, and combines the results into a table.

```python
by_day = clean.groupby("Day").agg(
    rows=("Power", "size"),
    temperature_mean=("Temperature", "mean"),
    power_mean=("Power", "mean"),
    power_max=("Power", "max"),
).round(2)
print(by_day)
```

| Day | rows | temperature_mean | power_mean | power_max |
|---|---:|---:|---:|---:|
| 2026-11-01 | 48 | 27.15 | 20.64 | 35.34 |
| 2026-11-02 | 72 | 27.56 | 19.30 | 36.73 |
| 2026-11-03 | 27 | 26.40 | 20.84 | 34.66 |

The counts sum to `48 + 72 + 27 = 147`. Raw rows per day are **64, 96, and 40**; day 3 ends at 09:45, so it is a partial day. `dropna()` removes 16, 24, and 13 rows (25.0%, 25.0%, 32.5%): day 2 loses the most rows in absolute terms, while day 3 has the highest missing share (`27 = 40 − 13`). A mean over 27 readings is less precise than one over 72, so do not over-read small differences.

### Check your understanding 4 — Pandas (Checkpoint 2)

1. After `clean = df.dropna()`, how many rows remain, and what fraction of the raw rows is that?
2. `df["Temperature"].mean()` is 27.19 °C, but `clean["Temperature"].mean()` is 27.21 °C. Why do they differ?
3. Write the expressions to add `Resistance = Voltage / Current` to `clean` and to count rows by `Day`.
4. What is the highest `Power` in the **cleaned** data, and on which timestamp?
5. If you chose `ffill()` instead, what would happen to the Temperature mean?

<details>
<summary>Show answer</summary>

1. 147 rows remain: `200 − 53 = 147`, and `147 / 200 = 0.735`, or 73.5%.
2. Pandas skips missing values per column, so the raw mean uses 178 Temperature values; the cleaned mean uses the 147 rows where every sensor is present. The two use different row sets.
3. `clean["Resistance"] = clean["Voltage"] / clean["Current"]` and `clean["Day"].value_counts()` (or `clean.groupby("Day").size()`).
4. 36.73 W at 2026-11-02 15:30:00. (The raw second-highest, 36.34 W, was dropped because its Voltage is missing.)
5. The mean rises from 27.21 °C to 27.32 °C, because forward-filled values copy earlier readings into the gaps.

</details>

## 4. Common misconceptions

**"A NumPy array is just a faster Python list."** An array has one dtype, a fixed shape, and element-wise arithmetic; a list mixes types, has no `shape`, and `list + list` concatenates.

**"`reshape` reorders or transposes the values."** `reshape` reads and writes in row-major order, preserving the flat sequence: `matrix.reshape(4, 3)` fills row 0 with the first three values. Transposing is `matrix.T`, which changes the order.

**"`axis=0` means columns."** `axis=0` is the axis that is collapsed. Collapsing the rows leaves one value per column, so `mean(axis=0)` returns a value per column. `axis=1` collapses the columns and returns a value per row.

**"`dropna()` drops columns."** By default it drops **rows** containing any missing value; dropping columns needs `dropna(axis=1)`, rarely what you want.

**"Pandas and NumPy compute the same mean and std."** Pandas skips missing values by default and its `std()` uses `ddof=1`; NumPy propagates `NaN` and its `std()` uses `ddof=0`. Use nan-aware functions on raw arrays and state the ddof.

**"I can clean data after filtering."** Raw filters include rows that will be dropped: the 36.34 W row in §3.4 disappears once missing Voltage matters. Clean first.

## 5. Guided practice

Start Exercises 1 and 2 now and finish them before Session 2. Both notebooks state a goal, time estimate, submission, and self-check.

- **Exercise 1 — NumPy (~20 min, `exercises/exercise_1_numpy.ipynb`):** arrays, reshape, indexing, vectorised arithmetic, `axis` statistics, boolean masks, a seeded draw, and the Temperature column via `np.genfromtxt`.
- **Exercise 2 — Pandas (~25 min, `exercises/exercise_2_pandas.ipynb`):** load, audit, compare `dropna()` and `ffill()`, filter and sort, add columns, and group by day.

The dataset path from `exercises/` is `../demos/data/week2_sensor_dataset.csv`; the setup cell locates it. Work in your own copy; solutions are in `exercises/solutions/`.

## 6. Summary, homework, and next session

**Today in one paragraph.** NumPy arrays have a shape, a dtype, and vectorised operations; `axis` chooses the reduction direction and boolean masks select values. Pandas adds labelled tables with loading, selection, filtering, cleaning, calculated columns, and `groupby`. The sensor log has 200 rows, 56 missing cells in 53 rows, and 147 complete rows after `dropna()`; the cleaning rule changes the summary.

**Homework (before Session 2):**

1. Run `demos/week02_demo_1_numpy_pandas.ipynb` and compare its outputs with your own.
2. Complete Exercises 1 and 2 and check each self-check list.
3. Write two sentences on which cleaning policy you would use for the station and why; you will defend it in Session 2.
4. Optional reading: the Pandas "Working with missing data" guide and NumPy "absolute basics for beginners" in `references.md`.

**Next session — Matplotlib and the mini-project.** You will draw line, scatter, histogram, and bar charts, learn subplots and saving, and run the full workflow on this log: load, inspect, clean, compute, plot, and export the cleaned CSV and five figures. Bring your cleaning policy; we compare `dropna()` (147 rows, 27.21 °C) with `ffill()` (200 rows, 27.32 °C).
