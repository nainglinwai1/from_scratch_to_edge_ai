# Week 2 Quiz — Data Analysis with NumPy, Pandas, and Matplotlib

**Course:** From Scratch to Edge AI (12 weeks)
**Week:** 2 of 12
**Time:** 30 minutes
**Total:** 30 points
**Work mode:** Individual, closed-book

**Materials:** Only this paper and a basic calculator; notes, books, and internet
access are not permitted.

## Instructions

- Complete every question. Each part carries 10 marks.
- **Part A (10 items × 1 point):** Pick exactly one option (A–D) per item and write
  its letter.
- **Part B (5 items × 2 points):** Keep each response to 2–5 sentences or a short
  code snippet. Use the vocabulary from the sessions.
- **Part C (2 items × 5 points):** Lay out your working — array shapes, counts, or
  the pandas expression — before giving the final result. Keep full precision
  during the calculation and round only at the end; use 2 decimals for decimal
  answers unless the question says otherwise.
- The reference sheet below contains every formula you need; no others are
  required.
- Suggested timing: about 6 minutes for Part A, 14 for Part B, and 10 for Part C.

## Learning objectives assessed

- **LO1** — Create, inspect, reshape, index, and slice NumPy arrays; explain `shape`,
  `ndim`, `size`, and `dtype`.
- **LO2** — Apply vectorised arithmetic, statistical reductions with `axis`, boolean
  indexing, and seeded random generation in NumPy.
- **LO3** — Build and inspect Pandas Series and DataFrames from a CSV; select,
  filter, and sort rows; audit missing values and duplicates.
- **LO4** — Clean tabular data with a justified missing-value policy, add calculated
  columns, and summarise with `groupby` and aggregation.
- **LO5** — Create annotated Matplotlib line, scatter, histogram, and bar charts,
  including subplots and saved PNG figures.
- **LO6** — Choose an appropriate chart type for a data question and interpret the
  plot accurately.

LO7 (end-to-end project) and LO8 (written analysis report) are assessed by the
exercises and the Week 2 assignment. Items A10 and B5 also preview LO6.

## Reference sheet

```text
mean                 = (sum of all values) / (number of values)
median               = middle value of the sorted data; for an even count,
                       the mean of the two middle values
sample standard dev. = sqrt( sum((x - mean)^2) / (n - 1) )
population std dev.  = sqrt( sum((x - mean)^2) / n )
reshape              = total number of elements is unchanged; -1 infers one
                       dimension from the others
boolean mask         = data[mask] keeps positions where mask is True
```

---

## Part A — Multiple choice (10 questions × 1 point = 10 points)

**A1.** What is the shape of `np.arange(12).reshape(2, -1)`? *(1 point)*

A. `(2, 12)`
B. `(2, 6)`
C. `(6, 2)`
D. `(12, 2)`

**A2.** For `arr = np.array([12, 18, 25, 31, 40])`, what does
`arr[arr > 25].mean()` return? *(1 point)*

A. `35.5`
B. `25.2`
C. `71.0`
D. `2.0`

**A3.** What does `np.array([1, 2, 3]) * np.array([10, 20, 30])` return?
*(1 point)*

A. `array([11, 22, 33])`
B. `array([10, 20, 30])`
C. `array([10, 40, 90])`
D. `ValueError` because the shapes differ

**A4.** For `m = np.array([[1, 2, 3], [4, 5, 6]])`, what does `m.mean(axis=0)`
return? *(1 point)*

A. `array([2., 5.])`
B. `array([3., 4.])`
C. `3.5`
D. `array([2.5, 3.5, 4.5])`

**A5.** What is the main purpose of `np.random.default_rng(42)`? *(1 point)*

A. Make the random draws reproducible, so the same code produces the same numbers
B. Make the random draws run faster
C. Make the random draws more random than an unseeded generator
D. Sort an array of random numbers

**A6.** A sensor DataFrame has 200 rows. Its columns contain 56 missing cells in
total, and 53 rows contain at least one missing cell. How many rows remain after
`df.dropna()`? *(1 point)*

A. 144
B. 147
C. 178
D. 200

**A7.** What is the difference between `df["Temperature"]` and
`df[["Temperature"]]`? *(1 point)*

A. The first is a Series; the second is a one-column DataFrame
B. Both are Series
C. The first is a DataFrame; the second is a Series
D. Both are one-column DataFrames

**A8.** Which expression selects the rows of `df` where `Current` is greater than
2.0? *(1 point)*

A. `df["Current"] > 2.0`
B. `df[df["Current"] > 2.0]`
C. `df["Current"].filter(2.0)`
D. `df.query("Current" > 2.0)`

**A9.** A DataFrame has columns `Day` and `Power`:

| Day | Power |
|---|---:|
| Mon | 10 |
| Mon | 12 |
| Tue | 4 |
| Tue | 6 |

What does `df.groupby("Day")["Power"].mean()` return? *(1 point)*

A. Mon `11.0`, Tue `5.0`
B. Mon `10.0`, Tue `4.0`
C. Mon `21.0`, Tue `10.0`
D. Mon `10.5`, Tue `5.0`

**A10.** You have 147 readings of `Voltage` and `Current` and want to see whether
the two quantities are related. Which chart is most appropriate? *(1 point)*

A. Line plot with reading index on the x-axis
B. Scatter plot with Voltage on the x-axis and Current on the y-axis
C. Histogram of Voltage
D. Bar chart of mean Voltage by day

---

## Part B — Short answer (5 questions × 2 points = 10 points)

**B1.** For an array of shape `(3, 4)`, state its `ndim` and `size`, and explain
what `shape` returns. What would `reshape(4, 3)` change? *(2 points)*

**B2.** In one or two sentences, explain what **vectorisation** means in NumPy and
give one advantage of `array * 2` over a Python `for` loop. *(2 points)*

**B3.** You load a CSV and find missing values in three of five numeric columns.
Describe one situation where you would **drop** the incomplete rows and one where
you would **fill** them. Give one risk of each choice. *(2 points)*

**B4.** The DataFrame `clean` already has columns `Voltage`, `Current`, `Power`,
and `Day`. Write the two pandas expressions that: (a) add a column
`Resistance = Voltage / Current`; (b) return the mean `Power` for each `Day`.
*(2 points)*

**B5.** For each question, name the best chart type and both axis labels:
(a) how Temperature changed over 50 hours; (b) the distribution of Pressure across
147 readings; (c) how mean Power compares across three days. *(2 points)*

---

## Part C — Applied and calculation problems (2 questions × 5 points = 10 points)

**C1 — NumPy on a sensor matrix (5 points)**

A test rig records three sensors, each taking four readings:

```python
readings = np.array([
    [21.0, 22.5, 23.0, 24.5],   # sensor 1
    [25.0, 26.5, 27.0, 28.5],   # sensor 2
    [29.0, 30.5, 31.0, 32.5],   # sensor 3
])
```

Answer (a)–(e). Show the shape arithmetic where asked.

**(a)** What are `readings.shape`, `readings.ndim`, and `readings.size`? *(1 point)*

**(b)** Compute `readings.mean(axis=1)`. What does each value represent? *(1 point)*

**(c)** Reshape the array with `readings.reshape(4, 3)`. What is the value of
`reshaped[1, 2]`? *(1 point)*

**(d)** How many values in `readings` are greater than `28.0`, and what is their
mean? *(1 point)*

**(e)** Compute `readings.mean(axis=0)` and `readings.mean()`. Explain in one
sentence why the two results have different lengths. *(1 point)*

**C2 — Pandas cleaning and plotting (5 points)**

A six-row sensor log is loaded into `df`:

```python
data = {
    "Timestamp": ["2026-11-01 08:00", "2026-11-01 08:15", "2026-11-01 08:30",
                  "2026-11-01 08:45", "2026-11-01 09:00", "2026-11-01 09:15"],
    "Temperature": [21.0, None, 23.0, 22.0, None, 24.0],
    "Voltage": [12.0, 11.8, None, 12.2, 11.9, 12.0],
    "Current": [1.0, 2.0, 3.0, 1.5, 2.5, 2.0],
    "Power": [12.0, 23.6, None, 18.3, 29.75, 24.0],
}
df = pd.DataFrame(data)
```

Answer (a)–(d).

**(a)** Write the result of `df.isna().sum()` for the five columns. *(1 point)*

**(b)** After `clean = df.dropna()`, how many rows remain? List their timestamps.
*(1 point)*

**(c)** On `clean`, add `Power_Calculated = Voltage * Current`.
(i) Show the three calculated values and compare them with the recorded `Power`
(maximum absolute difference). (ii) Compute the mean `Temperature` and the mean
`Power` of `clean` (2 decimals). *(2 points)*

**(d)** You plan two figures for a longer version of this log: one showing how
Power changes over time, and one showing the distribution of Power across many
readings. Name the best chart type and the x- and y-axis labels for each.
*(1 point)*

---

**End of quiz.**
