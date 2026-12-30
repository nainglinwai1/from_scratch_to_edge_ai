# Week 2 Quiz — Answer Key

**Course:** From Scratch to Edge AI (12 weeks)
**Week:** 2 of 12
**Total:** 30 points
**Instructor use only.** Do not distribute before the quiz.

All computations below were verified with the course stack (Python 3.12, NumPy
1.26.4, Pandas 3.0.5). The mapping table at the end lists each item's learning
objective(s) and points.

## Quick answers — Part A

| Item | A1 | A2 | A3 | A4 | A5 | A6 | A7 | A8 | A9 | A10 |
|---|---|---|---|---|---|---|---|---|---|---|
| Answer | B | A | C | D | A | B | A | B | A | B |

---

## Part A — Answer explanations (10 × 1 point)

### A1 — B (LO1, 1 point)

**Working.** `np.arange(12)` has 12 elements. `reshape(2, -1)` fixes the first
dimension at 2 and infers the second: `12 / 2 = 6`, so the shape is `(2, 6)`.

**Distractors.** A `(2, 12)` would hold 24 elements, which is impossible without
copying or padding. C `(6, 2)` is the transpose shape, not what the first argument
requests (use `reshape(-1, 2)` for that). D `(12, 2)` would hold 24 elements as
well.

### A2 — A (LO2, 1 point)

**Working.** `arr > 25` produces `[False, False, False, True, True]`. The mask
selects `[31, 40]`; their mean is `(31 + 40) / 2 = 71 / 2 = 35.5`.

**Distractors.** B `25.2` is the mean of all five values (`126 / 5`), which
ignores the mask. C `71.0` is the sum of the selected values, not their mean.
D `2.0` is the count of selected values.

### A3 — C (LO2, 1 point)

**Working.** With equal shapes, `*` is element-wise: `1×10 = 10`, `2×20 = 40`,
`3×30 = 90`, giving `array([10, 40, 90])`.

**Distractors.** A `[11, 22, 33]` is element-wise addition. B `[10, 20, 30]` would
be the result of broadcasting the scalar 1 or copying the second array. D is
wrong: no error occurs because the shapes match; `@` or `np.dot` would be used
for a matrix product.

### A4 — D (LO2, 1 point)

**Working.** `axis=0` reduces down the rows, so each column is averaged:
column 0 `(1 + 4)/2 = 2.5`, column 1 `(2 + 5)/2 = 3.5`, column 2
`(3 + 6)/2 = 4.5` → `array([2.5, 3.5, 4.5])`.

**Distractors.** A `[2., 5.]` is `axis=1` (one mean per row). B `[3., 4.]` is the
row means if the values were mis-grouped; it is not produced by this array.
C `3.5` is the overall mean with no axis.

### A5 — A (LO2, 1 point)

**Working.** A seed fixes the generator's starting state. Creating a new
`default_rng(42)` and making the same calls in the same order reproduces the same
draws. This is why graded notebooks record `SEED = 42`.

**Distractors.** B is false: seeding does not make draws faster. C is false: a
seeded generator is not "more random"; the sequence is deterministic. D is
unrelated: `default_rng` returns a generator, not a sorted array.

### A6 — B (LO3, 1 point)

**Working.** `dropna()` removes any row that contains at least one missing cell.
The question states that 53 rows contain at least one missing cell, so
`200 − 53 = 147` rows remain. (No overlap arithmetic is needed because the row
count is given directly.)

**Distractors.** A `144` looks like `200 − 56`, treating missing cells as rows;
the 56 cells are spread over only 53 rows. C `178` is the count of non-missing
Temperature values, not complete rows. D keeps all rows, which is what `ffill()`
or no cleaning would do.

### A7 — A (LO3, 1 point)

**Working.** `df["Temperature"]` uses one pair of brackets and returns a
`Series` (one labelled column, shape `(n,)`). `df[["Temperature"]]` uses a list
inside the brackets and returns a `DataFrame` with one column, shape `(n, 1)`.

**Distractors.** B, C, and D reverse or merge the two results; the bracket count
is the deciding detail.

### A8 — B (LO3, 1 point)

**Working.** The boolean Series `df["Current"] > 2.0` has one True/False value per
row. Passing it inside `df[...]` keeps the True rows.

**Distractors.** A returns only the boolean Series, not the rows. C is not a valid
selector for this purpose. D is invalid Python: `"Current" > 2.0` compares a
string with a number inside the query string; the correct form would be
`df.query("Current > 2.0")`.

### A9 — A (LO4, 1 point)

**Working.** `groupby("Day")["Power"].mean()` computes one mean per day:
Mon `(10 + 12)/2 = 22/2 = 11.0`; Tue `(4 + 6)/2 = 10/2 = 5.0`.

**Distractors.** B lists the first reading of each day, not the mean. C lists the
sums. D is not the arithmetic mean of either group.

### A10 — B (LO6, 1 point; also LO5)

**Working.** A scatter plot places one point per reading at
`(Voltage, Current)`, so a pattern (or its absence) shows the relationship. The
Week 2 dataset's Voltage–Current correlation is about −0.03, so the scatter is
diffuse — that is the finding.

**Distractors.** A line plot implies order and is for time series. C shows only
the distribution of one variable. D compares daily means, not the pair-wise
relationship.

---

## Part B — Model answers and marking (5 × 2 points)

### B1 — Array metadata (LO1, 2 points)

**Model answer.** `shape` returns the tuple `(3, 4)` — 3 rows and 4 columns;
`ndim` is `2`; `size` is `3 × 4 = 12`. `reshape(4, 3)` keeps all 12 elements and
rearranges them into 4 rows of 3 columns in row-major order; the shape changes
from `(3, 4)` to `(4, 3)` and `size` stays 12.

**Marking.** 1 point for `ndim = 2` and `size = 12`; 1 point for stating that
`shape` is the `(rows, columns)` tuple `(3, 4)` and that reshape preserves the
element count.

### B2 — Vectorisation (LO2, 2 points)

**Model answer.** Vectorisation means applying an operation to a whole array at
once, with the loop executed in optimised C code inside NumPy instead of in slow
Python bytecode. `array * 2` is shorter, expresses the intent directly, and is
usually much faster than appending to a list in a `for` loop.

**Marking.** 1 point for the meaning (whole-array operation / no explicit Python
loop); 1 point for a valid advantage (speed, readability, less code, or
compatibility with other NumPy operations).

### B3 — Drop or fill (LO4, 2 points; also LO3)

**Model answer (example).** **Drop** when missingness is rare and scattered, or
when a row must be internally consistent for a per-row calculation; the risk is
losing data and biasing the sample if missingness is not random. **Fill** when a
gap is small in an ordered series or when the other columns in that row are
valuable, for example forward-filling a sensor value; the risk is inventing
measurements and shrinking the apparent variance.

**Marking.** 1 point for one appropriate drop situation **with** a risk; 1 point
for one appropriate fill situation **with** a risk. Accept mean/median/forward
fill as fill methods; accept "drop duplicates" only if tied to missing data
handling.

### B4 — Pandas expressions (LO4, 2 points)

**Model answer.**

```python
clean["Resistance"] = clean["Voltage"] / clean["Current"]
clean.groupby("Day")["Power"].mean()
```

**Marking.** 1 point for the new-column assignment (accept `clean.loc[:, ...]`
or `clean = clean.assign(Resistance=...)`); 1 point for the groupby expression.
Minor syntactic slips that are clearly understood (for example, a missing closing
bracket) lose at most 0.5 within the item at the grader's discretion.

### B5 — Chart choice (LO5, 2 points; also LO6)

**Model answer.**

| Question | Chart | x-axis | y-axis |
|---|---|---|---|
| (a) Temperature over 50 hours | line plot | Timestamp (time) | Temperature (°C) |
| (b) Distribution of Pressure | histogram | Pressure (hPa) or pressure bins | Number of readings / frequency |
| (c) Mean Power by day | bar chart | Day (category) | Mean Power (W) |

**Marking.** 2 points for all three chart types and both axis labels for each;
1 point for two correct rows; 0 points for one or none. Exact wording is not
required, but units or the quantity on each axis must be recognizable.

---

## Part C — Worked solutions and marking (2 × 5 points)

### C1 — NumPy on a sensor matrix (LO1, LO2; 5 points)

```python
readings = np.array([
    [21.0, 22.5, 23.0, 24.5],
    [25.0, 26.5, 27.0, 28.5],
    [29.0, 30.5, 31.0, 32.5],
])
```

**(a) Metadata (1 point).** `shape = (3, 4)` (3 sensors × 4 readings);
`ndim = 2`; `size = 3 × 4 = 12`.

**(b) Mean per sensor (1 point).** `readings.mean(axis=1)` averages across each
row, giving one value per sensor:

- sensor 1: `(21.0 + 22.5 + 23.0 + 24.5) / 4 = 91.0 / 4 = 22.75`
- sensor 2: `(25.0 + 26.5 + 27.0 + 28.5) / 4 = 107.0 / 4 = 26.75`
- sensor 3: `(29.0 + 30.5 + 31.0 + 32.5) / 4 = 123.0 / 4 = 30.75`

Answer: `array([22.75, 26.75, 30.75])`.

**(c) Reshape (1 point).** Row-major order: 21.0, 22.5, 23.0, 24.5, 25.0, 26.5,
27.0, 28.5, 29.0, 30.5, 31.0, 32.5. Reshaping to `(4, 3)` gives:

```text
[[21.0, 22.5, 23.0],
 [24.5, 25.0, 26.5],
 [27.0, 28.5, 29.0],
 [30.5, 31.0, 32.5]]
```

`reshaped[1, 2]` is row 1 (second row), column 2 (third column) = **26.5**.

**(d) Boolean filter (1 point).** Values greater than 28.0:
`28.5, 29.0, 30.5, 31.0, 32.5` — **5 values**. Sum:
`28.5 + 29.0 + 30.5 + 31.0 + 32.5 = 151.5`; mean `151.5 / 5 = 30.3`.

**(e) Column means and overall mean (1 point).** `axis=0` averages down each
column:

- column 0: `(21.0 + 25.0 + 29.0) / 3 = 75.0 / 3 = 25.0`
- column 1: `(22.5 + 26.5 + 30.5) / 3 = 79.5 / 3 = 26.5`
- column 2: `(23.0 + 27.0 + 31.0) / 3 = 81.0 / 3 = 27.0`
- column 3: `(24.5 + 28.5 + 32.5) / 3 = 85.5 / 3 = 28.5`

Answer: `array([25.0, 26.5, 27.0, 28.5])`. Overall mean:
`(91.0 + 107.0 + 123.0) / 12 = 321.0 / 12 = 26.75`. The `axis=0` result has four
values because it returns one mean per column; the overall mean reduces all 12
values to a single number.

**Marking.** 1 point per sub-part. Accept correct values in any equivalent
numeric form.

### C2 — Pandas cleaning and plotting (LO3, LO4, LO5; 5 points)

**(a) Missing counts (1 point).** `df.isna().sum()`:

| Column | Missing |
|---|---:|
| Timestamp | 0 |
| Temperature | 2 |
| Voltage | 1 |
| Current | 0 |
| Power | 1 |

(4 missing cells in total.)

**(b) `dropna()` (1 point).** Rows with any missing cell are index 1 (Temperature),
index 2 (Voltage and Power), and index 4 (Temperature). That leaves **3 rows**:

```text
2026-11-01 08:00
2026-11-01 08:45
2026-11-01 09:15
```

**(c) Calculated column and means (2 points).**

(i) `Power_Calculated = Voltage * Current`:

| Timestamp | Voltage | Current | Power_Calculated | Recorded Power |
|---|---:|---:|---:|---:|
| 08:00 | 12.0 | 1.0 | 12.0 | 12.0 |
| 08:45 | 12.2 | 1.5 | 18.3 | 18.3 |
| 09:15 | 12.0 | 2.0 | 24.0 | 24.0 |

Maximum absolute difference: **0.0 W** (floating-point evaluation gives about
`3.6 × 10^-15`, which is zero at the reported precision). The recorded Power is
consistent with Voltage × Current.

(ii) Mean Temperature: `(21.0 + 22.0 + 24.0) / 3 = 67.0 / 3 = 22.333…`
→ **22.33 °C**. Mean Power: `(12.0 + 18.3 + 24.0) / 3 = 54.3 / 3 = 18.1`
→ **18.10 W**.

**(d) Chart choice (1 point).**

- Power over time: **line plot**; x-axis Timestamp (time), y-axis Power (W).
- Distribution of Power: **histogram**; x-axis Power (W) in bins, y-axis Number
  of readings (frequency).

**Marking.** (a) 1 point for all five counts (0.5 if exactly one column count is
wrong). (b) 1 point for 3 rows and the three timestamps (0.5 if only one of the
two is correct). (c) 1 point for the three calculated values and the max
difference; 1 point for both means within rounding. (d) 1 point for both chart
types and labels (0.5 if one of the two is correct).

---

## Learning-objective map and points

| Item | Type | LO(s) | Points |
|---|---|---|---:|
| A1 | MCQ | LO1 | 1 |
| A2 | MCQ | LO2 | 1 |
| A3 | MCQ | LO2 | 1 |
| A4 | MCQ | LO2 | 1 |
| A5 | MCQ | LO2 | 1 |
| A6 | MCQ | LO3 (LO4) | 1 |
| A7 | MCQ | LO3 | 1 |
| A8 | MCQ | LO3 | 1 |
| A9 | MCQ | LO4 | 1 |
| A10 | MCQ | LO6 (LO5) | 1 |
| B1 | Short answer | LO1 | 2 |
| B2 | Short answer | LO2 | 2 |
| B3 | Short answer | LO4 (LO3) | 2 |
| B4 | Short answer | LO4 | 2 |
| B5 | Short answer | LO5 (LO6) | 2 |
| C1 | Applied | LO1, LO2 | 5 |
| C2 | Applied | LO3, LO4, LO5 | 5 |
| **Total** |  |  | **30** |

**Coverage notes.** Every LO1–LO6 objective appears in Parts A–C; LO7 is assessed
by the end-to-end project in the assignment, and LO8 by the assignment report.
No item depends on material not covered in Sessions 1–2.

## Marking guidance

- **Part A:** 1 point per correct letter; no partial credit; no negative marking.
- **Part B:** award the two point components described in each model answer.
  Answers that use equivalent terminology (for example, "array" for "vectorised")
  are acceptable. No half-points are needed except where stated for B4.
- **Part C:** mark each sub-part as described. Accept equivalent arithmetic and
  correct rounding; a value of `0.00` or "zero, up to floating-point error" is
  acceptable in C2(c). Do not penalize a missing unit if the number and method
  are correct, but subtract nothing for the omission in Part C (units are
  assessed in the assignment).
- **Ambiguity:** if a student gives a defensible alternative for a chart-choice
  item (for example, a line plot for the distribution), award credit only if the
  choice genuinely answers the stated question and the axes are labelled
  correctly; for A10, only a scatter plot fits the relationship question.
- **Total:** sum the three parts to 30. Record item-level marks so feedback can
  reference the LO map above. Release this key only after the submission window
  closes.
