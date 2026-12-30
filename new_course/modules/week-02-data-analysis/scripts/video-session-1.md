# Week 2 · Session 1 — Video recording script

## Data analysis with NumPy and Pandas

| Field | Value |
|---|---|
| **Module** | Week 2 — Data Analysis (From Scratch to Edge AI) |
| **Session** | 1 of 2 — NumPy and Pandas fundamentals |
| **Length** | 105 minutes (usable in a 90–120 minute timetable) |
| **Deck size** | 27 slides, numbered 1–27 |
| **Deck file** | `modules/week-02-data-analysis/slides/session-1.md` (Marp Markdown; theme `slides/theme.css`) |
| **Exported deck** | `modules/week-02-data-analysis/slides/export/session-1.html` · `slides/export/session-1.pptx` |
| **Assets for the edit** | Slides above; demo notebook `demos/week02_demo_1_numpy_pandas.ipynb`; dataset `demos/data/week2_sensor_dataset.csv`; canonical summary `demos/artifacts/analysis_summary.json` (Session 2); no figures in Session 1 |
| **On camera** | Lead instructor in a corner inset over 1080p slide capture |
| **Recording style** | Narrated slides with presenter inset, live annotation, and timed checkpoints; optional Demo 1 walkthrough after Slide 5; break at 0:40 |

**Recurring line (say it twice near the start and twice near the end):** “Inspect before you compute: arrays carry a shape and a dtype, tables carry missing values and types, and every cleaning decision changes the summary.”

**Production notes**

- **Camera and capture.** Record 1080p slides (1920 × 1080, 30 fps) full-frame with a corner inset for the presenter. Turn cursor highlighting on, point at the value or table row being discussed, annotate shape arithmetic and missing-value counts, and keep the pointer away from formulas while speaking.
- **Voice for captions.** Use short sentences and a steady pace. Read long numbers in groups (“two hundred rows”, “fifty-six cells”, “one hundred forty-seven”) and name units each time (“degrees Celsius”, “watts”, “ohms”). Stop fully at sentence ends and never talk over a `[PAUSE]` hold.
- **First-use terms.** Expand each expression when it is first spoken: NumPy (Numerical Python), dtype (data type), NaN (not a number), vectorisation, boolean mask, CSV (comma-separated values), Series, DataFrame, index, and groupby.
- **How to read the slides.** Paraphrase the bullets instead of reciting them: give the reasoning, work the arithmetic aloud, and summarise each table row by row. Deliver the Week 2 takeaway twice at the opening and twice at the close.
- **Numbers to keep fixed.** Use only the values recorded in `demos/artifacts/analysis_summary.json` and the instructor guide: 200 rows × 6 columns; 56 missing cells in 53 rows (50 rows with one missing, 3 with two); 0 duplicates; `dropna()` keeps 147 rows (73.5%); `ffill()` keeps 200 rows and moves the Temperature mean from 27.21 °C to 27.32 °C (median 27.43 → 27.34 °C); raw Temperature mean 27.19 °C over 178 values; clean Temperature mean 27.21 °C, median 27.43 °C, min 20.07 °C, max 34.78 °C, sample std 4.17 °C; 41 readings ≥ 30 °C (mean 32.45 °C); 50 readings < 25 °C; `Power_Calculated` vs `Power` max difference 0.005 W (mean 0.0023 W); Resistance mean 8.90 Ω, median 7.16 Ω, range 3.95–23.49 Ω; day rows 48/72/27 (raw 64/96/40) and mean Power 20.64/19.30/20.84 W; raw Current > 2.0 A = 73 rows; raw Temperature ≥ 30 °C and Voltage > 12 V = 21 rows; raw top-3 Power 36.73, 36.34, 35.72 W; clean top-3 36.73, 35.72, 35.68 W.
- **Pacing.** A `[PAUSE]` cue is a real silence: keep the slide or timer card on screen and do not fill it. The scripted `[SAY]` text is 3,360 words, roughly 24 minutes at 140 wpm. Everything else in each interval is set aside for `[DO]` actions, silent holds, checkpoint work, student practice, and the 10-minute break; avoid adding narration to fill the time.

---

## Run of show

| Clock | Slides | Segment | Delivery |
|---|---|---|---|
| 0:00–0:05 | 1–3 | Opening: roadmap and session goals | presenter on camera, narration |
| 0:05–0:33 | 4–11 | NumPy fundamentals | narration, annotation, prediction pauses |
| 0:33–0:40 | 12–13 | Checkpoint 1 and answers | student work, then walkthrough |
| 0:40–0:50 | — | Break | break |
| 0:50–1:18 | 14–21 | Pandas: tables, cleaning, groupby | narration, code trace, activity |
| 1:18–1:26 | 22–23 | Checkpoint 2 and answers | pair work, then walkthrough |
| 1:26–1:38 | 24–25 | Misconceptions, then practice | discussion and student work |
| 1:38–1:45 | 26–27 | Wrap-up: takeaways, homework, next session | presenter on camera, narration |

**How the clock breaks down.** The intervals above match the slide notes and the lesson plan: welcome 0:00–0:05; NumPy 0:05–0:40 with Checkpoint 1 at 0:33–0:40; break 0:40–0:50; Pandas 0:50–1:18; Checkpoint 2 1:18–1:23 with answers 1:23–1:26; misconceptions 1:26–1:31; guided practice 1:31–1:38; wrap-up 1:38–1:45. The non-speaking blocks mix independent work, pair discussion, and silence. Narration is 3,360 words, about 24 minutes at 140 wpm; the rest of each interval is deliberately reserved for `[DO]` actions, `[PAUSE]` holds, checkpoint work, exercises, and the break.

---

## Detailed script

**[0:00–0:01:30] Slide 1 — Data analysis with NumPy and Pandas**

[ON SCREEN] Title slide, session line, takeaway box.

[SAY] Welcome to Week 2. Last week you learned to write Python. Today we start using it on real data. Here is our compass for both sessions. “Inspect before you compute: arrays carry a shape and a dtype, tables carry missing values and types, and every cleaning decision changes the summary.” Let me say that again. “Inspect before you compute: arrays carry a shape and a dtype, tables carry missing values and types, and every cleaning decision changes the summary.” Everything today uses one file, a 200-row sensor log. The break is at 0:40, and the demo notebook is in the demos folder.

[DO] Read the takeaway twice; cut to presenter camera; hold on the dataset name.

[TRANSITION] Let’s see where Week 2 sits in the course.

**[0:01:30–0:03:00] Slide 2 — Where we are: from Python to data**

[ON SCREEN] Weeks 1–3 table; Session 1 and Session 2 split.

[SAY] Week 1 gave you variables, lists, loops, and functions. Week 2 answers a new question: how do I turn a raw file into trustworthy numbers? In Session 1 we build the two core structures — NumPy arrays and Pandas tables — and we clean the sensor log. In Session 2 we draw figures and run an end-to-end project on the same log. Week 3 then uses cleaned data to train a model. Notice that cleaning decisions sit right in the middle: every number we compute or plot later depends on what we do to the missing readings today.

[DO] Point Week 1 → Week 2 → Week 3; circle “clean” between them.

[TRANSITION] Here is what you will be able to do by 0:40.

**[0:03:00–0:05:00] Slide 3 — Session 1 at a glance**

[ON SCREEN] LO1–LO4 bullets; agenda with the break at 0:40.

[SAY] Four outcomes today. You will create, inspect, reshape, index, and slice NumPy arrays and explain shape, dimensions, size, and dtype. You will apply vectorised arithmetic, statistics along an axis, boolean masks, and seeded random numbers. You will load and inspect a CSV with Pandas, select, filter, and sort rows, and audit missing values. And you will clean with a justified policy, add calculated columns, and summarise with groupby. Here is the shape of the session: five minutes of welcome, thirty-five minutes of NumPy, a ten-minute break at 0:40, twenty-eight minutes of Pandas, a five-minute Checkpoint 2, then answers, misconceptions, practice, and wrap-up. Checkpoint 1 is at 0:33; Checkpoint 2 is at 1:18.

[DO] Walk the objectives, then the agenda; hold on “Break (10)”.

[TRANSITION] First, why bother with arrays at all?

**[0:05:00–0:08:00] Slide 4 — Why NumPy? Lists versus arrays**

[ON SCREEN] List-versus-array table; vectorisation quote.

[SAY] A Python list is flexible: it can hold an integer, a string, and a float at the same time, and each element is a separate object. That flexibility costs us when we want arithmetic. Adding two lists with a plus sign concatenates them; it does not add their values. Doubling every reading means writing a loop. A NumPy array — NumPy is short for Numerical Python — stores values of one dtype, one data type, in a contiguous block, and it knows its shape. Now `a + b`, `a * 2`, and `a.mean()` apply to the whole array. The loop still runs, but inside compiled NumPy code rather than Python. That is vectorisation: you write the operation on the array, and NumPy applies it element by element. The table picks out the differences that will bite you first: mixed types, plus, times, shape, and speed.

[DO] Point to each row; underline “element-wise” and “one dtype”.

[TRANSITION] Let’s create our first array.

**[0:08:00–0:11:30] Slide 5 — Creating arrays and data types**

[ON SCREEN] Array creation code; dtype note; arange versus linspace.

[SAY] We import NumPy as np by convention. `np.array` turns the list of readings into a float64 array: five values, shape (5,). Before I show the next line — what dtype would `np.array([1, 2, 3, 4])` have? Whole numbers become int64 on the course’s 64-bit Python; decimals become float64; mixing the two promotes the result to float. You can force a type with `dtype=float` or `dtype=int`. `np.arange(0, 1, 0.25)` gives 0, 0.25, 0.5, 0.75; notice the stop value, 1, is not included. `np.linspace(0, 1, 5)` gives five evenly spaced values and includes both ends. `zeros` and `ones` create blocks of 0 or 1 with a shape you choose.

[PAUSE 30 s] Students write the dtype of `np.array([1, 2, 3, 4])` and predict `len(np.arange(0, 1, 0.25))`.

[REVEAL] int64; four values, because the stop is exclusive.

[DO] Run the code; circle float64 and the two constructor lines.

[TRANSITION] Every array also knows its shape.

**[0:11:30–0:15:00] Slide 6 — Shape, dimensions, and reshape**

[ON SCREEN] 3×4 matrix code; shape/ndim/size; reshape results; the arithmetic rule.

[SAY] Here is a 3-by-4 matrix: three rows, four columns. `shape` is the tuple (3, 4); `ndim` is 2, the number of axes; `size` is 12, the number of elements, and indeed 3 times 4 is 12. Reshape changes the shape without changing the data or the count. NumPy reads the flat sequence in row-major order — first row, then second, then third — and fills the new shape the same way. `reshape(4, 3)` gives the four rows you see. `reshape(2, -1)` uses minus one to say “infer this dimension”: 12 divided by 2 is 6, so the shape is (2, 6). The product must stay the same: 3 times 4, 4 times 3, and 2 times 6 all equal 12. If it does not match, NumPy raises a ValueError. And reshape is not a transpose; for that you use `.T`.

[PAUSE 40 s] Students compute the shape of `matrix.reshape(6, -1)` and predict whether `reshape(5, 2)` works.

[REVEAL] (6, 2); `(5, 2)` fails because 5 × 2 = 10 ≠ 12.

[DO] Write 3 × 4 = 12 on the board; show the reshape output.

[TRANSITION] Once the shape is right, we can pick values out.

**[0:15:00–0:18:30] Slide 7 — Indexing and slicing**

[ON SCREEN] Indexing expressions with their results.

[SAY] If you know list indexing, you already know half of this. `matrix[1, 2]` means row index 1, column index 2, and that is the value 7 — remember both indices start at zero. `matrix[1]` gives the whole second row, 5 through 8. `matrix[:, 2]` takes every row of column 2: 3, 7, 11. The colon means all positions on that axis. `matrix[:2, :2]` stops before index 2 on both axes, so it gives the top-left 2-by-2 block. For the one-dimensional readings, index 0 is 22.5, negative one is the last value 23.5, and `readings[:3]` gives the first three. One warning: slices are views, so changing a slice can change the original; call `.copy()` when you need an independent array.

[PAUSE 30 s] Students write the expression for column 2 of `matrix` and the last element of `readings`.

[REVEAL] `matrix[:, 2]`; `readings[-1]`.

[DO] Annotate the comma as “row, column”; highlight the colon.

[TRANSITION] Now the operation that makes NumPy worth learning.

**[0:18:30–0:22:30] Slide 8 — Vectorisation and arithmetic**

[ON SCREEN] Voltage plus noise code; results in volts and millivolts; broadcasting example.

[SAY] Two arrays of the same shape combine element by element. Take base voltages 12.1, 12.2, 11.9, 12.0 and noise 0.1, minus 0.05, 0.2, minus 0.1. Add them: 12.1 plus 0.1 is 12.2; 12.2 minus 0.05 is 12.15; 11.9 plus 0.2 is 12.1; 12.0 minus 0.1 is 11.9. Multiply the array by 1000 and you get millivolts: 12,200; 12,150; 12,100; 11,900. A scalar like 1000 is broadcast to every element. We wrap the sum in `np.round(..., 2)` because binary floating point can surprise you: 0.1 plus 0.2 prints as 0.30000000000000004, and 12.2 minus 0.05 is stored as 12.149999999999999; rounding returns the intended two-decimal readings. Broadcasting also works across dimensions: adding the length-three array 10, 20, 30 to a two-by-three matrix adds 10 to the first column, 20 to the second, and 30 to the third, in every row. If the shapes cannot line up, NumPy raises ValueError.

[PAUSE 30 s] Students compute the mean of the four actual voltages and the result of `actual + 0.5`.

[REVEAL] 12.0875 V; 12.7, 12.65, 12.6, 12.4 V.

[DO] Annotate each sum; underline “element by element” and “broadcast”.

[TRANSITION] Arithmetic on whole arrays makes summaries equally easy.

**[0:22:30–0:26:30] Slide 9 — Statistics and the `axis` argument**

[ON SCREEN] Statistics code; 3×4 sensor matrix; axis results; ddof note.

[SAY] NumPy has max, min, mean, median, std, and more. For a two-dimensional array, axis chooses the direction. Here are three sensors, four readings each. `mean(axis=1)` collapses the columns and keeps one value per row — one mean per sensor: 21.5, 25.5, and 29.5; check the first: 20 plus 21 plus 22 plus 23 is 86, divided by 4 is 21.5. `mean(axis=0)` collapses the rows and keeps one value per column: 24, 25, 26, 27; column 0 is 20 plus 24 plus 28, that is 72, divided by 3 is 24. With no axis you get one number, 25.5. The rule to remember: axis equals zero collapses rows, so you get one result per column; axis equals one collapses columns, so one per row. One more trap: NumPy’s std defaults to ddof zero, the population formula; pandas’ std defaults to ddof one, the sample formula. With four values, the two differ by the square root of four-thirds, about 1.155. State which you used.

[PAUSE 45 s] Students compute `sensor_matrix.mean(axis=0)` for a different 2×3 matrix and say which axis gives one mean per row.

[REVEAL] axis=1 gives one mean per row; axis=0 one per column.

[DO] Draw the collapse arrows on the matrix; circle axis=0 and axis=1.

[TRANSITION] Statistics summarise all rows; sometimes we want only some.

**[0:26:30–0:30:00] Slide 10 — Boolean indexing**

[ON SCREEN] Mask code; count and mean; band example; dataset counts.

[SAY] A comparison on an array returns a boolean array of the same shape. `actual > 12.0` gives True, True, True, False. Put that mask inside square brackets and NumPy keeps only the True positions: 12.2, 12.15, 12.1. True counts as 1, so summing the mask gives the count, 3; and the mean of those three values is 36.45 divided by 3, 12.15. To combine conditions, use ampersand for and, pipe for or, tilde for not, and wrap every comparison in parentheses, because ampersand binds more tightly than the comparison operators. `(actual >= 12.0) & (actual <= 12.15)` selects 12.15 and 12.1. On the cleaned sensor data, Temperature at or above 30 degrees selects 41 readings with mean 32.45; below 25 degrees selects 50. Do not use Python’s `and` or `or` on arrays — they raise ValueError.

[PAUSE 30 s] Students write the mask for readings between 20 and 30 degrees inclusive and count them.

[REVEAL] `(temps >= 20) & (temps <= 30)`; on the cleaned data it selects 106 of 147 readings, because no reading equals exactly 30 °C and the 41 values above 30 are excluded.

[DO] Show the mask; highlight the parentheses in `(a >= 20) & (a <= 30)`.

[TRANSITION] Next: how do we make random numbers repeatable?

**[0:30:00–0:33:00] Slide 11 — Random numbers with a seed**

[ON SCREEN] Seeded generator code; 10 integers; mean, max, filtered values; repeat check.

[SAY] Graded work must be reproducible, so we create the random generator with a seed: `np.random.default_rng(42)`. Drawing ten integers with `rng.integers(50, 101, size=10)` gives 54, 89, 83, 72, 72, 93, 54, 85, 60, 54. Notice the upper bound is exclusive: 50 to 101 produces 50 through 100. The mean is 716 divided by 10, 71.6; the maximum is 93; values at or above 75 are 89, 83, 93, 85. Now watch this: a generator advances its internal state on every call, so two calls on the same generator give different draws. But if you create a fresh `default_rng(42)` and repeat the same calls in the same order, you get the same sequence — `np.array_equal` prints True. That is why every graded notebook records `SEED = 42`.

[PAUSE 30 s] Students predict whether two calls on the *same* generator give the same values, and whether two fresh generators with the same seed do.

[REVEAL] Same generator: different. Two fresh generators: same.

[DO] Run both checks; circle `default_rng(42)` and “exclusive”.

[TRANSITION] Before we move to tables, one bridge: NumPy can read the CSV too.

**[0:33:00–0:37:00] Slide 12 — Checkpoint 1 — NumPy**

[ON SCREEN] Four checkpoint questions; 4-minute timer.

[SAY] Time for Checkpoint 1. Work alone for four minutes, then compare with a neighbour. Question one: for `a = np.arange(24).reshape(4, -1)`, what is its shape, and what is `a.mean(axis=1)`? Question two: for the array 11.5, 12.0, 12.5, 11.0, how many values are at least 12.0, and what is their mean? Question three: write the boolean expression for temperatures between 20 and 30 inclusive. Question four: why does `np.random.default_rng(42)` repeat the same draws when the snippet is run twice? Start now; I’ll keep the timer visible.

[PAUSE 3:15] Silent student work; timer card “Checkpoint 1 — 4:00”.

[DO] Circulate or hold the timer card; do not reveal answers until 0:37.

[TRANSITION] Let’s check your answers.

**[0:37:00–0:40:00] Slide 13 — Checkpoint 1 — answers**

[ON SCREEN] Worked answers to the four questions.

[SAY] Let’s walk through them. One: 24 divided by 4 is 6, so the shape is (4, 6); the rows are 0 to 5, 6 to 11, 12 to 17, and 18 to 23, with means 2.5, 8.5, 14.5, and 20.5. Two: the mask is False, True, True, False; the selected values are 12.0 and 12.5; their mean is 25 divided by 2, 12.25. Three: `(temps >= 20) & (temps <= 30)`, with each comparison in parentheses. Four: the seed fixes the starting state, and the calls are made in the same order, so the sequence repeats; reusing the same generator continues the sequence instead. One habit: write the unit next to every number — degrees Celsius, volts, humidity percent. Take ten minutes now; we resume at 0:50 with tables.

[REVEAL] Reveal worked answers one at a time; then hold the break card.

[BREAK — 10 minutes]

[DO] Break card with a countdown; no narration during the break.

[TRANSITION] Welcome back. Let’s turn arrays into labelled tables.

**[0:50:00–0:53:30] Slide 14 — From arrays to tables: Series and DataFrame**

[ON SCREEN] Series and DataFrame construction code; shape (4, 3); definitions.

[SAY] NumPy gives us arrays; Pandas gives us labelled tables. A Series is one labelled column: values plus an index. Here the index is A, B, C and the values are 10, 20, 30. A DataFrame is a table of columns that share a row index. We can build one from a dictionary: Sensor_ID, Temperature, Status. Before we print the shape — how many rows and columns? Four rows and three columns, so (4, 3). Each column of a DataFrame is a Series. Unlike an array, different columns can have different dtypes: text, integers, floats, dates. The default index is 0, 1, 2, and so on, but labels can be strings or dates.

[PAUSE 20 s] Students predict the shape of `df_mock` and the dtype of its Status column.

[REVEAL] (4, 3); a text/str dtype.

[DO] Run the examples; point to index and columns.

[TRANSITION] Real data does not arrive as a dictionary; it arrives as a file.

**[0:53:30–0:57:00] Slide 15 — Loading and inspecting the sensor log**

[ON SCREEN] read_csv, shape, head, info, describe code; non-null/missing table.

[SAY] We load the CSV with `pd.read_csv`. CSV means comma-separated values. `df.shape` is (200, 6): two hundred readings, six columns — Timestamp, Temperature, Pressure, Voltage, Current, Power. `head(3)` shows the first three rows. `info()` shows each column’s non-null count and dtype. On the course stack, pandas 3.0.5, Timestamp is stored as text, `str`, and the five measurements are float64. Look at the non-null counts: Temperature has 178 values, so 22 are missing; Pressure 189, so 11 missing; Voltage 177, so 23 missing; Current and Power have all 200. `describe()` rounds to two decimals and skips missing values column by column; its standard deviation uses ddof one. So the raw mean Temperature, 27.19 degrees, is the mean of 178 values, not 200. Read the counts before the means.

[PAUSE 30 s] Students read the table and say which columns are complete and how many cells are missing in total.

[REVEAL] Current and Power complete; 22 + 11 + 23 = 56 missing cells.

[DO] Point to the count column; scroll the info output.

[TRANSITION] Now that the table is loaded, let’s take a piece of it.

**[0:57:00–1:00:30] Slide 16 — Selecting rows and columns**

[ON SCREEN] Series versus DataFrame selection; loc and iloc; inclusive slice warning.

[SAY] One pair of square brackets with a column name returns a Series; `df["Temperature"]` has shape (200,). A list of names inside the brackets returns a DataFrame: Timestamp, Voltage, Current, shape (200, 3). `.loc` selects by label; `.iloc` selects by integer position. `df.loc[0, "Timestamp"]` is the first timestamp, 2026-11-01 08:00, and `df.iloc[0, 0]` gives the same value. `df.loc[0:2, ["Timestamp", "Temperature"]]` returns rows 0, 1, and 2 — three rows, because `.loc` is inclusive on both ends, unlike a Python slice which stops before the end. That off-by-one catches many beginners, so remember: `.loc` includes its end label.

[PAUSE 25 s] Students write the expression for rows 10 to 12 and the Temperature column only.

[REVEAL] `df.loc[10:12]`; `df["Temperature"]` (Series) or `df[["Temperature"]]` (DataFrame).

[DO] Show both outputs; circle 0:2 and “inclusive”.

[TRANSITION] Often we do not want all rows; we want rows that satisfy a condition.

**[1:00:30–1:04:00] Slide 17 — Filtering and sorting**

[ON SCREEN] Filtering code; raw counts; top-3 table with NaN Voltage row; teaching note.

[SAY] A comparison on a Series gives a boolean Series; `df[mask]` keeps the True rows. `df["Current"] > 2.0` selects 73 rows from the raw data. Two conditions — Temperature at least 30 and Voltage greater than 12 — select 21 raw rows. Now sort by Power, descending, and take the top three. The highest is 36.73 watts at 2026-11-02 15:30. The second is 36.34 watts — and look at its Voltage: NaN, not a number. It is a real row in the raw file, so it appears in raw filters and sorts. But when we clean the data, that row disappears, because we cannot use a row with a missing voltage. The clean top three become 36.73, 35.72, and 35.68 watts. That is the lesson of this slide: clean first, then filter and sort; otherwise you are describing rows your analysis will not keep.

[PAUSE 40 s] Students predict the cleaned top three and check whether the 36.34 W row survives.

[REVEAL] It does not; cleaned top three are 36.73, 35.72, 35.68 W.

[DO] Point to the NaN cell; show the clean sort in the demo notebook.

[TRANSITION] That raises the question the whole session has been building to: what do we do with missing values?

**[1:04:00–1:08:00] Slide 18 — Missing values: 56 cells in 53 rows**

[ON SCREEN] Audit and cleaning code; the 50+3 arithmetic; dropna versus ffill; pandas 3.0 note.

[SAY] This is the key slide of the session. The audit is three lines. Missing per column: Temperature 22, Pressure 11, Voltage 23, and zero in the other columns. Total missing cells: 56. Rows with at least one missing value: 53. Duplicate rows: zero. Why is 53 smaller than 56? The distribution is 147 rows with nothing missing, 50 rows with one missing cell, and 3 rows with two missing cells. That is 50 plus 3 equals 53 rows, and 50 times 1 plus 3 times 2 equals 56 cells. Now the decision. `dropna()` removes any row with a missing cell: 200 minus 53 is 147 rows, so we keep 73.5 percent. `ffill()` copies the previous valid value forward: all 200 rows stay filled, but the Temperature mean moves from 27.21 to 27.32 degrees, and the median from 27.43 to 27.34. Neither policy is always right. Dropping loses data; filling invents values. Choose, apply, and record the cost. One version note: on pandas 3.0 use `.ffill()`; the old `fillna(method="ffill")` argument was removed and raises TypeError.

[PAUSE 45 s] Students compute 200 − 53 and the percentage retained, and decide what they would choose for the station.

[REVEAL] 147 rows; 147 / 200 = 73.5%; reasons will differ — defend them.

[DO] Annotate 50 + 3 = 53 and 50 + 6 = 56; show both row counts.

[TRANSITION] With a policy chosen, we finish the audit and prepare dates.

**[1:08:00–1:10:30] Slide 19 — Duplicates, dtypes, and time**

[ON SCREEN] Duplicate checks; to_datetime and Day counts.

[SAY] We already saw zero duplicate rows; checking duplicate timestamps gives zero as well. Then parse the Timestamp column with `pd.to_datetime`, so Python understands it as a date instead of text. The cleaned data runs from 2026-11-01 08:00 to 2026-11-03 09:45 — 49.75 hours, with a reading every 15 minutes. Add a Day column with `.dt.strftime("%Y-%m-%d")`, and count rows per day: 48 on 1 November, 72 on 2 November, 27 on 3 November. Sum them: 48 plus 72 is 120, plus 27 is 147 — the cleaned row count. The raw log has 64, 96, and 40 scheduled readings; day 3 ends at 09:45, so it is a partial day. Dropna removes 16, 24, and 13 rows: day 2 loses the most in absolute terms, while day 3 has the highest missing share, 13 of 40, or 32.5 percent. Report the row counts per day as a limitation. Always parse timestamps before grouping or plotting by date.

[PAUSE 30 s] Students add the three counts and explain why day 3 has only 27 complete rows.

[REVEAL] 147; day 3 is a partial day: 40 scheduled, 13 dropped, 27 remain.

[DO] Point to the three counts; circle “49.75 hours”.

[TRANSITION] Now we derive two new columns from the existing measurements.

**[1:10:30–1:14:00] Slide 20 — New columns from existing ones**

[ON SCREEN] Power_Calculated and Resistance code; max/mean difference; resistance summary.

[SAY] New columns are vectorised arithmetic. `Power_Calculated = Voltage * Current`, and `Resistance = Voltage / Current`. Now check the recorded Power against our calculation. For each clean row, recorded Power is rounded to two decimals. The largest absolute difference is 0.005 watts; the mean absolute difference is 0.0023 watts. That is exactly what rounding to two decimals produces, so the recorded Power is consistent with the voltage and current sensors — it is not a separate measurement error. Resistance, in ohms, has mean 8.90, median 7.16, and range 3.95 to 23.49 ohms. The largest comes from 11.98 volts at 0.51 amps; the smallest from 11.82 volts at 2.99 amps. Low current makes resistance sensitive to small changes, which is a useful limitation to mention. Compute unrounded; round only for display or export.

[PAUSE 30 s] Students compute 12.0 × 2.0 and 12.0 / 2.0 for one row and check the rounding claim.

[REVEAL] 24.0 W and 6.0 Ω; rounding to two decimals explains differences up to 0.005 W.

[DO] Point to 0.005 and 8.90; mention unrounded internal values.

[TRANSITION] One more Pandas tool: summarise by group.

**[1:14:00–1:18:00] Slide 21 — Groupby and aggregation**

[ON SCREEN] Groupby aggregation code; daily table; unequal counts note.

[SAY] Groupby splits rows by a key, aggregates each group, and combines the results into a table. Here we group by Day and ask for four things: the number of rows, the mean Temperature, the mean Power, and the maximum Power. Read the table. Day 1: 48 rows, mean temperature 27.15, mean power 20.64 watts, max 35.34. Day 2: 72 rows, 27.56 degrees, 19.30 watts, max 36.73. Day 3: 27 rows, 26.40 degrees, 20.84 watts, max 34.66. The counts sum to 147. Notice that day 2 has 72 readings while day 3 has only 27. A mean over 27 readings is less precise than a mean over 72, so do not treat a small difference in means as a strong finding. The pattern of missing rows is itself information. Also, `size` counts rows in each group, including any missing values; on this clean table that is the same as `count`.

[PAUSE 30 s] Students compute the sum of the row counts and identify the day with the fewest readings.

[REVEAL] 48 + 72 + 27 = 147; day 3 has 27.

[DO] Point to each row of the table; circle 48/72/27.

[TRANSITION] Let’s check what you can do with Pandas.

**[1:18:00–1:23:00] Slide 22 — Checkpoint 2 — Pandas**

[ON SCREEN] Five checkpoint questions; 5-minute timer.

[SAY] Checkpoint 2. Work with a neighbour for five minutes. One: after `clean = df.dropna()`, how many rows remain, and what fraction of 200 is that? Two: `df["Temperature"].mean()` is 27.19 degrees, but `clean["Temperature"].mean()` is 27.21. Why do they differ? Three: write the expressions to add `Resistance = Voltage / Current` and to count rows by Day. Four: what is the highest Power in the cleaned data, and on which timestamp? Five: if you chose `ffill()`, what happens to the Temperature mean? Start now.

[PAUSE 4:15] Silent pair work; timer card “Checkpoint 2 — 5:00”.

[DO] Circulate; listen for the 178-versus-147 explanation.

[TRANSITION] Let’s work through the answers.

**[1:23:00–1:26:00] Slide 23 — Checkpoint 2 — answers**

[ON SCREEN] Worked answers to the five questions.

[SAY] One: 147 rows remain; 147 divided by 200 is 0.735, or 73.5 percent. Two: the raw mean uses the 178 non-missing Temperature values, while the cleaned mean uses the 147 rows where every sensor value is present. The two numbers answer slightly different questions; the difference is 0.02 degrees. Three: `clean["Resistance"] = clean["Voltage"] / clean["Current"]`, and either `clean["Day"].value_counts()` or `clean.groupby("Day").size()`. Four: 36.73 watts at 2026-11-02 15:30 — and remember, the raw second-highest, 36.34 watts, was dropped because its voltage is missing. Five: the mean rises to 27.32 degrees, because filled values copy earlier readings into the gaps. Give yourself a tick for each answer you got; we will clear up the common traps next.

[REVEAL] Reveal answers one at a time.

[DO] Point to 73.5%, 178 versus 147, 36.73 W, 27.32 °C.

[TRANSITION] Here are the traps that show up most often.

**[1:26:00–1:31:00] Slide 24 — Common misconceptions**

[ON SCREEN] Six misconception corrections.

[SAY] Six misconceptions to correct now. One: “An array is just a faster list.” No — an array has one dtype, a fixed shape, and element-wise arithmetic; a list plus a list concatenates. Two: “reshape reorders values.” It fills in row-major order and keeps the flat sequence; for a transpose, use `.T`. Three: “axis equals zero means columns.” Axis zero collapses rows, which is why you get one value per column. Four: “dropna drops columns.” It drops rows; columns need `dropna(axis=1)`, and that is rarely what you want. Five: “Pandas and NumPy compute the same mean and standard deviation.” Pandas skips missing values and its std uses ddof one; NumPy propagates NaN and its std uses ddof zero. Six: “I can clean after filtering.” Raw filters include rows that cleaning removes — the 36.34-watt row is the proof. Which of these surprised you most?

[PAUSE 45 s] Students name the misconception that surprised them; brief pair discussion.

[REVEAL] No single answer; reinforce the clean-first rule and the ddof difference.

[DO] Tick each item; annotate the 36.34 W example.

[TRANSITION] It is time to practise.

**[1:31:00–1:38:00] Slide 25 — Guided practice: Exercises 1 and 2**

[ON SCREEN] Exercise table with focus and time; dataset path; self-check reminder.

[SAY] Open Exercise 1, “NumPy array skills”, about twenty minutes, and Exercise 2, “Pandas cleaning and summaries”, about twenty-five minutes. The dataset is in the demos folder, at `../demos/data/week2_sensor_dataset.csv` from the exercises folder; the setup cell finds it for you. Work in your own copy, complete every TODO, and use the self-check at the end of each notebook. The solutions are in `exercises/solutions` — attempt the tasks first, then compare. I’ll circulate for the next seven minutes; start with Exercise 1 if you are not sure where to begin. Ask yourself as you go: which cleaning policy would I defend, and what does it cost?

[PAUSE 6:00] Students work on Exercises 1 and 2; instructor circulates.

[DO] Answer individual questions; point to the self-check lists; do not project solutions.

[TRANSITION] Let’s pull the session together.

**[1:38:00–1:41:30] Slide 26 — Key takeaways**

[ON SCREEN] Five takeaway bullets with canonical numbers.

[SAY] Five things to keep. Arrays have shape, dtype, and size; reshape preserves the element count. Vectorisation replaces loops, and axis chooses the reduction direction. Inspect first: 200 rows by 6 columns, 56 missing cells in 53 rows, zero duplicates. Cleaning is a decision: dropna gives 147 rows and a mean of 27.21 degrees; ffill gives 200 rows and 27.32 degrees. Pandas adds calculated columns and groupby; Power_Calculated matches recorded Power within 0.005 watts. And the takeaway from the start, one more time: “Inspect before you compute: arrays carry a shape and a dtype, tables carry missing values and types, and every cleaning decision changes the summary.”

[DO] Read the takeaway again; hold on the canonical numbers.

[TRANSITION] One last slide: what to do before Session 2.

**[1:41:30–1:45:00] Slide 27 — Homework and Session 2 preview**

[ON SCREEN] Homework list; Session 2 topics.

[SAY] Before Session 2: run the demo notebook from top to bottom and compare its outputs with yours; complete Exercises 1 and 2 and pass each self-check; and write two sentences defending your cleaning policy — you will use them in the Session 2 project. In Session 2 we draw line, scatter, histogram, and bar charts, learn subplots and saving figures, and run the full workflow on this same log: load, inspect, clean, compute, plot, and export a cleaned CSV plus five figures. Bring your cleaning policy; we will compare dropna’s 147 rows and 27.21 degrees with ffill’s 200 rows and 27.32 degrees, and justify the choice in the report. Thanks for today; see you in Session 2.

[PAUSE 5 s] Hold on the preview slide; fade to end card.

[DO] End card with Session 2 time and the demo/assignment paths.

[TRANSITION] Fade to the end card and hold for three seconds.
