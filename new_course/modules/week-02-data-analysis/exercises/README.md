# Week 2 Exercises

Three short, formative exercises that practise the Week 2 skills. Every student
notebook opens with its goal, time estimate, required submission, and a
self-check; the task cells are `TODO`s and the notebooks ship with **no saved
outputs**. Completed, executed versions live in [`solutions/`](solutions/).

| # | File | Aim | Minutes | Deliverable |
|---|---|---|---|---|
| 1 | `exercise_1_numpy.ipynb` | Create and inspect arrays, reshape and index, vectorise arithmetic, compute `axis` statistics, filter with boolean masks, draw seeded random integers, and load the real Temperature column with `np.genfromtxt` | ~20 min | Completed notebook with every `TODO` filled, plus the reflection |
| 2 | `exercise_2_pandas.ipynb` | Load the sensor CSV, audit missing values and duplicates, compare `dropna()` and `ffill()`, filter and sort, add dates and calculated columns, and group by day | ~25 min | Completed notebook with every `TODO` filled, plus the reflection |
| 3 | `exercise_3_visualization.ipynb` | Build and annotate line, scatter, histogram, and bar charts, combine two panels in a subplot grid, and save five PNGs in `figures/` | ~30 min | Completed notebook, the five saved PNGs, and the reflection |

Total: about 75 minutes of guided practice. Exercise 1 is assigned at the end of
Session 1; Exercises 2 and 3 complete the practice and prepare the assignment.

Solutions:

- `solutions/exercise_1_numpy_solution.ipynb`
- `solutions/exercise_2_pandas_solution.ipynb`
- `solutions/exercise_3_visualization_solution.ipynb` (with `solutions/figures/`)

Each solution notebook is the student version with the `TODO` cells filled in
and every cell run, so its outputs are visible. Try the task yourself first, then
compare.

## Dataset path

The dataset is shipped at `demos/data/week2_sensor_dataset.csv`. Relative to the
student notebooks in `exercises/`, that is
`../demos/data/week2_sensor_dataset.csv`; relative to `exercises/solutions/`,
it is `../../demos/data/week2_sensor_dataset.csv`. Every notebook opens with a
setup cell that checks these relative locations (and `data/week2_sensor_dataset.csv`)
and raises a clear error if none exists. Do not hard-code an absolute path. If
you move a notebook, set `DATA_PATH` manually.

## Setup

```bash
cd modules/week-02-data-analysis
python -m pip install -r requirements.txt
jupyter lab exercises/exercise_1_numpy.ipynb
```

Run the notebooks top to bottom with the environment that has the requirements
installed. The student notebooks have no outputs and no hidden downloads.

## Structure and self-check

- **Exercise 1 (NumPy):** Tasks 1–8 plus a reflection. It covers array
  metadata, `(3, 4)` reshape and `reshape(2, -1)`, six indexing selections,
  vectorised voltage arithmetic, `axis=0`/`axis=1` on a 2×3 matrix, boolean
  masking, a `default_rng(42)` draw of 12 integers, and `np.genfromtxt` on the
  Temperature column.
- **Exercise 2 (Pandas):** Tasks 1–6 plus a reflection. Expected checks include
  shape `(200, 6)`, 56 missing cells in 53 rows, 0 duplicates, 147 rows after
  `dropna()`, Temperature mean 27.19 °C (raw, 178 values) vs 27.21 °C (clean,
  147 rows), 53 rows with Current > 2.0 A, 50 rows below 25 °C, max
  `Power_Calculated` difference 0.005 W, mean Resistance 8.90 Ω, and daily rows
  48 / 72 / 27.
- **Exercise 3 (Matplotlib):** Tasks 1–6 plus a reflection. Expected files in
  `figures/`: `exercise_3_temperature_line.png`,
  `exercise_3_voltage_current_scatter.png`, `exercise_3_power_histogram.png`,
  `exercise_3_mean_power_by_day.png`, and `exercise_3_subplots.png`. Each must
  have a title and unit-labelled axes, and each must be saved before `plt.show()`.

The self-check at the end of each notebook lists the concrete criteria to tick
before submitting. The solution notebooks print the reference values so you can
compare after attempting the tasks.

## Submission instructions

1. Copy the student notebook you are working on and keep its task text unchanged.
2. Fill in every `TODO` cell, execute the notebook from the first cell to the
   last, and save it with the outputs you want assessed.
3. Replace each `*Your answer:*` placeholder in the markdown cells with a short
   written answer; include units where relevant.
4. Hand in the executed notebook(s), plus the `figures/` folder for Exercise 3,
   under the name your instructor asks for (for example
   `exercise_1_numpy_<yourname>.ipynb`). Do not hand in the solution notebooks.
5. Do your own work. You may discuss concepts with classmates, but the code and
   written answers must be yours; disclose AI-assistant help in the assignment
   report as the course policy requires.

## Notes for instructors

- Student notebooks are shipped with zero outputs and `execution_count: null`;
  the solution notebooks were executed on 2026-12-30 with the course stack
  (Python 3.12, NumPy 1.26.4, Pandas 3.0.5, Matplotlib 3.10.9) and contain no
  errors.
- Exercise 3's solution writes its PNGs to `solutions/figures/`; the five files
  are included as evidence that `savefig` ran.
- Pandas 3.0 removed `fillna(method="ffill")`; every notebook uses `.ffill()`.
- The student notebooks import `warnings` only where needed to silence an
  environment-specific Matplotlib font warning; no answer depends on it.
