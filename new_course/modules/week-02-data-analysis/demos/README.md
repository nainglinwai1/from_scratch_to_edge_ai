# Week 2 Demos

Two executed Jupyter notebooks that follow the two sessions. Run them from this
`demos/` folder so the relative dataset path resolves.

| File | Session | What it demonstrates | Executed runtime |
|---|---|---|---:|
| `week02_demo_1_numpy_pandas.ipynb` | Session 1 | NumPy arrays, dtypes, reshape, indexing, vectorisation, `axis` statistics, boolean masks, seeded random draws, `np.genfromtxt`; Pandas Series/DataFrame, loading and inspecting the sensor CSV, selecting, filtering, sorting, missing values (`dropna` vs `ffill`), dates, calculated columns, `groupby` | 17.9 s |
| `week02_demo_2_visualization_project.ipynb` | Session 2 | Line, scatter, histogram, bar, and 1×2 subplots; the end-to-end mini-project: load, inspect, clean, compute, draw four figures plus a 2×2 dashboard, export the cleaned CSV and summary JSON, verify artifacts | 27.9 s |
| `data/week2_sensor_dataset.csv` | Both | Copy of the Week 2 sensor log (200 rows × 6 columns) used by both notebooks and by the exercises | — |
| `artifacts/` | Session 2 | Generated outputs (see below) | — |

Runtimes were measured with `nbclient` on the course stack (Python 3.12,
NumPy 1.26.4, Pandas 3.0.5, Matplotlib 3.10.9) and include kernel start-up;
they vary with machine load. No network access is required.

## Run

```bash
cd modules/week-02-data-analysis/demos
jupyter lab week02_demo_1_numpy_pandas.ipynb
```

Or execute from a shell in this folder:

```bash
jupyter nbconvert --to notebook --execute --inplace week02_demo_1_numpy_pandas.ipynb
jupyter nbconvert --to notebook --execute --inplace week02_demo_2_visualization_project.ipynb
```

Both notebooks set `SEED = 42` for their random examples and use only relative
paths. Demo 2 writes its outputs to `artifacts/` (created on first run).

## Verified outputs

Demo 1 (`week02_demo_1_numpy_pandas.ipynb`) prints, among other results:

- raw shape `(200, 6)`; missing per column Temperature 22, Pressure 11,
  Voltage 23, Current 0, Power 0; **56** missing cells in **53** rows; 0 duplicates;
- `dropna()` leaves `(147, 6)`; `ffill()` leaves `(200, 6)`; Temperature mean
  27.21 °C (dropna) vs 27.32 °C (ffill);
- `Power_Calculated` vs recorded `Power`: max absolute difference **0.005 W**,
  mean **0.0023 W**; Resistance mean **8.90 Ω**;
- groupby day rows 48 / 72 / 27 and mean Power 20.64 / 19.30 / 20.84 W;
- `np.genfromtxt` Temperature: shape `(200,)`, 22 NaN, nanmean 27.19,
  nanmedian 27.26, 49 readings ≥ 30 °C (mean 32.47 °C).

Demo 2 (`week02_demo_2_visualization_project.ipynb`) writes and prints:

- `artifacts/cleaned_sensor_data.csv` — 147 rows × 8 columns (`Timestamp`,
  `Temperature`, `Pressure`, `Voltage`, `Current`, `Power`, `Power_Calculated`,
  `Resistance`), calculated columns rounded to 2 decimals;
- `artifacts/analysis_summary.json` — machine-readable summary of the counts and
  statistics quoted in the lessons, slides, quiz, and assignment;
- `artifacts/fig1_temperature_timeseries.png` — line plot, 147 points;
- `artifacts/fig2_voltage_current_scatter.png` — scatter, 147 points;
- `artifacts/fig3_power_histogram.png` — 15-bin histogram of Power;
- `artifacts/fig4_mean_power_by_day.png` — bar chart with counts in tick labels;
- `artifacts/fig5_sensor_dashboard.png` — 2×2 dashboard of the four panels;
- `artifacts/matplotlib_basics_subplots.png` — 1×2 fundamentals example.

The exact numeric values in `analysis_summary.json` are the canonical reference
results for the module. Figure file sizes depend on the Matplotlib build and
fonts and are not quoted as fixed values.

## Notebook structure

- **Demo 1** has 45 cells: setup, NumPy fundamentals (including reading the CSV
  with `np.genfromtxt`), Pandas fundamentals, and key-output/takeaway summaries.
- **Demo 2** has 31 cells: setup, Matplotlib fundamentals (with a saved example),
  project pipeline, export, artifact verification, and interpretation. Every
  plotting cell displays its figure in the notebook output and saves it to
  `artifacts/`.

Both notebooks were executed top to bottom with zero errors; outputs are saved
in the `.ipynb` files. To regenerate the artifacts, rerun Demo 2 from this
folder.

## Cleaning decision used in Demo 2

Demo 2 drops the 53 rows with any missing reading (`dropna()`), keeping 147
complete rows (73.5%). The alternative `ffill()` keeps 200 rows but invents 56
values and moves the Temperature mean from 27.21 °C to 27.32 °C. The choice is
recorded in the notebook and discussed in Lesson 2 §3.3; students may defend a
different justified rule in the assignment.
