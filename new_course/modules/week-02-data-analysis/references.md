# Week 2 References — Data Analysis with NumPy, Pandas, and Matplotlib

This list supports the Week 2 module. Use section (a) for array mechanics, section
(b) for tabular data and cleaning, section (c) for figures, and section (d) for
Python-level summaries and longer reading. Every URL below was opened and checked
on **2026-12-30**.

The documentation sites track the latest releases (NumPy 2.5, pandas 3.1.2, and
Matplotlib 3.11.2 were live on the access date), while this module was executed on
the pinned course stack: **NumPy 1.26.4, pandas 3.0.5, Matplotlib 3.10.9** (Python
3.12). Where a live page and the pinned package disagree, the installed package is
authoritative; version-sensitive notes are called out in the annotations.

## (a) NumPy documentation

**1. NumPy.** *NumPy: the absolute basics for beginners* (NumPy documentation).
https://numpy.org/doc/stable/user/absolute_beginners.html. Accessed 2026-12-30.
Annotation: A single-page introduction to arrays, `dtype`, `shape`, indexing,
slicing, reshaping, and vectorised operations. The best first stop when a student
asks why `array * 2` is different from a Python list.

**2. NumPy.** *Array creation* (NumPy documentation).
https://numpy.org/doc/stable/user/basics.creation.html. Accessed 2026-12-30.
Annotation: Documents `np.array`, `arange`, `linspace`, `zeros`, `ones`, and the
rules for choosing a dtype from the input. Supports Session 1 §2.2.

**3. NumPy.** *Indexing on ndarrays* (NumPy documentation).
https://numpy.org/doc/stable/user/basics.indexing.html. Accessed 2026-12-30.
Annotation: Covers basic 1-D and N-D indexing, slicing, integer arrays, and
boolean masks. Useful for the "row, column" notation and for explaining why
`arr[arr > 25]` returns only the True positions.

**4. NumPy.** *Broadcasting* (NumPy documentation).
https://numpy.org/doc/stable/user/basics.broadcasting.html. Accessed 2026-12-30.
Annotation: Explains how NumPy expands shapes during element-wise operations
(including scalar and 1-D/2-D examples). Background for Session 1 §2.5.

**5. NumPy.** *The N-dimensional array (`ndarray`)* (NumPy documentation).
https://numpy.org/doc/stable/reference/arrays.ndarray.html. Accessed 2026-12-30.
Annotation: Reference for `ndarray` attributes such as `shape`, `ndim`, `size`,
`dtype`, and `reshape`. Use it to confirm that `reshape` preserves the total
number of elements.

**6. NumPy.** *Random Generator* (NumPy documentation).
https://numpy.org/doc/stable/reference/random/generator.html. Accessed 2026-12-30.
Annotation: Documents `np.random.default_rng(seed)` and the `Generator` methods
(`integers`, `normal`, `random`). Explains why the modern generator is preferred
over the legacy `np.random.rand` global state; the `seed` argument gives
reproducible draws, as used in the Week 2 demos and exercises.

## (b) Pandas documentation

**7. Pandas.** *10 minutes to pandas* (pandas documentation).
https://pandas.pydata.org/docs/user_guide/10min.html. Accessed 2026-12-30.
Annotation: A compact tour of Series and DataFrame creation, selection,
filtering, `sort_values`, `describe`, and `groupby`. A good cheat sheet for
students after Session 1.

**8. Pandas.** *Intro to data structures* (pandas documentation).
https://pandas.pydata.org/docs/user_guide/dsintro.html. Accessed 2026-12-30.
Annotation: Defines Series (one labelled column) and DataFrame (a labelled table
of columns with a shared index), including construction from dictionaries and
the difference between `df["col"]` and `df[["col"]]`.

**9. Pandas.** *Indexing and selecting data* (pandas documentation).
https://pandas.pydata.org/docs/user_guide/indexing.html. Accessed 2026-12-30.
Annotation: Reference for `[]`, `.loc`, `.iloc`, and boolean masks, and for the
pandas 3.0 Copy-on-Write default: chained indexing no longer writes back, which
is why the module calls `.copy()` after `dropna()` before adding columns.

**10. Pandas.** *Working with missing data* (pandas documentation).
https://pandas.pydata.org/docs/user_guide/missing_data.html. Accessed 2026-12-30.
Annotation: Documents `isna`, `dropna`, `fillna`, and the dedicated `ffill` /
`bfill` methods, plus their trade-offs. **Version note:** pandas 3.0 removed the
old `fillna(method="ffill")` argument; on the course stack use `df.ffill()`.
Pandas also skips missing values by default in reductions such as `.mean()`.

**11. Pandas.** *Group by: split-apply-combine* (pandas documentation).
https://pandas.pydata.org/docs/user_guide/groupby.html. Accessed 2026-12-30.
Annotation: Explains the grouping model and named aggregation
(`groupby("Day").agg(rows=("Power", "size"), ...)`). This is the reference for
Session 1 §3.7 and the project's daily summary.

**12. Pandas.** *IO tools (text, CSV, HDF5, …)* (pandas documentation).
https://pandas.pydata.org/docs/user_guide/io.html. Accessed 2026-12-30.
Annotation: Documents `read_csv` and `to_csv`, including `index=False` and
`parse_dates`. Relevant to loading the Week 2 sensor log and exporting the cleaned
CSV without an extra unnamed index column.

## (c) Matplotlib documentation

**13. Matplotlib.** *Quick start guide* (Matplotlib documentation).
https://matplotlib.org/stable/users/explain/quick_start.html. Accessed 2026-12-30.
Annotation: Introduces the figure and axes model, `plt.subplots`, plotting
methods on an `Axes`, titles, labels, legends, and `plt.show()`. The main
conceptual reference for Session 2 §2.

**14. Matplotlib.** *Pyplot tutorial* (Matplotlib documentation).
https://matplotlib.org/stable/tutorials/pyplot.html. Accessed 2026-12-30.
Annotation: Covers the stateful `plt.*` interface used in the lesson's first
examples (`plt.plot`, `plt.title`, `plt.xlabel`, `plt.ylabel`, `plt.legend`) and
how it relates to explicit figure/axes objects.

**15. Matplotlib.** *Introduction to Axes (or Subplots)* (Matplotlib documentation).
https://matplotlib.org/stable/users/explain/axes/axes_intro.html. Accessed 2026-12-30.
Annotation: Explains how `fig, ax = plt.subplots(...)` and `fig, axes =
plt.subplots(2, 2)` map to panels, how to set per-panel titles and labels, and
why `tight_layout()` is useful. Supports the subplot and dashboard sections.

**16. Matplotlib.** *matplotlib.pyplot.savefig* (Matplotlib documentation).
https://matplotlib.org/stable/api/_as_gen/matplotlib.pyplot.savefig.html. Accessed 2026-12-30.
Annotation: API reference for `savefig`: the `fname` argument, `dpi`,
`bbox_inches`, `transparent`, and supported output formats. It documents the
call's parameters only; the save-before-`show()` ordering used in the lessons is
a course convention, not a claim made on this page.

**17. Matplotlib.** *Examples gallery* (Matplotlib documentation).
https://matplotlib.org/stable/gallery/index.html. Accessed 2026-12-30.
Annotation: Browsable gallery of plot types (lines, bars, scatter, histograms,
subplots). Useful when a student asks "what chart should I use for this?" and
wants a template to adapt.

## (d) Python summary statistics and longer reading

**18. Python Software Foundation.** *`statistics` — Mathematical statistics
functions* (Python 3 documentation).
https://docs.python.org/3/library/statistics.html. Accessed 2026-12-30.
Annotation: Defines mean, median, variance, and standard deviation, including the
distinction between population and sample statistics. Supports the `ddof=0` versus
`ddof=1` discussion: NumPy's `std()` defaults to `ddof=0`, while pandas'
`Series.std()` defaults to `ddof=1`.

**19. Python Software Foundation.** *The Python Tutorial* (Python 3 documentation).
https://docs.python.org/3/tutorial/index.html. Accessed 2026-12-30.
Annotation: Background for the Week 1 prerequisites — lists, dictionaries,
loops, and functions. Useful when a student needs to revisit the Python syntax
that NumPy and Pandas build on.

**20. McKinney, W.** *Python for Data Analysis, 3rd edition* (2022; online edition).
https://wesmckinney.com/book/. Accessed 2026-12-30.
Annotation: The creator of pandas wrote this book; it covers NumPy arrays, pandas
data structures, missing data, aggregation, and visualization in depth. The
online edition is free to read. Optional reading for students who want the full
treatment beyond the two sessions.

**21. VanderPlas, J.** *Python Data Science Handbook* (online edition).
https://jakevdp.github.io/PythonDataScienceHandbook/. Accessed 2026-12-30.
Annotation: A freely available book covering NumPy, Pandas, and Matplotlib in
matched chapters. Its "Visualization with Matplotlib" section is a good next step
after Session 2 for chart design and customization.

## Notes on use

- The Week 2 dataset is synthetic and is shipped with the module at
  `demos/data/week2_sensor_dataset.csv`; it is not a public dataset and needs no
  external licence.
- Cite the pinned installed versions, not only the live documentation, when a
  behaviour matters (for example, `ffill()` versus the removed
  `fillna(method=...)`).
- Access date for every URL above: **2026-12-30**.
