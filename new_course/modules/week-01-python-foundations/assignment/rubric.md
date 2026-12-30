# Week 1 Assignment Rubric — Sensor-log utility

**Course:** From Scratch to Edge AI (12 weeks)
**Week:** 1 of 12
**Total:** 20 points
**Applies to:** `assignment/assignment.md`

This rubric matches the evaluation summary in the assignment brief (Section 7):
label cleaning and type conversion (5), statistics, classification, and edge cases (5),
functions and program structure (5), and output, testing, reflection, and integrity (5).

## How to use this rubric

- Grade each criterion independently from the submitted files. Run the program; do not
  grade from `output.txt` alone.
- Choose the performance level that best matches the observable evidence, then award
  the points shown for that level. When evidence sits between two levels, use the lower
  level unless it clearly meets the higher one.
- Fractional marks within a level are allowed (for example, 3.5 on a 5-point
  criterion) when the evidence is clearly between descriptors; report the criterion
  total and the overall total out of 20.
- The provided dataset has fixed expected results (Section 5 of the brief), so
  correctness is checkable. Do not award full credit for hard-coded output that the
  program does not compute.

## At a glance

| Criterion | Max | Exemplary | Proficient | Developing | Beginning |
|---|---:|---:|---:|---:|---:|
| 1. Label cleaning and type conversion | 5 | 5 | 4 | 2–3 | 0–1 |
| 2. Statistics, classification, and edge cases | 5 | 5 | 4 | 2–3 | 0–1 |
| 3. Functions and program structure | 5 | 5 | 4 | 2–3 | 0–1 |
| 4. Output, testing, reflection, and integrity | 5 | 5 | 4 | 2–3 | 0–1 |
| **Total** | **20** |  |  |  |  |

---

## 1. Label cleaning and type conversion — 5 points

| Level | Points | Descriptor |
|---|---:|---|
| **Exemplary** | 5 | `clean_label` uses `strip()`, `lower()`, and `replace(" ", "_")` in a working order. All eight labels normalize exactly to `bench_temp_a` through `bench_temp_h`. Every value is converted with `float()` and stored as `value_c`; `clean_log` is built by iterating over `raw_log` (the original is not mutated), with no hard-coded labels or values. |
| **Proficient** | 4 | All eight labels and values are correct, but there is one minor weakness: for example, `clean_log` is built by hand rather than from `raw_log`, the cleaned label is stored under a different key name while still usable, or `clean_label` is inlined in the loop instead of defined as a function. |
| **Developing** | 2–3 | Some labels are wrong (leading or trailing underscores, capitals, or spaces remain) or some values are still strings. `int()` may be used for values, silently dropping decimals. Cleaning may work for the sample but fails for one of the given edge labels such as `" bench temp f "`. |
| **Beginning** | 0–1 | Labels are not cleaned or values are not converted; `clean_log` is missing or unusable. |

**Observable checks:** run the program or import the module; call
`clean_label` on all eight raw labels; inspect `clean_log` and confirm eight
dictionaries with `str` labels and `float` values; check that `raw_log` is unchanged;
search the source for hard-coded `bench_temp_` strings or numeric literals used as
output.

---

## 2. Statistics, classification, and edge cases — 5 points

| Level | Points | Descriptor |
|---|---:|---|
| **Exemplary** | 5 | `summarize` returns the correct count (8), minimum (28.4), maximum (32.4), and unrounded average (30.4625) from the values list. `classify` uses `>= 30` and returns `HIGH` for 30.4625 and for exactly 30.0, and `OK` for 29.99. `summarize([])` raises `ValueError` with a clear message rather than dividing by zero or returning 0. The boundary and empty-list cases are tested and documented. |
| **Proficient** | 4 | Statistics and classification are correct, with one weakness: for example, the empty list returns `0.0` instead of raising `ValueError`, the average is rounded before classification (without changing this result), or the boundary test is missing from the reflection. The output is still correct for the given data. |
| **Developing** | 2–3 | Statistics are partly wrong: count or average is computed from the wrong list, the average is computed with `int()` division or hard-coded, or the minimum/maximum is wrong. Classification uses `>` instead of `>=` or is omitted. An empty list crashes with `ZeroDivisionError` and is not handled. |
| **Beginning** | 0–1 | Statistics or classification are missing, incorrect, or hard-coded; the program cannot produce a summary. |

**Observable checks:** call `summarize` with the eight values, with `[]`, and with
boundary lists such as `[30.0]`; call `classify(30.0)`, `classify(29.99)`, and
`classify(30.4625)`; compare the returned values with 8, 28.4, 32.4, and 30.4625.

---

## 3. Functions and program structure — 5 points

| Level | Points | Descriptor |
|---|---:|---|
| **Exemplary** | 5 | All four required functions are defined with the specified names and behavior: `clean_label`, `summarize`, `classify`, and `format_report`. Computational functions return values and do not print; `format_report` builds and returns the summary block; the `if __name__ == "__main__":` guard calls a short `main()`. The program uses a list of dictionaries, a loop, a condition, and f-strings appropriately, with readable names and no duplicated logic. |
| **Proficient** | 4 | All four functions exist and work, but one structural issue is present: for example, `format_report` prints instead of returning, some logic remains in the main block that belongs in a function, the `__main__` guard is missing, or docstrings/comments are thin. The program is still easy to follow. |
| **Developing** | 2–3 | One or more required functions are missing or incomplete, or `summarize` prints instead of returning. Logic is largely sequential or duplicated, and the program is difficult to reuse or test. |
| **Beginning** | 0–1 | Functions are missing or unusable; the code is monolithic, has no clear structure, or does not run. |

**Observable checks:** read the source; check the `def` lines and signatures; import
the module and call each function directly; confirm return values and that
`format_report` returns a string; check for `if __name__ == "__main__":`; look for
duplicated loops or repeated formatting code.

---

## 4. Output, testing, reflection, and integrity — 5 points

| Level | Points | Descriptor |
|---|---:|---|
| **Exemplary** | 5 | `output.txt` matches the required output exactly: `Cleaned log:` header, eight `label: value` lines, a blank line, the `SENSOR LOG SUMMARY` block, the separator, count 8, minimum 28.4 °C, maximum 32.4 °C, average 30.46 °C, and status `HIGH`. `output.txt` was produced by running the program. `reflection.md` is 150–250 words and covers approach, the tests performed (empty log, invalid value, boundary), one limitation, and a clear "Tools used" disclosure. The submission follows the academic integrity policy. |
| **Proficient** | 4 | Output is correct but has one minor formatting deviation (for example, missing blank line, one-decimal average, or no space before `°C`). `reflection.md` covers most sections but is slightly outside 150–250 words, one test is undocumented, or the Tools used disclosure is present but brief. |
| **Developing** | 2–3 | `output.txt` is missing or differs materially from Section 5 (wrong average or status, missing cleaned log). `reflection.md` is missing sections, has no testing discussion, or omits the Tools used disclosure. Few or no edge cases were tested. |
| **Beginning** | 0–1 | Output or reflection is missing, fabricated, or contradictory; no tests are documented; the Tools used disclosure is absent and integrity is not demonstrated. |

**Observable checks:** delete `output.txt`, rerun the program, and compare the
regenerated text with the submitted file; read `output.txt` line by line against
Section 5; count words in `reflection.md`; search for the "Tools used" heading; check
that the testing section names `summarize([])`, an invalid value such as `"n/a"`, and
the 30.0 boundary.

---

## Instructor grading notes

- **Run it first.** Re-run `sensor_log.py` before reading the reflection. If the
  program reproduces `output.txt`, Criterion 4's provenance requirement is met. If
  `output.txt` cannot be reproduced from the submitted code, treat it as fabricated
  output under Criterion 4 and investigate for integrity concerns.
- **The expected results are fixed.** For the provided `raw_log`, the correct values
  are: 8 readings, sum 243.7, average 30.4625 (displayed as 30.46), minimum 28.4,
  maximum 32.4, status `HIGH`. The labels are `bench_temp_a` through `bench_temp_h`.
  Do not accept a different average or status for this dataset.
- **Boundary cases.** `classify(30.0)` must be `"HIGH"`. If a student uses `> 30`, the
  provided dataset still returns `HIGH`, so test `classify(30.0)` directly to reveal
  the error. Award full Criterion 2 only when the boundary is correct.
- **Empty log.** The brief requires `ValueError`. Returning `0.0` or printing a
  message and continuing is a Proficient-level weakness at best (4 at most on
  Criterion 2), not an Exemplary solution. A `ZeroDivisionError` without a guard is
  Developing.
- **Rounding display.** 30.4625 formatted with `.2f` displays `30.46`. Small
  floating-point differences are acceptable only if the displayed output is `30.46`
  and the comparison uses the unrounded value. Do not require a specific literal
  beyond the two-decimal display.
- **Notebook submissions.** If `sensor_log.ipynb` is submitted, check that all cells
  were run top to bottom, the outputs are visible and match `output.txt`, and the same
  four functions are defined. A notebook with cleared outputs fails the provenance
  requirement of Criterion 4.
- **Hard-coded results.** If the program prints the required text without computing
  from `raw_log` (for example, literal labels and summary strings), score Criteria 1
  and 2 as Beginning/Developing even if `output.txt` looks correct, and note the
  integrity concern.
- **Reflection word count.** 150–250 words excluding headings and code. A deviation of
  about ±10% is acceptable when all sections are present; larger deviations should be
  reflected in Criterion 4.
- **Tools used disclosure.** Required by course policy (`docs/assessment-plan.md` §5).
  A missing disclosure caps Criterion 4 at Proficient (4) and should be noted even if
  the rest of the reflection is strong. Using an assistant as a tutor is allowed; the
  submitted code and prose must be the student's own.
- **Partial credit.** Award the level matching the majority of observable evidence.
  When between levels, use the lower unless the evidence clearly meets the higher.
  Record one or two short notes per criterion for feedback.
- **Connection to Week 2.** A strong submission is easy to translate to pandas: the
  records become a DataFrame, `clean_label` becomes string methods on a column,
  `summarize` becomes `mean` / `min` / `max`, and `classify` becomes a filtered column
  or `numpy.where`. If a student's functions are clean and testable, tell them they
  are ready for Week 2.
