# Week 1 Assignment — Sensor-log utility

**Course:** From Scratch to Edge AI (12 weeks)
**Week:** 1 of 12
**Points:** 20
**Work mode:** Individual
**Estimated time:** about 2 hours
**Due:** Before Week 2, Session 1
**Submission:** One zip containing `sensor_log.py` (or an executed `sensor_log.ipynb`), `output.txt`, and `reflection.md`

---

## 1. Purpose

The purpose of this assignment is to build a small, reusable Python utility that turns a messy bench log into a clean, classified summary report. You will practise the complete Week 1 toolbox: variables and types, string methods, lists and dictionaries, conditions, loops, functions, formatted output, and edge-case handling. The utility uses only the Python standard library and runs from a terminal or a notebook.

This is the same workflow as the Session 2 sensor-reading summary mini-project, applied to a larger, messier log. The habits you build here — cleaning labels, converting text to numbers, guarding empty input, testing boundaries, and separating computation from formatting — carry directly into Week 2's pandas data wrangling and into every later lab.

## 2. Scenario

A lab bench logger exports eight temperature readings every morning. Each record has a label typed by a technician and a value stored as text. The labels have inconsistent capitalisation and stray spaces; the values are strings; and the average may fall near the `30 °C` action threshold. Your job is to write `sensor_log.py` so that one command produces a clean listing and a summary report with a status.

The given log is:

```python
raw_log = [
    {"label": "  Bench Temp A  ", "value": "28.4"},
    {"label": "bench temp b", "value": "29.1"},
    {"label": " Bench Temp C ", "value": "30.5"},
    {"label": "BENCH TEMP D", "value": "31.2"},
    {"label": "Bench Temp E", "value": "30.8"},
    {"label": " bench temp f ", "value": "29.7"},
    {"label": "BENCH TEMP G", "value": "32.4"},
    {"label": "Bench Temp H ", "value": "31.6"},
]
```

Rules:

- Clean each label to lowercase, with no surrounding spaces and single underscores between words, for example `bench_temp_a`.
- Convert each value to a `float` and keep the original decimal precision.
- The summary reports the count, minimum, maximum, average to two decimals, and status.
- The status is `HIGH` when the average is `30` or above, otherwise `OK`. Compare the **unrounded** average.
- If the log is empty, the summarising function must raise a `ValueError` with a clear message rather than dividing by zero.
- The program must produce the exact output shown in Section 5.

## 3. Learning objectives assessed

| LO | How this assignment assesses it |
|---|---|
| **LO1** | Run the program from top to bottom and produce a clean, reproducible output file. |
| **LO2** | Use variables with clear names and convert text values to the correct numeric type. |
| **LO3** | Use arithmetic, comparisons, and logical operators to compute and classify the average. |
| **LO4** | Clean labels with chained string methods and format numbers with f-strings. |
| **LO5** | Store the raw and cleaned records in lists and dictionaries. |
| **LO6** | Use `if` / `elif` / `else` for classification and a loop to process the log. |
| **LO7** | Write `clean_label`, `summarize`, `classify`, and `format_report` with parameters and return values. |
| **LO8** | Integrate the Week 1 skills in a complete sensor-log utility and document its limits. |

## 4. What you will submit

Create a folder named `week01_<lastname>_<firstname>_sensor_log/` containing:

```text
week01_<lastname>_<firstname>_sensor_log/
├── sensor_log.py      # the program (or an executed sensor_log.ipynb)
├── output.txt         # the exact output of running the program
└── reflection.md      # 150–250 words: approach, tests, limitation, Tools used
```

Zip the folder as `week01_<lastname>_<firstname>_sensor_log.zip`. If you prefer a notebook, name it `sensor_log.ipynb`, run every cell top to bottom, and leave the outputs visible; the notebook must contain the same functions and produce the same output. Do not submit both versions.

### Required functions

Your program must define these four functions with these names and behaviors:

| Function | Required behavior |
|---|---|
| `clean_label(label)` | Return `label.strip().lower().replace(" ", "_")`. |
| `summarize(values)` | Return a dictionary with keys `"count"`, `"min"`, `"max"`, and `"average"` for a list of numbers. Raise `ValueError` if `values` is empty. Compare and return the unrounded average. |
| `classify(average_c)` | Return `"HIGH"` when `average_c >= 30`, otherwise `"OK"`. |
| `format_report(summary, status)` | Return a multi-line string with the summary heading, separator, count, minimum (one decimal, `°C`), maximum (one decimal, `°C`), average (two decimals, `°C`), and status. |

The program must build `clean_log` (a list of dictionaries with keys `"label"` and `"value_c"`) from `raw_log`, and must not hard-code the cleaned labels, values, statistics, or status.

## 5. Required output

Running `python sensor_log.py` must print exactly:

```text
Cleaned log:
bench_temp_a: 28.4
bench_temp_b: 29.1
bench_temp_c: 30.5
bench_temp_d: 31.2
bench_temp_e: 30.8
bench_temp_f: 29.7
bench_temp_g: 32.4
bench_temp_h: 31.6

SENSOR LOG SUMMARY
------------------
Readings: 8
Minimum: 28.4 °C
Maximum: 32.4 °C
Average: 30.46 °C
Status: HIGH
```

Note the blank line between the cleaned log and the summary. The average is `243.7 / 8 = 30.4625`, displayed as `30.46`; the status compares the unrounded `30.4625` with 30, which is `HIGH`.

## 6. Step-by-step task list

| Step | Task | Time |
|---|---|---:|
| 1 | Set up files and confirm the environment | 10 min |
| 2 | Implement `clean_label` and build `clean_log` | 20 min |
| 3 | Implement `summarize` with an empty-list guard | 20 min |
| 4 | Implement `classify` | 10 min |
| 5 | Implement `format_report` | 15 min |
| 6 | Write the main block and produce `output.txt` | 20 min |
| 7 | Test edge cases | 15 min |
| 8 | Write `reflection.md` and run the self-check | 15 min |

### Step 1 — Set up (10 min)

Create the folder and file. Confirm Python runs:

```bash
python --version            # expect Python 3.12.x
mkdir week01_<lastname>_<firstname>_sensor_log
cd week01_<lastname>_<firstname>_sensor_log
```

Paste `raw_log` from Section 2 into `sensor_log.py`. Run the file once to confirm there are no syntax errors.

### Step 2 — Clean labels and convert values (20 min)

Write `clean_label(label)` using `strip()`, `lower()`, and `replace(" ", "_")` in that order. Use a `for` loop to build `clean_log`: for each record in `raw_log`, create a new dictionary with `"label": clean_label(record["label"])` and `"value_c": float(record["value"])`. Do not modify `raw_log` in place, and do not type the cleaned labels by hand.

Check a few records before moving on: `"  Bench Temp A  "` should become `bench_temp_a`, and `" bench temp f "` should become `bench_temp_f`.

### Step 3 — Summarise with a guard (20 min)

Write `summarize(values)` so that it:

- raises `ValueError("readings must not be empty")` (or an equally clear message) when `values` is empty;
- otherwise returns `{"count": len(values), "min": min(values), "max": max(values), "average": sum(values) / len(values)}`.

Do not print inside `summarize`. Test it on the list of eight values: the count should be 8, the minimum 28.4, the maximum 32.4, and the average 30.4625.

### Step 4 — Classify (10 min)

Write `classify(average_c)`:

```python
def classify(average_c):
    if average_c >= 30:
        return "HIGH"
    return "OK"
```

Test the boundary: `classify(30.0)` must return `"HIGH"`; `classify(29.99)` must return `"OK"`.

### Step 5 — Format the report (15 min)

Write `format_report(summary, status)` that returns one string with the heading, separator, count, minimum, maximum, average, and status. Use one decimal for minimum and maximum and two decimals for the average, with the degree Celsius symbol `°C`. Return the string; do not print inside the function. Use `"\n".join([...])` or a similar approach.

### Step 6 — Main block and output file (20 min)

Extract the numeric values from `clean_log` into a list, call `summarize`, `classify`, and `format_report`, and print:

1. `Cleaned log:` followed by one `label: value` line per record;
2. a blank line;
3. the formatted report.

Guard the entry point:

```python
if __name__ == "__main__":
    main()
```

where `main()` performs the steps above. Run the program and save its output exactly:

```bash
python sensor_log.py > output.txt
```

Open `output.txt` and compare it line by line with Section 5.

### Step 7 — Test edge cases (15 min)

Run these checks (in a scratch cell or a temporary block, not in the final output):

1. `summarize([])` raises `ValueError` (catch it and print the message).
2. `clean_label("  Bench Temp A  ")` returns `bench_temp_a`; `clean_label("BENCH TEMP D")` returns `bench_temp_d`.
3. `classify(30.0)` returns `HIGH`; `classify(29.99)` returns `OK`.
4. Add a temporary record with value `"n/a"` and confirm `float()` raises `ValueError`; remove it before producing the final output.
5. Confirm the average is computed from all eight values: `243.7 / 8 = 30.4625`.

Record the results of these checks in the Testing section of `reflection.md`.

### Step 8 — Reflection and self-check (15 min)

Write `reflection.md` (150–250 words) with these sections:

1. **Approach** — how the four functions divide the work and why the main block is short.
2. **Testing** — which edge cases you tested and what each returned.
3. **Limitation** — one thing the utility does not yet handle (for example, non-numeric values, missing labels, multiple sensors in one log).
4. **Tools used** — the required disclosure (Section 8).

Then complete the self-check in Section 10.

## 7. Evaluation checklist

The assignment is worth 20 points, with four criteria of 5 points each. The full descriptors are in `assignment/rubric.md`; this table summarises what the grader checks.

| Criterion | Points | What the grader checks |
|---|---:|---|
| 1. Label cleaning and type conversion | 5 | All eight labels normalize correctly; values are floats; `clean_log` is built from `raw_log`; no hard-coded results. |
| 2. Statistics, classification, and edge cases | 5 | Correct count, min, max, unrounded average; `HIGH` at `>= 30`; empty log raises `ValueError`; boundary tested. |
| 3. Functions and program structure | 5 | All four functions present with the required behavior; computation returns values; `__main__` guard; readable code. |
| 4. Output, testing, reflection, and integrity | 5 | `output.txt` matches Section 5; tests documented; reflection 150–250 words with limitation and Tools used disclosure. |
| **Total** | **20** | |

## 8. Academic integrity and Tools used disclosure

- This is an **individual** assignment. You may discuss concepts, syntax, and troubleshooting with classmates, and you may consult the course lessons, notebooks, and the official Python documentation.
- Write your own `sensor_log.py` (or notebook), produce your own `output.txt` by running it, and write your own reflection. Do not copy another student's code, output, or prose, and do not share your files.
- Do not fabricate output by typing it by hand. The `output.txt` must be produced by running your program; if you use a notebook, leave the executed outputs in place and copy the exact text.
- Cite any external code snippet you reuse in a comment or in `reflection.md`. Course material (lessons, demos, exercises) may be adapted; say so if you copied a non-trivial part.
- **Tools used (required disclosure):** in a short "Tools used" section of `reflection.md`, disclose any AI assistants, code-generation tools, or external resources you used and how you used them (for example: "Used an AI assistant to explain `ValueError` handling; all code written and verified by me."). This disclosure is required by the course assessment policy (`docs/assessment-plan.md` §5). Assistants may be used as tutors, but the submitted code and prose must be your own, and you must be able to explain every line.
- Suspected violations are handled under the course academic integrity policy.

## 9. Submission instructions

1. Run the self-check in Section 10.
2. Confirm the folder contains `sensor_log.py` (or `sensor_log.ipynb`), `output.txt`, and `reflection.md`.
3. Create `week01_<lastname>_<firstname>_sensor_log.zip` containing the folder. Do not include `__pycache__`, `.ipynb_checkpoints`, virtual environments, or temporary files.
4. Verify the zip opens, `output.txt` matches Section 5, and `reflection.md` includes the Tools used section.
5. Submit before **Week 2, Session 1**. Late submissions follow the course policy.

## 10. Self-check before submitting

Tick every box. If you cannot tick a box, fix it before you submit.

- [ ] `clean_label("  Bench Temp A  ")` returns `bench_temp_a`, and `clean_label(" bench temp f ")` returns `bench_temp_f`.
- [ ] `clean_log` has 8 dictionaries, each with `"label"` (a cleaned string) and `"value_c"` (a `float`).
- [ ] `summarize([28.4, 29.1, 30.5, 31.2, 30.8, 29.7, 32.4, 31.6])` returns count 8, min 28.4, max 32.4, and average 30.4625 (unrounded).
- [ ] `summarize([])` raises `ValueError` with a clear message.
- [ ] `classify(30.0)` returns `"HIGH"`, `classify(29.99)` returns `"OK"`, and `classify(30.4625)` returns `"HIGH"`.
- [ ] `sensor_log.py` defines `clean_label`, `summarize`, `classify`, and `format_report`, and uses an `if __name__ == "__main__":` guard.
- [ ] No cleaned labels, values, statistics, or statuses are hard-coded in the output; everything is computed from `raw_log`.
- [ ] `output.txt` matches Section 5 exactly, including the blank line and the `°C` symbol.
- [ ] `output.txt` was produced by running the program, not typed by hand.
- [ ] `reflection.md` is 150–250 words, covers approach, testing, a limitation, and includes a "Tools used" section.
- [ ] The zip contains only the required files and opens cleanly.
- [ ] I can explain every line of my code and did not copy another student's work.
