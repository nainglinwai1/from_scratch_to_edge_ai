# Week 1 Instructor Guide — Python Foundations

**Course:** From Scratch to Edge AI
**Week:** 1 of 12
**Format:** 2 sessions × 105 minutes (planned for 90–120 min slots)
**Audience:** Complete beginners — university students and hobbyists with no prior programming assumed
**Hardware needed this week:** A laptop or lab computer with Python 3.12 and Jupyter.
No LicheeRV Nano, GPU, or internet access is required during the sessions.
**Primary demo files:** `demos/week01_demo_1_python_basics.ipynb`,
`demos/week01_demo_2_collections_control_flow.ipynb`
**Reference run:** demo outputs saved in the notebooks; summary table in §5.1

---

## 1. At a glance

| Item | Detail |
|---|---|
| Central task | Write small Python programs that store, compute, clean, and summarise sensor-style values |
| Session 1 | Values, types, numbers, casting, Booleans, strings |
| Session 2 | Lists, dictionaries, conditions, loops, functions, sensor-reading summary mini-project |
| Verified stack | Python 3.12.3, standard library only; notebooks executed with `ipykernel 7.4.0`, `nbclient 0.11.0` |
| Reference outputs | `2.4 V / 120 Ω = 0.02 A`, `P = 0.048 W`; temperature list sum `89.7`, average `22.425`; pressure statuses `LOW, NORMAL, NORMAL, HIGH, LOW`; mini-project average `29.20`, status `OK` |
| Key tools | JupyterLab / Jupyter Notebook / Colab; Python built-ins (`print`, `type`, `len`, `sum`, `min`, `max`, `int`, `float`, `str`, `range`, `sorted`) |
| Assessment evidence | Three exercises (~95 min), 30-point quiz, 20-point Sensor-log utility assignment |
| Bridge | Week 2: NumPy arrays, pandas DataFrames, Matplotlib |

### The one-sentence takeaway

> **Write code in small, checkable steps: name values clearly, check their types,
> compute carefully, and inspect every result.**

Repeat this sentence at the start and end of both sessions. Every checkpoint, demo,
and exercise should connect back to it: show the input, show the intermediate value,
show the formatted result.

---

## 2. Learning objectives and evidence

By the end of Week 1, students should be able to:

| # | Objective | Evidence in module | Instructor checks for |
|---|---|---|---|
| LO1 | Run Python code in notebook cells and scripts, use `print()` and comments, and read common errors. | Lesson 1 §2; Demo 1; Quiz A1; Exercise 1 | Distinguishes Markdown vs code cells; can restart and run all; reads the last line of an error; knows `#` comments |
| LO2 | Create variables, name them clearly, and inspect `int`, `float`, `str`, and `bool` values. | Lesson 1 §3; Demo 1; Quiz A3, B1, B2; Exercise 1 Task 1 | Uses `snake_case`; knows quotes change type; uses `type()` / `isinstance()`; explains `3.0` is float |
| LO3 | Use arithmetic, comparison, and logical operators, and convert values with `int()`, `float()`, and `str()`. | Lesson 1 §4–5; Demo 1; Quiz A2, A4, A7, B1, C1; Exercise 1 Tasks 2–4 | Correct precedence; `/` returns float; `int()` truncates; `and` / `or` / `not`; handles `ValueError` from units |
| LO4 | Index and slice strings, clean text with methods, and format output with f-strings. | Lesson 1 §6; Demo 1; Quiz A5, A6, B3, C1; Exercise 1 Tasks 5–7 | 0-based indexing; end-exclusive slicing; strip before replace; `.2f`; immutability |
| LO5 | Store and update many readings in lists and dictionaries. | Lesson 2 §2; Demo 2; Quiz A8, A9, B4, C2; Exercise 2 Tasks 1–4 | `append` vs `extend`; `sort()` returns `None`; aliasing vs `copy()`; dict access and `.get()` |
| LO6 | Make decisions with `if` / `elif` / `else` and repeat work with `for` and `while`. | Lesson 2 §3–4; Demo 2; Quiz A10, B5, C2; Exercise 2 Tasks 5–6; Exercise 3 Tasks 1–2 | First true branch wins; boundary `>=`; `range` stop exclusive; `while` updates its variable; accumulator indentation |
| LO7 | Write functions with parameters, defaults, and return values, including a guard for empty input. | Lesson 2 §5; Demo 2; Quiz B5, C2; Exercise 3 Tasks 3–5; Assignment | `return` vs `print`; default arguments; empty list raises `ValueError`; functions return rather than print results |
| LO8 | Combine data structures, conditions, loops, and functions in a sensor-reading summary and connect the ideas to Week 2 data analysis. | Lesson 2 §6–7; Demo 2 mini-project; Exercise 3 Task 5; Assignment; Quiz C2 | Works end to end; verifies by hand; explains list-of-dicts → table bridge; reflects on limitations |

A student who only runs the demo notebooks has not met the objectives. Ask them to
predict outputs before running, explain each line of the mini-project, and modify a
threshold or input without help.

---

## 3. Session 1 plan (105 minutes) — Values, numbers, Booleans, and text

| Time | Section | Content | Instructor action | Materials |
|---|---|---|---|---|
| 0:00–0:06 | 1. Welcome and roadmap | Why Python; 12-week path; takeaway; LO1–LO4 | State the takeaway twice; show where Week 1 sits | Slides 1–3 |
| 0:06–0:16:30 | 2. Running code and syntax | Notebook cells vs scripts; `print()`; comments; indentation; error types | Open Demo 1; run live; trigger one `IndentationError` and one `NameError`, then fix them | Slides 4–6; Demo 1 §1 |
| 0:16:30–0:32 | 3. Variables and data types | Assignment; naming; `int` / `float` / `str` / `bool`; `type()`, `isinstance()`; Checkpoint 1 | Ask students to predict types; run Demo 1; give 3 minutes for Checkpoint 1 | Slides 7–10; Demo 1 §2 |
| 0:32–0:45 | 4. Numbers and casting | Seven operators; precedence; `//` and `%`; Ohm's law; `int()` truncation; `ValueError`; `/` returns float | Cover the result column; derive 2.4/120 and 2.4×0.02; run the cast error; announce break | Slides 11–13; Demo 1 §§3–4 |
| 0:45–0:55 | Break | — | — | — |
| 0:55–1:16 | 5. Booleans and logic | Checkpoint 2; comparisons; `and` / `or` / `not`; truthiness; alarm example; Checkpoint 3 | Reveal Checkpoint 2 answers; evaluate the three alarm rows; 2–3 minutes for Checkpoint 3 | Slides 14–18; Demo 1 §5 |
| 1:16–1:37 | 6. Strings and f-strings | Indexing/slicing; methods; f-strings; clean a label; Checkpoint 4 | Walk the index diagram; show `repr()`; demo wrong order `replace`/`lower` then `strip`; 2 minutes for Checkpoint 4 | Slides 19–23; Demo 1 §§6–7 |
| 1:37–1:45 | 7. Review and homework | Misconceptions; summary; Exercise 1; Session 2 preview; exit ticket | Ask students to correct each myth; assign Exercise 1; collect exit ticket | Slides 24–25 |

### Session 1 teaching notes

- **Open the notebook on every screen.** The first ten minutes are about mechanics:
  cell types, Shift + Enter, execution order. If a student runs cells out of order and
  sees `NameError`, use it as the lesson: **Restart & Run All** is the reset.
- **Make errors safe.** Deliberately break the indentation and misspell a name.
  Read the last line of the error aloud. Students should leave Session 1 believing
  errors are specific feedback, not failure.
- **Do not reveal types before predictions.** Ask "what type is `3.0`?" and "what is
  `3 / 2`?" before running. The `/` always-float rule is the most common surprise.
- **`int()` versus `round()`.** Demonstrate `int(3.9)` → 3, `round(3.9)` → 4, and
  `int(-3.9)` → -3. Students who expect rounding will misread C1 in the quiz.
- **Units in text.** `float("2.4 V")` raises `ValueError`; show the message and fix it.
  This connects directly to `clean_label` and to the assignment.
- **String slicing.** Use the diagram on slide 19: start included, end excluded,
  negatives count from the end. Ask for `"SENSOR-042"[7:]` (→ `"042"`).
- **F-strings are display only.** Print the raw value and the formatted value side by
  side. Mention that `.0f` in the demo displays 12.3456 as 12; formatting does not
  change the stored float.
- **Checkpoint discipline.** Give the stated silent time; do not narrate over it. Then
  reveal answers and ask for a show of hands on the common slip. Checkpoint timings:
  Checkpoint 1 is 3 minutes at 0:28, Checkpoint 2 is 4 minutes at 0:55 (with 2–3
  minutes of prediction), Checkpoint 3 is 3 minutes at 1:12:30, Checkpoint 4 is 3
  minutes at 1:33.

---

## 4. Session 2 plan (105 minutes) — Collections, decisions, and reusable code

| Time | Section | Content | Instructor action | Materials |
|---|---|---|---|---|
| 0:00–0:06 | 1. Welcome and roadmap | From one value to many readings; LO5–LO8; agenda | Recap Session 1; state the takeaway; preview the mini-project and assignment | Slides 1–3 |
| 0:06–0:34 | 2. Lists and dictionaries | Lists, indexing/slicing, methods, aliasing, built-ins; dictionaries; Checkpoint 1 | Run Demo 2; show aliasing with `b = a`; give 4–5 minutes for Checkpoint 1 | Slides 4–10; Demo 2 §§1–2 |
| 0:34–0:45 | 3. Conditions | `if` / `elif` / `else`; pressure bands; boundary table; Checkpoint 2 | Swap branches live to show order matters; test 90.0 and 105.0; 2–3 minutes for Checkpoint 2 | Slides 11–13; Demo 2 §3 |
| 0:45–0:55 | Break | — | — | — |
| 0:55–1:10 | 4. Loops | `for` over lists/dicts; `range()`; `while`; loop + condition + counter | Point out indentation of the counter; explain the stop button for infinite loops; predict `high_count` | Slides 14–17; Demo 2 §§4–5 |
| 1:10–1:25:30 | 5. Functions | `def`, parameters, defaults, `return`; `print` vs `return`; guard; Checkpoint 3 | Trace 25 °C → 77.0 °F; show the printed-vs-returned `None`; 2–3 minutes for Checkpoint 3 | Slides 18–21; Demo 2 §6 |
| 1:25:30–1:37 | 6. Mini-project | Brief; 4 minutes of student work; function walkthrough; output, boundary, sensitivity checks | Hold back the solution for 4 minutes; then walk the functions; test all-30.0 and 27.5→34.0 | Slides 22–24; Demo 2 §7 |
| 1:37–1:45 | 7. Review and preview | Misconceptions; summary; Exercises 2–3; assignment briefing; exit ticket | Ask for corrections to each myth; walk the assignment deliverables; collect exit ticket | Slides 25–26 |

### Session 2 teaching notes

- **Aliasing is the main list trap.** Run `alias = original; alias.append(23.2)` and
  show both names change. Then `safe_copy = original.copy()` and show only the copy
  changes. Students who miss this will be confused in the exercises.
- **`sort()` returns `None`.** Show `result = readings.sort()` and `print(result)`.
  Contrast with `sorted(readings)`. This is quiz-adjacent reasoning and appears in
  Exercise 2 reflection 7a.
- **Dictionaries are about labels.** Ask why `measurement["microwave_power_w"]` beats
  remembering index 2. Show `KeyError` versus `.get(..., "not recorded")`.
- **Conditions: order and boundaries.** Put the `>= 25` branch before `>= 35` live and
  show 35.0 becoming Normal. For pressures, test 89.9, 90.0, 104.9, 105.0, and 107.0.
  Emphasise `>=` versus `>`; this matters again in the assignment and C2.
- **Loops: the accumulator is an indentation lesson.** Show what happens if
  `high_count += 1` moves to the loop level (count becomes 5) or into the `elif`
  (count becomes 2). Ask students to predict before running.
- **Functions: return, don't print.** The demo's `average_printed` prints 2.275 and
  stores `None`; `average_returned` stores 2.275. Ask which one `format_summary` needs.
- **Guards.** `if not readings: raise ValueError(...)` before dividing. Explain that
  an empty list is falsy and that a clear error is better than a zero or a
  `ZeroDivisionError`. The caller uses `try` / `except`.
- **Mini-project pacing.** The brief is at 1:25:30; give 4 minutes of quiet work before
  the walkthrough at 1:29. Students who finish early should test the 30.0 boundary or
  handle an empty list. The output check at 1:34 verifies 146.0/5 = 29.2 and tests
  27.5 → 34.0 (sum 152.5, average 30.5, status HIGH).
- **Assignment briefing.** Point to `assignment/assignment.md` and `rubric.md`. Stress:
  four named functions, no hard-coded results, `output.txt` produced by running the
  program, reflection 150–250 words with a Tools used disclosure. Due before Week 2
  Session 1.

---

## 5. Core content and worked examples

### 5.1 Canonical numbers

Use these values consistently in explanations, feedback, and reviews. They are the
executed demo/solution outputs.

| Quantity | Verified result |
|---|---|
| `a = 17`, `b = 5`: `+`, `-`, `*`, `/`, `//`, `%`, `a ** 2` | `22`, `12`, `85`, `3.4`, `3`, `2`, `289` |
| `2 + 3 * 4`; `(2 + 3) * 4` | `14`; `20` |
| `125 // 60`, `125 % 60` | `2`, `5` → `125 s = 2 min 5 s` |
| `2.4 V / 120 Ω`; `2.4 V × 0.02 A` | `0.02 A` (`0.020` at 3 dp); `0.048 W` |
| `int(3.9)`, `round(3.9)`, `int(-3.9)` | `3`, `4`, `-3` |
| `"PYTHON"[0]`, `[-1]`, `[1:4]`, `[:3]`, `[3:]`, `len` | `P`, `N`, `YTH`, `PYT`, `HON`, `6` |
| `len("  Plasma Sensor A  ")`; stripped length | `19`; `15` |
| `f"{12.3456:.2f}"`; `f"{1234.5:,.1f}"`; `f"[{'Mina':<6}]"` | `"12.35"`; `"1,234.5"`; `"[Mina  ]"` |
| `"  Microwave Power Forward  "` cleaned | `"microwave_power_forward"` |
| `[22.1, 22.4, 22.0, 23.2]`: count, sum, min, max, average | `4`, `89.7`, `22.0`, `23.2`, `22.425` (`22.43` at 2 dp) |
| Same list after `append(23.5)`: sum, average, max | `113.2`, `22.64`, `23.5` |
| `[2.1, 2.3, 2.2, 2.5]`: sum, average; after append 2.7 | `9.1`, `2.275`; `11.8`, `2.36` |
| `[88.0, 94.5, 101.2, 107.0, 89.5]` | LOW, NORMAL, NORMAL, HIGH, LOW; `1` HIGH |
| `celsius_to_fahrenheit(25)`; `calculate_power(12, 0.5)` | `77.0 °F`; `6.0` |
| `calculate_average([2.1, 2.3, 2.2, 2.5])` | `2.275` |
| Mini-project `[27.5, 28.0, 29.2, 31.0, 30.3]` | count `5`, min `27.5`, max `31.0`, sum `146.0`, average `29.20`, status `OK` |
| Mini-project with `27.5 → 34.0` | sum `152.5`, average `30.5`, status `HIGH` |
| Mini-project with all readings `30.0` | average `30.0`, status `HIGH` |
| Assignment log (8 values: 28.4, 29.1, 30.5, 31.2, 30.8, 29.7, 32.4, 31.6) | sum `243.7`, count `8`, min `28.4`, max `32.4`, average `30.4625` (`30.46`), status `HIGH` |

### 5.2 Arithmetic and casting — step-by-step

- **Floor division and remainder.** `17 // 5 = 3` because 3 × 5 = 15 ≤ 17; `17 % 5 =
  17 − 15 = 2`. For `125`: `125 // 60 = 2`, `125 % 60 = 5`.
- **Ohm's law.** `I = 2.4 / 120 = 0.02 A`; `P = 2.4 × 0.02 = 0.048 W`. With `.3f`,
  these display as `0.020` and `0.048`.
- **Truncation.** `int(3.9) = 3`; `int(-3.9) = -3` (toward zero). `round(3.9) = 4`.
- **Conversion of units in text.** `float("2.4 V")` raises `ValueError`; fix by
  removing the space and unit, for example `float("2.4 V".split()[0])` → 2.4.
- **String plus number.** `"4" + 4` raises `TypeError`; `int("4") + 4 = 8`;
  `"4" + str(4) = "44"`.

### 5.3 Strings — step-by-step

- `"PYTHON"[1:4]` covers indexes 1, 2, 3 → `YTH`; `len("PYTHON") = 6`.
- `"  Plasma Sensor A  "`: two leading + fifteen characters + two trailing = 19.
  `.strip()` gives `"Plasma Sensor A"` (15 characters). `.lower()` gives
  `"  plasma sensor a  "` (spaces remain). `.strip().replace("A", "B")` gives
  `"Plasma Sensor B"`.
- Clean the label: `raw_label.strip().lower().replace(" ", "_")` →
  `microwave_power_forward`. Wrong order (`raw_label.replace(" ", "_").lower().strip()`)
  would produce `__microwave_power_forward__`.
- f-string: `f"{12.3456:.2f}"` → `"12.35"`; `f"Reading: {98.456:.2f} kPa"` →
  `"Reading: 98.46 kPa"`; `f"[{'Mina':<6}]"` → `"[Mina  ]"`.

### 5.4 Lists and dictionaries — step-by-step

- `[22.1, 22.4, 22.0, 23.2]`: `len = 4`; `[1:3] = [22.4, 22.0]`; sum:
  22.1 + 22.4 = 44.5; + 22.0 = 66.5; + 23.2 = 89.7; average 89.7 / 4 = 22.425.
- After `append(23.5)`: sum 113.2; average 113.2 / 5 = 22.64; max 23.5.
- After `pop()`: returns 23.5, list size 4. `remove(22.0)` leaves
  `[22.1, 22.4, 23.2]`; `sort()` gives the same order here.
- Aliasing: `alias = original; alias.append(23.2)` makes both show
  `[22.1, 22.4, 22.0, 23.2]`. `safe_copy = original.copy()` isolates the copy.
- `measurement["temperature_c"] = 24.5`; `measurement["operator"] = "Mina"`;
  `get("flow_rate", "not recorded")` → `"not recorded"`; `"operator" in measurement` →
  `True`.

### 5.5 Conditions and loops — boundary trace

| pressure | first test `< 90` | second test `< 105` | result |
|---:|---|---|---|
| 89.9 | True | not evaluated | LOW |
| 90.0 | False | True | NORMAL |
| 104.9 | False | True | NORMAL |
| 105.0 | False | False | HIGH |
| 107.0 | False | False | HIGH |

- Temperature: 20.0 → Low; 24.9 → Low; 25.0 → Normal; 31.0 → Normal; 35.0 → High.
- Loop over pressures prints `88.0 kPa -> LOW`, `94.5 kPa -> NORMAL`,
  `101.2 kPa -> NORMAL`, `107.0 kPa -> HIGH`, `89.5 kPa -> LOW`, then
  `HIGH readings: 1`.
- `range(1, 6)` yields 1–5; `range(0, 10, 2)` yields 0, 2, 4, 6, 8;
  `range(10, 0, -2)` yields 10, 8, 6, 4, 2.
- While loop: prints Measurement 1, 2, 3; `count` ends at 4.

### 5.6 Functions and mini-project — verification

- `celsius_to_fahrenheit(25)`: 25 × 9 = 225; 225 / 5 = 45; 45 + 32 = 77.0.
- `calculate_power(12, 0.5) = 6.0`; `greet()` → `"Hello, student!"`;
  `greet("Alex")` → `"Hello, Alex!"`; `greet(name="Mina")` → `"Hello, Mina!"`.
- `average_printed` displays 2.275 and stores `None`; `average_returned` stores 2.275.
- Mini-project: sum 146.0; 146.0 / 5 = 29.2; `29.2 >= 30` is False → `OK`. Display
  average `29.20`.
- Boundary: five readings of 30.0 → average 30.0 → `HIGH`.
- Sensitivity: replace 27.5 with 34.0; sum 152.5; 152.5 / 5 = 30.5; `HIGH`.
- Closing the weekly loop: the assignment log sums to 243.7 over 8 readings;
  243.7 / 8 = 30.4625 → displays `30.46`; status `HIGH`.

### 5.7 Checkpoint answers

**Session 1 — Checkpoint 1 (slide 10).** (1) Example:
`my_name = "Alex"`, `study_week = 1`, `room_temperature_c = 23.5`,
`have_used_python_before = False`; print with `type(value).__name__` → `str`, `int`,
`float`, `bool`. (2) `3.0` → float; `"3"` → str; `True` → bool; `3 / 2` → float.
(3) `print(type(3 / 2))` displays `<class 'float'>`.

**Session 1 — Checkpoint 2 (slide 14).** In order: `3`, `1`, `3`, `4.8`, `77`, `3.0`.
Traps: `int(3.9)` truncates; `9 / 3` is `3.0`.

**Session 1 — Checkpoint 3 (slide 18).** In order: `False`, `True`, `False`, `False`,
`True`. The last is `(2 + 2 == 4) and (10 % 3 == 1)` → `True and True`.

**Session 1 — Checkpoint 4 (slide 23).** (1)
`raw.strip().lower().replace(" ", "_")` → `"gas_pressure"`. (2)
`print(f"Reading: {reading:.2f} kPa")` → `Reading: 98.46 kPa`. (3) `"SENSOR"` and
`"042"`.

**Session 2 — Checkpoint 1 (slide 10).** First 2.1; last 2.5; after appending 2.7:
`[2.1, 2.3, 2.2, 2.5, 2.7]`; sum 11.8, average 2.36 V; `sensor_info`:
`{'sensor': 'voltage_sensor_1', 'unit': 'V', 'readings': [2.1, 2.3, 2.2, 2.5, 2.7]}`.
Note the raw float `2.3600000000000003`; `.2f` displays `2.36`.

**Session 2 — Checkpoint 2 (slide 13).** 107.0 → HIGH; 94.5 → NORMAL; 88.0 → LOW;
105.0 → HIGH; 90.0 → NORMAL.

**Session 2 — Checkpoint 3 (slide 21).**

```python
def calculate_average(readings):
    if not readings:
        raise ValueError("readings must not be empty")
    return sum(readings) / len(readings)
```

Prints `2.275` for `[2.1, 2.3, 2.2, 2.5]` with three decimals; `[]` raises the
`ValueError`.

### 5.8 Misconception scripts

Use these prompts when the misconception table appears (Session 1 slide 24, Session 2
slide 25). Ask for a correction before revealing the reality.

- **"`=` and `==` are the same."** `=` stores; `==` compares. `if x = 5` is a
  `SyntaxError`.
- **"`int(3.9)` rounds to 4."** `int()` truncates toward zero → 3; `round(3.9)` → 4.
- **"`"4" + 4` adds to 8."** `TypeError`; cast one side.
- **"`4 / 2` is an integer."** `/` always returns a float → 2.0.
- **"Index 1 is the first character."** Indexing starts at 0; slice end excluded.
- **"`.strip()` changes the original string."** Strings are immutable; assign the result.
- **"`append` and `extend` are the same."** `append(x)` adds one item (even a list);
  `extend([...])` adds each item.
- **"`list.sort()` returns the sorted list."** It sorts in place and returns `None`;
  `sorted()` returns a new list.
- **"`elif` is just another `if`."** Only checked when earlier branches are false.
- **"A `while` loop stops by itself."** The body must change the condition.
- **"`print()` and `return` are interchangeable."** `print()` displays and returns
  `None`; `return` hands a value to the caller.
- **"Changing a copy changes the original."** `b = a` aliases; `a.copy()` is independent.

---

## 6. Demo and lab instructions

### Demo 1 — `demos/week01_demo_1_python_basics.ipynb` (Session 1)

- Run cells top to bottom; the notebook has 18 code cells and runs in under a second
  of compute on a laptop once the kernel is running (allow a few seconds for first
  kernel start-up). No packages, data, or network are needed.
- Pause points: after the first `print()` cell (execution order), after the type cell
  (predict `3.0`, `"3"`, `True`, `3 / 2`), after the casting cell (read the
  `ValueError` aloud), and after the f-string cell (compare display vs raw value).
- Expected highlights: `P`, `N`, `YTH`; `'Plasma Sensor A'`; `12.35`; `[Mina  ]`;
  `microwave_power_forward`.
- The last section is a "Check your understanding" with answers in `<details>`; do not
  open it until students have attempted the questions.

### Demo 2 — `demos/week01_demo_2_collections_control_flow.ipynb` (Session 2)

- Run cells top to bottom; 22 code cells, under a second of compute. No packages,
  data, or network are needed.
- Pause points: after the alias cell (predict both lists), after the statistics cell
  (verify 89.7 and 22.425), after the after-append cell (113.2, 22.64, 23.5), after
  the condition boundary loop, after the loop + condition example (predict
  `high_count`), and after the `print` vs `return` cell (`None` vs 2.275).
- The mini-project solution and a 27.5 → 34.0 sensitivity check are in §7. Hold the
  solution back until students have spent the 4 minutes on the brief; then run the
  functions, the output, and the sensitivity cells, and test all 30.0 live (30.00,
  HIGH).
- The final section bridges to Week 2 with a list of dictionaries; run it and ask
  which pandas types correspond to the rows and columns.

### Exercises

- Assign **Exercise 1** after Session 1 (about 25 min) and **Exercises 2–3** after
  Session 2 (about 30 and 40 min). Student notebooks have TODOs, zero outputs, and
  reflection prompts; solutions in `exercises/solutions/` are executed with visible
  outputs.
- Exercise 1 checks: four variable/type lines; `Current: 0.020 A` and `Power: 0.048 W`;
  seven arithmetic results; five Boolean results; `microwave_power_forward`; slices
  `P`, `N`, `YTH`, `PYT`, `HON`, `6`, `SENSOR`, `042`; `Mina recorded 12.35 V`;
  `[Mina  ]`.
- Exercise 2 checks: first/last/length/slice; list methods and `sorted()`; dict update
  and `.get()`; `sensor_info`; boundary `105.0` → `HIGH`; pressure loop with
  `HIGH readings: 1`.
- Exercise 3 checks: five ignition attempts; Measurement 1–3 with final count 4;
  `77.0 °F`, `6.0`, greetings; `2.275` and the caught `ValueError`; the mini-project
  output.
- Remind students to run notebooks top to bottom and save visible outputs before
  submitting.

### Assignment — Sensor-log utility

- Brief students at the end of Session 2 (slide 26) and point to `assignment.md` and
  `rubric.md`. Estimated time about 2 hours; individual; due before Week 2 Session 1.
- Four required functions: `clean_label`, `summarize`, `classify`, `format_report`;
  main block builds `clean_log` from `raw_log`; no hard-coded results.
- Expected output for the given eight records: count 8, min 28.4 °C, max 32.4 °C,
  average 30.46 °C, status `HIGH`; labels `bench_temp_a`–`bench_temp_h`; sum 243.7,
  average 30.4625.
- Edge cases: `summarize([])` raises `ValueError`; invalid value `"n/a"` raises
  `ValueError` at `float()`; `classify(30.0)` → `HIGH`, `classify(29.99)` → `OK`.
- Common grading issues: hard-coded output; `>` instead of `>=`; returning 0 for an
  empty list; missing Tools used disclosure; `output.txt` not produced by running the
  program. See `assignment/rubric.md` for level descriptors.

---

## 7. Troubleshooting

### Environment and notebooks

| Problem | Likely cause | Fix |
|---|---|---|
| `ModuleNotFoundError: No module named 'ipykernel'` or Jupyter will not start | Requirements not installed in the active environment | `python -m pip install -r requirements.txt`; verify with `python -m jupyter --version` |
| Notebook uses the wrong kernel | Jupyter selected a different environment | Select the kernel from the environment where you installed requirements; `jupyter kernelspec list` |
| `NameError: name 'x' is not defined` | Cell that created `x` was skipped or run out of order | **Kernel → Restart Kernel and Run All Cells**; check spelling; run cells top to bottom |
| `IndentationError: unexpected indent` | Mixed tabs/spaces or wrong indentation | Use four spaces; align each block under its header |
| `SyntaxError: invalid syntax` at `if x = 5:` | Assignment used where comparison is required | Use `==` (`if x == 5:`) |
| `TypeError: can only concatenate str (not "int") to str` | Mixing text and number with `+` | Convert one side: `int(...)` or `str(...)` |
| `ValueError: could not convert string to float: '2.4 V'` | Units or spaces in numeric text | Remove the unit/space before `float()` |
| `ValueError: invalid literal for int() with base 10: '28.4'` | `int()` on decimal text | Use `float()` for measurements |
| `ZeroDivisionError` | `sum(values) / len(values)` on an empty list | Guard: `if not values: raise ValueError(...)` |
| `IndexError: list index out of range` | Index equal to `len(list)` or a missing item | Valid indexes are `0` to `len - 1`; negative indexes count from the end |
| `KeyError` | Reading a missing dictionary key with `[]` | Check with `in` or use `.get(key, default)` |
| `AttributeError: 'NoneType' object has no attribute ...` | `x = readings.sort()` stored `None` | Use `sorted(readings)` or call `sort()` without assigning it |
| A `while` cell never finishes | Loop variable not updated | Interrupt the kernel (stop button); ensure the body changes the condition |
| Two variables changed unexpectedly | List aliasing (`b = a`) | Use `a.copy()` for an independent list |
| Average prints as `2.3600000000000003` | Binary floating-point representation | Format for display: `f"{average:.2f}"` |
| `°C` shows as `Â°C` or `?` | File or terminal encoding is not UTF-8 | Save files as UTF-8; in scripts use `"°C"` if needed |
| Notebook cannot find a file | Working directory is not the module root | Start Jupyter from `modules/week-01-python-foundations` or open the notebook by path |

### Slides and exports

| Problem | Likely cause | Fix |
|---|---|---|
| Marp shows the default theme, not `week08` | `theme.css` not registered | Use the CLI from `slides/` (reads `.marprc.yml`), or add `theme.css` to the VS Code Marp themes setting |
| Diagrams missing in exported HTML | Relative paths break under `export/` | Run `python3 embed_images.py export/session-1.html export/session-2.html` |
| Diagrams missing in PPTX | Local files blocked | Add `--allow-local-files` to the Marp command |
| HTML conversion waits for input | Marp running in a non-interactive shell | Add `--no-stdin` |
| Slide overflow after editing | Content too long for 1280×720 | Use `compact`, `dense`, or `code-sm` classes; trim lines; re-render and inspect |

---

## 8. Assessment summary

| Component | Points | Format | Evidence |
|---|---:|---|---|
| Exercises 1–3 | Formative | Three notebooks (~95 min total), TODOs and reflection prompts; solutions provided | Completion and spot checks; checkpoints in class |
| Quiz | 30 | 30 minutes, individual, closed-book; 10 MCQ (1), 5 short answer (2), 2 applied/code-trace (5 each) | `quiz/quiz.md`, `quiz/answer-key.md` |
| Assignment | 20 | Individual, about 2 hours; four functions, cleaned log, summary, report, reflection with Tools used | `assignment/assignment.md`, `assignment/rubric.md` |

**Quiz blueprint:** LO1 — A1; LO2 — A3, B1, B2; LO3 — A2, A4, A7, B1, C1; LO4 — A5, A6,
B3, C1; LO5 — A8, A9, B4, C2; LO6 — A10, B5, C2; LO7 — B5, C2; LO8 — C2 (assignment
primary). All code-trace outputs were verified on Python 3.12.3; the key includes
model answers, distractor explanations, and marking guidance.

**Assignment rubric:** four criteria × 5 points = 20 — (1) label cleaning and type
conversion, (2) statistics, classification, and edge cases, (3) functions and program
structure, (4) output, testing, reflection, and integrity. The rubric has four
performance levels per criterion and observable checks; grade the submitted artifacts
and rerun the program.

**Academic integrity:** assignments are individual; AI assistants may be used as
tutors with a required "Tools used" disclosure (`docs/assessment-plan.md` §5). Students
must be able to explain any line of submitted code.

---

## 9. Bridge to Week 2

Week 1 ends with a list of dictionaries: each dictionary is a row, each key is a
column. Week 2 formalizes this:

| Week 1 idea | Week 2 tool |
|---|---|
| List of readings | NumPy array / pandas Series or column |
| List of dictionaries | pandas DataFrame (rows and named columns) |
| `clean_label` chain | `df["label"].str.strip().str.lower().str.replace(" ", "_")` |
| `summarize` with `sum` / `len` / `min` / `max` | `df["value"].mean()`, `.min()`, `.max()` |
| `classify` with `if` / `elif` / `else` | Boolean mask / `numpy.where`; filtering rows |
| f-string report | Matplotlib titles, labels, and formatted annotations |
| "Load a CSV line and split it" | `pandas.read_csv` |

Before Week 2, students should be able to: clean a label, convert text to float,
compute count/min/max/average, classify a threshold, and explain why `return` matters.
Week 2 introduces NumPy, pandas, and Matplotlib in the same two-session rhythm; the
sensor-reading workflow from this week becomes the dataset for the Week 2 labs.

---

## 10. Sources

The module's verified reference list is `references.md` (14 sources, all checked on
2026-12-30): the Python 3.12 Tutorial chapters (interpreter, informal introduction,
control flow, data structures, errors), the Built-in Functions and Built-in Types
references, the format specification mini-language, PEP 8, PEP 257, the floating-point
tutorial, the Jupyter documentation, and the Python getting-started page. The lesson
explanations, examples, exercises, quiz items, assignment, and case study are original
course material; the sensor style and examples are adapted from the course's earlier
Week 1 notebook.
