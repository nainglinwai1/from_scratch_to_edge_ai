# Week 1 Exercises

Three short, formative notebooks that practise the Week 1 skills. Each notebook states
its goal, time estimate, what to submit, and a self-check. Student notebooks contain
task descriptions, `TODO` cells, and reflection prompts with **no outputs**; fully
executed solutions live in [`solutions/`](solutions/).

| # | Notebook | Focus | Time | What to submit |
|---|---|---|---|---|
| 1 | `exercise_1_variables_and_strings.ipynb` | Variables, types, arithmetic, casting, comparisons/logic, string indexing/methods, f-strings | ~25 min | Completed notebook with all TODO cells and reflection answers |
| 2 | `exercise_2_lists_dicts_conditions.ipynb` | Lists, list methods, dictionaries, conditions and boundaries, a loop over a list | ~30 min | Completed notebook with all TODO cells and reflection answers |
| 3 | `exercise_3_loops_functions_mini_project.ipynb` | `for` and `while`, functions with returns and guards, the sensor-reading summary mini-project | ~40 min | Completed notebook with the mini-project output and reflection answers |

Total: about 95 minutes of guided practice across the week.

Solutions (fully executed with visible outputs):

- `solutions/exercise_1_variables_and_strings_solution.ipynb`
- `solutions/exercise_2_lists_dicts_conditions_solution.ipynb`
- `solutions/exercise_3_loops_functions_mini_project_solution.ipynb`

Attempt each exercise before opening its solution. The solutions mirror the student
notebooks with TODOs filled in and the reflection prompts answered; they are intended
for instructors and for self-checking after an honest attempt.

## Suggested schedule

| When | Exercise | Where it fits |
|---|---|---|
| After Session 1 (homework) | Exercise 1 | Before Session 2; brings variables, casting, strings, and f-strings to fluency |
| After Session 2 (homework) | Exercise 2 | Practises lists, dictionaries, and conditions before the assignment |
| After Session 2 (homework) | Exercise 3 | Practises loops and functions; the mini-project matches the Session 2 walkthrough |

## Setup

```bash
cd modules/week-01-python-foundations
python -m pip install -r requirements.txt
jupyter lab exercises/exercise_1_variables_and_strings.ipynb
```

- All three exercises use only the Python standard library; no data downloads, GPU,
  or external packages are needed.
- Run the notebooks top to bottom in JupyterLab, Jupyter Notebook, or Google Colab.
- The notebooks are deterministic: no random numbers are used.
- The solution notebooks were executed top to bottom with Python 3.12.3 and saved with
  visible outputs and zero errors.

## Submission instructions

1. Work in your own copy of each student notebook; keep the task text and do not edit
   the prompts.
2. Complete every cell marked `TODO` and replace every `*Your answer:*` placeholder
   with your own words.
3. Run the notebook top to bottom and save it with the outputs visible. A submission
   with unexecuted or cleared cells cannot be checked.
4. Submit the executed `.ipynb` file(s) as instructed by your instructor, for example
   named `exercise_1_variables_and_strings_<yourname>.ipynb`. Do not submit the
   solution notebooks.
5. Individual work is expected; discussing concepts and troubleshooting with classmates
   is fine, but the code and written answers must be your own.

## Self-check

Use the checklist at the end of each notebook. The key checks are:

**Exercise 1 — Variables and strings**

- Task 1 prints four lines, one per variable, each showing the value and its type name.
- Task 2 converts `"2.4"` to a float, computes current and power, and prints both with
  three decimals and the units `A` and `W`. Check the arithmetic with a calculator:
  current is voltage divided by resistance, and power is voltage times current.
- Task 3 prints seven labelled arithmetic results from `a = 17` and `b = 5`, including
  `a ** 2`.
- Task 4 prints five Boolean results; before running, you should have predicted each one.
- Task 5 prints a lowercase label with no surrounding spaces and a sentence that
  contains it. Check that no leading or trailing underscore appears.
- Task 6 prints the requested characters and slices; `word[1:4]` has three characters,
  and `code[:6]` / `code[-3:]` split the sensor code as requested.
- Task 7 prints the formatted sentence with exactly two decimals, the raw value, and
  the aligned name inside brackets.
- All three reflection answers are complete sentences; the answer to 8a should mention
  `float()` for `"4.0"`, and 8c should distinguish string repetition from numeric
  multiplication.

**Exercise 2 — Lists, dictionaries, conditions**

- Task 1 prints the first and last values, the length, the slice, the extended list,
  and the average with two decimals and the unit `V`.
- Task 2 shows the list after append, pop, remove, and sort; the `sorted()` copy is
  ascending and the original `unsorted` list is unchanged.
- Task 3 prints both original values, the updated dictionary (temperature changed,
  operator added), its keys/values/items as lists, and the default for the missing key.
- Task 4 prints a dictionary with the keys `sensor`, `unit`, and `readings`; the
  readings list matches the one from Task 1.
- Task 5 classifies the four test pressures correctly, including `105.0`; the boundary
  is the point of the task, so check it explicitly.
- Task 6 prints one line per pressure, counts the `HIGH` readings, and prints the
  count after the loop. Confirm that only the `HIGH` branch increments the counter.
- All three reflection answers are complete sentences; 7a should name `sorted()`, 7b
  should mention `KeyError` versus the default, and 7c should explain that the first
  true branch wins.

**Exercise 3 — Loops, functions, mini-project**

- Task 1 prints five ignition attempts (1 through 5) and the even-number list from
  `range(0, 10, 2)`.
- Task 2 prints three measurements and the final count after the loop.
- Task 3 defines all three functions with `def` and `return`; the conversion is printed
  with one decimal and `°F`, the power is printed, and both greetings are printed.
- Task 4 defines `calculate_average` without printing inside it, raises
  `ValueError("readings must not be empty")` for an empty list, prints the average
  twice, and catches the `ValueError` for `[]`.
- Task 5 prints the complete summary: heading, separator line, count, minimum and
  maximum with one decimal and `°C`, average with two decimals and `°C`, and status.
  Verify the average by hand: add the five readings and divide by five.
- All four reflection answers are complete sentences; 6c should use the actual average
  to decide whether the status changes at a threshold of 29.0 °C.

## After the exercises

Start the **Sensor-log utility** assignment (`assignment/assignment.md`, 20 points,
about 2 hours), which combines everything from Exercises 1–3 on a larger, messier log.
