# Case Study: From a Messy Bench Log to a Trusted Daily Temperature Report

**Week 1 — Python Foundations** · **Illustrative composite**

> **Read this first.** This is an original, illustrative composite built from the
> public Python documentation and common lab practice. It is **not** a report of a
> specific organisation's deployment, and the numbers are scenario values, not
> measured results. The Python behavior and the arithmetic were verified on Python
> 3.12.3; sources are listed in Section 7.

## 1. Scenario and constraints

A university materials-testing lab runs six environmental chambers overnight. Each
morning a technician exports a short log of bench temperature readings, hand-typed
labels included, and the lab supervisor must decide whether the chambers stayed within
their operating window before the day's tests begin. The rule is simple: if the
average of the morning readings is 30 °C or higher, flag the bench as `HIGH` and delay
the run; otherwise mark it `OK`.

Today the process is manual: paste values into a spreadsheet, clean labels by hand,
compute an average, and copy the result into a shared note. It takes about 25 minutes,
and labels differing only by capitalisation or a stray space have slipped through
twice. The bench laptop has Python 3.12 and Jupyter but no internet. A student assistant
proposes a small standard-library script built from the Week 1 fundamentals.

## 2. The messy input

The morning export looks like this list of dictionaries. Each record has a label and a
value, but the label case and surrounding spaces are inconsistent, and every value is
text:

```python
raw_log = [
    {"label": "  Chamber A  ", "value": "28.4"},
    {"label": "chamber b", "value": "29.1"},
    {"label": " CHAMBER C ", "value": "30.5"},
    {"label": "Chamber D", "value": "31.2"},
    {"label": "Chamber E", "value": "30.8"},
    {"label": " chamber f ", "value": "29.7"},
]
```

The six values are 28.4, 29.1, 30.5, 31.2, 30.8, and 29.7. The sum is 179.7 and the
average is 179.7 / 6 = 29.95 °C. That is below 30, so the correct status is `OK` — but
only just. A single reading changing from 29.7 to 30.1 would raise the sum to 180.1
and the average to 30.0167 °C, which formats as 30.02 °C and crosses the threshold to
`HIGH`. The boundary is the whole point of the report, so the script must compare the
unrounded average with 30 and print a clearly labelled result.

## 3. The build

The assistant plans five small steps, each one testable on its own.

**Step 1 — clean the labels.** A label is cleaned by removing surrounding whitespace,
lowercasing, and replacing internal spaces with underscores. This turns `"  Chamber A  "`
into `"chamber_a"` and `"chamber b"` into `"chamber_b"`. Without this step,
`"Chamber A"` and `"chamber a"` would behave as two different keys in any later
summary, and the dashboard would show duplicate chambers.

```python
def clean_label(label):
    return label.strip().lower().replace(" ", "_")
```

**Step 2 — convert the values.** Numeric text is converted with `float()`. The
assistant first tried `int("28.4")` and met a `ValueError`: `int()` accepts only
whole-number text and truncates floats toward zero, so `int(28.4)` would give 28 and
lose the decimal part that matters for an average. `float()` is the right tool for
measurements.

**Step 3 — summarise and guard.** A `summarize` function returns the count, minimum,
maximum, and average as a dictionary. It raises a clear error for an empty log instead
of dividing by zero:

```python
def summarize(values):
    if not values:
        raise ValueError("no readings in the log")
    return {
        "count": len(values),
        "min": min(values),
        "max": max(values),
        "average": sum(values) / len(values),
    }
```

**Step 4 — classify the average.** The rule uses `>=`, not `>`: an average of exactly
30.0 must be `HIGH`. The function returns the label; it does not print it, so the
caller can reuse the result.

```python
def classify(average_c):
    if average_c >= 30:
        return "HIGH"
    return "OK"
```

**Step 5 — build the report.** A loop cleans each record and collects the numeric
values; f-strings format the summary returned by `summarize`:

```python
clean_records = []
for record in raw_log:
    clean_records.append({
        "label": clean_label(record["label"]),
        "value_c": float(record["value"]),
    })

values = []
for record in clean_records:
    values.append(record["value_c"])

summary = summarize(values)
status = classify(summary["average"])

print("SENSOR LOG SUMMARY")
print("------------------")
print(f"Readings: {summary['count']}")
print(f"Minimum: {summary['min']:.1f} °C")
print(f"Maximum: {summary['max']:.1f} °C")
print(f"Average: {summary['average']:.2f} °C")
print(f"Status: {status}")
```

The run produces:

```text
SENSOR LOG SUMMARY
------------------
Readings: 6
Minimum: 28.4 °C
Maximum: 31.2 °C
Average: 29.95 °C
Status: OK
```

## 4. Results and what changed

The script runs in under a second and reproduces the report every morning; the
arithmetic and label clean-up are now consistent. Two small incidents in the first
week showed why the early steps matter:

- A pasted value `"n/a"` raised `ValueError` at `float()`, pointing to the bad record
  instead of silently producing a wrong average.
- Two labels that differed only by a trailing space were merged after `strip()`,
  removing a duplicate chamber from the report.

The lab also tested the boundary deliberately: six readings of 30.0 give an average
of 30.0 and status `HIGH`. The raw log is kept with the report so any number can be
traced to its source.

## 5. Lessons learned

1. **Clean labels before using them as keys.** Case and whitespace differences create
   duplicate identifiers. `strip().lower().replace(" ", "_")` is a small pattern with
   a large effect.
2. **Convert text before arithmetic, and choose `float()` for measurements.** `int()`
   truncates; `float()` keeps the decimals an average needs.
3. **Boundaries are design decisions.** State the threshold, use `>=` or `>` on
   purpose, and test a value exactly on the boundary. Compare the unrounded value;
   round only when printing.
4. **Guard empty input.** A clear `ValueError` (for example, when the logger was
   offline and exported nothing) is easier to act on than a `ZeroDivisionError` or a
   silent zero.
5. **Functions that compute should return.** Returning the summary lets the caller
   format it, compare it, or test it; `print()` inside the function would make that
   impossible.
6. **Keep the raw data.** Storing the original log makes the summary auditable and
   lets you rerun after a rule change.

## 6. Discussion questions and instructor notes

**Q1. Why does the script clean labels before building the report?**  
*Suggested answer:* `"  Chamber A  "`, `"chamber a"`, and `"Chamber A"` would be three
different strings. Cleaning them to `chamber_a` makes them consistent keys, prevents
duplicates, and makes the report readable.

**Q2. What is the difference between `int("28.4")` and `int(28.4)`?**  
*Suggested answer:* `int("28.4")` raises `ValueError` because the text contains a
decimal point; `int(28.4)` returns 28 by truncating toward zero. Neither is appropriate
for a measurement average; use `float()`.

**Q3. The average is 29.95 °C and the status is `OK`. How close is the lab to a
`HIGH` flag, and how would you test the boundary?**  
*Suggested answer:* The threshold is 30, so the average is 0.05 °C below it. Changing
one reading from 29.7 to 30.1 raises the sum by 0.4 to 180.1 and the average to
30.0167 °C, which is `HIGH`. Test six readings of 30.0: the average is exactly 30.0,
and `>= 30` returns `HIGH`.

**Q4. Why should `summarize` return a dictionary instead of printing the numbers?**  
*Suggested answer:* The caller may want to format the numbers, compare the average
with a threshold, or test the function. `return` hands the values back; `print()` only
displays them and returns `None`.

**Q5. How would the Week 2 pandas workflow change this script?**  
*Suggested answer:* `pandas.read_csv` would load the log into a DataFrame;
`df["label"].str.strip().str.lower().str.replace(" ", "_")` would clean the labels in
one expression; `df["value"].astype(float)` would convert the column; `df["value"].mean()`,
`.min()`, and `.max()` would compute the summary; and a boolean mask or `numpy.where`
would classify the average. The steps are the same — clean, convert, summarise,
classify — but the library handles thousands of rows and plots the result.

## 7. Sources consulted

All links were opened and returned HTTP 200 on 2026-12-30; they support the Python
behavior described above, not the scenario numbers.

1. Python Software Foundation. *An Informal Introduction to Python* (Python 3.12 documentation). Numbers, strings, and lists. https://docs.python.org/3.12/tutorial/introduction.html. Accessed 2026-12-30.
2. Python Software Foundation. *More Control Flow Tools* (Python 3.12 documentation). `if` / `elif` / `else`, `for`, `range`, and function definitions. https://docs.python.org/3.12/tutorial/controlflow.html. Accessed 2026-12-30.
3. Python Software Foundation. *Data Structures* (Python 3.12 documentation). Lists, dictionaries, and their methods. https://docs.python.org/3.12/tutorial/datastructures.html. Accessed 2026-12-30.
4. Python Software Foundation. *Built-in Functions* (Python 3.12 documentation). `float`, `int`, `sum`, `min`, `max`, `len`, and `print`. https://docs.python.org/3.12/library/functions.html. Accessed 2026-12-30.
5. Python Software Foundation. *Errors and Exceptions* (Python 3.12 documentation). `ValueError`, tracebacks, and `try` / `except`. https://docs.python.org/3.12/tutorial/errors.html. Accessed 2026-12-30.
6. van Rossum, G., Warsaw, B., & Coghlan, A. *PEP 8 — Style Guide for Python Code*. Naming and layout conventions. https://peps.python.org/pep-0008/. Accessed 2026-12-30.
