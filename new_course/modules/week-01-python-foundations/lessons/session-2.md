# Week 1 · Session 2 — Collections, decisions, and reusable code

| Field | Value |
|---|---|
| **Module** | Week 1 — Python Foundations (From Scratch to Edge AI) |
| **Session** | 2 of 2 |
| **Duration** | 105 minutes (fits a 90–120 minute slot) |
| **Audience** | University students and hobbyists; completed Session 1 or equivalent |
| **Prerequisites** | Session 1: variables, types, numbers, casting, comparisons, logical operators, strings, f-strings |
| **Materials** | Slides `slides/session-2.md`; demo `demos/week01_demo_2_collections_control_flow.ipynb`; exercises 2 and 3; assignment brief |
| **Learning objectives addressed** | LO5, LO6, LO7, LO8 |

> **Week 1 takeaway:** Write code in small, checkable steps: name values clearly, check their types, compute carefully, and inspect every result.

## Session plan

| Time | Section | Content |
|---|---|---|
| 0:00–0:06 | 1. Welcome and roadmap | From one value to many readings; today's outcomes |
| 0:06–0:34 | 2. Lists and dictionaries | Indexing, slicing, list methods, mutability, built-ins, dictionary operations, Checkpoint 1 |
| 0:34–0:45 | 3. Conditions | `if` / `elif` / `else`, pressure classifier, boundary values, Checkpoint 2 |
| 0:45–0:55 | Break | — |
| 0:55–1:10 | 4. Loops | `for` over lists and dictionaries, `range()`, `while`, loop + condition + counter |
| 1:10–1:25:30 | 5. Functions | `def`, parameters, defaults, `return`, `print` versus `return`, guard clauses, Checkpoint 3 |
| 1:25:30–1:37 | 6. Mini-project | Sensor-reading summary: brief, walkthrough, output checks, boundary and sensitivity |
| 1:37–1:45 | 7. Review and preview | Misconceptions, summary, homework, assignment, Week 2 preview |

## 1. Welcome and roadmap

Session 1 handled one value at a time. Real sensor work produces a *series* of readings, and each reading needs a decision: is it low, normal, or high? Today you learn the five building blocks that turn a single reading into a small data pipeline:

1. **Lists** store many values in order under one name.
2. **Dictionaries** label values with keys such as `"pressure_kpa"` and `"operator"`.
3. **Conditions** choose a branch based on the data.
4. **Loops** repeat the same branch for every reading.
5. **Functions** package the logic so it can be named, tested, and reused.

The session ends with the sensor-reading summary mini-project, which combines every tool from both sessions. It is also the direct model for the Sensor-log utility assignment and for Week 2, where NumPy arrays, pandas DataFrames, and Matplotlib take the same ideas to larger datasets and charts.

By the end of this session you can:

- **LO5** — Store and update many readings in lists and dictionaries.
- **LO6** — Make decisions with `if` / `elif` / `else` and repeat work with `for` and `while`.
- **LO7** — Write functions with parameters, defaults, and return values, including a guard for empty input.
- **LO8** — Combine data structures, conditions, loops, and functions in a sensor-reading summary and connect the ideas to Week 2 data analysis.

## 2. Lists and dictionaries

### 2.1 Lists: ordered collections

A **list** stores several values in order. Instead of four variables for four temperatures, write one list:

```python
temperatures = [22.1, 22.4, 22.0, 23.2]
print(temperatures)        # [22.1, 22.4, 22.0, 23.2]
print(temperatures[0])     # 22.1
print(temperatures[-1])    # 23.2
print(len(temperatures))   # 4
```

Lists are **mutable** — you can add, remove, and replace items after creation — and order matters. Use a list when every item has the same role, such as one sensor's readings over time in arrival order.

Indexing and slicing follow the same rules as strings. Index `0` is the first item, `-1` is the last, and a slice includes its start and excludes its end:

```python
print(temperatures[:2])    # [22.1, 22.4]
print(temperatures[1:3])   # [22.4, 22.0]
print(temperatures[-2:])   # [22.0, 23.2]
```

An out-of-range single index such as `temperatures[4]` raises `IndexError`, because the valid indexes are 0 through 3. A slice that runs past the end stops at the end without error.

### 2.2 Changing a list

Lists provide methods that change the list in place:

| Method | Effect |
|---|---|
| `append(x)` | add one item `x` at the end |
| `extend(other)` | add each item from `other` at the end |
| `pop()` | remove and return the last item |
| `remove(x)` | remove the first item equal to `x` |
| `sort()` | sort the list in place; returns `None` |
| `copy()` | return a shallow copy of the list |

```python
readings = [22.1, 22.4, 22.0, 23.2]

readings.append(23.5)
print(readings)          # [22.1, 22.4, 22.0, 23.2, 23.5]

last = readings.pop()
print(last)              # 23.5
print(readings)          # [22.1, 22.4, 22.0, 23.2]

readings.remove(22.0)
print(readings)          # [22.1, 22.4, 23.2]

readings.sort()
print(readings)          # [22.1, 22.4, 23.2]

unsorted = [22.4, 22.1, 23.2, 22.0]
print(sorted(unsorted))  # [22.0, 22.1, 22.4, 23.2]
print(unsorted)          # [22.4, 22.1, 23.2, 22.0]
```

`sorted()` returns a new sorted list and leaves the original untouched; `sort()` sorts in place and returns `None`. A common bug is writing `readings = readings.sort()`, which stores `None` and loses the list.

### 2.3 Aliasing and copying

Assignment does not copy a list. If two names refer to the same list, a change through one name is visible through the other:

```python
original = [22.1, 22.4, 22.0]
alias = original
alias.append(23.2)
print(original)          # [22.1, 22.4, 22.0, 23.2]
print(alias)             # [22.1, 22.4, 22.0, 23.2]
```

This is called **aliasing**. Use `safe_copy = original.copy()` when you need an independent list. The distinction matters when one function must not modify data owned by another.

### 2.4 Built-in functions and summary statistics

`sum()`, `min()`, `max()`, and `len()` work on lists of numbers. The average is the sum divided by the count:

```python
readings = [22.1, 22.4, 22.0, 23.2]
total = sum(readings)
count = len(readings)
average = total / count

print(f"count   : {count}")                 # 4
print(f"sum     : {total}")                 # 89.7
print(f"minimum : {min(readings)}")         # 22.0
print(f"maximum : {max(readings)}")         # 23.2
print(f"average : {average}")               # 22.425
print(f"average (2 dp): {average:.2f}")     # 22.43
```

Check the arithmetic: 22.1 + 22.4 = 44.5; 44.5 + 22.0 = 66.5; 66.5 + 23.2 = 89.7; and 89.7 / 4 = 22.425. After appending 23.5, the sum is 113.2, the count is 5, the average is 22.64, and the maximum is 23.5. The formatted display `22.43` is a display choice; the stored average is `22.425`.

### 2.5 Dictionaries: labelled collections

A **dictionary** stores key-value pairs. Each key is unique and maps to one value:

```python
measurement = {
    "pressure_kpa": 98.5,
    "temperature_c": 24.0,
    "microwave_power_w": 450,
    "plasma_ignited": True,
}

print(measurement["pressure_kpa"])     # 98.5
print(measurement["plasma_ignited"])   # True
```

Use a dictionary when values have different roles or units. Remembering that index 2 is power in watts is fragile; `measurement["microwave_power_w"]` is self-explanatory. Keys must be unique; assigning to an existing key replaces its value. Dictionaries are mutable and preserve insertion order in Python 3.7 and later.

Common operations:

```python
measurement["temperature_c"] = 24.5       # update an existing key
measurement["operator"] = "Mina"          # add a new key

print(measurement.get("flow_rate", "not recorded"))   # not recorded
print("operator" in measurement)                      # True
print(list(measurement.keys()))
print(list(measurement.values()))
print(list(measurement.items()))
```

Reading a missing key with square brackets raises `KeyError`; `.get(key, default)` returns the default instead. `in` checks whether a key exists. `.items()` yields `(key, value)` pairs; the loop section below unpacks them directly.

A list of dictionaries is the course's first table: each dictionary is a row, and each key is a column. Week 2's pandas DataFrames formalize exactly this structure.

### Check your understanding 1

Predict the output of each snippet, then explain the difference:

```python
a = [10, 20, 30]
b = a
b.append(40)
print(a, len(a))
```

```python
nums = [10, 20, 30]
sorted_nums = sorted(nums)
print(sorted_nums)
print(nums.sort())
```

<details>
<summary>Show answer</summary>

The first snippet prints `[10, 20, 30, 40] 4`: `b = a` aliases the same list, so appending through `b` changes the list that `a` sees. Use `b = a.copy()` to get an independent list.

The second snippet prints `[10, 20, 30]` and then `None`: `sorted()` returns a new sorted list and leaves `nums` intact, while `nums.sort()` sorts in place and returns `None`. Never assign the result of `.sort()` to a variable you plan to use.

</details>

## 3. Conditions

### 3.1 `if`, `elif`, and `else`

Conditions choose which block runs. Indentation marks the body of each branch, and the first true branch wins:

```python
temperature_c = 31

if temperature_c >= 35:
    status = "High"
elif temperature_c >= 25:
    status = "Normal"
else:
    status = "Low"

print(f"{temperature_c} °C -> {status}")   # 31 °C -> Normal
```

For 31, the first test `31 >= 35` is false; the second test `31 >= 25` is true, so `status` becomes `"Normal"` and the `else` is skipped. Boundary values decide behaviour: 24.9 is Low, 25.0 is Normal, 34.9 is Normal, and 35.0 is High.

Order matters. If the `>= 25` test came first, a temperature of 35 would satisfy it and be labelled Normal. Always place the narrowest or highest threshold first, and test the boundary values explicitly.

### 3.2 Worked example: pressure classification

Classify a pressure reading with three bands:

- below `90` kPa is `LOW`;
- from `90` up to but not including `105` is `NORMAL`;
- `105` or above is `HIGH`.

```python
pressure = 101.2

if pressure < 90:
    status = "LOW"
elif pressure < 105:
    status = "NORMAL"
else:
    status = "HIGH"

print(f"{pressure:.1f} kPa -> {status}")   # 101.2 kPa -> NORMAL
```

| pressure | status | Reason |
|---:|---|---|
| `89.9` | `LOW` | `< 90` |
| `90.0` | `NORMAL` | not `< 90`; falls to `elif` and is `< 105` |
| `104.9` | `NORMAL` | `< 105` |
| `105.0` | `HIGH` | not `< 105`; falls to `else` |
| `107.0` | `HIGH` | not `< 105` |

The `elif` does not repeat `pressure >= 90`; the first branch already handled every value below 90. Avoiding redundant bounds keeps the branches consistent.

### Check your understanding 2

What status does the classifier return for `89.9`, `90.0`, `105.0`, and `107.0`? Why is `elif pressure < 105` sufficient without a lower bound?

<details>
<summary>Show answer</summary>

`89.9` → `LOW`; `90.0` → `NORMAL`; `105.0` → `HIGH`; `107.0` → `HIGH`.

The first branch `if pressure < 90` catches everything below 90. Any value that reaches the `elif` is therefore already `>= 90`, so the only remaining question is whether it is below 105. Testing only the upper bound avoids repeating a condition that could disagree with the first branch.

</details>

## 4. Loops

### 4.1 `for` loops

A `for` loop runs its indented block once for each item in a collection:

```python
voltages = [2.1, 2.3, 2.2, 2.5]

for voltage in voltages:
    print(f"reading: {voltage:.1f} V")
```

```text
reading: 2.1 V
reading: 2.3 V
reading: 2.2 V
reading: 2.5 V
```

The loop variable `voltage` takes each value in turn. The print line is indented, so it runs on every pass; a line after the loop would run once. Dictionaries can be looped over as pairs:

```python
measurement = {"pressure_kpa": 98.5, "operator": "Mina"}
for key, value in measurement.items():
    print(f"{key}: {value}")
```

```text
pressure_kpa: 98.5
operator: Mina
```

Each item from `.items()` is a two-element pair, unpacked into `key` and `value`.

### 4.2 `range()`

`range` produces integers on demand:

- `range(5)` → 0, 1, 2, 3, 4 (start 0, stop excluded);
- `range(1, 6)` → 1, 2, 3, 4, 5;
- `range(0, 10, 2)` → 0, 2, 4, 6, 8;
- `range(10, 0, -2)` → 10, 8, 6, 4, 2.

```python
for attempt in range(1, 6):
    print("Ignition attempt", attempt)

print(list(range(0, 10, 2)))   # [0, 2, 4, 6, 8]
```

The loop runs five times, for attempts 1 through 5. The stop value 6 is excluded, which matches the slice rule: start included, end excluded. Wrapping `range` in `list()` displays all its values; inside a loop, `range` does not build a full list in memory.

### 4.3 `while` loops

A `while` loop repeats as long as its condition is true:

```python
count = 1
while count <= 3:
    print("Measurement", count)
    count += 1

print("Loop ended at count =", count)
```

```text
Measurement 1
Measurement 2
Measurement 3
Loop ended at count = 4
```

The body must change something that affects the condition. Without `count += 1`, `count` stays 1, `count <= 3` stays true, and the cell runs until the kernel is interrupted. Use `for` when you are iterating over a collection or a known range; use `while` when a computed condition decides when to stop.

### 4.4 Worked example: loop + condition + counter

This pattern is the core of the session: classify every reading and count the high ones.

```python
pressures = [88.0, 94.5, 101.2, 107.0, 89.5]
high_count = 0

for pressure in pressures:
    if pressure < 90:
        status = "LOW"
    elif pressure < 105:
        status = "NORMAL"
    else:
        status = "HIGH"
        high_count += 1
    print(f"{pressure:.1f} kPa -> {status}")

print(f"HIGH readings: {high_count}")
```

```text
88.0 kPa -> LOW
94.5 kPa -> NORMAL
101.2 kPa -> NORMAL
107.0 kPa -> HIGH
89.5 kPa -> LOW
HIGH readings: 1
```

`high_count` starts at 0 and increases only in the `else` branch, when the reading is at least 105. Only 107.0 is HIGH, so the final count is 1. Notice how indentation encodes the logic: moving `high_count += 1` to the loop level would count every reading (5); placing it inside the `elif` would count NORMAL readings (2).

### Check your understanding 3

Trace this loop and state the final value of `total`:

```python
total = 0
for n in range(1, 5):
    total += n
print(total)
```

Then explain what `while count <= 3` would do if `count` started at 1 and the body did not change `count`.

<details>
<summary>Show answer</summary>

`range(1, 5)` yields 1, 2, 3, 4. The total is 0 + 1 + 2 + 3 + 4 = **10**.

Without a change to `count`, the condition `count <= 3` remains true forever, so the loop never ends (an infinite loop). Interrupt the kernel and check that the loop variable is updated inside the body.

</details>

## 5. Functions

### 5.1 Defining and calling functions

A **function** is a named block of code that can take inputs, perform work, and send a value back. Define it with `def`:

```python
def celsius_to_fahrenheit(celsius):
    fahrenheit = (celsius * 9 / 5) + 32
    return fahrenheit

room_temp_f = celsius_to_fahrenheit(25)
print(f"{room_temp_f:.1f} °F")     # 77.0 °F
```

Trace the call with 25 °C: 25 × 9 = 225; 225 / 5 = 45; 45 + 32 = 77.0. The function returns 77.0, and the caller stores it in `room_temp_f`. The parameter is `celsius` (the name in the definition); the argument is `25` (the value in the call). `return` ends the function and hands the value back.

### 5.2 Parameters and defaults

A function can take several parameters, and a parameter can have a default value used when the caller omits it:

```python
def calculate_power(voltage, current):
    return voltage * current


def greet(name="student"):
    return f"Hello, {name}!"


print(calculate_power(12, 0.5))   # 6.0
print(greet())                    # Hello, student!
print(greet("Alex"))              # Hello, Alex!
print(greet(name="Mina"))         # Hello, Mina!
```

Positional arguments match parameters in order: 12 → `voltage`, 0.5 → `current`, and 12 × 0.5 = 6.0. `greet()` uses the default `"student"`; passing `"Alex"` overrides it. Keyword arguments name the parameter explicitly, as in `greet(name="Mina")`. Parameters with defaults must follow parameters without defaults.

### 5.3 `print` versus `return`, and guard clauses

`print()` displays a value and returns `None`. `return` hands a value back to the caller. A function without a `return` statement also returns `None`:

```python
def average_printed(readings):
    print(sum(readings) / len(readings))


def average_returned(readings):
    return sum(readings) / len(readings)


result = average_printed([2.1, 2.3, 2.2, 2.5])
print(result)          # None

result = average_returned([2.1, 2.3, 2.2, 2.5])
print(result)          # 2.275
```

The returned value is what another function can compare, format, or store. A function that computes should return the result; the caller decides whether to print it.

Before dividing, guard against an empty list:

```python
def calculate_average(readings):
    if not readings:
        raise ValueError("readings must not be empty")
    return sum(readings) / len(readings)
```

An empty list has `sum` 0 and `len` 0, so dividing would raise `ZeroDivisionError`. The guard checks first: an empty list is falsy, so `if not readings` raises a `ValueError` with a clear message. The caller can catch it with `try` / `except`. This is a **guard clause**: handle the invalid case early, then keep the main path simple.

### Check your understanding 4

What does each function return for `x = 3`, and why?

```python
def show(x):
    print(x * 2)

def double(x):
    return x * 2

a = show(3)
b = double(3)
print("a =", a, "b =", b)
```

<details>
<summary>Show answer</summary>

`show(3)` prints `6` but returns `None`, because it has no `return` statement; `a` is `None`. `double(3)` prints nothing and returns `6`; `b` is `6`.

The final line prints `a = None b = 6`. Use `return` when the caller needs the value; use `print` only when displaying is the goal.

</details>

## 6. Mini-project: sensor-reading summary

### 6.1 Brief

Given the temperature readings `[27.5, 28.0, 29.2, 31.0, 30.3]`, write a program that stores them in a list, computes the average with a function, classifies the average as `"HIGH"` when it is 30 or above and `"OK"` otherwise, and prints a report with the count, minimum, maximum, average to two decimals, and status.

### 6.2 Solution

```python
temperature_readings = [27.5, 28.0, 29.2, 31.0, 30.3]


def calculate_average(readings):
    if not readings:
        raise ValueError("readings must not be empty")
    return sum(readings) / len(readings)


def classify_average(average_c):
    if average_c >= 30:
        return "HIGH"
    return "OK"


def format_summary(readings):
    avg = calculate_average(readings)
    status = classify_average(avg)
    lines = [
        "SENSOR TEMPERATURE SUMMARY",
        "--------------------------",
        f"Number of readings: {len(readings)}",
        f"Minimum: {min(readings):.1f} °C",
        f"Maximum: {max(readings):.1f} °C",
        f"Average: {avg:.2f} °C",
        f"Status: {status}",
    ]
    return "\n".join(lines)


print(format_summary(temperature_readings))
```

```text
SENSOR TEMPERATURE SUMMARY
--------------------------
Number of readings: 5
Minimum: 27.5 °C
Maximum: 31.0 °C
Average: 29.20 °C
Status: OK
```

`format_summary` computes the average once, passes it to `classify_average`, and joins the lines with newline characters. `classify_average` could also be written with a full `if` statement; the two-branch form is short and clear. The guard in `calculate_average` protects against an empty list even though the mini-project supplies five values.

### 6.3 Checking the result

Verify the average by hand:

```text
27.5 + 28.0 = 55.5
55.5 + 29.2 = 84.7
84.7 + 31.0 = 115.7
115.7 + 30.3 = 146.0
146.0 / 5 = 29.2
```

Because `29.2 >= 30` is `False`, the status is `OK`. Test the boundary with five readings of 30.0: the average is exactly 30.0, and `30.0 >= 30` is `True`, so the status becomes `HIGH`.

Test sensitivity by changing 27.5 to 34.0. The sum increases by 6.5 to 152.5, so the average becomes 152.5 / 5 = 30.5 and the status becomes `HIGH`. Each reading contributes one fifth of its change to the average for five readings.

### Check your understanding 5

If the six readings were `[27.5, 28.0, 29.2, 31.0, 30.3, 26.0]`, what would the count, sum, average, and status be? Use the same functions.

<details>
<summary>Show answer</summary>

The count is 6. The sum is 146.0 + 26.0 = 172.0. The average is 172.0 / 6 ≈ 28.6667, which formats as `28.67`. Since 28.6667 < 30, the status is `OK`. The output would report `Number of readings: 6`, `Average: 28.67 °C`, and `Status: OK`; the minimum stays 26.0 and the maximum 31.0.

</details>

## 7. Bridge to Week 2

The mini-project stores one sensor's readings in a list, and a dictionary can attach metadata such as sensor name and unit. A **list of dictionaries** extends this to a table:

```python
records = [
    {"label": "bench_temp_a", "value_c": 27.5},
    {"label": "bench_temp_b", "value_c": 28.0},
    {"label": "bench_temp_c", "value_c": 29.2},
    {"label": "bench_temp_d", "value_c": 31.0},
    {"label": "bench_temp_e", "value_c": 30.3},
]

values = []
for record in records:
    values.append(record["value_c"])

print("rows   :", len(records))                 # 5
print("columns:", list(records[0].keys()))      # ['label', 'value_c']
print("average:", f"{sum(values) / len(values):.2f} °C")   # 29.20 °C
```

Each dictionary is a row; each key is a column. Extracting a column with a loop is exactly the operation that NumPy arrays and pandas DataFrames do in one expression for thousands of rows. In Week 2 you will load a CSV file with pandas, convert text columns to numbers, compute `mean`, `min`, and `max`, filter rows by a condition, and plot the results with Matplotlib. The logic you wrote by hand today — clean labels, convert values, summarise, classify — is the logic behind those library calls.

## 8. Common misconceptions

| Myth | Reality |
|---|---|
| "`append` and `extend` are the same." | `append(x)` adds one item (even if `x` is a list); `extend([...])` adds each item of the argument. |
| "`list.sort()` returns the sorted list." | It sorts in place and returns `None`; use `sorted(list)` for a new list or check that you did not assign the return value. |
| "`elif` is just another `if`." | `elif` is evaluated only when earlier branches were false; order changes the result. Test the strictest threshold first. |
| "A `while` loop stops by itself." | The body must change the condition; otherwise the loop runs forever. |
| "`print()` and `return` are interchangeable." | `print()` displays a value and returns `None`; `return` hands a value to the caller. |
| "Changing a copy changes the original." | `b = a` aliases the same list; `a.copy()` creates an independent list. |

## 9. Summary, homework, and preview

You can now store many readings in lists and dictionaries, update them safely, classify values with conditions, repeat work with `for` and `while` loops, track counts with accumulators, and write functions with parameters, defaults, returns, and guard clauses. The sensor-reading summary combines these tools into a complete small program.

**Homework before Week 2**

1. Complete `exercises/exercise_2_lists_dicts_conditions.ipynb` (about 30 minutes) and `exercises/exercise_3_loops_functions_mini_project.ipynb` (about 40 minutes).
2. Complete the **Sensor-log utility** assignment (20 points, about 2 hours) in `assignment/assignment.md`, following the rubric in `assignment/rubric.md`. The assignment is due before Week 2 Session 1.
3. Read `references.md` items on lists, dictionaries, control flow, functions, and exceptions, and skim the pandas and NumPy entries as a preview.

**Preview — Week 2: Data Analysis**

Week 2 introduces NumPy arrays for numeric vectors and matrices, pandas DataFrames for loading, inspecting, cleaning, and filtering tabular data, and Matplotlib for visualisation. The list of dictionaries you built today becomes a DataFrame with named columns; the average function becomes a column method; and the status rule becomes a filter or a new column. Bring your questions about the assignment to the start of Week 2.
