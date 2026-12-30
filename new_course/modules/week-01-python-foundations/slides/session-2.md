---
marp: true
theme: week08
paginate: true
size: 16:9
footer: From Scratch to Edge AI · Week 1 · Session 2
---

<!-- _class: lead -->

# Collections, decisions, and reusable code

## Week 1 · Session 2 — Python Foundations

105 minutes · Laptop or lab computer · Jupyter notebook

> **Week 1 takeaway:** Write code in small, checkable steps: name values clearly, check their types, compute carefully, and inspect every result.

<!--
Speaker notes (0:00–0:01:30). Welcome back. Session 1 covered single values: variables, types, numbers, Booleans, and strings. Today we handle many readings at once with lists and dictionaries, make decisions with conditions, repeat work with loops, package logic in functions, and finish the sensor-reading summary mini-project. State the takeaway twice. No board is needed; everything runs on a laptop.
-->

---

## Where we are: from one value to many readings

| Session | Question | What you build |
|---|---|---|
| **1 · Session 1** | How do I store and show one value? | Variables, types, numbers, Booleans, strings |
| **1 · Session 2 (now)** | How do I handle many readings and decisions? | Lists, dicts, conditions, loops, functions, sensor summary |
| **2** | How do I analyze a larger dataset? | NumPy arrays, pandas DataFrames, Matplotlib charts |
| **3–6** | How do I learn from data? | Classical ML, neural networks, PyTorch, CNNs |

<p class="note">Today's mini-project is the bridge: a list of readings, a summary, and a status. Week 2 scales the same idea to tables and charts.</p>

<!--
Speaker notes (0:01:30–0:03:30). Point back to Session 1: one temperature in one variable works for one reading, but a lab produces many. Lists hold many values under one name; dictionaries attach labels; conditions choose a status; loops repeat the check; functions package the work so it can be reused. Tell students that the assignment, Sensor-log utility, applies exactly these tools to a messy log. Bridge to Week 2: pandas DataFrames are built for many rows and named columns; today's list of dictionaries is a small hand-built table.
-->

---

## Session 2 at a glance

**By the end of this session you can:**

- **LO5** — Store and update many readings in lists and dictionaries.
- **LO6** — Make decisions with `if` / `elif` / `else` and repeat work with `for` and `while`.
- **LO7** — Write functions with parameters, defaults, and return values, including a guard for empty input.
- **LO8** — Combine data structures, conditions, loops, and functions in a sensor-reading summary and connect the ideas to Week 2 data analysis.

**Agenda:** roadmap 6 → lists & dictionaries 28 → conditions 11 → **break at 0:45 (10)** → loops 15 → functions 15.5 → mini-project 11.5 → wrap-up 8 = 105 min

<!--
Speaker notes (0:03:30–0:06:00). Read the four outcomes. Point out the break at 0:45 and the checkpoints: Checkpoint 1 at 0:29 (lists and dicts), Checkpoint 2 at 0:41 (one condition), Checkpoint 3 at 1:21:30 (a function). The mini-project runs from 1:25:30 to 1:37. Tell students that today's code is the direct basis for the assignment due before Week 2.
-->

---

## Lists: one name, many values

- A **list** stores several values in order: `temperatures = [22.1, 22.4, 22.0, 23.2]`.
- Lists are **mutable**: you can add, remove, and replace items.
- Order matters, and the same value can appear more than once.
- Use a list when every item has the same role — one sensor's readings over time.

```python
temperatures = [22.1, 22.4, 22.0, 23.2]
print(temperatures)        # [22.1, 22.4, 22.0, 23.2]
print(temperatures[0])     # 22.1
print(temperatures[-1])    # 23.2
print(len(temperatures))   # 4
```

> A list is one name for an ordered sequence of values; index `0` is the first.

<!--
Speaker notes (0:06:00–0:10:00). Run the demo cell. Compare with Session 1: instead of four variables temperatures_1..4, one list holds all four. Ask why a list is better for 500 readings (loop over it, pass it to a function, compute sum/min/max). Point out square brackets and commas; strings need quotes, numbers do not. Mention that lists can hold strings, booleans, or even other lists, but this course mostly stores numbers and dictionaries.
-->

---

<!-- _class: figure-sm compact -->

## Indexing, slicing, and length

![List indexing diagram: four temperatures with positive indexes 0 to 3 above, negative indexes -4 to -1 below, and the slice 1:3 highlighting 22.4 and 22.0](assets/list-indexing.svg)

- `temperatures[0]` is the first item; `temperatures[-1]` is the last.
- `temperatures[1:3]` → `[22.4, 22.0]` (start included, end excluded).
- `len(temperatures)` → `4`.
- An out-of-range index raises `IndexError`.

<!--
Speaker notes (0:10:00–0:13:30). Same indexing rules as strings: zero-based, negative from the end, slice end excluded. Ask for temperatures[:2] ([22.1, 22.4]) and temperatures[-2:] ([22.0, 23.2]). Point out that slicing a list returns a new list, while the original is unchanged. Ask what temperatures[4] does: IndexError, because the valid indexes are 0 to 3. This is a common off-by-one bug; len() is the number of items, not the last index.
-->

---

## Changing lists: methods and mutability

- `append(x)` adds one item; `extend([...])` adds several items.
- `pop()` removes and returns the last item; `remove(x)` removes the first match.
- `sort()` sorts **in place** and returns `None`; `sorted(list)` returns a new list.

```python
readings = [22.1, 22.4, 22.0, 23.2]
readings.append(23.5)
print(readings)          # [22.1, 22.4, 22.0, 23.2, 23.5]
last = readings.pop()
print(last)              # 23.5
readings.remove(22.0)
readings.sort()
print(readings)          # [22.1, 22.4, 23.2]
```

> Two names can point to the same list: `b = a` aliases it. Use `a.copy()` for an independent list.

<!--
Speaker notes (0:13:30–0:17:30). Run the demo cell step by step. Ask what pop() returns (23.5) and what the list looks like afterward (four items again). Show that sort() returns None: result = readings.sort(); print(result) prints None. Use .copy() to avoid aliasing bugs: b = a; b.append(99) also changes a, whereas a.copy() does not. This mutability is why Session 2 exercises include an aliasing check. Mention that append([1, 2]) adds one list as a single item, while extend([1, 2]) adds each element.
-->

---

## Built-in functions for lists

- `sum(list)`, `min(list)`, `max(list)`, `len(list)` work without writing a loop.
- Average = `sum(readings) / len(readings)`.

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

> After appending `23.5`: sum `113.2`, average `22.64`, maximum `23.5`.

<!--
Speaker notes (0:17:30–0:21:00). Run the demo. Check the arithmetic with the class: 22.1 + 22.4 + 22.0 + 23.2 = 89.7; 89.7 / 4 = 22.425. Note that the formatted display is 22.43; Python stores the binary approximation of 22.425, so formatting can differ from a decimal hand-calculation at an exact halfway value. That is a display detail; the raw value is 22.425. After appending 23.5, sum is 113.2 and average is 22.64. Emphasise that sum/min/max are built in and tested; writing a loop is unnecessary for these summaries.
-->

---

<!-- _class: figure-sm compact -->

## Dictionaries: labelled values

![Dictionary diagram: measurement maps the keys pressure_kpa, temperature_c, microwave_power_w, and plasma_ignited to the values 98.5, 24.0, 450, and True](assets/dict-anatomy.svg)

- A **dictionary** stores **key → value** pairs; each key is unique.
- Access a value by key: `measurement["pressure_kpa"]` → `98.5`.
- Use a dictionary when each value has a meaningful label.
- Dictionaries are mutable and keep insertion order (Python 3.7+).

<!--
Speaker notes (0:21:00–0:25:00). Walk the diagram. Ask: which key gives 450? (microwave_power_w.) Why is a dict better than a list here? Because the values have different roles and units; remembering "index 2" is harder than "microwave_power_w". Keys are usually strings in this course but can be numbers; they must be unique. Values can be numbers, strings, booleans, or lists. Mention that insertion order is guaranteed in Python 3.7+, so printing a dict is deterministic, but do not depend on order for logic; use keys.
-->

---

## Working with dictionaries

| Operation | Code |
|---|---|
| read a value | `measurement["pressure_kpa"]` |
| update a value | `measurement["temperature_c"] = 24.5` |
| add an entry | `measurement["operator"] = "Mina"` |
| safe read | `measurement.get("flow_rate", "not recorded")` |
| keys and items | `list(measurement.keys())`, `list(measurement.items())` |

```python
measurement = {"pressure_kpa": 98.5, "temperature_c": 24.0}
measurement["temperature_c"] = 24.5
measurement["operator"] = "Mina"
print(measurement["pressure_kpa"])                    # 98.5
print(measurement.get("flow_rate", "not recorded"))   # not recorded
print("operator" in measurement)                      # True
```

> Reading a missing key with `[]` raises `KeyError`; `.get()` returns a default instead.

<!--
Speaker notes (0:25:00–0:29:00). Run the demo cell. Show that assigning to an existing key updates it, while assigning to a new key adds it. Contrast measurement["flow_rate"] (KeyError) with measurement.get("flow_rate", "not recorded"). The in operator checks key membership, not values. Show list(measurement.items()) returning pairs like ("pressure_kpa", 98.5); the next loop section will unpack those pairs. Warn against changing a dictionary while looping over it; we process a copy or a separate list in this course.
-->

---

## Checkpoint 1 — summarize voltage readings

**Work in a scratch cell (5 minutes).**

Given `voltages = [2.1, 2.3, 2.2, 2.5]`:

1. Print the first and last readings.
2. Append `2.7` and print the list.
3. Compute and print the average with two decimals.
4. Create `sensor_info = {"sensor": "voltage_sensor_1", "unit": "V", "readings": voltages}` and print it.

<!--
Speaker notes (0:29:00–0:34:00). Give 4 minutes of independent work, then 1 minute to compare. Answers: first 2.1, last 2.5; after append [2.1, 2.3, 2.2, 2.5, 2.7]; average 11.8 / 5 = 2.36 V; sensor_info prints {'sensor': 'voltage_sensor_1', 'unit': 'V', 'readings': [2.1, 2.3, 2.2, 2.5, 2.7]}. Common slips: dividing by 4 after appending (forgetting len), and printing the average without formatting so 2.3600000000000003 appears; either raw or 2 decimals is acceptable, but show the formatted version. Ask a student to explain why sensor_info["readings"] reflects the appended value.
-->

---

## Conditions: `if`, `elif`, `else`

- Conditions choose which block runs; indentation marks each body.
- The first true branch wins — order matters.
- Put the narrowest or highest threshold first.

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

> A condition is a Boolean expression; the comparison from Session 1 is the test.

<!--
Speaker notes (0:34:00–0:38:00). Run the demo. Test the boundaries: 24.9 -> Low, 25.0 -> Normal, 35.0 -> High. Ask what happens if the branches are swapped: if temperature_c >= 25 came first, 35.0 would be Normal, so the highest threshold must come first. Explain `else` is optional but useful as a default. Mention that `elif` is "else if" and can repeat. Conditions can combine comparisons with and/or/not, as in Session 1's alarm example.
-->

---

<!-- _class: dense -->

## Worked example: classify a pressure reading

**Rule:** `< 90` → `LOW` · `90` to below `105` → `NORMAL` · `>= 105` → `HIGH`.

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

| pressure | status | Why |
|---:|---|---|
| `89.9` | `LOW` | `< 90` |
| `90.0` | `NORMAL` | not `< 90`; `< 105` |
| `104.9` | `NORMAL` | `< 105` |
| `105.0` | `HIGH` | not `< 105` |

<!--
Speaker notes (0:38:00–0:41:00). Trace 101.2: 101.2 < 90 is False, 101.2 < 105 is True, so NORMAL. Walk the boundary table: 90.0 is not less than 90, so falls to elif and is NORMAL; 105.0 is not less than 105, so falls to else and is HIGH. Ask why there is no explicit lower bound in the elif: because the first branch already handled everything below 90. Point out that the second test can be written as pressure < 105 without repeating pressure >= 90, which is a common source of redundant bugs. Preview Checkpoint 2.
-->

---

## Checkpoint 2 — classify one reading

**Work in a scratch cell (4 minutes).**

Write `if` / `elif` / `else` for a pressure reading:

- below `90` kPa → `LOW`
- `90` up to, but not including, `105` → `NORMAL`
- `105` or above → `HIGH`

Set `pressure = 107.0`, print `f"{pressure:.1f} kPa -> {status}"`, then test `94.5` and `88.0` by changing the value and rerunning.

<!--
Speaker notes (0:41:00–0:45:00). Answers: 107.0 -> HIGH; 94.5 -> NORMAL; 88.0 -> LOW. Also check 105.0 -> HIGH and 90.0 -> NORMAL; these boundaries are where bugs hide. Give 2 minutes to write, 1 minute to run the three values, 1 minute to compare. Common slips: using <= 105 (then 105.0 becomes NORMAL), and using two separate if statements instead of elif (then a value can be assigned twice). Announce the break; we return at 0:55 with loops, which will apply this classifier to a whole list.
-->

---

## `for` loops: repeat for every item

- `for` runs the indented block once per item in a collection.
- The loop variable takes each value in turn.
- Loop over `measurement.items()` to get key and value together.

```python
voltages = [2.1, 2.3, 2.2, 2.5]
for voltage in voltages:
    print(f"reading: {voltage:.1f} V")

measurement = {"pressure_kpa": 98.5, "operator": "Mina"}
for key, value in measurement.items():
    print(f"{key}: {value}")
```

```text
reading: 2.1 V
reading: 2.3 V
reading: 2.2 V
reading: 2.5 V
pressure_kpa: 98.5
operator: Mina
```

<!--
Speaker notes (0:55:00–0:59:30). Run the demo cell. Point out indentation: both print lines are inside their loops because they are indented. The names voltage, key, and value are chosen by you; they are not special. Ask what happens if you dedent the print: it runs once after the loop, using the last value. The two-variable form key, value unpacks each item from measurement.items(). Emphasise that for loops do not need an index; the loop variable gives each item directly.
-->

---

## `range()` and counting loops

- `range(stop)` starts at 0 and stops before `stop`: `range(5)` → 0, 1, 2, 3, 4.
- `range(start, stop)` includes `start`, excludes `stop`.
- `range(start, stop, step)` skips by `step`.

```python
for attempt in range(1, 6):
    print("Ignition attempt", attempt)

print(list(range(0, 10, 2)))   # [0, 2, 4, 6, 8]
```

```text
Ignition attempt 1
Ignition attempt 2
Ignition attempt 3
Ignition attempt 4
Ignition attempt 5
[0, 2, 4, 6, 8]
```

> `range` produces numbers on demand; it is not a list until you wrap it in `list()`.

<!--
Speaker notes (0:59:30–1:03:00). Run the demo. Ask how many times range(1, 6) loops (5): numbers 1, 2, 3, 4, 5; the stop value 6 is excluded. Compare with Session 1's slice rule: start included, end excluded. Show range(0, 10, 2) for even numbers and ask for range(10, 0, -2) ([10, 8, 6, 4, 2]). Point out that wrapping in list() displays the values; inside a for loop, range is lazy and memory-light, which matters later for large datasets. Common slip: range(6) starts at 0, not 1.
-->

---

## `while` loops (and how to stop them)

- `while` repeats as long as its condition is true.
- Change the loop variable inside the body, or the loop never ends.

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

> Use `for` when you know the collection or count; use `while` when you stop on a condition. If a loop hangs, interrupt the kernel and check the update.

<!--
Speaker notes (1:03:00–1:06:30). Run the demo. Show what happens if count += 1 is removed: the condition stays true forever and the cell runs until you interrupt the kernel (the stop/square button in Jupyter). Do not actually run an infinite loop for long; explain it. Emphasise the loop invariant: count starts at 1, prints, increases; when count reaches 4, 4 <= 3 is false and the loop ends. Use for when iterating over a list or a known range; while when a condition governs the stop (for example, "keep reading until the value passes a limit").
-->

---

<!-- _class: compact code-sm -->

## Worked example: loop + condition over readings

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

<!--
Speaker notes (1:06:30–1:10:00). Walk the code: define the list and an accumulator high_count = 0; each iteration classifies one pressure and prints it; when the status is HIGH, the accumulator increases by 1. Verify the count: only 107.0 is HIGH, so 1. Ask why high_count += 1 is indented under else: it should run only when status is HIGH. If it were at the loop level, it would count every reading; if it were inside elif, it would count NORMAL readings. This indentation-follows-logic idea is central. Point out that the output matches Checkpoint 2's classifier applied to every reading.
-->

---

## Functions: reusable blocks of code

- `def name(parameters):` defines a function; `return` sends a value back.
- Define once, call many times; the call runs the body with the given arguments.
- Parameters receive values; arguments are the values you pass in.

```python
def celsius_to_fahrenheit(celsius):
    fahrenheit = (celsius * 9 / 5) + 32
    return fahrenheit

room_temp_f = celsius_to_fahrenheit(25)
print(f"{room_temp_f:.1f} °F")   # 77.0 °F
```

> A function is a named, tested step: give it a clear name and one job.

<!--
Speaker notes (1:10:00–1:14:00). Run the demo. Trace the call: 25 is passed as celsius, (25 * 9 / 5) + 32 = 45 + 32 = 77.0, return sends 77.0 back, and room_temp_f stores it. Distinguish parameter (the name in the definition) from argument (the value in the call). Point out the indentation: the body belongs to the function. Note that a function can have zero parameters (we will see greet() with a default); a function without return gives None, which the next slides cover.
-->

---

## Parameters, defaults, and return values

```python
def calculate_power(voltage, current):
    return voltage * current


def greet(name="student"):
    return f"Hello, {name}!"


print(calculate_power(12, 0.5))   # 6.0
print(greet())                    # Hello, student!
print(greet("Alex"))              # Hello, Alex!
```

- Positional arguments match parameters in order.
- A default value is used when the caller omits that argument.
- A function can return any value: a number, a string, a list, or a dictionary.

> Keep functions small and single-purpose: one job, a clear name, a return value.

<!--
Speaker notes (1:14:00–1:18:00). Run the demo. calculate_power(12, 0.5) returns 6.0. greet() uses the default "student"; greet("Alex") overrides it. Ask what greet(name="Mina") does (keyword argument; returns Hello, Mina!). Mention that parameters with defaults must come after parameters without defaults; Python raises SyntaxError otherwise. Returning a list or dictionary is how a function can hand back several related results, which Week 2's pandas functions also do.
-->

---

## `print` vs `return`, and guarding input

- `print()` shows a value and returns `None`; `return` hands a value back to the caller.
- Use `return` when another function or line needs the result.
- Guard early against empty input with a clear error.

```python
def calculate_average(readings):
    if not readings:
        raise ValueError("readings must not be empty")
    return sum(readings) / len(readings)

values = [2.1, 2.3, 2.2, 2.5]
print(calculate_average(values))          # 2.275
print(f"{calculate_average(values):.3f}") # 2.275
```

> A function that computes should return; a function that reports may print. Do not mix the two by accident.

<!--
Speaker notes (1:18:00–1:21:30). Show the earlier demo cell average_printed vs average_returned: average_printed prints 2.275 and stores None; average_returned prints nothing and stores 2.275. Ask which one another function could use. Explain the guard: an empty list has sum 0 and len 0, so dividing raises ZeroDivisionError; checking `if not readings` (an empty list is falsy) raises ValueError with a readable message. The caller can catch it with try/except, as in the exercises. Mention that `if not readings: return 0.0` would hide the problem; raising is clearer for a missing measurement.
-->

---

## Checkpoint 3 — write `calculate_average`

**Work in a scratch cell (4 minutes).**

- Write `calculate_average(readings)` that returns the average and does **not** print inside the function.
- Raise `ValueError("readings must not be empty")` for an empty list.
- Test with `[2.1, 2.3, 2.2, 2.5]` and print the result with three decimals.

<p class="note">Hint: use <code>sum()</code>, <code>len()</code>, and <code>if not readings:</code>.</p>

<!--
Speaker notes (1:21:30–1:25:30). Answer: def calculate_average(readings): if not readings: raise ValueError("readings must not be empty"); return sum(readings) / len(readings). The test prints 2.275. Give 2.5 minutes to write, then have a student share. Common slips: printing inside the function instead of returning; using len without a guard; writing `if readings == []` (works, but `if not readings` is idiomatic); returning 0 for an empty list (hides missing data). Ask how they would catch the error with try/except. Then preview the mini-project: this function is the first piece.
-->

---

## Mini-project brief: sensor-reading summary

Given `temperature_readings = [27.5, 28.0, 29.2, 31.0, 30.3]`:

1. Store the readings in a list.
2. Write `calculate_average(readings)` and use it.
3. Classify the average: `HIGH` if `average >= 30`, otherwise `OK`.
4. Print the count, minimum, maximum, average (two decimals), and status.

```text
SENSOR TEMPERATURE SUMMARY
--------------------------
Number of readings: 5
Minimum: 27.5 °C
Maximum: 31.0 °C
Average: 29.20 °C
Status: OK
```

**Try it for 4 minutes before the walkthrough.**

<!--
Speaker notes (1:25:30–1:29:00). Read the brief; point out that the required output is the specification, not the solution code. Ask students to plan the functions before coding: calculate_average, classify_average, and a function that builds the report. Give 4 minutes of quiet work; walk around and help with indentation, f-strings, and the average threshold. Remind them that 29.2 is below 30, so the status is OK; the boundary is >= 30. If they finish early, ask them to print the number of HIGH readings or handle an empty list.
-->

---

<!-- _class: compact code-sm -->

## Mini-project walkthrough: the functions

```python
def calculate_average(readings):
    if not readings:
        raise ValueError("readings must not be empty")
    return sum(readings) / len(readings)

def classify_average(average_c):
    return "HIGH" if average_c >= 30 else "OK"

def format_summary(readings):
    avg = calculate_average(readings)
    return "\n".join([
        "SENSOR TEMPERATURE SUMMARY",
        "--------------------------",
        f"Number of readings: {len(readings)}",
        f"Minimum: {min(readings):.1f} °C",
        f"Maximum: {max(readings):.1f} °C",
        f"Average: {avg:.2f} °C",
        f"Status: {classify_average(avg)}",
    ])
```

<p class="note"><code>classify_average</code> uses a one-line conditional expression, <code>A if condition else B</code>; the full <code>if</code>/<code>return</code> form is equivalent.</p>

<!--
Speaker notes (1:29:00–1:34:00). Walk each function. calculate_average is the guarded function from Checkpoint 3. classify_average returns HIGH when average_c >= 30 and OK otherwise; the conditional expression is compact, and the two-branch if/return form from the demo is equally correct. format_summary computes the average once, then builds lines with f-strings and joins them with newline characters; len/min/max are used for the remaining numbers. Note the alignment of the labels and the dashes matching the heading. Ask: why is calculate_average called only once inside format_summary? (To avoid computing it twice and to keep a single source of truth.)
-->

---

## Mini-project output and checks

```python
temperature_readings = [27.5, 28.0, 29.2, 31.0, 30.3]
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

- Check by hand: `27.5 + 28.0 + 29.2 + 31.0 + 30.3 = 146.0`; `146.0 / 5 = 29.2`.
- `29.2 >= 30` is `False`, so the status is `OK`.
- Boundary check: with an average of exactly `30.0`, the status becomes `HIGH` (`>=`).
- Change one reading from `27.5` to `34.0`: the sum becomes `152.5`, the average `30.5`, and the status `HIGH`.

<!--
Speaker notes (1:34:00–1:37:00). Run the demo cell and compare with the brief. Verify the arithmetic: sum 146.0, divide by 5 gives 29.2. Because 29.2 < 30, status OK. Test the boundary by setting temperature_readings = [30.0, 30.0, 30.0, 30.0, 30.0] (average 30.0 -> HIGH). Test the sensitivity: changing 27.5 to 34.0 raises the sum by 6.5 to 152.5, so the average becomes 30.5 and the status changes to HIGH (146.0 - 27.5 + 34.0 = 152.5; 152.5 / 5 = 30.5).
-->

---

<!-- _class: dense -->

## Common misconceptions

| Myth | Reality |
|---|---|
| "`append` and `extend` are the same." | `append(x)` adds one item (even a list); `extend([...])` adds each item. |
| "`list.sort()` returns the sorted list." | It sorts in place and returns `None`; use `sorted(list)` for a new list. |
| "`elif` is just another `if`." | `elif` is checked only when earlier branches are false; order changes the result. |
| "A `while` loop stops by itself." | You must change the condition inside the loop; otherwise it runs forever. |
| "`print()` and `return` are interchangeable." | `print()` displays and returns `None`; `return` hands a value to the caller. |
| "Changing a copy changes the original." | `b = a` aliases the same list; `a.copy()` creates an independent list. |

<!--
Speaker notes (1:37:00–1:41:00). Ask students to correct each myth before revealing the reality. Use the concrete cases: readings.sort() returns None; `b = a` makes both names point to one list; `if not readings: raise`; `while` needs count += 1. Reinforce that the first true branch wins, so put the strictest threshold first. Ask which myth they have already hit while doing the mini-project.
-->

---

<!-- _class: compact -->

## Summary, homework, and Week 2

- **Today:** lists and dictionaries; `if` / `elif` / `else`; `for` and `while`; functions with parameters, defaults, and returns; the sensor-reading summary.
- **Homework before Week 2 Session 1:**
  - `exercises/exercise_2_lists_dicts_conditions.ipynb` (~30 min).
  - `exercises/exercise_3_loops_functions_mini_project.ipynb` (~40 min).
  - Assignment **Sensor-log utility** (20 points, ~2 hours): `assignment/assignment.md`.
  - Read `references.md` items 3–7.
- **Next — Week 2:** NumPy arrays and pandas DataFrames for loading, cleaning, filtering, and visualizing sensor data; Matplotlib charts.
- **Exit ticket:** which Week 1 idea — list, dictionary, condition, loop, or function — was hardest, and why?

> **Week 1 takeaway:** Write code in small, checkable steps: name values clearly, check their types, compute carefully, and inspect every result.

<!--
Speaker notes (1:41:00–1:45:00). Recite the takeaway together. Assign Exercises 2 and 3 and the Sensor-log utility assignment (20 points, due before Week 2 Session 1); walk through the deliverables briefly and point to the rubric. Preview Week 2: NumPy arrays for numeric vectors, pandas DataFrames for tables with named columns, Matplotlib for line and bar charts; our list-of-dictionaries idea becomes a DataFrame. Collect the exit ticket: one sentence naming the hardest idea and why. End with the takeaway again.
-->
