---
marp: true
theme: week08
paginate: true
size: 16:9
footer: From Scratch to Edge AI · Week 1 · Session 1
---

<!-- _class: lead -->

# Python foundations: values, numbers, and text

## Week 1 · Session 1 — Python Foundations

105 minutes · Laptop or lab computer · Jupyter notebook

> **Week 1 takeaway:** Write code in small, checkable steps: name values clearly, check their types, compute carefully, and inspect every result.

<!--
Speaker notes (0:00–0:01:30). Welcome to Week 1 of From Scratch to Edge AI. No prior programming is assumed. State the takeaway twice and ask students to say what "checkable steps" might mean. Today covers running code, variables, types, numbers, casting, Booleans, and strings; Session 2 adds collections, conditions, loops, functions, and the sensor summary. No board is needed; everything runs on a laptop.
-->

---

## Where Week 1 sits: from first line to edge AI

| Week | Question | What you build |
|---|---|---|
| **1 · Session 1 (now)** | How does Python store and show a value? | Variables, numbers, strings, first programs |
| **1 · Session 2** | How do I handle many readings? | Lists, dicts, conditions, loops, functions |
| **2** | How do I analyze a dataset? | NumPy arrays, pandas DataFrames, Matplotlib |
| **4–6** | How do I learn from data? | Neural networks, PyTorch, CNNs |
| **9–12** | How does it run on the board? | TPU-MLIR `.cvimodel`, LicheeRV Nano, capstone |

<p class="note">Python is the working language of the whole course: the labs in Weeks 1–8 and the scripts and tools in Weeks 9–12 all use it.</p>

<!--
Speaker notes (0:01:30–0:03:30). Show the path: today and Session 2 build the Python foundations; Week 2 turns readings into tables and charts; Weeks 4–6 train models; Weeks 9–12 compile and run a model on the LicheeRV Nano. Emphasise that every later week assumes today's vocabulary. Do not go into detail on NPU or TPU-MLIR yet; just name the destination.
-->

---

## Session 1 at a glance

**By the end of this session you can:**

- **LO1** — Run Python code in notebook cells and scripts, use `print()` and comments, and read common errors.
- **LO2** — Create variables, name them clearly, and inspect `int`, `float`, `str`, and `bool` values.
- **LO3** — Use arithmetic, comparison, and logical operators, and convert values with `int()`, `float()`, and `str()`.
- **LO4** — Index and slice strings, clean text with methods, and format output with f-strings.

**Agenda:** roadmap 6 → code & syntax 10.5 → variables & types 15.5 → numbers & casting 13 → **break at 0:45 (10)** → Booleans 21 → strings & f-strings 21 → wrap-up 8 = 105 min

<!--
Speaker notes (0:03:30–0:06:00). Read the four outcomes in one sentence each. Point out the break at 0:45 and the four checkpoints: Checkpoint 1 at 0:28, Checkpoint 2 at 0:55, Checkpoint 3 at 1:12:30, Checkpoint 4 at 1:33. Tell students that checkpoints are low-stakes: predict, compare, ask questions. Session 2 will use all four outcomes to handle lists of readings.
-->

---

## Running Python: notebooks and cells

- A Jupyter notebook is a list of **cells**: **Markdown** cells hold notes; **code** cells hold Python.
- Click a cell and press **Shift + Enter** to run it; the output appears below.
- Cells run in the order you execute them. If results look odd, use **Restart & Run All**.
- A Python **script** is a text file (`.py`) run from top to bottom by the Python interpreter.

```python
print("Hello, Python!")
print("I am learning programming.")
print(2 + 3)
```

```text
Hello, Python!
I am learning programming.
5
```

> The notebook is a lab bench: change a value, rerun the cell, and watch the output.

<!--
Speaker notes (0:06:00–0:10:00). Have everyone open demos/week01_demo_1_python_basics.ipynb and run the first code cell. Point out the Markdown cell above it versus the code cell. Explain Shift + Enter, the In [ ] prompt, and why execution order matters: if you skip a cell that created a variable, later cells fail with NameError. Show Restart & Run All as the recovery habit. Mention that scripts do not have cells: the interpreter reads the file top to bottom.
-->

---

## Your first program: `print()`

- `print()` displays values in the cell output.
- Text (a **string**) goes in quotes; numbers do not.
- Separate several values with commas; `sep=` changes the separator.

```python
print("Hello, Python!")
print(2 + 3)
print("sensor", "bench_temp_a", 27.5)
print("sensor", "bench_temp_a", 27.5, sep=" | ")
```

```text
Hello, Python!
5
sensor bench_temp_a 27.5
sensor | bench_temp_a | 27.5
```

<p class="note"><code>print()</code> shows a value; it does not return a value you can store.</p>

<!--
Speaker notes (0:10:00–0:13:00). Ask a student to read the first code block aloud. Run it. Point out that 2 + 3 is computed before printing (5), while "Hello, Python!" is text. Show that commas add a space by default and sep=" | " changes it. Ask: what happens if you write print(2 + 3) with 2 and 3 as strings, "2" + "3"? That gives "23" — we will see why when we discuss types.
-->

---

## Comments, syntax, and error messages

- `#` starts a comment; Python ignores the rest of the line.
- Indentation (four spaces) marks a block. Python is case-sensitive: `Temp` is not `temp`.
- Read the **last line** of an error first: it names the problem and often the line.

| Error | Typical cause |
|---|---|
| `SyntaxError` | a quote, bracket, or colon is missing |
| `NameError` | a name is used before it is created |
| `IndentationError` | a block is not indented consistently |

```python
# This line is a comment
temperature_c = 25          # inline comment
if temperature_c > 20:
    print("Warm")           # four spaces inside the block
```

<!--
Speaker notes (0:13:00–0:16:30). Run the example. Show how removing the indentation produces IndentationError. Deliberately misspell a variable to show NameError, then fix it. Stress that errors are normal and specific: read the last line, find the line number, and check quotes, brackets, colons, and spelling. Do not let students fear red output; errors are feedback. Mention that comments explain why, not what the code obviously does.
-->

---

## Variables: names for values

- `=` assigns the value on the right to the name on the left.
- A variable is a label pointing to a value; a later assignment can change what it points to.
- Variables avoid repeated values and make code readable.

```python
student_name = "Alex"
age = 21
height_m = 1.72
is_enrolled = True

print(student_name, age, height_m, is_enrolled)

sample_count = 3
sample_count = sample_count + 1
print(sample_count)          # 4
```

> `sample_count = sample_count + 1` reads the old value, adds 1, then stores the new value.

<!--
Speaker notes (0:16:30–0:20:30). Model the assignment with a sticky note: the name is the label, the value is the note. Run the cell and change sample_count to 10 and back. Ask: what is the result of x = 5; x = x + 2; x? (7.) Clarify that = is not a question about equality; == will come later. Mention that `None` is a special value meaning "no value", but we will meet it properly with functions in Session 2.
-->

---

<!-- _class: dense -->

## Data types: `int`, `float`, `str`, `bool`

| Type | Example | What it stores |
|---|---|---|
| `int` | `21`, `-4`, `0` | whole numbers |
| `float` | `1.72`, `-0.5`, `3.0` | numbers with a decimal point |
| `str` | `"sensor A"`, `"42"` | text (quotes are not stored) |
| `bool` | `True`, `False` | truth values |

```python
temperature_c = 24.0
label = "bench_temp_a"
is_ready = True

print(type(temperature_c))            # <class 'float'>
print(type(label).__name__)           # str
print(isinstance(is_ready, bool))     # True
```

<p class="note">A list or dictionary stores many values — Session 2. Every value in Python has a type.</p>

<!--
Speaker notes (0:20:30–0:25:00). Ask for the type before revealing each: 24.0 is float, "bench_temp_a" is str, True is bool. Point out that "42" is text, not a number: quotes change the type. Show type(value) and type(value).__name__; isinstance asks a yes/no question and is useful in conditions. Mention that 3.0 is a float even though it has no fractional part, and that Python computes types at run time. Keep lists and dictionaries as a one-line preview for Session 2.
-->

---

## Naming variables and assigning several values

- Use `snake_case`: lowercase letters, digits, underscores; start with a letter or underscore.
- Names are case-sensitive; keywords (`if`, `for`, `class`) are reserved.
- Good: `pressure_kpa`, `sample_count`. Poor: `x1`, `Temp`.
- Put the unit in the name when units matter: `temperature_c`, `pressure_kpa`.

```python
width, height = 640, 480
print(f"Image size: {width} x {height}")

temperature_c = 24.0
pressure_kpa = 98.5
```

> Code is read more often than it is written; choose names for the next reader.

<!--
Speaker notes (0:25:00–0:28:00). Give pairs 30 seconds to rename `x1` and `d` into meaningful names for a temperature reading and a distance in metres; take suggestions (temperature_c, distance_m). Run the multiple-assignment example. Mention that `width, height = 640, 480` is tuple unpacking; for now read it as "assign both at once". Warn against shadowing built-ins such as `list` or `sum`, and against names that differ only by case.
-->

---

## Checkpoint 1 — variables and types

**Work on paper or in a scratch cell (3 minutes).**

1. Create `my_name` (`str`), `study_week` (`int`), `room_temperature_c` (`float`), and `have_used_python_before` (`bool`). Print each value and its type.
2. Predict the type of each value:
   - `3.0`
   - `"3"`
   - `True`
   - `3 / 2`
3. What does `print(type(3 / 2))` display?

<!--
Speaker notes (0:28:00–0:32:00). Give 3 minutes for independent work, then reveal. Answers: 1) for example my_name = "Alex", study_week = 1, room_temperature_c = 23.5, have_used_python_before = False; print(value, type(value).__name__). 2) float, str, bool, float. 3) <class 'float'>. Common slip: thinking 3 / 2 is int because 3 and 2 are ints; in Python 3, / always returns float. Ask one or two students to share; correct gently.
-->

---

<!-- _class: dense -->

## Numbers: arithmetic operators

| Operator | Meaning | Example | Result |
|---|---|---|---|
| `+` | addition | `17 + 5` | `22` |
| `-` | subtraction | `17 - 5` | `12` |
| `*` | multiplication | `17 * 5` | `85` |
| `/` | true division | `17 / 5` | `3.4` |
| `//` | floor division | `17 // 5` | `3` |
| `%` | remainder | `17 % 5` | `2` |
| `**` | power | `17 ** 2` | `289` |

<p class="note"><code>/</code> always returns a float, even when the division is exact: <code>9 / 3</code> is <code>3.0</code>. <code>//</code> and <code>%</code> work in whole-number steps.</p>

<!--
Speaker notes (0:32:00–0:36:00). Run demos/week01_demo_1 cell for the a = 17, b = 5 table. Ask students to predict 17 / 5, 17 // 5, 17 % 5, and 17 ** 2 before revealing. Explain that // rounds down to the nearest integer for positive numbers and % gives what is left; together they convert units. Note that 9 / 3 is 3.0 (float). Point out ** is not ^; ^ is bitwise XOR and not used in this course.
-->

---

## Order of operations and the modulo operator

- Precedence: parentheses → `**` → `* / // %` → `+ -`.
- `2 + 3 * 4` = `14`; `(2 + 3) * 4` = `20`.
- Convert seconds to minutes and seconds:

```python
total_seconds = 125
minutes = total_seconds // 60      # 2
seconds = total_seconds % 60       # 5
print(f"{total_seconds} s = {minutes} min {seconds} s")
```

```text
125 s = 2 min 5 s
```

- Sensor arithmetic: `2.4 V / 120 Ω = 0.02 A`; `2.4 V × 0.02 A = 0.048 W`.

> `//` answers "how many whole groups?" `%` answers "what is left over?"

<!--
Speaker notes (0:36:00–0:40:00). Work the precedence examples on the board, then let students predict 100 // 60 and 100 % 60 (1 and 40). Show 125 // 60 = 2 and 125 % 60 = 5. Connect to the Ohm's law example: 2.4 / 120 = 0.02 A and 2.4 * 0.02 = 0.048 W. Warn that multiplication and division share precedence and are evaluated left to right; parentheses remove doubt. Mention that `%` is useful for checking even/odd and wrapping values.
-->

---

## Type conversion (casting)

- Convert with `int()`, `float()`, `str()`, `bool()`.
- Text from a file, form, or CSV arrives as a `str`; convert before arithmetic.
- `int(3.9)` **truncates** toward zero; it does not round. `round(3.9)` returns `4`.

```python
voltage_text = "12.5"
voltage = float(voltage_text)       # 12.5
channel_count = int("4")            # 4

print(voltage, type(voltage).__name__)
print(str(channel_count) + " channels")
print(int(3.9), round(3.9), int(-3.9))   # 3 4 -3
```

```python
float("2.4 V")
# ValueError: could not convert string to float: '2.4 V'
```

> Remove units and spaces before converting text to a number.

<!--
Speaker notes (0:40:00–0:45:00). Run the demo cell. Emphasise that int(3.9) is 3, not 4, and int(-3.9) is -3 (toward zero). Show round(3.9) = 4 and mention that round() uses round-half-to-even for exact ties. Show float("2.4 V") raising ValueError; the text must contain only a numeric representation. Show str(4) + " channels" and warn that "4" + 4 raises TypeError. Then announce the break: we return at 0:55 and start with a predict-and-run checkpoint.
-->

---

## Checkpoint 2 — predict and run

**Predict each output first, then run it in a scratch cell (4 minutes).**

```python
print(10 // 3)
print(10 % 3)
print(int(3.9))
print(float("2.4") * 2)
print(str(7) + "7")
print(9 / 3)
```

<p class="note">One line per print; write all six predictions before running the cell.</p>

<!--
Speaker notes (0:55:00–1:00:00). Answers, in order: 3, 1, 3, 4.8, 77, 3.0. Give 2 minutes to predict, 1 minute to run and compare, 1 minute to discuss the two traps: float("2.4") * 2 is 4.8 (not 4.80, and not text), and 9 / 3 is 3.0 because / always returns a float. "7" + "7" concatenates to "77"; str(7) + "7" gives "77" too, but "7" + 7 would raise TypeError. Ask students which prediction surprised them.
-->

---

## Comparison operators

- Comparisons produce a Boolean: `True` or `False`.
- `=` assigns a value; `==` asks whether two values are equal.

| Operator | Meaning | Example | Result |
|---|---|---|---|
| `==` | equal to | `98.5 == 98.5` | `True` |
| `!=` | not equal to | `98.5 != 98.5` | `False` |
| `>` | greater than | `98.5 > 95` | `True` |
| `<` | less than | `24.0 < 30` | `True` |
| `>=` | greater than or equal to | `35.0 >= 35` | `True` |
| `<=` | less than or equal to | `24.0 <= 24.0` | `True` |

<p class="note">Use <code>==</code> for "is it equal?" and a single <code>=</code> only for assignment.</p>

<!--
Speaker notes (1:00:00–1:04:00). Run the comparison cell. Ask students to state the result of each expression before you reveal it. Stress = versus ==; a frequent beginner bug is writing if x = 5, which is a SyntaxError. Show that comparing floats can be surprising: 0.1 + 0.2 == 0.3 is False because of binary floating-point representation; for sensor thresholds, comparisons such as >= are usually fine, and formatting controls display. Mention that strings can be compared for equality too.
-->

---

## Logical operators: `and`, `or`, `not`

| Operator | True when | Example | Result |
|---|---|---|---|
| `and` | both sides are true | `98.5 > 95 and 24.0 < 30` | `True` |
| `or` | at least one side is true | `98.5 > 105 or 24.0 >= 35` | `False` |
| `not` | the expression is false | `not (24.0 > 30)` | `True` |

- Precedence: `not` → `and` → `or`. Use parentheses to make intent clear.
- Values such as `0`, `""` and `None` are falsy; non-empty values and nonzero numbers are truthy.

```python
pressure_kpa = 98.5
temperature_c = 24.0
print(pressure_kpa > 95 and temperature_c < 30)   # True
print(not (temperature_c > 30))                   # True
```

> Read `A and B` as "both"; `A or B` as "at least one"; `not A` as "the opposite".

<!--
Speaker notes (1:04:00–1:08:30). Run the demo cell. Explain short-circuit evaluation briefly: in A and B, if A is false, Python does not need to check B. Use the truth-table intuition rather than formal notation. Point out the falsy values 0, "", False, None and the truthy non-empty string "0" — a common bug when reading text flags. Ask students to translate "pressure is above 105 or temperature is at least 35" into code. Then set up the worked example.
-->

---

## Worked example: a sensor alarm condition

**Rule:** alarm when `pressure_kpa > 105` **or** `temperature_c >= 35`.

| pressure_kpa | temperature_c | Expression | Alarm? |
|---:|---:|---|---|
| 98.5 | 24.0 | `98.5 > 105 or 24.0 >= 35` | `False` |
| 107.0 | 24.0 | `107.0 > 105 or 24.0 >= 35` | `True` |
| 98.5 | 36.0 | `98.5 > 105 or 36.0 >= 35` | `True` |

```python
pressure_kpa = 107.0
temperature_c = 24.0
alarm = pressure_kpa > 105 or temperature_c >= 35
print(f"Alarm needed: {alarm}")     # Alarm needed: True
```

> The boundary is `>= 35`: 35.0 triggers the alarm; 34.9 does not.

<!--
Speaker notes (1:08:30–1:12:30). Evaluate the three cases with the class, one at a time. For the second row, 107.0 > 105 is True, so or is True without needing the second check. For the third, 98.5 > 105 is False but 36.0 >= 35 is True, so True. Ask: what if the rule used > 35 instead? Then 35.0 would not alarm. Boundary choices matter; we will see them again in Session 2's pressure classifier. Mention that and/or return one of their operands in Python rather than strictly True/False, but for comparisons they behave as expected; avoid relying on that quirk.
-->

---

## Checkpoint 3 — evaluate Boolean expressions

**Predict `True` or `False` for each, then check (3 minutes).**

```python
print(10 > 5 and 3 < 2)
print(10 > 5 or 3 < 2)
print(not (4 == 4))
print(7 != 7)
print((2 + 2 == 4) and (10 % 3 == 1))
```

<p class="note">Work top to bottom; write each answer before running the cell.</p>

<!--
Speaker notes (1:12:30–1:16:00). Answers, in order: False, True, False, False, True. Work through the fifth: 2 + 2 == 4 is True; 10 % 3 is 1, so 1 == 1 is True; True and True is True. Point out parentheses in the last line; without them, precedence would still work here, but parentheses help readers. If time allows, ask students to change one comparison so all five become True. Then transition to strings: we have been printing text all along; now we will manipulate it.
-->

---

<!-- _class: figure-sm compact -->

## Strings: indexing and slicing

![String indexing diagram: the word PYTHON with positive indexes 0 to 5 above, negative indexes -6 to -1 below, and the slice 1:4 highlighting Y, T, and H](assets/string-indexing.svg)

- A `str` stores text; `len(text)` counts characters.
- Indexes start at `0`; `-1` is the last character.
- `text[start:end]` includes `start` and excludes `end`.
- `word[1:4]` → `"YTH"`; `word[-1]` → `"N"`; `word[:3]` → `"PYT"`.

<!--
Speaker notes (1:16:00–1:21:00). Walk the diagram left to right. Run the demo cell: word[0] is P, word[-1] is N, word[1:4] is YTH. Emphasise the end-exclusive rule with the bracket: [1:4] covers indexes 1, 2, 3. Ask for word[:3] and word[3:] (PYT and HON) and len(word) (6). Warn that word[6] raises IndexError because valid indexes run 0 to 5. Mention that a slice returns a new string and the original is unchanged. Give a quick check: what is "SENSOR-042"[7:]? ("042".)
-->

---

## String methods: clean and split text

- Methods return a **new** string; strings are immutable.
- `.strip()` removes surrounding whitespace; `.lower()` / `.upper()` change case.
- `.replace(old, new)` substitutes text; `.split(sep)` returns a list.

```python
device_name = "  Plasma Sensor A  "

print(repr(device_name.strip()))          # 'Plasma Sensor A'
print(repr(device_name.lower()))          # '  plasma sensor a  '
print(len(device_name))                   # 19
print(device_name.strip().replace("A", "B"))

csv_line = "sensor-01,2.4,ok"
print(csv_line.split(","))                # ['sensor-01', '2.4', 'ok']
```

<!--
Speaker notes (1:21:00–1:25:00). Run the demo cell. Use repr() to make spaces visible; without it, stripped strings look the same. Ask why len("  Plasma Sensor A  ") is 19 and len(device_name.strip()) is 15 (19 minus two leading and two trailing spaces). Show chaining: strip returns a string, then replace acts on that result. Point out that device_name itself is unchanged unless you assign the result. Explain split returns a list of strings; that is the bridge to Session 2's lists. Mention that split(",") on a CSV-like line turns text into fields you can convert with float().
-->

---

<!-- _class: compact -->

## Formatted output with f-strings

- Put `f` before the quote and values in braces: `f"{value}"`.
- Format specifier after `:`: `.2f` (two decimals), `,` (thousands), `<6` (left-align, width 6).

```python
operator_name = "Mina"
reading = 12.3456

print(f"{operator_name} recorded {reading:.2f} V")
print(f"With thousands: {1234.5:,.1f}")
print(f"[{operator_name:<6}]")
print(f"Raw value: {reading}")
```

```text
Mina recorded 12.35 V
With thousands: 1,234.5
[Mina  ]
Raw value: 12.3456
```

> Formatting changes how a value is displayed; the stored value stays unchanged.

<!--
Speaker notes (1:25:00–1:29:00). Run the demo cell and compare each line to its code. Explain .2f: two digits after the decimal point, with rounding for display. (The demo also shows .0f, which displays 12.3456 as 12.) The comma adds thousands separators; <6 pads on the right to width 6, which is useful for aligned reports. Show that f"{reading}" still displays 12.3456: formatting is a display choice. Ask students to predict f"{9.876:.2f}" (9.88) and f"{'OK':<6}|" ("OK    |").
-->

---

## Worked example: clean and report a label

**Goal:** turn `"  Microwave Power Forward  "` into a clean identifier and a readable sentence.

```python
raw_label = "  Microwave Power Forward  "

clean_label = raw_label.strip().lower().replace(" ", "_")
print(clean_label)
print(f"The selected signal is '{clean_label}'.")
```

```text
microwave_power_forward
The selected signal is 'microwave_power_forward'.
```

- Chain methods left to right: strip → lower → replace.
- Strip **before** replacing spaces so no leading or trailing underscores appear.

> This is the same clean-up pattern used in the Week 1 assignment and for column names in Week 2.

<!--
Speaker notes (1:29:00–1:33:00). Run the demo cell. Ask what happens if you replace spaces first, lowercase, and then strip: "  Microwave Power Forward  " becomes "__microwave_power_forward__", so strip() would remove nothing; order matters. Trace the chain: strip gives "Microwave Power Forward", lower gives "microwave power forward", replace gives "microwave_power_forward". Explain why clean identifiers matter: they become dictionary keys, column names, and file names later. Point out that the original raw_label is untouched because each method returns a new string.
-->

---

## Checkpoint 4 — clean and format

**Work in a scratch cell (3 minutes).**

Given `raw = "  Gas Pressure  "` and `reading = 98.456`:

1. Use one chained expression to produce `"gas_pressure"`.
2. Print an f-string: `Reading: 98.46 kPa` (two decimals).
3. For `code = "SENSOR-042"`, print the first six characters and the last three.

<p class="note">Check the number of spaces and the case before you move on.</p>

<!--
Speaker notes (1:33:00–1:37:00). Answers: 1) raw.strip().lower().replace(" ", "_") gives gas_pressure. 2) print(f"Reading: {reading:.2f} kPa") gives "Reading: 98.46 kPa". 3) code[:6] gives "SENSOR"; code[-3:] gives "042". Give 2 minutes of independent work, then reveal. Common slips: forgetting to strip before replace, using round() inside an f-string instead of .2f, and using code[-6:] by mistake. Ask a student to read their line aloud.
-->

---

<!-- _class: dense -->

## Common misconceptions

| Myth | Reality |
|---|---|
| "`=` and `==` do the same thing." | `=` stores a value; `==` compares two values and returns a Boolean. |
| "`int(3.9)` rounds to 4." | It truncates toward zero and returns `3`; use `round(3.9)` → `4`. |
| "`"4" + 4` adds to 8." | `TypeError`: use `int("4") + 4` → `8`, or `"4" + str(4)` → `"44"`. |
| "`4 / 2` is an integer." | `/` always returns a float: `4 / 2` → `2.0`. |
| "Index 1 is the first character." | Indexing starts at `0`; the slice end is excluded. |
| "`.strip()` changes the original string." | Strings are immutable; methods return a new string. |

<!--
Speaker notes (1:37:00–1:41:00). Read each myth and ask students to correct it before showing the reality. Use the actual examples: int(3.9) = 3, 4 / 2 = 2.0, "4" + str(4) = "44". Reinforce that Python's error messages name the problem, and that assigning the result (clean = raw.strip()) is what changes what a name points to. If time permits, ask which misconception they expect to make most often; acknowledge that everyone makes these.
-->

---

## Summary, homework, and Session 2

- **Today:** notebooks and `print()`; variables and types; arithmetic, comparison, and logical operators; casting; string slicing, methods, and f-strings.
- **Homework before Session 2:**
  - `exercises/exercise_1_variables_and_strings.ipynb` (~25 min).
  - Read `references.md` items 1–5 (Python Tutorial: introduction, control flow, data structures).
  - Install or verify Python 3.12 and Jupyter (`requirements.txt`).
- **Next — Session 2:** lists, dictionaries, `if` / `elif` / `else`, `for` and `while`, functions, and the sensor-reading summary mini-project.
- **Exit ticket:** write one line that prints your name and `Week 1` with an f-string.

> **Week 1 takeaway:** Write code in small, checkable steps: name values clearly, check their types, compute carefully, and inspect every result.

<!--
Speaker notes (1:41:00–1:45:00). Recite the takeaway sentence together. Assign Exercise 1 (about 25 minutes) and ask students to submit completed notebooks with reflection answers. Ask them to verify their environment with python --version and jupyter lab before Session 2. Preview Session 2: lists and dictionaries to store many readings, conditions and loops to process them, functions to package logic, and the sensor-reading summary. Collect the exit ticket: one f-string line that prints a name and Week 1, for example print(f"Alex — Week 1"). End with the takeaway again.
-->
