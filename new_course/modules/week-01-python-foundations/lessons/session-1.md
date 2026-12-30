# Week 1 · Session 1 — Python foundations: values, numbers, and text

| Field | Value |
|---|---|
| **Module** | Week 1 — Python Foundations (From Scratch to Edge AI) |
| **Session** | 1 of 2 |
| **Duration** | 105 minutes (fits a 90–120 minute slot) |
| **Audience** | University students and hobbyists; no prior programming assumed |
| **Prerequisites** | None. A laptop with Python 3.12 and Jupyter (see `README.md` for setup). |
| **Materials** | Slides `slides/session-1.md`; demo `demos/week01_demo_1_python_basics.ipynb`; exercise `exercises/exercise_1_variables_and_strings.ipynb`; paper or scratch cells |
| **Learning objectives addressed** | LO1, LO2, LO3, LO4 |

> **Week 1 takeaway:** Write code in small, checkable steps: name values clearly, check their types, compute carefully, and inspect every result.

## Session plan

| Time | Section | Content |
|---|---|---|
| 0:00–0:06 | 1. Welcome and roadmap | Why Python, the 12-week path, the takeaway, today's outcomes |
| 0:06–0:16:30 | 2. Running Python | Notebooks and cells, `print()`, comments, indentation, common errors |
| 0:16:30–0:32 | 3. Variables and data types | Assignment, naming, `int` / `float` / `str` / `bool`, `type()`, Checkpoint 1 |
| 0:32–0:45 | 4. Numbers and casting | Arithmetic, precedence, `//` and `%`, Ohm's law arithmetic, `int()` / `float()` / `str()` |
| 0:45–0:55 | Break | — |
| 0:55–1:16 | 5. Booleans and logic | Checkpoint 2, comparison operators, `and` / `or` / `not`, alarm example, Checkpoint 3 |
| 1:16–1:37 | 6. Strings and output | Indexing, slicing, methods, f-strings, label clean-up, Checkpoint 4 |
| 1:37–1:45 | 7. Review and homework | Common misconceptions, summary, Exercise 1, Session 2 preview |

## 1. Welcome and roadmap

A program is a sequence of instructions that a computer executes in order. Python is a general-purpose language with a readable, compact syntax; it is also the language used by the scientific and machine-learning tools in the rest of this course. The phrase *from scratch* is literal: today assumes no programming experience at all.

This session builds the smallest useful unit of programming: **one value at a time**. You will run code, store a value under a name, ask what type that value has, compute with numbers, compare values, and turn messy text into something clean and readable. Session 2 scales these ideas up to many readings at once. Week 2 moves the same data into NumPy arrays and pandas DataFrames, and the final weeks compile and run a vision model on the LicheeRV Nano. The LicheeRV Nano is far away today, but the habits you build now — descriptive names, checking types, printing intermediate results, reading errors — are what make the later weeks tractable.

Keep one sentence in mind for both sessions: **write code in small, checkable steps**. A program that computes an average should first show the readings, then the sum, then the count, then the average. Each step is easy to inspect; a wrong answer is easy to locate.

By the end of this session you can:

- **LO1** — Run Python code in notebook cells and scripts, use `print()` and comments, and read common errors.
- **LO2** — Create variables, name them clearly, and inspect `int`, `float`, `str`, and `bool` values.
- **LO3** — Use arithmetic, comparison, and logical operators, and convert values with `int()`, `float()`, and `str()`.
- **LO4** — Index and slice strings, clean text with methods, and format output with f-strings.

## 2. Running Python

### 2.1 Notebooks, cells, and execution order

A Jupyter notebook is a list of **cells**. A Markdown cell holds notes and formatting; a code cell holds Python. Click a cell and press **Shift + Enter** to run it. The output appears directly below the cell, and a prompt such as `In [3]:` shows the execution count.

Cells run in the order in which you execute them, not necessarily from top to bottom. If you skip the cell that created a variable and run a later cell that uses it, Python raises `NameError`. When a notebook behaves oddly, the reliable reset is **Restart & Run All**: the kernel restarts and every cell runs in order.

A Python **script** is a plain text file ending in `.py`. The interpreter reads it from top to bottom, with no cells and no cell outputs. Notebooks are excellent for learning and exploring; scripts are convenient for reusable utilities and later for the assignment. Both run the same Python language.

### 2.2 Displaying values with `print()`

`print()` displays values in the output area:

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

Text must be in quotes; numbers need none. `print()` can take several values separated by commas, and it inserts one space between them by default. The keyword argument `sep=` changes that separator:

```python
print("sensor", "bench_temp_a", 27.5)              # sensor bench_temp_a 27.5
print("sensor", "bench_temp_a", 27.5, sep=" | ")   # sensor | bench_temp_a | 27.5
```

`print()` displays a value but does not return one that your program can store. That distinction becomes important when we write functions in Session 2.

### 2.3 Comments, indentation, and errors

A **comment** begins with `#`; Python ignores the rest of the line. Comments are for the people reading the code — usually your future self. Explain *why* a choice was made rather than restating what the line obviously does.

Indentation has meaning in Python. A block of code that belongs together is indented, conventionally by four spaces. For example, the body of an `if` statement is indented:

```python
# This line is a comment
temperature_c = 25          # inline comment
if temperature_c > 20:
    print("Warm")           # four spaces inside the block
```

Names are case-sensitive: `Temp` and `temp` are different variables. Errors are normal and usually specific. Read the **last line** of the error first; it names the problem, and the traceback shows the line involved.

| Error | Typical cause |
|---|---|
| `SyntaxError` | a quote, bracket, or colon is missing |
| `NameError` | a name is used before it is created, or it is misspelled |
| `IndentationError` | a block is not indented consistently |
| `TypeError` | an operation receives a value of the wrong type |
| `ValueError` | a value has the right type but an unusable content or format |

## 3. Variables and data types

### 3.1 Assignment

A **variable** is a name that refers to a value. The assignment operator `=` attaches the value on the right to the name on the left:

```python
student_name = "Alex"
age = 21
height_m = 1.72
is_enrolled = True

print(student_name, age, height_m, is_enrolled)
```

The name is like a sticky note pointing to a value. A later assignment can point it somewhere else. The right-hand side is evaluated first, then stored:

```python
sample_count = 3
sample_count = sample_count + 1
print(sample_count)          # 4
```

Read the second line as: take the current value of `sample_count` (3), add 1 (4), and store 4 under the same name.

### 3.2 The four basic types

Every value has a **type**. The four you need today are:

| Type | Example | What it stores |
|---|---|---|
| `int` | `21`, `-4`, `0` | whole numbers |
| `float` | `1.72`, `-0.5`, `3.0` | numbers with a decimal point |
| `str` | `"sensor A"`, `"42"` | text (the quotes are syntax, not content) |
| `bool` | `True`, `False` | truth values |

`type(value)` reports the type; `type(value).__name__` gives the short name; `isinstance(value, int)` returns a Boolean:

```python
temperature_c = 24.0
label = "bench_temp_a"
is_ready = True

print(type(temperature_c))            # <class 'float'>
print(type(label).__name__)           # str
print(isinstance(is_ready, bool))     # True
```

Quotes change the type: `"42"` is a string, while `42` is an integer. Likewise, `3.0` is a float even though its fractional part is zero. Lists and dictionaries store many values and appear in Session 2.

### 3.3 Naming variables

Use `snake_case`: lowercase letters, digits, and underscores, starting with a letter or underscore. Names are case-sensitive, and keywords such as `if`, `for`, and `class` are reserved. Choose names that describe the value and, where relevant, its unit:

- Good: `pressure_kpa`, `sample_count`, `temperature_c`, `height_m`.
- Poor: `x1`, `Temp`, `d`, `data`.

Units in names prevent a common class of bugs: adding a Celsius value to a Fahrenheit value, or treating seconds as minutes. Avoid shadowing built-ins such as `list`, `sum`, or `str`; doing so breaks the function of the same name later.

Several variables can be assigned in one line:

```python
width, height = 640, 480
print(f"Image size: {width} x {height}")
```

Both names receive their values in order. This is called unpacking; for now, read it simply as a compact way to assign two variables.

### Check your understanding 1

Predict the type of each literal: `3.0`, `"3"`, `True`, and `3 / 2`. Then explain why `"42"` and `42` are not interchangeable.

<details>
<summary>Show answer</summary>

`3.0` is `float`, `"3"` is `str`, `True` is `bool`, and `3 / 2` is `float` because true division always returns a float (the result is `1.5`). `"42"` is text: `"42" + "1"` gives `"421"`, while `42 + 1` gives `43`. Quotes select the string type; they are not part of the stored characters.

</details>

## 4. Numbers, arithmetic, and conversion

### 4.1 Arithmetic operators

Python provides the usual arithmetic operators plus two that are especially useful for units and grouping:

| Operator | Meaning | Example | Result |
|---|---|---|---|
| `+` | addition | `17 + 5` | `22` |
| `-` | subtraction | `17 - 5` | `12` |
| `*` | multiplication | `17 * 5` | `85` |
| `/` | true division | `17 / 5` | `3.4` |
| `//` | floor division | `17 // 5` | `3` |
| `%` | remainder | `17 % 5` | `2` |
| `**` | power | `17 ** 2` | `289` |

`/` always returns a float, even when the result is exact: `9 / 3` is `3.0`, not `3`. `//` performs floor division and `%` gives the remainder, so `17 // 5` is 3 (three whole groups of five) and `17 % 5` is 2 (what is left). The power operator is `**`; the caret `^` is a different operation in Python and is not used for powers here.

Multiplication and division are evaluated before addition and subtraction; parentheses override that order:

```python
print(2 + 3 * 4)      # 14
print((2 + 3) * 4)    # 20
```

`//` and `%` convert units cleanly. For 125 seconds:

```python
total_seconds = 125
minutes = total_seconds // 60      # 2
seconds = total_seconds % 60       # 5
print(f"{total_seconds} s = {minutes} min {seconds} s")
```

`125 // 60 = 2` because 2 × 60 = 120 ≤ 125; `125 % 60 = 125 − 120 = 5`. The output is `125 s = 2 min 5 s`.

### 4.2 Worked example: Ohm's law

A sensor reports a voltage of `2.4 V` across a `120 Ω` resistor. The current is `I = V / R` and the power is `P = V × I`:

```text
I = 2.4 / 120 = 0.02 A
P = 2.4 × 0.02 = 0.048 W
```

Because the voltage arrives as text, convert it first:

```python
voltage_text = "2.4"
resistance_ohm = 120

voltage_v = float(voltage_text)
current_a = voltage_v / resistance_ohm
power_w = voltage_v * current_a

print(f"Current: {current_a:.3f} A")   # Current: 0.020 A
print(f"Power: {power_w:.3f} W")       # Power: 0.048 W
```

All arithmetic is shown in the lesson so you can reproduce the numbers with a calculator.

### 4.3 Type conversion (casting)

Values often arrive as text — from a file, a web form, or a CSV line. Convert them with `int()`, `float()`, `str()`, or `bool()`:

```python
voltage = float("12.5")             # 12.5
channel_count = int("4")            # 4
print(str(channel_count) + " channels")   # 4 channels
```

Two rules matter:

1. **`int()` truncates toward zero; it does not round.** `int(3.9)` is `3`; `int(-3.9)` is `-3`. To round to the nearest integer, use `round(3.9)`, which returns `4`. Python's `round()` uses round-half-to-even for exact ties, a detail that rarely matters for sensor display but is worth knowing.
2. **Text must look like a number.** `float("2.4 V")` raises `ValueError` because of the unit and space; remove them first. `"4" + 4` raises `TypeError` because addition is defined for two numbers or two strings, not a mix. Convert one side: `int("4") + 4` is `8`, and `"4" + str(4)` is `"44"`.

Boolean conversion follows truthiness: `0`, `0.0`, an empty string `""`, and `None` are falsy; most other values are truthy. In particular, `bool("0")` is `True`, because the string is non-empty. When a flag arrives as text, compare it explicitly instead of relying on truthiness.

### Check your understanding 2

Predict each output, then check by running the code:

```python
print(10 // 3)
print(10 % 3)
print(int(3.9))
print(float("2.4") * 2)
print(str(7) + "7")
print(9 / 3)
```

<details>
<summary>Show answer</summary>

The outputs, one per line, are `3`, `1`, `3`, `4.8`, `77`, and `3.0`.

- `10 // 3 = 3` and `10 % 3 = 1`, because 10 = 3 × 3 + 1.
- `int(3.9) = 3`: truncation toward zero.
- `float("2.4") * 2 = 4.8`.
- `str(7) + "7"` is `"7" + "7" = "77"`.
- `9 / 3 = 3.0`: true division returns a float even when exact.

</details>

## 5. Comparison and logical operators

### 5.1 Comparisons

Comparison operators produce a Boolean. `=` assigns; `==` compares:

| Operator | Meaning | Example | Result |
|---|---|---|---|
| `==` | equal to | `98.5 == 98.5` | `True` |
| `!=` | not equal to | `98.5 != 98.5` | `False` |
| `>` | greater than | `98.5 > 95` | `True` |
| `<` | less than | `24.0 < 30` | `True` |
| `>=` | greater than or equal to | `35.0 >= 35` | `True` |
| `<=` | less than or equal to | `24.0 <= 24.0` | `True` |

A floating-point caveat: `0.1 + 0.2` is stored as `0.30000000000000004`, so `0.1 + 0.2 == 0.3` is `False`. This is a property of binary floating-point representation, not a Python bug. Sensor thresholds such as `>= 35` are unaffected in practice; round only for display, and avoid equality tests on computed floats when a tolerance would be more appropriate.

### 5.2 Combining conditions

Logical operators combine Booleans:

| Operator | True when | Example | Result |
|---|---|---|---|
| `and` | both sides are true | `98.5 > 95 and 24.0 < 30` | `True` |
| `or` | at least one side is true | `98.5 > 105 or 24.0 >= 35` | `False` |
| `not` | the expression is false | `not (24.0 > 30)` | `True` |

Precedence runs `not`, then `and`, then `or`; parentheses make intent obvious. `and` and `or` short-circuit: if the left side of `and` is false, the right side is not evaluated; if the left side of `or` is true, the right side is not evaluated.

### 5.3 Worked example: a sensor alarm

The rule is: raise an alarm when `pressure_kpa > 105` **or** `temperature_c >= 35`.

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

The boundary matters: `>= 35` means 35.0 triggers the alarm and 34.9 does not. Choosing `>` instead of `>=` is a design decision; write the boundary you intend and test it.

### Check your understanding 3

Predict `True` or `False` for each expression:

```python
print(10 > 5 and 3 < 2)
print(10 > 5 or 3 < 2)
print(not (4 == 4))
print(7 != 7)
print((2 + 2 == 4) and (10 % 3 == 1))
```

<details>
<summary>Show answer</summary>

The results are `False`, `True`, `False`, `False`, `True`.

- `3 < 2` is false, so the `and` is false.
- `10 > 5` is true, so the `or` is true.
- `4 == 4` is true, so `not` gives false.
- 7 is equal to 7, so `!=` is false.
- `2 + 2 == 4` is true; `10 % 3` is 1, so `1 == 1` is true; `True and True` is true.

</details>

## 6. Strings and formatted output

### 6.1 Indexing and slicing

A string is a sequence of characters. Indexing starts at `0`, and negative indexes count from the end:

```python
word = "PYTHON"
print(word[0])      # P
print(word[-1])     # N
print(word[1:4])    # YTH
print(word[:3])     # PYT
print(word[3:])     # HON
print(len(word))    # 6
```

For `word = "PYTHON"`, the characters sit at indexes 0 through 5 (P, Y, T, H, O, N) and at negative indexes −6 through −1. The slice `word[1:4]` includes index 1 and stops **before** index 4, so it returns indexes 1, 2, and 3: `"YTH"`. The start is included; the end is excluded. Omitting the start means "from the beginning"; omitting the end means "to the end". An index beyond the length, such as `word[6]`, raises `IndexError`, but a slice that runs past the end simply stops at the end.

### 6.2 String methods

Strings are **immutable**: methods return a new string and leave the original unchanged.

| Method | Effect |
|---|---|
| `len(text)` | number of characters (a function, not a method) |
| `text.strip()` | remove surrounding whitespace |
| `text.lower()` / `text.upper()` | change letter case |
| `text.replace(old, new)` | replace every occurrence of `old` with `new` |
| `text.split(separator)` | split into a list of pieces |

```python
device_name = "  Plasma Sensor A  "
print(repr(device_name.strip()))          # 'Plasma Sensor A'
print(repr(device_name.lower()))          # '  plasma sensor a  '
print(len(device_name))                   # 19
print(device_name.strip().replace("A", "B"))

csv_line = "sensor-01,2.4,ok"
print(csv_line.split(","))                # ['sensor-01', '2.4', 'ok']
```

`repr()` shows the quotes and spaces so you can see exactly what a string contains. The original variable still has two leading and two trailing spaces, so `len(device_name)` is 19; the stripped string has 15 characters. Methods can be chained: `device_name.strip().replace("A", "B")` operates on the result of `strip()`. `split(",")` produces a list of strings — the first real list of the course, developed fully in Session 2.

### 6.3 f-strings and format specifiers

An f-string begins with `f` before the opening quote and embeds values in braces. A format specifier after a colon controls the display:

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

- `.2f` displays two digits after the decimal point: 12.3456 → `12.35`.
- `,` inserts thousands separators: 1234.5 → `1,234.5`.
- `<6` left-aligns in a field six characters wide: `"Mina"` becomes `"Mina  "`.
- `.0f` displays no decimal places (for example, 12.3456 → `12`); `.3f` displays three.

Formatting changes the display, not the stored number. `reading` still holds 12.3456 after printing `12.35`.

### 6.4 Worked example: clean and report a label

The raw label `"  Microwave Power Forward  "` has surrounding spaces and inconsistent capitalisation. A clean identifier is lowercase, with single underscores between words:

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

The order matters. `strip()` removes the two leading and two trailing spaces; `lower()` converts the text to lowercase; `replace(" ", "_")` turns the internal spaces into underscores. If you replaced spaces first, then lowercased and stripped, the outer spaces would already be underscores and `strip()` would leave them in place, producing `"__microwave_power_forward__"`. Chain methods from the outside in, and store the result in a new variable so the raw value remains available.

### Check your understanding 4

Given `raw = "  Gas Pressure  "` and `reading = 98.456`:

1. Write one chained expression that produces `"gas_pressure"`.
2. Write an f-string that prints `Reading: 98.46 kPa`.
3. For `code = "SENSOR-042"`, what do `code[:6]` and `code[-3:]` return?

<details>
<summary>Show answer</summary>

1. `raw.strip().lower().replace(" ", "_")` → `"gas_pressure"`.
2. `print(f"Reading: {reading:.2f} kPa")` → `Reading: 98.46 kPa`.
3. `code[:6]` → `"SENSOR"` and `code[-3:]` → `"042"`.

</details>

## 7. Common misconceptions

| Myth | Reality |
|---|---|
| "`=` and `==` do the same thing." | `=` assigns a value to a name; `==` compares two values and returns a Boolean. `if x = 5` is a `SyntaxError`. |
| "`int(3.9)` rounds to 4." | `int()` truncates toward zero and returns `3`; `round(3.9)` returns `4`. |
| "`"4" + 4` adds to 8." | It raises `TypeError`. Convert one side: `int("4") + 4` is `8`, or `"4" + str(4)` is `"44"`. |
| "`4 / 2` is an integer." | True division always returns a float: `4 / 2` is `2.0`. |
| "Index 1 is the first character." | Indexing starts at `0`; index 1 is the second character, and a slice end is excluded. |
| "`.strip()` changes the original string." | Strings are immutable; methods return a new string. Assign the result to keep it. |

## 8. Summary, homework, and preview

You can now run Python in notebook cells, display values with `print()`, write comments, and read the most common error messages. You can store values in well-named variables, identify their types, perform arithmetic with correct precedence, convert text to numbers and back, combine comparisons with `and` / `or` / `not`, slice strings, clean them with methods, and format output with f-strings.

**Homework before Session 2**

1. Complete `exercises/exercise_1_variables_and_strings.ipynb` (about 25 minutes). Fill every `TODO` and answer the reflection prompts in complete sentences.
2. Read `references.md` items 1–5 (the Python Tutorial sections on the interpreter, numbers, strings, lists, and control flow) and skim PEP 8 for naming.
3. Confirm that Python 3.12 and Jupyter run on your computer with the commands in `README.md`. Bring any installation error to the start of Session 2.

**Preview — Session 2**

Session 2 answers a larger question: how do we handle many readings and decisions? You will store readings in lists and dictionaries, classify them with `if` / `elif` / `else`, repeat work with `for` and `while`, package logic in functions, and build the sensor-reading summary mini-project. That mini-project, together with the list-of-dictionaries idea, leads directly into Week 2's NumPy arrays, pandas DataFrames, and Matplotlib charts.
