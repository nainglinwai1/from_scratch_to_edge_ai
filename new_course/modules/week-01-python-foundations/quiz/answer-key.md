# Week 1 Quiz — Answer Key

**Course:** From Scratch to Edge AI (12 weeks)
**Week:** 1 of 12
**Total:** 30 points
**Instructor use only.** Do not distribute before the quiz.

All code outputs in this key were executed and verified on Python 3.12.3. Part A is
marked all-or-nothing (1 point per item). Parts B and C show how to split the points;
fractional marks (for example, 0.5) may be recorded within an item, then the item total
reported as an integer.

## Quick answers — Part A

| Item | A1 | A2 | A3 | A4 | A5 | A6 | A7 | A8 | A9 | A10 |
|---|---|---|---|---|---|---|---|---|---|---|
| Answer | B | A | C | A | A | B | A | B | B | C |

---

## Part A — Answer explanations (10 × 1 point)

### A1 — B (LO1, 1 point)

`#` begins a single-line comment; Python ignores the rest of the line. `//` is floor
division (A), `--` is not a comment in Python (C), and `/* ... */` is a block comment
in C-style languages, not Python (D).

### A2 — A (LO3, 1 point)

`7 // 2 = 3` (floor division) and `7 % 2 = 1` (remainder). `print()` separates the two
values with a space, so the output is `3 1`.

- B (`3.5 1`) uses true division for the first value.
- C (`3 1.0`) treats the remainder as a float; both operands are integers and `%`
  returns an integer here.
- D (`4 1`) rounds 3.5 up to 4 instead of flooring.

### A3 — C (LO2, 1 point)

Quotes make `"42"` a string (`str`). `42` is an `int` (A), `4.2` is a `float` (B), and
`True` is a `bool` (D). The characters inside the quotes are text, not a number.

### A4 — A (LO3, 1 point)

`int(3.9)` truncates toward zero and returns `3`; then `3 + 1 = 4`.

- B (`4.9`) adds the float without converting.
- C (`5`) rounds 3.9 to 4 first, then adds 1; `round(3.9) + 1` would give 5, but
  `int(3.9)` does not round.
- D (`3.9`) ignores the conversion and addition.

### A5 — A (LO4, 1 point)

The slice `[1:4]` includes index 1 and excludes index 4, so it returns indexes 1, 2,
and 3: `"YTH"`.

- B (`"YTHO"`) includes index 4; that would be `[1:5]`.
- C (`"PYT"`) is `[0:3]`.
- D (`"TH"`) is `[2:4]`.

### A6 — B (LO4, 1 point)

`.strip()` removes the leading and trailing spaces, giving `"Sensor A"`; `.lower()`
then gives `"sensor a"`.

- A forgot `.lower()`.
- C forgot `.strip()`.
- D performs a space-to-underscore replacement that was never requested.

### A7 — A (LO3, 1 point)

`3 > 7` is `False`; `not False` is `True`; `10 > 5` is `True`; `True and True` is
`True`. The `not` applies only to the parenthesized comparison.

### A8 — B (LO5, 1 point)

`append(40)` adds one item, so the list has four items (`len(nums) == 4`) and the last
item is `40` (`nums[-1]`). `print()` displays `4 40`.

- A ignores the append (`3 30`).
- C updates the length but reports the old last item (`4 30`).
- D swaps both facts (`3 40`).

### A9 — B (LO5, 1 point)

Dictionary values are read with the key in square brackets:
`measurement["pressure_kpa"]` returns `98.5`.

- A uses a list-style integer index; dictionaries do not look up by position.
- C uses attribute syntax, which raises `AttributeError`.
- D looks up the value as if it were a key; that raises `KeyError`.

### A10 — C (LO6, 1 point)

`105.0 < 90` is `False`, and `105.0 < 105` is also `False` (the comparison is strict),
so execution reaches `else` and `status` becomes `"HIGH"`.

- A would require a value below 90.
- B is the common boundary slip: 105.0 is not *below* 105, so it is not `NORMAL`.
- D is wrong because the `else` branch assigns a value.

---

## Part B — Short answer (5 × 2 points)

### B1 — `=` versus `==` (LO2/LO3, 2 points)

**Model answer:** `=` assigns a value to a name: `voltage = 2.4` stores 2.4 under the
name `voltage`. `==` compares two values and produces a Boolean: `voltage == 2.4`
evaluates to `True`. Using `=` inside an `if` condition is a `SyntaxError`.

**Marking:** 1 point for `=` as assignment with an example; 1 point for `==` as
comparison returning a Boolean with an example. Accept any correct variable names.

### B2 — `type()` and `isinstance()` (LO2, 2 points)

**Model answer:** `type(value)` reports the type of a value. `type("sensor")` displays
`<class 'str'>`, and `type(24.0)` displays `<class 'float'>`. `isinstance(value, T)`
returns `True` when the value has type `T`: 24 is an `int`, so `isinstance(24, int)`
is `True`; 24.0 is a `float` even though its fractional part is zero, so
`isinstance(24.0, int)` is `False`.

**Marking:** 1 point for the purpose of `type()` plus both outputs (`str` and `float`
are acceptable without the `<class ...>` wrapper); 1 point for explaining that
`isinstance` checks the value's type and that 24 is `int` while 24.0 is `float`.

### B3 — String clean-up and f-string (LO4, 2 points)

**Model answer:**

(a) `raw.strip().lower().replace(" ", "_")` produces `"gas_flow_rate"`.
(b) `f"{reading:.2f} V"` produces `"12.35 V"`.

**Marking:** 1 point for (a), with strip, lower, and replace in a working order (strip
before replace; otherwise leading underscores remain). 1 point for (b), requiring an
f-string with `.2f`; a `print(...)` around the f-string is accepted if the string
itself is correct. `format(reading, ".2f")` is not an f-string and earns at most 0.5
for (b).

### B4 — Lists versus dictionaries (LO5, 2 points)

**Model answer:** Both are mutable collections that hold multiple values. A list is an
ordered sequence accessed by integer index, while a dictionary stores key-value pairs
accessed by a unique key. For a sensor, a list is better for a series of readings over
time, such as `[22.1, 22.4, 22.0]`; a dictionary is better for one measurement's
labelled fields, such as `{"pressure_kpa": 98.5, "temperature_c": 24.0}`.

**Marking:** 1 point for one valid similarity and one valid difference; 1 point for a
sensor example for each collection. Accept other sensible examples. Saying "lists are
mutable and dictionaries are not" is incorrect (dictionaries are mutable) and earns no
credit for the similarity.

### B5 — `print()` versus `return` (LO6/LO7, 2 points)

**Model answer:** `print()` displays a value in the output and returns `None`, so the
caller cannot store or reuse the displayed value. `return` ends the function and hands
a value back to the caller, where it can be stored, compared, or formatted. A function
with no `return` statement returns `None`.

**Marking:** 1 point for the contrast (print displays and returns `None`; return hands
a value back); 1 point for stating that a function without `return` returns `None`.

---

## Part C — Applied and code-trace problems (2 × 5 points)

### C1 — Sensor electrical calculation (LO3/LO4, 5 points)

**(a) Printed output (2 points).** `voltage_v = float("2.4") = 2.4`;
`current_a = 2.4 / 120 = 0.02`; `power_w = 2.4 × 0.02 = 0.048`. With `.3f`:

```text
Current: 0.020 A
Power: 0.048 W
```

**Marking:** 1 point per correct line, including the label, the three-decimal value,
and the unit. `0.02 A` or `0.048 W` without the required three-decimal formatting
loses 0.5 per line.

**(b) Second sensor (2 points).** `voltage_v = float("5.0") = 5.0`.
`current_a = 5.0 / 200 = 0.025 A`. `power_w = 5.0 × 0.025 = 0.125 W`.

**Marking:** 1 point for current with substitution and unit; 1 point for power with
substitution and unit. Accept fractional forms (`1/40 A`, `1/8 W`) only if the decimal
value is also given.

**(c) Unit inside the text (1 point).** `float("2.4 V")` raises **`ValueError`**:
`could not convert string to float: '2.4 V'`. The string contains a space and the unit
`V`, so it is not a valid numeric literal. Fix the input by removing the unit and
spaces first, for example `float("2.4 V".split()[0])` or by stripping the unit before
conversion.

**Marking:** 0.5 for naming `ValueError`; 0.5 for the cause and a fix. Accept a clear
statement that the text must contain only a number.

### C2 — Sensor summary trace (LO5/LO6/LO7/LO8, 5 points)

**(a) `average` (1 point).** `27.5 + 28.0 + 29.2 + 31.0 + 30.3 = 146.0`; `146.0 / 5 =
29.2`. So `average` is `29.2`.

**(b) `status` (1 point).** `29.2 >= 30` is `False`, so the `else` branch runs and
`status` is `"OK"`.

**(c) Lines printed by the loop (2 points).** The loop prints for each temperature
strictly greater than 29.2, in list order:

```text
31.0 above
30.3 above
```

`27.5`, `28.0`, and `29.2` are not greater than 29.2.

**Marking:** 1 point per correct line; both lines must appear in this order for the
full 2 points. If the values are right but reversed, award 1 of 2.

**(d) Why `29.2 above` is absent (1 point).** The comparison is strict `>`:
`29.2 > 29.2` is `False`. Changing the comparison to `>=` would make `29.2 above`
print (it would appear first, followed by `31.0 above` and `30.3 above`).

**Marking:** 0.5 for explaining the strict comparison; 0.5 for stating the change to
`>=`.

---

## Learning-objective map

| Item | Points | LO(s) | What it checks |
|---|---:|---|---|
| A1 | 1 | LO1 | Comments and basic syntax |
| A2 | 1 | LO3 | Floor division and remainder |
| A3 | 1 | LO2 | String literals versus numbers |
| A4 | 1 | LO3 | `int()` truncation |
| A5 | 1 | LO4 | String slicing |
| A6 | 1 | LO4 | `strip()` and `lower()` |
| A7 | 1 | LO3 | `and` and `not` |
| A8 | 1 | LO5 | `append`, `len`, negative index |
| A9 | 1 | LO5 | Dictionary access by key |
| A10 | 1 | LO6 | `if` / `elif` / `else` boundary |
| B1 | 2 | LO2, LO3 | Assignment versus comparison |
| B2 | 2 | LO2 | `type()` and `isinstance()` |
| B3 | 2 | LO4 | Chained string methods and f-string format |
| B4 | 2 | LO5 | Lists versus dictionaries |
| B5 | 2 | LO6, LO7 | `print()` versus `return` |
| C1 | 5 | LO3, LO4 | Casting, arithmetic, formatted output, `ValueError` |
| C2 | 5 | LO5, LO6, LO7, LO8 | List, function, condition, loop, and strict comparison |
| **Total** | **30** |  |  |

**Coverage summary (items may assess more than one LO):** LO1 — A1; LO2 — A3, B1, B2;
LO3 — A2, A4, A7, B1, C1; LO4 — A5, A6, B3, C1; LO5 — A8, A9, B4, C2; LO6 — A10, B5,
C2; LO7 — B5, C2; LO8 — C2 (integrated trace), with the Week 1 assignment as the
primary LO8 evidence.

## Marking guidance

- **Part A:** 1 point for the correct letter; no partial credit. Answers must be single
  letters A–D.
- **Part B:** Award points for the required elements listed in each model answer.
  Accept equivalent wording and valid examples that are not identical to the model.
- **Part C:** Mark sub-parts (a), (b), (c) independently. For C1, carry full precision
  and check the display rounding at the end (`0.020`, `0.048`, `0.025`, `0.125`). For
  C2, the loop output must match the code's exact strings and order; a missing decimal
  or different word is incorrect.
- **Do not double-penalize** the same conceptual error twice within a single
  sub-part. For example, if a student writes `0.02 A` instead of `0.020 A` in C1(a),
  deduct the formatting 0.5 once; do not also deduct for "wrong value" because 0.02 is
  numerically correct.
- **Code traces are deterministic.** The expected outputs were verified on Python
  3.12.3. Do not accept alternative outputs for C2(c); for C2(d), accept a clear
  explanation that the strict `>` excludes an equal value and that `>=` would include
  it.
- **Units and labels** matter in C1: the printed lines must include `A` and `W`. In
  Part B, units are not required unless the question asks for them.
- **Total and grade bands:** the quiz total is 30 points; convert to a percentage and
  apply the course grade bands (A 90–100, B 80–89, C 70–79, D 60–69, F below 60) if a
  letter grade is required. Answer keys are released after the submission window
  closes.
