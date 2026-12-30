# Week 1 Quiz — Python Foundations

**Course:** From Scratch to Edge AI (12 weeks)
**Week:** 1 of 12
**Time:** 30 minutes
**Total:** 30 points
**Work mode:** Individual, closed-book

**Materials:** This question paper and a basic calculator. No notes, textbooks, or internet access.

## Instructions

- Answer **all** questions. Part A is worth 10 points, Part B 10 points, and Part C 10 points.
- **Part A:** Each question has exactly one correct option (A–D). Write the letter of the best answer.
- **Part B:** Answer in 2–4 sentences or bullet points. Use course terminology; a small example is welcome where it clarifies your answer.
- **Part C:** Show your working for calculations and code traces. Write code exactly as it would run. For code-trace items, give the output line by line in order.
- No reference sheet is needed: every question uses only the syntax and operations taught in Sessions 1–2.
- Suggested pace: Part A about 6 minutes, Part B about 10 minutes, Part C about 12 minutes, review 2 minutes.

## Learning objectives assessed

- **LO1** — Run Python code in notebook cells and scripts, use `print()` and comments, and read common errors.
- **LO2** — Create variables, name them clearly, and inspect `int`, `float`, `str`, and `bool` values.
- **LO3** — Use arithmetic, comparison, and logical operators, and convert values with `int()`, `float()`, and `str()`.
- **LO4** — Index and slice strings, clean text with methods, and format output with f-strings.
- **LO5** — Store and update many readings in lists and dictionaries.
- **LO6** — Make decisions with `if` / `elif` / `else` and repeat work with `for` and `while`.
- **LO7** — Write functions with parameters, defaults, and return values, including a guard for empty input.
- **LO8** — Combine data structures, conditions, loops, and functions in a sensor-reading summary and connect the ideas to Week 2 data analysis.

LO8 is assessed in depth by the Week 1 assignment and by the integrated trace in C2.

---

## Part A — Multiple choice (10 questions × 1 point = 10 points)

**A1.** Which character begins a single-line comment in Python? *(1 point)*

A. `//`
B. `#`
C. `--`
D. `/* ... */`

**A2.** What does `print(7 // 2, 7 % 2)` display? *(1 point)*

A. `3 1`
B. `3.5 1`
C. `3 1.0`
D. `4 1`

**A3.** Which of the following values has type `str`? *(1 point)*

A. `42`
B. `4.2`
C. `"42"`
D. `True`

**A4.** What is the value of `int(3.9) + 1`? *(1 point)*

A. `4`
B. `4.9`
C. `5`
D. `3.9`

**A5.** What does `"PYTHON"[1:4]` produce? *(1 point)*

A. `"YTH"`
B. `"YTHO"`
C. `"PYT"`
D. `"TH"`

**A6.** What does `"  Sensor A  ".strip().lower()` produce? *(1 point)*

A. `"Sensor A"`
B. `"sensor a"`
C. `"  sensor a  "`
D. `"sensor_a"`

**A7.** What does `print(10 > 5 and not (3 > 7))` display? *(1 point)*

A. `True`
B. `False`
C. `3`
D. `7`

**A8.** What does this code display? *(1 point)*

```python
nums = [10, 20, 30]
nums.append(40)
print(len(nums), nums[-1])
```

A. `3 30`
B. `4 40`
C. `4 30`
D. `3 40`

**A9.** Given `measurement = {"pressure_kpa": 98.5, "temperature_c": 24.0}`, which expression returns `98.5`? *(1 point)*

A. `measurement[0]`
B. `measurement["pressure_kpa"]`
C. `measurement.pressure_kpa`
D. `measurement[98.5]`

**A10.** What does this code display? *(1 point)*

```python
pressure = 105.0
if pressure < 90:
    status = "LOW"
elif pressure < 105:
    status = "NORMAL"
else:
    status = "HIGH"
print(status)
```

A. `LOW`
B. `NORMAL`
C. `HIGH`
D. `None`

---

## Part B — Short answer (5 questions × 2 points = 10 points)

**B1.** Explain the difference between `=` and `==`. Give one short example of each. *(2 points)*

**B2.** What does `type()` do? State the output of `type("sensor")` and `type(24.0)`. Explain why `isinstance(24, int)` is `True` while `isinstance(24.0, int)` is `False`. *(2 points)*

**B3.** Given `raw = "  Gas Flow Rate  "` and `reading = 12.3456`:

(a) Write one chained expression that produces `"gas_flow_rate"`. *(1 point)*
(b) Write an f-string that prints `reading` with exactly two decimals followed by ` V`. *(1 point)*

**B4.** Compare lists and dictionaries. State one similarity, one difference, and give a sensor example where each is the better choice. *(2 points)*

**B5.** Explain the difference between `print()` and `return` inside a function. What does a function return if it has no `return` statement? *(2 points)*

---

## Part C — Applied and code-trace problems (2 questions × 5 points = 10 points)

**C1. Sensor electrical calculation.** A sensor reports its voltage as text. The following code converts the text and computes current and power:

```python
voltage_text = "2.4"
resistance_ohm = 120
voltage_v = float(voltage_text)
current_a = voltage_v / resistance_ohm
power_w = voltage_v * current_a
print(f"Current: {current_a:.3f} A")
print(f"Power: {power_w:.3f} W")
```

(a) State exactly what the two `print` lines display, including units. *(2 points)*

(b) A second sensor gives `voltage_text = "5.0"` and `resistance_ohm = 200`. Compute the current and the power, showing your substitution. *(2 points)*

(c) Explain what happens if `voltage_text = "2.4 V"` and `float(voltage_text)` is called. Name the error and state how to fix the input. *(1 point)*

**C2. Sensor summary trace.** Read the code and answer the questions:

```python
def summarize(readings):
    return sum(readings) / len(readings)

temperatures = [27.5, 28.0, 29.2, 31.0, 30.3]
average = summarize(temperatures)

if average >= 30:
    status = "HIGH"
else:
    status = "OK"

for t in temperatures:
    if t > average:
        print(f"{t:.1f} above")
```

(a) What is the value of `average`? *(1 point)*

(b) What is the value of `status`? *(1 point)*

(c) List every line printed by the loop, in order. *(2 points)*

(d) Why does the loop not print `29.2 above`? State one change to the comparison that would make it print `29.2 above`. *(1 point)*

---

**End of quiz.**

*Answer key (separate file): explanations, worked steps, learning-objective map, and marking guidance.*
