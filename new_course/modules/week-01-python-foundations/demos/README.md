# Week 1 Demos

Two executed notebooks that accompany the two live sessions. Both use only the Python
standard library, need no downloads, and are deterministic (no random numbers). Run
them top to bottom in JupyterLab, Jupyter Notebook, or Google Colab.

| # | Notebook | Session | Purpose | Runtime |
|---|---|---|---|---|
| 1 | `week01_demo_1_python_basics.ipynb` | Session 1 | Run cells; `print()` and comments; variables and types; arithmetic and casting; comparisons and logic; string indexing, methods, and f-strings | under 5 s of compute after kernel start-up |
| 2 | `week01_demo_2_collections_control_flow.ipynb` | Session 2 | Lists and list methods; dictionaries; conditions; `for` and `while`; functions; the sensor-reading summary; a list-of-dictionaries bridge to Week 2 | under 5 s of compute after kernel start-up |

## How to run

```bash
cd modules/week-01-python-foundations
python -m pip install -r requirements.txt
jupyter lab demos/week01_demo_1_python_basics.ipynb
```

Use the same environment/kernel for the notebooks and the installed requirements
(see the troubleshooting table in `../instructor-guide.md`). If you use Google Colab,
upload the notebook and run all cells; no install cell is needed.

## What each demo covers

### Demo 1 — Python basics

1. Environment check (Python version; standard library only).
2. `print()`, comments, and multiple arguments with `sep=`.
3. Variables, `type()`, `type(...).__name__`, and `isinstance()`.
4. Multiple assignment, reassignment, and naming.
5. Arithmetic operators, order of operations, floor division, and remainder.
6. Ohm's law worked example with `float()` conversion and f-string formatting.
7. Casting: `float()`, `int()`, `str()`, truncation, and a caught `ValueError`.
8. Comparisons, logical operators, and the alarm condition.
9. String indexing/slicing, `strip()`, `lower()`, `replace()`, `split()`, and `len()`.
10. f-string format specifiers (`.2f`, `.0f`, `,`, `<6`).
11. Clean-and-format a measurement label.

### Demo 2 — Collections, control flow, and functions

1. Lists: indexing, slicing, `len()`, `append()`, `pop()`, `remove()`, `sort()`, `sorted()`, aliasing, and `copy()`.
2. Statistics with `sum()`, `min()`, `max()`, and `len()`; a second summary after appending `23.5`.
3. Dictionaries: access, update, add, `get()`, `in`, `keys()`, `values()`, `items()`.
4. Conditions: `if` / `elif` / `else` and boundary values.
5. Loops: `for` over lists and dictionaries, `range()`, `while`, and loop + condition + counter.
6. Functions: `celsius_to_fahrenheit`, `calculate_power`, `greet`, guarded `calculate_average`, and `print` versus `return`.
7. Mini-project: the sensor-reading summary; a sensitivity check with `27.5` changed to `34.0`.
8. Week 2 bridge: a list of dictionaries as a table; extracting a column with a loop.

## Verified reference outputs

Executed top to bottom with Python 3.12.3 (`ipykernel 7.4.0`, `nbclient 0.11.0`).
Every number below appears in the saved notebook outputs and matches the lessons,
slides, and scripts.

### Demo 1

| Expression / step | Verified output |
|---|---|
| `17 + 5`, `17 - 5`, `17 * 5`, `17 / 5`, `17 // 5`, `17 % 5`, `17 ** 2` | `22`, `12`, `85`, `3.4`, `3`, `2`, `289` |
| `2 + 3 * 4`; `(2 + 3) * 4`; `125 // 60`, `125 % 60` | `14`; `20`; `2`, `5` (`125 s = 2 min 5 s`) |
| `2.4 V / 120 Ω`; `2.4 × 0.02 A` | `0.020 A`; `0.048 W` |
| `int(3.9)`, `round(3.9)`, `int(-3.9)` | `3`, `4`, `-3` |
| `float("2.4 V")` | `ValueError: could not convert string to float: '2.4 V'` |
| `"PYTHON"[0]`, `[-1]`, `[1:4]`, `[:3]`, `[3:]`, `len` | `P`, `N`, `YTH`, `PYT`, `HON`, `6` |
| `len("  Plasma Sensor A  ")`; `strip()`; `lower()` | `19`; `'Plasma Sensor A'`; `'  plasma sensor a  '` |
| `"sensor-01,2.4,ok".split(",")` | `['sensor-01', '2.4', 'ok']` |
| `f"{12.3456:.2f}"`; `f"{1234.5:,.1f}"`; `f"[{operator_name:<6}]"` (Mina) | `12.35`; `1,234.5`; `[Mina  ]` |
| `"  Microwave Power Forward  ".strip().lower().replace(" ", "_")` | `microwave_power_forward` |

### Demo 2

| Expression / step | Verified output |
|---|---|
| `[22.1, 22.4, 22.0, 23.2]`: first, last, len, `[1:3]` | `22.1`, `23.2`, `4`, `[22.4, 22.0]` |
| After `append(23.5)`, `pop()`, `remove(22.0)`, `sort()` | `[22.1, 22.4, 22.0, 23.2, 23.5]`; popped `23.5`; `[22.1, 22.4, 23.2]`; sorted `[22.1, 22.4, 23.2]` |
| After `sort()`; `sorted()` copy; original | `[22.1, 22.4, 23.2]`; `[22.0, 22.1, 22.4, 23.2]`; `[22.4, 22.1, 23.2, 22.0]` |
| Statistics for `[22.1, 22.4, 22.0, 23.2]` | count `4`, sum `89.7`, min `22.0`, max `23.2`, average `22.425` (`22.43` at 2 dp) |
| After appending `23.5` | count `5`, sum `113.2`, average `22.64`, maximum `23.5` |
| `measurement` after update/add | `{'pressure_kpa': 98.5, 'temperature_c': 24.5, 'microwave_power_w': 450, 'plasma_ignited': True, 'operator': 'Mina'}` |
| `get("flow_rate", "not recorded")`; `"operator" in measurement` | `not recorded`; `True` |
| Temperature 31 °C | `Normal`; boundaries: 20.0 Low, 24.9 Low, 25.0 Normal, 31.0 Normal, 35.0 High |
| `pressures = [88.0, 94.5, 101.2, 107.0, 89.5]` | LOW, NORMAL, NORMAL, HIGH, LOW; `HIGH readings: 1` |
| `celsius_to_fahrenheit(25)`; `calculate_power(12, 0.5)` | `77.0 °F`; `6.0` |
| `greet()`; `greet("Alex")` | `Hello, student!`; `Hello, Alex!` |
| `calculate_average([2.1, 2.3, 2.2, 2.5])`; empty list | `2.275`; `ValueError: readings must not be empty` |
| `average_printed` vs `average_returned` | stores `None` vs `2.275` |
| Mini-project `[27.5, 28.0, 29.2, 31.0, 30.3]` | count `5`, min `27.5`, max `31.0`, average `29.20`, status `OK` |
| Sensitivity: change `27.5` to `34.0` | sum `152.5`, average `30.5` (report `30.50`), status `HIGH` |
| Week 2 bridge list of five records | rows `5`, columns `['label', 'value_c']`, average `29.20 °C` |

## Notes

- No absolute paths are printed; the environment cell prints only the Python version.
- The notebooks use only built-in functions, so they run in any Python 3.10+ environment.
- The first kernel start-up may take a few seconds; the compute itself is well under a
  second. No dataset, network access, or GPU is required.
- The Session 2 demo contains the reference solution for the mini-project. Use it
  after students have attempted the mini-project; do not paste the code before the
  walkthrough.
