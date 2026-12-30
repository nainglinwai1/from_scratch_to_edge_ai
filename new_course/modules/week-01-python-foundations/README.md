# Week 1 — Python Foundations

**Course:** From Scratch to Edge AI (12 weeks)
**Week:** 1 of 12 · **Sessions:** 2 × 105 min (fits 90–120 min slots)
**Audience:** University students and hobbyists; complete beginners, no prior coding assumed
**Language:** English

---

## What this week is about

Week 1 starts from a blank notebook and builds the Python vocabulary used by every
later week: running code, variables and types, arithmetic and casting, Booleans,
strings, lists and dictionaries, conditions, loops, and functions. Session 1 works one
value at a time; Session 2 handles many readings and combines the tools in a
sensor-reading summary mini-project. The week ends with an applied **Sensor-log
utility** assignment and a direct bridge to Week 2's NumPy, pandas, and Matplotlib
data analysis.

> **Takeaway:** Write code in small, checkable steps: name values clearly, check their
> types, compute carefully, and inspect every result.

## Learning objectives

By the end of this module, students can:

1. **LO1** — Run Python code in notebook cells and scripts, use `print()` and comments, and read common errors.
2. **LO2** — Create variables, name them clearly, and inspect `int`, `float`, `str`, and `bool` values.
3. **LO3** — Use arithmetic, comparison, and logical operators, and convert values with `int()`, `float()`, and `str()`.
4. **LO4** — Index and slice strings, clean text with methods, and format output with f-strings.
5. **LO5** — Store and update many readings in lists and dictionaries.
6. **LO6** — Make decisions with `if` / `elif` / `else` and repeat work with `for` and `while`.
7. **LO7** — Write functions with parameters, defaults, and return values, including a guard for empty input.
8. **LO8** — Combine data structures, conditions, loops, and functions in a sensor-reading summary and connect the ideas to Week 2 data analysis.

## Session map

| Session | Focus | Key activities |
|---|---|---|
| **Session 1** | Values, numbers, Booleans, and text | Notebooks and `print()`; variables and types; arithmetic and casting; comparison/logical operators; string indexing, methods, and f-strings; four checkpoints; Exercise 1 |
| **Session 2** | Collections, decisions, and reusable code | Lists and dictionaries; `if` / `elif` / `else`; `for` and `while`; functions and guard clauses; sensor-reading summary mini-project; Exercises 2–3; assignment briefing |

## Verified reference results

All demo and solution notebooks were executed top to bottom on **Python 3.12.3**
(standard library only; kernel `coursevenv`, `nbclient 0.11.0`, `ipykernel 7.4.0`).
The numbers below appear in the saved notebook outputs and are used consistently in
the lessons, slides, scripts, quiz, and answer key.

| Check | Verified result | Source |
|---|---|---|
| `a = 17`, `b = 5`: `+`, `-`, `*`, `/`, `//`, `%`, `a ** 2` | `22`, `12`, `85`, `3.4`, `3`, `2`, `289` | Demo 1 |
| `2.4 V` across `120 Ω` (`I = V/R`, `P = V×I`) | `0.020 A`, `0.048 W` | Demo 1 |
| `int(3.9)`, `round(3.9)`, `int(-3.9)` | `3`, `4`, `-3` | Demo 1 |
| `"PYTHON"[1:4]`; `len("  Plasma Sensor A  ")` | `"YTH"`; `19` | Demo 1 |
| `f"{12.3456:.2f}"`; cleaned label | `"12.35"`; `"microwave_power_forward"` | Demo 1 |
| `[22.1, 22.4, 22.0, 23.2]`: sum, average | `89.7`, `22.425` (display `22.43`) | Demo 2 |
| Same list after `append(23.5)`: count, sum, average, max | `5`, `113.2`, `22.64`, `23.5` | Demo 2 |
| `pressures = [88.0, 94.5, 101.2, 107.0, 89.5]` | LOW, NORMAL, NORMAL, HIGH, LOW; `1` HIGH | Demo 2 |
| Mini-project `[27.5, 28.0, 29.2, 31.0, 30.3]` | count `5`, min `27.5`, max `31.0`, average `29.20`, status `OK` | Demo 2 |
| Sensitivity: `27.5 → 34.0` in the mini-project | sum `152.5`, average `30.5` (report `30.50`), status `HIGH` | Demo 2 |

Demo compute time was under one second per notebook once the kernel was running
(observed 0.63–0.86 s per demo in fresh build runs; the three solution notebooks took
0.53–0.73 s); kernel start-up adds a few seconds. Reproduce with the commands in `demos/README.md`. The assignment dataset and
its expected output are in `assignment/assignment.md` §5.

## Module contents

| Path | What it is |
|---|---|
| `instructor-guide.md` | Minute-by-minute plans with slide numbers, LO evidence map, teaching notes, answers, troubleshooting |
| `lessons/session-1.md`, `lessons/session-2.md` | Complete written lessons with worked arithmetic and check-your-understanding answers |
| `scripts/video-session-1.md`, `scripts/video-session-2.md` | Video recording scripts with slide timestamps, narration, cues, and word counts |
| `slides/session-1.md`, `slides/session-2.md` | Marp slide decks (25 and 26 slides), shared theme in `slides/theme.css` |
| `slides/assets/` | Original SVG diagrams for string indexing, list indexing, and dictionary anatomy |
| `slides/export/` | Generated HTML and PPTX exports (Marp CLI 4.2.3) |
| `demos/` | Two executed demo notebooks (`week01_demo_1_python_basics.ipynb`, `week01_demo_2_collections_control_flow.ipynb`) and `README.md` |
| `exercises/` | Three student exercise notebooks, fully executed solutions in `solutions/`, and `README.md` |
| `examples/real-world-case-study.md` | Original illustrative case study: a messy bench log to a trusted daily report |
| `quiz/quiz.md`, `quiz/answer-key.md` | 30-point quiz (10 MCQ, 5 short answer, 2 applied/code-trace) and annotated key |
| `assignment/assignment.md`, `assignment/rubric.md` | Sensor-log utility (20 points) and 4-criterion rubric |
| `references.md` | 14 verified, annotated sources plus optional Week 2 preview |

## Setup

Requirements: Python 3.10+ (tested on **Python 3.12.3**) and Jupyter. The lessons,
demos, exercises, and assignment use only the Python standard library; no datasets,
network downloads, or GPU are needed.

```bash
cd modules/week-01-python-foundations
python -m pip install -r requirements.txt
jupyter lab demos/week01_demo_1_python_basics.ipynb
```

Run the notebooks top to bottom in JupyterLab (**Kernel → Restart Kernel and Run All
Cells**). The shipped demo and solution notebooks already contain their executed
outputs, so you can read them without rerunning. The automated build executed them with
`nbclient` and the `coursevenv` kernel; learners do not need `nbclient`.

If the notebook does not see the installed packages, select the kernel from the same
environment where you ran `pip install`, or check `jupyter kernelspec list`. Google
Colab also works: upload the notebook and run all cells.

## Assessment

- **Exercises:** three notebooks, about 95 minutes total, formative with fully executed
  solutions; student copies contain TODOs and zero outputs.
- **Quiz:** 30 points in 30 minutes, individual and closed-book — 10 MCQ (1 pt),
  5 short answer (2 pts), and 2 applied/code-trace problems (5 pts each).
- **Assignment:** **Sensor-log utility** (20 points, about 2 hours, individual), due
  before Week 2 Session 1; rubric criteria are 5 + 5 + 5 + 5 = 20.

## Status

Independently reviewed and **approved** (2026-12-30; see `new_course/review/week-01-quality-review.md`). All review findings are closed. Published in the course repository and on the course portal: https://nainglinwai1.github.io/from_scratch_to_edge_ai/
