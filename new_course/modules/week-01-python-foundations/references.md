# Week 1 References — Python Foundations

This list supports both sessions of Week 1 and the bridge to Week 2. Section (a) covers
the language tutorial in reading order; section (b) is the reference material for
built-in functions, types, and formatting; section (c) covers style conventions; and
section (d) collects floating-point, notebook, and getting-started sources. Every URL
below was opened and returned HTTP 200 on 2026-12-30. The technical pages are pinned to
the Python 3.12 documentation (the module is tested on Python 3.12.3), because
`docs.python.org/3/` tracks the newest release and may describe features beyond the
course stack.

## (a) The Python Tutorial (read in order)

**1. Python Software Foundation.** *The Python Tutorial* (Python 3.12 documentation, 2026). https://docs.python.org/3.12/tutorial/index.html. Accessed 2026-12-30.
Annotation: The entry point for the official tutorial and a map of the chapters used in Weeks 1–2. Start here if you want one authoritative place that covers everything in this module.

**2. Python Software Foundation.** *Using the Python Interpreter* (Python 3.12 documentation, 2026). https://docs.python.org/3.12/tutorial/interpreter.html. Accessed 2026-12-30.
Annotation: Explains how the interpreter runs scripts and interactive sessions, including invocation and exit. Useful background for the difference between a notebook kernel and a `.py` script described in Session 1.

**3. Python Software Foundation.** *An Informal Introduction to Python* (Python 3.12 documentation, 2026). https://docs.python.org/3.12/tutorial/introduction.html. Accessed 2026-12-30.
Annotation: Covers numbers, arithmetic operators (`+`, `-`, `*`, `/`, `//`, `%`, `**`), text and string indexing/slicing, and lists. This is the closest official match to Session 1's core content; compare its index and slice examples with the course's string diagram.

**4. Python Software Foundation.** *More Control Flow Tools* (Python 3.12 documentation, 2026). https://docs.python.org/3.12/tutorial/controlflow.html. Accessed 2026-12-30.
Annotation: The reference for `if` / `elif` / `else`, `for` statements, `range()`, `while` loops, and defining functions with default arguments and `return`. Session 2's conditions, loops, and functions follow the vocabulary and semantics introduced here.

**5. Python Software Foundation.** *Data Structures* (Python 3.12 documentation, 2026). https://docs.python.org/3.12/tutorial/datastructures.html. Accessed 2026-12-30.
Annotation: Detailed coverage of lists (indexing, slicing, `append`, `extend`, `pop`, `remove`, `sort`, `sorted`), tuples, sets, and dictionaries (`keys`, `values`, `items`, `get`, `in`). Use it when you need the exact behavior of a list or dictionary method in Session 2.

**6. Python Software Foundation.** *Errors and Exceptions* (Python 3.12 documentation, 2026). https://docs.python.org/3.12/tutorial/errors.html. Accessed 2026-12-30.
Annotation: Explains syntax errors versus exceptions, the traceback layout, and `try` / `except`. Supports the Session 1 habit of reading the last line of an error and Session 2's guard clauses that raise and catch `ValueError`.

## (b) Language reference and built-in behavior

**7. Python Software Foundation.** *Built-in Functions* (Python 3.12 documentation, 2026). https://docs.python.org/3.12/library/functions.html. Accessed 2026-12-30.
Annotation: Authoritative reference for the functions used throughout the module: `print`, `len`, `type`, `isinstance`, `int`, `float`, `str`, `bool`, `round`, `sum`, `min`, `max`, `sorted`, and `range`. Check here for default arguments and return values (for example, that `int()` truncates and `sorted()` returns a new list).

**8. Python Software Foundation.** *Built-in Types* (Python 3.12 documentation, 2026). https://docs.python.org/3.12/library/stdtypes.html. Accessed 2026-12-30.
Annotation: The complete reference for numeric types, text sequences (`str` methods such as `strip`, `lower`, `upper`, `replace`, `split`), lists, dictionaries, and truth-value testing. Use the section headings to jump directly to a method or operator.

**9. Python Software Foundation.** *String — Format String Syntax and Format Specification Mini-Language* (Python 3.12 documentation, 2026). https://docs.python.org/3.12/library/string.html. Accessed 2026-12-30.
Annotation: Documents the format specifiers used with f-strings: precision (`.2f`), thousands separators (`,`), alignment and width (`<6`), and numeric types. Read the mini-language table when you need a display format beyond the four shown in Session 1.

## (c) Style and documentation conventions

**10. van Rossum, G., Warsaw, B., & Coghlan, A.** *PEP 8 — Style Guide for Python Code* (Python Enhancement Proposal 8). https://peps.python.org/pep-0008/. Accessed 2026-12-30.
Annotation: The community style guide behind the course's naming and layout rules: `snake_case` for variables and functions, four-space indentation, imports at the top, and readable line lengths. Not every rule is enforced in Week 1, but the naming and indentation guidance is.

**11. Goodger, D., & van Rossum, G.** *PEP 257 — Docstring Conventions* (Python Enhancement Proposal 257). https://peps.python.org/pep-0257/. Accessed 2026-12-30.
Annotation: Explains docstrings — the triple-quoted strings placed at the start of a module, function, or class. Reading it is recommended for writing clear function documentation; the course does not require docstrings, but a short docstring or comment for each function is good practice.

## (d) Numeric precision, notebooks, and getting started

**12. Python Software Foundation.** *Floating Point Arithmetic: Issues and Limitations* (Python 3.12 documentation, 2026). https://docs.python.org/3.12/tutorial/floatingpoint.html. Accessed 2026-12-30.
Annotation: Explains why `0.1 + 0.2` is not exactly `0.3` and why formatting (for example, `.2f`) is for display. Supports Session 1's floating-point caveat and Session 2's discussion of `22.425` versus its two-decimal display.

**13. Project Jupyter.** *Jupyter Documentation* (Jupyter Documentation, 2026). https://docs.jupyter.org/en/latest/. Accessed 2026-12-30.
Annotation: Entry point to the documentation for notebooks, kernels, and JupyterLab. Useful when a kernel does not see the installed packages, when a notebook must be restarted, or when you need the keyboard shortcuts for running cells.

**14. Python Software Foundation.** *Python For Beginners* (python.org, 2026). https://www.python.org/about/gettingstarted/. Accessed 2026-12-30.
Annotation: Official getting-started page with installation links and beginner resources. Use it if you need to install Python 3.12 on a personal computer or choose an editor before Session 2.

## Optional preview for Week 2

The following are not required for Week 1 but are the next reading after the assignment. They were also checked on 2026-12-30:

- NumPy documentation: https://numpy.org/doc/stable/user/absolute_beginners.html
- pandas documentation: https://pandas.pydata.org/docs/user_guide/10min.html
- Matplotlib documentation: https://matplotlib.org/stable/tutorials/pyplot.html
