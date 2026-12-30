# Week 1 · Session 1 — Video recording script

## Python foundations: values, numbers, and text

| Field | Value |
|---|---|
| **Module** | Week 1 — Python Foundations (From Scratch to Edge AI) |
| **Session** | 1 of 2 — Python basics: values, numbers, strings |
| **Target runtime** | 105 minutes (fits a 90–120 minute slot) |
| **Slide count** | 25 slides (1–25, deck order) |
| **Slide deck source** | `modules/week-01-python-foundations/slides/session-1.md` (Marp Markdown; theme `slides/theme.css`) |
| **Exported deck** | `modules/week-01-python-foundations/slides/export/session-1.html` · `modules/week-01-python-foundations/slides/export/session-1.pptx` |
| **Recording assets** | Slides; string indexing diagram `slides/assets/string-indexing.svg`; demo notebook `demos/week01_demo_1_python_basics.ipynb`; no external data |
| **Presenter** | Lead instructor, on camera (picture-in-picture) with 1080p slide screen-capture |
| **Format** | Recorded lesson: presenter camera + slide narration + live coding in Jupyter + pause-and-attempt student activities; 10-minute break at 0:45 |

**Takeaway sentence (read twice at the open and twice at the close):** “Write code in small, checkable steps: name values clearly, check their types, compute carefully, and inspect every result.”

**Production notes**

- Screen-capture at 1080p (1920 × 1080, 30 fps); slides full-frame with the presenter in a corner picture-in-picture. Cut to a full-screen Jupyter window for the demo cells.
- Cursor highlighting on; point at the value being discussed and annotate the operator table and index diagram; never park the pointer over an equation.
- Caption-friendly delivery: short sentences, steady pace, numbers read in groups (“one hundred twenty-five seconds”, “zero point zero two amps”), explicit units and types (“two point four volts”, “float”, “string”); pause at full stops and never talk over timed pauses.
- Define each term on first spoken use: Python, interpreter, Jupyter notebook, cell, Markdown, string, integer, float, Boolean, variable, type, operator, cast, index, slice, f-string, exception, `ValueError`, `NameError`.
- Do not read slide text verbatim. Explain the “why”; use the worked arithmetic; paraphrase each table while pointing at its row. Run every demo cell live; if an error appears, read it aloud and fix it as a teaching moment.
- Canonical numbers only, exactly as executed in `demos/week01_demo_1_python_basics.ipynb`: 17 and 5 give 22, 12, 85, 3.4, 3, 2, and `17 ** 2 = 289`; 2 + 3 * 4 = 14 and (2 + 3) * 4 = 20; 125 s = 2 min 5 s; 2.4 V / 120 ohm = 0.02 A and 2.4 V × 0.02 A = 0.048 W; `int(3.9) = 3`, `round(3.9) = 4`, `int(-3.9) = -3`; `"PYTHON"[1:4] = "YTH"`; `len("  Plasma Sensor A  ") = 19`; `f"{12.3456:.2f}" = "12.35"`; clean label `"microwave_power_forward"`.
- `[PAUSE]` cues are real silent holds; keep the slide or timer card up and do not fill the silence. Timestamps are targets for a live-recorded session: the scripted spoken narration (3,404 words) covers the core explanations, while timed pauses, live coding, student checkpoints, and the break occupy the rest; do not pad the narration to fill time.

---

## Run of show

| Timestamp range | Slide number(s) | Segment title | Mode |
|---|---|---|---|
| 0:00–0:06 | 1–3 | Welcome, roadmap, and session goals | presenter camera + slide narration |
| 0:06–0:16:30 | 4–6 | Notebooks, `print()`, comments, syntax, and errors | slide narration + live Jupyter |
| 0:16:30–0:32 | 7–10 | Variables, data types, naming, and Checkpoint 1 | slide narration + student activity |
| 0:32–0:45 | 11–13 | Arithmetic, order of operations, and casting | slide narration + live Jupyter |
| 0:45–0:55 | — | Break | break |
| 0:55–1:16 | 14–18 | Checkpoint 2, comparison and logical operators, alarm logic, Checkpoint 3 | student activity + slide narration |
| 1:16–1:37 | 19–23 | Strings, methods, f-strings, worked label, Checkpoint 4 | slide narration + live Jupyter + student activity |
| 1:37–1:45 | 24–25 | Misconceptions, summary, homework, and Session 2 preview | presenter camera + slide narration |

**Timing notes.** Timestamps match the deck’s speaker notes and the session plan: roadmap 0:00–0:06; code and syntax 0:06–0:16:30; variables and types 0:16:30–0:32 (Checkpoint 1: 0:28–0:32); numbers and casting 0:32–0:45; break 0:45–0:55; Booleans 0:55–1:16 (Checkpoint 2: 0:55–1:00; Checkpoint 3: 1:12:30–1:16); strings 1:16–1:37 (Checkpoint 4: 1:33–1:37); wrap-up 1:37–1:45. The spoken `[SAY]` lines total 3,404 words — roughly 24 minutes of continuous speech at 140 words per minute — by design: the remaining time is for `[DO]` actions, silent `[PAUSE]` time, student work, answer discussion, and the break, not continuous talk.

---

## Detailed script

**[0:00–0:01:30] Slide 1 — Python foundations: values, numbers, and text**

[ON SCREEN] Title slide; session line; takeaway box.

[SAY] Welcome to Week 1 of From Scratch to Edge AI. No previous programming is assumed. Over twelve weeks you will go from your first line of Python to a small vision application running on the LicheeRV Nano board. Today and in Session 2 we build the foundation everything else stands on. Here is the sentence that guides both sessions. “Write code in small, checkable steps: name values clearly, check their types, compute carefully, and inspect every result.” Let me say it again. “Write code in small, checkable steps: name values clearly, check their types, compute carefully, and inspect every result.” Today you will run code, store values in variables, work with numbers and types, make comparisons, and clean and format text. No board is needed; a laptop and a notebook are enough.

[DO] Read the takeaway twice; cut to presenter camera; then bring up the notebook window beside the slides.

[TRANSITION] Let’s see where this session sits on the road to the board.

**[0:01:30–0:03:30] Slide 2 — Where Week 1 sits: from first line to edge AI**

[ON SCREEN] Roadmap table from Week 1 Session 1 through Weeks 9–12; Session 1 row highlighted.

[SAY] Read the table as a path, not a list. Right now, in Session 1, we answer a small question: how does Python store and show one value? Later in Session 2 we answer a bigger one: how do we handle many readings and decisions? Week 2 scales that up with NumPy arrays, pandas DataFrames, and Matplotlib charts. Weeks 4 to 6 train neural networks, including convolutional networks for images. Weeks 9 to 12 compile and run a model on the board. Notice that Python is the working language the whole way: the labs, the tools, and the final project all use it. The habits we build today — clear names, checking types, inspecting output — are what make the later weeks manageable.

[DO] Point to Week 1, then Week 2, then the Weeks 9–12 row; circle “Python foundations”.

[TRANSITION] Here is what you will be able to do by the end of today.

**[0:03:30–0:06:00] Slide 3 — Session 1 at a glance**

[ON SCREEN] LO1–LO4; agenda line with break at 0:45.

[SAY] Four outcomes for today. First, run code in notebook cells, use `print()` and comments, and read common errors. Second, create variables, name them clearly, and inspect the four basic types: integer, float, string, and Boolean. Third, use arithmetic, comparison, and logical operators, and convert values with `int()`, `float()`, and `str()`. Fourth, index and slice strings, clean them with methods, and format output with f-strings. Here is the shape of the session. We start with running code and syntax; then variables and types; then numbers and casting. The break is at 0:45 for ten minutes. After the break we cover Booleans, then strings and f-strings, and finish with wrap-up. There are four short checkpoints: at 0:28, 0:55, 1:12:30, and 1:33. They are low-stakes: predict first, then check.

[DO] Walk the objectives; hold on “break at 0:45”; list the four checkpoint times.

[TRANSITION] First, how does a notebook actually run code?

**[0:06:00–0:10:00] Slide 4 — Running Python: notebooks and cells**

[ON SCREEN] Markdown vs code cells; Shift + Enter; execution order; script vs notebook; first code cell and output.

[SAY] Open the demo notebook now: `demos/week01_demo_1_python_basics.ipynb`. A Jupyter notebook is a list of cells. Markdown cells, like the one with the title above, hold notes; code cells hold Python. Click a code cell and press Shift + Enter; the code runs and the output appears below. One subtle point: cells run in the order you execute them, not always from top to bottom. If you skip the cell that created a variable, a later cell raises a NameError. When results look strange, use Restart and Run All so the notebook runs cleanly from the top. A Python script is different: it is a plain text file ending in `.py`, and the interpreter reads it from top to bottom. Run this first cell with me. You should see “Hello, Python!”, “I am learning programming.”, and 5.

[DO] Run the first demo cell live. Point out the Markdown label above and the `In [1]:` prompt. Deliberately show what happens if you run the second print cell before the first: NameError. Then Restart & Run All.

[PAUSE 30 s] Students open the notebook and run the first cell.

[TRANSITION] `print()` showed three lines; let’s look more closely at how it prints.

**[0:10:00–0:13:00] Slide 5 — Your first program: print()**

[ON SCREEN] `print()` rules; code block with four prints; output block; note that `print()` returns nothing.

[SAY] `print()` displays values in the output area. Text must be in quotes; numbers are not. If you pass several values separated by commas, `print()` puts a space between them, and `sep=` changes that separator. Look at the four lines: the first prints text; the second computes 2 plus 3 before printing, so it shows 5; the third prints three values with spaces; the fourth uses a vertical bar separator. One small prediction before we move on. What would `print("2" + "3")` show? … It shows 23, not 5, because both operands are strings and plus joins them. That is a preview of why types matter. Also note that `print()` shows a value; it does not hand a value back to your program. We will make that distinction precise with `return` in Session 2.

[DO] Run the demo cell; change `sep=" | "` to `sep=", "` and rerun; show `print("2" + "3")` in a scratch cell.

[TRANSITION] Code that runs is good; code that fails is how we learn to read errors.

**[0:13:00–0:16:30] Slide 6 — Comments, syntax, and error messages**

[ON SCREEN] Comments `#`; indentation and case sensitivity; error table; annotated code example.

[SAY] A comment starts with a hash symbol; Python ignores it. Comments explain why a choice was made, not what the next line obviously does. Indentation matters: Python uses four spaces to mark a block, such as the body of an `if`. Names are case-sensitive: `Temp` and `temp` are different variables. Now the errors. A `SyntaxError` usually means a missing quote, bracket, or colon. A `NameError` means you used a name before creating it — often because you ran cells out of order or misspelled the name. An `IndentationError` means a block is not indented consistently. Here is the habit: read the last line of the error message first; it names the problem, and the line number points to where to look. Let’s break the example on purpose.

[DO] Remove the indentation before `print("Warm")` and run: show IndentationError. Fix it. Misspell `temperature_c` in the print and run: show NameError. Fix it. Highlight the last line of each error.

[PAUSE 30 s] Students reproduce one IndentationError and one NameError in their own notebook.

[TRANSITION] Errors out of the way; now give values names.

**[0:16:30–0:20:30] Slide 7 — Variables: names for values**

[ON SCREEN] Assignment `=`; label-to-value model; four variables printed; `sample_count` increment; callout.

[SAY] A variable is a name that refers to a value. The equals sign assigns: the value on the right is attached to the name on the left. Think of a sticky note: the name is the label, the value is what the note points to. Run the cell: `student_name` holds “Alex”, `age` holds 21, `height_m` holds 1.72, and `is_enrolled` holds `True`. Then `sample_count` starts at 3, and `sample_count = sample_count + 1` reads the old value 3, adds 1, and stores 4 back under the same name. Quick check: if `x = 5`, then `x = x + 2`, what is `x`? … Seven. Notice that `=` is not a question; it is an instruction to store. The question “are these equal?” uses two equals signs, which we will meet after the break.

[DO] Run the cell. Change `sample_count` to 10 and rerun; ask the class for `x = 5; x = x + 2`.

[TRANSITION] Every value has a type; let’s inspect them.

**[0:20:30–0:25:00] Slide 8 — Data types: int, float, str, bool**

[ON SCREEN] Type table; `type()`, `type(...).__name__`, `isinstance()`; note about lists/dicts.

[SAY] Four basic types cover most of today. An integer, `int`, is a whole number such as 21 or minus 4. A float, `float`, has a decimal point such as 1.72 or 3.0. A string, `str`, stores text in quotes; the quotes are syntax, not part of the stored text. A Boolean, `bool`, is `True` or `False`. Notice the capital letters on `True` and `False`. Every value has a type. `type(value)` prints the class; `type(value).__name__` gives just the name; `isinstance(value, int)` asks a yes-or-no question, which is useful inside conditions. Predict the type of `"42"` versus `42`: the first is a string, the second an int. Quotes change the type. Also, 3.0 is a float even though it is a whole number. Lists and dictionaries, which hold many values, are Session 2.

[DO] Run the demo cell. Run `print(type("42"), type(42))`. Ask for the type of `3.0` and `True`.

[PAUSE 30 s] Students write the four variable types from the slide’s examples in their notes.

[TRANSITION] Before we create more variables, what makes a good name?

**[0:25:00–0:28:00] Slide 9 — Naming variables and assigning several values**

[ON SCREEN] `snake_case` rules; good vs poor names; units in names; multiple assignment example.

[SAY] Use `snake_case`: lowercase letters, digits, and underscores, starting with a letter or underscore. Names are case-sensitive, and keywords such as `if`, `for`, and `class` are reserved. Descriptive names beat short cryptic ones: `pressure_kpa` says what the number is and which unit it uses; `x1` does not. When units matter, put them in the name: `temperature_c`, `pressure_kpa`, `height_m`. This prevents the classic bug of adding Celsius to Fahrenheit or treating seconds as minutes. You can also assign several variables in one line: `width, height = 640, 480`. Read that as “assign both at once”; Python unpacks the two values in order. One warning: avoid names that shadow built-in functions such as `list`, `sum`, or `str`; later code that calls those functions will fail in confusing ways. Spend thirty seconds renaming `x1` and `d` for a temperature and a distance.

[DO] Run the multiple-assignment example. Ask pairs for better names for `x1` and `d`; collect two suggestions.

[PAUSE 30 s] Pairs propose names; take two examples.

[TRANSITION] Time to try it yourself with Checkpoint 1.

**[0:28:00–0:32:00] Slide 10 — Checkpoint 1 — variables and types**

[ON SCREEN] Three prompts; timer card “3:00 — Checkpoint 1”.

[SAY] Three minutes on your own. Task one: create `my_name` as a string, `study_week` as the integer 1, `room_temperature_c` as a float, and `have_used_python_before` as a Boolean. Print each value and its type. Task two: predict the type of 3.0, of the string “3”, of `True`, and of 3 divided by 2. Task three: what does `print(type(3 / 2))` display? Work in a scratch cell or on paper; no need to submit this one.

[PAUSE 3:00] Timer card with the three prompts; walk the room (or hold silence in a recording). Do not narrate over the pause.

[REVEAL] Answers: 1) for example `my_name = "Alex"`, `study_week = 1`, `room_temperature_c = 23.5`, `have_used_python_before = False`; the types are `str`, `int`, `float`, `bool`. 2) `float`, `str`, `bool`, `float`. 3) `<class 'float'>`.

[SAY] Check your work. Task one should print four lines, one per variable, each with the type name. In task two, 3.0 is a float, the quoted “3” is a string, `True` is a Boolean, and 3 divided by 2 is a float. That last one is the common trap: both 3 and 2 are integers, but the division operator always returns a float, so task three displays `<class 'float'>`. If you missed it, that is exactly why we check types.

[DO] Reveal the answers; ask for a show of hands on the 3 / 2 trap; correct it.

[TRANSITION] Numbers have more operators than plus and divide.

**[0:32:00–0:36:00] Slide 11 — Numbers: arithmetic operators**

[ON SCREEN] Seven-row operator table with 17 and 5 examples; note about `/` vs `//`.

[SAY] Here are the seven arithmetic operators, all with 17 and 5. Addition gives 22; subtraction 12; multiplication 85; true division 3.4; floor division 3; remainder 2; and 17 squared is 289. Before I run it, predict `17 / 5` and `17 // 5`. … True division gives 3.4, a float; floor division gives 3, the largest whole number of groups of 5 inside 17. The remainder is 2, which is 17 minus 15. One caution: the power operator is two asterisks, not the caret symbol. In Python, the caret is a bitwise operation and is not what you want for powers. And remember: `/` always returns a float, even when the division is exact — 9 divided by 3 is 3.0 — while `//` and `%` work in whole-number steps.

[DO] Run the demo cell; cover the result column and ask for predictions; reveal one row at a time. Write `**` on the board next to `^` and cross out `^`.

[TRANSITION] Which operator runs first when there are several?

**[0:36:00–0:40:00] Slide 12 — Order of operations and the modulo operator**

[ON SCREEN] Precedence rule; 2 + 3 * 4 and (2 + 3) * 4; 125 seconds example; Ohm’s law arithmetic; callout.

[SAY] Precedence runs from parentheses, to power, to multiplication, division, floor division, and remainder, then addition and subtraction. So 2 plus 3 times 4 is 14, not 20; parentheses override that and give 20. The modulo operator is more useful than it looks. Take 125 seconds. How many whole minutes? 125 floor-divided by 60 is 2. What is left over? 125 modulo 60 is 5, so 125 seconds is 2 minutes 5 seconds. That is the general pattern: `//` answers “how many whole groups?” and `%` answers “what is left over?”. Earlier we had a sensor reporting 2.4 volts across 120 ohms. Current is 2.4 divided by 120, which is 0.02 amps. Power is 2.4 times 0.02, which is 0.048 watts. We will format those numbers in a moment. Quick check: what are 100 floor-divided by 60 and 100 modulo 60? … One and 40.

[DO] Run the demo cell. Ask for 100 // 60 and 100 % 60; write the Ohm’s law triangle on the board.

[PAUSE 30 s] Students compute 100 // 60 and 100 % 60; reveal 1 and 40.

[TRANSITION] Sensor values often arrive as text. How do we convert them?

**[0:40:00–0:45:00] Slide 13 — Type conversion (casting)**

[ON SCREEN] Conversion functions; code with `float("12.5")`, `int("4")`, `str(4) + " channels"`, `int(3.9)`; ValueError example; callout.

[SAY] Values arrive as text all the time: from a file, a web form, or a CSV line. Convert with `float()`, `int()`, `str()`, or `bool()`. `voltage_text = "12.5"` becomes the float 12.5; `int("4")` becomes 4; and `str(4) + " channels"` produces “4 channels”. Now the important trap: `int(3.9)` returns 3, not 4. It truncates toward zero; it does not round. `round(3.9)` returns 4, and `int(-3.9)` returns minus 3. Next, units in the text. `float("2.4 V")` raises a `ValueError` because the text must look like a number; strip the unit first. And `"4" + 4` raises a `TypeError`; convert one side so both are numbers or both are strings. Run the cell and read the error message with me. Then take ten minutes: we return at 0:55 and start with a predict-and-run checkpoint.

[DO] Run the demo cell, including the caught ValueError. Show `"4" + 4` raising TypeError in a scratch cell. Announce the break at 0:45.

[PAUSE 30 s] Students run `"4" + 4` and read the TypeError; then break.

---

[BREAK — 10 minutes]

[ON SCREEN — during the break] “Break — we return at 0:55” card, 10:00 countdown, two prompts: “1. What does `int(3.9)` return? 2. Why is `9 / 3` a float?” Week 1 takeaway at the bottom; low music.

[DO] Stop lecture capture and keep the break card running; resume recording at 0:55.

[RE-ENTRY] “Welcome back. We stopped on casting; now let’s predict some outputs.”

[TRANSITION] Continue at Slide 14 at 0:55.

---

**[0:55:00–1:00:00] Slide 14 — Checkpoint 2 — predict and run**

[ON SCREEN] Six `print()` lines: `10 // 3`, `10 % 3`, `int(3.9)`, `float("2.4") * 2`, `str(7) + "7"`, `9 / 3`; timer card “4:00”.

[SAY] Four minutes. Predict all six outputs before you run anything. Write them down: floor division, remainder, truncation, float conversion times two, string concatenation, and a division. Then run the cell and compare.

[PAUSE 2:30] Students write six predictions; timer card.

[REVEAL] Answers, in order: `3`, `1`, `3`, `4.8`, `77`, `3.0`.

[SAY] Compare your line with the answers. 10 floor-divided by 3 is 3; 10 modulo 3 is 1; `int(3.9)` is 3; 2.4 times 2 is 4.8; `str(7)` is “7”, so “7” plus “7” is “77”; and 9 divided by 3 is 3.0 because true division always returns a float. Two of these caused trouble earlier: `int(3.9)` truncating, and 9 divided by 3 producing a float. If you got all six, you are ready for comparisons.

[DO] Reveal answers one at a time; run the cell live; ask which prediction surprised them.

[TRANSITION] Comparisons turn numbers into Booleans.

**[1:00:00–1:04:00] Slide 15 — Comparison operators**

[ON SCREEN] Six-row comparison table with examples and results; `=` vs `==` note.

[SAY] Comparison operators produce a Boolean: `True` or `False`. Double equals asks “are these equal?”; exclamation plus equals asks “are these not equal?”; the four inequalities compare order. A single equals assigns; a double equals compares. If you write `if x = 5`, Python raises a SyntaxError because assignment is not an expression you can test in a condition. Test the examples with me: 98.5 equals 98.5 is True; 98.5 is not equal to 98.5 is False; 98.5 greater than 95 is True; 35.0 greater than or equal to 35 is True because equality counts. One floating-point caveat: 0.1 plus 0.2 is not exactly 0.3 in binary, so `0.1 + 0.2 == 0.3` is False. For sensor thresholds like “at least 35” the comparison works as expected; format only for display.

[DO] Run the demo cell. Ask students to predict each result. Show `0.1 + 0.2` and the False comparison, then `round(0.1 + 0.2, 2) == 0.3`.

[PAUSE 30 s] Students write the six results; compare.

[TRANSITION] One comparison gives one Boolean; logical operators combine several.

**[1:04:00–1:08:30] Slide 16 — Logical operators: and, or, not**

[ON SCREEN] `and` / `or` / `not` table; precedence; truthiness note; two-line code example.

[SAY] `and` is true when both sides are true. `or` is true when at least one side is true. `not` flips a Boolean. Read the first example: 98.5 is greater than 95, and 24.0 is less than 30; both are true, so the combination is True. The second: 98.5 is greater than 105 is False, and 24.0 is at least 35 is False, so `or` gives False. The third: 24.0 is greater than 30 is False, so `not` of it is True. Precedence is `not`, then `and`, then `or`; parentheses are your friend when a reader might hesitate. One subtlety: Python treats empty values such as 0, an empty string, and `None` as falsy, while non-empty strings and nonzero numbers are truthy. So `bool("0")` is True, even though the text looks like zero. When you read a flag from text, compare it explicitly. Quick translation: how would you write “pressure is above 105 or temperature is at least 35”? We are about to use that exact rule.

[DO] Run the demo cell. Show `bool("0")`, `bool("")`, `bool(0)`. Ask the class to dictate the alarm expression; write it on the board.

[PAUSE 30 s] Students translate the alarm rule into an expression.

[TRANSITION] Let’s apply it to three sensor situations.

**[1:08:30–1:12:30] Slide 17 — Worked example: a sensor alarm condition**

[ON SCREEN] Rule; three-row table; code with pressure 107.0 and temperature 24.0; boundary note.

[SAY] The rule is: alarm when pressure is above 105 kilopascals, or temperature is at least 35 degrees Celsius. Evaluate the three cases with me. First, 98.5 kilopascals and 24 degrees: 98.5 > 105 is False; 24 >= 35 is False; False or False is False, so no alarm. Second, 107.0 and 24: 107 > 105 is True; `or` is already True, so the alarm is raised regardless of temperature. Third, 98.5 and 36: the pressure test is False, but 36 >= 35 is True, so the alarm is raised. Look at the boundary: it is greater-than-or-equal to 35, so 35.0 triggers the alarm while 34.9 does not. That choice is a design decision, not a detail; with a strict greater-than, 35.0 would be silent. In Session 2 you will use the same boundary thinking to classify pressure readings into LOW, NORMAL, and HIGH.

[DO] Run the demo cell; evaluate each row on the board; underline `>= 35`.

[TRANSITION] Checkpoint 3: evaluate five expressions.

**[1:12:30–1:16:00] Slide 18 — Checkpoint 3 — evaluate Boolean expressions**

[ON SCREEN] Five `print()` expressions; timer card “3:00”.

[SAY] Three minutes: predict True or False for each of the five lines, then run the cell. Work top to bottom and write each answer before running.

[PAUSE 2:00] Students work; timer card.

[REVEAL] Answers, in order: `False`, `True`, `False`, `False`, `True`.

[SAY] Check them. The first is False because 3 < 2 is false. The second is True because 10 > 5 is true, so `or` is satisfied. The third: 4 equals 4 is True, so `not` makes it False. The fourth: 7 is not equal to 7 is False. The fifth: 2 plus 2 equals 4 is True, and 10 modulo 3 is 1, so 1 equals 1 is True; True and True is True. If one surprised you, revisit that operator in the lesson. Next we move from text we print to text we manipulate.

[DO] Reveal answers one by one; run the cell; ask a student to explain the fifth.

[TRANSITION] Strings are sequences of characters, and we can pick them apart.

**[1:16:00–1:21:00] Slide 19 — Strings: indexing and slicing**

[ON SCREEN] String indexing diagram (`assets/string-indexing.svg`); four bullets with index/slice facts.

[SAY] Look at the diagram. The word PYTHON has six characters. Positive indexes run from 0 to 5 above the boxes; negative indexes run from minus 6 on the left to minus 1 on the right. So `word[0]` is P, `word[-1]` is N, and `word[1:4]` selects indexes 1, 2, and 3 — Y, T, H — giving “YTH”. The start index is included and the end index is excluded; that is the rule for slices in Python, and it matches the same rule we will use for lists. `word[:3]` starts at the beginning and stops before 3, giving “PYT”; `word[3:]` runs to the end, giving “HON”. `len(word)` is 6. One caution: `word[6]` raises an IndexError because the valid indexes are 0 through 5. A slice that runs past the end, such as `word[2:100]`, simply stops at the end and does not error. Quick check: what is “SENSOR-042” sliced from index 7 onward? … “042”. The characters at indexes 0 through 6 are “SENSOR-”.

[DO] Run the demo cell. Ask for word[:3], word[3:], and "SENSOR-042"[7:]. Show word[6] raising IndexError in a scratch cell, then fix it.

[PAUSE 30 s] Students write word[:3] and word[3:]; reveal.

[TRANSITION] Indexing picks characters; string methods clean whole strings.

**[1:21:00–1:25:00] Slide 20 — String methods: clean and split text**

[ON SCREEN] Immutability note; method list; code with `repr`, `strip`, `lower`, `len`, `replace`, `split` and comments.

[SAY] Strings are immutable: methods return a new string and leave the original unchanged. `strip()` removes whitespace from both ends; `lower()` and `upper()` change case; `replace(old, new)` substitutes text; `split(separator)` returns a list of pieces. We wrap some results in `repr()` so you can see the quotes and spaces; without it, a stripped string can look identical to the original. Look at the length: the original has two leading and two trailing spaces, so `len` is 19; the stripped string has 15 characters. You can chain methods: `device_name.strip().replace("A", "B")` first strips, then replaces on that result. Notice the original variable is unchanged unless you assign the result back to it. `split(",")` turns “sensor-01,2.4,ok” into a list of three strings. That is our first real list, which Session 2 builds on: convert the middle piece to a float and you have a reading. Ask yourself: if `device_name` had a name that itself contains the letter A, what would replace do? It replaces every A; choose your methods carefully.

[DO] Run the demo cell. Change `"A"` to `"SENSOR"` and rerun. Show `device_name` is still the original after the chain.

[PAUSE 30 s] Students check len(device_name) and len(device_name.strip()).

[TRANSITION] Clean strings are useful; formatted strings make results readable.

**[1:25:00–1:29:00] Slide 21 — Formatted output with f-strings**

[ON SCREEN] f-string rules; code with four formatted prints; output block; note about display vs stored value.

[SAY] An f-string puts an `f` before the opening quote and lets you place values inside braces. After a colon you can write a format specifier. `.2f` displays two digits after the decimal point, so 12.3456 becomes 12.35. The comma adds thousands separators, so 1234.5 becomes 1,234.5. The less-than-six pads on the right to width six, giving “Mina” followed by two spaces inside brackets. And the last line shows the raw value: 12.3456. Formatting is a display choice; the stored float is unchanged. Quick predictions: what is `f"{9.876:.2f}"`? … 9.88. What is `f"{'OK':<6}|"`? … “OK” followed by four spaces and a bar. In the demo you will also see `.0f`, which displays 12.3456 as 12. These specs are what make the sensor reports line up.

[DO] Run the demo cell. Change `.2f` to `.3f` and rerun to show 12.346. Ask for the two predictions.

[PAUSE 30 s] Students predict f"{9.876:.2f}" and f"{'OK':<6}|"; reveal.

[TRANSITION] Now chain cleaning and formatting on a real label.

**[1:29:00–1:33:00] Slide 22 — Worked example: clean and report a label**

[ON SCREEN] Raw label; chained expression; output block; two bullets on order; note about assignment and Week 2.

[SAY] The raw label is “  Microwave Power Forward  ” with stray spaces and title case. We want a clean identifier: lowercase, no stray spaces, words joined by underscores. The expression reads left to right: strip removes the outer spaces, lower converts to lowercase, and replace turns each space into an underscore. The result is “microwave_power_forward”. Then an f-string places it inside a sentence. Why strip before replace? If you replaced spaces first, the leading and trailing spaces would become underscores too, and stripping afterward would not remove them; the order matters. Also, the original variable is unchanged; we stored the result in `clean_label`. You will use this exact pattern twice more: in the Week 1 assignment, where messy labels must become clean keys, and in Week 2, where column names need consistent lowercase identifiers. Ask: what would happen with two spaces in the middle? You would get two underscores; for this data the labels have single internal spaces.

[DO] Run the demo cell. In a scratch cell, show the wrong order: raw_label.replace(" ", "_").lower().strip() to reveal leading underscores.

[PAUSE 30 s] Students predict the wrong-order result; reveal `__microwave_power_forward__`.

[TRANSITION] Checkpoint 4: your turn to clean and format.

**[1:33:00–1:37:00] Slide 23 — Checkpoint 4 — clean and format**

[ON SCREEN] Three prompts with `raw = "  Gas Pressure  "`, `reading = 98.456`, `code = "SENSOR-042"`; timer card “3:00”.

[SAY] Three minutes. Task one: use one chained expression on `raw` to produce `gas_pressure`. Task two: print `Reading: 98.46 kPa` using an f-string with two decimals. Task three: for `code`, print the first six characters and the last three.

[PAUSE 2:00] Students work; timer card.

[REVEAL] Answers: `raw.strip().lower().replace(" ", "_")`; `print(f"Reading: {reading:.2f} kPa")`; `code[:6]` gives `SENSOR` and `code[-3:]` gives `042`.

[SAY] Compare. For task one, strip, lower, then replace spaces with underscores. For task two, f-string with `.2f`. For task three, `code[:6]` gives “SENSOR” and `code[-3:]` gives “042”. Common slips: replacing before stripping, forgetting the `f` before the quote, and using `.3f` by habit. If your output matches all three, you have every Session 1 skill.

[DO] Reveal answers; run the reference cell; ask students to show their output.

[TRANSITION] Before we wrap up, let’s clear up the myths that cause the most bugs.

**[1:37:00–1:41:00] Slide 24 — Common misconceptions**

[ON SCREEN] Six-row myth/reality table.

[SAY] Read each myth and correct it in your head before I reveal the reality. One: equals and double equals do different jobs; the single one stores, the double one compares. Two: `int(3.9)` truncates to 3; use `round(3.9)` to get 4. Three: a string plus an integer raises TypeError; convert one side, so `int("4") + 4` is 8, or `"4" + str(4)` is “44”. Four: division always returns a float; 4 divided by 2 is 2.0. Five: indexing starts at 0, and the end of a slice is excluded, so index 1 is the second character and `word[1:4]` has three characters. Six: strings are immutable; methods return new strings. Assigning the result is what changes what a name points to. These six cover most beginner errors in the exercises and the assignment.

[DO] Reveal each reality after asking for a correction; point to the exact examples.

[TRANSITION] Let’s close with the summary and your homework.

**[1:41:00–1:45:00] Slide 25 — Summary, homework, and Session 2**

[ON SCREEN] Today summary; homework list; Session 2 preview; exit ticket prompt; takeaway box.

[SAY] Today you ran code in notebook cells, stored values in variables, inspected types, used arithmetic, comparison, and logical operators, converted between types, and cleaned and formatted strings. Before Session 2, complete Exercise 1, about twenty-five minutes, and read the first five references. Check that Python 3.12 and Jupyter run on your machine; if installation gives trouble, bring the error message to the start of Session 2. Next time we store many readings in lists and dictionaries, make decisions with if and elif, repeat work with loops, and write functions that return values. Then we build the sensor-reading summary mini-project together. Before you leave, write your exit ticket in one line: an f-string that prints your name and Week 1. For example, `print(f"Alex — Week 1")`. Here is the Week 1 takeaway, twice. “Write code in small, checkable steps: name values clearly, check their types, compute carefully, and inspect every result.” Again: “Write code in small, checkable steps: name values clearly, check their types, compute carefully, and inspect every result.”

[DO] Show the exit-ticket card; read the takeaway twice; end card: “Week 1 · Session 2 — Collections, decisions, and reusable code.”

[TRANSITION] End of Session 1. Next time, lists and dictionaries, conditions, loops, functions, and the sensor summary.
