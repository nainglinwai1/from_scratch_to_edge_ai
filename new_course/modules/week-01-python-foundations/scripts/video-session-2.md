# Week 1 · Session 2 — Video recording script

## Collections, decisions, and reusable code

| Field | Value |
|---|---|
| **Module** | Week 1 — Python Foundations (From Scratch to Edge AI) |
| **Session** | 2 of 2 — Lists, dictionaries, conditions, loops, functions, mini-project |
| **Target runtime** | 105 minutes (fits a 90–120 minute slot) |
| **Slide count** | 26 slides (1–26, deck order) |
| **Slide deck source** | `modules/week-01-python-foundations/slides/session-2.md` (Marp Markdown; theme `slides/theme.css`) |
| **Exported deck** | `modules/week-01-python-foundations/slides/export/session-2.html` · `modules/week-01-python-foundations/slides/export/session-2.pptx` |
| **Recording assets** | Slides; list indexing diagram `slides/assets/list-indexing.svg`; dictionary diagram `slides/assets/dict-anatomy.svg`; demo notebook `demos/week01_demo_2_collections_control_flow.ipynb`; no external data |
| **Presenter** | Lead instructor, on camera (picture-in-picture) with 1080p slide screen-capture |
| **Format** | Recorded lesson: presenter camera + slide narration + live coding in Jupyter + pause-and-attempt student activities; 10-minute break at 0:45 |

**Takeaway sentence (read twice at the open and twice at the close):** “Write code in small, checkable steps: name values clearly, check their types, compute carefully, and inspect every result.”

**Production notes**

- Screen-capture at 1080p (1920 × 1080, 30 fps); slides full-frame with the presenter in a corner picture-in-picture. Cut to a full-screen Jupyter window for the demo cells.
- Cursor highlighting on; point at the value being discussed and annotate the list and dictionary diagrams; never park the pointer over an equation.
- Caption-friendly delivery: short sentences, steady pace, numbers read in groups (“twenty-two point four two five”, “thirty point four six”), explicit units (“degrees Celsius”, “kilopascals”, “volts”); pause at full stops and never talk over timed pauses.
- Define each term on first spoken use: list, index, slice, mutable, method, alias, dictionary, key, value, key-value pair, `KeyError`, condition, branch, loop, iteration, accumulator, function, parameter, argument, default value, return value, `None`, guard clause, mini-project.
- Do not read slide text verbatim. Explain the “why”; use the worked arithmetic; paraphrase each table while pointing at its row. Run every demo cell live; if an error appears, read it aloud and fix it as a teaching moment.
- Canonical numbers only, exactly as executed in `demos/week01_demo_2_collections_control_flow.ipynb`: `[22.1, 22.4, 22.0, 23.2]` has length 4, sum 89.7, minimum 22.0, maximum 23.2, average 22.425 (displayed as 22.43 at two decimals); after appending 23.5 it has sum 113.2, average 22.64, maximum 23.5; `[2.1, 2.3, 2.2, 2.5]` has average 2.275, and after appending 2.7 the average is 2.36; pressure statuses for `[88.0, 94.5, 101.2, 107.0, 89.5]` are LOW, NORMAL, NORMAL, HIGH, LOW with 1 HIGH reading; `celsius_to_fahrenheit(25) = 77.0`, `calculate_power(12, 0.5) = 6.0`; the mini-project readings `[27.5, 28.0, 29.2, 31.0, 30.3]` have count 5, minimum 27.5, maximum 31.0, sum 146.0, average 29.20, status OK; changing 27.5 to 34.0 gives sum 152.5 and average 30.5, status HIGH.
- `[PAUSE]` cues are real silent holds; keep the slide or timer card up and do not fill the silence. Timestamps are targets for a live-recorded session: the scripted spoken narration (3,755 words) covers the core explanations, while timed pauses, live coding, student checkpoints, and the break occupy the rest; do not pad the narration to fill time.

---

## Run of show

| Timestamp range | Slide number(s) | Segment title | Mode |
|---|---|---|---|
| 0:00–0:06 | 1–3 | Welcome back, roadmap, and session goals | presenter camera + slide narration |
| 0:06–0:34 | 4–10 | Lists, list methods, built-in functions, dictionaries, Checkpoint 1 | slide narration + live Jupyter + student activity |
| 0:34–0:45 | 11–13 | Conditions, worked pressure classifier, Checkpoint 2 | slide narration + live Jupyter + student activity |
| 0:45–0:55 | — | Break | break |
| 0:55–1:10 | 14–17 | `for` loops, `range()`, `while` loops, loop + condition example | slide narration + live Jupyter |
| 1:10–1:25:30 | 18–21 | Functions, parameters and defaults, `print` vs `return`, Checkpoint 3 | slide narration + live Jupyter + student activity |
| 1:25:30–1:37 | 22–24 | Sensor-reading summary mini-project: brief, walkthrough, output checks | student work + live Jupyter |
| 1:37–1:45 | 25–26 | Misconceptions, summary, homework, assignment, Week 2 preview | presenter camera + slide narration |

**Timing notes.** Timestamps match the deck’s speaker notes and the session plan: roadmap 0:00–0:06; lists and dictionaries 0:06–0:34 (Checkpoint 1: 0:29–0:34); conditions 0:34–0:45 (Checkpoint 2: 0:41–0:45); break 0:45–0:55; loops 0:55–1:10; functions 1:10–1:25:30 (Checkpoint 3: 1:21:30–1:25:30); mini-project 1:25:30–1:37; wrap-up 1:37–1:45. The spoken `[SAY]` lines total 3,755 words — roughly 27 minutes of continuous speech at 140 words per minute — by design: the remaining time is for `[DO]` actions, silent `[PAUSE]` time, student work, answer discussion, and the break, not continuous talk.

---

## Detailed script

**[0:00–0:01:30] Slide 1 — Collections, decisions, and reusable code**

[ON SCREEN] Title slide; session line; takeaway box.

[SAY] Welcome back to Week 1. Last session we worked with one value at a time: one variable, one number, one string. Today we handle many readings, make decisions about them, repeat work without writing it again, and package logic into reusable functions. We finish with the sensor-reading summary mini-project, which brings every Week 1 idea together. Here is our takeaway again. “Write code in small, checkable steps: name values clearly, check their types, compute carefully, and inspect every result.” Let me say it again. “Write code in small, checkable steps: name values clearly, check their types, compute carefully, and inspect every result.” No board is needed. By the end you will be ready for the Sensor-log utility assignment and for Week 2’s data analysis.

[DO] Read the takeaway twice; cut to presenter camera; open `demos/week01_demo_2_collections_control_flow.ipynb` beside the slides.

[TRANSITION] Let’s see how today connects to Session 1 and to Week 2.

**[0:01:30–0:03:30] Slide 2 — Where we are: from one value to many readings**

[ON SCREEN] Four-row table: Session 1, Session 2 (now), Week 2, Weeks 3–6; note about the mini-project as bridge.

[SAY] Session 1 answered: how do I store and show one value? Today answers: how do I handle many readings and decisions? The step is natural. A lab does not produce one temperature; it produces a series, and each reading needs a status. Lists hold the series, dictionaries attach labels, conditions choose a status, loops repeat the check, and functions let you reuse the logic. Notice the next row: Week 2 moves to NumPy arrays and pandas DataFrames for larger datasets, with Matplotlib for charts. Today’s mini-project is the bridge. A list of readings becomes a column in a table; a function that computes an average becomes a pandas method; a status rule becomes a filter. The tools change, the thinking stays the same.

[DO] Point to Session 1 → Session 2 → Week 2; underline “many readings” and “decisions”.

[TRANSITION] Here is what you will be able to do today.

**[0:03:30–0:06:00] Slide 3 — Session 2 at a glance**

[ON SCREEN] LO5–LO8; agenda with break at 0:45.

[SAY] Four outcomes. First, store and update many readings in lists and dictionaries. Second, make decisions with if, elif, and else, and repeat work with for and while loops. Third, write functions with parameters, defaults, and return values. Fourth, combine all of it in a sensor-reading summary and connect the ideas to Week 2. Here is the plan. Lists and dictionaries take about twenty-eight minutes, including Checkpoint 1 at 0:29. Conditions take eleven minutes, with Checkpoint 2 at 0:41. The break is at 0:45 for ten minutes. After the break: loops for fifteen minutes, functions for about fifteen and a half minutes with Checkpoint 3 at 1:21:30, then the mini-project from 1:25:30 to 1:37, and wrap-up. The assignment, Sensor-log utility, is due before Week 2 Session 1.

[DO] Walk the objectives; hold on “break at 0:45”; name the three checkpoints.

[TRANSITION] First, how do we put many readings under one name?

**[0:06:00–0:10:00] Slide 4 — Lists: one name, many values**

[ON SCREEN] List definition; mutability; when to use; code with four prints and comments.

[SAY] A list stores several values in order. Instead of four separate variables for four temperatures, we write one name, `temperatures`, pointing to `[22.1, 22.4, 22.0, 23.2]`. Lists are mutable: you can add, remove, and replace items after creation. Order matters, and the same value can appear more than once. Use a list when every item has the same role — for example, readings from one sensor over time, in the order they arrived. Run the cell. Printing the list shows the square brackets and commas. Index zero gives 22.1, index minus one gives 23.2, and `len` gives 4. Compare this with Session 1: a string indexes characters, a list indexes items. The syntax is the same: square brackets and zero-based counting. For five hundred readings, one list plus a loop is far easier to manage than five hundred variables.

[DO] Run the demo cell. Ask: how would you get the second reading? (`temperatures[1]`, 22.4.)

[TRANSITION] Indexing and slicing work just as they did for strings.

**[0:10:00–0:13:30] Slide 5 — Indexing, slicing, and length**

[ON SCREEN] List indexing diagram (`assets/list-indexing.svg`); four bullets on indexes, slice, length, IndexError.

[SAY] Look at the diagram: four boxes, indexes 0 through 3 above, minus 4 through minus 1 below. `temperatures[0]` is 22.1; `temperatures[-1]` is 23.2. The slice `temperatures[1:3]` starts at index 1 and stops before index 3, so it returns a new list containing 22.4 and 22.0. `len(temperatures)` is 4. Quick predictions: what are `temperatures[:2]` and `temperatures[-2:]`? … `[22.1, 22.4]` and `[22.0, 23.2]`. One common error: `temperatures[4]` raises an IndexError because the valid indexes are 0, 1, 2, and 3. `len` is the number of items, not the last index. A slice that runs past the end, such as `temperatures[2:100]`, stops at the end without error. Remember that slicing a list returns a new list; the original is unchanged.

[DO] Run the demo cell. Ask for temperatures[:2] and temperatures[-2:]. Show temperatures[4] raising IndexError in a scratch cell.

[PAUSE 30 s] Students write the two slice predictions; reveal.

[TRANSITION] Reading a list is useful; changing it is where mutability matters.

**[0:13:30–0:17:30] Slide 6 — Changing lists: methods and mutability**

[ON SCREEN] Method bullets; code with append, pop, remove, sort; aliasing callout.

[SAY] Lists have methods that change them. `append(x)` adds one item to the end; `extend([...])` adds several. `pop()` removes and returns the last item; `remove(x)` removes the first matching value. `sort()` sorts the list in place and returns None. Run the cell and follow the list after each step. After appending 23.5, the list has five items. Pop returns 23.5 and leaves four. Remove takes out 22.0. Sort puts the remaining three in ascending order: 22.1, 22.4, 23.2. Now a subtle and important point: assignment does not copy a list. If `b = a`, both names point to the same list, so appending through `b` also changes what `a` sees. That is called aliasing. Use `a.copy()` when you need an independent list. We will see this in the demo’s alias example. Also, `sorted(list)` returns a new sorted list and leaves the original unchanged, unlike `sort()`, which is in place and returns None.

[DO] Run the demo cell. Then run the alias example: `alias = original; alias.append(23.2)` and show `original` changed; show `safe_copy = original.copy()` protects the original.

[PAUSE 30 s] Ask students to predict what print(alias) and print(original) show after the alias append.

[TRANSITION] No loop yet, and Python can already summarise a list.

**[0:17:30–0:21:00] Slide 7 — Built-in functions for lists**

[ON SCREEN] sum/min/max/len bullets; code with count, sum, min, max, average, two-decimal average; callout about appended 23.5.

[SAY] Python provides built-in functions that work on lists of numbers: `sum`, `min`, `max`, and `len`. The average is the sum divided by the count. Run the cell with `[22.1, 22.4, 22.0, 23.2]`. The count is 4; the sum is 89.7; the minimum is 22.0; the maximum is 23.2; the average is 89.7 divided by 4, which is 22.425. The formatted line shows 22.43. Why the difference at the last digit? The stored average is the closest binary float to 22.425, and formatting rounds the stored value; for display, two decimals is what readers want. The raw value is 22.425 for hand calculations. After appending 23.5, the sum becomes 113.2, the average 22.64, and the maximum 23.5. These built-ins are tested and fast; use them instead of writing a custom loop for min, max, or sum. You will still write loops when you need to classify or filter each reading.

[DO] Run the demo cell. Verify 22.1 + 22.4 + 22.0 + 23.2 = 89.7 on the board; ask for the average after appending 23.5.

[PAUSE 30 s] Students compute 113.2 / 5 = 22.64; reveal.

[TRANSITION] Lists work when every item has the same role. What if values have labels?

**[0:21:00–0:25:00] Slide 8 — Dictionaries: labelled values**

[ON SCREEN] Dictionary diagram (`assets/dict-anatomy.svg`); four bullets on keys, access, labeling, insertion order.

[SAY] A dictionary stores key-value pairs. Each key is unique and maps to one value. In the diagram, the key “pressure_kpa” maps to 98.5, “temperature_c” to 24.0, “microwave_power_w” to 450, and “plasma_ignited” to True. Access a value by writing the key in square brackets: `measurement["pressure_kpa"]` gives 98.5. Use a dictionary when each value has a meaningful label and the fields have different units or roles. Compare: a list of these four values would force you to remember that index 2 is power in watts; the dictionary makes that explicit. Keys must be unique; if you assign to an existing key, you replace its value. Dictionaries are mutable, like lists, and keep insertion order in Python 3.7 and later. Ask: which key returns 450? “microwave_power_w”. Which value is a Boolean? `plasma_ignited` is True.

[DO] Run the demo cell. Ask for the key that returns 450 and for the Boolean entry. Point at the diagram’s arrows.

[TRANSITION] How do we add, update, and read entries safely?

**[0:25:00–0:29:00] Slide 9 — Working with dictionaries**

[ON SCREEN] Operation table; code with update, add, read, get default, in check; KeyError callout.

[SAY] Four operations cover most dictionary work. Read with square brackets: `measurement["pressure_kpa"]`. Update an existing key by assigning to it: `measurement["temperature_c"] = 24.5`. Add a new key the same way: `measurement["operator"] = "Mina"`. Read safely with `get`: `measurement.get("flow_rate", "not recorded")` returns the default because the key is missing. The `in` operator checks whether a key exists: `"operator" in measurement` is True. Reading a missing key with square brackets raises a KeyError, which is useful when the key must exist; `get` is useful when it might not. To inspect a dictionary, use `list(measurement.keys())`, `list(measurement.values())`, and `list(measurement.items())`. The items form gives pairs such as `("pressure_kpa", 98.5)`; the next loop section will unpack each pair into a key and a value. Run the cell and confirm the order matches insertion order.

[DO] Run the demo cell. Show `measurement["flow_rate"]` raising KeyError, then `measurement.get("flow_rate", "not recorded")` returning the default.

[PAUSE 30 s] Students predict the output of `"operator" in measurement` and of the get call.

[TRANSITION] Checkpoint 1 combines lists and dictionaries.

**[0:29:00–0:34:00] Slide 10 — Checkpoint 1 — summarize voltage readings**

[ON SCREEN] Four prompts with `voltages = [2.1, 2.3, 2.2, 2.5]`; timer card “5:00”.

[SAY] Five minutes. Given `voltages = [2.1, 2.3, 2.2, 2.5]`: print the first and last readings; append 2.7 and print the list; compute and print the average with two decimals; then create `sensor_info` with keys “sensor”, “unit”, and “readings”, values “voltage_sensor_1”, “V”, and the `voltages` list, and print it.

[PAUSE 4:00] Students work; timer card. Walk the room or hold silence in a recording.

[REVEAL] Answers: first 2.1, last 2.5; after append `[2.1, 2.3, 2.2, 2.5, 2.7]`; average `11.8 / 5 = 2.36 V`; `sensor_info` prints `{'sensor': 'voltage_sensor_1', 'unit': 'V', 'readings': [2.1, 2.3, 2.2, 2.5, 2.7]}`.

[SAY] Compare your output. The first reading is 2.1 and the last is 2.5. After appending 2.7, the list has five items and the sum is 11.8, so the average is 2.36 volts. If you see 2.3600000000000003 when printing the raw float, that is binary floating-point representation; formatting with `.2f` gives 2.36. The dictionary should show the appended list, because `sensor_info["readings"]` refers to the same list object as `voltages`. That is aliasing again: you did not copy the list, so both names see the update. This is fine here — we want the summary to store the readings — but know that it is a shared reference.

[DO] Reveal answers; run the reference cell; ask a student to explain why the dictionary shows five readings.

[TRANSITION] Now that readings are stored, we need decisions: is this reading normal or high?

**[0:34:00–0:38:00] Slide 11 — Conditions: if, elif, else**

[ON SCREEN] Condition rules; code with temperature 31 and three branches; callout about first true branch.

[SAY] Conditions choose which block runs. `if` tests a Boolean expression; if it is true, the indented block runs and the rest of the chain is skipped. `elif` means “else if”: it is tested only when earlier tests were false. `else` handles everything left over. Look at the temperature example: 31 is not at least 35, so the first branch is skipped; 31 is at least 25, so the second branch sets status to “Normal”. Indentation defines each branch body; four spaces is the standard. Order matters. If you put the `>= 25` test first, a temperature of 35 would match it and be labelled Normal, because the first true branch wins. So test the highest or narrowest condition first. Run the demo cell, then check the boundaries: 24.9 is Low, 25.0 is Normal, 35.0 is High. Conditions are the same Boolean expressions from Session 1, now used to select code.

[DO] Run the demo cell including the boundary loop over 20.0, 24.9, 25.0, 31.0, 35.0. Swap the first two branches live to show 35.0 becoming Normal, then restore.

[TRANSITION] Let’s apply conditions to the pressure rule from Session 1’s alarm example.

**[0:38:00–0:41:00] Slide 12 — Worked example: classify a pressure reading**

[ON SCREEN] Pressure rule; code classifying 101.2; boundary table with 89.9, 90.0, 104.9, 105.0.

[SAY] Rule: below 90 kilopascals is LOW; from 90 up to but not including 105 is NORMAL; 105 or above is HIGH. Trace 101.2. Is it less than 90? No. Is it less than 105? Yes, so status is NORMAL. Now the boundary table. 89.9 is less than 90, so LOW. 90.0 is not less than 90, so the first branch is skipped; it is less than 105, so NORMAL. 104.9 is NORMAL. 105.0 is not less than 105, so the else branch makes it HIGH. Notice that the elif does not repeat “greater than or equal to 90”; the first branch already handled everything below 90. That is the same “first true branch wins” logic, and it avoids a redundant condition that could disagree with the first. This exact rule returns in the loop example and in the exercises.

[DO] Run the demo cell; work through the four boundary rows; highlight 105.0 → HIGH.

[PAUSE 30 s] Students predict the status for 90.0 and 105.0; reveal NORMAL and HIGH.

[TRANSITION] Checkpoint 2: classify one reading yourself.

**[0:41:00–0:45:00] Slide 13 — Checkpoint 2 — classify one reading**

[ON SCREEN] Three rules; instruction to set `pressure = 107.0`, print, then test 94.5 and 88.0; timer card “4:00”.

[SAY] Four minutes. Write the if, elif, else classifier for a pressure reading: below 90 is LOW; from 90 to below 105 is NORMAL; 105 or above is HIGH. Set pressure to 107.0, print the formatted line, then test 94.5 and 88.0 by changing the value and rerunning. Also try 105.0 and 90.0 if you have time.

[PAUSE 2:30] Students write and test; timer card.

[REVEAL] Answers: 107.0 → HIGH; 94.5 → NORMAL; 88.0 → LOW; 105.0 → HIGH; 90.0 → NORMAL.

[SAY] Check the boundaries. 107.0 is HIGH; 105.0 is also HIGH because 105 is not less than 105. 94.5 and 90.0 are NORMAL; 88.0 is LOW. Two common slips: writing `<= 105` in the elif, which makes 105.0 NORMAL, and using two separate `if` statements instead of elif, which can reassign a status. If your output matches, take a ten-minute break. When we return at 0:55, we will apply this classifier to a whole list with a loop.

[DO] Reveal and run the reference cell; announce the break.

---

[BREAK — 10 minutes]

[ON SCREEN — during the break] “Break — we return at 0:55” card, 10:00 countdown, two prompts: “1. How would you classify five readings without copying the if block? 2. What does a list method return: None or a new list?” Week 1 takeaway at the bottom; low music.

[DO] Stop lecture capture and keep the break card running; resume recording at 0:55.

[RE-ENTRY] “Welcome back. We just classified one reading; now let’s repeat that for every reading with a loop.”

[TRANSITION] Continue at Slide 14 at 0:55.

---

**[0:55:00–0:59:30] Slide 14 — for loops: repeat for every item**

[ON SCREEN] for-loop rules; code looping over voltages and over `measurement.items()`; output block.

[SAY] A `for` loop repeats an indented block once for each item in a collection. In the first loop, the name `voltage` takes each value from the list in turn: 2.1, 2.3, 2.2, 2.5. The print line is indented, so it runs every time; the output shows one line per reading. The loop variable is a normal variable with a name you choose; `voltage` here, but it could be `v` or `reading`. In the second loop we iterate over `measurement.items()`, which yields pairs, and unpack each pair into `key` and `value`. That is why the two-variable form works: each item is a two-element tuple. Ask what happens if the print is not indented: it runs once after the loop with the last value. Run the cell and confirm the output. Loops let you write the logic once and apply it to every reading; the loop variable holds the current item so the body can use it.

[DO] Run the demo cell. Point out the indentation; dedent the print in a scratch copy to show it runs once with the last value; undo.

[TRANSITION] Sometimes you need a counter rather than a list.

**[0:59:30–1:03:00] Slide 15 — range() and counting loops**

[ON SCREEN] range rules; `range(1, 6)` loop; `list(range(0, 10, 2))`; output block; note about lazy sequence.

[SAY] `range` produces a sequence of integers. `range(5)` starts at 0 and stops before 5, so it yields 0, 1, 2, 3, 4. `range(start, stop)` includes start and excludes stop. `range(start, stop, step)` skips by the step. The demo loops over `range(1, 6)` and prints ignition attempts 1 through 5; the stop value 6 is not included, just like a slice end. Then `list(range(0, 10, 2))` produces the even numbers from 0 to 8. Ask: what does `range(10, 0, -2)` produce? … 10, 8, 6, 4, 2. `range` produces numbers on demand rather than storing a full list in memory; wrapping it in `list()` shows the values for inspection. Common slip: `range(5)` starts at zero, not one. If you want five attempts numbered 1 to 5, write `range(1, 6)`. We use range when the number of repetitions is known or when we need an index.

[DO] Run the demo cell. Ask for list(range(10, 0, -2)). Ask how many iterations range(1, 6) performs (5).

[PAUSE 30 s] Students predict list(range(10, 0, -2)); reveal [10, 8, 6, 4, 2].

[TRANSITION] A for loop starts from a collection; a while loop starts from a condition.

**[1:03:00–1:06:30] Slide 16 — while loops (and how to stop them)**

[ON SCREEN] while rules; count 1..3 code; output block; callout about stopping and interrupting the kernel.

[SAY] A `while` loop repeats as long as its condition is true. In the example, count starts at 1; the condition `count <= 3` is true; the body prints Measurement 1 and increases count to 2; and so on until count becomes 4, when the condition is false and the loop ends. After the loop, count is 4; the print after the loop shows that. The critical rule: change the loop variable inside the body. If you remove `count += 1`, the condition stays true forever and the cell runs until you interrupt the kernel with the stop button. Do not leave an infinite loop running. When should you use while instead of for? Use for when iterating over a list, a string, or a known range; use while when the stopping condition depends on something you compute, such as reading values until one exceeds a limit. Both loop styles use indentation the same way.

[DO] Run the demo cell. Explain the stop button; do not run an infinite loop. Optionally show a countdown while loop `while count > 0`.

[TRANSITION] Now combine the loop with the pressure classifier.

**[1:06:30–1:10:00] Slide 17 — Worked example: loop + condition over readings**

[ON SCREEN] pressures list; high_count accumulator; loop + if/elif/else; output block with 5 lines and “HIGH readings: 1”.

[SAY] This is the heart of Session 2: a loop that applies a condition to every reading. We start with `pressures = [88.0, 94.5, 101.2, 107.0, 89.5]` and an accumulator, `high_count = 0`. On each pass, pressure takes the next value. The if, elif, else classifies it exactly as in Checkpoint 2. When the status is HIGH, the accumulator increases by 1; then the line prints the pressure and status. Walk the five readings with me: 88.0 is LOW; 94.5 is NORMAL; 101.2 is NORMAL; 107.0 is HIGH and increments the count; 89.5 is LOW. After the loop, high_count is 1, and the final print reports one HIGH reading. Notice indentation: `high_count += 1` is indented under the else, so it runs only for HIGH readings. If it were at the loop level, it would count every reading. The loop plus condition plus accumulator pattern is what you will reuse in the mini-project and assignment.

[DO] Run the demo cell. Ask what happens if `high_count += 1` is moved to the loop level (count becomes 5); explain then restore.

[PAUSE 30 s] Students predict high_count after the loop; reveal 1.

[TRANSITION] The classifier works, but we do not want to copy it into every program. Functions package it.

**[1:10:00–1:14:00] Slide 18 — Functions: reusable blocks of code**

[ON SCREEN] def/return rules; celsius_to_fahrenheit code and call; callout.

[SAY] A function is a named block of code that you define once and call many times. Define it with `def`, followed by the function name, parentheses containing parameters, and a colon. The indented body runs when the function is called. `return` sends a value back to the caller and ends the function. Trace the example: call `celsius_to_fahrenheit(25)`. The value 25 is bound to the parameter `celsius`. The body computes 25 times 9 divided by 5 plus 32: 25 times 9 is 225; divided by 5 is 45; plus 32 is 77.0. The function returns 77.0, and the caller stores it in `room_temp_f`. Then the f-string formats it with one decimal and the degree Fahrenheit symbol. Parameters are the names in the definition; arguments are the values in the call. A function can have zero or more parameters; the next slide shows defaults and multiple parameters. Good functions have a clear name, one job, and a return value the caller can use.

[DO] Run the demo cell. Trace 25 × 9 / 5 + 32 = 77.0 on the board. Ask what celsius_to_fahrenheit(0) returns (32.0).

[TRANSITION] Functions become more flexible with several parameters and defaults.

**[1:14:00–1:18:00] Slide 19 — Parameters, defaults, and return values**

[ON SCREEN] calculate_power and greet code; three calls; three bullets; callout.

[SAY] `calculate_power` takes two parameters, voltage and current, and returns their product. `calculate_power(12, 0.5)` gives 6.0. Arguments match parameters in order: 12 goes to voltage, 0.5 to current. `greet` has one parameter with a default value, “student”. Calling `greet()` with no argument uses the default and returns “Hello, student!”. Calling `greet("Alex")` overrides the default and returns “Hello, Alex!”. A default must come after any parameters without defaults, or Python raises a SyntaxError when it reads the definition. A function can return any value: a number, a string, a list, or a dictionary. Returning a dictionary is a convenient way to hand back several related results, such as count, minimum, maximum, and average; you will use that pattern in the assignment. Ask: what does `greet(name="Mina")` return? “Hello, Mina!” — keyword arguments name the parameter explicitly.

[DO] Run the demo cell. Ask for greet(name="Mina"). Show the SyntaxError for def f(a=1, b): in a scratch cell (optional).

[PAUSE 30 s] Students predict calculate_power(12, 0.5), greet(), and greet("Alex"); reveal.

[TRANSITION] A function that computes needs to return; a function that only prints cannot be reused.

**[1:18:00–1:21:30] Slide 20 — print vs return, and guarding input**

[ON SCREEN] print vs return bullets; guarded calculate_average code; two prints; callout.

[SAY] This distinction matters. `print()` displays a value and returns None. `return` hands a value back to the caller. Earlier in the demo we wrote average_printed and average_returned. The printed version displays 2.275 but stores None in the result variable, so another line cannot format or compare it. The returned version stores 2.275 without printing anything; the caller decides what to do with it. Now the guard. If the list is empty, `sum(readings)` is 0 and `len(readings)` is 0, so dividing raises ZeroDivisionError. Instead, check `if not readings` first: an empty list is falsy, so the function raises a ValueError with the message “readings must not be empty”. The caller can catch that with try and except and print a friendly message, as in the exercises. This is called a guard clause: check the bad case early, raise a clear error, and keep the main path unindented. Do not silently return 0 for an empty list; a missing measurement is not the same as an average of zero.

[DO] Run the demo cell comparing average_printed and average_returned. Run the guarded calculate_average with [2.1, 2.3, 2.2, 2.5] (2.275) and with [] (ValueError caught).

[PAUSE 30 s] Ask: why is returning better than printing inside calculate_average? Take one answer.

[TRANSITION] Checkpoint 3: write calculate_average yourself.

**[1:21:30–1:25:30] Slide 21 — Checkpoint 3 — write calculate_average**

[ON SCREEN] Three prompts: write function, raise ValueError for empty, test with [2.1, 2.3, 2.2, 2.5] and three decimals; timer card “4:00”.

[SAY] Four minutes. Write `calculate_average(readings)` that returns the average, does not print inside the function, and raises `ValueError("readings must not be empty")` for an empty list. Test it with `[2.1, 2.3, 2.2, 2.5]` and print the result with three decimals. Hint: use `sum`, `len`, and `if not readings`.

[PAUSE 2:30] Students write and test; timer card.

[REVEAL] Reference answer: `def calculate_average(readings):` then `if not readings: raise ValueError("readings must not be empty")` then `return sum(readings) / len(readings)`; the test prints `2.275`.

[SAY] Compare. The function should return 2.275 for the four values; printed with three decimals it shows 2.275. Check the three details: the return statement, not print; the guard before dividing; and the message matches. If you wrote `return 0` for an empty list, change it to the ValueError. If you used `if len(readings) == 0`, that works too; `if not readings` is simply shorter. Catch the error in the test with try and except to see the message. This function is the first piece of the mini-project.

[DO] Reveal and run the reference cell; inspect one or two student solutions; correct guard or print mistakes.

[TRANSITION] Now the mini-project brief: put the pieces together.

**[1:25:30–1:29:00] Slide 22 — Mini-project brief: sensor-reading summary**

[ON SCREEN] Four requirements with `temperature_readings`; required output block; prompt to try for 4 minutes.

[SAY] Here is the mini-project. You have five temperature readings: 27.5, 28.0, 29.2, 31.0, and 30.3. Store them in a list. Write `calculate_average` and use it. Classify the average as HIGH if it is 30 or above, otherwise OK. Print the count, minimum, maximum, average with two decimals, and status, in exactly this layout. The output block is the specification: the headings, the separator line of dashes, and the labels must match. Try it for four minutes before I walk through my version. Plan the functions first; there are three natural pieces: average, classification, and report formatting. Remember the boundary: 30 or above is HIGH. What do you expect the average to be? Add the five numbers: 27.5 plus 28.0 is 55.5; plus 29.2 is 84.7; plus 31.0 is 115.7; plus 30.3 is 146.0. Divide by 5: 29.2. That is below 30, so the status should be OK.

[PAUSE 4:00] Students attempt the mini-project; timer card with the required output; walk the room or hold silence.

[DO] Do not reveal code yet; point students to the required output and the three functions.

[TRANSITION] Let’s compare approaches with a walkthrough.

**[1:29:00–1:34:00] Slide 23 — Mini-project walkthrough: the functions**

[ON SCREEN] Code for calculate_average, classify_average, format_summary; note about conditional expression.

[SAY] Here is one clean solution. `calculate_average` is the guarded function from Checkpoint 3. `classify_average` returns HIGH when the average is 30 or more, and OK otherwise; it uses a conditional expression, “HIGH if condition else OK”, which is a compact form of if and return; the full if statement is equally correct. `format_summary` calls calculate_average once, stores the result in avg, then builds a list of lines and joins them with newline characters. Look at the details: `len(readings)` for the count, `min` and `max` formatted with one decimal, the average with two decimals, and the status from `classify_average(avg)`. Joining a list of strings with `"\n"` is a readable way to build a multi-line report; you could also use separate print statements, but returning the text makes the function easier to test and reuse. Why compute the average only once? It keeps a single source of truth and avoids computing the same thing twice. Run it and compare the output with the brief.

[DO] Run the reference session for the mini-project functions. Compare the output line by line with Slide 22’s required output.

[TRANSITION] Let’s check the output and test the boundaries.

**[1:34:00–1:37:00] Slide 24 — Mini-project output and checks**

[ON SCREEN] Call with temperature_readings; output block; three check bullets (sum 146.0, average 29.2, status OK; boundary 30.0; 27.5 → 34.0 gives 30.5).

[SAY] Run the call with `temperature_readings` and compare. Count 5, minimum 27.5, maximum 31.0, average 29.20, status OK. Verify by hand: the sum is 146.0 and 146.0 divided by 5 is 29.2. The classification test is 29.2 >= 30, which is False, so OK. Now test the boundary: if all five readings were 30.0, the average would be 30.0, and 30.0 >= 30 is True, so the status would be HIGH. This confirms the rule is “30 or above”. Then test sensitivity: change 27.5 to 34.0. The sum increases by 6.5 to 152.5; divided by 5 the average is 30.5; the status becomes HIGH. One change of 6.5 degrees moved the average by 1.3 degrees because there are five readings. That is a first intuition for averages: each reading contributes one fifth of its change. If your output matches, you have completed the mini-project.

[DO] Run the check variants live: all 30.0 gives 30.00 HIGH; 27.5 → 34.0 gives 30.50 HIGH. Underline the boundary.

[PAUSE 30 s] Students test the boundary and the changed reading in their own code.

[TRANSITION] Before the summary, the misconceptions to watch for in the exercises and assignment.

**[1:37:00–1:41:00] Slide 25 — Common misconceptions**

[ON SCREEN] Six-row myth/reality table.

[SAY] Read each myth and correct it before I reveal. One: append adds one item, even if that item is a list; extend adds each item from the argument. Two: sort sorts in place and returns None; use sorted to get a new list and keep the original. Three: elif is only checked when earlier branches are false, so order changes the result; this is why 88.0 must hit the LOW test before the NORMAL test. Four: a while loop does not stop by itself; you must change the condition inside, or it runs forever. Five: print displays and returns None; return hands a value back, which other functions can use. Six: assignment aliases a list; a copy is independent. These six map directly to the exercises and the assignment; if one feels shaky, reread that part of the lesson.

[DO] Reveal each reality after asking for a correction; point to the demo examples.

[TRANSITION] Let’s wrap up and look ahead to Week 2.

**[1:41:00–1:45:00] Slide 26 — Summary, homework, and Week 2**

[ON SCREEN] Today summary; homework with exercises and assignment; Week 2 preview; exit ticket; takeaway box.

[SAY] Today you stored readings in lists and dictionaries, made decisions with conditions, repeated work with for and while loops, wrote functions with parameters, defaults, and return values, and built the sensor-reading summary. Before Week 2 start, complete Exercise 2, about thirty minutes, and Exercise 3, about forty minutes. Then start the assignment, Sensor-log utility: twenty points, about two hours, due before Week 2 Session 1. You will clean a messy list of labels, convert text to numbers, compute statistics, classify the average, and format a report. Read the assignment brief and rubric before you start, and include the Tools used disclosure in your reflection. Next week: NumPy arrays, pandas DataFrames for loading, cleaning, and filtering, and Matplotlib charts. The list of dictionaries from the demo is a small table; pandas makes that idea scale. Exit ticket: in one sentence, name the Week 1 idea that was hardest — list, dictionary, condition, loop, or function — and why. Here is the takeaway, twice. “Write code in small, checkable steps: name values clearly, check their types, compute carefully, and inspect every result.” Again: “Write code in small, checkable steps: name values clearly, check their types, compute carefully, and inspect every result.”

[DO] Show the exit-ticket card; read the takeaway twice; end card: “Week 2 — Data Analysis: NumPy, pandas, and Matplotlib.”

[TRANSITION] End of Week 1. Next week, NumPy arrays, pandas DataFrames, and Matplotlib turn readings into tables and charts.
