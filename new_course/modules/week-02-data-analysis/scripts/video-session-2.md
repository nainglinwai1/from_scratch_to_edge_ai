# Week 2 · Session 2 — Video recording script

## Visualisation and a sensor-data mini-project

| Field | Value |
|---|---|
| **Module** | Week 2 — Data Analysis (From Scratch to Edge AI) |
| **Session** | 2 of 2 — Matplotlib and the sensor-data mini-project |
| **Length** | 105 minutes (usable in a 90–120 minute timetable) |
| **Deck size** | 27 slides, numbered 1–27 |
| **Deck file** | `modules/week-02-data-analysis/slides/session-2.md` (Marp Markdown; theme `slides/theme.css`) |
| **Exported deck** | `modules/week-02-data-analysis/slides/export/session-2.html` · `slides/export/session-2.pptx` |
| **Assets for the edit** | Slides above; demo notebook `demos/week02_demo_2_visualization_project.ipynb`; dataset `demos/data/week2_sensor_dataset.csv`; `demos/artifacts/fig5_sensor_dashboard.png`; `demos/artifacts/analysis_summary.json` |
| **On camera** | Lead instructor in a corner inset over 1080p slide capture |
| **Recording style** | Narrated slides with presenter inset, a live Demo 2 walkthrough, and timed checkpoint; break at 0:45 |

**Recurring line (say it twice near the start and twice near the end):** “Inspect before you compute: arrays carry a shape and a dtype, tables carry missing values and types, and every cleaning decision changes the summary.”

**Production notes**

- **Camera and capture.** Capture the slides at 1080p (1920 × 1080, 30 fps) with the presenter in a corner inset. When the demo is on screen, enlarge the notebook to 125% and switch between slide and notebook only at slide boundaries; keep cursor highlighting on.
- **Voice for captions.** Keep sentences short and the pace even. Group numbers when reading them (“twenty-seven point two one”, “forty-eight, seventy-two, twenty-seven”) and name units every time (“degrees Celsius”, “watts”, “ohms”, “pixels”, “dpi”). Pause at full stops and leave every `[PAUSE]` silent.
- **First-use terms.** Explain figure, axes, line plot, scatter plot, histogram, bin, bar chart, subplot, dpi (dots per inch), savefig, and PNG (Portable Network Graphics) the first time each is spoken.
- **How to read the slides.** Paraphrase rather than read the bullets; give the reasoning, work the arithmetic aloud, and walk through tables row by row. Say the Week 2 takeaway twice near the start and twice near the end.
- **Numbers to keep fixed.** Use only the values recorded in `demos/artifacts/analysis_summary.json` and the instructor guide: 200 rows × 6 columns; 56 missing cells in 53 rows; 0 duplicates; `dropna()` keeps 147 rows (73.5%); `ffill()` keeps 200 rows and moves the Temperature mean from 27.21 °C to 27.32 °C; clean Temperature mean 27.21 °C, median 27.43 °C, min 20.07 °C, max 34.78 °C, sample std 4.17 °C; 41 readings ≥ 30 °C (mean 32.45 °C); 50 readings < 25 °C; Power range 6.11–36.73 W, mean 20.02 W, median 19.55 W; `Power_Calculated` vs `Power` max difference 0.005 W; Resistance mean 8.90 Ω, median 7.16 Ω, range 3.95–23.49 Ω; Current–Power correlation 0.998; Voltage–Current correlation −0.032; day counts 48/72/27 (raw 64/96/40) and mean Power 20.64/19.30/20.84 W; clean top-3 Power 36.73, 35.72, 35.68 W; 9 × 3.6 in at 150 dpi = 1350 × 540 px.
- **Pacing.** Treat each `[PAUSE]` as an actual hold, with the slide or timer card left up. The written `[SAY]` narration is 3,351 words, about 24 minutes at 140 wpm. The rest of each interval is budgeted for `[DO]` actions, silent pauses, Demo 2 steps, the checkpoint, the lab, and the 10-minute break; do not fill it with extra talk.

---

## Run of show

| Clock | Slides | Segment | Delivery |
|---|---|---|---|
| 0:00–0:05 | 1–3 | Opening: recap and session goals | presenter on camera, narration |
| 0:05–0:38 | 4–13 | Matplotlib: four charts, subplots, saving, choice | narration, code trace, prediction pauses |
| 0:38–0:45 | 14–15 | Checkpoint 3 and answers | student work, then walkthrough |
| 0:45–0:55 | — | Break | break |
| 0:55–1:27 | 16–24 | Mini-project: brief to pitfalls | narration with Demo 2 walkthrough |
| 1:27–1:37 | 25 | Exercise 3 lab and assignment briefing | student work and briefing |
| 1:37–1:45 | 26–27 | Wrap-up: takeaways, homework, Week 3 | presenter on camera, narration |

**How the clock breaks down.** The intervals above match the slide notes and the lesson plan: welcome 0:00–0:05; Matplotlib 0:05–0:45 with Checkpoint 3 at 0:38–0:45; break 0:45–0:55; project 0:55–1:27; lab and assignment 1:27–1:37; wrap-up 1:37–1:45. Independent work, pair discussion, silent pauses, and live demo steps make up the non-speaking blocks. Narration is 3,351 words, about 24 minutes at 140 wpm; the remaining time in each interval is deliberately reserved for `[DO]` actions, `[PAUSE]` holds, the demo, checkpoint work, the lab, and the break.

---

## Detailed script

**[0:00–0:01:30] Slide 1 — Visualisation and a sensor-data mini-project**

[ON SCREEN] Title slide, session line, takeaway box.

[SAY] Welcome back to Week 2. In Session 1 we turned a 200-row CSV into 147 clean rows. Today those rows become pictures and a small end-to-end analysis. Here is our compass again. “Inspect before you compute: arrays carry a shape and a dtype, tables carry missing values and types, and every cleaning decision changes the summary.” Let me say it again. “Inspect before you compute: arrays carry a shape and a dtype, tables carry missing values and types, and every cleaning decision changes the summary.” We will draw four kinds of chart, combine them in subplots, save them properly, and then run the project that produces the figures and CSV your assignment asks for. Break is at 0:45, and the demo notebook is `week02_demo_2_visualization_project.ipynb`.

[DO] Read the takeaway twice; cut to presenter camera; hold on the demo notebook name.

[TRANSITION] First, why turn numbers into pictures at all?

**[0:01:30–0:03:00] Slide 2 — From numbers to pictures**

[ON SCREEN] Raw-versus-clean table; why figures; today’s goal.

[SAY] Let’s recall where Session 1 ended. Raw: 200 rows and six columns, 56 missing cells in 53 rows. Clean: 147 rows, 73.5 percent kept. The raw Temperature mean, 27.19 degrees, is over the 178 values that exist; the clean mean, 27.21, is over the 147 complete rows. Now ask: what does that table not tell us? It does not show whether temperature oscillates or drifts, whether two variables are related, whether there are clusters or gaps, or how wide a distribution is. A figure does. Today’s goal is not decoration: choose the chart that answers the question, label it so it cannot be misread, save it reproducibly, and say what it does not show.

[DO] Point to 200 → 147 and 27.19 → 27.21; underline “choose, label, save, interpret”.

[TRANSITION] Here is the plan for the session.

**[0:03:00–0:05:00] Slide 3 — Session 2 at a glance**

[ON SCREEN] LO5–LO8 bullets; agenda with break at 0:45.

[SAY] Four outcomes today. You will build and annotate line, scatter, histogram, and bar charts, combine panels with subplots, and save PNG figures. You will choose the right chart for a data question and interpret it accurately. You will run the end-to-end project: load, inspect, clean, compute, plot, export. And you will report decisions, results, and limitations in a short written analysis. Here is the shape: five minutes of welcome, forty minutes of Matplotlib, a ten-minute break at 0:45, thirty-two minutes on the project, ten minutes of lab and assignment briefing, then takeaways and homework. Checkpoint 3 is at 0:38. The project in the second half reuses every number from Session 1.

[DO] Walk the objectives, then the agenda; hold on “Break at 0:45”.

[TRANSITION] Start with what a Matplotlib picture is made of.

**[0:05:00–0:08:30] Slide 4 — Anatomy of a Matplotlib figure**

[ON SCREEN] Figure versus axes definitions; `plt.subplots` example code.

[SAY] Matplotlib has two layers. A figure is the whole canvas — the image you save. An axes is one plotting panel inside it: the region with an x-axis, a y-axis, and data. You can drive Matplotlib through `plt` functions, which act on the current figure and axes, or through explicit objects: `fig, ax = plt.subplots()`. For one panel both work. For subplots and saved figures, the explicit style is clearer: you always know which axes you are labelling and which figure you are saving. In the example we create a figure seven by three-and-a-half inches, plot six temperature values, then set a title and two axis labels on `ax`. `plt.show()` renders the figure. Notice that the title goes on the axes, not on the figure; a figure-level title is a separate call we will see with subplots.

[DO] Run the example; point to figure, axes, title, labels; annotate `fig` and `ax`.

[TRANSITION] Time for the first chart type: the line plot.

**[0:08:30–0:11:30] Slide 5 — Your first line plot**

[ON SCREEN] Temperature line-plot code; range and mean; gaps note.

[SAY] A line plot connects ordered points, so use it when the x-axis has an order that matters — usually time. Here we plot the cleaned Temperature column against Timestamp, 147 points. The figure is nine by three-point-six inches. We set the title with the sample size, label the x-axis as a timestamp, the y-axis as Temperature in degrees Celsius, add a light grid, rotate the date ticks with `fig.autofmt_xdate`, and tighten the layout. What does the picture show? Values swing from 20.07 to 34.78 degrees around a mean of 27.21, with no simple upward or downward trend over 49.75 hours. The line also has gaps where rows were removed by cleaning. Those gaps are evidence, not a bug: they tell you the cleaning rule touched this part of the series.

[PAUSE 30 s] Students look at the line and write one sentence: is there a trend, and where are the largest gaps?

[REVEAL] No simple trend; swings between about 20 and 35 °C; gaps from dropped rows.

[DO] Show the line plot full-screen; point to a gap and the y-axis extremes.

[TRANSITION] A plot can be correct and still unreadable without labels.

**[0:11:30–0:14:30] Slide 6 — Titles, labels, legends, and grid**

[ON SCREEN] Five-point labelling checklist; setter code; unit warning.

[SAY] A reader who sees only the picture must still know what it shows. The title states the question and, when it matters, the sample size: “Temperature over 50 hours, cleaned data, n equals 147.” The x-axis and y-axis name the quantity and its unit: Power in watts, Timestamp, Voltage in volts. A legend appears only when two or more series share an axes; a single series is named by the title and y-label. A grid helps read values if it is light — alpha 0.3 — and sits behind the data with `set_axisbelow(True)`. A missing unit is not cosmetic. Twenty could be twenty watts, twenty millivolts, or twenty degrees Celsius; those are different claims. On the setters: `ax.set_title`, `ax.set_xlabel`, `ax.set_ylabel`, `ax.legend`, `ax.grid`. Ask yourself before saving: could a reader misread any axis without asking me a question?

[PAUSE 25 s] Students find the missing label in a deliberately bad example: a plot of Power with no unit on the y-axis.

[REVEAL] The y-axis needs “Power (W)”; the title alone does not fix an unlabelled axis.

[DO] Annotate the five checklist points; show the bad example.

[TRANSITION] Now the size and style controls.

**[0:14:30–0:17:30] Slide 7 — Figure size, colours, markers, and styles**

[ON SCREEN] figsize and style code; pixel arithmetic 1350 × 540; colour and alpha advice.

[SAY] `figsize` takes width and height in inches. The saved pixel size is figsize times dpi. Do the arithmetic: a nine by three-point-six inch figure at 150 dpi is nine times 150, 1350 pixels wide, and 3.6 times 150, 540 pixels tall, before tight cropping trims a few pixels. On a line or scatter you can set colour, linewidth, marker, linestyle, and alpha. Alpha runs from zero, transparent, to one, opaque; partial transparency helps when points overlap. The `tab:` colour names are distinguishable in the default palette. But do not rely on colour alone: add labels, markers, or different line styles, because some readers see colours differently and printouts may be greyscale. Match the shape to the chart: a wide, short figure for a time series; a squarer figure for a scatter or histogram.

[PAUSE 30 s] Students compute the pixel size of an 8 × 4 inch figure at 200 dpi.

[REVEAL] 1600 × 800 pixels (before tight cropping).

[DO] Write 9 × 150 = 1350 and 3.6 × 150 = 540; show marker and alpha examples.

[TRANSITION] With the controls in hand, let’s meet the second chart type.

**[0:17:30–0:20:30] Slide 8 — Scatter plots: relationships between variables**

[ON SCREEN] Scatter code; 147 points; correlation −0.03; correlation caveat.

[SAY] A scatter plot places one point per observation at an x and a y. Use it when you have two numeric variables and want to see a relationship, a cluster, or outliers. We plot Voltage on the x-axis and Current on the y-axis for the 147 clean rows, with partial transparency and a light grid. Before I give you the number: describe the cloud. Does it slope up, slope down, or look like a diffuse cloud? It is diffuse. The correlation is minus 0.03 — essentially zero. That means there is no meaningful linear relationship between Voltage and Current in this sample. But be precise about what that does not tell you: zero correlation does not prove there is no relationship of another shape, and it says nothing about causation. It also tells you the two sensors are varying fairly independently here, which matters when you build a model later.

[PAUSE 40 s] Students describe the scatter in one sentence and predict the sign of the correlation.

[REVEAL] Diffuse cloud; correlation −0.03; no linear relationship.

[DO] Show the scatter; point to the cloud; write −0.03 next to it.

[TRANSITION] Scatter shows two variables; a histogram shows one.

**[0:20:30–0:23:30] Slide 9 — Histograms: the shape of a distribution**

[ON SCREEN] Power histogram code; range 6.11–36.73 W; mean 20.02, median 19.55; bins note.

[SAY] A histogram groups one numeric variable into bins and draws a bar for the count in each bin. Use it for the distribution of a single variable: where the centre sits, how wide the spread is, whether it is skewed, whether there are gaps. Here we plot Power for the 147 clean rows with 15 bins, a light fill, and a dark edge so adjacent bins stay distinguishable. The values run from 6.11 to 36.73 watts; the mean is 20.02 and the median 19.55, close together, so the distribution is not strongly lopsided. The number of bins is a choice, not a property of the data. Fifteen is a reasonable starting point for 147 values. Too few bins — say three — merge distinct features; too many turn sampling noise into spikes. State the bin count, and check that the shape you describe survives a different choice.

[PAUSE 30 s] Students predict whether the histogram will be symmetric or skewed, then check against the mean–median gap.

[REVEAL] Mean 20.02 and median 19.55 are close; broadly symmetric, with a long right side.

[DO] Show the histogram; point to the x-axis range and the 15-bin choice.

[TRANSITION] The fourth chart type compares groups.

**[0:23:30–0:27:00] Slide 10 — Bar charts: comparing groups**

[ON SCREEN] Groupby, bar chart code; means and counts; zero-baseline rule.

[SAY] A bar chart compares one summary value across categories. Compute the summary before plotting. Here we group Power by Day and ask for the count and the mean. Build the tick labels so each day shows its sample size, then draw the bars. Mean Power is 20.64 watts on day 1 with 48 rows, 19.30 on day 2 with 72 rows, and 20.84 on day 3 with 27 rows. Two rules keep bars honest. First, start the y-axis at zero: bars encode length, and a truncated axis makes a small difference look huge. Second, show group sizes when they differ, which they do here. The days differ by less than 1.6 watts while day 3 has only 27 readings against 72 on day 2. A mean over 27 readings is less precise; do not call that a real day effect. It is a pattern worth checking with more data.

[PAUSE 30 s] Students identify the day with the smallest sample and say why its bar should be trusted less.

[REVEAL] Day 3, 27 rows; smallest n, so the mean is noisier.

[DO] Show the bar chart; point to the (n = 48/72/27) labels and the zero baseline.

[TRANSITION] Sometimes several views belong together.

**[0:27:00–0:30:30] Slide 11 — Subplots: several views, one figure**

[ON SCREEN] 2×2 subplot skeleton; axes indexing; suptitle; tight_layout.

[SAY] `plt.subplots(rows, cols, figsize=...)` returns the figure and an array of axes. Index the axes like an array: `axes[0, 0]` is the top-left panel, `axes[0, 1]` top-right, `axes[1, 0]` bottom-left, `axes[1, 1]` bottom-right. Each panel gets its own title and axis labels; a super-title names the whole figure. `tight_layout` prevents labels from colliding, and the `rect` argument leaves room for the super-title. In the demo we build a 2-by-2 dashboard: Temperature over time, Voltage versus Current, the Power histogram, and mean Power by day. The dashboard is a convenience view for a reader; the four separate PNGs remain the report evidence. A common mistake is to label only the first panel. Treat every panel as its own chart.

[PAUSE 20 s] Students name the panel index for the bottom-right chart and the call that titles the whole figure.

[REVEAL] `axes[1, 1]`; `fig.suptitle`.

[DO] Show the dashboard; point to each panel and the shared super-title.

[TRANSITION] A figure on screen is not evidence until it is saved properly.

**[0:30:30–0:33:30] Slide 12 — Saving figures correctly**

[ON SCREEN] savefig code; save-before-show warning; dpi and bbox; verify file.

[SAY] Saving is one call: `fig.savefig` with a path, `dpi=150`, and `bbox_inches="tight"` to trim whitespace. The critical order is save, then show. `plt.show()` can clear the current figure, so a `savefig` called afterwards may write a blank image or miss the plotted data. When you use the object style, call `fig.savefig`; with the pyplot style, `plt.savefig` acts on the current figure. Print the path after saving and verify the file exists and is not tiny. A screenshot of a figure is not reproducible evidence; a saved PNG plus an executed notebook is. And keep file names descriptive: `fig1_temperature_timeseries.png` tells the reader what they are about to open.

[PAUSE 20 s] Students predict what happens if `plt.savefig` comes after `plt.show()`.

[REVEAL] The figure may already be cleared; the file can be blank.

[DO] Show the savefig call; point to the order; show the printed path.

[TRANSITION] Four chart types, one decision: which one?

**[0:33:30–0:38:00] Slide 13 — Choosing the right chart**

[ON SCREEN] Question-to-chart table; misleading choices.

[SAY] Here is the table to memorise. A value changing over time: line plot; time on x, value with unit on y. Two numeric variables related: scatter; variable one with unit on x, variable two with unit on y. The distribution of one variable: histogram; value in bins on x, count on y. Groups compared on one summary: bar chart; group on x, summary with unit on y. Now the misleading choices. A line across unordered categories invents a sequence that does not exist. A truncated bar axis exaggerates differences. A pie chart with a dozen slices is unreadable. Two series without a legend hide which is which. Axes without units change the claim. A chart that misleads is worse than no chart.

[PAUSE 30 s] Students match three questions to chart types: Pressure distribution, Power over time, mean Power by day.

[REVEAL] Histogram; line plot; bar chart.

[DO] Point to each row; then highlight the misleading list.

[TRANSITION] Let’s check these choices with a checkpoint.

**[0:38:00–0:41:00] Slide 14 — Checkpoint 3 — read and choose**

[ON SCREEN] Four checkpoint questions; 3-minute timer.

[SAY] Checkpoint 3. Work alone for three minutes. One: you want to show the distribution of Pressure across 147 readings — which chart type, and what goes on each axis? Two: you want to show how Power changed over 50 hours — which chart type, and what goes on each axis? Three: a scatter of Voltage against Current has correlation minus 0.03. What does that tell you, and what does it not tell you? Four: a bar chart of mean Power by day has group sizes 48, 72, and 27. What caveat must accompany the comparison? Start now.

[PAUSE 2:15] Silent student work; timer card “Checkpoint 3 — 3:00”.

[DO] Circulate; listen for histogram-versus-bar confusion and causation claims.

[TRANSITION] Let’s check your answers.

**[0:41:00–0:45:00] Slide 15 — Checkpoint 3 — answers**

[ON SCREEN] Worked answers; break card.

[SAY] One: a histogram, with Pressure in hectopascals binned on the x-axis and the number of readings on the y-axis. Two: a line plot, with Timestamp on the x-axis and Power in watts on the y-axis. Three: there is no meaningful linear relationship in this sample. It does not prove there is no relationship of another shape, and it says nothing about causation. Four: the groups are unequal — 27 readings against 72 — so the smaller group’s mean is less precise. Report the counts and do not over-read small differences. Take ten minutes now; we resume at 0:55 with the project.

[REVEAL] Reveal the four answers; then hold the break card.

[BREAK — 10 minutes]

[DO] Break card with countdown; no narration during the break.

[TRANSITION] Welcome back. Now we apply everything to a real handover.

**[0:55:00–0:58:00] Slide 16 — Project brief: 50 hours at a sensor station**

[ON SCREEN] Scenario; four questions; deliverables.

[SAY] Here is the scenario. A remote station logged temperature, pressure, voltage, current, and power every 15 minutes. Before an edge device can use this log to raise alerts, the team must answer four questions. One: how complete is the log, and what cleaning rule should we apply? Two: what is the typical temperature, and how wide is its range? Three: is power explained by voltage and current? Four: does mean power differ by day? The deliverables are a cleaned CSV, a JSON summary, four figures plus a dashboard, and a short set of findings with limitations. Think of this as an engineering handover: your manager reads the report and the figures, not the notebook. The notebook is how you prove the numbers are real.

[DO] Read the four questions; point to the deliverable list.

[TRANSITION] Here is the workflow we will follow.

**[0:58:00–1:01:30] Slide 17 — The project workflow**

[ON SCREEN] Workflow line; step/action/record table.

[SAY] Six steps, in order. Load the CSV and inspect it: record 200 rows by 6 columns, 56 missing cells in 53 rows, zero duplicates. Clean and record the decision: rows before and after, and the cost of the choice. Compute: NumPy statistics, the Power check, the groupby table. Plot: question to chart to file. Export: `to_csv` with `index=False`, `savefig`, summary JSON. Notice that every step leaves an artifact — a number, a file, or a stated decision. That is what makes the analysis reproducible. The order matters: clean before compute and plot, export after. If you plot the raw data and later change the cleaning rule, every figure and number is stale; with this order, you rerun and everything updates together.

[DO] Trace each row of the table; underline “record”.

[TRANSITION] Step one: load and inspect.

**[1:01:30–1:05:00] Slide 18 — Steps 1–2: load and inspect**

[ON SCREEN] Load and audit code; 200 × 6; 56 missing in 53 rows; 0 duplicates; time span.

[SAY] Load the CSV with `read_csv`. Shape: 200 rows, 6 columns. Missing per column: Temperature 22, Pressure 11, Voltage 23; Current and Power are complete. That is 56 missing cells, sitting in 53 rows: 50 rows miss one value and 3 rows miss two. Duplicates: zero. The time span runs from 2026-11-01 08:00 to 2026-11-03 09:45, 49.75 hours, with a reading every 15 minutes. Read these numbers aloud in your report, not just “there were some missing values”. The audit tells the reader exactly how much data is at stake before any cleaning decision is made.

[PAUSE 30 s] Students compute 50 × 1 + 3 × 2 and confirm it equals 56.

[REVEAL] 50 + 6 = 56; 50 + 3 = 53 rows.

[DO] Run the audit in Demo 2; point to 200 × 6 and 53.

[TRANSITION] Now the decision that changes everything downstream.

**[1:05:00–1:09:00] Slide 19 — Step 3: make the cleaning decision**

[ON SCREEN] dropna and ffill code; comparison table; choice and cost.

[SAY] We compare two policies. `dropna` removes any row with a missing cell: 200 minus 53 is 147 rows, so we keep 73.5 percent. Temperature mean: 27.21. `ffill` copies the previous valid value forward: all 200 rows remain filled, but the mean moves to 27.32 and the median from 27.43 to 27.34. Which do we choose here? Drop, for two reasons. The power check needs each row to be internally consistent — Voltage and Current must both exist to form a product. And the missing cells are scattered across the log, so forward-filling would copy an older reading into each gap, inventing observations. The cost is 53 rows, 26.5 percent, and unequal day counts — 48, 72, 27. State that cost in the report. In your own assignment, either policy can be right if you justify it and compute consistently.

[PAUSE 45 s] Students decide which policy they would choose and write one sentence justifying it.

[REVEAL] No single required answer here; the project chooses dropna and records the cost.

[DO] Show both row counts; annotate 73.5% and 27.21 vs 27.32.

[TRANSITION] With the clean table fixed, compute.

**[1:09:00–1:13:00] Slide 20 — Step 4: compute with NumPy and Pandas**

[ON SCREEN] Temperature statistics; Power check; Resistance; correlations; daily table.

[SAY] On the 147 clean rows: NumPy Temperature mean 27.21 degrees, median 27.43, minimum 20.07, maximum 34.78, sample standard deviation 4.17 with ddof one. Readings at or above 30 degrees: 41, with mean 32.45. Now the power check: `Power_Calculated` equals Voltage times Current. Against recorded Power, the maximum absolute difference is 0.005 watts and the mean is 0.0023 — exactly what two-decimal rounding produces, so recorded Power agrees with the other sensors. Resistance has mean 8.90 ohms, median 7.16, range 3.95 to 23.49. Correlation between Current and Power is 0.998; between Voltage and Current, minus 0.032. Remember, the Current–Power correlation is partly definitional: Power is derived from Current times Voltage. The daily table: 48, 72, and 27 rows; Temperature means 27.15, 27.56, 26.40; Power means 20.64, 19.30, 20.84; Power maxima 35.34, 36.73, 34.66. These are the numbers your report will cite.

[PAUSE 30 s] Students identify which correlation is partly definitional and which table cell is the largest Power.

[REVEAL] Current–Power is partly definitional; largest clean Power is 36.73 W on 2026-11-02.

[DO] Walk the tables; point to 0.005 W, 0.998, and the 48/72/27 rows.

[TRANSITION] Numbers become evidence when they are drawn correctly.

**[1:13:00–1:17:00] Slide 21 — Step 5: four figures that answer four questions**

[ON SCREEN] Figure table; dashboard image with alt text.

[SAY] Four figures, each tied to a question. `fig1_temperature_timeseries.png`: a line plot of Temperature over 50 hours. `fig2_voltage_current_scatter.png`: Voltage against Current, which shows the diffuse cloud behind the minus 0.03 correlation. `fig3_power_histogram.png`: 15 bins showing the spread of Power from 6.11 to 36.73 watts. `fig4_mean_power_by_day.png`: bars starting at zero, with each day’s sample count in its tick label. And the dashboard, `fig5_sensor_dashboard.png`, puts all four in a 2-by-2 grid with a shared super-title. Look at the dashboard as a reader would. Every panel has a title and labelled axes. The line shows gaps; the scatter shows no slope; the histogram shows a broad spread; the bars show small differences with unequal samples. The dashboard is the summary; the four separate files are what the report references.

[PAUSE 30 s] Students match each dashboard panel to the question it answers.

[REVEAL] Top-left line: time; top-right scatter: relationship; bottom-left histogram: distribution; bottom-right bar: group comparison.

[DO] Switch to Demo 2's figure cells; show each saved path, then the dashboard.

[TRANSITION] Export the data and verify the artifacts.

**[1:17:00–1:20:00] Slide 22 — Step 6: export the cleaned data and figures**

[ON SCREEN] Export code; 147 × 8; index=False; artifact list.

[SAY] The clean table has 147 rows. For export we keep eight columns: Timestamp, the five measurements, Power_Calculated, and Resistance. We format the timestamp as text, round the two calculated columns to two decimals for readability, and write with `to_csv(..., index=False)`. Forgetting `index=False` writes pandas’ row index as an extra column, which reloads as `Unnamed: 0` and confuses the next reader. Reload the file and print its shape: 147 by 8. Then check the artifact folder: the cleaned CSV, the summary JSON, and five PNGs. Before writing the report, confirm that the numbers in the JSON, the reloaded CSV, and the figures agree. The report cites the artifacts, not your memory of the notebook.

[PAUSE 20 s] Students predict the reloaded shape and the column that would appear without `index=False`.

[REVEAL] (147, 8); an `Unnamed: 0` column appears.

[DO] Run the export; show the reload shape and artifact list.

[TRANSITION] So what do the numbers actually say?

**[1:20:00–1:23:30] Slide 23 — Reading the results**

[ON SCREEN] Five findings; limitations list.

[SAY] Here is the honest reading. Completeness: 147 of 200 readings, 73.5 percent; day counts 48, 72, 27. Temperature: mean 27.21, median 27.43, range 20.07 to 34.78, sample std 4.17; 41 readings at or above 30. Power: Current–Power correlation 0.998, partly definitional; Voltage–Current minus 0.03. Days: means 20.64, 19.30, 20.84 watts; differences under 1.6 watts with unequal sample sizes — we do not claim a day effect. Consistency: recorded Power matches Voltage times Current within 0.005 watts. Now the limitations. The log covers only 49.75 hours. Day 3 is a partial day with the highest missing share, 32.5 percent. It is a small synthetic teaching set. Correlation is not causation. Resistance is unstable at low current: 0.51 amps gives 23.49 ohms. A report that states these limits is more credible than one that hides them.

[PAUSE 30 s] Students pick the limitation they would put first and explain why.

[REVEAL] Any defensible choice; unequal day counts and the 50-hour span are strong candidates.

[DO] Point to each finding; then the limitations; hold on 0.51 A → 23.49 Ω.

[TRANSITION] Avoid the usual project mistakes.

**[1:23:30–1:27:00] Slide 24 — Common pitfalls in the project**

[ON SCREEN] Five pitfalls with fixes.

[SAY] Five pitfalls. Saving after `show`: save before display, or the file can be blank. Text timestamps: parse with `pd.to_datetime` before plotting or grouping. Plotting raw data: plot the clean table so every figure matches the stated sample. Index in the CSV: pass `index=False`. Missing units or a truncated bar axis: label axes with units and start bars at zero. Each of these is in the assignment self-check, so tick them before you zip. If a figure looks wrong, check the data behind it before you change the styling: most bad charts are a data or ordering problem, not a colour problem.

[PAUSE 30 s] Students name one pitfall they have already hit.

[REVEAL] No single answer; reinforce save-before-show and clean-before-plot.

[DO] Tick each pitfall; point to the assignment self-check reference.

[TRANSITION] Now it is your turn.

**[1:27:00–1:37:00] Slide 25 — Your turn: lab and assignment briefing**

[ON SCREEN] Exercise 3; assignment summary table; rubric points; reference-numbers note.

[SAY] Open Exercise 3, “Matplotlib charts”, about thirty minutes: build and save five PNGs — temperature line, Voltage–Current scatter, Power histogram, mean Power by day, and a 1-by-2 subplot grid. The setup cell loads and cleans the data for you. Spend the next ten minutes starting it; I will circulate. Then the assignment: twenty points, an analysis package on the provided sensor dataset or an approved CSV. Five criteria: data audit and cleaning decisions, four points; NumPy and Pandas computations, five; figures, five; report and interpretation, four; reproducibility, tools disclosure, and self-check, two. The report is 400 to 600 words and must include a “Tools used” disclosure and at least two limitations. The reference numbers in this lesson are context, not targets: if you choose ffill or another approved dataset, your numbers will differ, and that is fine when the method and reasoning are consistent. Read `assignment/rubric.md` before you start.

[PAUSE 8:00] Students start Exercise 3; instructor circulates and gives the assignment briefing.

[DO] Show the exercise and assignment paths; point to the rubric criteria and the self-check.

[TRANSITION] Let’s close both sessions.

**[1:37:00–1:41:00] Slide 26 — Key takeaways**

[ON SCREEN] Five takeaway bullets with canonical numbers.

[SAY] Five things to keep. Choose the chart for the question: line for time, scatter for two variables, histogram for a distribution, bar for group summaries. Label both axes with quantity and unit; start bars at zero; show group sizes. Save with `savefig` before `show`, use 150 dpi, and verify the file. The pipeline is load, inspect, clean and record, compute, plot, export, then interpret with limitations. And the canonical results: 147 complete rows, Temperature mean 27.21 degrees, Power check 0.005 watts, day counts 48, 72, and 27. One more time, the takeaway for the week: “Inspect before you compute: arrays carry a shape and a dtype, tables carry missing values and types, and every cleaning decision changes the summary.”

[DO] Read the takeaway again; hold on the key numbers.

[TRANSITION] Last slide: homework and what comes next.

**[1:41:00–1:45:00] Slide 27 — Homework and Week 3 preview**

[ON SCREEN] Homework list; Week 3 topics.

[SAY] Before Week 3: finish Exercise 3 and confirm the five PNGs are in your figures folder; complete the assignment, pass the self-check, and include the “Tools used” disclosure; optionally change the histogram to 5 and then 30 bins and note in one sentence how the picture changes. Week 3 is classical machine learning: features and labels, train and test splits, logistic regression, k-nearest neighbours, and decision trees. The habits you practised this week — inspect the data, record the cleaning decision, label the axes, state the limitations — are exactly what keeps a machine-learning experiment honest. The assignment is due before Week 3, Session 1. Thanks for your work this week; see you in Week 3.

[PAUSE 5 s] Hold on the preview slide; fade to end card.

[DO] End card with assignment due date and Week 3 session times.

[TRANSITION] Fade to the end card and hold for three seconds.
