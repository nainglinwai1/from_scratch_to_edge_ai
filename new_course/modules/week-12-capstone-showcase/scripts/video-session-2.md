# Week 12 · Session 2 — Video recording script

## Final showcase: demo, defend, reflect

| Field | Value |
|---|---|
| **Module** | Week 12 — Final Project & Showcase (From Scratch to Edge AI) |
| **Session** | 2 of 2 — Final showcase: live demos, peer review, reflection |
| **Target runtime** | 105 minutes (fits a 90–120 minute slot) |
| **Slide count** | 20 slides (1–20, deck order) |
| **Slide deck source** | `modules/week-12-capstone-showcase/slides/session-2.md` (Marp Markdown; theme `slides/theme.css`) |
| **Exported deck** | `modules/week-12-capstone-showcase/slides/export/session-2.html` · `modules/week-12-capstone-showcase/slides/export/session-2.pptx` |
| **Recording assets** | Slides above; evidence-level diagram `slides/assets/evidence-levels.svg` (reference); demo fallback ladder is from Session 1 (`slides/assets/demo-fallback.svg`); course arc `slides/assets/course-arc.svg`; grader forms `capstone/peer-review-form.md` and `assignment/rubric.md` |
| **Presenter** | Lead instructor, on camera (picture-in-picture) with 1080p slide screen-capture; live-demo blocks switch to stage camera and a visible slot timer; a second camera covers the peer-review tables |
| **Format** | Recorded showcase: slide narration + three live demo slots per block (5 min demo + 3 min Q&A) + peer review + reflection; 10-minute break at 0:48. Demo footage is recorded with presenter and student consent; no personal data is shown |

**Takeaway sentence (read twice at the open and twice at the close):** “A capstone is not a model that works once; it is a pipeline you can explain, measure, document, and repeat.”

**Production notes**

- Screen-capture at 1080p (1920 × 1080, 30 fps); slides full-frame with presenter picture-in-picture. During demo blocks, use the stage camera with a lower-third timer and the presenter’s name card (only with consent).
- Do not read slide text verbatim. Point to the rubric rows, the evidence-level table, and the course arc; never park the pointer over numbers.
- Caption-friendly: short sentences, steady pace, numbers read clearly (“ninety-seven point seven five percent”, “minus zero point zero five percentage points”), units named (“percentage points”, “milliseconds”, “mebibytes”). Define acronyms on first use: NPU, TOPS, INT8, BF16, ONNX, TPU-MLIR, `.cvimodel`, `cviruntime`, RSS, P50/P95/P99, mAP, pp.
- Canonical numbers only when illustrating: Week 9 verified simulator 97.75% vs 97.80% on 2,000 images (−0.05 pp); Demo 2 synthetic log mean 19.489 ms (51.31 FPS), P99 25.081 ms, end-to-end mean 24.818 ms (40.29 FPS), P99 30.526 ms; Demo 1 host run 10/10 checks, parity 2.384e-7; 0.05 pp per image on 2,000. Never present these as board measurements.
- `[ACTIVITY]` blocks are real stage time: three slots per block, five minutes plus three minutes each. The narration below (about 2,139 words, roughly 15 minutes at 140 wpm) covers only the explanations; the live demos, question periods, peer-review work, and break occupy the remaining time. Do not pad narration to fill the blocks.
- **Consent and privacy:** before recording any demo footage or capturing the audience, confirm consent; do not show faces, names, IDs, or personal data without permission.

---

## Run of show

| Timestamp range | Slide number(s) | Segment title | Mode |
|---|---|---|---|
| 0:00–0:20 | 1–8 | Welcome, format, rubric, demo coaching, evidence honesty, Q&A playbook | presenter camera + slide narration |
| 0:20–0:48 | 9–10 | Live demo block 1: three slots (5 + 3 min each) + handoff buffer | stage camera + timer |
| 0:48–0:58 | — | Break | break |
| 0:58–1:24 | 11–12 | Live demo block 2: three slots (5 + 3 min each) | stage camera + timer |
| 1:24–1:30 | 13–14 | Peer review instructions and work block | classroom camera + slide narration |
| 1:30–1:35:30 | 15–16 | Course reflection and outcomes | presenter camera + slide narration |
| 1:35:30–1:45 | 17–20 | Next-step roadmap, 30-day plan, portfolio and publishing checklist, close | presenter camera + slide narration |

**Timing notes.** Timestamps match the deck’s speaker notes and the instructor-guide plan: opening and demo coaching 0:00–0:20; demo block 1 0:20–0:48 (cue at 0:20, three slots 0:22–0:46, buffer to 0:48); break 0:48–0:58; demo block 2 0:58–1:24 (cue 0:58–1:00, slots 1:00–1:24); peer review 1:24–1:30; reflection and outcomes 1:30–1:35:30; roadmap, 30-day plan, portfolio and close 1:35:30–1:45. The spoken `[SAY]` lines total about 2,139 words — roughly 15 minutes of continuous speech — by design: the six demo slots (48 minutes), handoffs, the break, and peer-review work make up the rest.

---

## Detailed script

**[0:00–0:01:30] Slide 1 — Final showcase: demo, defend, reflect**

[ON SCREEN] Title slide, session line, takeaway box.

[SAY] Welcome to the final showcase. Today you present five minutes of demo and evidence, answer three minutes of questions, review a peer, and reflect on twelve weeks of work. Here is our sentence one more time. “A capstone is not a model that works once; it is a pipeline you can explain, measure, document, and repeat.” And again. “A capstone is not a model that works once; it is a pipeline you can explain, measure, document, and repeat.” Two rules for the room. Every number is labelled by evidence level: board-verified, simulator, or host-simulated. And the fallback ladder is a sign of preparation, not failure. Presenters, confirm your fallback files are on local disk before the first slot.

[DO] Read the takeaway twice; cut to presenter camera.

[TRANSITION] Here is what today is for.

**[0:01:30–0:04:00] Slide 2 — Today's purpose**

[ON SCREEN] Five purposes: show what runs; defend the evidence; learn from peers; close the loop; leave with a next step.

[SAY] Today is a demonstration of engineering judgement, not a competition for the highest accuracy. A project with honest limitations and a working fallback can score higher than a flashy demo with no protocol. You will show what runs: a camera-to-output edge vision pipeline, or the strongest labelled evidence you have plus a clear statement of what is not yet measured. You will defend the evidence with protocol and evidence level. You will review a peer against the same rubric the instructor uses. And you will close the loop: Python, data, machine learning, neural networks, PyTorch, CNNs, edge AI, optimization, TPU-MLIR, LicheeRV Nano, capstone. The last purpose is a next step. You leave with a thirty-day plan and a portfolio and publishing checklist.

[DO] Count the five purposes on your fingers; hold on “engineering judgement, not a competition”.

[TRANSITION] Here is the shape of the session.

**[0:04:00–0:06:00] Slide 3 — Session 2 at a glance**

[ON SCREEN] Four outcomes; agenda with break at 0:48.

[SAY] Four outcomes today. You can deliver a five-minute live demo and answer three minutes of questions with evidence. You can evaluate limitations, risks, and responsible-use requirements. You can reflect on the course arc and choose a next step. And you can submit an assessment-ready portfolio with honest evidence labels. The agenda: twenty minutes of welcome, format, rubric, and demo coaching. Demo block one from 0:22 to 0:48, then a ten-minute break at 0:48. Demo block two from 1:00 to 1:24. Peer review from 1:24 to 1:30. The last fifteen minutes cover reflection, outcomes, the roadmap, the portfolio checklist, and the close. Six slots in total, each five minutes plus three minutes of questions.

[DO] Walk the agenda; hold on the break at 0:48 and the second block.

[TRANSITION] Let’s make the format exact.

**[0:06:00–0:09:00] Slide 4 — Run of show and the 5 + 3 format**

[ON SCREEN] Format table: length, slots, handoff, no live debugging, evidence, files.

[SAY] Five minutes of demo and three minutes of questions. A visible timer signals at one minute remaining and at zero. Two blocks of three slots; if the class is larger, the instructor will use parallel rooms or extend the blocks. The next presenter sets up during the previous presenter’s questions, and the stage manager confirms the model and camera are ready. No live debugging: if the live demo stalls for more than thirty seconds, switch to the next fallback rung. Every claim carries its evidence level. And all files live on local disk: slides, video, static images, and logs. Nothing depends on the network. The audience fills in a peer-review form during each demo.

[DO] Point to “5 + 3”, “no live debugging”, and “local disk”.

[TRANSITION] Here is exactly how the ten points for today are earned.

**[0:09:00–0:12:00] Slide 5 — How today is assessed**

[ON SCREEN] 50-point table (10/20/10/10); the four feedback dimensions; the four performance levels.

[SAY] Today is the last ten points of the fifty-point capstone. The proposal and checkpoints were ten points at the end of Week 10. The working artifact and on-device benchmark were twenty points, and the technical report ten points, both due in Session 1. Today is the demo and presentation, ten points. The level reflects four feedback dimensions: the working demonstration and evidence, clarity and structure, defense in questions, and professionalism and fallback readiness. Graders use four levels: Exemplary, Proficient, Developing, and Beginning, and they look for observable evidence rather than polish. The rubric is in the capstone package and was shared with the assignment. If you are asked a question you cannot answer, “we did not measure that” is a valid, strong answer. A false claim costs more than a gap.

[DO] Point at the 50-point table, then the four feedback dimensions and the four performance levels.

[TRANSITION] Five minutes goes quickly. Here is a structure that fits.

**[0:12:00–0:14:30] Slide 6 — Anatomy of a strong 5-minute demo**

[ON SCREEN] Five beats with timings; “one false claim undoes ten true ones”.

[SAY] Five beats. Thirty seconds: the problem, the user, the constraint, and the success metric. Forty-five seconds: the pipeline, from camera through preprocessing, the `.cvimodel` on the NPU, postprocessing, and output, naming the evidence at each stage. Two minutes: the live run. Show one easy case and one hard or failed case; that contrast is more convincing than five successes. One minute: the evidence. One accuracy table with the delta in percentage points, one latency table with mean, P50, P95, and P99, plus memory and thermal, each with its evidence level. Forty-five seconds: limitations and next step. Thirty plus forty-five plus one hundred twenty plus sixty plus forty-five equals three hundred seconds. One false claim undoes ten true ones.

[DO] Write the five numbers 30 / 45 / 120 / 60 / 45 on the board.

[TRANSITION] Claim safety deserves its own slide.

**[0:14:30–0:17:30] Slide 7 — Evidence honesty: say where every number came from**

[ON SCREEN] Three-row evidence table: host simulator, simulator, board; safe wording; never-say rule.

[SAY] Put the three evidence levels side by side. Host-simulated: you may claim that stages connect, parity passes, and the protocol works. Safe wording: on a laptop host simulator, the synthetic sample passed ten of ten checks and parity was 2.4 times ten to the minus seven. Simulator: you may claim the compiler path and an accuracy proxy. Safe wording: in the Week 9 TPU simulator, INT8 scored 97.75 percent versus 97.80 percent FP32 on 2,000 images, minus 0.05 percentage points. Board-verified: you may claim on-device accuracy, latency, memory, and thermal. Safe wording: on the LicheeRV Nano, median inference was a number of milliseconds over a number of runs at batch one, with the board revision stated. Never say “the board runs at 51 FPS” when 51.31 came from a synthetic log. One image on 2,000 is 0.05 percentage points.

[DO] Point to each row; underline “never say”; hold on “one image on 2,000 = 0.05 pp”.

[TRANSITION] Questions are where evidence is tested live.

**[0:17:30–0:20:00] Slide 8 — Q&A playbook**

[ON SCREEN] Five expected questions; formula for answers; “if you do not know”; keep the log visible.

[SAY] Prepare for these five questions. One: what is the accuracy delta in percentage points, on how many test images, and from which evidence level? Two: what is your P99 end-to-end latency, and does it meet your frame budget? Three: why this model, resolution, and calibration set, and what did you try and reject? Four: what are the biggest limitations, and what would you measure next? Five: what happens on a frame outside your dataset, and who is affected if you are wrong? Every answer has the same shape: a number, a condition, and a limitation. If you do not know, say “we did not measure that”, name the check you would run, and stop. Keep one slide or log on screen that shows the number being discussed so the audience can verify it with you.

[DO] Point to the five questions; hold on “a number, a condition, and a limitation”.

[TRANSITION] Let’s start the first demo block.

**[0:20:00–0:22:00] Slide 9 — Live demo block 1 — cue card**

[ON SCREEN] Presenter checklist; stage manager signals; fallback signal; audience peer-review instruction.

[SAY] Cue the first block. Three slots, five minutes each with three minutes of questions. Presenters: run your pre-flight before walking up. Power, camera, model hash, one live frame already tested, fallback files on local disk. Stage manager: start the timer at the first word, and signal at four minutes, five minutes, and eight minutes. One raised hand means switch to the next fallback rung without discussion. Audience: fill in the peer-review form during each demo. Two strengths, one improvement, one question, each tied to evidence you saw. Our first presenter is ready.

[DO] Cue the stage manager; cut to stage camera; start the visible timer.

[TRANSITION] Slot one begins now.

**[0:22:00–0:48:00] Slide 10 — Live demo block 1 — slots 1–3**

[ON SCREEN] Run-of-show table with slots 1–3 and fallback rungs; reminder: evidence, not a magic trick.

[SAY] Three slots: one from 0:22, two from 0:30, three from 0:38, with a two-minute buffer at 0:46 for handoff and reset. Each presenter gets five minutes and three minutes of questions. The stage manager keeps time. If a presenter raises a hand, switch to the next fallback rung and continue. Audience, complete your peer-review forms as you watch. The demo is evidence, not a magic trick: say what is real, what is simulated, and what is missing.

[ACTIVITY — 26 min] Live demos, slots 1–3: 0:22–0:30, 0:30–0:38, 0:38–0:46; handoff and reset 0:46–0:48. Stage camera; visible slot timer. Instructor monitors fallback signals; audience completes peer-review forms.

[DO] Cut to stage camera for each slot; show timer; return to slide between slots. At 0:48 take the break.

[BREAK — 10 minutes]

**[0:58:00–1:00:00] Slide 11 — Live demo block 2 — cue card**

[ON SCREEN] Same format; re-verify power and camera; five Q&A questions; peer-review deadline before 1:30.

[SAY] Welcome back. Block two has the same format: three slots, five minutes plus three minutes each. The break was a hard reset: verify power and the camera once more. Keep the five questions ready: accuracy delta, P99 against budget, calibration source, top limitation, and out-of-distribution behaviour. Peer reviewers, finish your assigned form before 1:30. Our fourth presenter is ready.

[DO] Cue the stage manager; start the timer for slot four.

[TRANSITION] Slot four begins now.

**[1:00:00–1:24:00] Slide 12 — Live demo block 2 — slots 4–6**

[ON SCREEN] Run-of-show table for slots 4–6; note on keeping five minutes each if running behind.

[SAY] Three slots: four from 1:00, five from 1:08, six from 1:16, and handoff to peer review at 1:24. Same signals at four, five, and eight minutes. If the session is running behind, keep the five-minute demos and combine question time into a short panel at the end; the stage manager records that decision. Audience, continue the peer-review forms. Thank you to all six presenters.

[ACTIVITY — 24 min] Live demos, slots 4–6: 1:00–1:08, 1:08–1:16, 1:16–1:24. Stage camera; visible slot timer. At 1:24 hand off to peer review.

[DO] Cut to stage camera for each slot; hold the timer; at 1:24 switch to the peer-review slide.

**[1:24:00–1:27:00] Slide 13 — Peer review: give feedback the rubric can use**

[ON SCREEN] Peer-review fields table: two strengths, one improvement, one question, evidence check, rating; “review the evidence, not the person”.

[SAY] Peer review is formative: the instructor assigns grades, and your forms inform the discussion. Each of you has been assigned a peer, watched their demo, and has their report summary. The form asks for two strengths that are specific and evidence-based, one improvement tied to a rubric criterion and an observable fix, one question you would genuinely ask, a check that every number carried its evidence level, and one rating level per criterion. “Nice demo” is not feedback. “The parity check reported 2.4 times ten to the minus seven” is feedback. Review the evidence, not the person. Three minutes to complete the form for your assigned peer; then exchange forms before you leave.

[DO] Hold up the peer-review form; point to “observable” examples.

[TRANSITION] Take the next three minutes to write.

**[1:27:00–1:30:00] Slide 14 — Peer review work block**

[ON SCREEN] Three steps: complete the form, exchange, audit each comment for an observable reference.

[SAY] Three minutes. Complete the form for your assigned peer. Try to make every comment name something observable: a number, a slide, a file, or a behaviour you saw. Exchange forms before you leave and keep a copy for your portfolio reflection. The instructor collects the ratings to inform the discussion; grades stay with the instructor. If you are stuck, ask: what is the single evidence gap I would fix next?

[ACTIVITY — 3 min] Students complete peer-review forms; instructor collects a sample; classroom camera.

[DO] Keep a visible three-minute timer; collect forms at 1:30.

[TRANSITION] Now step back and look at the twelve-week arc.

**[1:30:00–1:33:30] Slide 15 — Course reflection: the arc from Python to capstone**

[ON SCREEN] Course-arc diagram: Weeks 1–6 foundations, Weeks 7–12 edge AI; reflection prompts.

[SAY] Look at the whole arc. Weeks one to six built the foundations: Python, data analysis, classical machine learning, neural networks, PyTorch, and CNNs. Weeks seven to twelve turned them into edge engineering: constraints, optimization, TPU-MLIR, board inference, the YOLO workflow, and the capstone. Pick one thing each week gave you: a debugging habit, a formula, a tool, or a way of checking evidence. Then notice what changed in how you think. “It works on my laptop” became “here is the protocol, the split, and the evidence level.” What surprised you? Usually these three: preprocessing is the hardest part; latency is a distribution, not a number; and quantization is a measurement, not a button. Turn to the person next to you and name your single biggest change in thinking.

[PAUSE 45 s] Pair-share; timer card “What changed in how you think?”

[REVEAL] Take two short answers; connect them to the evidence habits.

[DO] Point along the two rows of the arc; let the pair-share run.

[TRANSITION] Here is what those twelve weeks let you do.

**[1:33:30–1:35:30] Slide 16 — What you can do now**

[ON SCREEN] CO1–CO8 mapped to evidence you can produce; “able to learn the next layer with evidence”.

[SAY] Map the course outcomes to what you can now produce. CO1 and CO2: Python data analysis with NumPy, Pandas, and Matplotlib, and classical models with metrics. CO3 and CO4: neural networks from scratch in NumPy, PyTorch training loops, and CNN training with error analysis. CO5 and CO6: edge constraints, optimization trade-offs, ONNX export, and TPU-MLIR compilation to INT8 `.cvimodel`. CO7: `cviruntime` deployment, a camera pipeline, and honest on-device benchmarking. CO8: a scoped, integrated, documented, and defended capstone. You are not done with AI; you are now able to learn the next layer with evidence rather than hype.

[DO] Point across the table; hold on CO8.

[TRANSITION] So what comes next? Four directions.

**[1:35:30–1:38:30] Slide 17 — Next-step roadmap: four directions**

[ON SCREEN] Four-row table: TinyML and microcontrollers; advanced NPU and RISC-V; MLOps and monitoring; efficient generative AI at the edge — what to learn and a first project.

[SAY] Four directions. TinyML and microcontrollers: quantization for small devices and on-device sensing; a first project is a battery-powered sensor classifier with measured latency and energy. Advanced NPU and RISC-V: board SDK and runtime details, operator lowering, multi-model pipelines; profile two models sharing one NPU and measure memory and thermal behaviour. MLOps and monitoring: data and model versioning, drift checks, evaluation harnesses, deployment rollback; a first project is a benchmark dashboard generated from logs, like Demo 2. Efficient generative AI at the edge: efficient architectures, quantization, distillation, and memory bandwidth; the first project is to measure a compact generative model’s latency and memory on an edge device. Choose one direction and one measurable thirty-day outcome. Do not choose all four.

[DO] Point to each row; pause on “choose one”.

[TRANSITION] Turn that choice into a plan.

**[1:38:30–1:40:00] Slide 18 — Your 30-day next step**

[ON SCREEN] Four weekly steps; habits to keep.

[SAY] A four-week plan. Week one: pick one direction and write a one-page scope with a measurable target. Week two: build the smallest end-to-end version and collect a small clean dataset. Week three: measure accuracy, latency, and memory with a recorded protocol and evidence labels. Week four: write a short report and demo it to a peer, listing what you could not measure. Keep the habits: held-out split, parity check, warm-up plus percentiles, evidence labels, and honest limitations. These habits transfer to any edge project, whatever tools replace this course’s stack.

[DO] Write the four weeks on the board; point to “habits”.

[TRANSITION] Before you publish anything, this checklist.

**[1:40:00–1:43:00] Slide 19 — Portfolio and publishing checklist**

[ON SCREEN] Six checkboxes: consent, privacy, IP and licenses, accuracy of claims, board facts, approval; integrity rule.

[SAY] This checklist matters more than any single grade. Consent: people in images or video gave permission for this use. Privacy: no faces, names, IDs, or personal data unless consented and necessary; blur or exclude. IP and licenses: dataset licenses, model licenses, and external code are cited and compatible. Accuracy of claims: every public number carries its evidence level and conditions. Board facts: revision, core, runtime version, and model hash are recorded. And approval: nothing is published or deployed without explicit approval from the instructor or Course Director. If you cannot explain a line of the code or defend a number live, do not publish it. A portfolio that is smaller and honest beats a larger one that overclaims.

[DO] Read the six boxes; hold hard on “nothing is published without approval”.

[TRANSITION] That brings us to the close.

**[1:43:00–1:45:00] Slide 20 — Thank you — and what comes next**

[ON SCREEN] Today's logistics; after the course; takeaway; exit ticket.

[SAY] Before you leave: submit your peer-review form, return the board and accessories, and collect your graded feedback. After the course: pick the thirty-day plan, keep the evidence habits, and contact the instructor before publishing anything derived from course data. And here is the takeaway one last time. “A capstone is not a model that works once; it is a pipeline you can explain, measure, document, and repeat.” Again. “A capstone is not a model that works once; it is a pipeline you can explain, measure, document, and repeat.” Your exit ticket is one sentence: what will you build next, and what will you measure to know it works? Thank you to every presenter, every reviewer, and the teaching team. See you online.

[DO] Read the takeaway twice; hold the exit-ticket slide; end recording.

**End of Session 2 script.**
