---
marp: true
theme: week08
paginate: true
size: 16:9
footer: From Scratch to Edge AI · Week 12 · Session 2
---

<!-- _class: lead -->

# Final showcase: demo, defend, reflect

## Week 12 · Session 2 — Final Project & Showcase

105 minutes · Live demos · Peer review · Roadmap

> **Week 12 takeaway:** A capstone is not a model that works once; it is a pipeline you can explain, measure, document, and repeat.

<!--
Speaker notes (0:00–0:01:30). Welcome to the final showcase. Today you present five minutes of demo and evidence, answer three minutes of questions, review a peer, and reflect on the twelve-week arc. State the takeaway sentence. Remind the room of the two rules: every number is labelled by evidence level, and the fallback ladder is a sign of preparation, not failure. Ask presenters to confirm their fallback files are on local disk before the first slot.
-->

---

## Today's purpose

- **Show what runs:** a camera-to-output edge vision pipeline, or the strongest labelled evidence you have plus a clear statement of what is not yet measured.
- **Defend the evidence:** accuracy, latency, memory, and thermal results with protocol and evidence level — not adjectives.
- **Learn from peers:** structured peer review against the same rubric criteria.
- **Close the loop:** reflect on Python → data → ML → neural networks → PyTorch → CNNs → edge AI → optimization → TPU-MLIR → LicheeRV Nano → capstone.
- **Leave with a next step:** a 30-day plan and a portfolio/publishing checklist.

<!--
Speaker notes (0:01:30–0:04:00). Set expectations: today is a demonstration of engineering judgement, not a competition for the highest accuracy. A project with honest limitations and a working fallback can score higher than a flashy demo with no protocol. Point out that every presenter gets five minutes plus three minutes of questions; the audience fills in peer-review forms against the rubric. Then read the course arc aloud as a preview of the reflection later in the session.
-->

---

## Session 2 at a glance

**By the end of this session you can:**

- **LO5** — Deliver a 5-minute live demo and answer 3 minutes of questions with evidence.
- **LO6** — Evaluate limitations, risks, and responsible-use requirements.
- **LO7** — Reflect on the course arc and choose a next step.
- **LO8** — Submit an assessment-ready portfolio with honest evidence labels.

**Agenda:** Welcome & format (20) → Demo block 1 (28) → Break (10) → Demo block 2 (26) → Peer review (6) → Reflection, roadmap & close (15) — total 105 minutes

<!--
Speaker notes (0:04:00–0:06:00). Walk the outcomes and agenda. The first 20 minutes cover the format, assessment, demo anatomy, evidence honesty, and Q&A. Demo block 1 runs from 0:22 to 0:48 with three slots and a handoff buffer, then a ten-minute break at 0:48. Block 2 runs 1:00 to 1:24 with three slots. Peer review is 1:24 to 1:30, and the last fifteen minutes cover reflection, outcomes, the next-step roadmap, the portfolio and publishing checklist, and the close. Announce that the rubric for today's demo is the demo and presentation criterion of the 50-point capstone.
-->

---

## Run of show and the 5 + 3 format

| Element | Rule |
|---|---|
| Length | **5 minutes demo + 3 minutes Q&A**; a visible timer signals 1:00 and 0:00 |
| Slots | Block 1: three slots; Block 2: three slots (adapt to class size; parallel rooms if larger) |
| Handoff | Presenter sets up during the previous Q&A; stage manager confirms model and camera |
| No live debugging | If the live rung stalls for more than 30 seconds, switch to the next fallback |
| Evidence | Every claim carries its level: `BOARD-VERIFIED`, `SIMULATOR`, or `HOST-SIMULATED` |
| Files | Slides, video, static images, and logs on local disk; nothing depends on the network |

<!--
Speaker notes (0:06:00–0:09:00). Walk the run of show. Five minutes of demo and three minutes of questions, timed visibly. Two blocks of three slots each; if the class is larger, use parallel rooms or extend the blocks as the instructor announces. The next presenter sets up while the previous one answers questions. No live debugging: if the live demo stalls for thirty seconds, switch down the fallback ladder; the audience will respect it. Every claim carries its evidence level. And the strongest practical rule: all files live on local disk; nothing depends on the network.
-->

---

## How today is assessed

**Capstone total: 50 points**

| Part | Points | Due |
|---|---:|---|
| Proposal & checkpoints | 10 | End of Week 10 |
| Working artifact + on-device benchmark | 20 | Week 12 Session 1 |
| Technical report | 10 | Week 12 Session 1 |
| **Demo & presentation** | **10** | **Today** |

- **Four feedback dimensions behind the level:** working demonstration and evidence; clarity and structure; defense in Q&A; professionalism and fallback readiness.
- The demo criterion uses the same four levels as the rubric: Exemplary, Proficient, Developing, Beginning.

<!--
Speaker notes (0:09:00–0:12:00). Show where today fits: of the fifty capstone points, the proposal is ten, the artifact and on-device benchmark twenty, the technical report ten, and the demo and presentation ten. Name the four feedback dimensions behind the level: working demonstration and evidence, clarity and structure, defense in questions, and professionalism and fallback readiness. The same four performance levels apply; graders look for observable evidence rather than polish. Tell students the rubric is in the capstone package and was shared with the assignment.
-->

---

## Anatomy of a strong 5-minute demo

| Beat | Time | What the audience needs |
|---|---:|---|
| 1. Problem and user | 0:30 | One concrete task, one constraint, one success metric |
| 2. Pipeline | 0:45 | Camera → preprocess → `.cvimodel` on NPU → postprocess → output; name the evidence at each stage |
| 3. Live run | 2:00 | Frames on the table; show one easy case and one hard case |
| 4. Evidence | 1:00 | One accuracy table with delta in pp; one latency table with P50/P95/P99; memory/thermal; evidence level |
| 5. Limitations and next step | 0:45 | What failed, what you would measure next, which fallback was ready |

- **One false claim undoes ten true ones.** Say "we did not measure that" when you did not.

<!--
Speaker notes (0:12:00–0:14:30). Give students a rehearsable structure. Thirty seconds for the problem, user, constraint, and success metric. Forty-five seconds for the pipeline with the evidence at each stage. Two minutes live: include one easy and one hard or failed case. One minute of evidence: one accuracy table with the delta in percentage points and one latency table with mean, P50, P95, P99, plus memory and thermal, each with its evidence level. Forty-five seconds for limitations and next step. Emphasise that one false claim undoes ten true ones; saying "we did not measure that" is a strong answer.
-->

---

## Evidence honesty: say where every number came from

| Evidence level | What you may claim | Wording that is safe |
|---|---|---|
| `HOST-SIMULATED` | Pipeline stages connect; parity passes; protocol works | "On a laptop host simulator, the synthetic sample passed 10/10 checks and parity was 2.4e-7." |
| `SIMULATOR (not board)` | Compiler path and accuracy proxy on a test subset | "In the Week 9 TPU simulator, INT8 scored 97.75% vs 97.80% FP32 on 2,000 images (−0.05 pp)." |
| `BOARD-VERIFIED` | On-device accuracy, latency, memory, thermal | "On the LicheeRV Nano, median inference was X ms over N runs at batch 1; board rev …" |

- **Never say:** "the board runs at 51 FPS" when the number came from a synthetic or laptop log.
- **One image on 2,000 = 0.05 pp**; state sample counts with every accuracy.

<!--
Speaker notes (0:14:30–0:17:30). Put the three evidence levels side by side with safe wording. Host-simulated evidence can claim that stages connect, parity passes, and the protocol works; the example is the Demo 1 laptop run with ten of ten checks and parity 2.4 times ten to the minus seven. Simulator evidence can claim the compiler path and an accuracy proxy; the example is the Week 9 97.75 versus 97.80 on 2,000 images. Board-verified evidence is the only basis for on-device latency, accuracy, memory, and thermal claims. Call out the dangerous sentence: never say the board runs at 51 FPS when 51.31 came from the synthetic log. Remind them one image on 2,000 is 0.05 points.
-->

---

<!-- _class: compact -->

## Q&A playbook

**Expect these five questions:**

1. "What is the accuracy delta in percentage points, on how many test images, and from which evidence level?"
2. "What is your P99 end-to-end latency, and does it meet your frame budget?"
3. "Why this model, resolution, and calibration set? What did you try and reject?"
4. "What are the biggest limitations, and what would you measure next?"
5. "What happens on a frame outside your dataset — and who is affected if you are wrong?"

- **Answer with a number, a condition, and a limitation.**
- **If you do not know:** "We did not measure that. The check we would run is …" — then stop.
- **Keep one slide or log open** that shows the number being discussed.

<!--
Speaker notes (0:17:30–0:20:00). Prepare students for the five questions the audience will ask. First, the accuracy delta in percentage points, the number of images, and the evidence level. Second, P99 end-to-end latency against the frame budget. Third, why this model, resolution, and calibration set, and what was tried and rejected. Fourth, the biggest limitations and the next measurement. Fifth, behaviour on out-of-distribution frames and who is affected if the system is wrong. Give the formula for every answer: a number, a condition, and a limitation. If they do not know, the correct answer is "we did not measure that; the check we would run is…" and then stop. Keep the slide or log showing the number on screen.
-->

---

## Live demo block 1 — cue card

**Slots 1–3 · 0:22–0:48 · 5 min + 3 min each**

- **Presenter's checklist before walking up:** board powered, camera connected, `.cvimodel` hash matches, one live frame already tested, fallback files on local disk.
- **Stage manager:** starts the timer at the first word; signals at 4:00, 5:00, and 8:00.
- **Signal to fall back:** one raised hand; switch to the next rung without commentary.
- **Audience:** fill the peer-review form during each demo; one strength, one improvement, one question, each tied to evidence you saw.

<!--
Speaker notes (0:20:00–0:22:00). Cue the first block. Three slots, five minutes plus three minutes each. Presenters run their own pre-flight before walking up: power, camera, model hash, one live frame tested, fallback files local. The stage manager starts the timer at the first word and signals at four minutes, five minutes, and eight minutes. Use a raised hand as the fallback signal so the presenter can switch without a discussion. Ask the audience to complete a peer-review form during each demo: one strength, one improvement, one question, each tied to evidence they saw.
-->

---

## Live demo block 1 — slots 1–3

**Run of show**

| Slot | Time | Presenter | Format / fallback rung |
|---|---|---|---|
| 1 | 0:22–0:30 | | ☐ live board ☐ video ☐ static ☐ host simulator |
| 2 | 0:30–0:38 | | ☐ live board ☐ video ☐ static ☐ host simulator |
| 3 | 0:38–0:46 | | ☐ live board ☐ video ☐ static ☐ host simulator |
| Buffer | 0:46–0:48 | — | Handoff and reset |

- **Reminder:** the demo is evidence, not a magic trick. Say what is real, what is simulated, and what is missing.

<!--
Speaker notes (0:22:00–0:48:00). Run the three demo slots. Each presenter gets five minutes and three minutes of questions; the stage manager keeps time and signals at four, five, and eight minutes. The audience completes peer-review forms during the demos. Between slots, the next presenter sets up while the previous one answers questions. If a presenter raises a hand, switch to the next fallback rung and continue. This slot block occupies twenty-six minutes including handoffs; the buffer at the end resets the room before the break. Remind everyone that the demo is evidence, not a magic trick.
-->

---

## Live demo block 2 — cue card

**Slots 4–6 · 1:00–1:24 · 5 min + 3 min each**

- **Same format, same timer, same fallback signal.** The break is a hard reset: verify power and camera once more.
- **Questions to keep ready:** accuracy delta (pp), P99 latency vs budget, calibration source, top limitation, out-of-distribution behaviour.
- **Peer reviewers:** finish the form for your assigned peer before 1:30; be specific and kind.

<!--
Speaker notes (0:58:00–1:00:00). Welcome back from the break and cue block 2. Three slots, same format and timing. Use the break as a hard reset: re-check power and the camera. Keep the five Q&A questions ready. Peer reviewers should finish their assigned form before 1:30, with specific and kind comments. The stage manager restarts the timer at the first word of each slot.
-->

---

## Live demo block 2 — slots 4–6

**Run of show**

| Slot | Time | Presenter | Format / fallback rung |
|---|---|---|---|
| 4 | 1:00–1:08 | | ☐ live board ☐ video ☐ static ☐ host simulator |
| 5 | 1:08–1:16 | | ☐ live board ☐ video ☐ static ☐ host simulator |
| 6 | 1:16–1:24 | | ☐ live board ☐ video ☐ static ☐ host simulator |
| Handoff | 1:24 | — | Move to peer review |

- **If time runs short:** keep slots 4–6 at 5 minutes each and take questions in a combined panel at the end; record the decision in the run sheet.

<!--
Speaker notes (1:00:00–1:24:00). Run the second block of three demo slots, each five minutes plus three minutes of questions, with signals at four, five, and eight minutes. The audience continues peer-review forms. If the session is running behind, keep the five-minute demos and combine the question time into a short panel at the end; the stage manager records that decision. At 1:24 hand off to peer review.
-->

---

## Peer review: give feedback the rubric can use

**Process:** you have been assigned a peer; you watched their demo and have their report summary. Complete the form in 3 minutes.

| Field | What good looks like |
|---|---|
| Two strengths | Specific and evidence-based: "the parity check reported 2.4e-7" not "nice demo" |
| One improvement | Tied to a rubric criterion and an observable fix |
| One question | A question you would actually ask in Q&A |
| Evidence check | Did every number carry its level (board / simulator / host)? |
| Rating | One level per criterion: Exemplary · Proficient · Developing · Beginning |

- **Review the evidence, not the person.** You are not assigning the grade; the instructor does.

<!--
Speaker notes (1:24:00–1:27:00). Explain the peer-review process. Each student has been assigned a peer, watched the demo, and has the report summary. The form asks for two specific strengths, one improvement tied to a rubric criterion, one genuine question, an evidence-level check, and one rating level per criterion. Give examples of specific versus vague feedback. Emphasise that peer review is not grading: the instructor assigns grades, and the review is formative. Keep comments about evidence and design, not personality.
-->

---

## Peer review work block

- **3 minutes:** complete your form for your assigned peer.
- **Exchange:** swap forms with your peer before leaving; keep a copy for your portfolio reflection.
- **Check your own form against this:** every comment names something observable (a number, a slide, a file, or a behaviour you saw).
- **Instructor collects:** ratings inform the class discussion, not the final grade.

<!--
Speaker notes (1:27:00–1:30:00). Give three minutes to complete the peer-review forms. Students exchange forms before leaving and keep a copy for reflection. Ask them to audit their own comments: every comment should name something observable, a number, a slide, a file, or a behaviour they saw. The instructor collects the ratings to inform discussion; grades remain with the instructor. Close this block at 1:30 and move to the course reflection.
-->

---

<!-- _class: compact -->

<!-- _class: compact figure-sm -->

## Course reflection: the arc from Python to capstone

![Course arc: Weeks 1–6 foundations in Python, data, classical ML, neural nets, PyTorch, and CNNs; Weeks 7–12 edge AI, optimization, TPU-MLIR, board inference, YOLO workflow, and capstone](assets/course-arc.svg)

- **Pick one thing each week gave you** — a debugging habit, a formula, a tool, or a way of checking evidence.
- **What changed in how you think?** "It works on my laptop" → "here is the protocol, the split, and the evidence level."
- **Common surprise:** preprocessing is the hardest part; latency is a distribution, not a number.

<!--
Speaker notes (1:30:00–1:33:30). Lead the reflection using the course arc. Weeks 1 to 6 built Python, data analysis, classical machine learning, neural networks, PyTorch, and CNNs. Weeks 7 to 12 turned those into edge engineering: constraints, optimization, TPU-MLIR, board inference, the YOLO workflow, and the capstone. Ask each student to name one thing a week gave them and one habit that changed. Typical answers: "it works on my laptop" became "here is the protocol and the evidence level"; preprocessing is the hardest part; latency is a distribution; quantization is a measurement, not a button.
-->

---

## What you can do now

| Course outcome | Evidence you can now produce |
|---|---|
| CO1–CO2 | Python data analysis with NumPy, Pandas, Matplotlib; scikit-learn models and metrics |
| CO3–CO4 | Neural networks from scratch in NumPy; PyTorch training loops; CNN training and error analysis |
| CO5–CO6 | Edge constraints; optimization trade-offs; ONNX export; TPU-MLIR INT8 `.cvimodel` |
| CO7 | `cviruntime` deployment, camera pipeline, and honest on-device benchmarking |
| CO8 | A scoped, integrated, documented, and defended edge AI capstone |

- **You are not "done with AI"; you are now able to learn the next layer with evidence.**

<!--
Speaker notes (1:33:30–1:35:30). Map the course outcomes to what students can now produce. CO1 and CO2: Python data analysis and classical models with metrics. CO3 and CO4: neural networks from scratch, PyTorch training, and CNN error analysis. CO5 and CO6: edge constraints, optimization trade-offs, ONNX export, and TPU-MLIR compilation. CO7: cviruntime deployment, camera pipeline, and honest benchmarking. CO8: the capstone. Close with the message that the course is a foundation: they can now learn the next layer with evidence rather than hype.
-->

---

## Next-step roadmap: four directions

| Direction | What to learn next | A first project |
|---|---|---|
| **TinyML and microcontrollers** | Quantization for microcontrollers; on-device keyword or gesture models | A battery-powered sensor classifier with measured latency and energy |
| **Advanced NPU and RISC-V** | Board SDK and CV18xx runtime details; operator lowering; multi-model pipelines | Profile two models sharing one NPU; measure memory and thermal |
| **MLOps and monitoring** | Data and model versioning; drift checks; evaluation harnesses; deployment rollback | A benchmark dashboard generated from logs, like Demo 2 |
| **Efficient generative AI at the edge** | Efficient architectures; quantization; distillation; memory-bandwidth limits | Measure a compact generative model's latency and memory on an edge device |

- **Choose one direction and one measurable 30-day outcome.**

<!--
Speaker notes (1:35:30–1:38:30). Present four directions without hype. TinyML and microcontrollers: quantization for small devices and on-device sensing; a first project is a battery-powered sensor classifier with measured latency and energy. Advanced NPU and RISC-V: board SDK details, operator lowering, multi-model pipelines; profile two models sharing one NPU. MLOps and monitoring: versioning, drift checks, evaluation harnesses, rollback; a benchmark dashboard generated from logs. Efficient generative AI at the edge: efficient architectures, quantization, distillation, and memory bandwidth; measure rather than assume. Ask each student to pick one direction and one measurable thirty-day outcome.
-->

---

## Your 30-day next step

- **Week 1:** pick one direction; write a one-page scope with a measurable target.
- **Week 2:** build the smallest end-to-end version; collect a small clean dataset.
- **Week 3:** measure accuracy, latency, memory; record the protocol and evidence labels.
- **Week 4:** write a short report and demo it to a peer; list what you could not measure.
- **Keep the habits:** held-out split, parity check, warm-up + percentiles, evidence labels, honest limitations.

<!--
Speaker notes (1:38:30–1:40:00). Turn the roadmap into a four-week plan. Week one: choose a direction and write a one-page scope with a measurable target. Week two: build the smallest end-to-end version and collect a small clean dataset. Week three: measure accuracy, latency, and memory with a recorded protocol and evidence labels. Week four: write a short report and demo it to a peer, listing what you could not measure. The habits carry over: held-out split, parity check, warm-up plus percentiles, evidence labels, and honest limitations.
-->

---

## Portfolio and publishing checklist

**Before anything leaves the classroom, check every line:**

- [ ] **Consent:** people in images or video gave permission for this use.
- [ ] **Privacy:** no faces, names, IDs, or personal data unless consented and necessary; blur or exclude.
- [ ] **IP and licenses:** dataset licenses, model licenses, and external code are cited and compatible.
- [ ] **Accuracy of claims:** every public number carries its evidence level and conditions.
- [ ] **Board facts:** revision, core, runtime version, model hash are recorded.
- [ ] **Approval:** **nothing is published or deployed without explicit approval** from the instructor / Course Director.

> **Rule:** if you cannot explain a line of the code or defend a number live, do not publish it.

<!--
Speaker notes (1:40:00–1:43:00). This checklist matters more than any single grade. Consent for people appearing in images or video. Privacy: no faces, names, IDs, or personal data unless consented and necessary; blur or exclude. IP and licenses for datasets, models, and external code, cited and compatible. Accuracy of public claims: every number carries its evidence level and conditions. Board facts: revision, core, runtime version, and model hash. And the hard rule: nothing is published or deployed without explicit approval from the instructor or Course Director. Add the integrity test: if you cannot explain a line of the code or defend a number live, do not publish it.
-->

---

## Thank you — and what comes next

- **Today:** submit your peer-review form; return the board and accessories; collect your graded feedback.
- **After the course:** pick the 30-day plan, keep the evidence habits, and contact the instructor before publishing anything derived from course data.
- **The takeaway, one last time:** a capstone is not a model that works once; it is a pipeline you can explain, measure, document, and repeat.

> **Exit ticket:** In one sentence, what will you build next, and what will you measure to know it works?

<!--
Speaker notes (1:43:00–1:45:00). Close the session. Collect peer-review forms, return boards and accessories, and tell students when feedback will be available. Ask them to choose their thirty-day plan, keep the evidence habits, and contact the instructor before publishing anything derived from course data. Read the takeaway sentence one final time. Collect the exit ticket: in one sentence, what will you build next, and what will you measure to know it works? Thank the students and the teaching team.
-->
