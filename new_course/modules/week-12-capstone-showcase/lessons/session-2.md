# Week 12 · Session 2 — Final showcase: demo, defend, reflect

| Field | Value |
|---|---|
| **Module** | Week 12 — Final Project & Showcase (From Scratch to Edge AI) |
| **Session** | 2 of 2 |
| **Duration** | 105 minutes (fits a 90–120 minute slot) |
| **Audience** | University students and hobbyists who completed Weeks 1–11 and Session 1 |
| **Prerequisites** | Session 1; a submitted working artifact and technical report (or clearly labelled host/simulator evidence); a 5-minute demo plan and fallback files |
| **Materials** | Session 2 slides; `capstone/demo-day-guide.md`; `capstone/peer-review-form.md`; `assignment/rubric.md`; presenter boards, cameras, `.cvimodel` files, local fallback files, and a visible timer |
| **Learning objectives addressed** | LO5 (present and defend), LO6 (limitations and responsible use), LO7 (course reflection and next steps), LO8 (assessment-ready portfolio); LO1–LO4 reinforced through peer review |

> **Week 12 takeaway:** A capstone is not a model that works once; it is a pipeline you can explain, measure, document, and repeat.

## Session plan

| Time | Section | Content |
|---|---|---|
| 0:00–0:20 | 1. Welcome, format, and demo coaching | Showcase format, 50-point rubric, demo anatomy, evidence honesty, Q&A playbook. |
| 0:20–0:48 | 2. Live demo block 1 | Three slots: 5-minute demo + 3-minute Q&A each, plus handoff buffer. |
| 0:48–0:58 | Break | — |
| 0:58–1:24 | 3. Live demo block 2 | Three slots: 5-minute demo + 3-minute Q&A each. |
| 1:24–1:30 | 4. Peer review | Form completion, exchange, evidence-based feedback. |
| 1:30–1:45 | 5. Reflection, roadmap, portfolio, close | Course arc, outcomes, four next-step directions, 30-day plan, publishing checklist, exit ticket. |

## 1. The showcase format

The final session is a demonstration of engineering judgement, not a competition for the highest accuracy. A project with honest limitations and a working fallback can score higher than a flashy demo with no protocol.

Each presenter gets **5 minutes of demo and 3 minutes of Q&A**. A visible timer signals at one minute remaining and at zero. The class runs two blocks of three slots; larger classes may use parallel rooms or extended blocks, as the instructor announces. The next presenter sets up during the previous presenter's questions, and the stage manager confirms that the model and camera are ready.

Three rules keep the showcase fair:

- **No live debugging.** If the live run stalls for more than 30 seconds, switch to the next fallback rung without commentary. Debugging on stage uses time that belongs to the audience and to the next presenter.
- **Every claim carries its evidence level.** Board-verified, simulator, or host-simulated: say which one, in the caption or the sentence.
- **Files live on local disk.** Slides, video, static images, and logs are stored locally; nothing depends on the network.

The fallback ladder, rehearsed before the session, has four rungs: live board demo; recorded video of the same run; static images plus saved logs; host simulator. Using a lower rung is good preparation, not failure.

## 2. How the capstone and today's demo are assessed

The course grade gives the capstone 50%. Within the capstone:

| Part | Points | Share of capstone | Due |
|---|---:|---:|---|
| Proposal and checkpoints | 10 | 20% | End of Week 10 |
| Working artifact + on-device benchmark | 20 | 40% | Week 12 Session 1 |
| Technical report | 10 | 20% | Week 12 Session 1 |
| Demo and presentation | 10 | 20% | Today |

The arithmetic: 10 + 20 + 10 + 10 = 50, and 10/50 = 20%, 20/50 = 40%, 10/50 = 20%, 10/50 = 20%. If a student earns 8, 16, 8, and 9 on the four parts, the capstone total is 8 + 16 + 8 + 9 = 41 of 50 (82%). Weighted at 50% of the course grade, that contributes 41 of 100 course points.

Today's ten points are awarded as one of four performance levels, using the same rubric shared with the assignment:

| Level | Points (of 10) | Observable evidence |
|---|---:|---|
| **Exemplary** | 9–10 | Live demo or rehearsed fallback runs; every claim labelled by evidence level; accurate numbers with conditions; clear 5-minute structure; strong, honest Q&A; fallback ready and practised; limitations specific |
| **Proficient** | 7–8 | Demo runs with a minor hitch; most claims labelled; numbers mostly consistent; clear structure with one timing slip; solid Q&A; fallback present; limitations stated |
| **Developing** | 4–6 | Demo works only after troubleshooting or relies on an unlabelled substitute; some claims unsupported or mislabelled; structure unclear or over time; weak Q&A; fallback improvised; limitations generic |
| **Beginning** | 0–3 | Demo does not run and no usable fallback; claims contradict evidence or are fabricated; no structure; cannot explain the work; no limitations |

Four feedback dimensions sit behind the level: the working demonstration and evidence; clarity and structure; defense in Q&A; professionalism and fallback readiness. The instructor records a level from the observable evidence, not from polish.

Two grading principles follow from the assessment plan. First, **evidence over recall**: a working pipeline with a labelled host run and a stated limitation earns more than an overclaimed board result. Second, **honest measurement**: benchmarks must state hardware, runtime, batch size, warm-up, number of runs, and dataset split; unreproducible numbers do not earn full credit. A false claim costs more than an admitted gap.

## 3. Anatomy of a strong 5-minute demo

Five minutes is 300 seconds. Split it deliberately:

| Beat | Time | What the audience needs |
|---|---:|---|
| 1. Problem and user | 30 s | One concrete task, one constraint, one success metric |
| 2. Pipeline | 45 s | Camera → preprocess → `.cvimodel` on the NPU → postprocess → output; evidence at each stage |
| 3. Live run | 120 s | Frames on the table; one easy case and one hard case |
| 4. Evidence | 60 s | Accuracy table with delta in percentage points; latency table with mean/P50/P95/P99; memory/thermal; evidence level |
| 5. Limitations and next step | 45 s | What failed, what you would measure next, which fallback was ready |

Check: 30 + 45 + 120 + 60 + 45 = 300 seconds. Rehearse out loud with a visible timer at least twice; silent rehearsal does not reveal overruns.

**Worked example — adjusting the beats.** Suppose your live run needs 60 seconds and your evidence needs 75 seconds. With the problem beat at 30 seconds and limitations at 45 seconds, the total so far is 30 + 60 + 75 + 45 = 210 seconds, leaving 90 seconds for the pipeline beat (300 − 210 = 90). If the original pipeline beat was 45 seconds, you have 45 seconds of slack; add a second hard case to the live run rather than rushing the evidence.

**The evidence beat.** One accuracy table and one latency table are enough if they are complete. For the accuracy table, state the model variants, split size, correct counts, accuracies, and the delta in percentage points. For latency, state the protocol (warm-up, timed runs, batch size, device, runtime), the mean, P50, P95, and P99, and whether the timing is inference or end-to-end. For the Week 9 verified simulator subset, the accuracy line is: FP32 97.80% (1,956/2,000) versus INT8 97.75% (1,955/2,000), a delta of −0.05 percentage points, labelled simulator, not board. For the Demo 2 synthetic log, the latency line is: mean 19.489 ms (51.31 FPS), P99 25.081 ms; end-to-end mean 24.818 ms (40.29 FPS), P99 30.526 ms, max 34.002 ms, labelled synthetic. Say the label aloud; the audience should never have to guess the evidence level.

**The live run.** Show one easy case and one hard case. The hard case is more informative than five successes: it shows where the model fails and whether you know why. If the live run fails, switch to the fallback file and continue the same five beats; do not narrate a repair attempt.

## 4. Evidence honesty and Q&A

Three evidence levels were introduced in Session 1. In the demo:

- **Host-simulated:** "On a laptop host simulator, the synthetic sample passed 10 of 10 checks and preprocessing parity was 2.4 × 10⁻⁷."
- **Simulator:** "In the Week 9 TPU simulator, INT8 scored 97.75% versus 97.80% FP32 on 2,000 images, minus 0.05 percentage points."
- **Board-verified:** "On the LicheeRV Nano, median inference was X ms over N runs at batch 1; board revision Y, runtime Z."

Never say "the board runs at 51 FPS" when 51.31 came from a synthetic log. One image on 2,000 images is 0.05 percentage points; state sample counts with every accuracy.

**Expected Q&A.** Three minutes is 180 seconds. Five questions at roughly 35 seconds each is 175 seconds, so expect fewer questions than you prepared for; answer tightly:

1. "What is the accuracy delta in percentage points, on how many test images, and from which evidence level?"
2. "What is your P99 end-to-end latency, and does it meet your frame budget?"
3. "Why this model, resolution, and calibration set? What did you try and reject?"
4. "What are the biggest limitations, and what would you measure next?"
5. "What happens on a frame outside your dataset — and who is affected if you are wrong?"

Every answer has the same shape: **a number, a condition, and a limitation**. If you do not know, say "we did not measure that", name the check you would run, and stop. That is a complete, honest answer. Keep one slide or log on screen showing the number under discussion so the audience can verify it with you.

**Worked example — rewriting a claim.** "The board runs at 51 FPS." The 51.31 figure came from the synthetic Demo 2 log, and the end-to-end tail reaches 34.002 ms. Evidence-backed rewrite: "On the synthetic illustrative host profile, mean inference latency was 19.489 ms (51.31 FPS) and mean end-to-end latency was 24.818 ms (40.29 FPS); end-to-end P99 was 30.526 ms and max 34.002 ms, above the 33.3 ms budget for 30 FPS. No on-board latency was measured." That sentence is longer but survives a follow-up question.

## 5. Peer review

Peer review is formative: the instructor assigns grades, and the forms inform the class discussion. Each student is assigned a peer, watched their demo, and has the report summary. The form asks for:

- **Two strengths**, specific and evidence-based. "The parity check reported 2.4 × 10⁻⁷" is feedback; "nice demo" is not.
- **One improvement** tied to a rubric criterion and an observable fix.
- **One question** you would genuinely ask in Q&A.
- **An evidence check:** did every number carry its level?
- **One rating level per criterion:** Exemplary, Proficient, Developing, or Beginning.

Good feedback names something observable: a number, a slide, a file, or a behaviour. "Add the calibration count to the accuracy caption" is actionable. "Make it better" is not. Review the evidence, not the person.

## 6. Course reflection and outcomes

The course arc runs through twelve weeks. Weeks 1–6 built foundations: Python; data analysis with NumPy, Pandas, and Matplotlib; classical machine learning and metrics; neural networks from scratch; PyTorch training loops; and convolutional neural networks. Weeks 7–12 turned them into edge engineering: edge constraints and benchmark plans; optimization with ONNX and quantization; TPU-MLIR compilation; board inference with `cviruntime` and a camera; the Label Studio → YOLO workflow; and the capstone.

The course outcomes map to what you can now produce:

| Outcome | Evidence |
|---|---|
| CO1–CO2 | Python data analysis; classical models and evaluation metrics |
| CO3–CO4 | Neural networks from scratch in NumPy; PyTorch training; CNN error analysis |
| CO5–CO6 | Edge constraints and trade-offs; ONNX export; TPU-MLIR INT8 `.cvimodel` |
| CO7 | `cviruntime` deployment, camera pipeline, honest on-device benchmarking |
| CO8 | A scoped, integrated, documented, and defended capstone |

Two habits are worth naming because they transfer to any future project: **"it works on my laptop" became "here is the protocol, the split, and the evidence level"**, and **quantization is a measurement, not a button**. Preprocessing is usually the hardest part; latency is a distribution, not a number.

## 7. Next-step roadmap and a 30-day plan

Four directions, each with a first project:

| Direction | What to learn next | A first project |
|---|---|---|
| **TinyML and microcontrollers** | Quantization for small devices; on-device sensing models | A battery-powered sensor classifier with measured latency and energy |
| **Advanced NPU and RISC-V** | Board SDK details, operator lowering, multi-model pipelines | Profile two models sharing one NPU; measure memory and thermal |
| **MLOps and monitoring** | Versioning, drift checks, evaluation harnesses, rollback | A benchmark dashboard generated from logs, like Demo 2 |
| **Efficient generative AI at the edge** | Efficient architectures, quantization, distillation, memory bandwidth | Measure a compact generative model's latency and memory on an edge device |

Choose one direction and one measurable 30-day outcome, not all four. A four-week plan:

1. **Week 1:** pick one direction and write a one-page scope with a measurable target.
2. **Week 2:** build the smallest end-to-end version and collect a small clean dataset.
3. **Week 3:** measure accuracy, latency, and memory; record the protocol and evidence labels.
4. **Week 4:** write a short report and demo it to a peer; list what you could not measure.

Keep the habits: held-out split, parity check, warm-up plus percentiles, evidence labels, honest limitations.

## 8. Portfolio and publishing checklist

Before anything leaves the classroom, check every line:

- **Consent:** people in images or video gave permission for this use.
- **Privacy:** no faces, names, IDs, or personal data unless consented and necessary; blur or exclude.
- **IP and licenses:** dataset licenses, model licenses, and external code are cited and compatible.
- **Accuracy of claims:** every public number carries its evidence level and conditions.
- **Board facts:** revision, core, runtime version, and model hash are recorded.
- **Approval:** **nothing is published or deployed without explicit approval** from the instructor or Course Director.

Add an integrity test: if you cannot explain a line of the code or defend a number live, do not publish it. A portfolio that is smaller and honest beats a larger one that overclaims. The course's academic integrity policy treats fabricated benchmark results and AI-generated work presented as one's own without understanding as violations; the "Tools used" disclosure is part of every submission.

## 9. Check your understanding

**Check 1.** Your demo beats are: problem 30 s, pipeline 60 s, live run 60 s, evidence 75 s, limitations 45 s. Does this fit 5 minutes? If not, what do you change?

<details><summary>Show answer</summary>

Total = 30 + 60 + 60 + 75 + 45 = 270 s, which fits within 300 s with 30 s of slack. No change is required; use the slack for a second hard case in the live run or one more Q&A point. If a beat were increased to 300+ s, cut the live run or evidence, not the problem or limitations.
</details>

**Check 2.** A student earns 9/10 on the proposal, 17/20 on the artifact and benchmark, 8/10 on the report, and 8/10 on the demo. What is the capstone total, its percentage, and its contribution to a course grade where the capstone is weighted 50%?

<details><summary>Show answer</summary>

Total = 9 + 17 + 8 + 8 = 42 of 50. Percentage = 42/50 × 100 = 84%. Weighted contribution = 84% × 0.50 = 42% of the course grade, i.e. 42 of 100 course points.
</details>

**Check 3.** Rewrite this claim using the evidence rules: "Our INT8 model is 97.75% accurate and runs in 19.5 ms on the LicheeRV Nano."

<details><summary>Show answer</summary>

The 97.75% is from the verified Week 9 TPU simulator on 2,000 MNIST test images, not the board; the 19.489 ms is from the synthetic Demo 2 host profile, not the board. Rewrite: "On the verified Week 9 TPU simulator subset (2,000 images), the INT8 `.cvimodel` scored 97.75% versus 97.80% FP32 (−0.05 pp). On the synthetic illustrative host profile, mean inference latency was 19.489 ms; neither value is an on-board measurement."
</details>

**Check 4.** A peer's demo shows a board-verified accuracy table, a latency table with mean and P95 only, and no calibration source. Give one specific strength, one improvement, and one question.

<details><summary>Show answer</summary>

Strength: "The accuracy table is labelled board-verified with correct counts and a −0.05 pp delta." Improvement: "Add P99 and the sample count, and state whether latency is inference or end-to-end." Question: "Which calibration images were used, and were they from the training split?" Each comment names something observable and ties to a rubric criterion.
</details>

**Check 5.** Why is "we did not measure that; the check we would run is …" a stronger Q&A answer than improvising a number?

<details><summary>Show answer</summary>

An improvised number violates honest measurement and can be checked live; it damages trust in every other number. A clear statement of what was not measured, plus the specific check you would run, demonstrates understanding of the protocol and the limitation, which is what the rubric rewards.
</details>

## 10. Common misconceptions

1. **"A flashy demo earns the marks."** The rubric rewards working evidence, honest labels, structure, and defense. A quieter demo with complete, labelled tables and a rehearsed fallback can score higher.
2. **"Admitting a gap loses points."** Unmeasured claims are penalised far more than stated limitations. "We did not measure that; the check we would run is …" is the correct answer.
3. **"More features in five minutes is better."** A five-minute demo has time for one problem, one pipeline, one live run, one evidence table, and one limitation. Extra features crowd out the evidence.
4. **"Peer review is grading."** Peer review is formative; the instructor assigns grades. Its value is specific, observable feedback against the rubric.
5. **"If it is on my laptop, I can publish it."** Publishing requires consent, privacy review, license compatibility, labelled claims, and explicit approval. Nothing is published or deployed without approval.

## 11. Summary, homework, and preview

The showcase closes the loop: you demonstrate the pipeline, defend the evidence, review a peer, and reflect on the arc from Python to capstone. The takeaway stands: a capstone is not a model that works once; it is a pipeline you can explain, measure, document, and repeat.

**After the session:**

1. Submit your peer-review form and collect graded feedback.
2. Choose one of the four next-step directions and write your one-page 30-day scope.
3. If you plan to publish a portfolio entry, complete the checklist — consent, privacy, licenses, evidence labels, board facts, and approval — before anything leaves the classroom.
4. Keep the habits: held-out split, parity check, warm-up plus percentiles, evidence labels, honest limitations.

There is no next module. The next step is yours: pick one direction, build the smallest end-to-end version, and measure it honestly.
