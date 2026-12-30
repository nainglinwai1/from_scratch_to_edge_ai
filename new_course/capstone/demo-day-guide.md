# Demo Day Guide — Week 12 Final Showcase

**Course:** From Scratch to Edge AI
**When:** Week 12, Session 2 (105 minutes)
**Audience:** Students, instructors, invited guests (with consent)
**Companion files:** `peer-review-form.md`, `rubric.md`, `project-brief.md`

---

## 1. Purpose

The showcase is a demonstration of engineering judgement, not a competition for the
highest accuracy. Each presenter shows a working edge vision pipeline — or the
strongest labelled evidence they have plus a clear statement of what is not yet
measured — defends the evidence in Q&A, reviews a peer, and reflects on the course.

**Takeaway:** A capstone is not a model that works once; it is a pipeline you can
explain, measure, document, and repeat.

## 2. Run of show (105 minutes)

| Time | Segment | What happens |
|---|---|---|
| 0:00–0:08 | Welcome and purpose | Instructor opens; states the format, evidence rules, fallback rule; confirms emergency exits and that recording is consented |
| 0:08–0:20 | Format, rubric, demo coaching | 5 + 3 format; 50-point capstone table; demo feedback dimensions; five beats; evidence levels; Q&A playbook |
| 0:20–0:22 | Block 1 cue | Stage manager confirms slot 1; timer ready; peer-review forms distributed |
| 0:22–0:30 | Slot 1 | 5-minute demo + 3-minute Q&A |
| 0:30–0:38 | Slot 2 | 5-minute demo + 3-minute Q&A |
| 0:38–0:46 | Slot 3 | 5-minute demo + 3-minute Q&A |
| 0:46–0:48 | Buffer | Handoff and reset |
| 0:48–0:58 | Break | 10 minutes |
| 0:58–1:00 | Block 2 cue | Re-check power and camera; slot 4 ready |
| 1:00–1:08 | Slot 4 | 5-minute demo + 3-minute Q&A |
| 1:08–1:16 | Slot 5 | 5-minute demo + 3-minute Q&A |
| 1:16–1:24 | Slot 6 | 5-minute demo + 3-minute Q&A |
| 1:24–1:30 | Peer review | Instructions (1:24–1:27); complete and exchange forms (1:27–1:30) |
| 1:30–1:35:30 | Reflection and outcomes | Course arc, pair-share, CO1–CO8 |
| 1:35:30–1:45 | Roadmap, portfolio, close | Four directions, 30-day plan, publishing checklist, exit ticket, logistics |

**Adapting to class size.** Six slots fit a small class. For larger classes, run
parallel rooms with the same timer and rubric, add a second day, or shorten to
5-minute demos with questions collected for a combined panel at the end. Record the
decision in the run sheet and keep the 5-minute demo limit.

## 3. Roles

| Role | Responsibilities |
|---|---|
| **Instructor / judge** | Enforce time and format; ask one rubric question in Q&A; record Criterion 4 level with observable notes; manage the room and consent |
| **Stage manager** | Confirm the next presenter's model, camera, and fallback files; start the timer at the first word; signal at 4:00, 5:00, and 8:00; watch for the fallback hand signal |
| **Timer** | Visible countdown; green until 4:00, amber 4:00–5:00, red 5:00–8:00 |
| **Presenter(s)** | Deliver the five beats; answer Q&A with "a number, a condition, and a limitation"; switch down the fallback ladder without commentary if needed |
| **Peer reviewers** | Complete one form for the assigned peer during the demo; be specific and kind; submit before leaving |
| **Technical helper (optional)** | Power, HDMI/display, network lock-down, media playback; reset the table between slots |

## 4. The 5-minute demo + 3-minute Q&A format

**Five beats (300 seconds total):**

| Beat | Time | What to show |
|---|---:|---|
| 1. Problem and user | 30 s | One concrete task, one constraint, one success metric |
| 2. Pipeline | 45 s | Camera → preprocess → `.cvimodel` on the NPU → postprocess → output; evidence at each stage |
| 3. Live run | 120 s | Frames on the table; one easy case and one hard case; say what is real and what is simulated |
| 4. Evidence | 60 s | Accuracy table with delta in percentage points; latency table with mean/P50/P95/P99; memory/thermal; evidence level |
| 5. Limitations and next step | 45 s | What failed; what you would measure next; which fallback was ready |

**Signals:** the stage manager signals at 4:00 (one minute left), 5:00 (demo ends),
and 8:00 (Q&A ends). The presenter stops at 5:00 even if mid-sentence; the audience
questions run to 8:00.

**Q&A playbook (180 seconds; about five questions at 35 seconds each):**

1. "What is the accuracy delta in percentage points, on how many test images, and
   from which evidence level?"
2. "What is your P99 end-to-end latency, and does it meet your frame budget?"
3. "Why this model, resolution, and calibration set? What did you try and reject?"
4. "What are the biggest limitations, and what would you measure next?"
5. "What happens on a frame outside your dataset — and who is affected if you are
   wrong?"

Answer shape: **a number, a condition, and a limitation**. If you do not know:
"We did not measure that. The check we would run is …" — then stop. Keep one slide
or log visible with the number under discussion.

## 5. Evidence rules for the demo

Every claim must carry its level:

- `BOARD-VERIFIED` — measured on the LicheeRV Nano with `cviruntime` (and camera
  where applicable); on-device accuracy, latency, memory, thermal.
- `SIMULATOR (not board)` — TPU-MLIR compiler / TPU simulator result (e.g. Week 9:
  97.75% vs 97.80% on 2,000 images, −0.05 pp).
- `HOST-SIMULATED` — laptop ONNX Runtime / synthetic log (e.g. Demo 1: 10/10 checks,
  parity 2.384 × 10⁻⁷; Demo 2: mean 19.489 ms, 51.31 FPS synthetic).

Never say "the board runs at 51 FPS" when the number came from a synthetic or laptop
log. One image on 2,000 images is 0.05 percentage points; state sample counts.

**Where a claim is missing, say so.** "We did not measure temperature" is a
complete answer and is worth more than an invented number.

## 6. Fallback plan (prepare before demo day)

| Rung | Artifact / action | Use when |
|---|---|---|
| **A. Live board demo** | Board + camera + `.cvimodel` + output; fresh frames | Default |
| **B. Recorded video** | Pre-recorded clip of the same run, on local disk (not streamed) | Live setup fails, camera not detected, board does not boot, or live run stalls > 30 s |
| **C. Static images + logs** | Input/output frames, latency chart, run JSON, checklist on local slides | Video will not play or time is short |
| **D. Host simulator** | Laptop `host_sim.py` or Demo 1 notebook on the synthetic sample, labelled `HOST-SIMULATED` | No board available; show the pipeline and method, never claim board results |

**Switch rule:** if the live run stalls for more than 30 seconds, raise a hand and
switch down one rung without debugging. Continue the same five beats; keep the
evidence label honest.

**Pre-flight checklist**

*At T−30 minutes:*

- [ ] Power and data cable packed; board boots; SSH or console works.
- [ ] Board revision and core recorded; model hash matches the conversion log.
- [ ] Camera detected; format and rotation correct; one live frame passes the
      six-stage checklist.
- [ ] Benchmark log and report numbers agree; captions carry evidence levels.
- [ ] Slides/one-pager, fallback video, static images/logs, and host simulator are on
      local disk.
- [ ] Timer and five-beat script ready; peer-review form printed/open.

*At T−5 minutes:*

- [ ] Power and camera re-checked; one live frame run.
- [ ] `.cvimodel` loaded, output visible, fallback queue open.
- [ ] Timer reset; slide 1 visible; notes hidden.
- [ ] Phone/screen notifications off; network not required.

## 7. Peer-review process

1. Each student is assigned one peer (instructor publishes the pairing before the
   session).
2. The reviewer watches the demo and uses the report summary (if provided) to
   complete `peer-review-form.md`.
3. The form asks for two specific strengths, one improvement tied to a rubric
   criterion, one genuine question, an evidence check, and one rating level per
   criterion.
4. Students exchange or submit forms by 1:30. Peer ratings are **formative**: the
   instructor assigns grades; the forms inform the class discussion and the
   presenter's reflection.
5. Feedback rules: name something observable (a number, a slide, a file, a
   behaviour); review the evidence, not the person; do not assign points or a grade.

## 8. Judging and rubric

Today's 10 points are **Criterion 4 — Demo and presentation** of the 50-point
capstone rubric (`rubric.md`). The instructor awards one of four levels:

| Level | Points | Observable evidence |
|---|---:|---|
| **Exemplary** | 9–10 | Live demo or rehearsed fallback runs within 5:00; five beats evident; every claim labelled; accurate numbers with conditions; hard/failed case shown and explained; strong honest Q&A; fallback ready; peer review completed |
| **Proficient** | 7–8 | Demo runs with a minor hitch or one timing slip; most claims labelled; one evidence detail missing; sound Q&A; fallback present; peer review completed |
| **Developing** | 4–6 | Demo works only after live troubleshooting or uses an unlabelled substitute; structure unclear or well over time; evidence weak or mislabelled; weak Q&A; fallback improvised; peer review incomplete |
| **Beginning** | 0–3 | Demo does not run and no usable fallback; claims contradict evidence or are fabricated; cannot explain the work; no structure; no fallback or peer review |

Four feedback dimensions sit behind the level: working demonstration and evidence;
clarity and structure; defense in Q&A; professionalism and fallback readiness.

The other 40 points were awarded in Session 1 (artifact + benchmark 20, report 10)
and the proposal/checkpoint component (10). The capstone total is out of 50 and is
50% of the course grade. The instructor records one or two observable notes per
criterion for feedback.

## 9. Consent, privacy, and recording

- Confirm consent before recording any demo footage or capturing the audience.
- Do not show faces, names, IDs, or personal data without permission; blur or exclude
  where needed.
- Do not broadcast camera frames of people from a capstone demo without consent.
- Nothing from the showcase is published or posted without explicit approval from
  the instructor or Course Director.
- Presenters should avoid showing secrets on screen (tokens, passwords, personal
  paths, serial numbers).

## 10. After the session

- Collect peer-review forms; return boards and accessories; check the room.
- Publish feedback timing; remind students of the portfolio/publishing checklist and
  the 30-day next-step plan.
- File the run sheet and any adaptations (parallel rooms, coupled Q&A, absent
  presenters) with the course records.
