# Peer Review Form — Week 12 Final Showcase

**Course:** From Scratch to Edge AI
**Use:** formative peer review during Week 12 Session 2. This form does not assign
the grade; the instructor does. Be specific, evidence-based, and kind.

---

| Field | Entry |
|---|---|
| **Reviewer** | <your name> |
| **Presenter / project** | <name / project title> |
| **Slot** | <1–6> |
| **Date** | <YYYY-MM-DD> |

**Instructions.** Watch the 5-minute demo and read the report summary if provided.
Complete every section. Every comment must name something observable: a number, a
slide, a file, or a behaviour you saw. "Nice demo" and "make it better" are not
feedback. Do not assign points or a grade; choose a level per criterion.

---

## A. What you observed

| Question | Your observation |
|---|---|
| Demo rung used | ☐ live board ☐ recorded video ☐ static images + logs ☐ host simulator |
| Did the demo complete within 5 minutes? | ☐ yes ☐ no — actual time: <…> |
| Did the five beats appear? | ☐ problem ☐ pipeline ☐ live run ☐ evidence ☐ limitations |
| Was the hard/failed case shown? | ☐ yes ☐ no ☐ not applicable |
| Fallback needed? | ☐ no ☐ yes — switched within <…> s, rung <…> |

## B. Structured feedback

### Two strengths (specific and observable)

1. <e.g. "The parity check reported 2.4 × 10⁻⁷ and the negative control failed, showing preprocessing parity was verified numerically.">
2. <e.g. "When the camera failed, the presenter switched to the recorded video in about 20 seconds and finished within 5:00.">

### One improvement (tied to a rubric criterion and an observable fix)

<e.g. "Criterion 2 — label the 47 FPS claim: the presenter said it came from the host-simulator log, so the slide must say HOST-SIMULATED and include the end-to-end P99 of 38 ms against the 33.3 ms budget.">

### One question you would ask in Q&A

<e.g. "Which calibration images were used, and was the 93.8% accuracy measured on a held-out split?">

### Evidence check

| Claim | Evidence level stated? | Comment |
|---|---|---|
| Accuracy / mAP | ☐ BOARD-VERIFIED ☐ SIMULATOR ☐ HOST-SIMULATED ☐ none | <…> |
| Latency / FPS | ☐ BOARD-VERIFIED ☐ SIMULATOR ☐ HOST-SIMULATED ☐ none | <…> |
| Memory / thermal | ☐ BOARD-VERIFIED ☐ SIMULATOR ☐ HOST-SIMULATED ☐ none | <…> |
| Calibration / split | ☐ stated ☐ missing | <…> |
| Limitations | ☐ specific ☐ generic ☐ missing | <…> |

**Evidence summary:** <Which claims were well supported? Which were missing a
label, sample count, or condition? Note any number that should be corrected.>

## C. Ratings (one level per criterion — no points)

| Criterion | Exemplary | Proficient | Developing | Beginning | Why (one observable reason) |
|---|---|---|---|---|---|
| 1. Proposal and checkpoints | ☐ | ☐ | ☐ | ☐ | <…> |
| 2. Working artifact + on-device benchmark | ☐ | ☐ | ☐ | ☐ | <…> |
| 3. Technical report | ☐ | ☐ | ☐ | ☐ | <…> |
| 4. Demo and presentation | ☐ | ☐ | ☐ | ☐ | <…> |

*If you did not see enough evidence for a criterion (for example, the report summary
was not provided), write "insufficient evidence" in the reason instead of guessing.*

## D. Overall comments to the presenter

<2–4 sentences: the single most useful thing to keep, the single most useful thing
to fix before publishing, and anything you would ask next.>

---

## Reviewer self-check

- [ ] Two strengths are specific and observable (not adjectives).
- [ ] One improvement names a rubric criterion and an observable fix.
- [ ] One question is one you would genuinely ask in Q&A.
- [ ] Evidence check names missing labels/conditions, if any.
- [ ] One level per criterion (or "insufficient evidence"), no points or grades.
- [ ] Comments address evidence and design, not the person.
- [ ] Form is legible and complete; submitted or exchanged by the end of the session.

## Example sentence starters

- "The [accuracy/latency] table reported [number] on [n] images and correctly
  labelled it [evidence level]."
- "The [claim] was not labelled; the slide should say [evidence level] and include
  [sample count / protocol]."
- "What calibration images did you use, and were they drawn from the training split?"
- "The live demo recovered well: the switch to [fallback rung] took about [n] seconds
  and kept the evidence honest."
- "The limitations were specific; I would add [limitation] with [mitigation]."
