# Assessment Plan

**Course:** From Scratch to Edge AI (12 weeks)
**Version:** 1.0

---

## 1. Principles

- **Assessment for learning first.** Every session includes low-stakes checkpoints
  and exercises so students can test their understanding before graded work.
- **Evidence over recall.** Students demonstrate skills through runnable code,
  benchmarks, and explanations, not only by selecting answers.
- **Fairness and transparency.** Rubrics are shared with students before submission;
  answer keys show reasoning, not just final answers.
- **Honest measurement.** Benchmarks must state hardware, runtime, batch size, warm-up,
  number of runs, and dataset split. Unreproducible numbers do not earn full credit.

## 2. Components and weights

| Component | Weight | Description |
|---|---:|---|
| Weekly quizzes | 10% | One 30-point quiz per module (30 min, individual, closed-book). Lowest score dropped if all 12 are offered. |
| Exercises & participation | 10% | Session checkpoints, exercise notebooks, exit tickets, and constructive peer discussion. Completion-based with spot checks. |
| Module assignments | 30% | Applied deliverables graded with rubrics. At least 8 assignments across the course (Weeks 2–11). |
| Final capstone | 50% | See breakdown below. |

### Capstone breakdown (50% of course grade)

| Part | Weight within capstone | Due |
|---|---:|---|
| Proposal & dataset plan | 20% | End of Week 10 |
| Working artifact + on-device benchmark | 40% | Week 12 Session 1 |
| Technical report | 20% | Week 12 Session 1 |
| Demo & presentation | 20% | Week 12 Session 2 |

## 3. Quiz policy

- 30 minutes; 10 MCQ (1 pt each) + 5 short answer (2 pts each) + 2 calculations
  (5 pts each) = 30 points.
- Closed-book. A standard formula sheet (bytes per parameter, MAC = 2 FLOPs, affine
  quantization formulas) is printed on the quiz or displayed at the start.
- Answer keys are released after the submission window closes.
- Make-up quizzes are offered only for documented emergencies.

## 4. Assignment policy

- Each assignment has a weighted rubric; students receive the rubric with the brief.
- Code must run from a clean environment using the supplied requirements and seed.
- Late policy (default): 10% deduction per day up to 3 days; not accepted afterwards
  except by prior arrangement. Instructors may adjust for institutional policy.
- One resubmission is allowed within 7 days for assignments scoring below 60%, capped
  at 70% of the original points.

## 5. Academic integrity and AI-tool use

- Students may use AI assistants as tutors (explaining concepts, reviewing errors,
  generating practice questions) and must disclose tool use in a short "Tools used"
  section of each assignment.
- All submitted code, measurements, and prose must be the student's own work. Copying
  another student's code, fabricated benchmark results, or submitting AI-generated
  work as one's own without understanding it is a violation.
- Instructors may ask a student to explain any line of submitted code or rerun the
  benchmark live; inability to explain the work voids credit for that component.
- Datasets and external code must be cited with license information.

## 6. Grade bands

| Grade | Range |
|---|---:|
| A | 90–100 |
| B | 80–89 |
| C | 70–79 |
| D | 60–69 |
| F | below 60 |

Instructors may apply institutional +/- modifiers.

## 7. Accessibility and accommodations

- All slides use high-contrast color and text alternatives; notebooks include written
  explanations alongside code.
- Students needing extra time or alternative assessment formats should contact the
  instructor before the due date.
- Pair programming is allowed for in-class exercises unless an activity is marked
  individual; graded assignments and quizzes are individual.

## 8. Outcome-to-assessment map (example: Week 8)

| Learning objective | Formative | Summative |
|---|---|---|
| LO1 Size and FLOPs math | Lesson 1 §2 checkpoints; Exercise 1 | Quiz A1/A2 + C1; assignment model card |
| LO2 Latency, FPS, trade-offs | Lesson 2 §4 benchmark discussion | Quiz A10 + B4; assignment `metrics.json` + report |
| LO3 Optimization toolbox | Lesson 1 §3 checkpoint; Exercise 3 | Quiz A6/A7 + B5 |
| LO4 Affine quantization | Lesson 1 §4 worked examples; Exercise 2 | Quiz A3 + B2 + C2 |
| LO5 Dynamic/static/QAT | Lesson 1 §4.8 checkpoint | Quiz A4/A5 + B3 |
| LO6 ONNX export | Demo 1; Lesson 2 §2 | Quiz A8 + B1; assignment export & validation criterion |
| LO7 Quantization benchmark | Demo 2; Lesson 2 §3–4 | Quiz A9; assignment benchmark criterion |
| LO8 Readiness package | Assignment | Capstone proposal reuses package; Quiz B1 (secondary) |

Every module's quiz blueprint and assignment rubric must include a similar map.

## 9. Gradebook template

| Student ID | Quizzes (10) | Exercises (10) | Assignments (30) | Capstone (50) | Total (100) | Grade |
|---|---:|---:|---:|---:|---:|---|
| | | | | | | |
