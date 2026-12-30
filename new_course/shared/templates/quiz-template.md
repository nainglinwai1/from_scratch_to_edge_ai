# Week NN Quiz — [Module Title]

**Course:** From Scratch to Edge AI
**Time:** 30 minutes · **Total:** 30 points · **Individual, closed-book**
**Name:** ______________________  **Date:** ____________

**Instructions.** Answer all questions. For multiple-choice items, write the letter of
the single best answer. Show your work for calculations and include units. A formula
sheet is provided at the end.

**Learning objectives assessed:** [LO1–LOn]

---

## Part A — Multiple choice (10 × 1 = 10 points)

**A1.** [Question]
- A. ...
- B. ...
- C. ...
- D. ...

*(repeat A2–A10; keep options parallel; one correct answer; no "all of the above")*

---

## Part B — Short answer (5 × 2 = 10 points)

**B1.** [Question — 2–3 sentences expected]
**B2.** ...
**B3.** ...
**B4.** ...
**B5.** ...

---

## Part C — Calculations (2 × 5 = 10 points)

**C1.** [Problem with sub-parts a, b; show formula, substitution, units]
**C2.** [Problem with sub-parts a, b, c; show formula, substitution, units]

---

## Formula sheet

- `weight_bytes = parameters × bytes_per_parameter` (FP32 = 4, FP16 = 2, INT8 = 1)
- `MACs = H × W × Cout × Cin × Kh × Kw`; `1 MAC = 2 FLOPs`
- Affine quantization: `s = (xmax − xmin) / (qmax − qmin)`;
  `z = round(qmin − xmin / s)`; `q = clamp(round(x / s) + z, qmin, qmax)`;
  `x̂ = s × (q − z)`

---

*Answer key (separate file): explanations, worked steps, LO map, grading guidance.*
