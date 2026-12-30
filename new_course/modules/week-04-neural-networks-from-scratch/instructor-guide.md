# Week 4 Instructor Guide — Neural Networks from Scratch

**Course:** From Scratch to Edge AI
**Week:** 4 of 12
**Format:** 2 sessions × 105 minutes (planned for 90–120 min slots)
**Audience:** Students who completed Weeks 1–3 (Python, NumPy, Pandas/Matplotlib, classical
ML with scikit-learn, evaluation metrics)
**Hardware needed this week:** Laptop or lab computer with Python 3.12, NumPy 1.26.4,
Matplotlib 3.10.9. No GPU, no board, and no dataset download are required.
**Primary demo files:** `demos/week04_demo_1_neuron_forward.ipynb`,
`demos/week04_demo_2_train_numpy_network.ipynb`
**Reference run:** `demos/artifacts/metrics.json`, `demos/artifacts/demo1_results.json`

---

## 1. At a glance

| Item | Detail |
|---|---|
| Central task | Compute a forward pass by hand and in NumPy, then train a 2–8–1 NumPy network from scratch with verified gradients and honest evaluation |
| Demo dataset | Two moons: 500 points, noise 0.18, seed 42; stratified 300 train / 100 validation / 100 test |
| Demo network | 2 → 8 → 1, sigmoid hidden and output, 33 parameters, binary cross-entropy |
| Verified stack | Python 3.12, NumPy 1.26.4, Matplotlib 3.10.9; notebooks executed with `coursevenv` (ipykernel 7.4.0, nbclient 0.11.0) |
| Reference result (Demo 2) | gradient check max relative error `3.379 × 10⁻⁹`; train 98.33% / val 95.00% / test **99.00%** (99/100); `lr = 2.0`, 2,000 full-batch epochs |
| Reference result (Demo 1) | 2–3–1 forward pass `A1 = [1.9, 0.3, 0.0]`, `Z2 = 0.72`, `A2 = 0.6726`; 13 parameters |
| Key tools | NumPy arrays and broadcasting, `np.random.default_rng`, Matplotlib |
| Assessment evidence | Exercise 1 (neuron forward), Exercise 2 (activations/loss), Exercise 3 (backprop/gradient check/XOR), quiz (30 pts), assignment (20 pts) |
| Bridge | Week 5 replaces each NumPy step with PyTorch tensors, `nn.Linear`, autograd, and an optimizer |

### The one-sentence takeaway

> A neural network is a stack of simple, differentiable functions: forward propagation
> computes a prediction, and backpropagation computes how to change every weight to make
> it better.

Repeat this sentence at the start and end of both sessions. Every formula, demo, and
exercise should connect back to it.

---

## 2. Learning objectives and evidence

By the end of Week 4, students should be able to:

| # | Objective | Evidence in module | Instructor checks for |
|---|---|---|---|
| LO1 | Explain a neuron (weights, bias, weighted sum) and compute `z = w·x + b` and its activation | Lesson 1 §3, Exercise 1 Tasks 1–2, Demo 1, Quiz A1/B1/C2 | Correct sign handling, bias added after the sum, `z` before activation |
| LO2 | Compare sigmoid, tanh, ReLU, softmax (formula, range, derivative, use) and explain why non-linearity is required | Lesson 1 §5, Exercise 2 Task 1–2, Demo 1, Quiz A2/A3/B1 | Uses derivative formulas, explains affine collapse, softmax not elementwise |
| LO3 | Trace shapes through a network, count parameters, and run forward propagation | Lesson 1 §6, Exercise 1 Task 3, Demo 1, Quiz A4/A5/C1 | Batch dimension invariant, `n_in×n_out + n_out`, correct matrix order |
| LO4 | Compute MSE and cross-entropy and choose the loss for regression vs classification | Lesson 2 §2, Exercise 2 Tasks 3–4, Quiz A6/A7/B2/C2 | Correct substitution, log of the correct-class probability, confident-wrong case |
| LO5 | Explain and compute gradients, backpropagation, and gradient-descent updates | Lesson 2 §3–4, Exercise 3, Demo 2, Quiz A8/B3/C2 | Distinguishes backprop from GD, `dZ2 = (A2 − Y)/m`, correct update sign |
| LO6 | Implement forward and backward in NumPy and verify with finite differences | Lesson 2 §4–5, Exercise 3 Task 3, Demo 2, Quiz A9, assignment Criterion 1 | Central difference, relative error `< 1e-6`, shapes match |
| LO7 | Train with train/val/test, interpret loss curves, compare learning rates, evaluate honestly | Lesson 2 §6–7, Demo 2, assignment Criteria 2–4, Quiz B4 | Validation-only selection, test touched once, test size and error count reported |
| LO8 | Map NumPy components to PyTorch for Week 5 | Lesson 2 §8, slides Session 2 slide 24, Quiz A10/B5, assignment report section 5 | Correct `nn.Linear`, loss class, `loss.backward()`, `optimizer.step()` |

A student who only runs the demo notebooks has not met the objectives. Ask them to
predict shapes before running code, explain why `dZ2 = (A2 − Y)/m`, and justify each choice
made on validation data.

---

## 3. Session 1 plan (105 minutes) — From neurons to predictions

| Time | Section | Content | Instructor action | Materials |
|---|---|---|---|---|
| 0:00–0:02 | 1. Welcome | Title, takeaway, scope of the session | Read the takeaway twice; cut to camera | Slides 1 |
| 0:02–0:05 | 2. Roadmap | Week 2 → 3 → 4 → 5; one sigmoid neuron is logistic regression | Show the table; connect to Week 3 | Slides 2 |
| 0:05–0:07 | 3. Outcomes | LO1–LO3, LO8 preview; agenda; checkpoints and break times | Point out break at 0:45 and Checkpoint 1 at 0:23 | Slides 3 |
| 0:07–0:11 | 4. Why non-linear? | Two moons; straight boundary; hidden layer learns features | Ask how well a line separates the moons | Slides 4; whiteboard optional |
| 0:11–0:15 | 5. The neuron | Weights, bias, weighted sum, activation | Derive roles; ask what happens if all weights are zero | Slides 5 |
| 0:15–0:19 | 6. Batches | `X @ W + b`; `(m, n_in) @ (n_in, n_out)`; broadcasting | Cover the shape and have students predict it | Slides 6 |
| 0:19–0:23 | 7. Worked example | `z = 1.9`; step 1; sigmoid 0.8699; bias change to −2.0 | Work the arithmetic live; change bias | Slides 7 |
| 0:23–0:26 | 8. Checkpoint 1 | Neuron arithmetic with `x = [1, −2, 0.5]`, `w = [0.8, −0.4, 0.6]` | Two minutes silent work, one minute circulating; do not reveal | Slides 8; paper/timer |
| 0:26–0:29 | 9. Checkpoint 1 answers | `z = 2.1`; sigmoid 0.8909; tanh 0.9705; ReLU 2.1; `b = −2` → `z = −0.1`, step 0 | Walk each part; highlight sign error | Slides 9 |
| 0:29–0:33 | 10. Why activations | Affine collapse of stacked linear layers | Expand `(X W1 + b1) W2 + b2` live | Slides 10 |
| 0:33–0:37 | 11. Sigmoid and tanh | Formulas, ranges, derivatives, saturation, table | Point at derivative at 0 and at 1.9 | Slides 11 |
| 0:37–0:41 | 12. ReLU and softmax | ReLU derivative; stable softmax; example | Show `softmax([2, 1, 0.1])`; explain shift | Slides 12 |
| 0:41–0:45 | 13. Activations figure | Four panels side by side; choosing an activation | Quick recap; ask which for binary/multi-class/hidden | Slides 13 |
| 0:45–0:55 | 14. Break | — | Hold the break slide; do not fill silence | Slides 14 |
| 0:55–0:58:30 | 15. Architecture | Input/hidden/output; width/depth; notation; parameter count | Label layers; point out input layer has no weights | Slides 15 |
| 0:58:30–1:02 | 16. Forward propagation | Recurrence; hidden vs output activation; caching | Read recurrence; connect to Session 2 backprop | Slides 16 |
| 1:02–1:06 | 17. Shape tracking | `m = 4` table; batch vs feature dimension; parameter formula | Cover the shape column and reveal row by row | Slides 17 |
| 1:06–1:10 | 18. Worked forward pass | 2–3–1: `Z1 = [1.9, 0.3, −0.4]`, `A1 = [1.9, 0.3, 0]`, `Z2 = 0.72`, `A2 = 0.6726`, 13 params | Have students compute `Z1` before revealing | Slides 18; demo optional |
| 1:10–1:14 | 19. Checkpoint 2 | `(32, 4)` batch; 4→5→3; shapes, counts, batch-1 change, 7→11 layer | Four minutes silent work; circulate | Slides 19; paper/timer |
| 1:14–1:17 | 20. Checkpoint 2 answers | `(4,5)`, `(32,5)`, `(32,3)`; 43 params; 88 params | Reveal part by part; discuss `b` shape convention | Slides 20 |
| 1:17–1:21 | 21. Demo 1 | Live notebook: neuron, batch layer, activations, 2–3–1 pass | Run top to bottom; predict shapes before each cell | Slides 21; Demo 1 notebook |
| 1:21–1:25 | 22. Softmax and multi-class | Logits, probabilities, shift invariance, binary special case, `CrossEntropyLoss` preview | Ask `softmax([1, 1, 1])`; preview cross-entropy | Slides 22 |
| 1:25–1:30 | 23. Misconceptions | Black box, optional activations, bias, depth | Ask students to restate each myth before revealing reality | Slides 23 |
| 1:30–1:33 | 24. Key takeaways | Five takeaway bullets; repeat takeaway | Recite the takeaway together | Slides 24 |
| 1:33–1:38 | 25. Homework and preview | Exercise 1 (~20 min), install/verify, reading; Session 2 preview | Assign Exercise 1; state no PyTorch yet | Slides 25; `exercises/` |
| 1:38–1:45 | 26. Wrap-up and exit ticket | Four check-your-understanding questions; exit ticket | Reveal answers; collect exit tickets | Slides 26 |

### Session 1 teaching notes

- **Start from logistic regression.** Students already know it. A neuron is that model;
  the new idea is composition into layers. Do not present the neuron as entirely new
  mathematics.
- **Checkpoint 1 is a diagnostic.** Sign errors on `(−0.4)(−2.0)` are common; have two
  students read their `z` before you reveal. Three minutes is tight for all three parts;
  keep the class moving.
- **The affine-collapse derivation is the conceptual core.** Write
  `(X W1 + b1) W2 + b2 = X(W1 W2) + (b1 W2 + b2)` on the whiteboard and ask what changes
  when an activation is inserted. This explains why depth needs non-linearity.
- **Do not overclaim the biological analogy.** The neuron is a simplified mathematical
  unit; say so if asked. The course uses the weighted-vote analogy, not a brain model.
- **Shape tracking is the practical skill.** Have students write the expected shape as a
  comment before running each cell. Cover the shape column on slide 17 and reveal it
  row by row.
- **Demo 1 must be run live or played in full.** It is short (~1–2 s of computation). Pause
  before the batched layer and the 2–3–1 pass so students predict shapes.
- **Time management.** If the session runs late, compress slide 22 (softmax) to a
  2-minute statement of the example and shift time to Checkpoint 2 or Demo 1. Never skip
  Checkpoint 1, the affine-collapse slide, or Demo 1.

---

## 4. Session 2 plan (105 minutes) — Teaching a network to learn

| Time | Section | Content | Instructor action | Materials |
|---|---|---|---|---|
| 0:00–0:02 | 1. Welcome | Takeaway, scope; today's verified result preview | Read takeaway twice; state break at 0:48 and Demo 2 at 1:10 | Slides 1 |
| 0:02–0:05 | 2. Outcomes | LO4–LO8; agenda; checkpoints | Walk objectives; point to Checkpoint 3 at 0:21 | Slides 2 |
| 0:05–0:08 | 3. Learning loop | Forward → loss → backward → update; loss vs gradient questions | Draw the four-step cycle | Slides 3 |
| 0:08–0:12 | 4. Loss functions | Definition; regression vs classification; loss is not accuracy | Ask why not train on accuracy | Slides 4 |
| 0:12–0:16 | 5. MSE | Formula, gradient, worked example `0.02`, RMSE | Work `[0.1, −0.1, 0.2]` → `0.02` | Slides 5 |
| 0:16–0:21 | 6. Cross-entropy (BCE + multi-class CE) | Formulas; confident-right/wrong; sigmoid pairing; clipping; CE example `−ln 0.2 = 1.609` | Compare 4.605 vs 0.980; mention clipping; show CE example | Slides 6 |
| 0:21–0:25 | 7. Checkpoint 3 | MSE/BCE on `[1,0]`, `[0.7,0.4]`; y=1 at p=0.99 and 0.01 | Three minutes work, one minute circulating | Slides 7; paper/timer |
| 0:25–0:28 | 8. Checkpoint 3 answers | MSE 0.125; BCE 0.43375; 0.01005 vs 4.60517 | Walk each part; note scales differ | Slides 8 |
| 0:28–0:32 | 9. Gradients | Partial derivatives, sign/magnitude, 1D example `(w−3)²` | Draw tangent; ask direction at `w = 4` | Slides 9 |
| 0:32–0:36 | 10. Gradient descent | Update rule; worked step `w = 0.25`; learning rate; full vs mini-batch | Work `η = 0.5` step; `η = 0.1` check | Slides 10 |
| 0:36–0:40 | 11. Backpropagation | Chain rule, caching, gradient shapes, backprop vs GD | Emphasise “computes vs uses” | Slides 11 |
| 0:40–0:44 | 12. Layer equations | `dZ2 = (A2 − Y)/m`, `dW2`, hidden layer, ReLU variant | Derive output line; connect to forward shapes | Slides 12 |
| 0:44–0:48 | 13. Worked backward pass | 2–2–1: `a2 = 0.5660`, loss 0.5692; all gradients | Work line by line; ask for `dW2[0]` before reveal | Slides 13 |
| 0:48–0:58 | 14. Break | — | Hold the break slide | Slides 14 |
| 0:58–1:02 | 15. Descent step | Apply `η = 0.5`; new `a2 = 0.6616`, loss 0.4131 | Show update and re-forward; loss falls 0.1560 | Slides 15 |
| 1:02–1:06 | 16. Gradient check | Central difference; relative error; Demo 2 and Exercise 3 values | Explain `ε` trade-off; threshold `1e-6` | Slides 16 |
| 1:06–1:10 | 17. Training loop | Six-line loop; epoch; validation has no update; ~2–3 s runtime | Map lines to the four-step cycle | Slides 17 |
| 1:10–1:14 | 18. Demo 2 part 1 | Data, split, standardiser, 33-param network, initial loss 0.6839 | Run live; ask why standardise on train only | Slides 18; Demo 2 notebook |
| 1:14–1:18 | 19. Demo 2 part 2 | Type backward; gradient shapes; run check → 3.379e−9, PASS | Predict `dW1` shape; hold on PASS | Slides 19; Demo 2 notebook |
| 1:18–1:22 | 20. Demo 2 part 3 | Train `lr = 2.0`; loss values; loss curve; train/val acc | Run training and plot; discuss gap | Slides 20; Demo 2 notebook |
| 1:22–1:27 | 21. Learning rates | Five rates; val selection `lr = 2.0`; `4.0` overshoots | Walk the table/figure; tie-break; test still untouched | Slides 21; Demo 2 notebook |
| 1:27–1:31 | 22. Demo 2 part 4 | Test 99.00% (99/100); confusion matrix; precision/recall; boundary | Run test once; stress 1 error = 1 pp | Slides 22; Demo 2 notebook |
| 1:31–1:36 | 23. Misconceptions | Backprop ≠ GD; train vs val; gradient check; test tuning; scale | Ask students to restate myths | Slides 23 |
| 1:36–1:40 | 24. Takeaways and bridge | Summary; NumPy-to-PyTorch table; repeat takeaway | Read takeaway twice; map each row | Slides 24 |
| 1:40–1:45 | 25. Homework and assignment | Exercises 2–3; assignment brief; Week 5 preview | Walk rubric; point to `assignment/` | Slides 25; assignment |

### Session 2 teaching notes

- **The demo must be live-coded or stepped through cell by cell.** Students should see
  the gradient check print `PASS` and the test prediction count. Emphasise the `1/m`
  factor and that every gradient matches its parameter shape.
- **Spend time on the worked backward pass (0:44–0:48).** Students who can reproduce
  `dW2 = [−0.3173, −0.2170]` from `a1 = [0.7311, 0.5]` and `dZ2 = −0.4340` understand the
  chain rule; students who only watched the code will struggle on C2.
- **Do not skip the gradient check.** It is the bridge between hand-derived formulas and
  implementable code. Show both the demo value (`3.379 × 10⁻⁹`) and Exercise 3's
  (`1.459 × 10⁻¹⁰`).
- **Test-set discipline is the honesty lesson.** Demo 2 deliberately does not touch the
  test split until 1:27. Point out that `lr = 4.0` has the lowest training loss but worse
  validation loss; choosing by training loss would have picked the wrong model.
- **Small-sample caveat.** 99.00% is 99/100. State “one error is 1 percentage point” and
  “report the test size and error count” every time the number appears.
- **Expected runtime.** Demo 1 takes about 1–2 s and Demo 2 about 2–3 s of computation
  (nbclient end-to-end across reference runs: about 1.1–1.5 s and 2.8–3.8 s respectively,
  including kernel start-up). A cold interactive Jupyter launch may add several seconds;
  allow about 10–20 s for the first notebook open. If it runs much slower, check that NumPy
  is installed in the kernel and that the notebook is not re-running a large plotting loop.
- **If a student's code fails the gradient check**, follow the troubleshooting table in
  §8; do not let them proceed to training with a failing check.

---

## 5. Core content and worked examples

### 5.1 Key definitions

- **Neuron:** computes `z = w · x + b` and `a = f(z)`.
- **Weight:** scales an input; sign gives direction. **Bias:** shifts the threshold.
- **Pre-activation (`z`):** the weighted sum plus bias. **Activation (`a`):** output of `f`.
- **Dense (fully connected) layer:** every input connects to every output; `Z = X W + b`.
- **Batch:** samples stored in rows of `X`; `m` is the batch size.
- **Epoch:** one full pass over the training set.
- **Learning rate (`η`):** step size in gradient descent; chosen on validation data.
- **Loss:** scalar measure of error. **Gradient:** vector of partial derivatives.
- **Backpropagation:** algorithm that computes gradients via the chain rule.
- **Gradient descent:** update rule `θ ← θ − η ∇L`.
- **Gradient check:** compares analytic gradients with central finite differences.
- **Softmax:** converts logits to a probability distribution across classes.

### 5.2 Forward-pass reference (2–3–1)

`X = [[1.0, 2.0]]`; `W1 = [[0.2, −0.5, 0.1], [0.8, 0.3, −0.4]]`; `b1 = [0.1, 0.2, 0.3]`;
`W2 = [[0.5], [−0.1], [0.9]]`; `b2 = [−0.2]`. Hidden ReLU, output sigmoid.

- `Z1 = [1.9, 0.3, −0.4]`; `A1 = [1.9, 0.3, 0.0]`.
- `Z2 = 1.9(0.5) + 0.3(−0.1) + 0(0.9) − 0.2 = 0.72`; `A2 = sigmoid(0.72) = 0.6726`.
- Parameters: `(2×3 + 3) + (3×1 + 1) = 13`.
- Batch of four: `(4,2) → (4,3) → (4,3) → (4,1) → (4,1)`.

### 5.3 Activation reference

| `z` | sigmoid | tanh | ReLU | sigmoid′ |
|---:|---:|---:|---:|---:|
| −2.0 | 0.1192 | −0.9640 | 0.00 | 0.1050 |
| −1.0 | 0.2689 | −0.7616 | 0.00 | 0.1966 |
| 0.0 | 0.5000 | 0.0000 | 0.00 | 0.2500 |
| 1.0 | 0.7311 | 0.7616 | 1.00 | 0.1966 |
| 2.0 | 0.8808 | 0.9640 | 2.00 | 0.1050 |
| 5.0 | 0.9933 | 0.9999 | 5.00 | 0.0066 |

`softmax([2.0, 1.0, 0.1]) = [0.6590, 0.2424, 0.0986]`; `softmax([1, 1, 1]) = [1/3, 1/3, 1/3]`.
`sigmoid'(1.9) = 0.113180`; `tanh'(2.1) = 0.058223`.

### 5.4 Loss reference

- `MSE([1,0,1], [0.9,0.1,0.8]) = (0.01 + 0.01 + 0.04)/3 = 0.02`.
- `BCE([1,0], [0.9,0.1]) = −½[2 ln 0.9] = 0.105361`.
- `BCE([1,0], [0.7,0.4]) = −½[ln 0.7 + ln 0.6] = 0.433750`; `MSE` for the same predictions
  is `0.125`.
- Confident wrong (`y = 1`, `p = 0.01`): BCE `4.60517` vs MSE `0.98010` (about 4.7×).
- Multi-class: `p = [0.7, 0.2, 0.1]`, true class 1 → `CE = −ln(0.2) = 1.60944`.
- Clipping: `bce_loss([1,0], [1,0]) = 1.000 × 10⁻¹²` with `eps = 1e-12`.

### 5.5 Worked backward pass (2–2–1)

One sample `x = [[1.0, 2.0]]`, `y = 1`;
`W1 = [[0.2, −0.3], [0.4, 0.1]]`, `b1 = [[0, 0.1]]`;
`W2 = [[0.5], [−0.2]]`, `b2 = [[0]]`.

| Quantity | Value |
|---|---|
| `Z1` | `[1.0, 0.0]` |
| `A1 = sigmoid(Z1)` | `[0.7311, 0.5000]` |
| `Z2` | `0.2655` |
| `A2 = sigmoid(Z2)` | `0.5660` |
| BCE loss | `0.5692` |
| `dZ2 = A2 − y` | `−0.4340` |
| `dW2` | `[−0.3173, −0.2170]` |
| `db2` | `−0.4340` |
| `dA1 = dZ2 W2ᵀ` | `[−0.2170, +0.0868]` |
| `A1(1 − A1)` | `[0.1966, 0.2500]` |
| `dZ1 = dA1 ⊙ A1(1 − A1)` | `[−0.0427, +0.0217]` |
| `dW1` | `[[−0.0427, 0.0217], [−0.0853, 0.0434]]` |
| `db1` | `[−0.0427, +0.0217]` |

With `η = 0.5`: `W2 ← [[0.6586], [−0.0915]]`, `b2 ← 0.2170`,
`W1 ← [[0.2213, −0.3109], [0.4427, 0.0783]]`, `b1 ← [0.0213, 0.0891]`. Re-forward gives
`A2 = 0.6616` and loss `0.4131` (decrease `0.1560`). Single-sample finite-difference check
in Exercise 3: maximum relative error `1.459 × 10⁻¹⁰`.

### 5.6 Demo 2 reference numbers (seed 42)

500 two-moons points, noise 0.18; stratified 300/100/100; train-only standardiser mean
`[0.494214, 0.270158]`, std `[0.878043, 0.509382]`; 2–8–1 sigmoid network, 33 parameters;
full-batch gradient descent, `lr = 2.0`, 2,000 epochs.

| Item | Value |
|---|---|
| Initial training loss / accuracy | 0.683903 / 54.33% |
| Gradient check (5 samples, `eps = 1e-5`) | 3.379 × 10⁻⁹ (PASS) |
| Final training loss / accuracy | 0.044240 / 98.33% |
| Validation loss / accuracy | 0.138320 / 95.00% |
| Test loss / accuracy | 0.030593 / 99.00% (99/100) |
| Confusion matrix | TP 49, TN 50, FP 0, FN 1 |
| Precision / recall | 1.00 / 0.98 |

Learning-rate table:

| `lr` | Train loss | Train acc | Val loss | Val acc |
|---:|---:|---:|---:|---:|
| 0.01 | 0.379327 | 85.00% | 0.400041 | 85.00% |
| 0.1 | 0.265670 | 88.00% | 0.369380 | 85.00% |
| 1.0 | 0.076138 | 98.00% | 0.145342 | 95.00% |
| **2.0** | 0.044240 | 98.33% | **0.138320** | 95.00% |
| 4.0 | 0.034899 | 98.33% | 0.156611 | 95.00% |

### 5.7 Checkpoint answers (quick reference)

- **Checkpoint 1:** `z = 2.1`; sigmoid `0.8909`; tanh `0.9705`; ReLU `2.1`; with `b = −2.0`,
  `z = −0.1`, step `0`, sigmoid `0.4750`.
- **Checkpoint 2:** `W1 (4,5)`, `b1 (1,5)`, `Z1/A1 (32,5)`; `W2 (5,3)`, `b2 (1,3)`,
  `Z2/A2 (32,3)`; 43 parameters; batch 1 → `(1,5)` and `(1,3)`; 7→11 layer = 88 parameters.
- **Checkpoint 3:** MSE `0.125`; BCE `0.43375`; y=1, p=0.99 → BCE `0.01005`, MSE `0.0001`;
  y=1, p=0.01 → BCE `4.60517`, MSE `0.98010`.

---

## 6. Demo and lab instructions

### Demo 1 — `demos/week04_demo_1_neuron_forward.ipynb`

Run time about 1–2 s of computation. Run from `demos/` or the module root. What to show:

1. Single neuron: `z = 1.9`, sigmoid `0.8699`, step `1`.
2. Batch layer: `X (4,2) @ W (2,3) + b (3,) → Z (4,3)`; verify loop equals vectorised.
3. Activation table and figure; finite-difference check of sigmoid derivative (`4.17e-11`).
4. Softmax example, sum to 1, shift invariance with `+1000`.
5. 2–3–1 forward pass; 13 parameters; batch-of-four shapes.

**Cues:** before each shape cell, ask the class for the expected shape; after the loop
check, ask why a loop is slower but mathematically identical. The notebook writes
`artifacts/activations.png` and `artifacts/demo1_results.json`.

### Demo 2 — `demos/week04_demo_2_train_numpy_network.ipynb`

Run time about 2–3 s of computation. Live-code the `backward` function and the training
loop, and run the gradient check in front of the class.

1. Data: 500 points; stratified 300/100/100; standardiser fitted on train only.
2. Forward: 33 parameters; initial loss `0.683903`; accuracy `54.33%`.
3. Backward: shapes `dW1 (2,8)`, `db1 (1,8)`, `dW2 (8,1)`, `db2 (1,1)`.
4. Gradient check: 5 samples, `eps = 1e-5`, max relative error `3.379e-9`, PASS.
5. Train: `lr = 2.0`, 2,000 epochs; loss `0.6839 → 0.0442`; train 98.33%, val 95.00%.
6. Learning-rate comparison: five rates; select `2.0` by validation loss; test untouched.
7. Test: 99.00% (99/100); confusion matrix; precision/recall; decision boundary.

**Cues:** pause on the gradient check result; ask why `lr = 4.0` has the lowest training
loss yet is not selected; make students state the test size and error count when they see
99.00%.

### Exercises and suggested timing

| Exercise | When | Time | Focus |
|---|---|---:|---|
| `exercise_1_neuron_forward.ipynb` | After Session 1 | ~20 min | Neuron arithmetic, batch layer, shapes, 26-param 3–4–2 pass |
| `exercise_2_activations_loss.ipynb` | After Session 2 (Task 1–2 can start earlier) | ~25 min | Activation implementations and plots, MSE/BCE, stability |
| `exercise_3_backprop_training.ipynb` | After Session 2 | ~30 min | 2–2–1 forward/backward, gradient check, one update, XOR training |

Solutions are in `exercises/solutions/` and are fully executed. Do not distribute them
before the corresponding exercise is due. The assignment (`assignment/assignment.md`)
takes about 3–3.5 hours (the step table totals 3 h 20 min) and is due before Week 5, Session 1.

### Recommended live-lab sequence for Session 2 (if running as a lab rather than a lecture)

1. Students open Demo 2 and run Sections 1–2 (5 min).
2. Students implement `backward` themselves in Exercise 3 Task 2 before seeing Demo 2's
   function; compare with Demo 2 (10 min).
3. Run the gradient check in both (5 min).
4. Run training and inspect the loss curve (5 min).
5. Run the learning-rate comparison and test evaluation (10 min).
6. Start the assignment planning or Exercise 2 (remaining time).

---

## 7. Assessment summary

| Component | Points | Details | Where |
|---|---:|---|---|
| Exercises | Formative | 3 notebooks, ~75 min total, self-check; solutions executed | `exercises/`, `exercises/solutions/` |
| Quiz | 30 | 10 MCQ × 1, 5 short answer × 2, 2 calculations × 5; 30 min; formula sheet; answer key with LO map | `quiz/quiz.md`, `quiz/answer-key.md` |
| Assignment | 20 | Implementation & gradient check (5), training & selection (4), final evaluation & honest reporting (4), ablation/LR comparison & analysis (4), reproducibility/report/integrity (3) | `assignment/assignment.md`, `assignment/rubric.md` |

**Quiz blueprint.** Part A covers LO1 (A1), LO2 (A2, A3), LO3 (A4, A5), LO4 (A6, A7),
LO5 (A8), LO6 (A9), LO8 (A10). Part B covers LO1/LO2 (B1), LO4 (B2), LO5 (B3),
LO7/LO6 (B4), LO8 (B5). Part C covers LO3/LO1 (C1) and LO5/LO4 (C2). LO6 and LO7 are
assessed in depth by the assignment (gradient check, three-way split, validation
selection, final test report).

**Assignment rubric summary.** Criteria total 20 with four performance levels and
observable checks. The assignment does not require a specific accuracy or learning rate;
grade method, internal consistency, reproducibility, and honest reporting. A student who
reports 99.00% on 100 points must state “99 of 100, one error, 1 pp granularity”.

---

## 8. Common student errors and troubleshooting

| Symptom | Likely cause | Fix |
|---|---|---|
| `ValueError: shapes ... not aligned` | Multiplied `W @ X` instead of `X @ W`; or bias is `(m, n_out)` | With samples in rows, use `X @ W`; bias is `(1, n_out)` or `(n_out,)` |
| Output shape includes the batch twice | Bias broadcast the wrong way; transposed matrix | Check `(m, n_in) @ (n_in, n_out) → (m, n_out)`; print shapes |
| Loss looks plausible but gradients are wrong | Labels `(m,)` broadcast with predictions `(m,1)` into an `m × m` matrix | Reshape labels to `(-1, 1)` before the loss |
| Gradient check fails by factor ≈ `m` | Missing `1/m` in `dZ2` | Divide `(A2 − Y)` by the number of samples |
| Gradient check fails at hidden layer | Missing `A1 * (1 − A1)` or using ReLU derivative with sigmoid | Match derivative to activation; check shapes |
| `bce_loss` returns `inf`/`nan` | `log(0)` from prediction exactly 0 or 1 | Clip probabilities to `[1e-12, 1 − 1e-12]` |
| Loss decreases very slowly | Learning rate too small | Compare learning rates on validation; try 0.1–2.0 |
| Loss bounces or validation loss rises | Learning rate too large, or overfitting | Reduce learning rate; monitor validation; reduce width |
| Training loss falls, validation loss rises | Overfitting | Reduce width/epochs; select on validation; more data |
| Test accuracy much higher than validation | Small test set or lucky split; or test set used in selection | Report test size/error count; check no leakage |
| `ModuleNotFoundError` in notebook | Kernel is a different environment | Install `requirements.txt` in the notebook's kernel environment |
| Matplotlib `Axes3D` warning | Multiple Matplotlib installations | Demo notebooks suppress it; 2D plots are unaffected; reinstall Matplotlib in the env if needed |
| Notebook cannot find `week04_support.py` | Run from an unexpected directory | Run from `demos/` or the module root; the notebook searches both |
| Softmax overflows to `nan` | Large logits without max shift | Subtract `np.max(z)` before `np.exp` |
| `vectorized matches loop` is `False` | Loop uses `W @ row` instead of `W.T @ row` for a single sample | For one row `x`, `x @ W` equals `W.T @ x`; check orientation |

---

## 9. Bridge to Week 5 and the course

Week 4 deliberately builds every component by hand so Week 5's library calls are
transparent:

| Week 4 (NumPy) | Week 5 (PyTorch) | Notes for the next instructor |
|---|---|---|
| `X @ W + b` | `nn.Linear(n_in, n_out)` | PyTorch stores weights transposed; shapes still follow `(m, n_in) → (m, n_out)` |
| sigmoid, ReLU | `torch.sigmoid`, `nn.ReLU` | Same formulas; check `torch.nn.functional` naming |
| `bce_loss` | `nn.BCEWithLogitsLoss` | Fuses sigmoid + BCE; pass raw logits, not probabilities |
| hand-written `backward` | `loss.backward()` | Gradients accumulate in `.grad`; call `optimizer.zero_grad()` |
| `p -= lr * g` | `optimizer.step()` | `torch.optim.SGD(model.parameters(), lr=...)` |
| manual batch loop | `DataLoader` | Shuffling, batching, and transforms |
| NumPy arrays on CPU | tensors on CPU/GPU | Mention device placement and `.to(device)` |

Week 5 adds tensors, GPU support, `nn.Module`, DataLoaders, a complete training and
evaluation loop, an MNIST classifier, and save/load. The Week 4 assignment's “Bridge to
PyTorch” section is a useful diagnostic for readiness. Later weeks (CNNs in Week 6, edge
deployment in Weeks 7–12) build on the same forward/backward/optimization mental model;
the 33-parameter network here is intentionally small for teaching, not a realistic edge
model.

---

## 10. Source list

See `references.md` for the full annotated list (27 verified sources, accessed
2026-12-30). Core sources used in this guide:

- NumPy documentation — `numpy.dot`, broadcasting, random generator.
- Matplotlib pyplot tutorial — plotting activations, loss curves, and decision boundaries.
- Nielsen, *Neural Networks and Deep Learning* — neurons, gradient descent, backpropagation.
- Stanford CS231n notes — neural-network architecture, optimization, gradient checks.
- Goodfellow, Bengio, & Courville, *Deep Learning*, Chapter 6 — feedforward networks,
  output units, cost functions, backpropagation.
- Rumelhart, Hinton, & Williams (1986) — backpropagation.
- Glorot & Bengio (2010) — initialisation; Nair & Hinton (2010) — ReLU.
- PyTorch documentation and tutorial — Week 5 bridge (`nn.Linear`,
  `BCEWithLogitsLoss`, `Tensor.backward`, `optim.SGD`).
- scikit-learn `make_moons` documentation — definition of the two-moons dataset; Week 4
  reimplements it in NumPy.
- The illustrative case study's domain sources: Esposito et al. (2016), Taştan (2025),
  Ali et al. (2024), U.S. EPA Air Sensor Toolbox and performance targets.
