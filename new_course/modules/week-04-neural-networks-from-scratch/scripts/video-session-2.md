# Week 4 · Session 2 — Video recording script

## Teaching a network to learn

| Field | Value |
|---|---|
| **Module** | Week 4 — Neural Networks from Scratch (From Scratch to Edge AI) |
| **Session** | 2 of 2 — Teaching a network to learn |
| **Target runtime** | 105 minutes (fits a 90–120 minute slot) |
| **Slide count** | 25 slides (1–25, deck order) |
| **Slide deck source** | `modules/week-04-neural-networks-from-scratch/slides/session-2.md` (Marp Markdown; theme `slides/theme.css`) |
| **Exported deck** | `modules/week-04-neural-networks-from-scratch/slides/export/session-2.html` · `modules/week-04-neural-networks-from-scratch/slides/export/session-2.pptx` |
| **Recording assets** | Slides; `demos/week04_demo_2_train_numpy_network.ipynb`; `demos/artifacts/metrics.json`; figures `loss_curve.png`, `lr_comparison.png`, `decision_boundary.png`, `data_splits.png`; `demos/week04_support.py` |
| **Presenter** | Lead instructor, on camera (picture-in-picture) with 1080p slide screen-capture and live notebook capture during Demo 2 |
| **Format** | Recorded lesson: slide narration + hand-calculated worked examples + pause-and-attempt checkpoints + live-coded NumPy demo; 10-minute break at 0:48 |

**Takeaway sentence (read twice at the open and twice at the close):** “A neural network is a stack of simple, differentiable functions: forward propagation computes a prediction, and backpropagation computes how to change every weight to make it better.”

**Production notes**

- Screen-capture at 1080p (1920 × 1080, 30 fps); slides full-frame, switching to the notebook for Demo 2 (segments 1:10–1:31) with the presenter in a corner picture-in-picture.
- Cursor highlighting on; point at the term being discussed and annotate the formulas; never park the pointer over an equation.
- Caption-friendly delivery: short sentences, steady pace, numbers read in groups; explicit precision (“four decimal places”, “scientific notation: three point three seven nine times ten to the minus nine”); pause at full stops.
- Define each symbol on first spoken use: `L` loss, `ŷ` prediction, `p` probability, `m` batch size, `η` (eta) learning rate, `ε` (epsilon) finite-difference step, `⊙` elementwise product, BCE (binary cross-entropy), MSE (mean squared error), autograd (automatic differentiation).
- Do not read slide text verbatim; explain the “why”, derive the worked arithmetic, and paraphrase each table.
- Read the Week 4 takeaway twice at the open and twice at the close, slowly.
- Canonical numbers only, exactly as in `demos/artifacts/metrics.json` and the instructor guide: lr grid `0.01 / 0.1 / 1.0 / 2.0 / 4.0`; validation losses `0.400041 / 0.369380 / 0.145342 / 0.138320 / 0.156611`; validation accuracies `85.00% / 85.00% / 95.00% / 95.00% / 95.00%`; final train loss `0.044240`, val loss `0.138320`; train accuracy `98.33%`, validation `95.00%`; gradient check max relative error `3.379 × 10⁻⁹`; test loss `0.030593`, test accuracy `99.00%` (99/100; TP 49, TN 50, FP 0, FN 1), precision `1.00`, recall `0.98`; misclassified test point probability `0.3722`.
- `[PAUSE]` cues are real silent holds; keep the slide or timer card up and do not fill the silence. Timestamps are targets for a live-recorded session: the spoken narration below covers the core explanations, while timed pauses, hand calculations, student activities, live coding, and the break occupy the rest of each segment; do not pad the narration to fill time.

---

## Run of show

| Timestamp range | Slide number(s) | Segment title | Mode |
|---|---|---|---|
| 0:00–0:05 | 1–2 | Welcome, takeaway, and session objectives | presenter camera + slide narration |
| 0:05–0:28 | 3–8 | Learning loop, MSE, BCE, and Checkpoint 3 | slide narration + student activity |
| 0:28–0:48 | 9–13 | Gradients, gradient descent, backpropagation, worked backward pass | slide narration + live annotation |
| 0:48–0:58 | 14 | Break | break |
| 0:58–1:10 | 15–17 | Gradient-descent step, gradient check, training loop | slide narration + live annotation |
| 1:10–1:22 | 18–20 | Live-coded Demo 2: data, backward pass, training | live notebook demo |
| 1:22–1:31 | 21–22 | Learning-rate selection, then final test evaluation | live notebook demo + slide narration |
| 1:31–1:45 | 23–25 | Misconceptions, key takeaways, PyTorch bridge, homework and assignment | presenter camera + slide narration |

**Timing notes.** Timestamps match the deck’s notes and the session plan. Checkpoint 3 is at 0:21 (three minutes of work, one minute circulating, three minutes of answers). The break is at 0:48, after the worked backward pass. Demo 2 is live-coded from 1:10 to 1:31: training through 1:22, learning-rate selection at 1:22–1:27, and the final test evaluation at 1:27–1:31. The spoken `[SAY]` lines total about 4,300–4,350 words — roughly 31 minutes of continuous speech at 140 wpm — by design: the remaining segment time is for `[DO]` actions, silent `[PAUSE]` time, student work, live coding, and the break, not continuous talk.

---

## Detailed script

**[0:00:00–0:02:00] Slide 1 — Teaching a network to learn**

[ON SCREEN] Title slide, session line, takeaway box.

[SAY] Welcome back to Week 4. In Session 1 you computed predictions by hand: weighted sums, activations, shapes. Today we make the network learn. Here is our compass again: “A neural network is a stack of simple, differentiable functions: forward propagation computes a prediction, and backpropagation computes how to change every weight to make it better.” Let me say it again. “A neural network is a stack of simple, differentiable functions: forward propagation computes a prediction, and backpropagation computes how to change every weight to make it better.” By 1:45 you will have watched a 33-parameter network trained from scratch reach 99.00% on 100 held-out test points, and you will know why that number needs a caveat. The break is at 0:48; the live-coded demo starts at 1:10. Today is the session where the forward pass stops being a calculator exercise and becomes a model that can be fitted to data.

[DO] Read the takeaway twice; cut to presenter camera.

[TRANSITION] Here is the plan for the session.

**[0:02:00–0:05:00] Slide 2 — Session 2 at a glance**

[ON SCREEN] LO4–LO8 bullets; agenda with break at 0:48 and Demo 2 at 1:10.

[SAY] Five outcomes today. You will compute mean squared error and binary cross-entropy and say which problem each fits. You will explain gradients, backpropagation, and gradient descent, and compute the gradients of a small network by hand. You will implement forward and backward propagation in NumPy and verify the gradients with finite differences. You will train with a three-way train, validation, test split, compare learning rates, and evaluate honestly. And you will map each NumPy step to PyTorch for Week 5. Notice the balance: about half concepts and hand calculations, half live coding and interpretation. Checkpoint 3 on losses is at 0:21; the break is at 0:48; Demo 2 begins at 1:10; the assignment briefing is at 1:40. The two checkpoints today are Checkpoint 3 on losses, and the gradient check inside Demo 2, which is a checkpoint in code. The assignment briefing is deliberately last, after you have seen the whole workflow.

[DO] Walk the objectives, then the agenda; hold on “Break (10)”.

[TRANSITION] Start with the gap we left at the end of Session 1.

**[0:05:00–0:08:00] Slide 3 — Recap: from forward pass to learning**

[ON SCREEN] Forward-pass recap; the four-step learning loop; loss vs gradient question.

[SAY] At the end of Session 1, a forward pass gave us a prediction: `Z1` equals `X W1 + b1`, `A1` is the activation, then `Z2`, then a probability `p`. But the weights were hand-set. The network had not learned anything. Learning is a loop with four steps. One: forward, compute predictions for the batch. Two: loss, turn “how wrong?” into one number. Three: backward, compute how the loss changes for every weight and bias. Four: update each parameter a little in the direction that lowers the loss, then repeat. Keep two questions separate: the loss measures how wrong; the gradient tells each weight which way to move and by how much. It helps to think of training as two loops nested inside each other: an inner loop over batches that computes a gradient and updates parameters, and an outer loop over epochs that repeats that process over the dataset. In our tiny demo the whole training set is one batch, so the inner loop runs once per epoch.

[DO] Draw the four-step cycle on the annotation layer; point at forward vs backward.

[TRANSITION] First question: how do we measure wrongness?

**[0:08:00–0:12:00] Slide 4 — Loss functions: measuring wrongness**

[ON SCREEN] Definition of loss; regression vs classification; mean over batch; loss is not accuracy.

[SAY] A loss function maps predictions to a single number, and lower is better. We need two families. When the target is a real number, we use mean squared error. When the target is probability, we use cross-entropy. Training minimises the mean loss over the training batch, while validation loss tells us about generalisation. Why not train on accuracy directly? Accuracy is a step function: moving a weight slightly usually changes no predictions at all, so the gradient is zero and gives no direction. A loss like MSE or cross-entropy is smooth and tells every parameter which way to move, even when the prediction is only slightly wrong. And remember: a model can be accurate and overconfident; its loss still changes. The loss also defines what the network is optimising. If you choose MSE for a classification problem, you tell the model that being confidently wrong is only mildly bad; if you choose cross-entropy, you tell it that being confidently wrong is very bad. That choice shapes the gradient and therefore the model.

[PAUSE 30 s] Ask: why not minimise accuracy directly?

[REVEAL] Accuracy has zero gradient almost everywhere; smooth losses provide direction.

[DO] Point to “loss is not accuracy”; underline “smooth”.

[TRANSITION] Start with the regression loss.

**[0:12:00–0:16:00] Slide 5 — Mean squared error (MSE)**

[ON SCREEN] MSE formula; gradient; worked example; sensor-calibration note.

[SAY] Mean squared error is the average of squared differences: `y` minus `y-hat`, squared, summed over samples, divided by `n`. Squaring makes large errors count much more than small ones, and it makes the sign disappear. The gradient with respect to one prediction is `2` over `n` times `y-hat` minus `y`. Let’s compute the worked example. Labels `1`, `0`, `1`; predictions `0.9`, `0.1`, `0.8`. Errors: `0.1`, `-0.1`, `0.2`. Squares: `0.01`, `0.01`, `0.04`. Sum `0.06`, divide by three, `0.02`. Notice the gradient is zero when the prediction is perfect and grows linearly with the error. MSE is the natural loss for regression, for example calibrating a low-cost sensor against a reference instrument, which is our case study for this week. MSE has a useful interpretation: the root mean squared error is in the same units as the target, so an RMSE of two degrees means a typical error of about two degrees. That makes it easy to explain to a domain expert, which is why regression reports often show RMSE alongside MSE.

[PAUSE 30 s] Students recompute the MSE from the errors.

[REVEAL] 0.01 + 0.01 + 0.04 = 0.06; 0.06 / 3 = 0.02.

[DO] Annotate the three lines of arithmetic; point to the gradient formula.

[TRANSITION] For probabilities, there is a better loss.

**[0:16:00–0:21:00] Slide 6 — Cross-entropy: binary and multi-class**

[ON SCREEN] BCE and multi-class CE formulas; confident-right vs confident-wrong numbers; sigmoid pairing; clipping.

[SAY] Binary cross-entropy is minus the average of `y` times log `p`, plus one minus `y` times log of one minus `p`. If the true label is one, only the log `p` term survives. If the label is zero, only the log of one minus `p` term survives. So we are always taking the log of the probability the model assigned to the correct class. Check two cases. Confident and right: label one, prediction `0.99`; minus log of `0.99` is `0.0101`. Confident and wrong: label one, prediction `0.01`; minus log of `0.01` is `4.6052`, while MSE for the same prediction is only `0.9801`. Cross-entropy punishes confident mistakes, which is exactly what a probability model should do. It also pairs cleanly with a sigmoid output: the combined derivative is simply `p` minus `y`. Clip probabilities to the range `1e-12` to `1 - 1e-12` before taking the log. Where does the log come from? It comes from maximum likelihood: if the label is one, we want the predicted probability to be as close to one as possible; the log turns products of probabilities into sums, and the minus sign turns maximisation into minimisation. You do not need the derivation today, but the intuition is that the log grows steeply as the predicted probability for the correct class approaches zero. For multi-class classification, softmax probabilities pair with categorical cross-entropy: CE equals minus the sum over classes of `y_c` times log `p_c`. Because the label is one-hot, only the true class contributes. For probabilities `[0.7, 0.2, 0.1]` and true class 1, CE is minus log `0.2`, which is `1.609` — the same calculation as quiz A7.

[PAUSE 30 s] Students compute −ln(0.99) and −ln(0.01) and compare with 0.01 and 4.61.

[REVEAL] 0.01005 and 4.60517; MSE gives 0.0001 and 0.98010.

[DO] Point to the two-term structure; underline the clipping range.

[TRANSITION] Try both losses on the same numbers.

**[0:21:00–0:25:00] Slide 7 — Checkpoint 3 — compute MSE and BCE**

[ON SCREEN] Three parts with labels and predictions.

[SAY] Three parts, four minutes. Labels `1` and `0`; predictions `0.7` and `0.4`. Part one: compute the MSE. Part two: treat the same predictions as probabilities and compute the BCE. Part three: for one sample with label one, compute BCE and MSE when the prediction is `0.99`, then repeat for a confident mistake with prediction `0.01`. Which loss punishes the confident mistake more? Show the substitution for every part. Hints: for MSE, square the differences and average; for BCE, substitute into both terms and mind the minus sign. Do not forget that the average divides by the number of samples. Work slowly: the two losses use different scales, so a BCE of about `0.43` and an MSE of `0.125` on the same predictions is not a contradiction. They answer slightly different questions about the error.

[PAUSE 3:00] Silent student work; display a timer; circulate and note sign errors.

[REVEAL] Do not reveal until most students have attempted all three parts.

[DO] Start the timer; stop talking.

[TRANSITION] Check your numbers.

**[0:25:00–0:28:00] Slide 8 — Checkpoint 3 — answers**

[ON SCREEN] Worked answers and the comparison table.

[SAY] Part one: errors `0.3` and `-0.4`; squares `0.09` and `0.16`; sum `0.25`; divide by two, `0.125`. Part two: minus one half times the sum of log `0.7` and log of `1 - 0.4`. Log `0.7` is `-0.35667`; log `0.6` is `-0.51083`; the sum is `-0.86750`; times minus one half gives `0.43375`. Part three: for prediction `0.99`, BCE is minus log `0.99`, `0.01005`; MSE is `0.01` squared, `0.0001`. For prediction `0.01`, BCE is `4.60517`; MSE is `0.99` squared, `0.98010`. Cross-entropy punishes the confident mistake about four point seven times more. Under the sigmoid, that also produces a much larger gradient: `p - y` is almost minus one. One more observation: the average of the two MSE terms is `0.125`; the average of the two log terms is `0.434`. If you forgot to divide by two, you would get `0.25` and `0.8675`. The division matters, especially when the batch size changes.

[PAUSE 20 s] Students correct their work.

[DO] Reveal each part; write the ratio 4.7 next to the table.

[TRANSITION] Now we know how wrong. How do we find which way to move?

**[0:28:00–0:32:00] Slide 9 — Gradients: the slope of the loss**

[ON SCREEN] Definition of gradient; sign and magnitude; one-dimensional example; need for backprop.

[SAY] A gradient is a vector of partial derivatives: for each parameter, how much the loss changes if that parameter changes slightly. The sign tells you the direction. If the partial derivative with respect to a weight is positive, increasing that weight increases the loss, so you should decrease it. The magnitude tells you how steep the slope is; at a minimum, the gradient is zero. One-dimensional example: `L(w) = (w - 3)²`. The derivative is `2(w - 3)`. At `w = 0`, the gradient is `-6`: the function slopes downward to the right, so increase `w` to reduce the loss. In a network, the loss depends on every layer at once, so we need an efficient way to compute every partial derivative: backpropagation. For a function of one variable, the derivative is the slope of the tangent line. For a function of many variables, the gradient is the vector of slopes along each coordinate axis. It points in the direction of steepest increase of the loss; its negative points downhill. That is why the update subtracts the gradient rather than adding it.

[PAUSE 30 s] Students evaluate the gradient of (w − 3)² at w = 4 and say which way to step.

[REVEAL] 2(4 − 3) = +2; decrease w.

[DO] Draw a small loss curve and tangent at w = 0; point to the sign rule.

[TRANSITION] Use the gradient to change the parameters.

**[0:32:00–0:36:00] Slide 10 — Gradient descent and the learning rate**

[ON SCREEN] Update rule; worked step; learning-rate failure modes; diagram; full-batch note.

[SAY] Gradient descent repeats one line: the new parameter is the old parameter minus the learning rate times the gradient. The learning rate, eta, scales every step. Worked step: `w = 0`, gradient `-0.5`, eta `0.5`. New `w` is `0` minus `0.5` times `-0.5`, which is `+0.25`. The sign flips because we move opposite the gradient. If eta is too small, training crawls and may not fit within the epoch budget. If eta is too large, steps overshoot, the loss bounces, and validation loss can rise. The learning rate is a hyperparameter, not learned from the data; we choose it on validation data. This demo uses full-batch gradient descent: every step uses all 300 training points. Mini-batch descent uses a smaller subset per step and is the norm for large datasets. The learning rate applies to every parameter equally in this simple version. In later weeks you will meet optimizers such as Adam that adapt the step size per parameter, but they are still built on the same idea: the negative gradient gives the direction, and a scalar controls how far to step.

[PAUSE 30 s] Students compute one step with w = 0, gradient −0.5, eta = 0.1.

[REVEAL] w = 0 − 0.1(−0.5) = 0.05.

[DO] Point to the diagram; annotate the update line.

[TRANSITION] How do we get the gradient for every layer?

**[0:36:00–0:40:00] Slide 11 — Backpropagation: the chain rule**

[ON SCREEN] Definition; chain rule; caching; gradient shapes; backprop vs gradient descent; diagram.

[SAY] Backpropagation is an algorithm that computes the gradient of one scalar loss with respect to every parameter by walking backward from the output and reusing values from the forward pass. It is the chain rule applied systematically. If `L` depends on `z`, and `z` depends on `w`, then the derivative of `L` with respect to `w` is the derivative of `L` with respect to `z`, times the derivative of `z` with respect to `w`. In a network, we multiply local derivatives layer by layer. That is why we cache `Z` and `A` in the forward pass. And every gradient has the same shape as the parameter it updates. One distinction to keep sharp: backpropagation computes gradients; gradient descent uses them to update parameters. Backprop is not the optimizer. A mistake students often make is to think backpropagation needs a separate pass for each parameter. It does not: the backward pass reuses shared intermediate derivatives, so one pass computes every gradient. That is why a network with millions of parameters can still be trained step by step.

[PAUSE 30 s] Students explain the difference in one sentence to a neighbour.

[REVEAL] Backprop = computes gradients; gradient descent = updates parameters using them.

[DO] Point to the diagram’s arrows; write the chain-rule equation.

[TRANSITION] Here are the equations for our network shape.

**[0:40:00–0:44:00] Slide 12 — Backprop through the output and hidden layers**

[ON SCREEN] Code block with output-layer and hidden-layer gradients; notes on 1/m and ReLU.

[SAY] For a batch of `m` samples with a sigmoid output and binary cross-entropy, the output gradient simplifies to `(A2 - Y) / m`. The derivative of the sigmoid and the derivative of the log loss cancel, leaving that clean difference. `dW2` is `A1` transposed times `dZ2`; `db2` is the sum of `dZ2` over rows, keeping dimensions. For the hidden layer, `dA1` is `dZ2` times `W2` transposed. Then multiply elementwise by the sigmoid derivative, `A1` times one minus `A1`, to get `dZ1`. `dW1` is `X` transposed times `dZ1`, and `db1` is the sum of `dZ1`. Every line mirrors a forward-pass line, in reverse. If the hidden layer were ReLU, the derivative would be one wherever `Z1` is positive and zero elsewhere. The transposes in `dW2 = A1.T @ dZ2` and `dW1 = X.T @ dZ1` come from summing the contributions of each sample. Each sample contributes an outer product of its input activation and its output error; stacking samples as rows turns the sum over samples into a matrix multiply. If you ever forget whether a transpose is needed, check the shapes: the gradient must match the weight.

[PAUSE 30 s] Ask: why is there a 1/m in dZ2?

[REVEAL] The loss is a mean over the batch, so its derivative has a 1/m.

[DO] Point to each line and connect it to its forward counterpart.

[TRANSITION] Let’s work one backward pass by hand.

**[0:44:00–0:48:00] Slide 13 — Worked backward pass: a 2 → 2 → 1 network**

[ON SCREEN] One sample; forward values; backward computation line by line.

[SAY] One sample: input `[1.0, 2.0]`, label one. `W1` is `[[0.2, -0.3], [0.4, 0.1]]`, `b1` is `[0.0, 0.1]`; `W2` is `[[0.5], [-0.2]]`, `b2` is `[0.0]`. Forward: `z1` is one and zero; `a1` is `0.7311` and `0.5`; `z2` is `0.2655`; `a2` is `0.5660`; the loss is minus log of `0.5660`, `0.5692`. Backward: `dZ2` is `a2` minus one, `-0.4340`. `dW2` entries are each hidden activation times `dZ2`: `-0.3173` and `-0.2170`; `db2` is `-0.4340`. `dA1` is `dZ2` times `W2` transpose: `-0.2170` and `+0.0868`. Multiply elementwise by `a1` times one minus `a1`, which is `0.1966` and `0.25`: `dZ1` is `-0.0427` and `+0.0217`. Outer product with the input gives `dW1`. Pause for the break; after it we apply these gradients. Notice how every intermediate value from the forward pass reappears in the backward pass. That is not an accident: the chain rule for a composition of functions needs the local derivatives evaluated at the actual values the forward pass produced. That is why we cache them.

[PAUSE 20 s] Students compute dW2[0] = a1[0] × dZ2 before the reveal.

[REVEAL] dW2[0] = 0.7311 × (−0.4340) = −0.3173.

[DO] Reveal backward lines one at a time; circle the hidden sigmoid derivative.

[TRANSITION] Break.

**[0:48:00–0:58:00] Slide 14 — Break**

[BREAK — 10 minutes]

[ON SCREEN] Break slide, 10 minutes, “When we return: one gradient-descent step, a gradient check, and live coding.”

[SAY] We are at the break. Ten minutes. When we return, we apply the gradients from this worked example, verify them with finite differences, and then open Demo 2 and build the whole training loop live.

[DO] Hold the slide or timer card for the full ten minutes. Do not fill the silence.

[TRANSITION] Welcome back. Let’s take one step.

**[0:58:00–1:02:00] Slide 15 — Worked example: one gradient-descent step**

[ON SCREEN] Update lines; new forward values; loss decrease.

[SAY] Use learning rate `0.5`. `W2` goes from `[0.5, -0.2]` to `[0.6586, -0.0915]`; `b2` to `0.2170`. `W1` becomes `[[0.2213, -0.3109], [0.4427, 0.0783]]`; `b1` becomes `[0.0213, 0.0891]`. Now run the forward pass again. `z1` is `1.128` and `-0.065`; `a1` is `0.7555` and `0.4837`; `z2` is `0.6703`; `a2` is `0.6616`. The new loss is minus log of `0.6616`, `0.4131`. It fell from `0.5692` to `0.4131`, a drop of `0.1560`. The gradient pointed uphill, so we stepped downhill. That is gradient descent in one picture. Take a moment to compare the new probability with the old one. For this sample, the predicted probability of class one rose from `0.5660` to `0.6616`, moving toward the true label one, and the loss fell. That is exactly what one gradient step should do. It does not guarantee that every step reduces the loss, especially with a large learning rate, but for a small step it usually does.

[PAUSE 30 s] Students compute the new loss change 0.5692 − 0.4131.

[REVEAL] 0.1560.

[DO] Reveal the update lines; show the two losses with an arrow.

[TRANSITION] We computed these gradients by hand and by formula. How do we know the formula is right?

**[1:02:00–1:06:00] Slide 16 — Gradient checking: trust, but verify**

[ON SCREEN] Central-difference formula; relative error; verified Demo 2 and Exercise 3 values.

[SAY] A gradient check compares the analytic gradient with a numerical estimate. For each parameter, nudge it up by a small epsilon, evaluate the loss; nudge it down by epsilon, evaluate the loss; divide the difference by two epsilon. That is a central difference. Compare it with the backprop gradient using a relative error: the absolute difference divided by the sum of the absolute values, with a tiny floor to avoid dividing by zero. In Demo 2 we check all 33 parameters on five samples and get a maximum relative error of `3.379` times ten to the minus nine. In Exercise 3, one sample, the error is `1.459` times ten to the minus ten. Anything above `1e-6` is a red flag: wrong shape, missing sign, or a forgotten activation derivative. The check is expensive per parameter, so run it on a few samples once, then trust the analytic gradients. The finite-difference check is only as good as the epsilon you choose. If epsilon is too large, the estimate is inaccurate because the loss curve bends; if it is too small, rounding error dominates. Around `1e-5` with float64 is a good compromise, and checking a handful of samples keeps the cost manageable.

[PAUSE 30 s] Ask: why central difference instead of one-sided difference?

[REVEAL] The central difference cancels the first-order error term and is accurate to O(ε²).

[DO] Point to the formula and the verified values; underline 1e-6 threshold.

[TRANSITION] Everything is in place. Here is the whole loop.

**[1:06:00–1:10:00] Slide 17 — The training loop**

[ON SCREEN] Six-line training loop code; epoch, validation, runtime notes.

[SAY] Here is the entire training loop in six lines. Initialise parameters with a seed. For each epoch: forward on the training set, getting predictions and a cache; compute the loss; call backward to get gradients; then for each parameter and gradient, subtract the learning rate times the gradient. The order matters: forward, loss, backward, update. Validation forward passes use no gradient and no update. In Demo 2, the training set has 300 points, so one epoch is one full-batch step, and we run 2,000 epochs, which takes about two to three seconds on a laptop CPU. This is deliberately tiny so you can see every step. The same loop, unchanged, will train much larger networks in later weeks. In a real project you would put this loop in a function, log the losses, and inspect them. We do the same in Demo 2 and save the results to a JSON file, so every number in the lesson and slides comes from one executable run.

[PAUSE 30 s] Students identify which line corresponds to step 3 of the learning loop.

[REVEAL] `grads = backward(...)` is step 3; the update loop is step 4.

[DO] Point to each line in order; trace the loop arrow.

[TRANSITION] Let’s open the notebook and run it.

**[1:10:00–1:14:00] Slide 18 — Demo 2, part 1: data and forward pass**

[ON SCREEN] Demo 2 bullets; three-panel train/validation/test figure.

[SAY] Open `demos/week04_demo_2_train_numpy_network.ipynb`. First we generate 500 two-moons points with noise `0.18` and seed `42`. Then a stratified split: 300 training points, 100 validation, 100 test. Look at the three panels: each keeps the same 50-50 class balance and the same crescent shape. Next, standardise features using the training mean `[0.4942, 0.2702]` and standard deviation `[0.8780, 0.5094]`, and apply those exact numbers to validation and test. Fitting the standardiser on all 500 points would leak information. Then we build the 2–8–1 network with sigmoid activations: 16 weights plus 8 biases in layer one, 8 weights plus 1 bias in layer two, 33 parameters. At initialisation, the training loss is `0.6839` and accuracy is `54.33%`. That loss is close to log two, the loss of a coin flip. Run the forward-pass cell and check the shapes: `(300, 2)` to `(300, 8)` to `(300, 1)`. The data split is where honest evaluation starts. If we tuned the standardiser or the learning rate on the test set, the final number would be optimistic. The 100 test points stay in a box until the very end of the notebook.

[PAUSE 30 s] Ask: why fit the standardiser on train only?

[REVEAL] So validation and test data never influence preprocessing; that would be leakage.

[DO] Switch to notebook; run Section 1; point at the three panels; run the forward pass and read the loss.

[TRANSITION] Now the backward pass.

**[1:14:00–1:18:00] Slide 19 — Demo 2, part 2: backward pass live-coded**

[ON SCREEN] The backward function code; gradient shapes; gradient-check result.

[SAY] Here is the backward function, live. `dZ2` is `A2 - y_col`, divided by the batch size `m`. `dW2` is `A1` transposed times `dZ2`; `db2` is the row sum. `dA1` is `dZ2` times `W2` transposed. `dZ1` multiplies elementwise by `A1` times one minus `A1`. `dW1` is `X` transposed times `dZ1`; `db1` is the row sum. Before running, predict the shapes: `dW1` must match `W1`, two by eight; `dW2` must match `W2`, eight by one. Now run the gradient-check cell. It checks all 33 parameters on the first five training samples with epsilon `1e-5` and prints a maximum relative error of `3.379` times ten to the minus nine, then PASS. That is our independent confirmation that the backward pass is right. If the gradient check fails, do not train. Debugging a training loop with a wrong gradient is much harder than debugging the backward function on its own. Isolate the network, shrink the batch to a handful of samples, and compare analytic and numerical gradients parameter by parameter.

[DO] Type or step through the backward cell; run the gradient-check cell; hold on PASS; highlight the max relative error.

[TRANSITION] With correct gradients, we can train.

**[1:18:00–1:22:00] Slide 20 — Demo 2, part 3: training loop and loss curve**

[ON SCREEN] Training numbers; two-panel loss curve.

[SAY] Run the training cell: learning rate `2.0`, 2,000 full-batch epochs, seed 42. The training loss falls from `0.6839` at epoch zero to `0.2658` at epoch 100, `0.0762` at epoch 1,000, and `0.0442` at the final epoch. Validation loss ends at `0.1383`. Training accuracy is `98.33%`; validation accuracy is `95.00%`. Look at the two panels: linear on the left, log scale on the right. Both losses fall smoothly. A straight line on a log plot would mean exponential decay; here the curve bends and flattens as it approaches the minimum. The validation loss sits above the training loss, as expected, and the gap is modest. Is the model overfitting? Not badly on this dataset. But notice: we have not chosen the learning rate yet. One implementation detail: the training loss recorded for each epoch is evaluated at the start of that epoch, before its update; the validation loss is evaluated after the update. That is why the first training loss, `0.6839`, is the random network, close to log two. The difference between recording before or after the final update is tiny and does not change any conclusion.

[PAUSE 30 s] Ask: is training loss alone enough to choose the learning rate?

[REVEAL] No; it can reward overfitting or overshooting. Use validation.

[DO] Run the training cell and loss-curve cell; point at the log-scale panel.

[TRANSITION] Before we open the test set, let’s choose the learning rate on validation data.

**[1:22:00–1:27:00] Slide 21 — Learning-rate comparison**

[ON SCREEN] Learning-rate bullets; two-panel comparison figure.

[SAY] Before we open the test set, we choose the learning rate on validation data. We train five copies of the same network with the same seed, 2,000 epochs each, and compare them on validation data. Learning rate `0.01` ends with validation loss `0.4000` and accuracy `85.00%`; it clearly underfits. `0.1` is similar. `1.0` reaches validation loss `0.1453` and `95.00%`. `2.0` reaches the lowest validation loss, `0.1383`, and `95.00%`. `4.0` reaches the lowest training loss, `0.0349`, but its validation loss rises to `0.1566`; the steps are large enough to overshoot and fit training noise. If we chose by training loss, we would pick `4.0` wrongly. Choosing on validation picks `2.0`. The test set has not been touched yet, so the final test evaluation on the next slide will still be a fair, held-out estimate for this selected model. Look at the right panel: three learning rates tie at `95.00%` validation accuracy, so accuracy alone cannot choose between them. The validation loss breaks the tie: `2.0` has the lowest loss. This is a small but important lesson: a coarse metric like accuracy on 100 points can hide real differences in confidence, while loss uses the full probability output.

[PAUSE 30 s] Ask: which learning rate would training loss pick, and which does validation pick?

[REVEAL] Training loss picks 4.0 (0.0349); validation picks 2.0 (lowest val loss 0.1383).

[DO] Run or show the comparison cell; point at the outlined 2.0 bar and the 4.0 curve. Do not open the test-evaluation cell yet.

[TRANSITION] The learning rate is chosen. Now the part we have been saving: the test set.

**[1:27:00–1:31:00] Slide 22 — Demo 2, part 4: decision boundary and honest test evaluation**

[ON SCREEN] Test metrics; confusion matrix; misclassified point; decision-boundary figure.

[SAY] The learning rate is selected on validation at `2.0`, and the test split is still untouched. Only now do we touch the 100 test points. The test loss is `0.0306`; accuracy is `99.00%`, that is 99 of 100. The confusion matrix: 49 true positives, 50 true negatives, zero false positives, one false negative. Precision is `1.00`; recall is `0.98`. The single error is a class-one point predicted at probability `0.3722`, close to the boundary. Look at the decision-boundary figure: the black contour is where the network predicts one half. It curves between the moons, which a single neuron could not do. Now the honest-evaluation point: 99 out of 100 is not the same claim as 9,900 out of 10,000. One error moves this number by a full percentage point. Report the test size and the error count, not just the percentage, and treat this as an estimate from a small sample. Notice the black contour and the shaded regions. The shading shows the predicted probability, not just the hard class; the model is uncertain only in a narrow band around the boundary and at the one misclassified point.

[PAUSE 30 s] Ask: why is 99.00% on 100 points not as strong as 99.00% on 10,000?

[REVEAL] Each error is worth 1 pp here; small samples have much wider uncertainty.

[DO] Run the test cell and plot; point at the single misclassified point; read the confusion matrix.

[TRANSITION] Let’s name the traps.

**[1:31:00–1:36:00] Slide 23 — Common misconceptions and failure modes**

[ON SCREEN] Five myths and realities table.

[SAY] Five traps. One: “backpropagation is gradient descent.” No: backprop computes gradients; gradient descent uses them. Two: “lower training loss always means a better model.” Our `4.0` run had the lowest training loss and worse validation loss than `2.0`. Three: “a gradient check is optional.” A silent bug in a backward pass can still make the loss fall a little; 33 parameters on five samples took milliseconds and caught nothing because the implementation was right, which is exactly the confidence we wanted. Four: “tune hyperparameters on the test set.” Use validation; evaluate test once at the end; on 100 test points one error is one percentage point. Five: “neural networks always need big data and GPUs.” This 33-parameter network trains in about two to three seconds on a laptop CPU and scores 99.00% on 100 test points. That is a useful toy result, not a claim about every problem. A sixth failure mode is skipping the standardiser, or fitting it on all the data. That changes feature scales and can leak information; the demo fitted it on the training split only for that reason.

[PAUSE 30 s] Students restate one myth in their own words.

[DO] Reveal realities one row at a time.

[TRANSITION] Pull the session together.

**[1:36:00–1:40:00] Slide 24 — Key takeaways and bridge to PyTorch**

[ON SCREEN] Five takeaways; NumPy-to-PyTorch mapping table.

[SAY] The takeaways. Choose the loss for the output type: MSE for regression, BCE for binary probability, softmax plus cross-entropy for classes. Backpropagation applies the chain rule from output to input; for sigmoid plus BCE the output gradient is `(A2 - Y) / m`; every gradient matches its parameter shape. Gradient descent updates every parameter in the negative gradient direction with a learning-rate step, chosen on validation data. Evaluate honestly with train, validation, and test; touch test once; report the denominator and error count. Our verified run: 33 parameters, 2,000 epochs, learning rate `2.0`, test accuracy `99.00%`, 99 of 100. Now look at the mapping table. Next week, `X @ W + b` becomes `nn.Linear`; sigmoid or ReLU becomes `torch.sigmoid` or `nn.ReLU`; BCE becomes `nn.BCEWithLogitsLoss`; your hand-written backward becomes `loss.backward()`; and `p -= lr * g` becomes `optimizer.step()` after `optimizer.zero_grad()`. PyTorch automates the backward pass, but you now know exactly what it is doing. The big change next week is autograd. PyTorch records the operations of the forward pass in a computation graph and computes the gradients in one backward call. It does not remove the need to understand shapes, activation derivatives, or the difference between training and validation; it automates the bookkeeping you did by hand today.

[DO] Recite the takeaway twice at the close; point down the mapping table.

[TRANSITION] Here is the work for next week.

**[1:40:00–1:45:00] Slide 25 — Homework, assignment briefing, and next week**

[ON SCREEN] Exercises 2 and 3; assignment summary; Week 5 preview.

[SAY] Before Week 5, Session 1: complete Exercise 2, about 25 minutes, on activations and losses including the plots and stability checks; and Exercise 3, about 30 minutes, on the worked backward pass, the gradient check, one update, and the XOR training loop. Then the assignment, worth 20 points. Build, train, and analyse your own NumPy network on two moons or another approved synthetic binary dataset. You must implement forward propagation, backward propagation, and the training loop yourself; pass a gradient check; plot the loss curve; report accuracy, a confusion matrix, precision, and recall on a test set you did not use for choices; compare at least three learning rates or run one ablation on validation data; and write a 400 to 600 word report that includes the required Tools used disclosure. The full brief and rubric are in `assignment/`. Next week: PyTorch tensors, CPU and GPU, reshaping, autograd, `nn.Module`, DataLoaders, a training and evaluation loop, an MNIST classifier, and save and load. Thank you, and see you in Week 5. A note on the assignment: you may reuse the two-moons generator and the helper functions from `demos/week04_support.py`, but the network mathematics and training loop must be your own. Cite any course code you reuse. The report is a short analysis, not a transcript of the code.

[DO] Assign Exercises 2 and 3; hold on `assignment/assignment.md` and `rubric.md`; stop recording.

---

**End of Session 2 script.**
