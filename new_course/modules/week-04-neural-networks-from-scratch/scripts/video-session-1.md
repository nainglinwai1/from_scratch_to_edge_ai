# Week 4 · Session 1 — Video recording script

## From neurons to predictions

| Field | Value |
|---|---|
| **Module** | Week 4 — Neural Networks from Scratch (From Scratch to Edge AI) |
| **Session** | 1 of 2 — From neurons to predictions |
| **Target runtime** | 105 minutes (fits a 90–120 minute slot) |
| **Slide count** | 26 slides (1–26, deck order) |
| **Slide deck source** | `modules/week-04-neural-networks-from-scratch/slides/session-1.md` (Marp Markdown; theme `slides/theme.css`) |
| **Exported deck** | `modules/week-04-neural-networks-from-scratch/slides/export/session-1.html` · `modules/week-04-neural-networks-from-scratch/slides/export/session-1.pptx` |
| **Recording assets** | Slides and their figures (`slides/figures/`); `demos/week04_demo_1_neuron_forward.ipynb` (live demo); canonical values `demos/artifacts/demo1_results.json` |
| **Presenter** | Lead instructor, on camera (picture-in-picture) with 1080p slide screen-capture |
| **Format** | Recorded lesson: presenter camera + slide narration + live annotation + pause-and-attempt student activities + one short live notebook demo; 10-minute break at 0:45 |

**Takeaway sentence (read twice at the open and twice at the close):** “A neural network is a stack of simple, differentiable functions: forward propagation computes a prediction, and backpropagation computes how to change every weight to make it better.”

**Production notes**

- Screen-capture at 1080p (1920 × 1080, 30 fps); slide full-frame with the presenter in a corner picture-in-picture.
- Cursor highlighting on; point at the number being discussed and annotate the formula cards; never park the pointer over an equation.
- Caption-friendly delivery: short sentences, steady pace, numbers read in groups (“one point nine”, “zero point eight six nine nine”), explicit units (“four decimal places”, “percentage points”); pause at full stops and never talk over timed pauses.
- Define each acronym or symbol on first spoken use: `z` pre-activation, `a` activation, `W` weight matrix, `b` bias, `m` batch size, `n_in` and `n_out` layer dimensions, ReLU (rectified linear unit), softmax (normalised exponential).
- Do not read slide text verbatim. Explain the “why”; use the lesson’s analogies and worked arithmetic; paraphrase each table while pointing at its row.
- Read the Week 4 takeaway twice at the open and twice at the close, slowly.
- Canonical numbers only, exactly as in `demos/artifacts/demo1_results.json` and the instructor guide: single neuron `z = 1.9`, sigmoid `0.8699`, step `1`; batch layer `(4,2) @ (2,3) + (3,) -> (4,3)`; `softmax([2.0, 1.0, 0.1]) = [0.6590, 0.2424, 0.0986]`; 2–3–1 forward pass `Z1 = [1.9, 0.3, -0.4]`, `A1 = [1.9, 0.3, 0.0]`, `Z2 = 0.72`, `A2 = 0.6726`, 13 parameters; 2–8–1 network 33 parameters.
- `[PAUSE]` cues are real silent holds; keep the slide or timer card up and do not fill the silence. Timestamps are targets for a live-recorded session: the scripted spoken narration below covers the core explanations, while timed pauses, live annotation, student activities, checkpoints, and the break occupy the rest of each segment; do not pad the narration to fill time.

---

## Run of show

| Timestamp range | Slide number(s) | Segment title | Mode |
|---|---|---|---|
| 0:00–0:07 | 1–3 | Welcome, roadmap, and session objectives | presenter camera + slide narration |
| 0:07–0:29 | 4–9 | Neurons and Checkpoint 1 | slide narration + student activity |
| 0:29–0:45 | 10–13 | Activation functions and their derivatives | slide narration + student activity |
| 0:45–0:55 | 14 | Break | break |
| 0:55–1:10 | 15–18 | Architecture, forward propagation, shape tracking, worked pass | slide narration + live annotation |
| 1:10–1:17 | 19–20 | Checkpoint 2 on shapes and parameter counts | student activity + slide narration |
| 1:17–1:30 | 21–23 | Demo 1, softmax, and common misconceptions | live notebook demo + slide narration |
| 1:30–1:45 | 24–26 | Key takeaways, homework, check-your-understanding, exit ticket | presenter camera + slide narration |

**Timing notes.** Timestamps match the deck’s notes and the session plan: welcome 0:00–0:07; neurons and Checkpoint 1 0:07–0:29 (Checkpoint 1: two minutes of silent work plus one minute circulating, then a three-minute walkthrough); activations 0:29–0:45; break 0:45–0:55; forward propagation and shapes 0:55–1:10; Checkpoint 2 1:10–1:17 (four minutes of work plus a three-minute walkthrough); Demo 1 and softmax 1:17–1:30; wrap-up and exit ticket 1:30–1:45. Activity blocks combine independent calculation, live annotation, and timed pauses. The spoken `[SAY]` lines total about 4,100–4,150 words — roughly 29–30 minutes of continuous speech at 140 wpm — by design: the remaining segment time is for `[DO]` actions, silent `[PAUSE]` time, student work, the live demo, and the break, not continuous talk.

---

## Detailed script

**[0:00:00–0:02:00] Slide 1 — From neurons to predictions**

[ON SCREEN] Title slide, session line, takeaway box.

[SAY] Welcome to Week 4. Last week you trained classical models: logistic regression, K-nearest neighbours, decision trees. Today we open up the neuron and compute a forward pass by hand. Here is our compass for both sessions. “A neural network is a stack of simple, differentiable functions: forward propagation computes a prediction, and backpropagation computes how to change every weight to make it better.” Let me say that again. “A neural network is a stack of simple, differentiable functions: forward propagation computes a prediction, and backpropagation computes how to change every weight to make it better.” Today is the prediction half: weighted sums, activations, shapes. Session 2 is the learning half: loss, gradients, backpropagation, and a NumPy network trained from scratch. No board or GPU is needed.

[DO] Read the takeaway twice; cut to presenter camera.

[TRANSITION] Let’s place today on the road from classical machine learning to PyTorch.

**[0:02:00–0:05:00] Slide 2 — Where we are: from classical ML to neural networks**

[ON SCREEN] Week 2 → Week 5 table; Week 4 highlighted.

[SAY] Read this table as a line of ideas, not a list of weeks. In Week 2 you learned that a batch of data is one NumPy array and that broadcasting lets you add a bias to every row without a loop. In Week 3 you trained logistic regression, which is exactly one neuron with a sigmoid activation: a weighted sum, a bias, and a probability. A neural network stacks many of those neurons into layers. Today we build the forward pass; Session 2 adds the training loop. In Week 5, PyTorch replaces our loops with tensors and automatic differentiation, but every concept stays the same. One way to think about a neural network is as a stack of logistic regressions that learn their own features. The first layer sees the raw inputs; a hidden layer transforms them into new numbers that the next layer can combine. The matrix arithmetic is exactly what you used in Week 2; what changes is that the weights are learned from data rather than chosen by hand.

[DO] Point Week 2 → Week 3 → Week 4 → Week 5.

[TRANSITION] Here is what you will be able to do by the end of today.

**[0:05:00–0:07:00] Slide 3 — Session 1 at a glance**

[ON SCREEN] LO1–LO3 and LO8 preview; agenda with break at 0:45.

[SAY] Three core outcomes today. First, compute a neuron’s weighted sum `z = w · x + b` and explain what weights and bias each do. Second, compare four activation functions — sigmoid, tanh, ReLU, and softmax — by formula, range, derivative, and use. Third, trace shapes through a multi-layer network, count its parameters, and run a forward pass in NumPy. We also preview the PyTorch bridge. Two checkpoints structure the session: Checkpoint 1 on neuron arithmetic at minute 23, and Checkpoint 2 on shapes at one hour ten. The break is at 0:45, right after activations, and Demo 1 is at 1:17. If time gets tight later, softmax can be compressed; the checkpoints and Demo 1 cannot. You will see two checkpoints and one short notebook demo. The demo is the bridge between the arithmetic on paper and the training loop next session, so keep a notebook open if you can.

[DO] Walk the objectives, then the agenda; hold on “Break (10)”.

[TRANSITION] First, why do we need a hidden layer at all?

**[0:07:00–0:11:00] Slide 4 — Why go beyond a linear model?**

[ON SCREEN] Two-moons scatter; bullets on logistic regression and hidden features.

[SAY] Look at these 500 points. The blue circles form an upper crescent and the orange triangles form an interleaving lower crescent. If I asked you to separate the classes with a straight line, how well could you do? Try it in your head. A straight line can manage only about 88 percent, well short of perfect, because the moons interleave in the middle; wherever you put the line, one moon curls around it. A single neuron with a sigmoid is logistic regression, and its decision boundary is exactly one straight line, so it underfits this dataset. The fix is not a more complicated line. It is a hidden layer that multiplies the inputs by a weight matrix, adds a bias, and applies a non-linear activation to produce new features. The output layer then combines those new features into a curved boundary. The two-moons problem is a good test because its shape is obvious to us but not to a linear model. A hidden layer can learn a non-linear feature, for example a combination of the two coordinates that separates the upper crescent from the lower one. The output layer then combines those features, and the boundary between classes curves instead of staying straight.

[PAUSE 30 s] Students predict how well a straight line can separate the two moons.

[REVEAL] Share: about 88 percent (88.6% for a least-squares line), well short of perfect; the moons interleave; a hidden layer plus a non-linear activation bends the boundary.

[DO] Trace one crescent with the cursor; then point to the hidden-layer formula.

[TRANSITION] Start with the smallest building block: one neuron.

**[0:11:00–0:15:00] Slide 5 — The artificial neuron: weights, bias, and a weighted sum**

[ON SCREEN] Neuron diagram; bullets defining weight, bias, weighted sum, activation.

[SAY] A neuron has three parts. Each input `x_i` is multiplied by a weight `w_i`: the weight says how strongly that input pushes the score, and its sign says in which direction. All those products are added together. Then we add a bias `b`, a single number not attached to any input; it shifts the whole threshold. That gives the pre-activation, `z = w · x + b`. Finally an activation function `f` turns `z` into the output `a = f(z)`. Suppose every weight were zero. Then every input would give the same output, the activation of the bias alone; the neuron could not tell inputs apart. That is why we initialise weights randomly rather than at zero. A useful analogy is a weighted vote. Each input casts a vote for or against firing, in proportion to its weight; the bias is a head start or handicap given before voting begins; the activation decides how to report the result. We choose weights so the neuron responds differently to different input patterns, and we choose the bias so it fires only when the evidence is strong enough.

[PAUSE 30 s] Ask: “If all weights are zero, what does the neuron output for any input?”

[REVEAL] The same value for every input, `f(b)`; the neuron cannot distinguish samples.

[DO] Point to inputs, weights, summation node, bias, activation in the diagram.

[TRANSITION] One neuron handles one sample. How do we score a whole batch?

**[0:15:00–0:19:00] Slide 6 — Dot products and batches: one matrix multiply**

[ON SCREEN] Shapes for W, b, X, Z; code block; broadcasting note.

[SAY] A layer with two inputs and three neurons has weight matrix `W` of shape two by three and a bias vector of length three. For one sample stored as a row `x`, the layer output is `x @ W + b`. Now stack `m` samples as rows in a matrix `X` of shape `m` by two. The same expression, `Z = X @ W + b`, produces an `m` by three matrix: each row is one sample’s three pre-activations. NumPy broadcasts the length-three bias across every row, so we do not need a loop. Before I run the code, predict the shapes: two samples, two features, times two features, three neurons. What is `Z`? Why do this as one matrix multiply instead of a loop? Speed and clarity. NumPy delegates the multiplication to compiled code, and the shape notation makes it easy to see whether a layer matches the data. Every row is processed independently, so the same expression scales from one sample to thousands, and when you load data in batches you never need a Python loop over samples.

[PAUSE 45 s] Students write the shape of Z and count the multiplications.

[REVEAL] Z has shape (2, 3); the bias is broadcast across both rows.

[DO] Annotate `(m, n_in) @ (n_in, n_out) = (m, n_out)` and the NumPy code.

[TRANSITION] Let’s put real numbers into the formula.

**[0:19:00–0:23:00] Slide 7 — Worked example: one neuron, four numbers**

[ON SCREEN] Inputs, weights, bias; arithmetic; step and sigmoid outputs; bias change.

[SAY] Predict an exam score from two features: hours studied, `x1 = 3.0`, and hours slept, `x2 = 7.0`. Let the weights be `0.5` and `0.2`, and the bias `-1.0`. The weighted sum is `0.5` times `3.0`, which is `1.5`, plus `0.2` times `7.0`, which is `1.4`, minus `1.0`. That is `1.9`. A step activation returns `1` because `1.9` is not negative. A sigmoid returns `1` over `1` plus `e` to the minus `1.9`, which is `0.8699`. Now change only the bias to `-2.0`. The score falls to `0.9` and the sigmoid to `0.7109`. Same inputs, same weights, different threshold. Think about what the sigmoid value means. `0.8699` is a score between zero and one, not a hard class. For binary classification we treat it as the probability that the label is one and later apply a threshold, usually `0.5`, to turn the probability into a class. The step activation is the simplest threshold; the sigmoid is a smooth version that gives a useful gradient for training.

[PAUSE 30 s] Students recompute the sigmoid for b = −2.0 and check 0.7109.

[REVEAL] z = 0.9; sigmoid(0.9) = 0.7109; the weights set the slope, the bias sets the threshold.

[DO] Write the three arithmetic lines; underline the bias term.

[TRANSITION] Try one yourselves.

**[0:23:00–0:26:00] Slide 8 — Checkpoint 1 — neuron arithmetic**

[ON SCREEN] Inputs, weights, bias for the checkpoint; three parts.

[SAY] Here is a different neuron. Inputs `1.0`, `-2.0`, and `0.5`; weights `0.8`, `-0.4`, and `0.6`; bias `0.2`. Part one: compute `z`. Part two: compute sigmoid, tanh, and ReLU of that `z` to four decimal places. Part three: repeat part one with the bias changed to `-2.0`, and say whether the step activation fires. Three minutes on paper. Write the substitution, not just the final number.

[PAUSE 2:00] Silent student work; display a countdown timer. Circulate and look for sign errors.

[REVEAL] Do not reveal yet; ask two students for their `z` before moving on.

[DO] Start the timer; stop talking for the full two minutes.

[TRANSITION] Let’s check.

**[0:26:00–0:29:00] Slide 9 — Checkpoint 1 — answers**

[ON SCREEN] Worked solution for all three parts.

[SAY] Part one: `0.8` times `1.0` is `0.8`; `-0.4` times `-2.0` is `+0.8`; `0.6` times `0.5` is `0.3`; plus `0.2`. Total `2.1`. Part two: sigmoid of `2.1` is `0.8909`; tanh is `0.9705`; ReLU leaves `2.1` unchanged. Part three: the bias falls by `2.2`, so `z` falls from `2.1` to `-0.1`; the step activation does not fire, and sigmoid is `0.4750`. The most common slip is dropping the sign on the second term. If you did, recompute it: negative times negative is positive. Notice how all three activations agree that the input is in the positive region: sigmoid is above `0.5`, tanh is positive, and ReLU passes the value through. In the second part, the small negative `z` puts the neuron on the other side of every threshold: sigmoid sits just below `0.5`, tanh is slightly negative, and ReLU is exactly zero. The distance of `z` from zero measures how confident the neuron is.

[PAUSE 20 s] Give students a moment to correct their own work.

[DO] Reveal each part in sequence; underline the sign on `(−0.4)(−2.0)`.

[TRANSITION] Now we need to decide what happens after the weighted sum.

**[0:29:00–0:33:00] Slide 10 — Why activation functions are not optional**

[ON SCREEN] Affine layer; two-layer algebra collapsing to one affine map; callout.

[SAY] Suppose we do not use an activation function. A layer is then just an affine transformation, `X W + b`. Stack two of them. The first gives `A1 = X W1 + b1`. Feed that into the second: `A1 W2 + b2`. Expand it: `X W1 W2 + b1 W2 + b2`. That is one affine transformation with weight matrix `W1 W2` and bias `b1 W2 + b2`. A hundred layers would still collapse to a single linear map. A non-linear activation between layers breaks that collapse: sigmoid, tanh, or ReLU applied to the pre-activation makes the composition non-linear, so the decision boundary can bend. Without non-linearity, there is no hidden layer, no matter how many layers you write. This is not a small technicality; it is the reason depth is useful. Once layers are non-linear, adding another layer lets the network represent more complicated shapes by composing simpler bends. When you hear that a deep network learns hierarchical features, the mechanism is this composition of non-linear functions, layer after layer.

[PAUSE 30 s] Students expand a three-layer composition mentally; ask one to state why it still collapses.

[REVEAL] Products of weight matrices are still matrices; composition of affine maps is affine.

[DO] Write the expansion on screen line by line; circle `W1 W2`.

[TRANSITION] The first two activation functions are close cousins.

**[0:33:00–0:37:00] Slide 11 — Sigmoid and tanh: bounded, smooth, saturating**

[ON SCREEN] Comparison table; derivative values; saturation note.

[SAY] Sigmoid maps any real number into the interval zero to one. Its formula is `1` over `1` plus `e` to the minus `z`. Tanh maps into minus one to one, and it is zero-centred. Both are smooth and both saturate: for large positive or negative inputs the curve flattens, and the derivative shrinks toward zero. The derivative formulas are worth memorising. Sigmoid’s derivative is sigmoid times one minus sigmoid, and at zero that is `0.5` times `0.5`, which is `0.25`. Tanh’s derivative is one minus tanh squared, and at zero it is `1.0`. At `z = 1.9`, sigmoid’s derivative has already fallen to `0.8699` times `0.1301`, which is `0.1132`. That shrinking slope is the vanishing-gradient problem. Why two such similar functions? Sigmoid appeared first because it gives a probability, and its derivative has a convenient form in terms of its own output. Tanh became popular for hidden layers because it is zero-centred: negative and positive activations are balanced, which can help gradient descent. Neither is perfect: both are slow when saturated, which is why ReLU became the default for hidden layers.

[PAUSE 30 s] Students compute sigmoid’s derivative at z = 0 and check 0.25.

[REVEAL] 0.25; it is the maximum slope of the sigmoid.

[DO] Point to the derivative row and to the slope at z = 0.

[TRANSITION] Modern hidden layers usually use a simpler function, and multi-class outputs use a different one.

**[0:37:00–0:41:00] Slide 12 — ReLU and softmax: hidden units and class probabilities**

[ON SCREEN] ReLU definition and derivative; softmax definition, stability, example.

[SAY] ReLU is just `max(0, z)`. It outputs zero for negative inputs and the input itself for positive inputs, so its derivative is one for positive `z` and zero otherwise. It is cheap to compute, and for positive inputs it does not saturate; the downside is that a neuron stuck on the negative side outputs zero forever, the so-called dying ReLU. Softmax is a different kind of function. It takes a vector of class scores, called logits, and turns it into a probability distribution: each output is `exp(z_i)` divided by the sum of all the exponentials. The example gives `0.6590`, `0.2424`, and `0.0986`, which sum to one. Subtract the maximum logit before exponentiating; otherwise large logits overflow, even though the math is unchanged. Softmax is a normalised exponential: larger logits get exponentially larger probabilities, but no probability reaches exactly one or zero, and the sum is always one. That normalisation is why it is used for mutually exclusive classes. Because the output depends on all logits at once, a small change in one logit changes every probability smoothly, which is what makes it trainable.

[PAUSE 30 s] Students verify that the three softmax values sum to 1.

[REVEAL] 0.6590 + 0.2424 + 0.0986 = 1.0000.

[DO] Point at the two ranges, the derivative `(Z1 > 0)`, and the softmax code.

[TRANSITION] Here are all four shapes together.

**[0:41:00–0:45:00] Slide 13 — The four activations side by side**

[ON SCREEN] Four-panel figure: sigmoid, tanh, ReLU, softmax example.

[SAY] Use this figure as a visual checklist. The top-left panel is sigmoid, rising from zero to one, with the half-way line dashed. Top-right is tanh, zero-centred, from minus one to one. Bottom-left is ReLU: flat at zero on the left, then a straight line of slope one. Bottom-right is softmax for the logits `2.0`, `1.0`, and `0.1`, giving bars of `0.659`, `0.242`, and `0.099`. Ask yourself three questions: which activation would you use for a binary probability? Sigmoid. For a hidden layer in a modern network? ReLU. For a three-class output? Softmax. And notice that softmax is the odd one out: it is applied across classes, not neuron by neuron. If you remember one thing from this slide, remember the difference between a function's range and its slope. Sigmoid and tanh have bounded outputs, but their slopes shrink at the extremes. ReLU has an unbounded output, but its slope is one for positive inputs and zero for negative ones. Softmax is not elementwise; it produces a distribution across classes.

[PAUSE 30 s] Students write one sentence: why is softmax different from the other three?

[REVEAL] It normalises across the class vector, so outputs depend on each other; the others act elementwise.

[DO] Point to each panel while naming it.

[TRANSITION] Take ten minutes. When we return, we stack neurons into layers.

**[0:45:00–0:55:00] Slide 14 — Break**

[BREAK — 10 minutes]

[ON SCREEN] Break slide, 10 minutes, “Stretch, hydrate, and write down one question about activations.”

[SAY] We are at the break. Take ten minutes. Stretch, hydrate, and write down one question about activations; we will answer a few when we return. After the break: architecture, forward propagation, shape tracking, and Checkpoint 2.

[DO] Hold the slide or timer card for the full ten minutes. Do not fill the silence.

[TRANSITION] Welcome back. Let’s put the neurons together into a network.

**[0:55:00–0:58:30] Slide 15 — Architecture: layers, widths, and notation**

[ON SCREEN] Network diagram; layer definitions; width/depth; notation.

[SAY] This is a feedforward network: information flows left to right, and every neuron in one layer connects to every neuron in the next. The input layer is just the data: it has no weights and no activation. Hidden layers compute learned features. The output layer produces the prediction: one sigmoid for binary classification, or a softmax over classes for multi-class. Width means how many neurons are in a layer; depth means how many weight layers there are. We write `W1` from the input to the first hidden layer, with shape `n_in` by `n_h`, and `b1` with shape one by `n_h`. The pre-activation is `Z1 = X W1 + b1`, and the activation is `A1` of `Z1`. Width controls how many features a layer can compute; depth controls how many transformations the input passes through. A wide single hidden layer can already approximate many functions, but deeper networks often need fewer units to represent the same structure. In this course we will mostly use one or two hidden layers, because we care about seeing the shapes and the training loop, not chasing benchmark accuracy.

[PAUSE 30 s] Students read the network diagram and say how many hidden layers it shows.

[REVEAL] Two hidden layers; the input and output do not count as hidden.

[DO] Point to input, hidden, and output layers; annotate the shapes of W1 and b1.

[TRANSITION] Now push data through it.

**[0:58:30–1:02:00] Slide 16 — Forward propagation: layer by layer**

[ON SCREEN] Recurrence; hidden vs output activations; caching; forward-propagation diagram.

[SAY] The forward pass is one recurrence. Start with `A0` equal to `X`. For each layer, first compute the affine part, `Z` equals the previous activation times `W`, plus `b`. Then apply that layer’s activation, `A = f(Z)`. Hidden layers use ReLU or sigmoid; the output uses sigmoid for a binary probability or softmax for classes. Repeat until you reach the output, which is the prediction. Two implementation details matter. First, use the right activation at the right layer; mixing them up is easy. Second, cache every `Z` and `A`; the backward pass in Session 2 reuses them, so it never has to recompute the forward pass. For now, nothing here learns; the weights are fixed. One subtle point: the forward pass is also the inference pass. When you deploy a trained network, you run exactly this recurrence with fixed weights, no loss, and no backward step. Everything expensive about training is about adjusting the weights; everything at deployment is the forward pass you are writing now.

[PAUSE 30 s] Students name the activation they would use at a hidden layer and at a binary output.

[REVEAL] ReLU or sigmoid for hidden; sigmoid for binary output.

[DO] Point to the recurrence and to the diagram; say “cache” aloud.

[TRANSITION] Before we compute, let the shapes be your guide.

**[1:02:00–1:06:00] Slide 17 — Shape tracking: let the dimensions be your guide**

[ON SCREEN] Shape table for m = 4; batch vs feature dimension; parameter count formula.

[SAY] This table is the single best debugging habit for neural networks. Start with `X` of shape four by two. Layer one multiplies by `W1` of shape two by three and adds `b1` of shape one by three, giving `Z1` of shape four by three. The activation keeps the shape. Layer two multiplies by `W2` of shape three by one and adds `b2` of shape one by one, giving `Z2` of shape four by one. Sigmoid keeps that shape. The batch dimension, four, passes through unchanged. The feature dimension changes from two to three to one. And the parameter count for a dense layer is `n_in` times `n_out` weights plus `n_out` biases. Learn to predict these shapes before you run code, and most dimension errors disappear. A quick sanity check you can do in your head: the number of columns of the previous activation must equal the number of rows of the next weight matrix. If you see `(4, 2)` multiplied by `(3, 5)`, something is wrong before you run any code. A bias has one entry per output neuron, never one per sample.

[PAUSE 30 s] Ask: if the batch becomes 32, which shapes change?

[REVEAL] The first dimension becomes 32 everywhere; parameter shapes stay the same.

[DO] Walk down the table row by row; cover the shape column and reveal.

[TRANSITION] Let’s plug numbers into a full forward pass.

**[1:06:00–1:10:00] Slide 18 — Worked forward pass: a 2 → 3 → 1 network**

[ON SCREEN] Inputs and weights; layer 1 and layer 2 arithmetic; parameter count.

[SAY] One sample, `X` equals `[[1.0, 2.0]]`. Layer one has `W1` equal to `[[0.2, -0.5, 0.1], [0.8, 0.3, -0.4]]`, and `b1` equal to `[0.1, 0.2, 0.3]`. Compute the first hidden pre-activation: `1.0` times `0.2` is `0.2`; `2.0` times `0.8` is `1.6`; plus `0.1` gives `1.9`. The second is `-0.5` plus `0.6` plus `0.2`, which is `0.3`. The third is `0.1` minus `0.8` plus `0.3`, which is `-0.4`. ReLU clips the negative entry, so `A1` is `[1.9, 0.3, 0.0]`. Now layer two: `1.9` times `0.5` is `0.95`; `0.3` times `-0.1` is `-0.03`; the third contributes zero; minus `0.2` gives `0.72`. Sigmoid of `0.72` is `0.6726`. Count parameters: six weights plus three biases, then three weights plus one bias, thirteen in total. Notice how the ReLU clipped exactly one of the three hidden units; the third hidden neuron contributed nothing to this prediction. That is normal, and it is one reason ReLU networks are sparse in practice: on any given input, many hidden units are inactive. Every operation here is one multiply and one add, so you can check the whole pass with a calculator.

[PAUSE 45 s] Students compute Z1 and A1 before the reveal; then compute Z2.

[REVEAL] Z1 = [1.9, 0.3, -0.4]; A1 = [1.9, 0.3, 0.0]; Z2 = 0.72; A2 = 0.6726; 13 parameters.

[DO] Reveal layer 1, then layer 2; annotate the arithmetic.

[TRANSITION] Your turn: shapes and parameter counts.

**[1:10:00–1:14:00] Slide 19 — Checkpoint 2 — shapes and parameter counts**

[ON SCREEN] Batch (32, 4); two layers; four questions.

[SAY] A batch `X` has shape thirty-two by four. Layer one maps four inputs to five neurons with ReLU. Layer two maps five neurons to three outputs with softmax. Part one: give the shapes of `W1`, `b1`, `Z1`, `A1`, `W2`, `b2`, `Z2`, and `A2`. Part two: total trainable parameters. Part three: the batch is reduced to one sample; which shapes change and which stay the same? Part four: a different layer maps seven inputs to eleven neurons; how many parameters does it have, including biases? Four minutes. Write the shapes first, then the counts.

[PAUSE 3:00] Silent student work; display a timer. Circulate and note common errors for the walkthrough.

[REVEAL] Do not reveal until most students have answered part one.

[DO] Start the timer; stop talking.

[TRANSITION] Check your shapes.

**[1:14:00–1:17:00] Slide 20 — Checkpoint 2 — answers**

[ON SCREEN] All four answers; shape-contract callout.

[SAY] Part one: `W1` is four by five, `b1` is one by five; `Z1` and `A1` are thirty-two by five. `W2` is five by three, `b2` is one by three; `Z2` and `A2` are thirty-two by three. Part two: layer one has twenty weights plus five biases, twenty-five; layer two has fifteen weights plus three biases, eighteen; total forty-three. Part three: with one sample, only the first dimension changes: `Z1` and `A1` become one by five, `Z2` and `A2` become one by three. The parameters keep their shapes and broadcast. Part four: seven times eleven is seventy-seven, plus eleven biases, eighty-eight. If you wrote `W1` as thirty-two by four, you multiplied in the wrong order. If your answer to part two was forty-three, you counted both weight matrices and both bias vectors. If you got thirty-eight, you probably forgot one of the bias terms. Bias counts are small next to weights in big layers, but they add up and they matter for every output neuron.

[PAUSE 20 s] Students correct their answers.

[DO] Reveal each part; underline the batch dimension and the bias count.

[TRANSITION] Let’s see this in code.

**[1:17:00–1:21:00] Slide 21 — Demo 1: from neuron to network in NumPy**

[ON SCREEN] Demo 1 summary bullets; notebook filename.

[SAY] Open `demos/week04_demo_1_neuron_forward.ipynb`. It runs in about a second or two, with no downloads. First the single neuron: `z` is `1.9`, sigmoid `0.8699`, step `1`. Then the vectorised layer: a four-by-two batch times a two-by-three weight matrix plus a length-three bias gives four by three, and the loop version matches. Then the activation table and the figure we saw earlier. Then the 2–3–1 forward pass with `A1` equal to `[1.9, 0.3, 0.0]`, `Z2` equal to `0.72`, `A2` equal to `0.6726`, and thirteen parameters. Before each cell runs, predict the shape. That habit is more valuable than memorising the output. Notice what is not in this notebook: no loss, no gradient, no update. This is only the half of the process that computes. If you want a challenge before Session 2, change the input `X`, predict the new `A2` by hand, and then check it in the notebook.

[DO] Switch to the notebook; run cells top to bottom; before each shape cell, ask the class to predict it. Return to slides for the summary.

[TRANSITION] One more output pattern before we finish: softmax in a classifier.

**[1:21:00–1:25:00] Slide 22 — Softmax and multi-class outputs**

[ON SCREEN] Logits to probabilities; example; shift invariance; binary special case; PyTorch preview.

[SAY] A classifier with `C` classes outputs `C` logits. Softmax turns them into `C` probabilities that sum to one. For logits `2.0`, `1.0`, and `0.1`, the probabilities are `0.6590`, `0.2424`, and `0.0986`. Adding any constant to every logit leaves the result unchanged; that is why subtracting the maximum is safe and keeps the exponentials from overflowing. The binary case is the special case with two classes: one sigmoid output is equivalent to a two-class softmax. In training, softmax is paired with cross-entropy, and in PyTorch, `CrossEntropyLoss` expects the raw logits and does the softmax and log internally. That pairing is the first thing we do in Session 2. A useful sanity check: if one logit is much larger than the others, its probability approaches one; if all logits are equal, every class gets the same share. Softmax never outputs exactly zero or one, which keeps the loss finite and the gradient well defined. When you meet PyTorch's cross-entropy loss, remember it expects raw logits, not probabilities, because it applies the log-softmax internally for numerical stability.

[PAUSE 30 s] Students predict softmax([1, 1, 1]) and explain.

[REVEAL] [1/3, 1/3, 1/3], because equal logits give equal exponentials and the sum normalises.

[DO] Point to the shift-invariance line and the binary special case.

[TRANSITION] Let’s clear up four common misunderstandings.

**[1:25:00–1:30:00] Slide 23 — Common misconceptions**

[ON SCREEN] Four myths and realities.

[SAY] Myth one: a neural network is a black box. Reality: it is matrix multiplications, additions, and simple non-linear functions, and you just computed one by hand. Myth two: activation functions are optional. Reality: without them, any stack of layers collapses into one linear map, as we derived. Myth three: the bias is a minor detail. Reality: the bias shifts the threshold; changing it from `0.2` to `-2.0` moved `z` from `2.1` to `-0.1`. Myth four: more layers always means a better model. Reality: depth without non-linearity adds nothing, and capacity must be validated on held-out data, as you saw in Week 3. If you catch yourself thinking one of these, come back to the slide. Misconceptions are worth five minutes because they reappear in exams and in practice. If you think a network is magic, you cannot debug it. If you think the bias is unimportant, your shapes and your training may surprise you. If you think depth is always better, you will skip validation and overfit.

[PAUSE 30 s] Ask students to restate each myth in their own words before revealing the reality.

[DO] Reveal realities one row at a time.

[TRANSITION] Let’s collect the session in five lines.

**[1:30:00–1:33:00] Slide 24 — Key takeaways**

[ON SCREEN] Five takeaway bullets; takeaway box.

[SAY] A neuron computes `z = w · x + b` and then `a = f(z)`. A batch does the same with one matrix multiply, `Z = X W + b`, where the batch dimension stays fixed and the bias broadcasts. The four activations cover the main jobs: sigmoid for binary probability, tanh for a zero-centred hidden layer, ReLU as a modern hidden default, and softmax for class probabilities. Parameters per dense layer are `n_in` times `n_out` plus `n_out`; a 2–3–1 network has thirteen, a 2–8–1 network has thirty-three. Forward propagation repeats `Z` equals previous activation times `W` plus `b`, then `A` equals `f(Z)`, and it caches values for backpropagation. Here is the takeaway again: “A neural network is a stack of simple, differentiable functions: forward propagation computes a prediction, and backpropagation computes how to change every weight to make it better.” Read the five lines again after the session and check whether each one now feels like something you could explain at a whiteboard. If you can derive the 2–3–1 forward pass and count its parameters, you are ready for Session 2.

[DO] Recite the takeaway with the class; read it twice at the close.

[TRANSITION] Here is what to do before Session 2.

**[1:33:00–1:38:00] Slide 25 — Homework and next session**

[ON SCREEN] Exercise 1; install/verify; reading; Session 2 preview.

[SAY] Before Session 2, complete Exercise 1, about twenty minutes: weighted sums, activations, a batch layer, shapes, parameter counts, and a 3–4–2 forward pass. Install the module requirements into the same environment as your Jupyter kernel and check NumPy `1.26.4` and Matplotlib `3.10.9`. There is no PyTorch yet; we build everything in NumPy this week. Read sections one to three of `lessons/session-2.md`, or Nielsen chapters one and two and the CS231n neural-network notes linked in `references.md`. Next session is the lab: loss functions, gradients, backpropagation, a gradient check, and a live-coded 2–8–1 network that reaches 99.00% on 100 held-out test points. Remember the caveat: one error is one percentage point. A note on time: Exercise 1 should take about twenty minutes; if it takes longer because of installation, that is normal. Make sure `python` and your Jupyter kernel use the same environment; the version printouts in the notebook should read NumPy 1.26.4 and Matplotlib 3.10.9.

[DO] Assign Exercise 1 and the reading; show the requirements command.

[TRANSITION] A few questions to check your understanding, then an exit ticket.

**[1:38:00–1:45:00] Slide 26 — Wrap-up, check your understanding, and exit ticket**

[ON SCREEN] Four questions; exit-ticket prompt.

[SAY] Four quick questions. One: a layer has five inputs and four neurons; what are the shapes of `W` and `b`, and how many parameters? `W` is five by four, `b` is one by four or a vector of four; twenty weights plus four biases, twenty-four parameters. Two: why does a ten-layer network without activations behave like a single linear model? Because composing affine maps gives another affine map. Three: what does `softmax` of `[1, 1, 1]` return? One third for each class, because equal logits give equal exponentials. Four: in `Z = X W + b`, which dimensions change when the batch grows from four to forty? Only the first dimension; `Z` becomes forty by three, while `W` and `b` are unchanged. For the exit ticket, write one sentence: “One thing I can compute now that I could not compute 105 minutes ago is …” Hand it in on your way out. Thank you, and see you in Session 2. The exit ticket is not graded; it tells me what to revisit. If you are unsure about an answer, write your question next to your sentence.

[PAUSE 30 s] Students write exit tickets.

[DO] Reveal answers one at a time; collect exit tickets; stop recording.

---

**End of Session 1 script.**
