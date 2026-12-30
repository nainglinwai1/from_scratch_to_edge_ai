# Week 4 Exercises

Three short, formative exercises that practise the arithmetic and code behind the Week 4
two-session material. Each notebook states its goal, time estimate, what to submit, and a
self-check. Fully executed solutions live in [`solutions/`](solutions/).

| # | Notebook | Goal | Time | What to submit |
|---|---|---|---|---|
| 1 | `exercise_1_neuron_forward.ipynb` | Compute a neuron's weighted sum and activations, vectorise a dense layer over a 5-sample batch with a loop check, trace shapes through a 3–4–2 forward pass, and count parameters | ~20 min | Completed TODO cells, printed values and shapes, three reflection answers |
| 2 | `exercise_2_activations_loss.ipynb` | Implement sigmoid, tanh, ReLU, softmax, and the sigmoid derivative; plot the four activations; implement MSE and BCE; test numerical stability; compare the two losses | ~25 min | Working functions, a four-panel figure, loss tables and stability checks, three reflection answers |
| 3 | `exercise_3_backprop_training.ipynb` | Implement forward and backward propagation for a 2–2–1 network, verify analytic gradients with central finite differences, apply one gradient-descent step, and train a 2–4–1 network on XOR | ~30 min | Completed functions, passing gradient check, worked update values, XOR loss curve, three reflection answers |

Total: about 75 minutes of guided practice. Suggested timing: Exercise 1 after Session 1;
Exercises 2 and 3 after Session 2. Exercise 2's implementation and plotting can be started
before Session 2 if you want a head start, but the loss reflection benefits from the
Session 2 lesson.

Solutions:

- `solutions/exercise_1_neuron_forward_solution.ipynb`
- `solutions/exercise_2_activations_loss_solution.ipynb`
- `solutions/exercise_3_backprop_training_solution.ipynb`

The solutions mirror the student notebooks with the TODOs filled in and are executed with
visible outputs. Attempt each exercise before opening its solution.

## Expected results (self-check summary)

**Exercise 1 — Neuron forward pass**

- Task 1: `z = 2.1`; `sigmoid(z) = 0.8909`; `tanh(z) = 0.9705`; `relu(z) = 2.1`.
- Task 2: `Z` and `A` have shape `(5, 4)`; the first row of `Z` is `[0.6, −1.3, −0.4, 0.8]`;
  the loop and vectorised results agree (`True`).
- Task 3: `Z1`, `A1` shape `(2, 4)`; `Z2`, `A2` shape `(2, 2)`; `Z2` first row
  `[0.62, −0.36]`; `A2` first row `[0.6502, 0.4110]`; `n_params = 26`.

**Exercise 2 — Activations and loss**

- `sigmoid(0) = 0.5`; `sigmoid(−3) = 0.047426`; `tanh(1) = 0.761594`;
  `relu(−2) = 0`; `sigmoid_derivative(0) = 0.25`.
- `softmax([2.0, 1.0, 0.1]) = [0.65900114, 0.24243297, 0.09856589]`, sum `1.0`.
- Four-panel figure: sigmoid, tanh, ReLU, softmax bars with `0.659`, `0.242`, `0.099`.
- `mse_loss([1,0,1], [0.9,0.1,0.8]) = 0.02`;
  `bce_loss([1,0], [0.9,0.1]) = 0.105361`;
  `bce_loss([1,0], [0.7,0.4]) = 0.433750`.
- Stability: `bce_loss([1,0], [1,0]) = 1.000e-12` (finite);
  `softmax([1000, 1001, 1002]) = [0.09003057, 0.24472847, 0.66524096]`, sum `1.0`.

**Exercise 3 — Backpropagation and training**

- A 2–2–1 network has 9 parameters (`W1 (2,2)`, `b1 (1,2)`, `W2 (2,1)`, `b2 (1,1)`).
- Task 1: `A1 = [[0.7311, 0.5]]`; `A2 = [[0.5660]]`; BCE loss `0.569170`.
- Task 2: `dW2 = [−0.3173, −0.2170]`; `db2 = −0.4340`;
  `dW1 = [[−0.0427, 0.0217], [−0.0853, 0.0434]]`; `db1 = [−0.0427, 0.0217]`.
- Task 3: gradient check prints `PASS`; maximum relative error `1.459e-10`.
- Task 4: new loss `0.413131` (old `0.569170`); new `A2 = [[0.6616]]`.
- Task 5: XOR initial loss `0.7114`; final loss `0.003334`; accuracy `100.00%`;
  predictions `[0, 1, 1, 0]`; probabilities `[0.0030, 0.9975, 0.9966, 0.0045]`.

The solution notebooks contain the full printed output, including the per-parameter
gradient-check tables and the XOR loss curve.

## Setup

```bash
cd modules/week-04-neural-networks-from-scratch
python -m pip install -r requirements.txt
```

- **Exercise 1** needs only NumPy.
- **Exercise 2** needs NumPy and Matplotlib.
- **Exercise 3** needs NumPy and Matplotlib; no dataset, download, or GPU is required.

All exercises are self-contained: they do not import `week04_support.py`, so they work from
`exercises/` or any folder. The notebooks require the student's Jupyter environment to have
NumPy 1.26.4 and Matplotlib 3.10.9 (or a compatible version).

## Submission instructions

1. Work in your own copy of each student notebook; keep the original task text and add
   your code only where the `# TODO` comments indicate.
2. Complete every `# TODO` cell, run the notebook top to bottom, and make sure the outputs
   you want graded are saved in the `.ipynb` file.
3. Write your answers in the provided markdown cells (replace `*Your answer:* ...` and the
   placeholders). Use full sentences and name the units or shapes where relevant.
4. Submit the executed `.ipynb` file(s) as instructed by your instructor (for example named
   `exercise_1_neuron_forward_<yourname>.ipynb`). Do not submit the solution notebooks.
5. Individual work is expected; discussing concepts is fine, but the code and written
   answers must be your own. Disclose any AI-assistant or external-helper use in your
   submission as required by the course assessment policy.

## Self-check (key points)

**Exercise 1**

- [ ] `z = 2.1`; `sigmoid = 0.8909`; `tanh = 0.9705`; `relu = 2.1`.
- [ ] `Z` and `A` are `(5, 4)`; the first row of `Z` is `[0.6, −1.3, −0.4, 0.8]`;
      `vectorized matches loop` is `True`.
- [ ] `Z1`, `A1` are `(2, 4)`; `Z2`, `A2` are `(2, 2)`; `Z2` first row `[0.62, −0.36]`;
      `n_params = 26`.
- [ ] All three reflection answers are written.

**Exercise 2**

- [ ] Activation functions return the expected values and ranges.
- [ ] The four-panel figure is present and readable.
- [ ] MSE and BCE return the expected values on the worked examples.
- [ ] Stability checks pass without `inf` or `nan`.
- [ ] All three reflection answers are written.

**Exercise 3**

- [ ] Forward values match the worked example (`A2 ≈ 0.5660`, loss `0.5692`).
- [ ] Gradients match the expected values; shapes match parameters.
- [ ] Gradient check prints `PASS` with relative error well below `1e-6`.
- [ ] The gradient-descent step lowers the loss from `0.5692` to `0.4131`.
- [ ] XOR training reaches loss below `0.01` and `100%` accuracy; the loss curve falls.
- [ ] All three reflection answers are written.

## Troubleshooting

- **`TypeError` or `None` output in a printed value.** A `# TODO` cell is still incomplete;
  fill it and re-run from the top.
- **`ValueError: shapes ... not aligned`.** Check the multiplication order. With samples in
  rows, a batch `(m, n_in)` multiplies `W (n_in, n_out)` on the left: `X @ W`. A bias is
  `(1, n_out)` or `(n_out,)`, not `(m, n_out)`.
- **Loss is much larger than expected or gradient check fails.** Check that labels were
  reshaped to a column `(m, 1)` before the loss; otherwise NumPy broadcasts `(m,)` with
  `(m, 1)` into an `m × m` matrix.
- **`bce_loss` returns `inf` or `nan`.** Clip probabilities to `[eps, 1 − eps]` with
  `eps = 1e-12` before taking the log.
- **Plot does not appear.** Ensure the cell was run with the notebook kernel active and
  that `%matplotlib inline` is not disabled; the solution notebooks use the default inline
  backend.
- **Floating-point display.** Small values such as `-0.` or `0.9999999999999999` (softmax
  sum) are normal floating-point rounding; use `np.isclose` for comparisons.

## Related

- `lessons/session-1.md` — neurons, activations, forward propagation, shape tracking
- `lessons/session-2.md` — losses, gradients, backpropagation, gradient checking, training
- `demos/` — reference notebooks with full worked implementations
- `assignment/` — the 20-point applied task that builds on these exercises
