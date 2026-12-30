# Week 5 · Session 2 — Video recording script

## Data, training loops, and honest evaluation

| Field | Value |
|---|---|
| **Module** | Week 5 — Deep Learning with PyTorch (From Scratch to Edge AI) |
| **Session** | 2 of 2 — Data, training loops, and honest evaluation |
| **Target runtime** | 105 minutes (fits a 90–120 minute slot) |
| **Slide count** | 26 slides (1–26, deck order) |
| **Slide deck source** | `modules/week-05-deep-learning-with-pytorch/slides/session-2.md` (Marp Markdown; theme `slides/theme.css`) |
| **Exported deck** | `modules/week-05-deep-learning-with-pytorch/slides/export/session-2.html` · `slides/export/session-2.pptx` |
| **Recording assets** | Slides; `demos/week05_demo_2_mnist_training_loop.ipynb` (17 executed code cells); `demos/week05_support.py`; artifacts `demos/artifacts/{training_curves,confusion_matrix,sample_digits,single_prediction}.png`; MNIST via `W05_MNIST_ROOT` or sibling `week5/data` |
| **Presenter** | Lead instructor, on camera (picture-in-picture) with 1080p slide screen-capture |
| **Format** | Recorded lesson: presenter camera + slide narration + live coding of Demo 2 + pause-and-attempt student activity; 10-minute break at 0:45 |

**Takeaway sentence (read twice at the open and twice at the close):** “A PyTorch training run is five steps repeated honestly — zero gradients, forward, loss, backward, step — then evaluate on data the model never saw.”

**Production notes**

- Screen-capture at 1080p (1920 × 1080, 30 fps); slides full-frame, presenter in a corner picture-in-picture. When running Demo 2, switch to the notebook at readable zoom; training takes about 14 s on the reference GPU and 21 s on the reference CPU, so keep the live run short and use the saved outputs for the rest of the explanation.
- Define each acronym on first spoken use: GPU (graphics processing unit), CUDA (NVIDIA’s GPU computing platform), CPU (central processing unit), MNIST (the handwritten-digit dataset). Say “logits”, “per-class accuracy”, and “held-out test set” clearly.
- Do not read slide code line by line; run the matching Demo 2 cell, point at the printed output, then explain the rule. Demo 2 cell numbers below refer to the executed cell counts shown in Jupyter (`In [1]` … `In [17]`).
- Canonical numbers only: MNIST 60,000 train / 10,000 test; 938 train / 157 test batches; batch size 64; batch shapes `(64, 1, 28, 28)` and `(64,)` int64; `MNISTMLP` 109,386 parameters (`100,480 + 8,256 + 650`); epoch train losses `0.2692`, `0.1112`, `0.0802`; epoch train accuracies `92.06%`, `96.62%`, `97.56%`; test loss `0.0933`; test accuracy `97.07%` (`9,707 / 10,000`, 293 errors); per-class range `94.66%` (digit 8) to `99.12%` (digit 1); largest confusions `8 → 3` (20), `9 → 4` (20), `9 → 7` (15); checkpoint `441,005` bytes; single image index 0 true 7, predicted 7, confidence `99.99%`; CPU cross-check `97.08%` (`9,708 / 10,000`).
- `[PAUSE]` cues are real silent holds; keep the slide or timer card up and do not fill the silence.
- The scripted `[SAY]` narration is 3,623 words — roughly 26 minutes of continuous speech at 140 words per minute. The remaining time is for silent pauses, student work at Checkpoint 3, live Demo 2 cells, whiteboard arithmetic, and the 10-minute break. Do not pad the narration to fill each segment.

---

## Run of show

| Timestamp range | Slide number(s) | Segment title | Mode |
|---|---|---|---|
| 0:00–0:05 | 1–3 | Welcome, roadmap, and session objectives | presenter camera + slide narration |
| 0:05–0:13 | 4–5 | The pipeline; datasets and transforms | slide narration + Demo 2 |
| 0:13–0:22 | 6–7 | `DataLoader`, batching, and a batch in hand | slide narration + Demo 2 |
| 0:22–0:32 | 8–9 | Cross-entropy loss and optimizers | slide narration + whiteboard arithmetic |
| 0:32–0:45 | 10–12 | Training loop, evaluation loop, metrics, honest evaluation | slide narration + Demo 2 |
| 0:45–0:55 | — | Break | break |
| 0:55–1:10 | 13–17 | MNIST end to end: data, model, results, confusion matrix | slide narration + Demo 2 |
| 1:10–1:18 | 18–19 | Checkpoint 3 and answers | student activity + slide narration |
| 1:18–1:30 | 20–21 | Checkpoint save/load and single-image inference | slide narration + Demo 2 |
| 1:30–1:38 | 22–23 | Common misconceptions | slide narration + discussion |
| 1:38–1:41 | 24 | Bridge to Week 6 | slide narration + whiteboard arithmetic |
| 1:41–1:43 | 25 | Key takeaways | presenter camera + slide narration |
| 1:43–1:45 | 26 | Homework and Week 6 preview | presenter camera + slide narration |

**Timing notes.** Timestamps match the deck speaker notes and `instructor-guide.md`: welcome 0:00–0:05; pipeline and data 0:05–0:22; loss and optimizer 0:22–0:32; loops and metrics 0:32–0:45; break 0:45–0:55; MNIST demo 0:55–1:10; Checkpoint 3 1:10–1:18; checkpoints and inference 1:18–1:30; misconceptions 1:30–1:38; bridge 1:38–1:41; takeaways 1:41–1:43; homework 1:43–1:45. The spoken `[SAY]` lines total 3,623 words (about 26 minutes at 140 wpm); the remaining segment time is deliberately left for `[DO]` demo runs, silent `[PAUSE]` work, student answers, whiteboard arithmetic, and the break, not continuous talking.

---

## Detailed script

**[0:00–0:01:30] Slide 1 — Data, training loops, and honest evaluation**

[ON SCREEN] Title slide, session line, MNIST note, and the Week 5 takeaway box.

[SAY] Welcome back. Session 1 gave us tensors, autograd, and `nn.Module`. Today we connect those pieces to data and to a loop, giving you the complete PyTorch workflow that we reuse for the rest of the course. Here is our compass again. “A PyTorch training run is five steps repeated honestly — zero gradients, forward, loss, backward, step — then evaluate on data the model never saw.” Let me say that again. “A PyTorch training run is five steps repeated honestly — zero gradients, forward, loss, backward, step — then evaluate on data the model never saw.” The lab is Demo 2, which trains the 109,386-parameter `MNISTMLP` on MNIST in about fourteen seconds on the reference GPU or twenty-one seconds on the reference CPU. It takes MNIST from `W05_MNIST_ROOT`, a sibling `week5/data` folder, or a download into `demos/data`. No hardware board is needed.

[DO] Read the takeaway twice; cut to presenter camera.

[TRANSITION] Let’s see how today’s pieces complete Session 1.

**[0:01:30–0:03:00] Slide 2 — Where we are: from building blocks to a full run**

[ON SCREEN] Five-row table mapping Session 1 building blocks to Session 2 additions; Week 6 note.

[SAY] This table is the map of the session. For input data, Session 1 had nothing; today adds `Dataset`, `DataLoader`, and transforms. For the model, Session 1 gave you `nn.Module`, `nn.Linear`, and `nn.Flatten`; today we define the 109,386-parameter `MNISTMLP` with them. For learning, Session 1 gave you autograd and `zero_grad`; today adds `CrossEntropyLoss`, Adam, and the five-step loop. For checking, today adds `eval()`, `no_grad()`, accuracy, and the confusion matrix. For delivery, today adds `state_dict` checkpoints, loading, and single-image inference. Week 6 will change only the model and the input shape. The loaders, loss, optimizer, loops, and evaluation code stay exactly the same. That is why the loop is worth learning carefully now.

[DO] Point down the table; highlight “the loops stay the same”.

[TRANSITION] Here is what you will be able to do today.

**[0:03:00–0:05:00] Slide 3 — Session 2 at a glance**

[ON SCREEN] LO5–LO8 bullets and the 105-minute agenda with the break at 0:45.

[SAY] Four outcomes. You will load image data with `torchvision` datasets, transforms, and `DataLoader`; choose `CrossEntropyLoss` and Adam and implement the five-step loop in order; evaluate honestly with `eval()`, `no_grad()`, accuracy, a confusion matrix, and per-class accuracy; and save and load a checkpoint and classify one image. You will also be able to explain why flattening an image loses spatial information, which motivates Week 6. Here is the shape of the session. We spend seventeen minutes on data, ten on loss and optimizer, thirteen on loops and metrics, then a ten-minute break at 0:45. We return for fifteen minutes on the MNIST demo, eight minutes on Checkpoint 3, twelve on checkpoints and inference, eight on misconceptions, and seven on the bridge and wrap-up. Total: one hundred five minutes.

[DO] Walk the objectives, then the agenda; hold on “Break (10)”.

[TRANSITION] First, the whole pipeline in one picture.

**[0:05:00–0:08:30] Slide 4 — The complete training pipeline**

[ON SCREEN] Pipeline block diagram; four bullets.

[SAY] Trace the pipeline from left to right. A dataset plus a transform returns one sample. A `DataLoader` groups samples into batches. The model turns a batch into logits. The loss compares logits with labels. `backward()` fills gradients, and `optimizer.step()` updates the weights. After the epochs, a separate evaluation loop runs on the held-out test set and produces accuracy and a confusion matrix. Then we save the weights, load them into a fresh model, and classify one image. Each stage has one job, and checking them in order makes bugs easier to find. Data and model must agree on preprocessing, shapes, dtype, and device. Evaluation is a separate loop with `eval()` and `no_grad()` and no weight updates. And the test set is the final exam, not a tuning knob. Demo 2 follows this exact order and prints each stage.

[DO] Point along the pipeline; circle “evaluate on held-out test”.

[TRANSITION] We start at the left: the dataset and its transforms.

**[0:08:30–0:13:00] Slide 5 — Datasets and transforms**

[ON SCREEN] Transform code; dataset interface and MNIST counts; ToTensor and Normalize arithmetic.

[SAY] A PyTorch dataset implements two methods: `__len__`, which returns the number of samples, and `__getitem__`, which returns one `(image, label)` pair. `torchvision.datasets.MNIST` does both and handles the files. With `train=True` it returns 60,000 images; with `train=False`, 10,000 test images. Each is 28×28 grayscale with a digit label from zero to nine. The transform is a callable applied inside `__getitem__`. `ToTensor()` converts the PIL image to a float32 tensor, divides pixels by 255 so they lie in `[0, 1]`, and moves the channel first, giving shape `(1, 28, 28)`. `Normalize((0.1307,), (0.3081,))` subtracts the training mean and divides by the training standard deviation. Let’s do one pixel: take 128. Divide by 255: 0.5020. Subtract 0.1307: 0.3713. Divide by 0.3081: 1.2050. The full range becomes minus 0.4242 for a black pixel to 2.8215 for a white pixel, which Demo 2 confirms. Normalization keeps inputs centered and stable for gradient descent. The exact constants matter less than consistency: the same transform must run in training, evaluation, and deployment. If you train on normalized pixels and deploy raw ones, the model sees a shifted distribution.

[DO] Run Demo 2 cells 2–3; point at image shape `(1, 28, 28)`, label `5`, and the pixel range `[−0.4242, 2.8215]`.

[PAUSE 45 s] Students compute the normalized value of pixel 128 and predict the value of pixel 255.

[REVEAL] `128 → 1.2050`; `255 → 2.8215`; `0 → −0.4242`.

[TRANSITION] One transformed sample is not enough; the loader groups them into batches.

**[0:13:00–0:17:00] Slide 6 — DataLoader: batches and shuffling**

[ON SCREEN] Loader code with seeded generator; batch counts and shapes; shuffle rules.

[SAY] A `DataLoader` wraps the dataset and yields batches. It handles shuffling, stacking samples into tensors, and optional multiprocessing. Here batch size is 64. Sixty thousand divided by 64 is 937 and a half, so the loader yields 938 training batches; the last has 32 images. Ten thousand divided by 64 yields 157 test batches; the last has 16. Because we keep the default `drop_last=False`, no image is discarded, so the loop must use each batch’s actual size, not assume 64. One batch is a tensor of shape `(64, 1, 28, 28)` with dtype float32, and labels of shape `(64,)` with dtype `int64`. That integer dtype is required by `CrossEntropyLoss`. Shuffle the training data every epoch so class order does not repeat; never shuffle the test set. For reproducibility, pass a seeded generator. Creating a loader iterator draws randomness even when shuffling is off, so relying only on a global seed is fragile. Our helper gives both loaders their own generators seeded with 42.

[DO] Run Demo 2 cell 4; point at `Train batches: 938`, `Test batches: 157`, the last batch sizes `32` and `16`, and the batch shapes.

[PAUSE 45 s] Students compute the number of batches for a batch size of 128: 60,000 / 128 = 468.75, so 469 batches with the last holding 96.

[REVEAL] 469 training batches; last batch 96 images; test 79 batches, last 16.

[TRANSITION] Let’s look inside one batch.

**[0:17:00–0:22:00] Slide 7 — A batch in hand**

[ON SCREEN] Batch facts; first 10 labels; sample digits image.

[SAY] Before training, inspect one batch. The first test batch has 64 images of shape `(64, 1, 28, 28)` and 64 labels of dtype `int64`. The first ten labels are seven, two, one, zero, four, one, four, nine, five, nine. The image shows the first sixteen test digits: the labels match the pictures. These are unnormalized only for display; the tensor itself carries the normalized values. This check takes a minute and catches most dataset bugs: wrong shape, wrong dtype, labels not aligned with images, or a transform that silently failed. Notice also that the test labels are in a fixed order because the test loader is not shuffled. When you report an example or an error index, that order is reproducible.

[DO] Run Demo 2 cells 4–5; point at the first ten labels and the sixteen-digit grid.

[PAUSE 30 s] Students name the shape and dtype of images and labels for a batch of 64.

[REVEAL] Images `(64, 1, 28, 28)` float32; labels `(64,)` int64.

[TRANSITION] With batches in hand, we need a way to measure error.

**[0:22:00–0:27:00] Slide 8 — Cross-entropy loss**

[ON SCREEN] Loss bullets; softmax worked numbers; MSE note.

[SAY] `nn.CrossEntropyLoss()` takes two arguments: logits of shape `(N, C)` — raw scores, one row per sample — and labels of shape `(N,)` with dtype int64, values from zero to C minus one. For one sample, the loss is the negative log of the softmax probability assigned to the true class. Let’s work the example. Logits `[2.0, 1.0, 0.1]`. Exponentiate: 7.389, 2.718, 1.105; sum: 11.213. Divide: 0.6590, 0.2424, 0.0986. If the true class is zero, the loss is minus the natural log of 0.6590, which is 0.4170. If the true class is one, it is 1.4170. If it is two, 2.3170. PyTorch returns the same value. Because PyTorch fuses log-softmax and negative log-likelihood, the computation is stable. Do not apply softmax in your model’s `forward`; hand it raw logits. Applying softmax first would make the loss treat probabilities as logits, normalize again, and weaken gradients. For regression, use `nn.MSELoss`; the Session 1 example gave loss 4.0. Match the loss to the task.

[DO] Work the softmax values on the whiteboard; optionally call `nn.CrossEntropyLoss()` on `[[2.0, 1.0, 0.1]]` with target 0 and show 0.4170.

[PAUSE 45 s] Students compute the loss for true class 1 before it is revealed.

[REVEAL] `−ln(0.2424) = 1.4170`.

[TRANSITION] The loss tells us how wrong we are; the optimizer tells us how to change the weights.

**[0:27:00–0:32:00] Slide 9 — Optimizers**

[ON SCREEN] SGD and Adam bullets; optimizer code.

[SAY] An optimizer holds references to the model’s parameters and updates them using gradients. The simplest rule is SGD: new weight equals weight minus learning rate times gradient. In the Session 1 example, `w = 1.0` and `dL/dw = −8.0`; with learning rate 0.1, `w = 1.0 − 0.1 × (−8.0) = 1.8`. Adam, our default, keeps running averages of gradients and squared gradients per parameter, which adapts the step size and usually converges faster on small networks. We use `torch.optim.Adam(model.parameters(), lr=0.001)`. The optimizer must be created after the model so it can receive the parameters. It exposes two methods the loop uses: `zero_grad()`, which clears each parameter’s `.grad`, and `step()`, which applies the update. `optimizer.param_groups` stores the learning rate and parameter references; for our single model there is one group.

[DO] Run Demo 2 cell 7; point at `Adam | lr: 0.001` and `tensors tracked: 6`.

[PAUSE 30 s] Students compute the SGD update for `w = 2.0`, gradient `−4.0`, learning rate `0.05`.

[REVEAL] `2.0 − 0.05 × (−4.0) = 2.2`.

[TRANSITION] Now we put loss, optimizer, and data together in five lines.

**[0:32:00–0:36:30] Slide 10 — The five-step training loop**

[ON SCREEN] Five-step loop code; order notes; batch-size weighting.

[SAY] This is the heart of the session. For each batch: one, `optimizer.zero_grad()` clears gradients from the previous batch. Two, forward: `logits = model(images)`. Three, compute the loss. Four, `loss.backward()` backpropagates and fills `.grad`. Five, `optimizer.step()` updates the weights. The order matters. `zero_grad` must come before `backward`, because gradients accumulate. `backward` must come before `step`, because step reads the gradients. If you move `zero_grad` between backward and step, the gradients are erased before the update and the weights stop changing. And if you omit it entirely, every update uses a growing sum of stale gradients. The loop runs once per batch; an epoch is one full pass over the training set. To average the loss, weight each batch by its size, because the final batch has 32 images, not 64. The same weighting applies to training accuracy.

[DO] Run Demo 2 cell 8 (or show the printed epochs). Point at the five comment lines: zero_grad, forward, loss, backward, step.

[PAUSE 60 s] Students reorder a shuffled list of the five steps on paper; then compare with a neighbour.

[REVEAL] zero_grad → forward → loss → backward → step.

[TRANSITION] After training comes the separate evaluation loop.

**[0:36:30–0:41:00] Slide 11 — The evaluation loop**

[ON SCREEN] Evaluation loop code; three differences; both switches note.

[SAY] Evaluation is not just the training loop without `step()`. First, call `model.eval()`: layers such as dropout and batch normalization switch to inference behavior. Second, wrap the loop in `with torch.no_grad():` so PyTorch does not build a graph. That saves memory and time. Third, there are no weight updates, and the evaluation loader is not shuffled. We evaluate on the full held-out split, all 10,000 images; we do not drop the last partial batch. Accuracy is correct divided by total. In the reference run, 9,707 correct out of 10,000 gives 97.07%. Remember that `eval()` and `no_grad()` are different switches: `eval()` changes layer behavior, `no_grad()` disables graph recording. Use both. If you continue training afterwards, call `model.train()` to switch back.

[DO] Run Demo 2 cell 9; point at `Test loss: 0.0933` and `Test accuracy: 97.07% (9,707/10,000)`.

[PAUSE 45 s] Students explain why dropping `no_grad()` still produces correct numbers but wastes resources.

[REVEAL] Without `no_grad()`, the forward pass still runs but stores a graph for backpropagation, using more memory and time; the accuracy is unchanged.

[TRANSITION] Accuracy is one number. Let’s see what it hides.

**[0:41:00–0:45:00] Slide 12 — Metrics and honest evaluation**

[ON SCREEN] Confusion-matrix explanation, 3×3 example table, accuracy/per-class arithmetic, honesty rules.

[SAY] Overall accuracy collapses every error into one number. The confusion matrix keeps the detail: entry row i, column j counts samples whose true label is i and whose prediction is j. Rows are true classes, columns are predicted. The diagonal is correct predictions. Overall accuracy is the sum of the diagonal divided by all samples; per-class accuracy is the diagonal entry divided by the row total. Let’s read the three-class example. Diagonal: 8, 9, 7, total 24. Total samples: 30. Accuracy: 24 divided by 30, which is 0.80, or 80.00%. Per-class: class zero, 8 of 10, 80%; class one, 9 of 10, 90%; class two, 7 of 10, 70%. So the weakest class is class two, and the largest confusion is true class two predicted as class one, with two images. A model can have 80% accuracy while one class sits at 70%. Three honesty rules: never train on the test set; never tune on it either — use a validation split from training data for choices; and report the split, seed, preprocessing, and hyperparameters with every number. Break next.

[DO] Point at the matrix rows and columns; compute 24/30 and the per-class numbers.

[PAUSE 45 s] Students compute the weakest class and largest confusion from the matrix before the answer is spoken.

[REVEAL] Weakest class 2 (70%); largest confusion `2 → 1` (2 images).

[TRANSITION] Break time. When we return, we run the whole pipeline on MNIST.

---

[BREAK — 10 minutes]

[ON SCREEN — during the break] “Break — we return at 0:55” card, 10:00 countdown, two prompts: “1. Write the five steps of the training loop in order. 2. What is the difference between `eval()` and `no_grad()`?” Week 5 takeaway at the bottom; low music.

[DO] Stop lecture capture and keep the break card running; resume recording at 0:55.

[RE-ENTRY] “Welcome back. Let’s see the whole pipeline run on MNIST.”

[TRANSITION] Continue at Slide 13 at 0:55.

---

**[0:55:00–0:58:00] Slide 13 — MNIST: the dataset and preprocessing**

[ON SCREEN] MNIST data card; source-resolution order; test-once note.

[SAY] Re-orient after the break. MNIST has 60,000 training images and 10,000 held-out test images, each 28×28 grayscale. The transform is `ToTensor()` followed by `Normalize((0.1307,), (0.3081,))`. Batch size 64 gives 938 training batches and 157 test batches. Data resolution follows a fixed order: the `W05_MNIST_ROOT` environment variable if it points at a valid torchvision root, then a sibling `week5/data` folder in the repository, then a download into `demos/data`. No dataset is copied into the module. Pixel values after normalization lie between minus 0.4242 and 2.8215. Most importantly, the test split is loaded only for the final evaluation. No test image enters the training loader, and we do not look at test accuracy until training is finished.

[DO] Run Demo 2 cells 2–5 if not already shown, or point back to their outputs; show the data source label without any absolute path.

[PAUSE 30 s] Students state the three-step data resolution order and why the test split is excluded from training.

[REVEAL] `W05_MNIST_ROOT` → sibling `week5/data` → `demos/data` download; the test split stays held out.

[TRANSITION] Now the model that processes these batches.

**[0:58:00–1:01:00] Slide 14 — The `MNISTMLP` model**

[ON SCREEN] `MNISTMLP` class definition; 109,386 parameters and breakdown.

[SAY] Here is `MNISTMLP`. It flattens each image to 784 values, applies `Linear(784, 128)` with ReLU, then `Linear(128, 64)` with ReLU, then `Linear(64, 10)`. The output is a batch of ten logits, one score per digit. Let’s verify the parameter count: `fc1` has 784 times 128 plus 128, which is 100,480. `fc2` has 128 times 64 plus 64, which is 8,256. `fc3` has 64 times 10 plus 10, which is 650. Total: 109,386. There is no softmax in `forward`; the loss expects raw logits, and we apply softmax only at inference. The model is small: raw FP32 weights are 437,544 bytes. That will matter when we discuss edge deployment later in the course.

[DO] Run Demo 2 cell 6; point at the printed layers, the parameter breakdown, and the forward shape `(8, 10)`.

[PAUSE 45 s] Students compute `fc1` parameters and total parameters before the numbers are confirmed.

[REVEAL] `fc1` 100,480; total 109,386.

[TRANSITION] With data and model ready, here is the training recipe.

**[1:01:00–1:03:00] Slide 15 — Training setup**

[ON SCREEN] Settings table; fixed-recipe note; runtime note.

[SAY] The recipe is fixed before we look at the test set: `CrossEntropyLoss`, Adam with learning rate 0.001, batch size 64, three epochs, seed 42. Training uses all 60,000 images, shuffled; evaluation uses all 10,000 test images, once, after training. The device is CUDA when available and CPU otherwise. The reference run was executed on a CUDA GPU; a CPU run with the same seed gives 97.08% instead of 97.07%, a difference of 0.01 percentage points from floating-point ordering. Training takes roughly fourteen seconds on the reference GPU and twenty-one seconds on the reference CPU. Because we do not use the test set to pick epochs or learning rate, the test score remains an honest estimate of generalization. In the assignment, if you want to compare configurations, carve out a validation split from the training data.

[DO] Run Demo 2 cells 6–8 if needed; point at the settings table and the printed optimizer.

[PAUSE 30 s] Students predict whether training accuracy will be higher or lower than test accuracy, and why.

[REVEAL] Training accuracy is slightly higher (97.56% vs 97.07%); the test set is unseen.

[TRANSITION] Let’s look at what training produced.

**[1:03:00–1:07:00] Slide 16 — Verified results: training history**

[ON SCREEN] Training curves image; epoch numbers; test result.

[SAY] Here is the training history over three epochs. Training loss falls from 0.2692 to 0.1112 to 0.0802. Training accuracy rises from 92.06% to 96.62% to 97.56%. The steepest improvement is the first epoch; the curve flattens as the model gets closer to its capacity on this simple task. After epoch three, we run the evaluation loop once on the 10,000 test images. Test loss is 0.0933 and test accuracy is 97.07%, which is 9,707 correct out of 10,000. Training accuracy 97.56% is slightly higher than test 97.07%, a gap of 0.49 percentage points, which is normal. Test loss 0.0933 is also close to the final training loss 0.0802, so with three epochs we are not strongly overfitting. A CPU run with the same script reaches 97.08%, 9,708 out of 10,000.

[DO] Run Demo 2 cells 8–9 and 12 if live, or show the saved training curves. Point at each epoch value.

[PAUSE 45 s] Students write the test accuracy as correct count over total and compute the training–test gap.

[REVEAL] 9,707 / 10,000 = 97.07%; gap 97.56% − 97.07% = 0.49 percentage points.

[TRANSITION] Accuracy hides where the errors are. The confusion matrix shows them.

**[1:07:00–1:10:00] Slide 17 — Confusion matrix and error analysis**

[ON SCREEN] Accuracy and error summary; per-class range; largest confusions; confusion-matrix image.

[SAY] The model makes 293 errors on 10,000 test images. Per-class accuracy ranges from 94.66% for digit eight and 95.04% for digit nine up to 99.12% for digit one. The confusion matrix shows why: the largest off-diagonal cells are true eight predicted as three, twenty images; true nine predicted as four, twenty images; and true nine predicted as seven, fifteen images. Digit one is easiest, with 1,125 of 1,135 correct. Digits eight and nine are hardest because handwritten eights and nines can close their loops or tilt in ways that resemble threes, fours, or sevens. Overall accuracy 97.07% would not tell you which classes need work; the matrix turns one number into a diagnosis. The Demo 2 error gallery shows eight misclassified images with their true and predicted labels. This is also our bridge to Week 6: local spatial features help separate similar shapes.

[DO] Run Demo 2 cells 10–11; point at the diagonal, then at `8 → 3`, `9 → 4`, and `9 → 7`. Optionally show cell 13’s misclassified grid.

[PAUSE 45 s] Students find the weakest digit and the largest confusion in the matrix before the answer is confirmed.

[REVEAL] Weakest digit 8 (94.66%); largest confusions `8 → 3` (20) and `9 → 4` (20).

[TRANSITION] Let’s test loop order and confusion-matrix arithmetic.

**[1:10:00–1:14:00] Slide 18 — Checkpoint 3 — loop order and accuracy**

[ON SCREEN] Problem 1 (loop order) and problem 2 (3-class matrix).

[SAY] Two problems, paper only. Problem one: a classmate writes the inner loop as forward, loss, `optimizer.step()`, `loss.backward()`, `optimizer.zero_grad()`. List the mistakes, write the correct order, and say what happens if `zero_grad()` is between `backward()` and `step()`. Problem two: using the three-class matrix from slide twelve, compute overall accuracy and per-class accuracy, and name the weakest class and the largest confusion. You have about three minutes.

[PAUSE 3:00] Students work on paper; timer card “Checkpoint 3 — 3:00”; presenter silent.

[DO] Advance after the timer; reveal nothing here.

[TRANSITION] Let’s check the answers.

**[1:14:00–1:18:00] Slide 19 — Checkpoint 3 — answers**

[ON SCREEN] Worked answers for loop order and confusion matrix.

[SAY] Problem one. The correct order is `zero_grad`, forward, loss, `backward`, `step`. In the snippet, `step()` runs before `backward()`, so it has no current gradients and the weights do not update; `zero_grad()` at the end clears the gradients that backward produced, so later steps also see none. Clearing at the end is not itself the fault — the fatal fault is `step()` before `backward()`. If `zero_grad()` sits between `backward()` and `step()`, the freshly computed gradients are erased before the update; the weights do not change. Problem two. Correct predictions: 8 plus 9 plus 7 is 24; total 30; accuracy 24/30 = 80.00%. Per class: class zero 8/10 = 80%; class one 9/10 = 90%; class two 7/10 = 70%. The weakest class is class two; the largest confusion is true class two predicted as class one, with two images. Notice how per-class accuracy divides by the row total, not by the number of classes. That is the most common confusion-matrix mistake.

[REVEAL] Worked answers appear.

[DO] Write the five steps in order; mark the two broken dependencies; recompute 24/30 = 0.8.

[TRANSITION] Once the model is trained, we need to store it and use it again.

**[1:18:00–1:24:00] Slide 20 — Saving and loading checkpoints**

[ON SCREEN] Save/load code; file size 441,005 bytes vs 437,544 raw weights; weights_only; resume note.

[SAY] The recommended way to persist a model is to save its `state_dict`, an ordered dictionary of parameter tensors keyed by name, plus metadata. Save the dictionary, not the model object. The state dict does not carry the class definition or the `forward` code, so when you reload you must construct the same class first and call `load_state_dict`. `weights_only=True` restricts the loader to tensors and basic Python types, which prevents arbitrary code execution from untrusted files; our checkpoint contains only those types. `map_location="cpu"` remaps tensors when a checkpoint was saved on a GPU. The Demo 2 checkpoint stores the state dict, epoch, seed, history, test accuracy, and versions. It is 441,005 bytes, or 0.441 decimal megabytes. Raw FP32 weights are 437,544 bytes, so metadata and tensor layout add 3,461 bytes. We omit optimizer state because this checkpoint is for inference. To resume training exactly, also save `optimizer.state_dict()` and the epoch. After loading, Demo 2 compares logits from the original and reloaded models on a test batch: maximum absolute difference is 0.0, and predictions agree.

[DO] Run Demo 2 cells 14–15; point at checkpoint keys, `stored test accuracy 97.07%`, and `Max absolute logit difference: 0.0`.

[PAUSE 45 s] Students list the three things needed to resume training exactly: model weights, optimizer state, and epoch (plus mode/seed).

[REVEAL] `state_dict`, `optimizer.state_dict()`, epoch number; seed and preprocessing for reproducibility.

[TRANSITION] Finally, use the reloaded model on one image.

**[1:24:00–1:30:00] Slide 21 — Single-image inference**

[ON SCREEN] Inference code; result for test index 0; top-3; small prediction image.

[SAY] A single image from the dataset has shape `(1, 28, 28)` without a batch dimension. The model expects `(N, 1, 28, 28)`, so add a batch axis with `unsqueeze(0)`, move it to the device, call `model.eval()`, and wrap the forward pass in `torch.no_grad()`. That gives ten logits; apply `torch.softmax(logits, dim=1)` to get ten probabilities that sum to one; then take the maximum. For test index zero, the true digit is seven and the model predicts seven with 99.99% confidence. The top three are seven at 99.99%, three at 0.01%, and one at 0.00%. Reporting top-k is useful when a wrong answer has a close runner-up. The same preprocessing as training is essential: `ToTensor` and `Normalize` with the same constants. Common inference bugs: forgetting `unsqueeze(0)`, applying different normalization, forgetting `eval()` when the model has dropout, or moving the model but not the image. Remember that `predict_single` in the support module handles the mode switch and batch axis for you, but you should be able to write the steps yourself.

[DO] Run Demo 2 cell 16; point at shape `(1, 28, 28)`, predicted 7, confidence 99.99%, and the top-3 list. Show the saved single prediction image.

[PAUSE 45 s] Students write the two tensor operations that turn one `(1, 28, 28)` image into `(1, 10)` probabilities.

[REVEAL] `image.unsqueeze(0)` → `(1, 1, 28, 28)`; forward → logits `(1, 10)`; `torch.softmax(logits, dim=1)` → probabilities.

[TRANSITION] Let’s clear up the evaluation and checkpointing myths.

**[1:30:00–1:34:00] Slide 22 — Common misconceptions (1 of 2)**

[ON SCREEN] Three myth/reality rows: softmax before loss; tuning on test; zero_grad placement.

[SAY] Three myths. First, “`CrossEntropyLoss` expects probabilities, so put softmax at the end of `forward`.” No: it expects raw logits and applies log-softmax internally. Softmax first double-normalizes and weakens gradients. We saw the correct losses, 0.4170, 1.4170, and 2.3170, from raw logits. Second, “check test accuracy every epoch and keep the best epoch.” That tunes on the test set; the reported score becomes optimistic because the test set entered your decisions. Use a validation split from the training data for model selection, then evaluate the test set once. Third, “`zero_grad()` can go anywhere before `step()`, or is unnecessary.” PyTorch accumulates gradients; the optimizer never clears them automatically. `zero_grad()` must run before `backward()`. If it sits between `backward()` and `step()`, it erases the update and the weights stop changing.

[PAUSE 60 s] Cover the reality column; pairs restate one myth and its fix; then reveal.

[REVEAL] Reality column appears; point to the five-step order.

[DO] Point to “logits”, “validation split”, and “before `backward()`”.

[TRANSITION] Three more myths about modes, reproducibility, and checkpoints.

**[1:34:00–1:38:00] Slide 23 — Common misconceptions (2 of 2)**

[ON SCREEN] Three myth/reality rows: `eval()` vs `no_grad()`; seed vs loader; `torch.save(model)`.

[SAY] Fourth, “`model.eval()` is enough for evaluation; `no_grad()` is optional.” `eval()` only changes layer behavior; it does not stop graph construction. Without `no_grad()`, evaluation still returns correct predictions but builds a graph, using more memory and time. Use both. Fifth, “`torch.manual_seed(42)` guarantees the data order regardless of the loader.” `DataLoader` shuffling uses its own generator or the global one, and creating an iterator consumes randomness. For reproducible order, pass a seeded generator to the training loader, as our helper does for both loaders. Sixth, “`torch.save(model)` is the best checkpoint.” Pickling the whole object embeds a reference to the class and module path, can break when code moves, and is unsafe to load from untrusted sources. Save `state_dict` plus explicit metadata, reconstruct the class, and load with `weights_only=True`. Exercise 3 asks you to implement that exact pattern. Quick check: which of these mistakes would change your reported test accuracy, and which would only waste memory? Tuning on test changes the estimate; skipping `no_grad` wastes memory.

[PAUSE 60 s] Students classify each myth as “changes accuracy estimate” or “efficiency/code quality”; then reveal.

[REVEAL] Tuning on test and leakage change the estimate; `no_grad`, seeds, and pickle style affect reproducibility, safety, or efficiency.

[DO] Reveal the reality column; circle `weights_only=True`.

[TRANSITION] We have a complete classifier; why is it not the right model for images?

**[1:38:00–1:41:00] Slide 24 — Bridge to Week 6: why convolutions?**

[ON SCREEN] Flattening, parameter share 91.86%, 224×224 calculation, CNN properties.

[SAY] `MNISTMLP` flattens each 28×28 image into 784 numbers. That destroys spatial layout: neighboring pixels become unrelated vector positions, and shifting a digit by one pixel produces a completely different input. The first layer also dominates the parameter budget: `fc1` has 100,480 of 109,386 parameters — 100,352 weights plus 128 biases — which is 91.86%, because every pixel connects to every hidden unit. Scale to a modest color image: 224×224×3 flattens to 150,528 values. A single `Linear(150,528, 128)` layer has 150,528 times 128 plus 128, which is 19,267,712 parameters; in FP32 that is 77.07 decimal megabytes before any other layer. For images, dense connections are wasteful and blind to locality. Week 6 introduces convolutions: local receptive fields look at small patches, weight sharing reuses the same filter across the image, and spatial feature maps keep height and width. A small CIFAR-10 CNN in Week 6 has about 666,538 parameters. The training loop does not change; only the model and input shape change.

[DO] Write 100,480 / 109,386 = 0.9186 and 150,528 × 128 + 128 = 19,267,712 on the whiteboard.

[PAUSE 45 s] Students compute the parameter count for `Linear(150528, 128)` and its FP32 size in MB before revealing.

[REVEAL] `19,267,712` parameters; `19,267,712 × 4 = 77,070,848` bytes = 77.07 MB (decimal).

[TRANSITION] Let’s collect the rules to keep.

**[1:41:00–1:43:00] Slide 25 — Key takeaways**

[ON SCREEN] Six takeaway bullets and the Week 5 takeaway box.

[SAY] Six rules. Data: dataset plus transforms plus a seeded loader; 938 train and 157 test batches of 64; inspect one batch. Loss and optimizer: `CrossEntropyLoss` on logits; Adam at learning rate 0.001; `zero_grad` before `backward`, `backward` before `step`. Loop: zero gradients, forward, loss, backward, step, weighting each batch by its size. Evaluation: `eval()` and `no_grad()`, accuracy, confusion matrix, per-class accuracy; test set touched once. Persistence: save `state_dict` plus metadata, load with `weights_only=True`, inference matches training preprocessing. Reference: `MNISTMLP` 109,386 parameters, 97.07%, 9,707 of 10,000, 293 errors, checkpoint 441,005 bytes. Now the takeaway, twice. “A PyTorch training run is five steps repeated honestly — zero gradients, forward, loss, backward, step — then evaluate on data the model never saw.” Again: “A PyTorch training run is five steps repeated honestly — zero gradients, forward, loss, backward, step — then evaluate on data the model never saw.”

[DO] Walk the six bullets; read the takeaway twice; hold on presenter camera.

[TRANSITION] Here is what to do before Week 6.

**[1:43:00–1:45:00] Slide 26 — Homework & next session**

[ON SCREEN] Exercises 2–3, assignment 20 points, reading, Week 6 preview.

[SAY] Before Week 6: Exercise 2, about twenty to twenty-five minutes, builds `DigitNet` with 101,770 parameters and traces its shapes; Exercise 3, about thirty-five to forty-five minutes, completes the whole pipeline from loaders through checkpoint and single-image inference, with a reference result of 97.07%, 9,707 out of 10,000. The 20-point assignment asks you to build your own PyTorch image classifier on MNIST or Fashion-MNIST with a complete training loop, accuracy and a confusion matrix, checkpoint save/load, single-image inference, and a 400–600 word report including the required “Tools used” disclosure. Read the references for data loading, `CrossEntropyLoss`, `torch.optim`, and saving/loading. Next time, Week 6: images as arrays, convolution, stride and padding, pooling, and a CIFAR-10 CNN. End of Week 5 Session 2.

[DO] Show the exercise and assignment paths; end card: “Week 6 — Computer Vision and CNNs.”

[TRANSITION] End of Session 2. In Week 6, the loops you wrote today meet convolutional layers.
