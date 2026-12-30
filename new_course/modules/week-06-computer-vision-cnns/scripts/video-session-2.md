# Week 6 · Session 2 — Video recording script

## Train, evaluate, and inspect

| Field | Value |
|---|---|
| **Module** | Week 6 — Computer Vision & CNNs (From Scratch to Edge AI) |
| **Session** | 2 of 2 — Train, evaluate, and inspect |
| **Target runtime** | 105 minutes (fits a 90–120 minute slot) |
| **Slide count** | 25 slides (1–25, deck order) |
| **Slide deck source** | `modules/week-06-computer-vision-cnns/slides/session-2.md` (Marp Markdown; theme `slides/theme.css`) |
| **Exported deck** | `modules/week-06-computer-vision-cnns/slides/export/session-2.html` · `.pptx` |
| **Recording assets** | Slides; `slides/figures/class_examples.png`, `training_curves.png`, `confusion_matrix.png`, `misclassified_examples.png`, `filter_grid.png`, `demo_feature_maps.png`, `inference_sample_image.png`; Demo 2 (`demos/week06_demo_2_train_cifar10_cnn.ipynb`) |
| **Presenter** | Lead instructor, on camera (picture-in-picture) with 1080p slide screen-capture |
| **Format** | Recorded lab lesson: presenter camera + slide narration + live Demo 2 + student interpretation; 10-minute break at 0:47 |

**Takeaway sentence (read once at the open and once at the close):** “A CNN learns compact, reusable feature detectors and composes them layer by layer into a hierarchy that maps pixels to class scores.”

**Production notes**

- Screen-capture at 1080p (1920 × 1080, 30 fps); slide full-frame with the presenter in a corner picture-in-picture during narration, switching to the notebook for live cells.
- Cursor highlighting on; point at confusion-matrix cells, the per-class table, and the inference bars. Do not park the pointer over the feature-map plots while speaking.
- Caption-friendly delivery: short sentences, steady pace, numbers read in groups; explicit units (percentage points, bytes, MB, MiB); pause at full stops and never talk over timed pauses.
- Define each acronym on first spoken use: CNN (convolutional neural network), CIFAR-10, ReLU (rectified linear unit), F1 (harmonic mean of precision and recall), ONNX (Open Neural Network Exchange), INT8 (8-bit integer), NPU (neural processing unit), TOPS (trillion operations per second).
- Do not read slide text verbatim. Interpret the tables and plots; use the canonical numbers exactly as in `demos/artifacts/metrics.json`.
- Canonical numbers: 666,538 parameters; 45,000 / 5,000 / 10,000 split; 8 epochs, batch 64, Adam 1e-3, seed 42; training 21.5 s on the RTX 5070 Ti Laptop GPU; final validation accuracy 77.76%, validation loss 0.6348; test loss 0.6487; test accuracy 77.66% (7,766 / 10,000); top mistakes dog → cat 143, cat → bird 120, cat → dog 105, dog → bird 103, airplane → bird 102; worst recall cat 0.575, best recall ship 0.897; lowest precision bird 0.575, highest precision automobile 0.910; sample image airplane 89.85%, ship 5.64%, bird 2.11%; checkpoint 2,673,097 bytes (2.673 MB, 2.55 MiB). The source package's 2026-11-01 run reported 77.60%; this re-executed run is canonical. Timing is machine-dependent.
- `[PAUSE]` cues are real silent holds; keep the slide up and do not fill the silence. Timestamps are targets for a live-recorded session: the scripted spoken narration covers the core explanations, while live demo cells, timed pauses, student interpretation, the lab clinic, and the break occupy the rest of each segment; do not pad the narration to fill time.

---

## Run of show

| Timestamp range | Slide number(s) | Segment title | Mode |
|---|---|---|---|
| 0:00–0:06 | 1–3 | Welcome, roadmap, and objectives | presenter camera + slide narration |
| 0:06–0:16:30 | 4–6 | CIFAR-10, splits and transforms, DataLoaders and sanity check | slide narration + live Demo 2 |
| 0:16:30–0:30 | 7–9 | Model, loss and evaluation helper, training loop | slide narration + live Demo 2 |
| 0:30–0:47 | 10–13 | Learning curves, verified run, test evaluation, confusion matrix | slide narration + live Demo 2 |
| 0:47–0:57 | — | Break | break |
| 0:57–1:09:30 | 14–16 | Per-class metrics, confident errors, what mistakes teach | slide narration + student interpretation |
| 1:09:30–1:18 | 17–18 | Learned filters and feature maps | slide narration + live Demo 2 |
| 1:18–1:29:30 | 19–21 | Save, verify, infer, and preprocessing parity | slide narration + live Demo 2 |
| 1:29:30–1:45 | 22–25 | Lab checkpoints, troubleshooting, misconceptions, takeaways, assignment | lab clinic + slide narration |

**Timing notes.** Timestamps match the deck's speaker notes and the session plan: dataset and loaders 0:06–0:16:30; model and training loop 0:16:30–0:30; curves and test evaluation 0:30–0:47; break 0:47–0:57; per-class and error analysis 0:57–1:09:30; filters and feature maps 1:09:30–1:18; save, load, infer 1:18–1:29:30; lab clinic and wrap-up 1:29:30–1:45. The live notebook runs alongside the slides; training takes about 21.5 seconds on the reference GPU. The spoken `[SAY]` lines total about 3,218 words (including the break announcement) — roughly 23 minutes of continuous speech at 140 wpm — by design: the remaining segment time is for live notebook cells, `[DO]` actions, silent `[PAUSE]` time, student responses, the lab clinic, and the break, not continuous talk.

---

## Detailed script

**[0:00–0:01:30] Slide 1 — Train, evaluate, and inspect**

[ON SCREEN] Title slide, session line, Week 6 takeaway box.

[SAY] Welcome back. In Session 1 we built the 666,538-parameter CIFAR-10 convolutional neural network — CNN — on paper: images as tensors, convolution, pooling, and the full architecture. Today we make it real. We train it on CIFAR-10, evaluate it honestly on the held-out test set, inspect its mistakes and what it learned, and save a checkpoint that Week 8 will export and quantize. Here is our takeaway again. A CNN learns compact, reusable feature detectors and composes them layer by layer into a hierarchy that maps pixels to class scores. Everything today is one Demo notebook, run top to bottom; follow along or watch the projected outputs. By the end you will have measured evidence, not just an architecture.

[DO] Read the takeaway once; cut to presenter camera; introduce Demo 2 as the session thread.

[TRANSITION] Let's see where this lab sits in the course.

**[0:01:30–0:03:30] Slide 2 — Where we are: from architecture to evidence**

[ON SCREEN] Session 1 to Week 8 table; Session 2 row highlighted; checkpoint hand-off note.

[SAY] Place today in the course. Session 1 gave us the architecture: 666,538 parameters, three convolution blocks, and a small classifier. Session 2 produces evidence: a test accuracy, a confusion matrix, per-class metrics, error examples, feature maps, and a saved checkpoint. Week 7 explains why this model is a problem for an edge NPU — a neural processing unit rated at one TOPS, one trillion operations per second — with 256 mebibytes of shared memory. Week 8 takes the checkpoint we save today, exports it to ONNX, the Open Neural Network Exchange format, and quantizes it to INT8, eight-bit integers. So the checkpoint is a real hand-off, not a formality. We split CIFAR-10 into 45,000 training, 5,000 validation, and 10,000 test images. The test set is touched once, at the end.

[DO] Point to the Session 2 row and the Week 8 row; circle "checkpoint".

[TRANSITION] Here is what you will be able to do by the end of the session.

**[0:03:30–0:06] Slide 3 — Session 2 at a glance**

[ON SCREEN] LO5-LO8 bullets; agenda with break at 0:47; Demo 2 path.

[SAY] Four outcomes today. You will implement and train a CNN with a correct train, validation, and test loop; evaluate it with a confusion matrix and per-class metrics; visualise filters and feature maps and interpret them cautiously; and save, reload, and run inference with matched preprocessing. The agenda runs in one lab notebook. We spend six minutes on the roadmap, ten and a half on the dataset and loaders, thirteen and a half on the model and training loop, and seventeen on curves and test evaluation. We break at 0:47 for ten minutes. After the break: twelve and a half on per-class metrics and error analysis, eight and a half on filters and feature maps, eleven and a half on saving, loading, and inference, and fifteen and a half on the lab clinic and wrap-up. Run the notebook top to bottom with me.

[DO] Walk the objectives, then the agenda; hold on the break time.

[TRANSITION] First, the data we are training on.

**[0:06–0:09] Slide 4 — CIFAR-10: the dataset**

[ON SCREEN] Dataset facts; class examples grid.

[SAY] CIFAR-10 has sixty thousand colour images at 32 by 32 pixels, in ten balanced classes: airplane, automobile, bird, cat, deer, dog, frog, horse, ship, and truck. The official split is fifty thousand training and ten thousand test. We hold out five thousand of the training images as a validation set, leaving forty-five thousand for actual training. Look at the examples: at 32 by 32, a cat and a dog can be genuinely hard to tell apart, and some images are off-centre or blurry. That limits what any model can achieve on this benchmark. We are not trying to beat the state of the art today; we are building a model from scratch and learning to measure it honestly.

[DO] Point to a few class examples; ask students to identify the hardest classes at this resolution.

[TRANSITION] The split and the transforms are where most silent bugs start.

**[0:09–0:13] Slide 5 — Splits, transforms, and normalization**

[ON SCREEN] Three-split table; train transform code; normalization values; augmentation caveat.

[SAY] Here is the split and the transforms. Forty-five thousand training images use random crop with four-pixel padding and a random horizontal flip. Validation and test use only ToTensor and Normalize, so evaluation is deterministic. The subtle part: we create two views over the same fifty thousand training images, one augmented and one clean, then split the indices once. Splitting a single augmented dataset would apply random crops and flips to validation images as well. Normalization uses the CIFAR-10 training statistics, mean 0.4914, 0.4822, 0.4465 and standard deviation 0.2470, 0.2435, 0.2616. Augmentation is valid because a mirrored airplane is still an airplane; it would be wrong for digits or any task where left and right carry meaning.

[DO] Ask: "Why is a random horizontal flip safe for CIFAR-10 but not for MNIST digits?" Take one answer.

[TRANSITION] With the transforms defined, we build the loaders and check one batch.

**[0:13–0:16:30] Slide 6 — DataLoaders and a one-batch sanity check**

[ON SCREEN] Loader facts; sanity-batch output block.

[SAY] DataLoaders group examples into mini-batches. Training uses batch 64 and shuffle true, which gives 704 batches. Validation and test use batch 128 and shuffle false, giving 40 and 79 batches, so predictions are in a fixed order. We seed the loader generator and the workers, and pin memory on the GPU. Before training, check one validation batch. The shape is 128, 3, 32, 32: batch, channels, height, width. Labels are shape 128. Dtype is float32. The range is minus 1.99 to 2.13, which tells you Normalize ran; a range of zero to one would mean you forgot it. If the shape were 128, 32, 32, 3, you forgot channels-first. Stop and fix the pipeline before spending twenty seconds training on bad data.

[DO] Run the sanity-check cell; point to shape, dtype, and range.

[TRANSITION] Now the model itself.

**[0:16:30–0:21] Slide 7 — The CIFAR-10 CNN: 666,538 parameters**

[ON SCREEN] Block-by-block table with output shapes and parameter subtotals; total 666,538.

[SAY] This is the same model from Session 1, grouped into blocks. Block one, two convolutions from 3 to 32 and 32 to 32 with ReLU — rectified linear unit — plus pooling, has 10,144 parameters. Block two, two convolutions to 64 channels plus pooling, has 55,424. Block three, one convolution to 128 channels plus pooling, has 73,856. The head, two dense layers with dropout, has 527,114. Total: 666,538. The model returns ten raw logits per image. CrossEntropyLoss expects those logits, not softmax probabilities. Dropout at rate 0.4 is active only when the model is in train mode; during evaluation it is the identity, and it has no parameters. Before training we assert the parameter count so a silent architecture change cannot slip through.

[DO] Run the model-build cell; point to the printed parameter count and the assertion.

[TRANSITION] With the model defined, we need a loss, an optimizer, and an evaluation helper.

**[0:21–0:25] Slide 8 — Loss, optimizer, and the evaluation helper**

[ON SCREEN] Loss, optimizer, and evaluation-helper bullets; evaluate() code.

[SAY] The loss is CrossEntropyLoss, which combines log-softmax and negative log-likelihood; it expects the ten logits and integer labels from zero to nine. The optimizer is Adam with learning rate 0.001, a friendly default for a first CNN. Now the evaluation helper, which we write once and reuse for validation and test. It calls model.eval so dropout is off. It disables gradients with torch.no_grad to save memory and time. It multiplies each batch loss by the batch size before summing; otherwise the final partial batch would be weighted too heavily. It counts correct argmax predictions and divides by the total. Return the average loss and accuracy. We will call this after every epoch on validation, and once at the end on test.

[DO] Point to each line of evaluate(); ask why loss is multiplied by images.size(0).

[TRANSITION] Now the training loop.

**[0:25–0:30] Slide 9 — The training loop**

[ON SCREEN] Training-loop code; hyperparameter bullets; zero_grad and validation reminders.

[SAY] Here is the training loop. At the start of each epoch, model.train enables dropout. For each mini-batch: move images and labels to the device, call optimizer.zero_grad to clear the previous gradients, run the forward pass, compute the loss, call loss.backward to compute gradients, and optimizer.step to update weights. Accumulate training loss and accuracy, weighted by batch size. After the epoch, call evaluate on the validation loader and record the history. We train for eight epochs with batch 64 and Adam at 0.001. If you forget zero_grad, gradients accumulate across batches and training misbehaves. If you forget model.eval during validation, dropout stays on and your validation numbers are noisy. And remember: we monitor validation, never test.

[DO] Run the training cell; if it takes about twenty seconds, use the wait to ask what each line does.

[TRANSITION] While training runs, or right after it finishes, let's read the curves.

**[0:30–0:33:30] Slide 10 — Reading the learning curves**

[ON SCREEN] Four curve-reading bullets; loss and accuracy plots.

[SAY] These are the learning curves from the verified run. Training loss falls from 1.6775 to 0.7193, and training accuracy rises from 37.29 percent to 75.08 percent. Validation loss falls from 1.3666 to 0.6348, and validation accuracy rises from 50.32 percent to 77.76 percent. Notice epoch 7: validation loss ticks up to 0.7025 and accuracy dips to 75.88 percent, then epoch 8 recovers. Small non-monotonic moves are normal. What would overfitting look like? Training accuracy would keep rising while validation loss turned upward and the gap widened. Here the final gap is modest: 75.08 percent train versus 77.76 percent validation, because augmentation makes the training task harder. Use the validation curve for decisions; leave test alone.

[DO] Point at the loss curves and the epoch-7 dip; ask what overfitting would look like.

[TRANSITION] Let's put the exact numbers on one slide.

**[0:33:30–0:38] Slide 11 — The verified 8-epoch run**

[ON SCREEN] Eight-epoch table; provenance and timing note.

[SAY] Here is the run as a table. Early epochs move fast; later ones improve more slowly. The final epoch reaches validation loss 0.6348 and validation accuracy 77.76 percent. The note matters for reproducibility. We re-executed this notebook on the module's verified stack, Python 3.12, PyTorch 2.13, on an RTX 5070 Ti Laptop GPU. Eight epochs took 21.5 seconds. The original source package from November 1st reported 77.60 percent test accuracy; our re-executed run reports 77.66 percent, and that is the canonical number for this module. The small difference comes from the run; the code and seed are deterministic here. If you train on CPU it takes minutes, so for a live demo reduce epochs and say clearly that it is shorter than the reference.

[DO] Point to the final row and the provenance note; invite students to compare their own epoch logs.

[TRANSITION] Now, and only now, we touch the test set.

**[0:38–0:42] Slide 12 — Test-set evaluation: 77.66%**

[ON SCREEN] Test loss, accuracy, correct count; accuracy formula; val-vs-test comparison.

[SAY] Now, and only now, the official test set. Test loss is 0.6487. Test accuracy is 0.7766, or 77.66 percent: 7,766 correct out of 10,000 images. Accuracy is correct predictions divided by total predictions. Compare validation, 77.76 percent, with test, 77.66 percent: a gap of 0.10 percentage points. That small difference is reassuring; there is no sign that we overfit to the validation set or got lucky on it. The test set was never used for training, augmentation, or model selection. But accuracy is only one summary. A single number cannot tell you whether the model is failing on cats, confusing trucks with automobiles, or making rare but confident mistakes. For that we need a confusion matrix.

[DO] Run the test evaluation cell; read the three printed lines.

[TRANSITION] Here is the confusion matrix.

**[0:42–0:47] Slide 13 — Confusion matrix: reading the grid**

[ON SCREEN] Confusion matrix heatmap on the right; reading guide and top mistakes on the left.

[SAY] A confusion matrix counts true class against predicted class. Rows are true labels; columns are predicted labels. Each row sums to one thousand because CIFAR-10 has one thousand test images per class. The diagonal is correct predictions, summing to 7,766. Off the diagonal are specific mistakes. The largest are dog predicted as cat, 143 images; cat predicted as bird, 120; cat predicted as dog, 105; dog predicted as bird, 103; and airplane predicted as bird, 102. Notice that cats and dogs bleed into each other in both directions, and bird is a common confusion target. To read precision problems, look down a column: how many of the images predicted as cat were actually cats? To read recall problems, look across a row: how many true cats did we find? With balanced classes raw counts are easy to compare; for imbalanced data, row-normalise first.

[DO] Point to the dog-to-cat cell and the cat row; ask: "Which class has the most false positives?" 

[TRANSITION] We take a ten-minute break. When we return, we go deeper into per-class metrics and errors.

---

[BREAK — 10 minutes]

*Timestamps: 0:47–0:57. Resume recording at 0:57.*

[ON SCREEN] Break title card with resume time 0:57 and a reminder of the five lab checkpoints.

[SAY] We take a ten-minute break. When we return, we go deeper into per-class metrics, error analysis, and what the model learned inside.

[DO] Stop recording or hold on the break card; do not narrate over the break. Resume recording at 0:57.

---

**[0:57–1:01:00] Slide 14 — Per-class metrics: precision, recall, F1**

[ON SCREEN] Per-class precision, recall, F1 table; worst and best recall; lowest and highest precision.

[SAY] This table breaks accuracy into precision, recall, and F1 — the harmonic mean of precision and recall — for each class. Recall asks: of all images of this class, how many did the model find? Cat recall is 0.575: only 575 of 1,000 cats were found. Ship recall is 0.897. That is a gap of 32 percentage points hidden inside the single 77.66 percent figure. Precision asks: when the model predicts this class, how often is it right? Cat precision is 0.673. Bird has the lowest precision, 0.575, because many cats, dogs, and airplanes are predicted as bird. Automobile has the highest precision, 0.910. The macro average weights each class equally and is about 0.78 for all three metrics. If your application cares about cats, or about a class that is rare, the per-class numbers are the ones that matter.

[DO] Point to the cat row and ship row; ask students to compute cat recall from the confusion matrix row (575/1000).

[TRANSITION] Numbers tell us where the errors concentrate; pictures help us see why.

**[1:01:00–1:06:00] Slide 15 — Error analysis: confident mistakes**

[ON SCREEN] Confident-error facts; grid of eight misclassified images with true, predicted, confidence.

[SAY] Numbers tell us where errors concentrate; pictures help us form hypotheses. We collect every wrong test prediction and sort by the probability the model gave to the wrong class. These eight are the most confident mistakes. The five worst: bird predicted as frog with 100 percent confidence; truck predicted as bird, 99.8; automobile predicted as truck, 99.7; cat predicted as dog, 99.6; and cat predicted as ship, 99.6. Think about what high confidence plus wrong means. The model did not hesitate; it saw a pattern that strongly matched the wrong class. Look at each image for blur, occlusion, an odd pose, a misleading background, or a label that may simply be wrong. Also note the calibration warning: a softmax probability of 100 percent is not a guarantee of truth.

[DO] Point to the bird-to-frog image and the truck-to-bird image; ask students for one plausible cause each.

[TRANSITION] What do these mistakes teach us about the model and the data?

**[1:06:00–1:09:30] Slide 16 — What the mistakes teach us**

[ON SCREEN] Five bullets on failure modes and responses.

[SAY] What do the mistakes teach us? First, related classes blur together. Dog and cat, and cat and bird, dominate the confusions; at 32 by 32, texture and silhouette detail are limited. Second, some errors are ambiguity: a small blurry image can be genuinely uncertain, and CIFAR-10 contains some mislabelled or ambiguous images. Inspect before assuming a bug. Third, high-confidence errors are the most dangerous in deployment, because softmax confidence is not calibrated truth. What can we do? More or cleaner data, stronger augmentation, higher input resolution, a larger architecture, calibration, or an abstention rule that sends uncertain cases to a human. Whatever we try, measure on validation first and confirm once on test. Improving a model is a measured loop, not a one-line change.

[DO] Ask: "Which of these responses would you try first, and what would you measure?" 

[TRANSITION] We have inspected the outputs. Let's open the model and look at what it learned.

**[1:09:30–1:13:30] Slide 17 — Learned filters**

[ON SCREEN] Filter grid on the right; shape and interpretation bullets on the left.

[SAY] Let's open the model. The first convolution weight tensor has shape 32, 3, 3, 3: 32 filters, each with a 3 by 3 grid for red, green, and blue. For display we normalise each filter and enlarge the 3 by 3 patches with nearest-neighbour scaling. These values came from backpropagation, not from a human artist. You can see colour-opponent patches and simple edge-like patterns, which is what we expect from a first layer that sees pixels directly. But a 3 by 3 filter cannot represent a whole object; it can only respond to a local pattern. The hierarchy comes from stacking layers: later filters combine the responses of earlier ones. Treat this grid as diagnostic evidence of what the first layer learns, not as a complete explanation of the model.

[DO] Run the filter visualisation cell; point to a few filters with strong colour or edge structure.

[TRANSITION] If the first layer sees 3x3 patterns, what do the deeper layers see?

**[1:13:30–1:18:00] Slide 18 — Feature maps: early vs deep**

[ON SCREEN] Early and deep feature-map grid for the sample image; shapes and caution bullets.

[SAY] To see inside the network, we attach a forward hook, a temporary observer that captures a layer's output during one forward pass. We capture features index 3, the ReLU after block one: shape 1, 32, 32, 32. And features index 11, the ReLU after block three: shape 1, 128, 8, 8. Look at the top row: early maps keep fine spatial detail and respond to edges, colour boundaries, and textures. Look at the bottom row: deep maps are only 8 by 8, but there are 128 channels, and each cell covers a much larger region of the input, so the responses are combinations of features rather than single pixels. A bright map means this filter found its pattern here; it is not a class probability and not a localisation map. Visualisations are diagnostic evidence, not proof of why the model predicted something.

[DO] Run the hook cell and the feature-map plot; point to the channel counts and shapes.

[TRANSITION] We have trained and inspected the model. Now we save it properly.

**[1:18:00–1:22:00] Slide 19 — Save a reloadable, export-ready checkpoint**

[ON SCREEN] Checkpoint dictionary code; state_dict and file-size bullets; Week 8 hand-off.

[SAY] A PyTorch state_dict stores learned weights and biases, but not the architecture. So we save it with metadata: class names in order, the fixed input shape 1 by 3 by 32 by 32, normalization mean and standard deviation, parameter count, test accuracy, epochs, seed, and an export-ready flag. The saved file is 2,673,097 bytes, which is 2.673 megabytes or 2.55 mebibytes. Of that, 2,666,152 bytes are the raw FP32 weights; the rest is metadata. To reload, we need the CIFAR10CNN class definition to rebuild the architecture before loading the state dict. Load trusted files with torch.load and weights_only set to true. Week 8 will read this metadata to export the model to ONNX without guessing the input shape, class order, or normalization.

[DO] Run the save cell; point to the file size and checkpoint keys.

[TRANSITION] A checkpoint you cannot reload is not a model. Let's verify the round trip and run inference.

**[1:22:00–1:26:00] Slide 20 — Load, verify, and infer on a new image**

[ON SCREEN] Reload verification bullets; inference image and top-3 bar chart.

[SAY] We reload the checkpoint into a fresh CIFAR10CNN, load the state dict, and switch to eval mode. On the first validation batch, the maximum absolute difference between the original and reloaded logits is 0.0, and the predictions are identical. That is the round-trip check. Then inference on sample_image.jpg, a held-out airplane photograph upscaled from CIFAR-10. The model predicts airplane with 89.85 percent probability, then ship at 5.64 percent and bird at 2.11 percent. The model never trained on this image. Keep perspective: one correct, confident prediction is a sanity check, not evidence of general accuracy; the test-set number is the evidence. But it confirms that the whole path works: file, preprocessing, model, softmax, class names.

[DO] Run the load-and-verify cell, then the inference cell; read the top-3 probabilities.

[TRANSITION] The inference result depends on repeating the training preprocessing exactly.

**[1:26:00–1:29:30] Slide 21 — Inference pipeline and preprocessing parity**

[ON SCREEN] Eight-step inference pipeline; pitfall table; abstention note.

[SAY] Inference is a short pipeline, but every step must match training. Open the image as RGB. Resize to 32 by 32. ToTensor converts to channels-first float in zero to one. Normalize with the saved mean and standard deviation. Add the batch axis. Move to the device. Switch to eval mode and disable gradients. Apply softmax and take the top-k. The table lists the pitfalls. Wrong length or channel order gives a shape error or nonsense. Different mean and standard deviation gives a silent accuracy drop. Forgetting the batch axis gives an expected four-dimensional input error. Forgetting eval leaves dropout active. And treating confidence as truth ships overconfident errors. A practical guard is an abstention rule: if the top probability is below a threshold, ask a human. That trades coverage for reliability, and the threshold must be chosen on validation data, not test.

[DO] Ask: "Which of these pitfalls would you not notice from an error message?" Answer: normalization mismatch, forgotten eval, overconfident errors.

[TRANSITION] Let's put the lab together as checkpoints and troubleshooting.

**[1:29:30–1:33:30] Slide 22 — Lab checkpoints and troubleshooting**

[ON SCREEN] Five lab checkpoints; five-row troubleshooting table.

[SAY] Here are the five checkpoints for today's lab. One: run Demo 2 top to bottom and confirm 666,538 parameters and 77.66 percent test accuracy. Two: read the confusion matrix and name the largest mistake, dog predicted as cat, 143 images. Three: inspect the misclassified gallery and write two hypotheses for why those errors happen. Four: capture features index 3 and index 11 and confirm the shapes. Five: save, reload, verify identical predictions, and run inference on the sample image. Then the troubleshooting table. Accuracy stuck near ten percent means outputs and labels are misaligned or the weights are not updating: print the ten-logit tensor and check zero_grad and step. A four-dimensional input error means an image lost its batch or channel axis. If a dense layer rejects the flattened vector, multiply channels times height times width. Out of memory: halve the batch. Train loss falling while validation loss climbs means memorisation: strengthen augmentation or regularisation and stop earlier.

[DO] Walk the checkpoints; invite questions about errors students saw during the lab.

[TRANSITION] Before we close, let's clear up a few myths from today.

**[1:33:30–1:36:30] Slide 23 — Common misconceptions**

[ON SCREEN] Six myths vs realities table.

[SAY] Six myths to close. High training accuracy does not mean a good model; generalisation is measured on validation and test. A high-confidence prediction is not necessarily correct: our most confident error was bird predicted as frog at 100 percent. Test accuracy alone is not enough: cat recall is 0.575 versus ship at 0.897. Using the test set to pick the best epoch makes the test estimate optimistic; select on validation and touch test once. Feature maps do not explain a prediction; they show filter responses, not causes or calibrated class evidence. And you do not need a pretrained backbone: this model is trained from scratch and reaches 77.66 percent. Transfer learning is a useful next step, not a requirement.

[DO] Ask students to explain each myth in one sentence; reveal the reality after each attempt.

[REVEAL] each row after students respond.

[TRANSITION] Let's collect the session.

**[1:36:30–1:40:00] Slide 24 — Key takeaways**

[ON SCREEN] Six takeaway bullets; Week 6 takeaway box.

[SAY] Let's collect the session. Split honestly: 45,000 train, 5,000 validation, 10,000 test; augment only training; touch test once. Train with discipline: train mode, zero_grad, forward, loss, backward, step; evaluate with eval and no_grad. Evaluate beyond accuracy: confusion matrix, per-class precision, recall, and F1, and confident errors. Visualise cautiously: filters and feature maps are diagnostic evidence, not proof. Ship reproducibly: state dict plus metadata, verify the reload, and match preprocessing at inference. And the result: 666,538 parameters, 77.66 percent test accuracy, a 2.55 mebibyte checkpoint that is export-ready for Week 8. Here is our takeaway again. A CNN learns compact, reusable feature detectors and composes them layer by layer into a hierarchy that maps pixels to class scores.

[DO] Read the takeaway slowly with the class; hold on the final numbers.

[TRANSITION] Here is your homework, the assignment, and next week.

**[1:40:00–1:45:00] Slide 25 — Homework, assignment, and Week 7**

[ON SCREEN] Exercise 3, assignment summary, checkpoint reminder; Week 7 preview.

[SAY] Before Week 7, complete Exercise 3, about thirty-five minutes: evaluate the shipped checkpoint, build the confusion matrix, find the top confused pairs, compute per-class recall, capture feature maps, and run inference on the sample image. Then the assignment, worth twenty points: train, evaluate, and explain a from-scratch CNN on CIFAR-10, or an approved alternative dataset. You will submit a training and validation loop, test accuracy and confusion matrix, error analysis with misclassified examples, a feature-map visualisation, save and load plus single-image inference, and a 400 to 600 word report with a required Tools used disclosure. The rubric and self-check are in the assignment folder. Keep cifar10_cnn.pth and your metrics JSON; Week 8 exports that checkpoint. Next week we move to the edge: cloud versus edge AI, latency, bandwidth, privacy, and power, CPU versus GPU versus NPU, and the SG2002 with its one-TOPS INT8 NPU and 256 mebibytes of shared memory on the LicheeRV Nano.

[DO] Walk the deliverables and due date; point to the rubric; cut to end card.

[TRANSITION] End of Session 2.

