# Week 3 · Session 2 — Video recording script

## Measuring what a model learned

| Field | Value |
|---|---|
| **Module** | Week 3 — Classical Machine Learning (From Scratch to Edge AI) |
| **Session** | 2 of 2 — Measuring what a model learned |
| **Target runtime** | 105 minutes (fits a 90–120 minute slot) |
| **Slide count** | 25 slides (1–25, deck order) |
| **Slide deck source** | `modules/week-03-classical-machine-learning/slides/session-2.md` (Marp Markdown; theme `slides/theme.css`) |
| **Exported deck** | `modules/week-03-classical-machine-learning/slides/export/session-2.html` · `modules/week-03-classical-machine-learning/slides/export/session-2.pptx` |
| **Recording assets** | Slides above; split diagram `slides/assets/split-diagram.svg`; figures `demos/artifacts/confusion_matrix.png`, `tree_depth_curve.png`, `actual_vs_predicted.png`; canonical numbers `demos/artifacts/session2_results.json`; Demo 2 notebook `demos/week03_demo_2_evaluation_project.ipynb` |
| **Presenter** | Lead instructor, on camera (picture-in-picture) with 1080p slide screen-capture |
| **Format** | Recorded lesson: presenter camera + slide narration + live annotation + pause-and-attempt student activities + Demo 2 walkthrough; 10-minute break at 0:47 |

**Takeaway sentence (read twice at the open and twice at the close):** “Learn the pattern, not the training rows — and prove it on data the model has never seen.”

**Production notes**

- Screen-capture at 1080p (1920 × 1080, 30 fps); slide full-frame with the presenter in a corner picture-in-picture.
- Cursor highlighting on; point at the number or matrix cell being discussed; never park the pointer over an equation.
- Caption-friendly delivery: short sentences, steady pace, numbers read in groups (“ninety point zero zero percent”, “three point five zero four points”, “twenty-nine true negatives”), explicit units (“percentage points”, “exam points”, “squared points”).
- Define each term on first spoken use: confusion matrix, true positive, true negative, false positive, false negative, accuracy, precision, recall, specificity, F1, baseline, mean absolute error (MAE), mean squared error (MSE), root mean squared error (RMSE), coefficient of determination (R²), validation set, cross-validation, overfitting, underfitting.
- Do not read slide text verbatim. Explain the “why”; use the worked arithmetic and the demo outputs; paraphrase each table while pointing at its row.
- Read the Week 3 takeaway twice at the open and twice at the close, slowly.
- Canonical numbers only, exactly as in `demos/artifacts/session2_results.json`: validation 196/84, test 70; validation accuracies logistic 88.10%, KNN k=5 72.62%, k=7 71.43%, tree depth 3 73.81%, unlimited 70.24%; final test confusion matrix [[29, 2], [5, 34]]; accuracy 90.00%, precision 94.44%, recall 87.18%, specificity 93.55%, F1 90.67%; flipped positive Not pass precision 85.29%, recall 93.55%, F1 89.23%; regression MAE 3.504, MSE 18.605, RMSE 4.313, R² 0.874; 5-fold CV 83.21% ± 2.42 pp; baseline MAE 9.781. Do not invent extra decimals or timings.
- `[PAUSE]` cues are real silent holds; keep the slide or timer card up and do not fill the silence. Timestamps are targets for a live-recorded session: the scripted spoken narration (3,638 words) covers the core explanations, while timed pauses, live annotation, student activities, the Demo 2 walkthrough, and the break occupy the rest of each segment; do not pad the narration to fill time.

---

## Run of show

| Timestamp range | Slide number(s) | Segment title | Mode |
|---|---|---|---|
| 0:00–0:05 | 1–3 | Welcome, roadmap, and session goals | presenter camera + slide narration |
| 0:05–0:24 | 4–8 | Why evaluation is hard; confusion matrix; accuracy, precision, recall, F1; Checkpoint 1 | slide narration + student activity |
| 0:24–0:33 | 9–10 | Regression metrics and Checkpoint 2 | slide narration + student activity |
| 0:33–0:47 | 11–13 | Train/validation/test, validation comparison, overfitting | slide narration + student activity |
| 0:47–0:57 | — | Break | break |
| 0:57–1:10 | 14–16 | Regression overfitting, cross-validation, Checkpoint 3 | slide narration + student activity |
| 1:10–1:32 | 17–21 | Mini-project plan, Demo 2, final test, interpretation, regression | slide narration + demo walkthrough |
| 1:32–1:39 | 22–23 | Limitations, calibration, responsible use, misconceptions | slide narration |
| 1:39–1:45 | 24–25 | Wrap-up, homework, assignment briefing, next week | presenter camera + slide narration |

**Timing notes.** Timestamps match the deck’s notes and the session plan: welcome 0:00–0:05; classification metrics and Checkpoint 1 0:05–0:24; regression metrics and Checkpoint 2 0:24–0:33; splits, validation comparison, and overfitting 0:33–0:47; break 0:47–0:57; regression overfitting, cross-validation, and Checkpoint 3 0:57–1:10; mini-project and Demo 2 1:10–1:32; limitations, calibration, misconceptions, wrap-up, and assignment 1:32–1:45. Activity blocks combine independent calculation, pair discussion, and timed pauses. The spoken `[SAY]` lines total 3,638 words — roughly 26 minutes of continuous speech at 140 words per minute (24–28 minutes at 130–150 wpm) — by design: the remaining segment time is for `[DO]` actions, silent `[PAUSE]` time, student work, answer discussion, the Demo 2 walkthrough, and the break, not continuous talk.

---

## Detailed script

**[0:00–0:01] Slide 1 — Measuring what a model learned**

[ON SCREEN] Title slide, session line, takeaway box.

[SAY] Welcome back to Week 3. Session 1 built four models and ended with a warning: the test-set preview was not a fair model-selection table. Today we fix that. Here is our takeaway again. “Learn the pattern, not the training rows — and prove it on data the model has never seen.” Let me say that again. “Learn the pattern, not the training rows — and prove it on data the model has never seen.” Today is the proof: a confusion matrix, precision and recall, regression metrics, a validation split, an overfitting diagnosis, and an end-to-end mini-project. Everything runs on a laptop; no board is needed.

[DO] Read the takeaway twice; cut to presenter camera.

[TRANSITION] Let’s connect today to last session and to the assignment.

**[0:01–0:03] Slide 2 — Where we are: from predictions to evidence**

[ON SCREEN] Table: Session 1 artifact, Session 2 artifact, Week 4, assignment; note on memorisation.

[SAY] Session 1 gave us a clean split, four fitted models, and preview scores. Session 2 asks a harder question: how do we know a model is actually good? The artifact today is evidence: metrics, a validation comparison, and one honest test evaluation. Week 4 builds a neural network from scratch in NumPy. And the assignment asks you to apply this whole workflow to a new question in a reproducible notebook and a short report. Keep the note in mind: a model that scores well only on the rows it memorised has learned the training set, not the pattern.

[DO] Point to the Session 2 row; underline “honest test evaluation”.

[TRANSITION] Here is what you will be able to do today.

**[0:03–0:05] Slide 3 — Session 2 at a glance**

[ON SCREEN] LO4–LO8 bullets; agenda with break at 0:47.

[SAY] Five outcomes. You will compute and interpret accuracy, precision, recall, F1, and a confusion matrix. You will compute and interpret MAE, MSE, RMSE, and R-squared. You will diagnose overfitting and underfitting and use train, validation, and test splits correctly. You will build and evaluate an end-to-end mini-project. And you will report results responsibly, including limitations and ethical cautions. The agenda runs metrics until zero thirty-three, split and validation until zero forty-seven, a ten-minute break, overfitting and cross-validation until one ten, the mini-project and demo until one thirty-two, then limits, calibration, misconceptions, wrap-up, and the assignment briefing. Your exit ticket is: what would make you distrust a ninety percent test accuracy?

[DO] Walk the outcomes, then the agenda; hold on “Break (0:47–0:57)”.

[TRANSITION] Why is evaluation harder than it looks?

**[0:05–0:08] Slide 4 — Why evaluation is hard**

[ON SCREEN] Five bullets: training accuracy is not the goal; need unseen data; 70 test rows, 1.43 pp; accuracy hides error types; metric must match cost.

[SAY] Start with a question: if I tell you a model is ninety percent accurate, is it good? Not necessarily. A model can fit the training rows and still fail on new students. We need a stand-in for unseen data — the test set — and a separate validation set for choices. Our test set has seventy rows, so one student changes accuracy by one point four three percentage points; differences of a few points are noise. Accuracy also hides error types: two models can both be ninety percent accurate with very different mistakes. And we need metrics that match the cost of errors, plus a selection procedure that does not spend the test set. That is the plan for today.

[DO] Write “70 rows → 1.43 pp per student”; ask the opening question aloud.

[TRANSITION] The first tool is a table of counts, not a single number.

**[0:08–0:12] Slide 5 — The confusion matrix, with our final model**

[ON SCREEN] Confusion matrix image; rows actual, columns predicted; counts and totals.

[SAY] Look at this two-by-two table. Rows are actual outcomes; columns are predictions; the positive class is Pass. The top-left cell is twenty-nine true negatives: students who did not pass and were predicted not to pass. Top-right is two false positives: predicted pass, did not pass. Bottom-left is five false negatives: passed, predicted not pass. Bottom-right is thirty-four true positives: passed and predicted pass. The diagonal gives sixty-three correct predictions out of seventy. The off-diagonal cells are the two kinds of error. Ask yourself: for a student-support programme, which error is worse? A false negative misses a student who needs help; a false positive uses advisor time. The matrix makes both visible before we collapse them into one number.

[DO] Point to each cell; ask which error is costlier; note that flipping the positive class swaps the roles.

[TRANSITION] Now turn those counts into metrics.

**[0:12–0:16] Slide 6 — Accuracy, precision, recall (and specificity)**

[ON SCREEN] Table of formulas, calculations, values; plain-language definitions; baseline 55.71%.

[SAY] Four metrics from the same matrix. Accuracy is true positives plus true negatives over total: thirty-four plus twenty-nine is sixty-three; sixty-three over seventy is ninety percent. Precision is true positives over predicted positives: thirty-four over thirty-six is ninety-four point four four percent. In words: of the students we predicted would pass, ninety-four point four four percent actually passed. Recall is true positives over actual positives: thirty-four over thirty-nine is eighty-seven point one eight percent. Of the students who actually passed, we caught eighty-seven point one eight percent. Specificity is true negatives over actual negatives: twenty-nine over thirty-one is ninety-three point five five percent. The baseline, always predicting Pass, is thirty-nine over seventy, or fifty-five point seven one percent. Accuracy alone can hide a weak positive class; precision and recall separate the two error types.

[DO] Work each formula aloud; make students repeat the denominator; circle 90.00%, 94.44%, 87.18%.

[TRANSITION] How do we combine precision and recall, and which one should we trust?

**[0:16–0:20] Slide 7 — F1 and choosing a metric**

[ON SCREEN] F1 formula and value; harmonic mean; metric-choice examples; positive class flip values.

[SAY] F1 combines precision and recall: two times true positives over two times true positives plus false positives plus false negatives. That is sixty-eight over seventy-five, or ninety point six seven percent. F1 is the harmonic mean, so it is pulled down by the weaker of the two; a model with ninety-nine percent recall and ten percent precision does not get a fifty-five percent F1, it gets about eighteen. Choose the metric from the cost of errors. Spam filtering: false positives annoy users, so watch precision. Screening or at-risk support: missing a case is costly, so watch recall. For a balanced summary, use F1, and always show the confusion matrix. One more twist: the positive class matters. If we treat Not pass as positive, the same model gives precision eighty-five point two nine percent, recall ninety-three point five five percent, and F1 eighty-nine point two three percent. There is no best metric without a stated goal.

[DO] Write F1; read the three metric-choice rows; show the flipped-label values.

[TRANSITION] Let’s check the metric arithmetic with a fresh matrix.

**[0:20–0:24] Slide 8 — Check your understanding 1**

[ON SCREEN] Confusion matrix: TN 40, FP 5, FN 10, TP 45; two questions.

[SAY] Take two minutes. A screening model is evaluated on one hundred students with at risk as the positive class. The matrix is: true negatives forty, false positives five, false negatives ten, true positives forty-five. First, compute accuracy, precision, recall, and F1. Second, the advising team says missing an at-risk student is worse than a false alarm. Which metric should they prioritise, and what is its value? Write your numbers first, then check with a neighbour.

[PAUSE 2:00] Timer card: “Compute four metrics.”

[REVEAL] Accuracy is forty-five plus forty over one hundred: eighty-five percent. Precision is forty-five over fifty: ninety percent. Recall is forty-five over fifty-five: eighty-one point eight two percent. F1 is ninety over one hundred five: eighty-five point seven one percent. If missing at-risk students is the costly error, prioritise recall, which is eighty-one point eight two percent. Lowering the decision threshold would likely raise recall and lower precision; the trade-off is a policy choice.

[SAY] Good. Notice that accuracy, eighty-five percent, looks better than recall, eighty-one point eight two percent, even though recall is the metric tied to the stated cost. That is why we ask about the goal before choosing a metric.

[DO] Reveal each value; point to the recall row; discuss threshold briefly.

[TRANSITION] Classification metrics count classes; regression metrics measure distance.

**[0:24–0:29] Slide 9 — Regression metrics: how far off is the number?**

[ON SCREEN] Table: MAE 3.504, MSE 18.605, RMSE 4.313, R² 0.874 (SSE/SST); plain-language notes; baseline MAE 9.781.

[SAY] For the linear regression on the seventy test students, four metrics. Mean absolute error is the average absolute error: three point five zero four points. Mean squared error averages squared errors: eighteen point six zero five squared points. Root mean squared error takes the square root: four point three one three points, back in exam points. Mean absolute error and root mean squared error share the target’s units, but root mean squared error squares errors first, so a few large misses pull it up more; the gap between three point five zero four and four point three one three tells us some errors are larger than typical. R-squared is one minus the sum of squared errors over the total sum of squares: one minus one thousand three hundred two point three six six over ten thousand three hundred four point five five one, which is zero point eight seven three six, rounded to zero point eight seven four. In words, the model explains about eighty-seven point four percent of the variance in this test set relative to predicting the mean. A value near zero is no better than the mean; negative is worse. The mean baseline mean absolute error is nine point seven eight one points.

[DO] Write MAE, MSE, RMSE, R² formulas; show the SSE/SST arithmetic; compare 3.504 with 9.781.

[TRANSITION] Let’s compute these from scratch.

**[0:29–0:33] Slide 10 — Check your understanding 2**

[ON SCREEN] y_true and y_pred arrays; compute errors, MAE, MSE, RMSE, R²; interpret R².

[SAY] Take two minutes. Five students: actual scores are sixty-eight, seventy-two, seventy-six, eighty, eighty-four; predictions are seventy-two, seventy, seventy-five, seventy-seven, seventy-nine. Compute the errors, mean absolute error, mean squared error, root mean squared error, and R-squared. Then say what the R-squared means in words.

[PAUSE 2:00] Timer card: “Errors → MAE, MSE, RMSE, R².”

[REVEAL] Errors are negative four, two, one, three, five. Absolute errors sum to fifteen, so mean absolute error is three point zero zero zero. Squared errors sum to fifty-five, so mean squared error is eleven point zero zero zero and root mean squared error is the square root of eleven, about three point three one seven. The mean of the actual scores is seventy-six; total sum of squares is one hundred sixty; R-squared is one minus fifty-five over one hundred sixty, zero point six five six. In words, the predictions explain about sixty-five point six percent of the variance in these five scores, with a typical absolute error of three points.

[SAY] Remember that these five points are a toy sample; R-squared is not a universal grade. On a real test set, report the sample size and the baseline.

[DO] Reveal the calculations step by step; write R² = 0.656.

[TRANSITION] Metrics only matter if they are computed on the right rows.

**[0:33–0:37] Slide 11 — Train, validation, and test: three different jobs**

[ON SCREEN] Split diagram; four bullets: 196 train, 84 validation, 70 test rows reserved from fitting and previewed in Session 1; why not tune on test.

[SAY] Walk the diagram from the top. Three hundred fifty students split into two hundred eighty training rows and seventy test rows, stratified on Pass. Then the two hundred eighty training rows split again into one hundred ninety-six training rows and eighty-four validation rows. The training rows fit the imputers, encoders, scalers, and model parameters. The validation rows compare candidate models and choose hyperparameters. The test rows are reserved from all fitting; after choosing a model on validation, refit on all two hundred eighty training rows and report once on the seventy test rows. Here is the honest caveat: Session 1 already previewed scores on this same split, so it is not a pristine holdout. In a real project you would set aside fresh test data before a final estimate. Even so, no imputation, encoding, scaling, or selection used the test rows. Why not tune on test? Every peek turns the test set into training data. After the break, cross-validation reuses training rows across several validation folds.

[DO] Trace the diagram top to bottom; mark the test bar as reserved; underline the preview caveat.

[TRANSITION] Here is what validation says in our mini-project.

**[0:37–0:41] Slide 12 — Model comparison on the validation split**

[ON SCREEN] Table of five candidates with train and validation accuracy and gap; three bullets.

[SAY] Five candidates on the same split: fit on one hundred ninety-six training rows, score on eighty-four validation rows. Logistic regression has eighty-four point one eight percent training and eighty-eight point one zero percent validation accuracy. KNN with k equal to five: eighty-five point seven one train, seventy-two point six two validation. KNN with k equal to seven: eighty-five point seven one train, seventy-one point four three validation. The depth-three tree: eighty-five point two zero train, seventy-three point eight one validation. The unlimited tree: one hundred percent training, seventy point two four validation — a gap of twenty-nine point seven six percentage points. Logistic regression wins validation accuracy at eighty-eight point one zero percent, and it is simple and interpretable. Note the negative gap for logistic regression: validation happened to be easier than training; with eighty-four rows, a few points of variation is normal. We choose logistic regression and refit it on all two hundred eighty training rows next.

[DO] Point to the 88.10% row; circle the 100.00% vs 70.24% unlimited-tree gap; underline “choose on validation”.

[TRANSITION] That gap has a name.

**[0:41–0:47] Slide 13 — Overfitting vs underfitting**

[ON SCREEN] Tree depth curve image; underfitting, overfitting, validation ceiling bullets.

[SAY] The x-axis is tree depth; blue is training accuracy, orange is validation accuracy. At depth one, both are low and close: training seventy-three point four seven percent, validation seventy-one point four three percent. That is underfitting: the model is too simple to capture the pattern. As depth grows, training accuracy climbs to one hundred percent while validation stays roughly sixty-eight to seventy-four percent. At depth eight and beyond, training is one hundred percent and validation is seventy point two four percent, a gap of twenty-nine point seven six percentage points. That is overfitting: the tree memorised the training rows, including their noise. Ask: which depth would you choose from this chart? Depth three and depth five tie at seventy-three point eight one percent validation, but logistic regression still leads at eighty-eight point one zero percent. The gap is the warning sign; training accuracy alone would have told us the unlimited tree was perfect, which is exactly backwards.

[PAUSE 30 s] Timer card: “Which depth would you choose?”

[REVEAL] Depth three or five has the best tree validation accuracy, 73.81%, but logistic regression still wins at 88.10%. The unlimited tree overfits: 100.00% train vs 70.24% validation.

[DO] Trace both curves; mark the depth-1 underfit region and the 100% train plateau; announce the break.

---

**[0:47–0:57] Break — 10 minutes**

[BREAK — 10 minutes] Hold a break card or timer. Do not record narration. Resume at 0:57 with Slide 14.

---

**[0:57–1:02] Slide 14 — The same pattern in regression**

[ON SCREEN] Table: linear vs tree regressors with train R², validation MAE and R²; three bullets.

[SAY] The regression version of the same lesson. Linear regression has training R-squared zero point eight five three and validation R-squared zero point seven six five, with validation mean absolute error three point six four five points. A depth-two tree has training R-squared zero point four nine two and validation zero point three six one. A depth-three tree: zero point six four eight training, zero point five two five validation, mean absolute error five point two six seven. The unlimited tree reaches a perfect training R-squared of one point zero zero zero but only zero point four eight six on validation, with mean absolute error five point seven six one. A perfect training fit is not a good model; it is a warning. Linear regression generalises better on this validation split, and we selected it before touching the test set. The same bias-variance trade-off appears in classification and regression.

[DO] Point to 1.000 vs 0.486; compare linear 0.765; underline “perfect training fit is a warning”.

[TRANSITION] One validation split is still just one sample.

**[1:02–1:06] Slide 15 — Cross-validation: average over several validation folds**

[ON SCREEN] 5-fold explanation; fold accuracies and mean/SD; comparison with validation and test; when to use.

[SAY] One eighty-four-row validation split is noisy. Five-fold cross-validation splits the two hundred eighty training rows into five folds and uses each fold as validation once, fitting preprocessing inside every fold on that fold’s training rows only. For logistic regression, the five fold accuracies are eighty point three six, eighty-seven point five zero, eighty-three point nine three, eighty-two point one four, and eighty-two point one four percent. The mean is eighty-three point two one percent with a population standard deviation of two point four two percentage points. Compare that with the single validation split at eighty-eight point one zero percent and the final test at ninety point zero zero percent: the same model varies by several points across splits. That is normal with small samples. Use cross-validation for model selection when data is small, and keep the test set untouched for the final estimate.

[DO] List the five fold values; compute the mean aloud; emphasize preprocessing inside each fold.

[TRANSITION] Let’s diagnose three models from their numbers.

**[1:06–1:10] Slide 16 — Check your understanding 3**

[ON SCREEN] Table: Model A 99.00/68.00; B 72.00/70.00; C 84.00/83.00; three questions.

[SAY] Take ninety seconds. Three models on the same validation set. Model A: training ninety-nine percent, validation sixty-eight percent. Model B: training seventy-two percent, validation seventy percent. Model C: training eighty-four percent, validation eighty-three percent. Which model is overfitting, and what is the evidence? Which is underfitting, and what is the evidence? Which would you choose, and why?

[PAUSE 90 s] Timer card: “Overfit, underfit, or choose?”

[REVEAL] Model A is overfitting: a thirty-one percentage-point gap between training and validation. Model B is underfitting: both scores are low and close, so the model is too simple or underpowered. Model C is the choice: the highest validation accuracy, eighty-three percent, with a gap of only one percentage point. Training accuracy is for diagnosis; validation accuracy is for the decision.

[SAY] If your answer named C and justified it with the validation score and small gap, you have the habit we want for the assignment.

[DO] Reveal each answer; point to the gaps; underline “validation decides”.

[TRANSITION] Now we put the whole workflow together.

**[1:10–1:14] Slide 17 — Mini-project: can we predict passing?**

[ON SCREEN] Question in words; seven-step honest workflow.

[SAY] Here is the mini-project question in words: using engagement and prior-performance features, can we predict whether a student will score at least seventy? The workflow has seven steps. One: split three hundred fifty rows into two hundred eighty train and seventy test, stratified on Pass; reserve the test set from all fitting, noting Session 1 previewed it. Two: split the two hundred eighty training rows into one hundred ninety-six train and eighty-four validation. Three: fit the imputer, one-hot encoder, and scaler on the one hundred ninety-six training rows only. Four: compare candidate classifiers on the eighty-four validation rows; choose logistic regression. Five: refit preprocessing and model on all two hundred eighty training rows. Six: report once on the seventy test rows after validation with accuracy, precision, recall, specificity, F1, and the confusion matrix. Seven: fit linear regression separately for the numeric score and report MAE, MSE, RMSE, and R-squared. These are exactly the steps the assignment expects.

[DO] Walk the seven steps; circle “validation chooses” and “test reported once, with caveat”.

[TRANSITION] Let’s run the notebook that implements this plan.

**[1:14–1:19] Slide 18 — Demo 2: validation comparison**

[ON SCREEN] Demo 2 table of five candidates; selected logistic regression 88.10%; test rows reserved from fitting and previewed in Session 1; final estimate with caveat.

[SAY] Open `demos/week03_demo_2_evaluation_project.ipynb`. The first cells load the data, split two hundred eighty and seventy, and reserve the test set from fitting. Then they split the training rows into one hundred ninety-six and eighty-four, fit preprocessing on the one hundred ninety-six rows, and compare five candidates on the eighty-four validation rows. The table reproduces what we saw: logistic regression eighty-four point one eight train and eighty-eight point one zero validation; KNN with k equal to five is seventy-two point six two validation; k equal to seven seventy-one point four three; tree depth three seventy-three point eight one; unlimited tree one hundred train and seventy point two four validation. The notebook selects logistic regression and records the comparison in `session2_results.json`. Before we reveal the test score, write down your guess for the final test accuracy.

[PAUSE 30 s] Timer card: “Predict the final test accuracy.”

[REVEAL] We will see 90.00% next — higher than the validation split and the 5-fold CV mean, which is why we treat it as one estimate.

[SAY] The point of the notebook is the procedure: the test rows were never used for imputation, encoding, scaling, or selection.

[DO] Run the validation cells live; point to the test-reserved print; record a few student guesses.

[TRANSITION] Report the final test estimate after validation.

**[1:19–1:24] Slide 19 — Final test evaluation: report once after validation**

[ON SCREEN] Table of metrics and calculations; confusion matrix counts; flipped positive class; caution on 70 rows and CV mean.

[SAY] Refit on all two hundred eighty training rows, then evaluate on the seventy test rows. Accuracy is thirty-four plus twenty-nine over seventy: sixty-three over seventy, ninety point zero zero percent. Precision is thirty-four over thirty-six, ninety-four point four four percent. Recall is thirty-four over thirty-nine, eighty-seven point one eight percent. Specificity is twenty-nine over thirty-one, ninety-three point five five percent. F1 is sixty-eight over seventy-five, ninety point six seven percent. The training accuracy on all two hundred eighty rows is eighty-three point five seven percent. The confusion matrix is twenty-nine true negatives, two false positives, five false negatives, thirty-four true positives. If Not pass is the positive class, precision is eighty-five point two nine, recall ninety-three point five five, and F1 eighty-nine point two three. One caution: ninety percent test accuracy is above the five-fold CV mean of eighty-three point two one percent, and one test student is one point four three percentage points. Because Session 1 previewed this same split, treat it as a teaching estimate, not a pristine holdout; a real project would replace it with fresh test data. Treat it as one estimate, not a guarantee.

[DO] Reveal the table row by row; write the confusion matrix; underline the CV comparison.

[TRANSITION] What did the model actually learn?

**[1:24–1:28] Slide 20 — Reading the model: associations, not causes**

[ON SCREEN] Coefficients and odds ratios table; tree importances; sleep note; causality caution.

[SAY] Here are the logistic regression coefficients on the standardised features. Study_Hours: two point one three five, odds ratio eight point four five seven. Previous_Exam_Scores: one point seven one zero, odds ratio five point five two eight. Attendance: one point four zero three, odds ratio four point zero six six. Assignment_Completion: zero point nine three zero, odds ratio two point five three five. The two sleep indicators are near zero: zero point zero two one and zero point zero six nine. Because the features are standardised, a one-standard-deviation increase in study hours multiplies the fitted odds of passing by about eight point five, holding the other features fixed. For provenance: the Session 2 depth-three tree, fitted on the one hundred ninety-six training rows, has importances Study zero point three nine four, Assignment zero point two two six, Attendance zero point two zero four, Previous zero point one six one, Sleep_Short zero point zero one five one, and Sleep_Typical zero point zero zero zero zero. The Session 1 tree on all two hundred eighty rows put Study zero point four zero nine, Attendance zero point three zero three, and Previous zero point two eight nine first. The order shifts with the training rows, so treat importances as unstable in small samples. Sleep barely matters here; its raw correlation with the score is zero point zero two six. Two cautions: these are associations in three hundred fifty rows, not causal effects, and coefficients depend on the other features in the model.

[DO] Read coefficients and odds ratios; point to near-zero sleep rows; underline “association is not causation”.

[TRANSITION] The regression model tells a similar story in points.

**[1:28–1:32] Slide 21 — Regression side: predicted scores**

[ON SCREEN] Actual vs predicted scatter image; metrics MAE 3.504, MSE 18.605, RMSE 4.313, R² 0.874; baseline 9.781.

[SAY] Each dot on the scatter is a test student; the diagonal is perfect prediction. Most points cluster near the line, with some visibly above or below. The linear regression on the test set has mean absolute error three point five zero four points, mean squared error eighteen point six zero five squared points, root mean squared error four point three one three points, and R-squared zero point eight seven four. Training R-squared is zero point eight three three. The mean baseline mean absolute error is nine point seven eight one points, so the model roughly halves the typical error. But R-squared zero point eight seven four does not mean every prediction is within three point five points; individual students can be off by eight to eleven points; the largest test error is eleven point three three points. A single equation does not capture every factor, and the model was selected on validation, then reported once on test with the preview caveat.

[DO] Point to the diagonal and outliers; read the four metrics; compare with baseline 9.781.

[TRANSITION] With good numbers come real responsibilities.

**[1:32–1:36] Slide 22 — Limitations and responsible use**

[ON SCREEN] Five bullets: small dataset and one previewed split; association and omitted context; calibration; fairness check; human-review statement.

[SAY] Slow down here. This is a teaching example on three hundred fifty rows, with seventy test rows; results carry several percentage points of uncertainty. It is one split, and Session 1 previewed it; the cross-validation mean was eighty-three point two one percent with a standard deviation of two point four two points. The coefficients are associations, not causal effects. Many important factors are absent: teaching quality, motivation, health, assessment difficulty. Now calibration: a model is calibrated when its predicted probabilities match observed rates — among students assigned roughly zero point eight probability of passing, about eighty percent should actually pass. Demo 2 checks this in probability bins: the zero point eight to one point zero bin has mean predicted probability zero point nine four two and an observed pass rate of ninety-six point one five percent on twenty-six students, reasonably close, but small bins are noisy. Calibration is separate from accuracy and from where you set the threshold. Next, the fairness check: compare recall, precision, or missingness across relevant subgroups. This dataset has no demographic fields, so we can only check proxy groups such as Sleep_Pattern, and those groups are small; a real deployment needs prespecified subgroup checks, privacy protection, and justified features. Finally, the human-review statement: a flag prompts a conversation and advisor judgement, never an automated penalty or a high-stakes decision. The case study explores these issues.

[DO] Walk the bullets; define calibration on the slide; ask students to name one subgroup they would check and why.

[TRANSITION] Let’s name the misconceptions we want to avoid.

**[1:36–1:39] Slide 23 — Common misconceptions**

[ON SCREEN] Six-row misconception/correction table.

[SAY] Six misconceptions. One: “ninety percent accuracy means it is good.” Check the baseline, class balance, and confusion matrix; ninety percent can hide poor recall. Two: “tune the model on the test set until it looks best.” Test is for the final estimate; tune on validation or cross-validation. Three: “the test score is the deployment score.” A small test split is noisy, and deployment data may shift. Four: “R-squared one point zero on training means a great model.” It can mean perfect memorisation; the unlimited tree had one point zero training and zero point four eight six validation. Five: “a more complex model is always better.” Linear models often beat deep trees on small tabular data. Six: “adding more features always helps.” Irrelevant or leaky features can hurt generalisation or break the evaluation.

[DO] Go down the table; connect each row to a slide or demo result.

[TRANSITION] Let’s bring the session together.

**[1:39–1:42] Slide 24 — Wrap-up and homework**

[ON SCREEN] Takeaway; four summary bullets; homework list; exit ticket.

[SAY] Read the takeaway again. “Learn the pattern, not the training rows — and prove it on data the model has never seen.” Classification uses a confusion matrix and accuracy, precision, recall, specificity, F1; choose metrics from error costs. Regression uses MAE, MSE, RMSE, R-squared; report units and compare with the mean baseline. Choose models on validation or cross-validation; report one final test estimate, noting the Session 1 preview caveat; compare training and validation to spot overfitting. Report limitations, a fairness check, a human-review statement, and avoid causal claims. Before next session: read `lessons/session-2.md`, run Demo 2, complete Exercise 3, and start the assignment. Your exit ticket: what would make you distrust a ninety percent test accuracy? Valid answers include a small test set, an imbalanced target, tuning on test, leakage, a lucky split, or a metric that ignores the costly error.

[DO] Read the takeaway; collect exit tickets; point to Exercise 3.

[TRANSITION] Let’s brief the assignment and preview Week 4.

**[1:42–1:45] Slide 25 — Assignment briefing and next week**

[ON SCREEN] Assignment bullet list; 20 points; rubric areas; Tools used; next week preview.

[SAY] The assignment is an applied machine-learning report worth twenty points, with the rubric in `assignment/rubric.md`. Use the provided student-performance dataset or an approved alternative. Clean and encode without leakage; split train, validation, and test; train at least two classifiers and a regression model. Report metrics and a labelled confusion matrix; discuss overfitting and underfitting with evidence. Include an explicit fairness check — subgroup errors or missingness — and a human-review statement about how a flag may be used. Submit a reproducible notebook and a four-hundred-to-six-hundred-word report with a “Tools used” disclosure. Run the self-check before submitting; this is individual work. Next week, Week 4, we open the neural-network box: neurons, weights, activations, forward propagation, and a neural network from scratch in NumPy. The same ideas — features, labels, fitting, overfitting, honest evaluation — carry straight into deep learning. Thank you — see you in Week 4.

[DO] Hold on the assignment slide; cut to presenter camera; repeat the takeaway once more.

[TRANSITION] End of Session 2.
