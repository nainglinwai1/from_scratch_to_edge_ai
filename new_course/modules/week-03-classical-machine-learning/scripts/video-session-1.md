# Week 3 · Session 1 — Video recording script

## From data to a first model

| Field | Value |
|---|---|
| **Module** | Week 3 — Classical Machine Learning (From Scratch to Edge AI) |
| **Session** | 1 of 2 — From data to a first model |
| **Target runtime** | 105 minutes (fits a 90–120 minute slot) |
| **Slide count** | 27 slides (1–27, deck order) |
| **Slide deck source** | `modules/week-03-classical-machine-learning/slides/session-1.md` (Marp Markdown; theme `slides/theme.css`) |
| **Exported deck** | `modules/week-03-classical-machine-learning/slides/export/session-1.html` · `modules/week-03-classical-machine-learning/slides/export/session-1.pptx` |
| **Recording assets** | Slides above; workflow diagram `slides/assets/ml-workflow.svg`; canonical numbers `demos/artifacts/session1_results.json`; no live demo notebook required in Session 1 (Demo 1 is walked through on slide 23) |
| **Presenter** | Lead instructor, on camera (picture-in-picture) with 1080p slide screen-capture |
| **Format** | Recorded lesson: presenter camera + slide narration + live annotation + pause-and-attempt student activities; no board; 10-minute break at 0:47 |

**Takeaway sentence (read twice at the open and twice at the close):** “Learn the pattern, not the training rows — and prove it on data the model has never seen.”

**Production notes**

- Screen-capture at 1080p (1920 × 1080, 30 fps); slide full-frame with the presenter in a corner picture-in-picture.
- Cursor highlighting on; point at the formula or number being discussed; never park the pointer over an equation.
- Caption-friendly delivery: short sentences, steady pace, numbers read in groups (“two hundred eighty training rows”, “ninety percent”, “three point five zero four points”), explicit units (“percentage points”, “exam points”, “standard deviations”).
- Define each term on first spoken use: machine learning, supervised learning, unsupervised learning, reinforcement learning, classification, regression, feature, label, imputation, median, one-hot encoding, data leakage, stratified split, standardisation, standard deviation, logistic regression, odds ratio, K-nearest neighbours (KNN), decision tree, linear regression, ordinary least squares.
- Do not read slide text verbatim. Explain the “why”; use the lesson’s analogies and worked arithmetic; paraphrase each table while pointing at its row.
- Read the Week 3 takeaway twice at the open and twice at the close, slowly.
- Canonical numbers only, exactly as in `demos/artifacts/session1_results.json`: 350 rows; 10 missing cells; 196 pass / 154 not pass; 280/70 split; 157 and 39 pass; training medians 5.6, 75.2, 67.5, 51.75; preview accuracies logistic 83.57%/90.00%, KNN 86.43%/85.71%, tree 82.86%/91.43%; linear test R² 0.874, MAE 3.504, RMSE 4.313; new student 91.98 and P(Pass) 0.9994. Do not invent ranges or precision beyond two decimals for accuracies and three for regression metrics.
- `[PAUSE]` cues are real silent holds; keep the slide or timer card up and do not fill the silence. Timestamps are targets for a live-recorded session: the scripted spoken narration (3,628 words) covers the core explanations, while timed pauses, live annotation, student activities, the guided-demo walkthrough, and the break occupy the rest of each segment; do not pad the narration to fill time.

---

## Run of show

| Timestamp range | Slide number(s) | Segment title | Mode |
|---|---|---|---|
| 0:00–0:05 | 1–3 | Welcome, roadmap, and session goals | presenter camera + slide narration |
| 0:05–0:18 | 4–8 | What ML is; supervised vs unsupervised; classification vs regression; features and labels; Checkpoint 1 | slide narration + student activity |
| 0:18–0:36 | 9–14 | Data preparation: split first, then missing values, encoding, scaling; Checkpoint 2 | slide narration + student activity |
| 0:36–0:47 | 15–17 | scikit-learn workflow and logistic regression | slide narration + code walkthrough |
| 0:47–0:57 | — | Break | break |
| 0:57–1:09 | 18–20 | KNN, decision tree, linear regression | slide narration + code walkthrough |
| 1:09–1:24 | 21–23 | Four-model comparison; reading a prediction; guided demo | slide narration + demo discussion |
| 1:24–1:37 | 24–26 | Checkpoint 3, misconceptions, summary | student activity + slide narration |
| 1:37–1:45 | 27 | Homework, exit ticket, next-session preview | presenter camera + slide narration |

**Timing notes.** Timestamps match the deck’s notes and the session plan: welcome 0:00–0:05; concepts and Checkpoint 1 0:05–0:18; data preparation and Checkpoint 2 0:18–0:36; workflow and logistic regression 0:36–0:47; break 0:47–0:57; three more models 0:57–1:09; comparison, prediction, and demo 1:09–1:24; Checkpoint 3, misconceptions, summary 1:24–1:37; homework 1:37–1:45. Activity blocks combine independent calculation, pair discussion, and timed pauses. The spoken `[SAY]` lines total 3,628 words — roughly 26 minutes of continuous speech at 140 words per minute (24–28 minutes at 130–150 wpm) — by design: the remaining segment time is for `[DO]` actions, silent `[PAUSE]` time, student work, answer discussion, the guided-demo walkthrough, and the break, not continuous talk.

---

## Detailed script

**[0:00–0:01] Slide 1 — From data to a first model**

[ON SCREEN] Title slide, session line, takeaway box.

[SAY] Welcome to Week 3. In Week 2 we learned to load, clean, summarise, and plot data. Today we take the next step: using that data to make predictions. Here is our compass for both sessions. “Learn the pattern, not the training rows — and prove it on data the model has never seen.” Let me say that again. “Learn the pattern, not the training rows — and prove it on data the model has never seen.” By the end of today you will be able to frame a supervised problem, prepare a table for scikit-learn without leaks, and fit four first models. Session 2 is about the proof: metrics, validation, and overfitting. Everything runs on a laptop; no board is needed.

[DO] Read the takeaway twice; cut to presenter camera.

[TRANSITION] Let’s place Week 3 on the road from analysis to deep learning.

**[0:01–0:03] Slide 2 — Where we are: from analysis to prediction**

[ON SCREEN] Weeks 2–6 roadmap table; Week 3 highlighted; note on classical ML.

[SAY] Read the table as a progression, not a list. Week 2 answered “what is in the data?” with Pandas summaries and Matplotlib plots. Week 3 answers “can we predict an outcome from features?” with a clean split, four first models, and honest metrics. Week 4 opens the neural-network box and builds a network from scratch in NumPy; Weeks 5 and 6 scale that up to PyTorch and convolutional networks. Do not treat classical machine learning as a warm-up you throw away. On small tabular datasets like ours, these models are often the right tool, and the vocabulary — features, labels, fitting, overfitting — carries straight into deep learning.

[DO] Point Week 2 → Week 3 → Week 4; circle “four first models” and “honest metrics”.

[TRANSITION] Here is what you will be able to do by the end of this session.

**[0:03–0:05] Slide 3 — Session 1 at a glance**

[ON SCREEN] LO1–LO3 bullets; agenda with break at 0:47.

[SAY] Three outcomes today. You will distinguish supervised from unsupervised learning and classification from regression, and identify features and labels. You will handle missing values, encode categories, split train and test, and scale features without leakage. And you will fit and predict with logistic regression, K-nearest neighbours, a decision tree classifier, and linear regression. Notice the agenda: concepts first, then data preparation, then scikit-learn and logistic regression, a ten-minute break at 0:47, three more models, a comparison, a guided demo, and a checkpoint before homework. Session 2 adds metrics, overfitting, the mini-project, and the assignment briefing.

[DO] Walk the objectives, then the agenda; hold on “Break (0:47–0:57)”.

[TRANSITION] First, what does it mean to learn from data?

**[0:05–0:08] Slide 4 — What is machine learning?**

[ON SCREEN] Traditional programming vs machine-learning equations; two bullets.

[SAY] In traditional programming we write the rules, feed in data, and get answers. If you want to flag failing students, you write the threshold yourself: if score is below seventy, mark fail. In machine learning we flip the direction: we feed in data and answers, and the algorithm finds the rules. Those rules are model parameters learned from examples, not hand-written if statements. But we still choose the features, the model, the split, and the metrics, and those choices decide whether the result is trustworthy. Remember the Week 2 scatter plot of study hours against final score: there was a clear positive trend, but nobody wrote “add two point six points per study hour.” The fit came from the data. Ask yourself: what could go wrong if the examples are biased or messy? Keep that question in mind.

[DO] Annotate both equations; underline “we still choose”.

[TRANSITION] Not every learning problem looks the same.

**[0:08–0:10] Slide 5 — Three kinds of learning**

[ON SCREEN] Table: supervised, unsupervised, reinforcement; note on label/target.

[SAY] Three broad kinds of learning. In supervised learning, the data includes inputs and labels; the model learns a mapping from features to a label. Our student data is supervised because every row has a final score, and we can derive Pass. In unsupervised learning there are no labels; the model looks for structure, such as groups of students with similar study patterns. Reinforcement learning learns from trial and error with a reward signal; it is how game-playing agents learn, and we mention it for the map but do not assess it here. One vocabulary note: label and target mean the same thing in this course — the value we want to predict. Supervised learning depends on reliable labels; noisy or unfair labels produce noisy or unfair models.

[DO] Point to each row; underline “label = target”.

[TRANSITION] Within supervised learning, there are two task types.

**[0:10–0:13] Slide 6 — Classification vs regression**

[ON SCREEN] Table comparing target type, question, examples, and our dataset targets; bullet on metrics.

[SAY] Classification predicts a category; regression predicts a number. Spam or not spam is classification; house price is regression. Our dataset supports both. We can derive Pass, which is one when the final exam score is at least seventy and zero otherwise: one hundred ninety-six students pass and one hundred fifty-four do not. Or we can predict the numeric Final_Exam_Score directly; it ranges from thirty-three point two to ninety-four point nine. Ask students for one daily-life example of each before moving on. The metrics later will follow the task: classification metrics count right and wrong classes; regression metrics measure distance from a number. And remember: logistic regression is a classification model despite its name. We will see why.

[DO] Point at both target columns; ask for one example each.

[TRANSITION] Let’s make features and labels concrete.

**[0:13–0:15] Slide 7 — Features and labels**

[ON SCREEN] Table of five feature columns and the target for four students; X and y definitions.

[SAY] Each row is a student. The five columns on the left are features, which we call X: study hours, attendance percentage, previous exam scores, assignment completion, and sleep hours. The target on the right is Final_Exam_Score, which we call y. Write X as a two-dimensional table with rows and features; write y as a one-dimensional vector with one value per row. After our split and encoding, X_train has two hundred eighty rows and six columns, and y_train has two hundred eighty labels. One rule to remember: never put the target inside X. If Final_Exam_Score stayed in the feature table, the model would predict it trivially and the evaluation would be meaningless. That is a form of target leakage.

[DO] Point across one row; write X shape (n, d) and y shape (n,).

[TRANSITION] Let’s check that this vocabulary is clear.

**[0:15–0:18] Slide 8 — Check your understanding 1**

[ON SCREEN] Four scenarios; prompt to write answers and compare.

[SAY] Take ninety seconds to answer these four scenarios. For each, decide supervised or unsupervised; for supervised tasks, classification or regression. One: flag an email as spam or not spam. Two: predict the price of a used car from its age and mileage. Three: group customers into segments using only their purchase histories. Four: predict whether a student will pass, using attendance and study hours. Write your answers, then compare with a neighbour.

[PAUSE 90 s] Timer card: “Supervised/unsupervised? Classification/regression?”

[REVEAL] Answers: one, supervised classification; two, supervised regression; three, unsupervised clustering; four, supervised classification. For scenario four, the features are attendance and study hours, and the label is pass or fail.

[SAY] Good. Notice that the task is defined by the target, not by the algorithm name. A logistic regression model is still classification; a decision tree can do either.

[DO] Reveal answers one at a time; point to the target in each example.

[TRANSITION] Now the part that most often decides whether a model succeeds: data preparation.

**[0:18–0:20] Slide 9 — Data preparation: the part that decides the result**

[ON SCREEN] Six-step workflow diagram: raw data, split, clean and encode (fit on train), fit, predict, evaluate; three bullets.

[SAY] This diagram is our map for the next four slides. The order is the lesson. First, define X and y; then split the rows before touching any statistic. Only after the split do we clean and encode: missing values, text categories, and scales are all learned from the training rows only and then applied to test. Why this order? Because the split defines which rows are allowed to influence training-time statistics; if we impute or scale first, the test rows leak into training. The rule of thumb at the bottom is the one to remember: split first, then fit every transformer on training rows only. The same data can produce a great model or a misleading one depending on these choices.

[DO] Walk the six boxes left to right; stop on step 2 (Split); underline “fit every transformer on training rows only”.

[TRANSITION] Start with the split itself.

**[0:20–0:23] Slide 10 — Train/test split first: reserve the test rows**

[ON SCREEN] Code with train_test_split, test_size 0.2, random_state 42, stratify; 280/70 counts; preview caveat.

[SAY] Why hold out data? Because we want a stand-in for future students the model has never seen. `train_test_split` takes twenty percent for test: three hundred fifty rows become two hundred eighty training and seventy test. Stratify on Pass keeps the class balance similar: one hundred fifty-seven of two hundred eighty training rows pass, fifty-six point zero seven percent, and thirty-nine of seventy test rows pass, fifty-five point seven one percent. `random_state=42` makes the split reproducible; a different seed gives a different split. No imputation, encoding, scaling, or model selection may use the test rows. One test student equals one point four three percentage points. Now the preview caveat: today we will look at test scores to show fit and predict, but that peek spends the holdout. In a real project you would set aside fresh test data before a final estimate; Session 2 explains the clean validation-first protocol.

[DO] Write 280 + 70 = 350; underline stratify and random_state; circle 1.43 pp and “preview caveat”.

[TRANSITION] With the split fixed, we can fit preprocessing on training rows only. Start with the missing cells.

**[0:23–0:27] Slide 11 — Missing values: fit on training rows only**

[ON SCREEN] Split sizes; 10 missing cells; options; NUM_COLS and median imputation code; training medians; leakage contrast; Sleep_Hours note.

[SAY] Now `train_df` has two hundred eighty rows and `test_df` has seventy. Our dataset has ten missing cells: five in Study_Hours and five in Attendance_Percentage. Models cannot compute with NaN, so we have two options: drop the affected rows or impute, meaning fill them with a statistic. Dropping would lose ten of three hundred fifty students, about three percent of the data, and the missingness may not be random. We will impute with the median because it is less sensitive to extreme values than the mean. Notice that `NUM_COLS` lists the four numeric features passed to models: Study_Hours, Attendance_Percentage, Previous_Exam_Scores, and Assignment_Completion. Raw Sleep_Hours is not in that list; we band it into Sleep_Pattern on the next slide, so the model matrix has four numeric columns plus two sleep indicators. We fit the imputer on the two hundred eighty training rows only, then transform both parts. The training medians are five point six, seventy-five point two, sixty-seven point five, and fifty-one point seven five. Contrast that with the attendance median computed on all three hundred fifty rows: seventy-four point six instead of seventy-five point two. Using it would let the test rows influence a training-time statistic; that is data leakage.

[DO] Show the 5 + 5 missing counts; point to NUM_COLS; write the four medians; circle 75.2 vs 74.6.

[TRANSITION] Missing values are not the only thing models cannot read.

**[0:27–0:30] Slide 12 — Encoding categorical variables**

[ON SCREEN] Three-student one-hot table; dummy variable trap; encoder settings; raw Sleep_Hours note; pd.get_dummies note.

[SAY] Models need numbers, so after the split we turn `Sleep_Pattern` into indicator columns. Look at the three students: Short, Typical, and Long. One-hot encoding gives each category a binary column, except one baseline category that we drop. Categories are sorted alphabetically, so Long is first and gets dropped; the remaining columns are Sleep_Pattern_Short and Sleep_Pattern_Typical. A Short sleeper is one in the Short column and zero in Typical; a Long sleeper is zero in both. Why drop one? For linear models, all three columns would sum to one, so they are perfectly correlated — the dummy variable trap. The dropped category becomes the baseline. We fit the encoder on training rows only and keep the same columns for test rows. handle_unknown prevents a crash if a new row has an unseen category. Raw Sleep_Hours is not used directly in X: the model matrix is the four numeric features plus the two Sleep_Pattern indicators. `pd.get_dummies` is fine for a quick look, but the encoder is safer across train and test.

[DO] Point at the table rows; mark the dropped Long column; show the two encoder columns.

[TRANSITION] One more preparation step for distance-based models: scaling.

**[0:30–0:33] Slide 13 — Feature scaling: make distances fair**

[ON SCREEN] z-score formula; scale-sensitive vs insensitive models; scaler means.

[SAY] StandardScaler turns each feature into a z-score: subtract the training mean and divide by the training standard deviation. Fit it on training rows only; transform train, validation, and test with the same values. Why does this matter? Attendance ranges roughly fifty to one hundred, while study hours range about one to ten. Without scaling, a twenty-point attendance difference contributes twenty units to a Euclidean distance, while a two-hour study difference contributes two. The larger-range feature dominates. After standardisation, both are expressed in standard deviations. KNN clearly needs scaling; logistic regression also benefits because regularisation treats coefficients on a common scale. Decision trees split one feature at a time, so monotone rescaling does not change their splits. Our scaler means are five point five zero two for study hours, seventy-four point seven six five for attendance, sixty-seven point three three four for previous scores, and fifty-one point four nine four for assignment completion.

[DO] Write z = (x − mean) / std; compare 20 vs 2; circle “fit on train only”.

[TRANSITION] Let’s test whether the order of operations is clear.

**[0:33–0:36] Slide 14 — Check your understanding 2: spot the leak**

[ON SCREEN] Snippet: fillna before split, then scaler fitted on all X; three questions.

[SAY] A classmate writes this code. Line A fills missing values using the median of the whole table before splitting. Line B fits the scaler on all of X, including the test rows. Take ninety seconds: which line leaks test information, and why? What is the correct order of split, impute, encode, and scale? Should the one-hot encoder be fitted on all three hundred fifty rows?

[PAUSE 90 s] Timer card: “Find the leak.”

[REVEAL] Line A leaks because medians are computed on all rows, including test; line B leaks because the scaler is fitted on all rows. Correct order: split first, then fit imputer, encoder, and scaler on training rows only, then transform validation and test with those fitted objects. The encoder is also fitted on training rows only; unseen categories are ignored at prediction time.

[SAY] The general term is data leakage. If you remember one operational rule from today, make it this: split first, fit on train only.

[DO] Reveal line A then line B; write the correct order.

[TRANSITION] With data prepared, we can meet scikit-learn’s interface.

**[0:36–0:39] Slide 15 — The scikit-learn workflow: fit, then predict**

[ON SCREEN] Code: create LogisticRegression, fit, predict, predict_proba; bullets on shapes and random_state.

[SAY] This is the single most important API pattern of the week. Create the estimator, call fit on training data, then call predict on new rows. `predict_proba` returns one column per class; we take column one for the probability of passing. X must be two-dimensional, rows by features; y is one-dimensional for these tasks. Fit learns the parameters; predict applies them and does not change the model. Every estimator in this module uses the same pattern; only the class name and a few settings change. `random_state` controls randomness, for example the split or tree tie-breaking. If you can write these four lines, you can use logistic regression, KNN, a decision tree, and linear regression.

[DO] Highlight fit vs predict; point to X shape and y shape notes.

[TRANSITION] Now let’s look inside the first model.

**[0:39–0:43] Slide 16 — First model: logistic regression**

[ON SCREEN] Log-odds equation and sigmoid; coefficient interpretation with Study_Hours 2.135 and odds ratio 8.457; cautions.

[SAY] Logistic regression is a classification method despite its name. It computes a linear score z from the features, then passes it through a sigmoid, which squashes the result into a probability between zero and one. The threshold is zero point five by default. The coefficients are log-odds on standardised features: a positive coefficient pushes the predicted probability toward Pass. In our fitted model, Study_Hours has a coefficient of two point one three five. Exponentiate it: eight point four five seven. So a one-standard-deviation increase in study hours — two point six two hours on the training rows — multiplies the fitted odds by about eight point five, holding the other features fixed. That is an association in this fitted model, not proof that forcing a student to study more causes a pass. Also, predict_proba gives a score, not a guarantee.

[DO] Write z and sigmoid; annotate exp(2.135) ≈ 8.46; underline “association, not proof”.

[TRANSITION] Let’s see it in code.

**[0:43–0:47] Slide 17 — Your first fit and predict (preview)**

[ON SCREEN] Code: fit logistic regression on scaled train, predict test, print train and test accuracy; preview numbers and warning.

[SAY] Walk through these lines. We create LogisticRegression with a thousand iterations and seed forty-two, fit on the scaled training rows, predict on the test rows, and print two accuracies. The training accuracy is eighty-three point five seven percent; the test accuracy is ninety point zero zero percent. Now pause: the test score is higher than the training score. Does that mean the model is perfect? No. The test set is only seventy students, and this particular split happened to be easier. We are not choosing a model from this number yet. Remember the takeaway: a test score used for selection is no longer a fair test score. Right after the break we meet three more models, and Session 2 shows how to compare them properly. We break at zero forty-seven; please return at zero fifty-seven.

[DO] Run through the code; underline 83.57% and 90.00%; announce the break.

---

**[0:47–0:57] Break — 10 minutes**

[BREAK — 10 minutes] Hold a break card or timer. Do not record narration. Resume at 0:57 with Slide 18.

---

**[0:57–1:01] Slide 18 — K-nearest neighbours (KNN)**

[ON SCREEN] How KNN works; k=5; scaling; strengths and weaknesses; three-line code.

[SAY] K-nearest neighbours is the most intuitive model of the four. It stores the training rows. To classify a new student, it finds the k nearest training rows in feature space and takes a majority vote of their labels. With k equal to five, the new student is classified by five neighbours. A small k is flexible but noisy; a large k is smoother but can blur real boundaries. KNN is distance-based, so scaling is essential: without it, attendance would dominate study hours. Its strengths are simplicity and naturally non-linear decisions. Its weaknesses are that prediction can be slow on large data, it is sensitive to irrelevant features and to k, and it effectively memorises the training set. In code, it is just create, fit, predict. The preview is eighty-six point four three percent on train and eighty-five point seven one percent on test; again, a preview, not a ranking.

[DO] Explain the five-neighbour vote; underline “needs scaling”; show the code.

[TRANSITION] The next model makes decisions with questions instead of distances.

**[1:01–1:05] Slide 19 — Decision tree classifier**

[ON SCREEN] How a tree predicts; max_depth=3; overfitting risk; feature importances; three-line code.

[SAY] A decision tree asks a sequence of yes/no questions about features — is study hours above some threshold? — and assigns the majority class in the final leaf. With max_depth equal to three, the tree is limited to three questions deep; in our preview it has depth three and eight leaves. That keeps it small and readable. But without a limit, a tree can keep splitting until every training row is isolated. Training accuracy reaches one hundred percent, while validation accuracy may fall. We will see that depth curve in Session 2. The tree also gives feature importances: for the depth-three tree fitted on the two hundred eighty training rows, Study_Hours zero point four zero nine, Attendance zero point three zero three, Previous zero point two eight nine, and the rest zero. Those importances are useful for a quick look but are not causal, and correlated features can share credit. Trees do not need scaling. Preview: eighty-two point eight six percent train, ninety-one point four three percent test.

[DO] Sketch a tiny three-question tree as a slide annotation; point to importances; show code.

[TRANSITION] For a numeric target, we need a regressor.

**[1:05–1:09] Slide 20 — Linear regression**

[ON SCREEN] Linear equation; least squares; coefficients in exam points; new student 91.98; cautions; three-line code.

[SAY] Linear regression predicts a continuous number with a weighted sum of features plus an intercept. It is fitted by least squares: choose coefficients that minimise the sum of squared prediction errors on the training rows. The coefficients are in exam points per unit, or per category relative to the baseline. In our preview, each extra study hour is associated with plus two point six four points, each attendance percentage point with plus zero point two nine, each previous-score point with plus zero point three two, and each assignment-completion point with plus zero point zero eight, holding the other features fixed. For the new-student profile — eight study hours, ninety-five percent attendance, eighty previous score, one hundred percent assignments, eight hours sleep — the model predicts ninety-one point nine eight points. Cautions: the model assumes additive straight-line effects, it should not be extrapolated beyond the observed ranges, and these are associations, not causal effects. The code is the same fit-and-predict pattern.

[DO] Write the equation; read coefficients in units; announce 91.98; underline cautions.

[TRANSITION] Put the four models side by side.

**[1:09–1:12] Slide 21 — Four models, one interface**

[ON SCREEN] Comparison table: model, task, key setting, scaling, what it gives you; two bullets.

[SAY] This table is a decision aid. First choose the task: classification or regression. Logistic regression gives probabilities and log-odds coefficients; KNN gives local, non-linear decisions but needs scaling; a shallow decision tree gives readable thresholds and feature importances; linear regression gives a direct weighted equation in outcome units. All four use fit on training data and predict on new data. Notice the column about scaling: KNN and regularised logistic regression need it; a tree does not; linear regression predictions are unchanged by scaling, though coefficients are. And one more warning: a more complex model is not automatically better on a small tabular dataset. Session 2 will show an unlimited tree that memorises the training rows while a simple linear model generalises better.

[DO] Point down the table; circle the scaling column; underline “complexity is not proof”.

[TRANSITION] Let’s read a concrete prediction.

**[1:12–1:16] Slide 22 — Reading a first prediction**

[ON SCREEN] New student profile; table of four model outputs; two caution bullets.

[SAY] Consider a new student with eight study hours, ninety-five percent attendance, eighty previous score, one hundred percent assignments, and eight hours of sleep. Sleep_Pattern is Typical because eight hours falls in the six-to-eight inclusive band. The models say: logistic regression predicts Pass with probability zero point nine nine nine four; KNN predicts Pass with probability one point zero; the depth-three tree predicts Pass with probability zero point nine seven one zero; linear regression predicts ninety-one point nine eight points. These are strong predictions because the profile is strong. But check the range first: the profile is near the top of the observed data — assignment completion at one hundred is zero point two points above the observed maximum of ninety-nine point eight — so the models are confident. A probability near one is a model score, not a guarantee. Calibration and fairness are separate questions we will raise in Session 2. And linear regression gives a number, so turning it into pass/fail needs a threshold.

[DO] Read the profile; point to each model’s output; underline “not a guarantee”.

[TRANSITION] Let’s walk through the notebook that produces these numbers.

**[1:16–1:24] Slide 23 — Guided demo: from CSV to predictions**

[ON SCREEN] Step/output table from Demo 1; note that scores are a preview.

[SAY] Open `demos/week03_demo_1_data_prep_models.ipynb`. The notebook follows the exact workflow on screen. First, load and inspect: three hundred fifty rows, six columns, ten missing cells, one hundred ninety-six pass and one hundred fifty-four not pass. Second, split: two hundred eighty train, seventy test, stratified pass counts one hundred fifty-seven and thirty-nine. Third, impute and encode: training medians, then two Sleep_Pattern indicator columns. Fourth, fit the classifiers. The preview table shows logistic regression at eighty-three point five seven percent training and ninety point zero zero percent test; KNN at eighty-six point four three and eighty-five point seven one; the depth-three tree at eighty-two point eight six and ninety-one point four three. Fifth, linear regression on test: R-squared zero point eight seven four, mean absolute error three point five zero four points, root mean squared error four point three one three points. Now pause and ask: the tree beats logistic regression on this test table. Does that mean we should ship the tree?

[PAUSE 30 s] Timer card: “Should we ship the tree?”

[REVEAL] It is too early to choose. We used the test rows for a teaching preview, which spends the holdout; in a real project we would set aside fresh test data before a final estimate. Session 2 uses a validation split for selection and explains the caveat. The notebook saves `session1_results.json` and the scatter figure.

[SAY] Notice the code is not magic: split first, fit transformers on train only, fit each model with fit and predict. If you run the notebook yourself, try changing one thing at a time, for example KNN’s k or the tree depth, and watch the preview change. Do not tune the test score.

[DO] Open the notebook; step through the key cells; point to the preview-caveat note (no preprocessing or selection uses test rows, but the preview spends the holdout).

[TRANSITION] Let’s check the concepts with a third checkpoint.

**[1:24–1:28] Slide 24 — Check your understanding 3**

[ON SCREEN] Four questions: model choice, scaling, leakage, one-hot column count.

[SAY] Four quick questions. One: which model would you choose to predict a numeric exam score — logistic regression, KNN, or linear regression? Two: why does KNN need feature scaling while a decision tree does not? Three: a classmate imputes missing values on all three hundred fifty rows before calling train_test_split. What is wrong, and what should they do instead? Four: a categorical feature has five categories, and you one-hot encode with drop first. How many indicator columns do you get? Take ninety seconds.

[PAUSE 90 s] Timer card: “Four checks.”

[REVEAL] One: linear regression, because the target is continuous. Two: KNN uses distances, so large-range features dominate; trees split one feature at a time and are invariant to monotone rescaling. Three: it leaks test information into the training medians; split first and fit the imputer on training rows only. Four: four columns, because one of the five categories is the dropped baseline.

[SAY] If any answer surprised you, that is the topic to revisit in the exercises.

[DO] Reveal answers one by one; point back to slides 13 and 14.

[TRANSITION] Let’s clear up the misconceptions we hear most often.

**[1:28–1:32] Slide 25 — Common misconceptions**

[ON SCREEN] Six-row table of misconception and correction.

[SAY] Six misconceptions to retire. One: “logistic regression is a regression model.” It predicts a class or class probability; regression refers to the linear score inside the sigmoid. Two: “higher training accuracy means a better model.” Training accuracy measures memorisation; compare with validation or test. Three: “a more complex model is always better.” On small tabular data, simple models can win. Four: “impute and scale on all rows, then split.” That leaks test information; split first. Five: “KNN does not need scaling.” It is distance-based; unscaled features dominate the vote. Six: “a strong correlation proves causation.” It does not; models describe associations in the observed data. Ask yourself which of these you find most tempting; that is where to slow down in the assignment.

[DO] Go down the table; pause on the leakage and causation rows.

[TRANSITION] Let’s bring the session together.

**[1:32–1:37] Slide 26 — Session 1 summary**

[ON SCREEN] Takeaway repeated; three summary bullets.

[SAY] Read the takeaway again. “Learn the pattern, not the training rows — and prove it on data the model has never seen.” Machine learning learns a mapping from features to a label or target; supervised tasks are classification or regression. Split first; fit imputers, encoders, and scalers on training rows only; never leak test information. All four models share fit and predict; choose the task first, then the model. The preview shows that all four models learn something useful, but Session 2 gives us the tools to compare them honestly. Before we finish, tell me one thing that could make a test score look better than it really is. Accept answers such as leakage, tuning on test, a small test set, or a lucky split.

[DO] Read the takeaway; collect one-sentence answers aloud.

[TRANSITION] Here is your work before Session 2.

**[1:37–1:45] Slide 27 — Homework and next session**

[ON SCREEN] Numbered homework list; next-session topics; exit ticket.

[SAY] Before Session 2: read `lessons/session-1.md` and skim the first part of `lessons/session-2.md`; run `demos/week03_demo_1_data_prep_models.ipynb` top to bottom; complete Exercise 1 on data preparation, about twenty-five minutes, and Exercise 2 on model fitting, about thirty minutes. Attempt them before opening the solutions. If you have not installed the requirements, run `python -m pip install -r requirements.txt` now. Next session we compute precision, recall, F1, MAE, MSE, and R-squared; build a proper validation split; diagnose overfitting; run the end-to-end mini-project; and brief the twenty-point assignment. Your exit ticket: name one thing that can make a test score look better than it really is. Please write it on the card or in the chat. Thank you — see you in Session 2.

[DO] Hold on the homework slide; collect exit tickets; cut to presenter camera.

[TRANSITION] End of Session 1.
