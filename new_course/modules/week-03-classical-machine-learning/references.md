# Week 3 References — Classical Machine Learning

This list supports the Week 3 lessons, demos, exercises, case study, and assignment.
Use section (a) for exact scikit-learn API names, arguments, and metric definitions;
section (b) for the concepts behind classical machine learning; and section (c) for
educational data, fairness, and responsible deployment.

The module was executed on Python 3.12, scikit-learn 1.9.0, pandas 3.0.5, NumPy 1.26.4,
and Matplotlib 3.10.9. The scikit-learn documentation links below follow the live
stable documentation; at the time of checking it displayed version 1.10.0. When a live
page and the pinned package disagree, the installed function signature in the verified
environment is authoritative. **Every URL below was opened and checked on
2026-12-30.**

## (a) scikit-learn documentation

**1. scikit-learn developers.** *Getting Started* (scikit-learn documentation).
https://scikit-learn.org/stable/getting_started.html. Accessed 2026-12-30.
Annotation: The shortest official tour of the `fit`/`predict`/`transform` API, estimator
objects, and the train/test model-selection pattern. Read this first if the scikit-learn
workflow currently feels abstract.

**2. scikit-learn developers.** *sklearn.model_selection.train_test_split*
(scikit-learn documentation).
https://scikit-learn.org/stable/modules/generated/sklearn.model_selection.train_test_split.html.
Accessed 2026-12-30.
Annotation: API reference for the split function used in every demo and exercise:
`test_size`, `train_size`, `random_state`, `shuffle`, and `stratify`. The examples show
stratification on a classification target.

**3. scikit-learn developers.** *sklearn.linear_model.LogisticRegression*
(scikit-learn documentation).
https://scikit-learn.org/stable/modules/generated/sklearn.linear_model.LogisticRegression.html.
Accessed 2026-12-30.
Annotation: Reference for the classifier used in the mini-project. Documents binary and
multiclass behaviour, regularisation options, solvers, `max_iter`, `predict`,
`predict_proba`, and the coefficient/intercept attributes. Our demos use
`max_iter=1000` and `random_state=42` for stable convergence.

**4. scikit-learn developers.** *sklearn.neighbors.KNeighborsClassifier*
(scikit-learn documentation).
https://scikit-learn.org/stable/modules/generated/sklearn.neighbors.KNeighborsClassifier.html.
Accessed 2026-12-30.
Annotation: Reference for K-nearest neighbours: `n_neighbors`, distance metrics,
uniform versus distance-weighted voting, and the fact that `fit` mainly stores the
training data. Supports the lesson's points about choosing `k` and scaling features.

**5. scikit-learn developers.** *sklearn.tree.DecisionTreeClassifier*
(scikit-learn documentation).
https://scikit-learn.org/stable/modules/generated/sklearn.tree.DecisionTreeClassifier.html.
Accessed 2026-12-30.
Annotation: Reference for the tree classifier, including `max_depth`, other stopping
parameters, `random_state`, `predict_proba`, and `feature_importances_`. Useful when
designing the depth experiment that demonstrates overfitting and underfitting.

**6. scikit-learn developers.** *sklearn.linear_model.LinearRegression*
(scikit-learn documentation).
https://scikit-learn.org/stable/modules/generated/sklearn.linear_model.LinearRegression.html.
Accessed 2026-12-30.
Annotation: Reference for ordinary least-squares regression: `fit`, `predict`,
`coef_`, `intercept_`, and `score` (R²). Our regression demos use it to predict the
numeric final exam score.

**7. scikit-learn developers.** *3.4. Metrics and scoring: quantifying the quality of
predictions* (scikit-learn User Guide).
https://scikit-learn.org/stable/modules/model_evaluation.html. Accessed 2026-12-30.
Annotation: The canonical metric overview: `accuracy_score`, `precision_score`,
`recall_score`, `f1_score`, `confusion_matrix`, `mean_absolute_error`,
`mean_squared_error`, and `r2_score`, with formulas and usage notes. It explicitly
warns that accuracy can be inflated on imbalanced datasets and discusses balanced
accuracy.

**8. scikit-learn developers.** *sklearn.metrics.accuracy_score*
(scikit-learn documentation).
https://scikit-learn.org/stable/modules/generated/sklearn.metrics.accuracy_score.html.
Accessed 2026-12-30.
Annotation: API reference and examples for accuracy, including the fraction versus
count options and multilabel behaviour. The module reports accuracy as a percentage
with two decimals.

**9. scikit-learn developers.** *sklearn.metrics.precision_score*
(scikit-learn documentation).
https://scikit-learn.org/stable/modules/generated/sklearn.metrics.precision_score.html.
Accessed 2026-12-30.
Annotation: Defines precision as TP / (TP + FP), documents `pos_label`, `average`,
`zero_division`, and the relationship to the confusion matrix. Used for the precision
calculations in Session 2 and the quiz.

**10. scikit-learn developers.** *sklearn.metrics.recall_score*
(scikit-learn documentation).
https://scikit-learn.org/stable/modules/generated/sklearn.metrics.recall_score.html.
Accessed 2026-12-30.
Annotation: Defines recall (sensitivity) as TP / (TP + FN), with `pos_label` and
multi-class averaging options. Essential for the at-risk screening discussion where
missed positives are costly.

**11. scikit-learn developers.** *sklearn.metrics.f1_score*
(scikit-learn documentation).
https://scikit-learn.org/stable/modules/generated/sklearn.metrics.f1_score.html.
Accessed 2026-12-30.
Annotation: Defines the F1 score as the harmonic mean of precision and recall and
documents averaging and zero-division behaviour. Supports the metric-choice section.

**12. scikit-learn developers.** *sklearn.metrics.confusion_matrix*
(scikit-learn documentation).
https://scikit-learn.org/stable/modules/generated/sklearn.metrics.confusion_matrix.html.
Accessed 2026-12-30.
Annotation: Reference for the confusion matrix, its default `[[TN, FP], [FN, TP]]`
layout in binary classification, label ordering, and normalisation options. The demo
and lessons use this layout explicitly.

**13. scikit-learn developers.** *sklearn.metrics.mean_absolute_error*
(scikit-learn documentation).
https://scikit-learn.org/stable/modules/generated/sklearn.metrics.mean_absolute_error.html.
Accessed 2026-12-30.
Annotation: Reference for MAE, including multi-output behaviour and examples. The
lesson explains MAE as the typical absolute error in the target's units.

**14. scikit-learn developers.** *sklearn.metrics.mean_squared_error*
(scikit-learn documentation).
https://scikit-learn.org/stable/modules/generated/sklearn.metrics.mean_squared_error.html.
Accessed 2026-12-30.
Annotation: Reference for MSE and its relationship to RMSE. The module computes RMSE
with `np.sqrt(mean_squared_error(...))` for compatibility across scikit-learn versions
(including versions before `root_mean_squared_error` was added).

**15. scikit-learn developers.** *sklearn.metrics.r2_score*
(scikit-learn documentation).
https://scikit-learn.org/stable/modules/generated/sklearn.metrics.r2_score.html.
Accessed 2026-12-30.
Annotation: Defines R² = 1 − SSE/SST, explains that it can be negative on test data,
and discusses multi-output and constant-target edge cases. Supports the regression
metric interpretation and the mean-baseline comparison.

**16. scikit-learn developers.** *8.3. Preprocessing data* (scikit-learn User Guide).
https://scikit-learn.org/stable/modules/preprocessing.html. Accessed 2026-12-30.
Annotation: Covers `StandardScaler`, `OneHotEncoder`, and other preprocessing
transformers, including why scaling matters for distance-based and regularised models.
The demo fits these transformers on training rows only.

**17. scikit-learn developers.** *8.4. Imputation of missing values* (scikit-learn User
Guide). https://scikit-learn.org/stable/modules/impute.html. Accessed 2026-12-30.
Annotation: Documents `SimpleImputer` with mean, median, most-frequent, and constant
strategies, and explains that imputation statistics should be learned from training
data and applied to test data. This is the reference for our median-imputation step.

**18. scikit-learn developers.** *12. Common pitfalls and recommended practices*
(scikit-learn User Guide).
https://scikit-learn.org/stable/common_pitfalls.html. Accessed 2026-12-30.
Annotation: Explains data leakage, inconsistent preprocessing, and the rule to fit
transformers on training data only using `fit`/`fit_transform` on training rows and
`transform` on test rows. It also recommends pipelines so preprocessing is learned
inside each cross-validation fold. This is the primary source for the leakage warnings
throughout the module.

**19. scikit-learn developers.** *14. Choosing the right estimator* (scikit-learn User
Guide / machine-learning map).
https://scikit-learn.org/stable/machine_learning_map.html. Accessed 2026-12-30.
Annotation: The interactive “machine-learning map” and flowchart that guide estimator
choice by task type, sample size, and whether labels are available. It reinforces the
lesson's advice to choose the task (classification vs regression) before choosing a
model.

**20. scikit-learn developers.** *3.1. Cross-validation: evaluating estimator
performance* (scikit-learn User Guide).
https://scikit-learn.org/stable/modules/cross_validation.html. Accessed 2026-12-30.
Annotation: Explains k-fold and stratified k-fold cross-validation, `cross_val_score`,
and the importance of fitting preprocessing inside each fold. Supports the Session 2
five-fold cross-validation discussion.

## (b) Foundational machine-learning texts and papers

**21. Hastie, T., Tibshirani, R., & Friedman, J.** *The Elements of Statistical
Learning: Data Mining, Inference, and Prediction* (2nd ed., Springer, 2009).
https://hastie.su.domains/ElemStatLearn/. Accessed 2026-12-30.
Annotation: A rigorous reference for linear and logistic regression, model assessment,
bias–variance, and tree methods. The chapters on model assessment and the bias–variance
decomposition provide the deeper theory behind the depth curves and validation splits
in Session 2.

**22. James, G., Witten, D., Hastie, T., & Tibshirani, R.** *An Introduction to
Statistical Learning* (2nd ed., Springer, 2021). https://www.statlearning.com/.
Accessed 2026-12-30.
Annotation: A more accessible textbook treatment of regression, classification,
resampling methods, and tree-based methods, with lab exercises in R. Useful post-course
reading for students who want to go deeper into the models used in this module.

**23. Domingos, P.** *A Few Useful Things to Know About Machine Learning* (2012).
Communications of the ACM, 55(10), 78–87.
https://homes.cs.washington.edu/~pedrod/papers/cacm12.pdf. Accessed 2026-12-30.
Annotation: A widely cited overview of practical machine-learning lessons, including
that generalisation matters more than training accuracy, that data and feature
representation are central, and that overfitting is a persistent risk. Good companion
reading for the misconceptions section.

**24. Sculley, D., Holt, G., Golovin, D., Davydov, E., Phillips, T., Ebner, D.,
Chaudhary, V., Young, M., Crespo, J.-F., & Dennison, D.** *Hidden Technical Debt in
Machine Learning Systems* (2015). Advances in Neural Information Processing Systems 28.
https://papers.nips.cc/paper_files/paper/2015/hash/86df7dcfd896fcaf2674f757a2463eba-Abstract.html.
Accessed 2026-12-30.
Annotation: Argues that real-world machine-learning systems accumulate hidden technical
debt through data dependencies, entanglement, undeclared consumers, and feedback loops.
Supports the case study's points about monitoring, versioning, and treating a model as
a component of a larger system.

## (c) Educational data, fairness, and responsible use

**25. Cortez, P.** *Student Performance [Dataset]* (UCI Machine Learning Repository,
2008). https://archive.ics.uci.edu/dataset/320/student+performance. Accessed 2026-12-30.
Annotation: Public educational dataset with 30 features and a final grade G3 on a
0–20 scale; it contains 395 mathematics and 649 Portuguese-language instances (the UCI page displays 649 at dataset level). The associated paper is
Cortez, P., & Silva, A. M. G. (2008), “Using data mining to predict secondary school
student performance.” Cited in the case study as an example of real educational data;
the course's `student_performance_dataset.csv` is a separate 350-row practice dataset,
not this UCI file.

**26. Kizilcec, R. F., & Lee, H.** *Algorithmic Fairness in Education* (2022).
arXiv:2007.05443. https://arxiv.org/abs/2007.05443. Accessed 2026-12-30.
Annotation: Examines three stages of educational algorithmic systems — measurement,
model learning, and action — as places where bias can enter, and reviews statistical,
similarity-based, and causal notions of fairness in educational contexts. Provides the
framework for the fairness discussion in Lesson 2 and the case study.

**27. Barocas, S., Hardt, M., & Narayanan, A.** *Fairness and Machine Learning:
Limitations and Opportunities* (MIT Press, 2023). https://fairmlbook.org/. Accessed 2026-12-30.
Annotation: A free online textbook covering formal fairness criteria, relative and
causal approaches, discrimination testing, and the limitations of fairness metrics.
Supports the case study's caution that fairness criteria can conflict and must be
treated as an ongoing analysis rather than a single checklist item.
