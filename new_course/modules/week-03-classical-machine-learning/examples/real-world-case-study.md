# Case Study: Early-Warning Advising with Classical Machine Learning

**Week 3 — Classical Machine Learning** · **Illustrative composite**

> **Read this first.** This is an original, illustrative teaching scenario. “Harborlight Community College,” its staff, student counts, and scenario metrics are invented; nothing here reports a real institution or deployment. Technical and fairness points are supported by the sources in §8; scenario numbers are illustrative, not measurements from those sources or the course dataset.

## 1. The situation

Harborlight Community College wants to reach first-year students before midterm, not after. A small analytics team is asked to prototype an **early-warning model**: from attendance, assignment completion, prior assessment scores, and study-time survey responses, estimate which students are likely to finish a course below 60 so advisors can offer support early.

A flag is **not** a verdict and must never be used to deny admission, scholarships, or services; the question is *who might benefit from a conversation with an advisor?* Public educational data such as the UCI Student Performance dataset show both promise and limits: it contains 395 mathematics and 649 Portuguese-language instances, 30 features, and a final grade G3 on a 0–20 scale [2]. Small tabular data suits classical machine learning if sample size, measurement quality, and context are examined.

## 2. Building the model

The team uses one term of records for 1,200 first-year students. The target is `needs_outreach = 1` when the final course grade is below 60. Features are attendance rate, assignment completion, a prior assessment score, and a derived `study_pattern` category (self-reported study hours banded low, moderate, high). They choose logistic regression for interpretable coefficients and probabilities.

The workflow is conservative:

1. **Inspect and document** rows, missing values, class balance, and the target definition.
2. **Split first:** 720 training, 240 validation, and 240 test rows, stratified on the target; reserve the test rows from fitting.
3. **Fit on training rows only:** median imputation, one-hot encoding for `study_pattern`, and standardisation, all fitted on the 720 training rows and applied unchanged to validation and test. Fitting before splitting leaks test information [6].
4. **Choose on validation:** logistic regression is compared with K-nearest neighbours and a depth-3 tree; logistic regression is selected for validation recall, calibration (whether predicted probabilities match observed rates), and interpretability.
5. **Evaluate once on test:** refit on all 720 training rows and report the test matrix and metrics.

In the test set, 60 of 240 students needed outreach. At the default threshold of 0.50:

|  | Predicted no outreach | Predicted outreach |
|---|---:|---:|
| **Actual no outreach** | TN = 156 | FP = 24 |
| **Actual outreach** | FN = 12 | TP = 48 |

Accuracy = (48 + 156) / 240 = **85.00%**; precision = 48 / 72 = **66.67%**; recall = 48 / 60 = **80.00%**; specificity = 156 / 180 = **86.67%**; F1 = 96 / 132 = **72.73%**. Always predicting “no outreach” would score 180 / 240 = **75.00%** accuracy while catching no at-risk student.

## 3. From metrics to a decision

Advisors ask what it misses. Recall is 80.00%: 12 of 60 students needing outreach were not flagged. Precision is 66.67%, so 24 of 72 invitations would go to students who did not end up below 60. A false negative may leave a student unsupported; a false positive uses advisor time.

The team lowers the threshold to 0.35 to prioritise recall. Recall rises to 90.00% (54 of 60) while precision falls to 55.10% (54 of 98), accuracy to 79.17%, and specificity to 75.56%. Neither threshold is “correct”: choosing one is a policy decision about capacity, trust, and error costs. Accuracy alone would not expose that trade-off, and on imbalanced data high accuracy can hide weak positive-class performance [1]. The team also reports metrics with the positive class reversed.

## 4. Fairness, privacy, and human oversight

Bias can enter at three stages: **measurement** (what counts as attendance or “needs outreach,” and who has missing data), **model learning** (which patterns are learned and for whom), and **action** (how advisors use a flag) [3]. The team computes precision and recall by relevant subgroup, checks calibration, and documents groups with too few rows to evaluate. Fairness notions can conflict — statistical parity, equalised opportunity, and causal criteria do not always agree — so fairness is treated as ongoing analysis, not a checklist [4].

The analysis uses minimal fields, institution-managed storage, restricted access, and no direct identifiers. Sensitive attributes are not features without documented justification. Students are told advisors may reach out and can ask how the system works and opt out. A flag prompts a human conversation; advisors retain discretion, and no automated sanction follows.

## 5. Monitoring and limits

Populations, courses, grading, and attendance systems change. Machine-learning systems accumulate hidden technical debt through data dependencies, entanglement, and feedback loops [5]. If advisors successfully support flagged students, final grades may rise and original labels no longer reflect what would have happened without support. The team monitors precision, recall, calibration, and subgroup metrics each term, versions the model and data, and plans a comparison study with usual advising rather than assuming an 85% accurate model improves outcomes.

## 6. Lessons for Week 3

- Define the positive class and error costs first; precision and recall answer different questions.
- Use validation for choices and the test set once; report the confusion matrix.
- Split first and fit imputation, encoding, and scaling on training rows only [6].
- Report limitations with the numbers; small samples, missing data, subgroup differences, and feedback loops bound what can be claimed.
- Keep humans in the loop: a risk flag should trigger support and review, not an automatic penalty.

## 7. Discussion questions and instructor notes

**Q1. Why is 85.00% accuracy a weak basis for deploying this model?**  
Suggested answer: the baseline already scores 75.00% because only 25% of test students need outreach; at threshold 0.50, recall is 80.00% and precision 66.67% (12 missed, 24 false alarms). Report the matrix and both metrics.

**Q2. Why might the team lower the threshold, and what should they check first?**  
Suggested answer: lowering it raises recall (90.00%) but lowers precision (55.10%) and increases invitations. Check advisor capacity, false-alarm cost, subgroup performance, and calibration.

**Q3. What goes wrong if the imputer or scaler is fitted on all 1,200 rows before splitting?**  
Suggested answer: test rows influence training-time statistics, so the test score is optimistic and does not represent new students. Split first, fit on the 720 training rows, and transform validation/test with those objects [6].

**Q4. What fairness checks would you request before a pilot?**  
Suggested answer: precision, recall, calibration, and sample sizes by subgroup; differential missingness; review of the label and measurement; human review and appeals. Bias can enter measurement, learning, and action [3], and fairness criteria can conflict [4].

**Q5. Advisors support flagged students; next term recall looks worse. Did the model degrade?**  
Suggested answer: not necessarily. Successful support changes the outcomes behind the labels — a feedback loop — and the population or measurement may change. Monitor subgroup metrics, version the model, and evaluate the intervention separately from accuracy [5].

## 8. Sources consulted

All URLs were opened and checked on 2026-12-30. Scenario numbers are illustrative and not taken from these sources.

1. scikit-learn developers. “3.4. Metrics and scoring: quantifying the quality of predictions.” https://scikit-learn.org/stable/modules/model_evaluation.html. Accessed 2026-12-30.
2. Cortez, P. (2008). “Student Performance [Dataset].” UCI Machine Learning Repository. https://archive.ics.uci.edu/dataset/320/student+performance. Accessed 2026-12-30.
3. Kizilcec, R. F., & Lee, H. (2022). “Algorithmic Fairness in Education.” arXiv:2007.05443. https://arxiv.org/abs/2007.05443. Accessed 2026-12-30.
4. Barocas, S., Hardt, M., & Narayanan, A. (2023). *Fairness and Machine Learning: Limitations and Opportunities.* MIT Press. https://fairmlbook.org/. Accessed 2026-12-30.
5. Sculley, D., et al. (2015). “Hidden Technical Debt in Machine Learning Systems.” NeurIPS 28. https://papers.nips.cc/paper_files/paper/2015/hash/86df7dcfd896fcaf2674f757a2463eba-Abstract.html. Accessed 2026-12-30.
6. scikit-learn developers. “12. Common pitfalls and recommended practices.” https://scikit-learn.org/stable/common_pitfalls.html. Accessed 2026-12-30.
