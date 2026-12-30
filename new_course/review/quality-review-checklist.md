# Independent Quality Review Checklist

**Use for:** every module before it is accepted.
**Reviewer rule:** the reviewer must not be an author of the module under review.
**Output:** `review/week-NN-quality-review.md` using the report template at the end.

---

## 1. Completeness & structure

- [ ] Module folder follows the contract in `docs/style-guide.md` §2.
- [ ] `README.md` lists learning objectives, session map, contents, setup, assessment, status.
- [ ] All required deliverables exist: learning objectives, detailed lessons, video
      recording scripts, presentation slide source files, practical demonstrations,
      coding exercises (student + solutions), real-world example, quiz + answer key,
      student assignment + rubric, references.
- [ ] File names follow the naming conventions; no stray drafts or temp files.

## 2. Learning alignment

- [ ] Objectives are measurable and use action verbs.
- [ ] Every objective is taught in a lesson section, practiced in an exercise or demo,
      and assessed in the quiz or assignment (build the objective → evidence matrix).
- [ ] Prerequisites match the previous week; no unannounced tool or concept appears.
- [ ] Session timings add up (≤ 105 min per session plus breaks) and match the
      instructor guide, lessons, slides, and video scripts.
- [ ] Difficulty suits beginners who completed the prior weeks; jargon is defined at
      first use.

## 3. Technical accuracy

- [ ] All formulas are correct and dimensionally consistent (units, MB vs MiB).
- [ ] Every numeric claim is either executed, derived in the text, or cited.
- [ ] Library APIs, parameter names, and version behaviors are correct for the
      verified stack listed in the module.
- [ ] Claims about hardware (SG2002, LicheeRV Nano, TPU-MLIR, `.cvimodel`) match
      official vendor documentation or are clearly marked as "to verify".
- [ ] No overclaims: latency is not confused with throughput; INT8 is not promised
      to be faster on all hardware; quantization accuracy impact is quantified.
- [ ] Code in lessons/slides matches the executed demo code and outputs.

## 4. Runnable verification (reviewer reruns, does not trust)

- [ ] `requirements.txt` installs cleanly (or all imports exist in the verified env).
- [ ] Demo notebooks execute top-to-bottom with zero errors; outputs saved.
- [ ] Solution notebooks execute top-to-bottom and produce the stated answers.
- [ ] Student exercise notebooks contain TODOs/prompts, not leaked answers.
- [ ] Artifacts cited by the lessons/slides exist and contain the stated numbers.
- [ ] Seeds are set; results reproducible within tolerance; runtime is reasonable.

## 5. Consistency across deliverables

- [ ] Reference numbers match in README, instructor guide, lessons, slides, scripts,
      quiz key, solutions, and case study (e.g., accuracy, bytes, latency).
- [ ] Slide deck sequence matches lesson section order and video script timestamps.
- [ ] Terminology and notation are identical everywhere (e.g., x̂, q, s, z, PTQ, QAT).
- [ ] Quiz items test only content taught in this module or earlier weeks.
- [ ] Assignment rubric criteria match the assignment brief and point total.

## 6. Originality & sources

- [ ] Prose is original; no copied paragraphs from documentation, papers, or existing
      course files.
- [ ] Case study is labelled illustrative where numbers are synthesized.
- [ ] References are real, resolve, and are annotated; citations appear where claims
      need support.
- [ ] Licenses and attribution requirements for datasets/tools are respected.

## 7. Presentation quality

- [ ] Slides render in Marp without errors; one idea per slide; readable font sizes;
      code lines fit; contrast is adequate; images have alt text.
- [ ] Video scripts are speakable, with timestamps, visual cues, demo cues, and pauses.
- [ ] Lessons are well structured with headings, examples, checkpoints, and answers.
- [ ] Notebooks have narrative markdown cells, clear outputs, and no confusing errors.

## 8. Release gate

- [ ] No secrets, credentials, absolute personal paths, or machine-specific values.
- [ ] Nothing has been published, deployed, or committed without approval.
- [ ] Reviewer verdict recorded: **Approve** / **Approve with minor revisions** /
      **Revise and resubmit**, with severity-ranked findings and evidence.

---

## Review report template

```markdown
# Week NN Quality Review — [Module Title]

**Reviewer:** [role/agent, independent of authoring]
**Date:** YYYY-MM-DD
**Scope:** [files reviewed]
**Verified stack:** [Python / library versions / hardware]

## Verdict
[Approve / Approve with minor revisions / Revise and resubmit] — one-sentence rationale.

## Summary
| Area | Result | Notes |
|---|---|---|
| Completeness | Pass / Partial / Fail | |
| Learning alignment | ... | |
| Technical accuracy | ... | |
| Code execution | ... | |
| Cross-file consistency | ... | |
| Originality & sources | ... | |
| Presentation | ... | |

## Findings (most severe first)
| # | Severity | File / location | Finding | Evidence | Required fix |
|---|---|---|---|---|---|
| 1 | Critical / Major / Minor | | | | |

## Verification log
- Commands run, notebooks executed, outputs checked (include key numbers).

## Objective → evidence matrix
[Brief table confirming each LO is taught, practiced, assessed.]

## Sign-off
[Reviewer statement; conditions for approval.]
```
