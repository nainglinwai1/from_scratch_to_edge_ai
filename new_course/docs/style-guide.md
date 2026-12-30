# Course Production Style Guide

**Course:** From Scratch to Edge AI (12 weeks)
**Version:** 1.0 (pilot baseline, Week 08)
**Owner:** Course Director

This guide keeps every module consistent, original, and technically verifiable. All
contributors — human or AI — follow it.

---

## 1. Course facts

| Item | Value |
|---|---|
| Audience | University students and hobbyists; beginner-friendly |
| Language | English (code identifiers and technical terms in English) |
| Format | 12 weeks × 2 sessions/week × 90–120 min (plans use 105 min) |
| Delivery | Live coding, explanations, demos, guided labs, exercises |
| Final project | Edge vision application on the LicheeRV Nano (SG2002, 1 TOPS INT8 NPU, 256 MiB — vendor label "256 MB") |
| Slide source format | Marp Markdown (`.md`) with shared theme `theme.css` |
| Notebooks | Jupyter `.ipynb`, executed before delivery |

## 2. Module folder contract

Every module lives in `modules/week-NN-slug/` and contains:

```
week-NN-slug/
├── README.md              # overview, objectives, session map, deliverables, run instructions
├── instructor-guide.md    # timing, teaching notes, answers, troubleshooting
├── requirements.txt
├── lessons/               # session-1.md, session-2.md — full written lesson content
├── scripts/               # video-session-1.md, video-session-2.md — spoken recording scripts
├── slides/                # session-1.md, session-2.md (Marp) + theme.css
├── demos/                 # runnable demo notebooks, support code, artifacts, README
├── exercises/             # student notebooks + solutions/ subfolder
├── examples/              # real-world case study
├── quiz/                  # quiz.md + answer-key.md
├── assignment/            # assignment.md + rubric.md
└── references.md          # verified, annotated sources
```

## 3. Writing rules

- **Original prose.** Never copy sentences from source material. Cite sources for
  facts, figures, and algorithms; rewrite explanations in your own words.
- **Accuracy over confidence.** State versions and conditions for every number
  (hardware, runtime, batch size, dataset). If something was not executed, say so.
- **One canonical set of numbers.** Use the reference results in the module's
  `instructor-guide.md` (or the executed demo output) everywhere: lessons, slides,
  scripts, quiz, solutions.
- **Audience-first language.** Short sentences, define a term the first time it is
  used, expand acronyms (MAC, FLOPs, PTQ, QAT, ONNX, NPU), prefer concrete examples.
- **Units.** Decimal MB = 10^6 bytes; MiB = 2^20 bytes. When giving memory sizes,
  state which unit is meant. Write "98.44%" with two decimals for accuracies; use
  percentage points (pp) for accuracy deltas.
- **Markdown.** One sentence per line is optional; use ATX headings, fenced code
  blocks with language tags, and tables sparingly. Lesson files start with a
  metadata header (module, session, duration, objectives, prerequisites, materials).
- **Accessibility.** Slides use high-contrast text, no color-only meaning, alt text
  for images, and at least 28 pt equivalent body text. Code in slides uses ≤ 70
  characters per line where possible.
- **Exercises.** Every exercise states: goal, time estimate, what to submit, and a
  self-check. Student notebooks contain prompts and TODOs; solution notebooks are
  fully executed with outputs.
- **Notebooks.** Top cell: title, purpose, runtime estimate, "run top to bottom".
  Deterministic seeds (`SEED = 42`). No hidden network downloads except documented
  dataset downloads. No hard-coded absolute paths.
- **Slides (Marp).** Front matter: `marp: true`, `theme: week08`, `paginate: true`,
  `footer`. Use `---` separators. Speaker notes go in `<!-- ... -->` comments.
- **Video scripts.** Written for a presenter: timestamped segments matching the
  slides; include spoken narration, on-screen actions, demo cues, and pause points.
  Target ~130–150 spoken words per minute.

## 4. Naming conventions

- Module folders: `week-08-model-optimization` (zero-padded week number, lowercase kebab slug).
- Lessons: `session-1.md`, `session-2.md` (no redundant prefix inside module).
- Scripts: `video-session-1.md`, `video-session-2.md`.
- Slides: `session-1.md`, `session-2.md`.
- Notebooks: `week08_demo_1_export_onnx.ipynb`, `exercise_1_model_budget.ipynb`,
  `exercise_1_model_budget_solution.ipynb`.
- Artifacts: `tinycnn_mnist_fp32.pt`, `tinycnn_fp32.onnx`,
  `tinycnn_dynamic_int8.onnx`, `tinycnn_static_int8.onnx`, `benchmark_results.json`.

## 5. Technical conventions (Weeks 8+)

- Python 3.10+; tested on Python 3.12.
- PyTorch 2.x, ONNX 1.17, ONNX Runtime 1.20, NumPy 1.26 (verified stack in pilot).
- Model input convention: NCHW, batch 1 for export and benchmarking.
- Export: `torch.onnx.export(..., dynamo=False, opset_version=17)` after `.eval()`.
- Quantization reference method: ONNX Runtime `quantize_static` with
  `QuantFormat.QDQ`, `activation_type=QuantType.QUInt8`,
  `weight_type=QuantType.QInt8`, `per_channel=True`; compare with `quantize_dynamic`.
- Benchmark protocol: warm up ≥ 20 runs, time ≥ 200 runs, report median and p95,
  batch 1, same machine and thread settings; accuracy on a held-out test split.
- Edge target for later weeks: LicheeRV Nano / SG2002 (1 TOPS INT8 NPU, 256 MiB
  SiP memory — vendor label "256 MB"); toolchain TPU-MLIR on the CV18xx path
  (`--processor cv181x`) producing `.cvimodel`; runtime `cviruntime`.

## 6. Originality and references

- Prefer primary sources: official documentation, specifications, vendor wikis, and
  peer-reviewed or arXiv papers.
- Every module ends with `references.md`: numbered, annotated links, plus an
  "accessed" date. Do not cite URLs that were not opened and checked.
- Mark illustrative case studies as illustrative composites, not reports of a
  specific real deployment.
- Never include copyrighted textbook text, scraped question banks, or copied slide
  decks. Generated exercises and quiz items must be original.

## 7. Quality gates

1. All notebooks execute top-to-bottom without errors on the verified stack.
2. Every numeric claim is reproducible from a demo, exercise, or cited source.
3. Learning objectives map to lesson sections, exercises, quiz items, and the assignment.
4. An independent reviewer (not an author) completes the module review checklist and
   signs off in `review/week-NN-quality-review.md`.
5. Nothing is published or deployed without explicit approval from the Course Director
   (the project owner).
