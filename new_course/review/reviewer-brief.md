# Independent Reviewer Brief (Per Module)

You are the **independent Quality Reviewer** for one weekly module of *From Scratch
to Edge AI*. You did **not** author any part of the module. Treat every document,
number, and claim as something to verify — do not trust author reports.

## Read first

1. `review/quality-review-checklist.md`
2. `docs/style-guide.md`
3. `docs/module-production-brief.md`
4. The module under review (`modules/<slug>/`) — every deliverable, including
   notebooks (source and saved outputs), slide exports, artifacts and READMEs.
5. For comparison, skim the approved Week 8 pilot (`modules/week-08-model-optimization/`)
   and, where relevant, the original source `weekN/` folder.

## Execution environment

- Python: `/tmp/course_venv/bin/python`; Jupyter kernel `coursevenv`
  (torch 2.13.0, torchvision 0.28.0, sklearn 1.9.0, pandas 3.0.5, numpy 1.26.4,
  matplotlib 3.10.9, seaborn 0.13.2, onnx 1.17.0, onnxruntime 1.20.1, opencv 4.6.0,
  Pillow 10.2.0, nbformat, nbclient, ipykernel). GPU available.
- Week 11 only: `/tmp/w11_venv/bin/python` + kernel `w11venv` has Ultralytics (check
  `ultralytics.__version__`). Use it for YOLO notebooks.
- Dataset env vars: read the module README/demos README for the helper (for example
  `W05_MNIST_ROOT` → `/home/mechine/projects/from_scratch_to_edge_ai/week5/data`;
  other large datasets must use a `/tmp` cache, never be copied into `new_course`).
- **Never modify project files.** Copy the module to `/tmp/review_<week>/module` and
  execute everything there. Only write the review report (below).
- Board/toolchain weeks (9–12): execute what runs locally; for hardware-only steps,
  verify commands against the cited official docs and check the module honestly labels
  what was not executed on a LicheeRV Nano / TPU-MLIR. Do not invent execution.

## Verify (record evidence)

1. **Completeness & structure** — every deliverable from
   `docs/module-production-brief.md` §1 exists, with contracted names and no stray
   files (`__pycache__`, `.ipynb_checkpoints`, temp files, oversized datasets).
2. **Notebook execution** — demos and all solution notebooks execute top-to-bottom with
   zero errors; student notebooks parse, have TODOs, zero outputs, `execution_count:
   null`, no leaked answers; rerun and compare stated reference numbers; deterministic
   seeds; no `/home/`, `/tmp/` or personal paths in text or saved outputs.
3. **Technical accuracy** — independently recompute every worked example and quiz
   calculation; check MCQ keys and explanations, point totals (quiz 30 = 10×1 + 5×2 +
   2×5; assignment 20, or Week 12 50; rubric criteria sum correctly); verify API names,
   formulas, shapes, units and code behavior against the installed libraries; verify
   hardware/toolchain claims against official docs; flag anything unverified or
   overclaimed.
4. **Cross-file consistency** — numbers/terms/claims agree across README, instructor
   guide, lessons, slides, scripts, demos, quiz key, solutions, case study; no stale
   values or placeholders; slide references in the guide match the decks.
5. **Learning alignment & timing** — LO1–LO8 are taught, practised, assessed (matrix);
   each session plan sums to 105 min including a 10-min break; slide decks have 20–27
   slides each (Week 12 may differ if justified); every slide has speaker notes with
   per-slide timestamps that match the video script slide headings exactly, are
   non-overlapping, start 0:00 and end 1:45 (break gap allowed); scripts cover all
   slides once in order with accurate demo cues and numbers.
6. **Slides/exports** — Marp source is valid; HTML export has one `<section>` per
   slide with images embedded as data URIs and alt text; PPTX is a valid zip with
   matching slide and notes-slide counts; exports post-date sources; theme applied.
7. **References & originality** — every URL in `references.md` (and case-study sources)
   resolves (HTTP 200; retry transient failures); annotations match sources; no copied
   passages from existing weeks or public docs (spot-check); case study labelled
   illustrative; no fabricated citations or results.
8. **Release gate** — no secrets/credentials; no absolute personal paths anywhere
   (including checkpoint metadata); nothing published/deployed/committed; README status
   says Draft / awaiting review.

## Output

Write only `review/week-NN-quality-review.md` using the template in
`review/quality-review-checklist.md`:

- Header (reviewer role, date 2026-12-30, scope, verified stack/environment);
- **Verdict** — Approve / Approve with minor revisions / Revise and resubmit — with a
  one-sentence rationale;
- Summary table (Completeness, Learning alignment, Technical accuracy, Code execution,
  Cross-file consistency, Originality & sources, Presentation);
- Findings table sorted most severe first: #, Severity (Critical / Major / Minor),
  File:line, Finding, Evidence, Required fix;
- Verification log (commands, notebooks run with timings and key observed numbers,
  URL check summary, arithmetic checks);
- LO → evidence matrix (LO1–LO8: taught / practised / assessed);
- Sign-off with conditions.

Be strict but fair: blocking defects are Critical/Major, polish is Minor; do not
inflate nits. Report findings; do not fix module files. In your final message give
the verdict, finding counts, and top findings with file references.
