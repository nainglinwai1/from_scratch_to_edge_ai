# Module Production Brief (All Weeks)

This brief is the working contract for everyone producing a weekly module of
**From Scratch to Edge AI** (12 weeks × 2 sessions × 105 min). Follow it together
with `docs/style-guide.md` and the approved Week 8 pilot as the exemplar.

---

## 0. Before writing

Read:
1. `docs/style-guide.md` — writing, naming, unit and originality rules.
2. `docs/syllabus.md` — your week's scope and neighbours.
3. Week 8 exemplar (skim structure; do not copy its content):
   `modules/week-08-model-optimization/README.md`, `instructor-guide.md` (sections 1–4, 6),
   `lessons/session-1.md` header/structure, `slides/session-1.md` front matter and notes,
   `slides/README.md`, `quiz/quiz.md`, `assignment/assignment.md`.
4. Your source material (paths given in your task brief).

Your module folder already contains `slides/theme.css`, `slides/embed_images.py` and
`slides/.marprc.yml` (copied from Week 8). Keep them; use `theme: week08` in slide front
matter.

---

## 1. Required deliverables

Write inside `new_course/modules/<your-slug>/` only:

| File | Requirements |
|---|---|
| `README.md` | Use `shared/templates/module-readme-template.md`: week title, audience, 2-session map, 6–8 measurable learning objectives (LO1–LO8), contents table, setup, assessment, verified reference results (if code produces numbers), status line: "Draft — awaiting independent review. Not published or deployed." |
| `instructor-guide.md` | At-a-glance table, LO→evidence map, minute-by-minute Session 1 and Session 2 plans (105 min each incl. 10-min break, fits 90–120 min slots), teaching notes/misconceptions, worked examples, demo/lab instructions, troubleshooting, assessment summary, bridge to next week, source list. Include exact slide numbers in the plan tables matching the final decks. |
| `requirements.txt` | Comment header with tested stack; only packages the module needs. |
| `lessons/session-1.md`, `lessons/session-2.md` | Metadata table (module, session, duration, audience, prerequisites, materials, LOs), session plan table summing to 105 min, full teaching prose (2,200–4,000 words each), worked examples with all arithmetic shown, code blocks with language tags, ≥4 "Check your understanding" items with `<details><summary>Show answer</summary>…</details>`, ≥4 common misconceptions, summary/homework/preview. Original prose. |
| `scripts/video-session-1.md`, `scripts/video-session-2.md` | Header + production notes + run-of-show table + per-slide script. Format per slide: `**[H:MM–H:MM] Slide N — <slide title>**` then `[ON SCREEN]`, `[SAY]`, `[DO]`, `[PAUSE …]`, `[REVEAL]`, `[TRANSITION]`. Cover every slide exactly once, in order. Include `[BREAK — 10 minutes]`. Do not claim narration fills every minute; state the actual spoken word total and that pauses/demos/activities/break occupy the rest. Match all numbers with lessons/slides. |
| `slides/session-1.md`, `slides/session-2.md` | Marp decks, 20–27 slides each. Front matter: `marp: true`, `theme: week08`, `paginate: true`, `footer: From Scratch to Edge AI · Week N · Session X`. Speaker notes HTML comment on **every** slide beginning `Speaker notes (start–end).` whose timestamps match the corresponding script slide heading exactly and are non-overlapping. Alt text on images; readable text; one idea per slide. |
| `slides/README.md` | How to view/edit/export; relative asset table; export commands (see §4). |
| `slides/export/session-1.html`, `.pptx`, `session-2.html`, `.pptx` | Generated from final sources via Marp CLI and verified (§4). |
| `demos/` | Executed demo notebooks (usually one per session), support code if any, `README.md`, artifacts (outputs/models/figures). Every demo notebook executed top-to-bottom with zero errors and visible outputs. Deterministic seeds. No absolute paths in code or printed outputs. |
| `exercises/` | 3 student notebooks (`exercise_1_*.ipynb` …, TODOs, **zero outputs**, no leaked answers), `solutions/exercise_*_solution.ipynb` (fully executed, zero errors), `README.md` (table, time estimates, submission, self-check). |
| `examples/real-world-case-study.md` | Original 800–1,300-word illustrative composite case study tied to the week; label it illustrative; include discussion questions + instructor answers; 4–6 verified sources. |
| `quiz/quiz.md`, `quiz/answer-key.md` | 30 points: Part A 10 MCQ × 1, Part B 5 short answer × 2, Part C 2 applied/calculation × 5. 30 min, individual, closed-book, formula sheet if applicable. Answer key: answers with reasoning, LO→item→points map, marking guidance. Avoid rounding ties/ambiguity; verify all numbers. |
| `assignment/assignment.md`, `assignment/rubric.md` | 20-point applied assignment (rubric criteria sum to 20 with 4 performance levels + observable checks), step-by-step tasks, deliverables, submission and self-check, academic integrity with the required **"Tools used" disclosure** (see `docs/assessment-plan.md` §5). For Week 12 the capstone rubric may total 50 points per course assessment plan. |
| `references.md` | 10+ numbered, annotated, real sources (official docs / papers / vendor wikis). Check each URL resolves; include "Accessed 2026-12-30". |

---

## 2. Timing and alignment rules

- Each session is **105 minutes** (fits 90–120 min slots), including a 10-minute break
  (Session 1 break typically around 0:45–0:55; state it explicitly).
- The same per-slide timestamps must appear in: script slide headings and slide speaker
  notes. They must run contiguously from `0:00` to `1:45:00` (break gap allowed).
- **Slide numbering**: script Slide N must be the Nth slide of the deck (front matter is
  not a slide). Verify counts programmatically.
- Instructor-guide slide references must match the actual decks.
- Every lesson objective must be taught, practised, and assessed (quiz/assignment).

---

## 3. Technical content rules

- Original prose. Cite sources for facts; never copy paragraphs from references or
  existing weeks. You may adapt existing course datasets/code (they are ours) but
  rewrite structure and text for the two-session format.
- Every numeric claim must be executed, derived in text, or cited. Label machine-dependent
  timings. Never claim a result you did not run.
- Use clear units (MB = 10^6 B, MiB = 2^20 B; state "percentage points").
- Board/toolchain content (Weeks 9–12): verify commands against official Sipeed /
  Sophgo / TPU-MLIR / Ultralytics / Label Studio docs; distinguish "run and verified on
  laptop" from "requires LicheeRV Nano / TPU-MLIR toolchain". Never invent command flags
  or outputs.
- Hardware facts: SG2002 has a pin-selectable 1 GHz RISC-V C906 or Arm Cortex-A53 big
  core, 700 MHz C906 coprocessor, 1 TOPS INT8 NPU, 256 MiB DDR3 SiP (vendor label
  "256 MB"); beta PCB rev 70405 is limited to 0.5 TOPS. TPU-MLIR's SG2002 path is the
  CV18xx path (`--processor cv181x`), producing `.cvimodel`, run by `cviruntime`
  (`CVI_NN_*` API); calibration is symmetric INT8 from an image folder (~100–1,000 images).
- No secrets, credentials, or personal/absolute paths in shipped text, notebooks,
  outputs, or metadata.

---

## 4. Execution and export environment

Use the universal Python environment:
- Python: `/tmp/course_venv/bin/python` (Python 3.12; torch 2.13.0, torchvision 0.28.0,
  scikit-learn 1.9.0, pandas 3.0.5, numpy 1.26.4, matplotlib 3.10.9, seaborn 0.13.2,
  onnx 1.17.0, onnxruntime 1.20.1, opencv 4.6.0, Pillow 10.2.0, nbformat, nbclient,
  ipykernel). System CUDA GPU is available.
- Jupyter kernel name: `coursevenv` (run nbclient with `/tmp/course_venv/bin/python`).
- Existing MNIST data (torchvision layout) at
  `/home/mechine/projects/from_scratch_to_edge_ai/week5/data`; for large datasets prefer
  `torchvision` download into the module's own `demos/data/` or a helper that uses a
  repo-local path if present, else downloads. Never modify files outside your module.

Execute notebooks from their own directory via nbclient and save outputs back to the
`.ipynb` (demo and solution notebooks). Student exercise notebooks must have zero outputs
and `execution_count: null`. Delete `__pycache__` / `.ipynb_checkpoints` when done.

Slide export (from your `slides/` directory; marp-cli 4.2.3 via npx):

```bash
npx --yes @marp-team/marp-cli@4.2.3 --no-stdin session-1.md --html --allow-local-files -o export/session-1.html
npx --yes @marp-team/marp-cli@4.2.3 --no-stdin session-2.md --html --allow-local-files -o export/session-2.html
python3 embed_images.py export/session-1.html export/session-2.html
npx --yes @marp-team/marp-cli@4.2.3 --no-stdin session-1.md --pptx --allow-local-files -o export/session-1.pptx
npx --yes @marp-team/marp-cli@4.2.3 --no-stdin session-2.md --pptx --allow-local-files -o export/session-2.pptx
```

Verify: HTML `<section>` count equals slide count; images embedded as `data:image`;
PPTX valid zip with matching slide and notes-slide counts.

---

## 5. Final report from you

Report: files written, slide counts and export sizes, demo/solution notebook runtimes
and key verified outputs, quiz/rubric totals, any unverified board/toolchain steps,
and any issues or decisions the Course Director should know. Do not edit other modules,
shared course docs, or the review folder; do not publish, deploy, or commit.
