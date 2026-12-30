# From Scratch to Edge AI

**A 12-week, hands-on AI course that takes beginners from Python basics to a working
edge-AI vision application on the LicheeRV Nano (SG2002 NPU).**

| Item | Detail |
|---|---|
| Audience | University students and hobbyists; beginner-friendly, no prior coding assumed |
| Language | English |
| Duration | 12 weeks · 2 sessions/week · 90–120 min per session (plans use 105 min; ≈42 contact hours) |
| Format | Live coding, short explanations, diagrams, guided labs, exercises, projects |
| Final project | Edge vision application deployed to the LicheeRV Nano (1 TOPS INT8 NPU, 256 MiB — vendor label "256 MB") |
| Status | **All 12 modules and the capstone package complete and independently reviewed (2026-12-30); published in the GitHub repository and on GitHub Pages — https://nainglinwai1.github.io/from_scratch_to_edge_ai/** |

---

## Course outcomes

By the end of the course, students can:

1. Write Python programs and analyze data with NumPy, Pandas, and Matplotlib.
2. Prepare data and train/evaluate classical machine-learning models with scikit-learn.
3. Explain neural networks and implement them from scratch in NumPy and in PyTorch.
4. Build, train, and evaluate convolutional neural networks for image classification.
5. Explain edge AI constraints, NPU architecture, and optimization techniques
   (quantization, pruning, distillation, resolution scaling).
6. Export a PyTorch model to ONNX and compile it to an INT8 `.cvimodel` with TPU-MLIR.
7. Deploy and benchmark an INT8 model on the LicheeRV Nano, integrating camera input
   and application output.
8. Plan, build, document, and present an end-to-end edge AI capstone project.

## Course map

| Phase | Weeks | Focus | Status |
|---|---|---|---|
| Foundations | 1–3 | Python, data analysis, classical ML | **Complete** — independent review closed (Weeks 1–3) |
| Deep learning | 4–6 | Neural nets from scratch, PyTorch, CNNs | **Complete** — independent review closed (Weeks 4–6) |
| Edge AI | 7–9 | Edge AI & hardware, model optimization, TPU-MLIR compilation | **Complete** — independent review closed (Weeks 7–9; Week 8 pilot) |
| Edge application & capstone | 10–12 | LicheeRV Nano inference, camera pipeline, custom YOLO app, final project | **Complete** — independent review closed (Weeks 10–12 + capstone package) |

See [`docs/syllabus.md`](docs/syllabus.md) for the session-by-session curriculum and
[`site/index.html`](site/index.html) for the course portal (generated from
`site/build_site.py`; published at https://nainglinwai1.github.io/from_scratch_to_edge_ai/).

## Repository layout

```
new_course/
├── README.md                  # this file
├── docs/
│   ├── syllabus.md            # complete 12-week curriculum
│   ├── assessment-plan.md     # grading, policies, integrity
│   ├── setup-guide.md         # software + LicheeRV Nano hardware preparation
│   ├── style-guide.md         # production standards
│   └── module-production-brief.md  # deliverable contract for module builds
├── shared/
│   ├── templates/             # module README template, quiz template
│   ├── diagrams/              # reusable original SVG diagrams
│   └── tools/check_module.py  # structural QA checker
├── modules/
│   ├── week-01-python-foundations/          # 12 module folders, each with the
│   ├── week-02-data-analysis/               # full deliverable set:
│   ├── week-03-classical-machine-learning/  # README, instructor-guide,
│   ├── week-04-neural-networks-from-scratch/ # lessons, scripts, slides,
│   ├── week-05-deep-learning-with-pytorch/  # demos, exercises + solutions,
│   ├── week-06-computer-vision-cnns/        # case study, quiz + key,
│   ├── week-07-edge-ai-foundations/         # assignment + rubric, references
│   ├── week-08-model-optimization/          # (approved pilot template)
│   ├── week-09-tpu-mlir-compilation/
│   ├── week-10-licheerv-nano-inference/
│   ├── week-11-custom-edge-vision-yolo/
│   └── week-12-capstone-showcase/
├── capstone/                  # Week 12 capstone package: brief, milestones,
│                              # rubric, templates, starter simulator/runner
├── review/
│   ├── quality-review-checklist.md
│   ├── reviewer-brief.md
│   └── week-01-quality-review.md … week-12-quality-review.md
├── promo/                     # ready-to-post launch copy + 1280×640 social card
└── site/
    ├── build_site.py          # regenerates the static course portal
    └── index.html             # course portal (published on GitHub Pages)
```

## Quick start

- **Portal:** open [`site/index.html`](site/index.html) in a browser for the course map,
  outcomes, assessment plan, and links to every module and review report.
- **Pilot module (Week 8):**

  ```bash
  cd modules/week-08-model-optimization
  python -m pip install -r requirements.txt
  jupyter lab demos/week08_demo_1_export_onnx.ipynb
  ```

  The demo uses a 105,866-parameter CNN (`TinyCNN`) on MNIST. A trained checkpoint and
  reference results ship with the module, so the demo runs in under a minute on CPU.
  See [`modules/week-08-model-optimization/README.md`](modules/week-08-model-optimization/README.md).
- **New students:** start with
  [`modules/week-01-python-foundations/README.md`](modules/week-01-python-foundations/README.md).

## Production workflow

1. **Curriculum approved** by the Course Director (12 weeks, 2 sessions/week, LicheeRV
   Nano final project).
2. **Pilot module** (Week 8) produced with the full deliverable set and checked by an
   independent Quality Reviewer.
3. **Course Director reviews and approves the pilot** — template and quality bar are
   then locked.
4. **Remaining modules produced in parallel** by role-based agents, each independently
   reviewed before acceptance; review findings remediated and residuals closed
   (2026-12-30).
5. **Nothing is published or deployed** without explicit approval from the Course Director.

## Team roles

| Role | Responsibility |
|---|---|
| Curriculum Architect | Course structure, outcomes, sequencing, assessment plan |
| AI Researcher | Source verification, fact-checking, annotated references |
| Instructional Designer | Lesson content, objectives alignment, pedagogy |
| Lesson Scriptwriter | Video recording scripts with timestamps and cues |
| AI Engineer | Demo notebooks, code, exercises, solutions, executed verification |
| Presentation Designer | Marp slide decks, theme, diagrams |
| Assessment Designer | Quizzes, answer keys, assignments, rubrics |
| Web Developer | Static course portal (`site/index.html`, generated by `site/build_site.py`; published at https://nainglinwai1.github.io/from_scratch_to_edge_ai/) |
| Quality Reviewer | Independent review of every module against the quality checklist |
