#!/usr/bin/env python3
"""Build the static course portal for From Scratch to Edge AI.

Published on GitHub Pages at https://nainglinwai1.github.io/from_scratch_to_edge_ai/

Run from anywhere:
    python3 new_course/site/build_site.py

Writes new_course/site/index.html and new_course/site/README.md.
All links are relative to new_course/site/. Missing targets are skipped and reported.
"""
from __future__ import annotations

import html
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
SITE = ROOT / "site"

MODULES = [
    dict(
        n=1, slug="week-01-python-foundations", title="Python Foundations",
        s1="Syntax, variables, data types, numbers, casting, operators, strings.",
        s2="Lists, dictionaries, conditions, loops, functions; sensor-reading mini-project.",
        review="week-01-quality-review.md", status="Approved",
    ),
    dict(
        n=2, slug="week-02-data-analysis", title="Data Analysis with NumPy, Pandas & Matplotlib",
        s1="NumPy arrays and Pandas DataFrames: loading, cleaning, filtering, aggregation.",
        s2="Matplotlib visualization and an end-to-end sensor-data mini-project.",
        review="week-02-quality-review.md", status="Approved",
    ),
    dict(
        n=3, slug="week-03-classical-machine-learning", title="Classical Machine Learning with scikit-learn",
        s1="ML concepts, data preparation, split-first workflow, logistic regression, KNN, trees, linear regression.",
        s2="Evaluation metrics, over/underfitting, validation and an end-to-end ML project.",
        review="week-03-quality-review.md", status="Approved",
    ),
    dict(
        n=4, slug="week-04-neural-networks-from-scratch", title="Neural Networks from Scratch",
        s1="Neurons, activation functions, forward propagation and shape tracking.",
        s2="Loss, backpropagation, gradient descent and a NumPy network trained from scratch.",
        review="week-04-quality-review.md", status="Approved",
    ),
    dict(
        n=5, slug="week-05-deep-learning-with-pytorch", title="Deep Learning with PyTorch",
        s1="Tensors, CPU/GPU, reshaping, autograd and nn.Module.",
        s2="Data loaders, training/evaluation loops, MNIST classifier, save/load and inference.",
        review="week-05-quality-review.md", status="Approved",
    ),
    dict(
        n=6, slug="week-06-computer-vision-cnns", title="Computer Vision & CNNs",
        s1="Images as arrays, convolution, stride/padding, pooling, CNN architecture and output sizes.",
        s2="Build, train and evaluate a 666,538-parameter CIFAR-10 CNN: confusion matrix, error analysis, feature maps.",
        review="week-06-quality-review.md", status="Approved",
    ),
    dict(
        n=7, slug="week-07-edge-ai-foundations", title="Edge AI & Hardware Foundations",
        s1="Cloud vs edge, constraints, CPU/GPU/NPU, SG2002 and LicheeRV Nano architecture.",
        s2="Deployment pipeline, memory/compute/latency budgeting, optimization levers overview, capstone brief.",
        review="week-07-quality-review.md", status="Approved",
    ),
    dict(
        n=8, slug="week-08-model-optimization", title="Model Optimization in Practice",
        s1="Measuring size/FLOPs/latency/accuracy; pruning, distillation, resolution scaling; quantization math.",
        s2="Lab: PyTorch → ONNX export & validation; dynamic/static INT8 quantization; full-test benchmark.",
        review="week-08-quality-review.md", status="Approved",
    ),
    dict(
        n=9, slug="week-09-tpu-mlir-compilation", title="Compiling for the SG2002 NPU with TPU-MLIR",
        s1="ONNX → MLIR, preprocessing semantics, symmetric INT8 calibration, model_deploy, simulator validation, toolchain setup.",
        s2="Lab: compile TinyCNN to INT8/BF16 .cvimodel, evaluate 2,000 images, diagnose calibration and operator failures.",
        review="week-09-quality-review.md", status="Approved",
    ),
    dict(
        n=10, slug="week-10-licheerv-nano-inference", title="Running Inference on the LicheeRV Nano",
        s1="Board bring-up, OS/SSH, cviruntime C API lifecycle, first NPU inference and latency benchmarking.",
        s2="Camera → NPU pipeline, preprocessing parity, postprocessing, profiling and thermal/soak checks.",
        review="week-10-quality-review.md", status="Approved",
    ),
    dict(
        n=11, slug="week-11-custom-edge-vision-yolo", title="Custom Edge Vision App: Data → YOLO → NPU",
        s1="Problem framing, Label Studio annotation, YOLO dataset conversion, fine-tuning and detection metrics.",
        s2="ONNX export and audit, TPU-MLIR/LicheeRV Nano deployment, resolution and threshold trade-offs.",
        review="week-11-quality-review.md", status="Approved",
    ),
    dict(
        n=12, slug="week-12-capstone-showcase", title="Final Project & Showcase",
        s1="Capstone studio: integration checks, benchmark evidence, documentation, demo rehearsal and fallback plans.",
        s2="Live demos, peer review, rubric assessment, course reflection and next-step roadmap.",
        review="week-12-quality-review.md", status="Approved",
    ),
]

OUTCOMES = [
    "Write Python programs and analyze data with NumPy, Pandas and Matplotlib.",
    "Prepare data and train/evaluate classical machine-learning models with scikit-learn.",
    "Explain neural networks and implement them from scratch in NumPy and PyTorch.",
    "Build, train and evaluate convolutional neural networks for image classification.",
    "Explain edge AI constraints, NPU architecture and optimization techniques.",
    "Export a PyTorch model to ONNX and compile it to INT8 .cvimodel with TPU-MLIR.",
    "Deploy and benchmark an INT8 model on the LicheeRV Nano with camera input and output.",
    "Plan, build, document and present an end-to-end edge AI capstone project.",
]

DOCS = [
    ("Syllabus", "docs/syllabus.md"),
    ("Assessment plan", "docs/assessment-plan.md"),
    ("Setup guide", "docs/setup-guide.md"),
    ("Style guide", "docs/style-guide.md"),
    ("Module production brief", "docs/module-production-brief.md"),
]

CAPSTONE_LINKS = [
    ("Capstone overview", "capstone/README.md"),
    ("Project brief", "capstone/project-brief.md"),
    ("Hardware BOM", "capstone/hardware-bom.md"),
    ("Milestones", "capstone/milestones.md"),
    ("Capstone rubric (50 pts)", "capstone/rubric.md"),
    ("Report template", "capstone/report-template.md"),
    ("Model card template", "capstone/model-card-template.md"),
    ("Dataset card template", "capstone/dataset-card-template.md"),
    ("Conversion log template", "capstone/conversion-log-template.md"),
    ("Benchmark log template", "capstone/benchmark-log-template.csv"),
    ("Demo day guide", "capstone/demo-day-guide.md"),
    ("Peer review form", "capstone/peer-review-form.md"),
    ("Starter code", "capstone/starter-code/README.md"),
]

ALL_EXIST = ROOT


def H(s: str) -> str:
    return html.escape(s, quote=True)


def link_if(label: str, target: str, cls: str = "pill") -> str:
    path = SITE / target
    if not path.exists():
        return ""
    return f'<a class="{cls}" href="{H(target)}">{H(label)}</a>'


def build() -> None:
    missing: list[str] = []
    cards = []
    for m in MODULES:
        base = f"../modules/{m['slug']}/"
        links = [
            link_if("Slides S1", base + "slides/export/session-1.html", "pill primary"),
            link_if("Slides S2", base + "slides/export/session-2.html", "pill primary"),
            link_if("Module README", base + "README.md"),
            link_if("Lessons", base + "lessons/session-1.md"),
            link_if("Lab / Lessons 2", base + "lessons/session-2.md"),
            link_if("Instructor guide", base + "instructor-guide.md"),
            link_if("Demos", base + "demos/README.md"),
            link_if("Exercises", base + "exercises/README.md"),
            link_if("Quiz", base + "quiz/quiz.md"),
            link_if("Assignment", base + "assignment/assignment.md"),
            link_if("References", base + "references.md"),
            link_if("Review report", "../review/" + m["review"], "pill review"),
        ]
        links_html = "\n".join(x for x in links if x)
        # report missing primary links
        for rel in [base + "slides/export/session-1.html", base + "slides/export/session-2.html",
                    base + "README.md", base + "lessons/session-1.md", base + "lessons/session-2.md",
                    base + "instructor-guide.md", base + "quiz/quiz.md", base + "assignment/assignment.md",
                    "../review/" + m["review"]]:
            if not (SITE / rel).exists():
                missing.append(rel)
        cards.append(f"""
        <article class="card" id="week-{m['n']:02d}">
          <div class="card-head">
            <span class="weeknum">Week {m['n']:02d}</span>
            <span class="status">{H(m['status'])}</span>
          </div>
          <h3>{H(m['title'])}</h3>
          <p class="sess"><span class="tag">Session 1</span> {H(m['s1'])}</p>
          <p class="sess"><span class="tag">Session 2</span> {H(m['s2'])}</p>
          <div class="links">{links_html}</div>
        </article>""")

    outcomes_html = "\n".join(f"<li>{H(o)}</li>" for o in OUTCOMES)
    docs_html = "\n".join(link_if(k, v, "pill") for k, v in DOCS)
    capstone_html = "\n".join(link_if(k, v, "pill") for k, v in CAPSTONE_LINKS)
    reviews_rows = "\n".join(
        f'<tr><td>Week {m["n"]:02d}</td><td>{H(m["title"])}</td>'
        f'<td><span class="status ok">{H(m["status"])}</span></td>'
        f'<td>{link_if("Review report", "../review/" + m["review"], "pill review")}</td></tr>'
        for m in MODULES
    )
    nav_links = "\n".join(
        f'<a href="#week-{m["n"]:02d}">W{m["n"]:02d}</a>' for m in MODULES
    )

    page = f"""<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>From Scratch to Edge AI · Course Portal</title>
<style>
  :root {{
    --bg: #f6f8fb; --surface: #ffffff; --ink: #0f172a; --muted: #475569;
    --line: #dbe3ee; --accent: #1d4ed8; --teal: #0f766e; --amber: #b45309;
    --chip: #eef2ff; --ok-bg: #dcfce7; --ok-ink: #166534;
  }}
  * {{ box-sizing: border-box; }}
  html {{ scroll-behavior: smooth; }}
  body {{ margin: 0; background: var(--bg); color: var(--ink);
    font-family: system-ui, -apple-system, "Segoe UI", Roboto, Helvetica, Arial, sans-serif;
    line-height: 1.55; }}
  a {{ color: var(--accent); text-underline-offset: 2px; }}
  a:focus-visible {{ outline: 3px solid #93c5fd; outline-offset: 2px; border-radius: 4px; }}
  .wrap {{ max-width: 1180px; margin: 0 auto; padding: 0 20px; }}
  header.hero {{ background: linear-gradient(135deg, #0b1b3a 0%, #123a6b 55%, #0f766e 100%);
    color: #f8fafc; padding: 44px 0 34px; }}
  .eyebrow {{ text-transform: uppercase; letter-spacing: .12em; font-size: 13px;
    font-weight: 700; color: #a5f3fc; margin: 0 0 10px; }}
  h1 {{ font-size: clamp(30px, 4.5vw, 48px); line-height: 1.1; margin: 0 0 12px; }}
  .lead {{ font-size: 18px; max-width: 820px; color: #e2e8f0; margin: 0 0 22px; }}
  .stats {{ display: grid; grid-template-columns: repeat(auto-fit, minmax(150px, 1fr));
    gap: 12px; margin: 24px 0 18px; }}
  .stat {{ background: rgba(255,255,255,.10); border: 1px solid rgba(255,255,255,.18);
    border-radius: 12px; padding: 12px 14px; }}
  .stat b {{ display: block; font-size: 22px; }}
  .stat span {{ font-size: 13px; color: #cbd5e1; }}
  .notice {{ background: #fff7ed; border: 1px solid #fdba74; color: #7c2d12;
    border-radius: 10px; padding: 10px 14px; font-size: 14px; max-width: 900px; }}
  nav.toc {{ position: sticky; top: 0; z-index: 5; background: rgba(246,248,251,.95);
    backdrop-filter: blur(6px); border-bottom: 1px solid var(--line); }}
  nav.toc .wrap {{ display: flex; flex-wrap: wrap; gap: 6px 14px; padding: 10px 20px;
    align-items: center; font-size: 14px; }}
  nav.toc a {{ text-decoration: none; color: var(--muted); font-weight: 600; }}
  nav.toc a:hover {{ color: var(--accent); }}
  main {{ padding: 28px 0 50px; }}
  section {{ margin: 0 0 40px; }}
  h2 {{ font-size: 26px; margin: 0 0 6px; }}
  .section-sub {{ color: var(--muted); margin: 0 0 18px; }}
  .outcomes {{ display: grid; grid-template-columns: repeat(auto-fit, minmax(260px, 1fr));
    gap: 12px; padding: 0; margin: 0; list-style: none; counter-reset: co; }}
  .outcomes li {{ background: var(--surface); border: 1px solid var(--line);
    border-radius: 12px; padding: 14px 16px 14px 48px; position: relative; }}
  .outcomes li::before {{ counter-increment: co; content: "CO" counter(co);
    position: absolute; left: 14px; top: 14px; font-size: 12px; font-weight: 800;
    color: var(--teal); background: #ccfbf1; border-radius: 6px; padding: 2px 6px; }}
  .grid {{ display: grid; grid-template-columns: repeat(auto-fit, minmax(330px, 1fr)); gap: 16px; }}
  .card {{ background: var(--surface); border: 1px solid var(--line); border-radius: 16px;
    padding: 18px 18px 14px; box-shadow: 0 1px 2px rgba(15,23,42,.04); }}
  .card-head {{ display: flex; justify-content: space-between; align-items: center; gap: 10px; }}
  .weeknum {{ font-size: 13px; font-weight: 800; letter-spacing: .06em; color: var(--accent);
    text-transform: uppercase; }}
  .status {{ font-size: 12px; font-weight: 700; border-radius: 999px; padding: 3px 9px;
    background: var(--ok-bg); color: var(--ok-ink); }}
  .status.ok {{ background: var(--ok-bg); color: var(--ok-ink); }}
  .card h3 {{ font-size: 19px; margin: 8px 0 10px; line-height: 1.3; }}
  .sess {{ margin: 0 0 8px; font-size: 14px; color: #1e293b; }}
  .tag {{ display: inline-block; font-size: 11px; font-weight: 800; letter-spacing: .04em;
    text-transform: uppercase; color: var(--teal); background: #ccfbf1;
    border-radius: 6px; padding: 2px 6px; margin-right: 4px; }}
  .links {{ display: flex; flex-wrap: wrap; gap: 6px; margin-top: 12px; }}
  .pill {{ display: inline-block; font-size: 12.5px; text-decoration: none; padding: 4px 9px;
    border-radius: 999px; border: 1px solid var(--line); color: #1e293b; background: #f8fafc; }}
  .pill:hover {{ border-color: #93c5fd; background: #eff6ff; }}
  .pill.primary {{ background: var(--chip); border-color: #c7d2fe; color: #1e3a8a; font-weight: 700; }}
  .pill.review {{ background: #f0fdf4; border-color: #bbf7d0; color: var(--ok-ink); }}
  .panel {{ background: var(--surface); border: 1px solid var(--line); border-radius: 16px;
    padding: 20px; }}
  table {{ width: 100%; border-collapse: collapse; font-size: 14px; }}
  th, td {{ text-align: left; padding: 9px 10px; border-bottom: 1px solid var(--line); vertical-align: top; }}
  th {{ font-size: 12px; text-transform: uppercase; letter-spacing: .05em; color: var(--muted); }}
  .muted {{ color: var(--muted); }}
  .pill-list {{ display: flex; flex-wrap: wrap; gap: 7px; }}
  footer {{ border-top: 1px solid var(--line); color: var(--muted); font-size: 13px;
    padding: 18px 0 30px; }}
  @media (max-width: 560px) {{
    .wrap {{ padding: 0 16px; }}
    header.hero {{ padding: 30px 0 24px; }}
    .grid {{ grid-template-columns: 1fr; }}
  }}
</style>
</head>
<body>
<header class="hero">
  <div class="wrap">
    <p class="eyebrow">From Scratch to Edge AI · 12-week course · English</p>
    <h1>From Python basics to a working edge-AI application</h1>
    <p class="lead">A hands-on course for university students and hobbyists. Two sessions a week take
    learners from their first Python program through data analysis, machine learning, neural
    networks and CNNs to model optimization, TPU-MLIR compilation and a final vision project on the
    LicheeRV Nano (SG2002 NPU).</p>
    <div class="stats">
      <div class="stat"><b>12</b><span>weekly modules</span></div>
      <div class="stat"><b>24</b><span>sessions × 105 min</span></div>
      <div class="stat"><b>≈42 h</b><span>contact time</span></div>
      <div class="stat"><b>1 TOPS</b><span>LicheeRV Nano INT8 NPU final project</span></div>
    </div>
    <p class="notice"><strong>Course portal.</strong> Every module was produced to the same
    contract and independently reviewed. Published on GitHub Pages; source files and review
    reports live in the GitHub repository.</p>
  </div>
</header>

<nav class="toc" aria-label="Course sections">
  <div class="wrap">
    <a href="#outcomes">Outcomes</a>
    <a href="#modules">Weekly modules</a>
    <a href="#capstone">Final project</a>
    <a href="#assessment">Assessment</a>
    <a href="#docs">Docs &amp; reviews</a>
    <span class="muted">Jump:</span>
    {nav_links}
  </div>
</nav>

<main class="wrap">
  <section id="outcomes">
    <h2>Course outcomes</h2>
    <p class="section-sub">By the end of the course, students can:</p>
    <ol class="outcomes">
      {outcomes_html}
    </ol>
  </section>

  <section id="modules">
    <h2>Weekly modules</h2>
    <p class="section-sub">Each week has two 105-minute sessions, written lessons, video scripts,
    Marp slide decks (HTML + PPTX exports), runnable demos, three exercises with solutions, a
    real-world case study, a 30-point quiz with answer key, a 20-point assignment and rubric
    (Week 12: 50-point capstone), and verified references.</p>
    <div class="grid">
      {''.join(cards)}
    </div>
  </section>

  <section id="capstone">
    <h2>Final project: LicheeRV Nano edge vision application</h2>
    <p class="section-sub">Students design, build and benchmark a camera-to-NPU application on the
    LicheeRV Nano (SG2002: pin-selectable 1 GHz RISC-V C906 / Arm Cortex-A53 big core, 700 MHz C906
    coprocessor, 1 TOPS INT8 NPU with BF16 support, 256 MiB DDR3 SiP — vendor label "256 MB").
    Board-only steps are clearly marked in Weeks 10–12; host-side labs and the verified TPU-MLIR
    compile flow (TinyCNN → 111,984 B INT8 .cvimodel) run on a laptop.</p>
    <div class="panel">
      <div class="pill-list">
        {capstone_html}
      </div>
    </div>
  </section>

  <section id="assessment">
    <h2>Assessment at a glance</h2>
    <div class="panel">
      <table>
        <thead><tr><th>Component</th><th>Weight</th><th>Notes</th></tr></thead>
        <tbody>
          <tr><td>Weekly quizzes</td><td>10%</td><td>30 points each: 10 MCQ, 5 short answer, 2 applied/calculation items</td></tr>
          <tr><td>Exercises &amp; participation</td><td>10%</td><td>Session checkpoints, exercise notebooks, exit tickets</td></tr>
          <tr><td>Module assignments</td><td>30%</td><td>Applied deliverables graded with rubrics; includes AI-use "Tools used" disclosure</td></tr>
          <tr><td>Final capstone</td><td>50%</td><td>Proposal &amp; checkpoints 10 · working artifact + benchmark 20 · report 10 · demo 10</td></tr>
        </tbody>
      </table>
      <p class="muted" style="margin:12px 0 0">Full policies: see <a href="../docs/assessment-plan.md">docs/assessment-plan.md</a>.</p>
    </div>
  </section>

  <section id="docs">
    <h2>Course documents</h2>
    <div class="pill-list" style="margin-bottom:18px">{docs_html}</div>

    <h2>Independent quality reviews</h2>
    <p class="section-sub">Each module was checked by a reviewer who did not author it:
    notebooks re-executed in isolation, calculations and quiz keys recomputed, slide/script
    alignment and exports verified, reference URLs checked, and findings remediated before sign-off.</p>
    <div class="panel">
      <table>
        <thead><tr><th>Week</th><th>Module</th><th>Status</th><th>Report</th></tr></thead>
        <tbody>
          {reviews_rows}
        </tbody>
      </table>
    </div>
  </section>
</main>

<footer>
  <div class="wrap">
    From Scratch to Edge AI · Prepared 30 December 2026 · Published on GitHub Pages · Source and reviews in the GitHub repository.
  </div>
</footer>
</body>
</html>
"""
    SITE.mkdir(exist_ok=True)
    (SITE / "index.html").write_text(page, encoding="utf-8")
    readme = """# Course portal

Published at https://nainglinwai1.github.io/from_scratch_to_edge_ai/ (GitHub Pages,
served from the repository's `main` branch root; the root `index.html` redirects here).
Open `index.html` in a browser, or serve this folder locally:

```bash
cd new_course/site
python3 -m http.server 8000
# then visit http://localhost:8000/
```

`index.html` is generated by `build_site.py`; it links relatively to module READMEs, slide
exports, lessons, quizzes, assignments, references, review reports and the capstone package.
Rebuild it with `python3 build_site.py` after editing course docs or statuses.
"""
    (SITE / "README.md").write_text(readme, encoding="utf-8")
    print(f"Wrote {SITE / 'index.html'} ({len(page):,} chars)")
    if missing:
        print("MISSING targets (links skipped/reported):")
        for m in missing:
            print("  -", m)
    else:
        print("All primary portal link targets exist.")


if __name__ == "__main__":
    build()
