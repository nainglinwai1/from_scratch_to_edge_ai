# Week 9 slides — Marp decks

Marp Markdown slide decks for **Week 9 — Compiling for the SG2002 NPU with TPU-MLIR**.

| File | What it is |
|---|---|
| `session-1.md` | Session 1 deck (26 slides): why an NPU needs a compiler, the CV181x pipeline, artifacts, toolchain, failure modes |
| `session-2.md` | Session 2 deck (24 slides): the TPU-MLIR lab, artifact interpretation, simulator evaluation, Week 10 plan, assignment |
| `theme.css` | Shared Marp theme `week08` (`/* @theme week08 */`), 16:9, light academic style |
| `.marprc.yml` | Marp CLI config: registers `theme.css` and enables inline HTML |
| `embed_images.py` | Inlines local PNG/SVG images into the exported HTML decks as data URIs |
| `figures/` | Week 9 diagrams: `deployment-pipeline.svg` (shared course diagram), `compiler-lowering.svg`, `tpu-mlir-pipeline.svg` |
| `export/` | Generated HTML and PPTX exports (built with Marp CLI 4.2.3) |

## View and edit

- **VS Code:** install the *Marp for VS Code* extension and open a deck; use
  *Open Preview to the Side* (`Ctrl+K V`). Add `theme.css` to the
  `markdown.marp.themes` workspace setting (or use the CLI preview below):
  the VS Code extension does not read `.marprc.yml`, and without the theme it
  falls back to the default Marp theme.
- **Marp CLI preview:** from this `slides/` folder:

  ```bash
  npx --yes @marp-team/marp-cli@4.2.3 --preview session-1.md
  ```

- **Speaker notes** are HTML comments at the end of every slide. They hold
  timing, teaching prompts, and answer guidance; Marp shows them in presenter
  view, and they are included in the HTML and PPTX exports. Every note begins
  `Speaker notes (start–end).` with the same timestamps as
  `scripts/video-session-N.md`.
- **Slide classes** (set with `<!-- _class: ... -->` before the heading):
  `lead` (title slide), `dense` (tighter tables), `compact` (tighter body for a
  few content-heavy slides), `code-sm` (denser code block), `figure-md` /
  `figure-sm` (slightly narrower diagram when text shares the slide).
- **Theme tokens** live at the top of `theme.css`: background `#f8fafc`, ink
  `#0f172a`, blue `#2563eb`, teal `#0d9488`, amber `#d97706`, body 28px,
  code on dark `#0f172a` with a teal accent bar, blue table headers, and a
  styled title slide. Code blocks wrap and scroll safely; backgrounds are
  marked `print-color-adjust: exact`.
- Keep each slide focused: title slide, then one heading (`##`) per slide.
  `session-1.md` has 26 slides and `session-2.md` has 24 slides, within the
  22–27 target.

## Relative asset paths

All paths are relative to `slides/` (the location of the Markdown source):

| Asset | Path from `slides/` | Used by |
|---|---|---|
| Deployment pipeline diagram | `figures/deployment-pipeline.svg` | `session-1.md` (slide 2) |
| Compiler lowering diagram | `figures/compiler-lowering.svg` | `session-1.md` (slide 5) |
| TPU-MLIR pipeline diagram | `figures/tpu-mlir-pipeline.svg` | `session-1.md` (slide 8), `session-2.md` (slide 2) |
| Size comparison chart | `../demos/artifacts/figures/size_comparison.png` | `session-1.md` (slide 19), `session-2.md` (slide 18) |
| Preprocessing histogram | `../demos/artifacts/figures/preprocessing_histogram.png` | `session-2.md` (slide 6) |
| Calibration image grid | `../demos/artifacts/figures/calib_grid.png` | `session-2.md` (slide 7) |

`figures/deployment-pipeline.svg` is copied from
`shared/diagrams/deployment-pipeline.svg`. The three PNG charts are generated
by `demos/week09_demo_1_onnx_to_mlir_artifacts.ipynb`; re-run that notebook if
the reference artifacts change. The diagrams and charts match the canonical
numbers in `demos/artifacts/tpu_mlir/tpu_mlir_results.json`
(`425,503 -> 111,984 B = 3.80x`, `217,624 B`, `97.80% / 97.75% / 97.75%`,
`-0.05 pp`, `99.5% vs 94.5%`). If the reference run changes, update the JSON,
Demo 1 figures, and slides together.

## Export

Run from this `slides/` directory. Marp CLI 4.2.3 is invoked through `npx`.

```bash
cd modules/week-09-tpu-mlir-compilation/slides

# HTML (self-contained after the embed step below)
npx --yes @marp-team/marp-cli@4.2.3 --no-stdin session-1.md --html --allow-local-files -o export/session-1.html
npx --yes @marp-team/marp-cli@4.2.3 --no-stdin session-2.md --html --allow-local-files -o export/session-2.html

# PowerPoint (pre-rendered slides + speaker notes)
npx --yes @marp-team/marp-cli@4.2.3 --no-stdin session-1.md --pptx --allow-local-files -o export/session-1.pptx
npx --yes @marp-team/marp-cli@4.2.3 --no-stdin session-2.md --pptx --allow-local-files -o export/session-2.pptx

# Inline local images so the HTML files work from export/ and when shared
python3 embed_images.py export/session-1.html export/session-2.html
```

Notes:

- `.marprc.yml` is required because Marp CLI does not auto-load `theme.css`
  from the same directory. It sets `themeSet: ./theme.css` (so `theme: week08`
  resolves) and `html: true` (for the small `<p class="note">` lines).
- `--no-stdin` keeps non-interactive shells and CI from waiting for input.
- `--allow-local-files` is required for the browser-based PPTX conversion to
  read the diagrams and charts. Marp prints a security warning when it is
  enabled; that is expected for this trusted, local Markdown.
- **HTML images:** Marp CLI keeps `<img src>` relative to the Markdown source.
  Because the HTML files live in `export/`, that would break the image links.
  `embed_images.py` replaces each local `<img src>` with a base64 `data:` URI,
  making the HTML self-contained; it is safe to run again.
- **PPTX images:** Marp rasterizes each slide at 2× into `ppt/media/`, so the
  diagrams and charts are visible in PowerPoint; speaker notes land in
  `ppt/notesSlides/`. Slide text is not editable in the default PPTX export.
- **PDF:** `--pdf` can be used with the same flags, but browser PDF printing
  can be slow or hang in restricted sandboxes, so PDF is not part of the
  standard export set here.

## Quick checks after exporting

```bash
# Slide counts and speaker notes in the sources
grep -c 'Speaker notes' session-1.md session-2.md        # 26, 24
grep -c '^---$' session-1.md session-2.md                # 27, 25 (includes front matter)

# HTML: section count and embedded images
python3 - <<'PY'
import re
from pathlib import Path
for name in ("session-1", "session-2"):
    html = Path(f"export/{name}.html").read_text()
    imgs = re.findall(r'<img[^>]*src="([^"]+)"', html)
    print(name, "sections:", html.count("<section"),
          "images:", len(imgs),
          "embedded:", sum(s.startswith("data:image") for s in imgs))
PY

# PPTX: valid zip with per-slide media and notes
unzip -l export/session-1.pptx | grep -E 'ppt/media/|notesSlides/'
unzip -l export/session-2.pptx | grep -E 'ppt/media/|notesSlides/'
```

Expected: 26 sections in `session-1.html`, 24 in `session-2.html`; four
embedded images in each; 26 slides and 26 notes slides in `session-1.pptx`, 24
and 24 in `session-2.pptx`.

## Canonical numbers

Every numeric claim in both decks comes from
`../demos/artifacts/tpu_mlir/tpu_mlir_results.json` and the Week 9 lessons/
instructor guide: ONNX 425,503 B; INT8 cvimodel 111,984 B (3.80× smaller);
BF16 cvimodel 217,624 B (1.94× larger than INT8; 1.96× smaller than FP32
ONNX); ORT static QDQ 116,881 B (4,897 B larger than the cvimodel); raw INT8
weights 105,866 B (+6,118 B overhead); 7/7 layers PASSED (2 EQUAL, 5 CLOSE);
calibration 100 of 120 images, 796 B table, 8 ops, input threshold 2.8214865;
gates INT8 cos 0.999923 / euc 0.982147 / SQNR 35.12 dB, BF16 0.999997 /
0.995985; simulator accuracy 97.80% (1,956/2,000), 97.75% (1,955/2,000),
97.75% (1,955/2,000); extra errors index 950 (INT8) and 1364 (BF16);
ablation 99.5% vs 94.5% (5.0 pp); single-image max logit diff 0.203 (INT8),
0.056 (BF16); wrong scale 17,415.73 / 137.13; wrong processor 111,720 B /
`cv183x`; noise calibration 97.35%; uppercase `.JPG` `AssertionError`. All
accuracy numbers are host-side compiler/simulator results; no on-board
latency is claimed.
