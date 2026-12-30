# Week 12 slides — Marp decks

Marp Markdown slide decks for **Week 12 — Final Project & Showcase**.

| File | What it is |
|---|---|
| `session-1.md` | Session 1 deck (24 slides): capstone studio — integration, evidence, documentation, rehearsal |
| `session-2.md` | Session 2 deck (20 slides): final showcase — live demos, peer review, reflection, roadmap |
| `theme.css` | Shared Marp theme `week08` (`/* @theme week08 */`), 16:9, light academic style |
| `.marprc.yml` | Marp CLI config: registers `theme.css` and enables inline HTML |
| `embed_images.py` | Inlines local PNG/SVG images into the exported HTML decks |
| `assets/` | Original SVG diagrams created for Week 12 (see below) |
| `export/` | Generated HTML and PPTX exports (Marp CLI 4.2.3) |

## View and edit

- **VS Code:** install the *Marp for VS Code* extension and open a deck; use
  *Open Preview to the Side* (`Ctrl+K V`). Add `theme.css` to the
  `markdown.marp.themes` workspace setting (or use the CLI preview below): the VS
  Code extension does not read `.marprc.yml`, and without the theme it falls back to
  the default Marp theme.
- **Marp CLI preview:** from this `slides/` folder:

  ```bash
  npx --yes @marp-team/marp-cli@4.2.3 --preview session-1.md
  ```

- **Speaker notes** are HTML comments at the end of every slide. They hold timing,
  teaching prompts, and answer guidance; Marp shows them in presenter view and
  includes them in the HTML and PPTX exports. Every slide has a note beginning
  `Speaker notes (start–end).` whose timestamps match the script headings in
  `../scripts/video-session-1.md` and `../scripts/video-session-2.md`.
- **Slide classes:** `lead` (title), `compact` (tighter body), `dense` (tighter
  tables), `figure-sm` / `figure-md` (narrower diagrams when text shares a slide).
  Session 1 uses `compact figure-sm` on diagram-heavy slides; Session 2 uses
  `compact` where bullet text is dense.
- **Timing:** both decks cover 105 minutes including a 10-minute break (Session 1
  break 0:45–0:55; Session 2 break 0:48–0:58). Session 2's live-demo blocks are
  activity slides and are not narrated minute-by-minute.

## Relative asset paths

All paths are relative to `slides/` (the location of the Markdown source):

| Asset | Path from `slides/` | Used by |
|---|---|---|
| Deployment pipeline (shared) | `../../../shared/diagrams/deployment-pipeline.svg` | `session-1.md` (slide 8) |
| Capstone milestones | `assets/capstone-milestones.svg` | `session-1.md` (slide 4) |
| Integration contract | `assets/integration-pipeline.svg` | `session-1.md` (slide 9) |
| Three evidence levels | `assets/evidence-levels.svg` | `session-1.md` (slide 11) |
| Demo fallback ladder | `assets/demo-fallback.svg` | `session-1.md` (slide 20) |
| Course arc | `assets/course-arc.svg` | `session-2.md` (slide 15) |

The five `assets/*.svg` diagrams are original to this module and match the Week 12
text: milestones 10 / 20 / 10 / 10, six integration stages, three evidence levels
(Week 9: 97.75% vs 97.80% on 2,000 images; cvimodel 111,984 B), the fallback ladder,
and the 12-week course arc. The deployment pipeline diagram is maintained in
`shared/diagrams/` and is shared with Week 8. If canonical numbers change, update
the diagram text in the same change.

## Export

Run from this `slides/` directory. Marp CLI 4.2.3 is invoked through `npx`.

```bash
cd modules/week-12-capstone-showcase/slides

# HTML (self-contained after the embed step below)
npx --yes @marp-team/marp-cli@4.2.3 --no-stdin session-1.md --html --allow-local-files -o export/session-1.html
npx --yes @marp-team/marp-cli@4.2.3 --no-stdin session-2.md --html --allow-local-files -o export/session-2.html

# Inline local images so the HTML files work from export/ and when shared
python3 embed_images.py export/session-1.html export/session-2.html

# PowerPoint (pre-rendered slides + speaker notes)
npx --yes @marp-team/marp-cli@4.2.3 --no-stdin session-1.md --pptx --allow-local-files -o export/session-1.pptx
npx --yes @marp-team/marp-cli@4.2.3 --no-stdin session-2.md --pptx --allow-local-files -o export/session-2.pptx
```

Notes:

- `.marprc.yml` is required because Marp CLI does not auto-load `theme.css` from the
  same directory. It sets `themeSet: ./theme.css` (so `theme: week08` resolves) and
  `html: true`.
- `--no-stdin` avoids waiting for input in non-interactive shells. `--allow-local-files`
  lets the browser-based PPTX conversion read the local diagrams; Marp prints a
  security warning, which is expected for trusted local Markdown.
- **HTML images:** Marp CLI keeps `<img src>` relative to the Markdown source. Because
  the HTML files live in `export/`, `embed_images.py` rewrites each local image to a
  base64 `data:` URI. It is safe to run again.
- **PPTX images:** Marp rasterizes slides at 2× into `ppt/media/`; speaker notes go
  into `ppt/notesSlides/`. Slide text is not editable in the default PPTX export.
- **PDF:** `--pdf` can be used with the same flags, but browser PDF printing can be
  slow in restricted sandboxes, so PDF is not part of the standard export set.

## Quick checks after exporting

```bash
# Slide counts and speaker notes in the sources
grep -c '^---$' session-1.md session-2.md    # 25 and 21 (includes 2 front-matter fences)
grep -c 'Speaker notes' session-1.md session-2.md   # 24 and 20

# HTML: section counts and embedded images
grep -o '<section[ >]' export/session-1.html | wc -l   # 24
grep -o '<section[ >]' export/session-2.html | wc -l   # 20
grep -o '<img[^>]*src="data:image' export/session-1.html | wc -l   # 5
grep -o '<img[^>]*src="data:image' export/session-2.html | wc -l   # 1

# PPTX: valid zip with matching slides and notes
unzip -l export/session-1.pptx | grep -E 'ppt/slides/slide|notesSlides/'
unzip -l export/session-2.pptx | grep -E 'ppt/slides/slide|notesSlides/'
```

## Canonical numbers

Every numeric claim in these decks comes from the Week 9 verified record, the Week 12
executed demos, or the course documents, which are the same values used in the
lessons, instructor guide, and quiz:

- **SG2002:** 1 TOPS INT8 NPU, BF16 support; 256 MiB shared (vendor label "256 MB");
  pin-selectable 1 GHz RISC-V C906 or Arm Cortex-A53 big core; 700 MHz C906
  coprocessor; beta PCB revision 70405 limited to 0.5 TOPS.
- **Week 9 verified (host + TPU simulator, not board):** ONNX 425,503 B; INT8
  `.cvimodel` 111,984 B; BF16 217,624 B; 97.75% vs 97.80% on 2,000 MNIST test images
  (−0.05 pp); input int8 1×1×28×28 qscale 0.022216; output fp32 `logits_Gemm_f32`
  1×10; mean/scale `(p − 33.3285) × 0.012728233`.
- **Demo 2 synthetic log (not board):** mean 19.489 ms, P50 19.279, P95 19.995,
  P99 25.081; FPS 51.31; end-to-end mean 24.818, P95 25.877, P99 30.526, max 34.002;
  FPS 40.29; memory 61.1/65.3/66.9 MiB (26.1% of 256 MiB); temperature 42.2 → 60.2 °C
  (+18.0, max 60.6); soak 600 s; 20 warm-up + 300 timed; 3 samples above P99.
- **Demo 1 host run:** 10/10 checks; parity 2.384 × 10⁻⁷; negative control 236.382;
  label 7, confidence 0.9722; host mean latency 0.0230 ms (machine-dependent).
- **Course:** 50 capstone points = 10 + 20 + 10 + 10; demo 5 min (300 s) + 3 min Q&A;
  demo beats 30 + 45 + 120 + 60 + 45 s.
