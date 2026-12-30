# Week 8 slides — Marp decks

Marp Markdown slide decks for **Week 8 — Model Optimization in Practice**.

| File | What it is |
|---|---|
| `session-1.md` | Session 1 deck (27 slides): thinking like an edge optimizer |
| `session-2.md` | Session 2 deck (23 slides): export, quantize, benchmark lab |
| `theme.css` | Shared Marp theme `week08` (`/* @theme week08 */`), 16:9, light academic style |
| `.marprc.yml` | Marp CLI config: registers `theme.css` and enables inline HTML |
| `embed_images.py` | Inlines local PNG/SVG images into the exported HTML decks |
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
  view, and they are included in the HTML and PPTX exports.
- **Slide classes** (set with `<!-- _class: ... -->` before the heading):
  `lead` (title slide), `dense` (tighter tables), `compact` (tighter body for
  a few content-heavy slides), `code-sm` (denser code block), `figure-md` /
  `figure-sm` (slightly narrower diagram when text shares the slide).
- **Theme tokens** live at the top of `theme.css`: background `#f8fafc`, ink
  `#0f172a`, blue `#2563eb`, teal `#0d9488`, amber `#d97706`, body 28px,
  code on dark `#0f172a` with a teal accent bar, blue table headers, and a
  styled title slide. Code blocks wrap and scroll safely; backgrounds are
  marked `print-color-adjust: exact`.
- Keep each slide focused: title slide, then one heading (`##`) per slide.
  `session-1.md` and `session-2.md` should stay within the 24–27 / 20–23
  slide targets.

## Relative asset paths

All paths are relative to `slides/` (the location of the Markdown source):

| Asset | Path from `slides/` | Used by |
|---|---|---|
| Quantization mapping diagram | `../../../shared/diagrams/quantization-mapping.svg` | `session-1.md` |
| Deployment pipeline diagram | `../../../shared/diagrams/deployment-pipeline.svg` | `session-2.md` |
| Benchmark chart | `../demos/artifacts/benchmark_chart.png` | `session-2.md` |
| Optimization workflow diagram | `../../../shared/diagrams/optimization-workflow.svg` | `session-2.md` |

All three diagrams are maintained in `shared/diagrams/` and match the canonical
numbers in `demos/artifacts/benchmark_results.json` (`98.49% · 425,503 B`,
`113,843 / 116,881 B`, `98.44% · 0.0236 ms`, `max |diff| 1.371e-6`). If the
reference run changes, update the shared files so lessons and slides stay in sync.

## Export

Run from this `slides/` directory. Marp CLI 4.2.3 is invoked through `npx`.

```bash
cd modules/week-08-model-optimization/slides

# HTML (self-contained after the embed step below)
npx --yes @marp-team/marp-cli@4.2.3 session-1.md --html --allow-local-files -o export/session-1.html
npx --yes @marp-team/marp-cli@4.2.3 session-2.md --html --allow-local-files -o export/session-2.html

# PowerPoint (pre-rendered slides + speaker notes)
npx --yes @marp-team/marp-cli@4.2.3 session-1.md --pptx --allow-local-files -o export/session-1.pptx
npx --yes @marp-team/marp-cli@4.2.3 session-2.md --pptx --allow-local-files -o export/session-2.pptx

# Inline local images so the HTML files work from export/ and when shared
python3 embed_images.py export/session-1.html export/session-2.html
```

Notes:

- `.marprc.yml` is required because Marp CLI does not auto-load `theme.css`
  from the same directory. It sets `themeSet: ./theme.css` (so `theme: week08`
  resolves) and `html: true` (for the small `<p class="note">` lines).
- If you run Marp CLI in a non-interactive shell or CI, add `--no-stdin` so it
  does not wait for input; in an interactive terminal the commands above are
  sufficient.
- `--allow-local-files` is required for the browser-based PPTX conversion to
  read the shared diagrams and the benchmark chart. Marp prints a security
  warning when it is enabled; that is expected for this trusted, local
  Markdown.
- **HTML images:** Marp CLI keeps `<img src>` relative to the Markdown source.
  Because the HTML files live in `export/`, that would break the image links.
  `embed_images.py` replaces each local `<img src>` with a base64 `data:` URI,
  making the HTML self-contained; it is safe to run again.
- **PPTX images:** Marp rasterizes each slide at 2× into `ppt/media/`, so the
  diagrams and chart are visible in PowerPoint; speaker notes land in
  `ppt/notesSlides/`. Slide text is not editable in the default PPTX export.
- **PDF:** `--pdf` can be used with the same flags, but browser PDF printing
  can be slow or hang in restricted sandboxes, so PDF is not part of the
  standard export set here.

## Quick checks after exporting

```bash
# Slide counts and speaker notes in the sources
grep -c '^---$' session-1.md session-2.md   # includes the 2 front-matter fences
grep -c 'Speaker notes' session-1.md session-2.md

# HTML: images are embedded as data URIs (Marp's own UI icons also use data URIs,
# so match <img ... src="data:image)
grep -o '<img[^>]*src="data:image' export/session-1.html | wc -l   # 1 (quantization diagram)
grep -o '<img[^>]*src="data:image' export/session-2.html | wc -l   # 3 (workflow, chart, pipeline)

# PPTX: valid zip with per-slide media and notes
unzip -l export/session-1.pptx | grep -E 'ppt/media/|notesSlides/'
unzip -l export/session-2.pptx | grep -E 'ppt/media/|notesSlides/'
```

## Canonical numbers

Every numeric claim in both decks comes from
`../demos/artifacts/benchmark_results.json` and the Week 8 lessons/instructor
guide: `425,503` / `113,843` / `116,881` bytes; `98.49%` / `98.48%` / `98.44%`;
median `0.0394` / `0.0592` / `0.0236` ms; p95 `0.0429` / `0.0631` / `0.0248` ms;
`105,866` parameters; max abs diff `1.371e-6`; `2,039` B overhead; `3.74×` and
`3.64×` smaller. Do not replace them with numbers from older drafts.
