# Week 7 slides — Marp decks

Marp Markdown slide decks for **Week 7 — Edge AI & Hardware Foundations**.

| File | What it is |
|---|---|
| `session-1.md` | Session 1 deck (27 slides): Why edge AI? Constraints, chips, and the SG2002 |
| `session-2.md` | Session 2 deck (27 slides): Thinking like an edge engineer: budgets, levers, and the pipeline |
| `theme.css` | Shared Marp theme `week08` (`/* @theme week08 */`), 16:9, light academic style |
| `.marprc.yml` | Marp CLI config: registers `theme.css` and enables inline HTML |
| `embed_images.py` | Inlines local PNG/SVG images into the exported HTML decks |
| `figures/` | Original SVG diagrams for Week 7 plus copies of the two shared diagrams |
| `export/` | Generated HTML and PPTX exports (built with Marp CLI 4.2.3) |

## View and edit

- **VS Code:** install the *Marp for VS Code* extension and open a deck; use *Open Preview to the Side* (`Ctrl+K V`). Add `theme.css` to the `markdown.marp.themes` workspace setting, or preview with the CLI below: the VS Code extension does not read `.marprc.yml`, and without the theme it falls back to the default Marp theme.
- **Marp CLI preview:** from this `slides/` folder:

  ```bash
  npx --yes @marp-team/marp-cli@4.2.3 --preview session-1.md
  ```

- **Speaker notes** are HTML comments at the end of every slide. They hold timing, teaching prompts, and answer guidance; Marp shows them in presenter view, and they are included in the HTML and PPTX exports. Every note begins `Speaker notes (start–end).` with timestamps that match the corresponding heading in `scripts/video-session-*.md`.
- **Slide classes** (set with `<!-- _class: ... -->` before the heading): `lead` (title/break slides), `dense` (tighter tables), `compact` (tighter body), `code-sm` (denser code block), `figure-md` (slightly narrower diagram when text shares the slide).
- **Theme tokens** live at the top of `theme.css`: background `#f8fafc`, ink `#0f172a`, blue `#2563eb`, teal `#0d9488`, amber `#d97706`, body 28px, code on dark `#0f172a`. Keep one heading (`##`) per slide.

## Relative asset paths

All paths are relative to `slides/` (the location of the Markdown source):

| Asset | Path from `slides/` | Source | Used by |
|---|---|---|---|
| Cloud vs edge timeline | `figures/edge-vs-cloud.svg` | Week 7 original | `session-1.md` slide 8 |
| SG2002 / LicheeRV Nano block diagram | `figures/sg2002-block.svg` | Week 7 original | `session-1.md` slide 21 |
| 256 MiB memory budget and fit chart | `figures/memory-budget.svg` | Week 7 original | `session-2.md` slide 11 |
| Optimization workflow preview | `figures/optimization-workflow.svg` | Copied from `shared/diagrams/` | `session-2.md` slide 19 |
| Deployment pipeline | `figures/deployment-pipeline.svg` | Copied from `shared/diagrams/` | `session-2.md` slide 21 |

The shared diagrams are copied into `figures/` so the deck is self-contained and exports embed them. If the shared files change, copy them again and re-export.

## Export

Run from this `slides/` directory. Marp CLI 4.2.3 is invoked through `npx`.

```bash
cd modules/week-07-edge-ai-foundations/slides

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

- `.marprc.yml` is required because Marp CLI does not auto-load `theme.css` from the same directory. It sets `themeSet: ./theme.css` (so `theme: week08` resolves) and `html: true` (for the small `<p class="note">` lines).
- `--no-stdin` keeps Marp CLI from waiting for input in non-interactive shells or CI.
- `--allow-local-files` lets the browser-based PPTX conversion read the local SVG figures. Marp prints a security warning when it is enabled; that is expected for trusted local Markdown.
- **HTML images:** Marp CLI keeps `<img src>` relative to the Markdown source. Because the HTML files live in `export/`, that would break the links. `embed_images.py` replaces each local `<img src>` with a base64 `data:` URI, making the HTML self-contained; it is safe to run again.
- **PPTX images:** Marp rasterizes each slide at 2× into `ppt/media/`, so the diagrams are visible in PowerPoint; speaker notes land in `ppt/notesSlides/`. Slide text is not editable in the default PPTX export.
- **PDF:** `--pdf` can be used with the same flags, but browser PDF printing can be slow or hang in restricted sandboxes, so PDF is not part of the standard export set.

## Quick checks after exporting

```bash
# Slide counts and speaker notes in the sources (27 each)
grep -c '^---$' session-1.md session-2.md   # includes the 2 front-matter fences
grep -c 'Speaker notes' session-1.md session-2.md

# HTML: images are embedded as data URIs
grep -o '<img[^>]*src="data:image' export/session-1.html | wc -l   # 2 (edge-vs-cloud, sg2002-block)
grep -o '<img[^>]*src="data:image' export/session-2.html | wc -l   # 3 (memory-budget, optimization-workflow, deployment-pipeline)

# HTML: section count equals slide count (27 each)
grep -o '<section[ >]' export/session-1.html | wc -l
grep -o '<section[ >]' export/session-2.html | wc -l

# PPTX: valid zip with matching slides and notes
unzip -l export/session-1.pptx | grep -E 'ppt/slides/slide[0-9]+\.xml|notesSlides/'
unzip -l export/session-2.pptx | grep -E 'ppt/slides/slide[0-9]+\.xml|notesSlides/'
```

## Canonical numbers

Every numeric claim in both decks comes from `../demos/artifacts/edge_budget_results.json`, `../demos/artifacts/pipeline_readiness.json`, and the Week 7 lessons/instructor guide: TinyCNN 105,866 parameters; CIFAR10CNN 666,538; Detector-D 30,000,000; 0.404 / 0.202 / 0.101 MiB; 2.543 / 1.271 / 0.636 MiB; 114.441 / 57.220 / 28.610 MiB; 2.234 µs / 59.45 µs / 47.2 ms; 120 MiB working budget; 0.125 / 0.698 / 34.860 / 139.441 MiB; 33.333 ms period and 25.333 ms inference budget; 562.664 ms cloud JPEG round trip vs 33 ms edge (17.05×); 1.194 Gbit/s JPEG for 8 cameras; 47.2 / 188.8 ms; 11.8 / 23.6 ms; fallback +13.0 ms → 25.64/23.53 FPS vs 38.46/33.90 clean; benchmark 18.042 / 19.490 / 30.161 ms, 37/1,000 misses, 38.40 / 26.20 FPS end-to-end; readiness 5/5, 4/5, 5/5. Do not replace them with numbers from older drafts or the source PDF.

## Known corrections from the draft PDF

- "Zero latency" is replaced everywhere with **ultra-low latency** (local path still takes 33 ms in the planning example).
- "256MB SIP memory" is **256 MiB DDR3 SiP (2 Gbit; vendor label "256 MB")**.
- "RISC-V core combined with ARM Cortex-A53" is a **pin-selectable 1 GHz big core**, plus a separate 700 MHz C906 coprocessor and an 8051 low-power core.
- Beta PCB revision **70405** is limited to **0.5 TOPS** and is stated on the SG2002 slides.
