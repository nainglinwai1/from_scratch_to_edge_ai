# Week 2 slides — Marp decks

Marp Markdown sources for **Week 2 — Data Analysis with NumPy, Pandas, and
Matplotlib**.

| Path | Purpose |
|---|---|
| `session-1.md` | Deck for Session 1 (27 slides): NumPy and Pandas fundamentals |
| `session-2.md` | Deck for Session 2 (27 slides): Matplotlib and the sensor mini-project |
| `theme.css` | Marp theme `week08` (`/* @theme week08 */`); 16:9; pale background with blue, teal, and amber accents |
| `.marprc.yml` | CLI settings that point Marp at `theme.css` and allow raw HTML |
| `embed_images.py` | Rewrites local PNG references as base64 data URIs for the HTML exports |
| `export/` | Built HTML and PPTX decks (Marp CLI 4.2.3) |

## Working with the decks

**Editor preview (VS Code).** Install the *Marp for VS Code* extension, open
either deck, and run *Open Preview to the Side* (`Ctrl+K V`). The extension
ignores `.marprc.yml`, so add `theme.css` to the `markdown.marp.themes` list in
your workspace settings; otherwise the preview uses Marp's default look.

**Terminal preview.** From this folder:

```bash
npx --yes @marp-team/marp-cli@4.2.3 --preview session-1.md
```

**Notes and timing.** Every slide ends with an HTML comment that opens
`Speaker notes (start–end).`. The ranges are identical to the headings in
`scripts/video-session-*.md`. Presenter view displays the notes, and both export
formats keep them.

**Classes.** Place `<!-- _class: ... -->` above a heading to change the layout:
`lead` for the opening slide, `dense` where tables need smaller type, `compact`
for text-heavy slides. The shared theme also defines `code-sm`, `figure-md`, and
`figure-sm`.

**Theme.** Colours and sizes are set at the top of `theme.css`: background
`#f8fafc`, ink `#0f172a`, accents `#2563eb`, `#0d9488`, `#d97706`; body text
28px; dark code blocks with a teal edge; blue table headers; a dedicated
title-slide layout. Code wraps inside its block, and print colours are forced
with `print-color-adjust: exact`.

**Structure.** Each content slide carries one `##` heading. Both decks contain
27 slides, matching the 20–27 target.

## Relative asset paths

Paths below are written from `slides/`, where the Markdown lives:

| Image | Location relative to `slides/` | Appears in |
|---|---|---|
| Sensor dashboard (2×2 figure) | `../demos/artifacts/fig5_sensor_dashboard.png` | `session-2.md`, slide 21 |

`demos/week02_demo_2_visualization_project.ipynb` creates the dashboard from the
147-row cleaned table. Rerun that notebook and re-export `session-2` if the
figure changes, so the decks and the image agree. The slide source gives the
image alt text: `Four-panel dashboard of the cleaned sensor data: temperature
time series, voltage-current scatter, power histogram, and mean power by day`.

## Export

Run the commands from `slides/`; Marp CLI 4.2.3 is called through `npx`.

```bash
cd modules/week-02-data-analysis/slides

# self-contained HTML (finish with embed_images.py below)
npx --yes @marp-team/marp-cli@4.2.3 --no-stdin session-1.md --html --allow-local-files -o export/session-1.html
npx --yes @marp-team/marp-cli@4.2.3 --no-stdin session-2.md --html --allow-local-files -o export/session-2.html

# turn local image references into data URIs for portable HTML
python3 embed_images.py export/session-1.html export/session-2.html

# PowerPoint: rasterised slides plus speaker notes
npx --yes @marp-team/marp-cli@4.2.3 --no-stdin session-1.md --pptx --allow-local-files -o export/session-1.pptx
npx --yes @marp-team/marp-cli@4.2.3 --no-stdin session-2.md --pptx --allow-local-files -o export/session-2.pptx
```

After the four conversions:

- `.marprc.yml` makes `theme: week08` resolve. Marp CLI does not load a
  neighbouring `theme.css` automatically, so the config supplies
  `themeSet: ./theme.css` and enables `html: true` for the `<p class="note">`
  lines and the inline dashboard image.
- Keep `--no-stdin` in scripts and CI so the process cannot wait for terminal
  input; in an interactive shell it simply does nothing.
- The PPTX converter renders in a headless browser and needs
  `--allow-local-files` to reach the dashboard PNG. The security warning Marp
  prints for this flag is expected for local course files.
- **HTML image handling.** Marp leaves `<img src>` relative to the Markdown
  file, which points outside `export/` once the deck is opened there.
  `embed_images.py` base64-encodes each local image into a `data:` URI; it is
  idempotent, so running it again causes no harm.
- **PPTX rendering.** Each slide is rasterised at 2× and stored under
  `ppt/media/`; speaker notes go to `ppt/notesSlides/`. The text is not
  editable in this export mode.
- **PDF.** The same flags accept `--pdf`, but headless browser printing can
  hang in restricted environments; the standard build therefore produces HTML
  and PPTX only.

## Quick checks

```bash
# separator count in each source: 2 front-matter fences + 26 between slides = 28
grep -c '^---$' session-1.md session-2.md
# one speaker-note comment per slide
grep -c 'Speaker notes' session-1.md session-2.md   # 27 each

# each HTML file contains 27 <section> elements
grep -o '<section\b' export/session-1.html | wc -l   # 27
grep -o '<section\b' export/session-2.html | wc -l   # 27
# local images became data URIs: 0 in session 1, 1 dashboard in session 2
grep -o '<img[^>]*src="data:image' export/session-1.html | wc -l   # 0
grep -o '<img[^>]*src="data:image' export/session-2.html | wc -l   # 1

# each PPTX is a valid zip with 27 slides and 27 notes slides
unzip -l export/session-1.pptx | grep -c 'ppt/slides/slide[0-9]*\.xml'            # 27
unzip -l export/session-2.pptx | grep -c 'ppt/notesSlides/notesSlide[0-9]*\.xml'  # 27
```

**Build record (checked 2026-12-30).** `session-1.html`: 27 sections, no local
images, 170,717 bytes. `session-1.pptx`: 6,593,217 bytes, 27 slides, 27 notes
slides. `session-2.html`: 27 sections, one embedded image, 464,721 bytes.
`session-2.pptx`: 7,212,714 bytes, 27 slides, 27 notes slides. Re-exporting a
PPTX can shift its byte size slightly; the slide and notes counts must stay at
27.

## Canonical numbers

The decks draw every number from `../demos/artifacts/analysis_summary.json` and
the Week 2 lessons/instructor guide: 200 rows × 6 columns; 56 missing cells in
53 rows; 0 duplicates; 147 clean rows (73.5%); raw day rows 64/96/40 and clean
day rows 48/72/27 (day 3 is a partial day with a 32.5% missing share); ffill
200 rows and 27.32 °C vs 27.21 °C; clean Temperature mean 27.21 °C, median
27.43 °C, range 20.07–34.78 °C, sample std 4.17 °C; 41 readings ≥ 30 °C (mean
32.45 °C); 50 readings < 25 °C; Power range 6.11–36.73 W, mean 20.02 W, median
19.55 W; Power_Calculated vs Power 0.005 W max / 0.0023 W mean; Resistance
mean 8.90 Ω, median 7.16 Ω, range 3.95–23.49 Ω; Current–Power correlation
0.998, Voltage–Current −0.032; mean Power 20.64 / 19.30 / 20.84 W; 9 × 3.6 in
at 150 dpi = 1350 × 540 px. Do not replace them with numbers from earlier
drafts.
