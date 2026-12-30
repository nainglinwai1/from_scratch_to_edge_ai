# Week 1 slides — Marp decks

Marp Markdown slide decks for **Week 1 — Python Foundations**.

| File | What it is |
|---|---|
| `session-1.md` | Session 1 deck (25 slides): values, numbers, Booleans, and strings |
| `session-2.md` | Session 2 deck (26 slides): lists, dictionaries, conditions, loops, functions, mini-project |
| `theme.css` | Shared Marp theme `week08` (`/* @theme week08 */`), 16:9, light academic style |
| `.marprc.yml` | Marp CLI config: registers `theme.css` and enables inline HTML |
| `embed_images.py` | Inlines local SVG images into the exported HTML decks as `data:` URIs |
| `assets/` | Original SVG diagrams used by the decks (see the asset table below) |
| `export/` | Generated HTML and PPTX exports (built with Marp CLI 4.2.3) |

## View and edit

- **VS Code:** install the *Marp for VS Code* extension and open a deck; use
  *Open Preview to the Side* (`Ctrl+K V`). Add `theme.css` to the
  `markdown.marp.themes` workspace setting (or use the CLI preview below): the VS Code
  extension does not read `.marprc.yml`, and without the theme it falls back to the
  default Marp theme.
- **Marp CLI preview:** from this `slides/` folder:

  ```bash
  npx --yes @marp-team/marp-cli@4.2.3 --preview session-1.md
  ```

- **Speaker notes** are HTML comments at the end of every slide. They begin
  `Speaker notes (start–end).` and hold timing, teaching prompts, and checkpoint
  answers; Marp shows them in presenter view, and they are included in the HTML and
  PPTX exports. The timestamps match the corresponding headings in
  `../scripts/video-session-1.md` and `../scripts/video-session-2.md` exactly.
- **Slide classes** (set with `<!-- _class: ... -->` before the heading): `lead`
  (title slide), `dense` (tighter tables), `compact` (tighter body for content-heavy
  slides), `code-sm` (denser code block), `figure-sm` / `figure-md` (slightly narrower
  diagram when text shares the slide). Some slides combine `compact code-sm`.
- **Theme tokens** live at the top of `theme.css`: background `#f8fafc`, ink
  `#0f172a`, blue `#2563eb`, teal `#0d9488`, amber `#d97706`, body 28px, code on dark
  `#0f172a` with a teal accent bar, blue table headers, and a styled title slide. Code
  blocks wrap safely; backgrounds are marked `print-color-adjust: exact`.
- Keep each slide focused: title slide, then one heading (`##`) per slide.
  `session-1.md` has 25 slides and `session-2.md` has 26, within the 22–27 target.

## Relative asset paths

All paths are relative to `slides/` (the location of the Markdown source):

| Asset | Path from `slides/` | Used by |
|---|---|---|
| String indexing diagram (PYTHON, indexes 0–5 / −6 to −1, slice 1:4) | `assets/string-indexing.svg` | `session-1.md`, slide 19 |
| List indexing diagram (four temperatures, slice 1:3) | `assets/list-indexing.svg` | `session-2.md`, slide 5 |
| Dictionary anatomy diagram (four keys mapped to values) | `assets/dict-anatomy.svg` | `session-2.md`, slide 8 |

All three diagrams are original SVG files created for this module. Each has a
`<title>`/`<desc>` element and the Markdown `![alt text](...)` supplies alt text, so
the meaning is not carried by color alone (the slice region is also enclosed by a
bracket and labeled with code). The SVG canvases are 1140 px wide; the same diagrams
are referenced by the lessons in text form.

## Export

Run from this `slides/` directory. Marp CLI 4.2.3 is invoked through `npx`.

```bash
cd modules/week-01-python-foundations/slides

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
  `html: true` (for the small `<p class="note">` lines).
- `--no-stdin` keeps Marp CLI from waiting for input in a non-interactive shell or CI.
- `--allow-local-files` is required for the browser-based PPTX conversion to read the
  SVG assets. Marp prints a security warning when it is enabled; that is expected for
  this trusted, local Markdown.
- **HTML images:** Marp CLI keeps `<img src>` relative to the Markdown source. Because
  the HTML files live in `export/`, that would break the links. `embed_images.py`
  replaces each local `<img src>` with a base64 `data:` URI, making the HTML
  self-contained; it is safe to run again.
- **PPTX images:** Marp rasterizes each slide at 2× into `ppt/media/`, so the diagrams
  are visible in PowerPoint; speaker notes land in `ppt/notesSlides/`. Slide text is
  not editable in the default PPTX export.
- **PDF:** `--pdf` can be used with the same flags, but browser PDF printing can be
  slow or hang in restricted sandboxes, so PDF is not part of the standard export set
  here.

## Quick checks after exporting

```bash
# Slide counts and speaker notes in the sources
grep -c '^---$' session-1.md session-2.md   # includes the 2 front-matter fences
grep -c 'Speaker notes' session-1.md session-2.md   # 25 and 26

# HTML: images are embedded as data URIs (Marp's own UI icons also use data URIs,
# so match <img ... src="data:image)
grep -o '<img[^>]*src="data:image' export/session-1.html | wc -l   # 1 (string diagram)
grep -o '<img[^>]*src="data:image' export/session-2.html | wc -l   # 2 (list and dict diagrams)

# HTML: <section> count equals slide count
grep -o '<section\b' export/session-1.html | wc -l   # 25
grep -o '<section\b' export/session-2.html | wc -l   # 26

# PPTX: valid zip with per-slide media and notes
unzip -l export/session-1.pptx | grep -E 'ppt/media/|notesSlides/'
unzip -l export/session-2.pptx | grep -E 'ppt/media/|notesSlides/'
```

The PPTX files contain one notes slide per content slide (25 and 26) and the diagram
media under `ppt/media/`.

## Canonical numbers

Every numeric claim in both decks comes from the executed notebooks in `../demos/` and
the Week 1 lessons/instructor guide: `17` and `5` give `22`, `12`, `85`, `3.4`, `3`,
`2`, `289`; `2.4 V / 120 Ω = 0.02 A`, `P = 0.048 W`; `int(3.9) = 3`, `round(3.9) = 4`;
`"PYTHON"[1:4] = "YTH"`; `len("  Plasma Sensor A  ") = 19`; `f"{12.3456:.2f}" = "12.35"`;
`"microwave_power_forward"`; `[22.1, 22.4, 22.0, 23.2]` has sum `89.7`, average
`22.425` (`22.43` at two decimals); after appending `23.5`, sum `113.2` and average
`22.64`; pressure statuses LOW, NORMAL, NORMAL, HIGH, LOW with `1` HIGH reading; the
mini-project has count `5`, minimum `27.5`, maximum `31.0`, average `29.20`, status
`OK`; changing `27.5` to `34.0` gives sum `152.5`, average `30.5`, status `HIGH`. Do
not replace them with numbers from older drafts.
