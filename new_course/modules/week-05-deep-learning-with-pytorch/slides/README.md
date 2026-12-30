# Week 5 slides — Marp decks

Marp Markdown slide decks for **Week 5 — Deep Learning with PyTorch**.

| File | What it is |
|---|---|
| `session-1.md` | Session 1 deck (27 slides): tensors, autograd, and `nn.Module` |
| `session-2.md` | Session 2 deck (26 slides): data, training loops, and honest evaluation |
| `theme.css` | Shared Marp theme `week08` (`/* @theme week08 */`), 16:9, light academic style |
| `.marprc.yml` | Marp CLI config: registers `theme.css` and enables inline HTML |
| `embed_images.py` | Inlines local PNG/SVG images into the exported HTML decks |
| `export/` | Generated HTML and PPTX exports (Marp CLI 4.2.3) |

## View and edit

- **VS Code:** install the *Marp for VS Code* extension and open a deck; use
  *Open Preview to the Side* (`Ctrl+K V`). Add `theme.css` to the
  `markdown.marp.themes` workspace setting; the VS Code extension does not read
  `.marprc.yml`, and without the theme it falls back to the default Marp theme.
- **Marp CLI preview:** from this `slides/` folder:

  ```bash
  npx --yes @marp-team/marp-cli@4.2.3 --preview session-1.md
  ```

- **Speaker notes** are HTML comments at the end of every slide. They hold the
  per-slide timestamp range, teaching prompts, demo cell references, and answer
  guidance. Marp shows them in presenter view, and they are included in the HTML
  and PPTX exports. Each note begins `Speaker notes (start–end).` and matches the
  corresponding heading in `scripts/video-session-*.md` exactly.
- **Slide classes** (set with `<!-- _class: ... -->` before the heading):
  `lead` (title slide), `dense` (tighter tables), `compact` (tighter body for
  content-heavy slides), `figure-md` / `figure-sm` (narrower diagram).
- **Theme tokens** live at the top of `theme.css`: background `#f8fafc`, ink
  `#0f172a`, blue `#2563eb`, teal `#0d9488`, amber `#d97706`, body 28px, code on
  dark `#0f172a` with a teal accent bar, blue table headers, and a styled title
  slide. Code blocks wrap and scroll safely; backgrounds are marked
  `print-color-adjust: exact`.
- Keep one idea per slide. The session 1 deck uses 27 slides; session 2 uses 26.

## Relative asset paths

All paths are relative to `slides/` (the location of the Markdown source). All
four images are produced by `demos/week05_demo_2_mnist_training_loop.ipynb`.

| Asset | Path from `slides/` | Used by |
|---|---|---|
| Sixteen MNIST test digits with labels | `../demos/artifacts/sample_digits.png` | `session-2.md` slide 7 |
| Training loss and accuracy curves | `../demos/artifacts/training_curves.png` | `session-2.md` slide 16 |
| 10 × 10 test confusion matrix | `../demos/artifacts/confusion_matrix.png` | `session-2.md` slide 17 |
| Single-digit prediction | `../demos/artifacts/single_prediction.png` | `session-2.md` slide 21 |

`session-1.md` uses no images; it is code- and text-only. The two decks use inline
HTML `<img>` for the two square figures so they fit alongside text at a readable
size; `embed_images.py` embeds those four local images as base64 data URIs in the
HTML export.

**Alt-text note for Marp CLI 4.2.3:** avoid `NN.NN%` tokens inside Markdown image alt
text. The pinned exporter strips them (for example, turning "rises from 92.06% to
96.62%" into "rises from to to"). Keep chart alt text qualitative or spell out
"percent"; the exported HTML alt text was checked after the final export; Marp's PPTX export rasterizes slides and therefore carries no alt text.

## Export

Run from this `slides/` directory. Marp CLI 4.2.3 is invoked through `npx`.

```bash
cd modules/week-05-deep-learning-with-pytorch/slides

# HTML (self-contained after the embed step below)
npx --yes @marp-team/marp-cli@4.2.3 --no-stdin session-1.md --html --allow-local-files -o export/session-1.html
npx --yes @marp-team/marp-cli@4.2.3 --no-stdin session-2.md --html --allow-local-files -o export/session-2.html
python3 embed_images.py export/session-1.html export/session-2.html

# PowerPoint (pre-rendered slides + speaker notes)
npx --yes @marp-team/marp-cli@4.2.3 --no-stdin session-1.md --pptx --allow-local-files -o export/session-1.pptx
npx --yes @marp-team/marp-cli@4.2.3 --no-stdin session-2.md --pptx --allow-local-files -o export/session-2.pptx
```

Notes:

- `.marprc.yml` registers `theme.css` (`themeSet: ./theme.css`, `html: true`), so
  `theme: week08` resolves. Marp CLI does not auto-load `theme.css` from the same
  directory without it.
- `--no-stdin` prevents Marp CLI from waiting for input in a non-interactive
  shell or CI.
- `--allow-local-files` is required for the browser-based PPTX conversion to read
  the four local images. Marp prints a security warning when it is enabled; that
  is expected for trusted local Markdown.
- **HTML images:** Marp CLI keeps `<img src>` relative to the Markdown source.
  Because the HTML files live in `export/`, `embed_images.py` replaces each local
  `<img src>` (Markdown images and inline HTML) with a base64 `data:` URI. It is
  idempotent and safe to run again.
- **PPTX images:** Marp rasterizes each slide at 2× into `ppt/media/`, so the
  charts are visible in PowerPoint; speaker notes land in `ppt/notesSlides/`.
  Slide text is not editable in the default PPTX export.
- **PDF:** `--pdf` can be used with the same flags, but browser PDF printing can
  be slow or hang in restricted sandboxes, so PDF is not part of the standard
  export set here.

## Verified export checks (2026-12-30)

| Export | Size | Slides (`<section>`) | Speaker notes | Images |
|---|---:|---:|---:|---:|
| `export/session-1.html` | 177,306 B | 27 | 27 | 0 |
| `export/session-1.pptx` | 7,228,165 B | 27 | 27 notes slides | 0 (theme media only) |
| `export/session-2.html` | 427,678 B | 26 | 26 | 4 embedded `data:image` |
| `export/session-2.pptx` | 7,363,624 B | 26 | 26 notes slides | 4 slide images |

Quick checks after re-exporting:

```bash
# Slide counts and speaker notes in the sources
grep -c '^---' session-1.md session-2.md     # 28 and 27 (front matter + separators)
grep -c 'Speaker notes' session-1.md session-2.md   # 27 and 26

# HTML: sections and embedded images
grep -o '<section' export/session-1.html | wc -l          # 27
grep -o '<section' export/session-2.html | wc -l          # 26
grep -o '<img[^>]*src="data:image' export/session-1.html | wc -l   # 0
grep -o '<img[^>]*src="data:image' export/session-2.html | wc -l   # 4

# PPTX: valid zip with matching slide and notes-slide counts
unzip -l export/session-1.pptx | grep -E 'ppt/slides/slide[0-9]+\.xml' | wc -l      # 27
unzip -l export/session-1.pptx | grep -E 'notesSlides/notesSlide[0-9]+\.xml' | wc -l # 27
unzip -l export/session-2.pptx | grep -E 'ppt/slides/slide[0-9]+\.xml' | wc -l      # 26
unzip -l export/session-2.pptx | grep -E 'notesSlides/notesSlide[0-9]+\.xml' | wc -l # 26
```

## Canonical numbers

Every numeric claim in both decks comes from `../demos/artifacts/metrics.json`
and the Week 5 lessons, instructor guide, and scripts:

- `MNISTMLP`: `109,386` parameters = `100,480 + 8,256 + 650`; raw FP32 weights
  `437,544` bytes (0.438 MB).
- Data: 60,000 train / 10,000 test; batch 64; 938 train / 157 test batches; last
  batches 32 / 16; pixel range after normalization `[−0.4242, 2.8215]`.
- Epoch history: loss `0.2692 → 0.1112 → 0.0802`; accuracy `92.06% → 96.62% →
  97.56%`.
- Test: loss `0.0933`; accuracy `97.07%` (`9,707/10,000`); 293 errors; per-class
  range `94.66%` (digit 8) to `99.12%` (digit 1); largest confusions `8 → 3` (20),
  `9 → 4` (20), `9 → 7` (15).
- Checkpoint: `441,005` bytes (0.441 MB); overhead `3,461` bytes over raw weights.
- Single image index 0: true 7, predicted 7, confidence `99.99%`; top-3 7/3/1.
- CPU cross-check: `97.08%` (`9,708/10,000`).
- Autograd and module examples from Demo 1: gradient `9.0` for `x² + 5x` at 2;
  `42.0` for `(3x + 1)²`; linear-regression loss `4.0`, gradients `−8.0` / `−4.0`,
  new loss `0.4267`; `TinyNet` `19` parameters.
- Bridge arithmetic: `fc1` is `100,480 / 109,386 = 91.86%` of parameters; `Linear(150,528, 128)` has
  `19,267,712` parameters = `77.07 MB` FP32.

Do not replace them with numbers from older drafts or other machines.
