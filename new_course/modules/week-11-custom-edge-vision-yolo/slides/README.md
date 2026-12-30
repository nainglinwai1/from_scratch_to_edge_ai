# Week 11 slides — Marp decks

Marp Markdown slide decks for **Week 11 — Custom Edge Vision App: Data → YOLO → NPU**.

| File | What it is |
|---|---|
| `session-1.md` | Session 1 deck (27 slides): from images to a detector — framing, Label Studio, conversion, fine-tuning, metrics |
| `session-2.md` | Session 2 deck (26 slides): deployment sprint — ONNX audit, TPU-MLIR findings, resolution/threshold trade-offs, board plan |
| `theme.css` | Shared Marp theme `week08` (`/* @theme week08 */`), 16:9, light academic style |
| `.marprc.yml` | Marp CLI config: registers `theme.css` and enables inline HTML |
| `embed_images.py` | Inlines local PNG/SVG images into exported HTML decks |
| `assets/week11-pipeline.svg` | Original Week 11 pipeline diagram (Label Studio → YOLO → ONNX → TPU-MLIR → cvimodel → board) |
| `export/` | Generated HTML and PPTX exports (Marp CLI 4.2.3) |

## View and edit

- **VS Code:** install the *Marp for VS Code* extension and open a deck; use
  *Open Preview to the Side* (`Ctrl+K V`). Add `theme.css` to
  `markdown.marp.themes` in workspace settings (the extension does not read
  `.marprc.yml`), or use the CLI preview below.
- **Marp CLI preview:** from this `slides/` folder:

  ```bash
  npx --yes @marp-team/marp-cli@4.2.3 --preview session-1.md
  ```

- **Speaker notes** are HTML comments at the end of every slide. They carry the same
  `start–end` timestamps as the scripts (`scripts/video-session-1.md`,
  `scripts/video-session-2.md`) and include teaching prompts. Marp shows them in
  presenter view; they are included in the HTML and PPTX exports.
- **Slide classes:** `lead` (title/break slides), `dense` (tighter tables),
  `compact` (tighter body), `figure-md` / `figure-sm` (narrower diagrams). The
  Session 1/2 decks mainly use `lead`; most content slides fit at 28 px body text.
- **Theme tokens** live at the top of `theme.css` (shared with Week 8): background
  `#f8fafc`, ink `#0f172a`, blue `#2563eb`, teal `#0d9488`, amber `#d97706`, body
  28 px, dark code blocks, blue table headers. Keep code blocks ≤ 70 characters
  per line where possible.

## Relative asset paths

All paths are relative to `slides/` (the location of the Markdown source):

| Asset | Path from `slides/` | Used by |
|---|---|---|
| Deployment pipeline (shared) | `../../../shared/diagrams/deployment-pipeline.svg` | Session 1 slide 4 |
| Week 11 pipeline (original) | `assets/week11-pipeline.svg` | Session 2 slide 2 |
| Dataset preview | `../demos/artifacts/dataset_preview.png` | Session 1 slide 8 |
| Training curves | `../demos/artifacts/training_curves.png` | Session 1 slide 19 |
| Confusion matrix | `../demos/artifacts/confusion_matrix.png` | Session 1 slide 22 |
| Resolution scaling chart | `../demos/artifacts/resolution_scaling.png` | Session 2 slide 19 |
| Threshold sweep chart | `../demos/artifacts/threshold_plot.png` | Demo 3 artifact (not embedded; the deck uses the sweep table) |

All image slides have alt text and explicit inline heights so they fit the 16:9
frame. The original pipeline diagram lives in `assets/`; the others are executed
demo artifacts (see `../demos/artifacts/`). The threshold-sweep chart is listed in
`../demos/README.md` (Demo 3 artifact) rather than embedded in the deck.

## Export

Run from this `slides/` directory. Marp CLI 4.2.3 is invoked through `npx`.

```bash
cd modules/week-11-custom-edge-vision-yolo/slides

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

- `.marprc.yml` is required because Marp CLI does not auto-load `theme.css` from
  the same directory. It sets `themeSet: ./theme.css` and `html: true` for the
  `<p class="note">` lines.
- `--no-stdin` stops Marp CLI waiting for input in non-interactive shells.
- `--allow-local-files` is required for the browser-based PPTX conversion to read
  local SVG/PNG assets; Marp prints a security warning that is expected for
  trusted local Markdown.
- **HTML images:** Marp keeps `<img src>` relative to the Markdown source; the
  HTML lives in `export/`, so `embed_images.py` rewrites local images to base64
  `data:` URIs. It is idempotent and skips remote/data URIs.
- **PPTX images:** Marp rasterizes each slide at 2× into `ppt/media/`; speaker
  notes land in `ppt/notesSlides/`. Text is not editable in default PPTX export.
- **PDF:** not part of the standard export set; browser PDF printing can hang in
  restricted sandboxes.

## Quick checks after exporting

```bash
# Slide counts and speaker notes in the sources
grep -c 'Speaker notes' session-1.md session-2.md      # 27 and 26

# HTML: images embedded as data URIs
grep -o '<img[^>]*src="data:image' export/session-1.html | wc -l   # 4 (pipeline + 3 artifacts)
grep -o '<img[^>]*src="data:image' export/session-2.html | wc -l   # 2 (pipeline + resolution chart)

# PPTX: valid zip with per-slide media and notes
unzip -l export/session-1.pptx | grep -E 'ppt/media/|notesSlides/'
unzip -l export/session-2.pptx | grep -E 'ppt/media/|notesSlides/'

# Structural QA for the whole module
python3 ../../../shared/tools/check_module.py .
```

## Canonical numbers

Every numeric claim in both decks comes from `../demos/artifacts/metrics.json`,
`../demos/board/artifacts/toolchain_results.json`, or the Week 11 lessons:

- Dataset: 80 images, 56/12/12 splits, 120 objects (60/60), 83/19/18 per split;
  smallest object 9 px tall (validation min 14 px).
- First box: `41.875% / 0.3125% / 10.0% / 29.0625%` → `(134, 1, 32, 93)` →
  `1 0.468750 0.148438 0.100000 0.290625`.
- Training: 15 epochs, 320 px, batch 16, seed 42, 14.0 s; 2,624,080 → 2,605,126
  parameters; val P 0.8479, R 0.9462, mAP@0.5 0.8544, mAP@0.5:0.95 0.6022; test
  0.9008 / 1.0000 / 0.9589 / 0.7777; dent AP50-95 0.8362, scratch 0.3683.
- Operating point conf 0.25: TP 19, FP 10, FN 0, P 0.6552, R 1.0000, F1 0.7917.
- ONNX 320: ≈10.50 MB (10,500,507 B at the reference checkout; exact bytes vary by a
  few dozen with the checkout path embedded in ONNX metadata), 320 nodes, 195
  initializers, `[1,6,2100]`, 1.5979 GFLOPs, equivalence 1.2512 × 10⁻³ px /
  2.0862 × 10⁻⁶; 640: ≈10.58 MB (10,576,162 B), `[1,6,8400]`, 6.4377 GFLOPs, ratio
  4.029; host ORT one run: 6.717 / 7.004 ms and 25.079 / 26.206 ms, ratios
  3.734 / 3.740 (≈3.4–3.7 across reruns; machine-dependent).
- Threshold sweep: conf 0.25 / 0.40 / 0.50 / 0.60 / 0.75 P 0.655 / 0.704 / 0.750 /
  0.818 / 0.941, R 1.000 / 1.000 / 0.947 / 0.947 / 0.842, F1 0.792 / 0.826 / 0.837 /
  0.878 / 0.889; NMS at conf 0.25: IoU 0.1 → 19 det P 1.000 R 1.000; 0.7 → 51 det
  P 0.353 R 0.947.
- Budget: 320 1.60 / 3.20 / 6.39 / 15.98 ms and 640 6.44 / 12.88 / 25.75 / 64.38 ms
  at 100 / 50 / 25 / 10% of 1 TOPS; 6.39 ms = 19.2% of 33.3 ms; INT8 weights
  2.60 MB; input 307,200 / 1,228,800 B; output 50,400 / 201,600 B.
- TPU-MLIR v1.28.1-20260429, cv181x, 50 calibration images: output0 INT8 2,905,168 B
  and 0 detections; raw-head INT8 2,904,320 B (ION 4.74 MB), conf 0.25 P 0.594 /
  R 1.000 vs host P 0.655 / R 1.000; conf 0.60 P 0.737 / R 0.737 vs host P 0.818 /
  R 0.947; BF16 5,801,384 B (ION 8.05 MB); `--add_postprocess yolov11` compiled but
  simulator aborted (`_bottoms.size() == 3`), docs list BM1684X/BM1688/CV186X.

If the Demo 2 run changes, update the artifacts and then these decks, scripts,
lessons, quiz, and assignment key together.
