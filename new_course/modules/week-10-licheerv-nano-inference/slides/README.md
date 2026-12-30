# Week 10 slides — Marp decks

Marp Markdown decks for **Week 10 — Running Inference on the LicheeRV Nano**.

| File | What it is |
|---|---|
| `session-1.md` | Session 1 deck (27 slides): board bring-up and first NPU inference |
| `session-2.md` | Session 2 deck (27 slides): camera → NPU pipeline and profiling |
| `theme.css` | Shared Marp theme `week08` (`/* @theme week08 */`), 16:9, light academic style |
| `.marprc.yml` | Marp CLI config: registers `theme.css` and enables inline HTML |
| `embed_images.py` | Inlines local PNG/SVG images into the exported HTML decks |
| `assets/` | Original Week 10 diagrams (board blocks, runtime lifecycle, pipeline budget, camera pipeline) |
| `export/` | Generated HTML and PPTX exports (built with Marp CLI 4.2.3) |

## View and edit

- **VS Code:** install the *Marp for VS Code* extension and open a deck; use
  *Open Preview to the Side* (`Ctrl+K V`). Add `theme.css` to the
  `markdown.marp.themes` workspace setting if the extension does not pick it up;
  the CLI reads `.marprc.yml`.
- **Marp CLI preview:** from this `slides/` folder:

  ```bash
  npx --yes @marp-team/marp-cli@4.2.3 --preview session-1.md
  ```

- **Speaker notes** are HTML comments at the end of every slide. They hold the
  timing, teaching prompts, and checkpoint answers; Marp shows them in presenter
  view, and they are included in the HTML and PPTX exports.
- **Slide classes** (set with `<!-- _class: ... -->` before the heading):
  `lead` (title/break slides), `dense` (tighter tables), `compact` (tighter body),
  `code-sm` (denser code), `figure-md` / `figure-sm` (diagram slides).
- **Theme tokens** live at the top of `theme.css`: background `#f8fafc`, ink
  `#0f172a`, blue `#2563eb`, teal `#0d9488`, amber `#d97706`, body 28px, code on
  dark `#0f172a`. Keep one idea per slide and body text large.

## Relative asset paths

All paths are relative to `slides/` (the location of the Markdown source):

| Asset | Path from `slides/` | Used by |
|---|---|---|
| Deployment pipeline diagram (shared) | `../../../shared/diagrams/deployment-pipeline.svg` | `session-1.md` slide 15 |
| Board block diagram | `assets/board-blocks.svg` | `session-1.md` slide 5 |
| cviruntime lifecycle | `assets/runtime-lifecycle.svg` | `session-1.md` slide 16 |
| Camera pipeline | `assets/camera-pipeline.svg` | `session-2.md` slide 4 |
| Pipeline latency budget | `assets/pipeline-budget.svg` | `session-2.md` slide 14 |

The shared `deployment-pipeline.svg` is maintained in `shared/diagrams/` and is used
by Week 8 and Week 10. The Week 10 diagrams are original to this module and live in
`slides/assets/`. All diagrams are self-contained SVG with `<title>`/`<desc>` and alt
text in the Markdown.

If the canonical numbers change, update the lessons, slides, speaker notes, scripts,
and `demos/artifacts/` JSON files together.

## Export

Run from this `slides/` directory. Marp CLI 4.2.3 is invoked through `npx`.

```bash
cd modules/week-10-licheerv-nano-inference/slides

# HTML
npx --yes @marp-team/marp-cli@4.2.3 --no-stdin session-1.md --html --allow-local-files -o export/session-1.html
npx --yes @marp-team/marp-cli@4.2.3 --no-stdin session-2.md --html --allow-local-files -o export/session-2.html

# Inline local images so the HTML files work from export/ and when shared
python3 embed_images.py export/session-1.html export/session-2.html

# PowerPoint (pre-rendered slides + speaker notes)
npx --yes @marp-team/marp-cli@4.2.3 --no-stdin session-1.md --pptx --allow-local-files -o export/session-1.pptx
npx --yes @marp-team/marp-cli@4.2.3 --no-stdin session-2.md --pptx --allow-local-files -o export/session-2.pptx
```

Notes:

- `.marprc.yml` sets `themeSet: ./theme.css` (so `theme: week08` resolves) and
  `html: true`.
- `--allow-local-files` is required for the browser-based PPTX conversion to read
  local SVGs. Marp prints a security warning; that is expected for trusted local
  Markdown.
- **HTML images:** Marp keeps `<img src>` relative to the Markdown source; because
  the exports live in `export/`, those links would break. `embed_images.py` replaces
  each local `<img src>` with a base64 `data:` URI. It is idempotent.
- **PPTX images:** Marp rasterizes each slide at 2× into `ppt/media/`; speaker notes
  land in `ppt/notesSlides/`.
- **PDF** is not part of the standard export set; it can be slow or hang in
  restricted sandboxes.

## Quick checks after exporting

```bash
# Slide counts and speaker notes in the sources
grep -c 'Speaker notes' session-1.md session-2.md   # 27 each
grep -c '^---$' session-1.md session-2.md            # separators

# HTML: images embedded as data URIs
grep -o '<img[^>]*src="data:image' export/session-1.html | wc -l   # 3
grep -o '<img[^>]*src="data:image' export/session-2.html | wc -l   # 2

# PPTX: valid zip with per-slide notes
unzip -l export/session-1.pptx | grep -E 'ppt/media/|notesSlides/'
unzip -l export/session-2.pptx | grep -E 'ppt/media/|notesSlides/'
```

## Canonical numbers used in the decks

- **Hardware** (Sipeed wiki): SG2002, 1 TOPS INT8 + BF16, 256 MiB DDR3, 4-lane
  MIPI CSI 22-pin, 2-lane MIPI DSI 31-pin, USB 2.0 OTG Type-C, 100M Ethernet on E,
  WiFi 6 on W; beta PCB 70405 limited to 0.5 TOPS; UART0 115200; camera model 3754.
- **Week 9 verified package**: ONNX 425,503 B; INT8 cvimodel 111,984 B; BF16 cvimodel
  217,624 B; simulator 97.75% INT8 vs 97.80% FP32 on 2,000 MNIST images; first 200
  images 99.5% normalized vs 94.5% raw; TPU-MLIR mean 33.3285, scale 0.012728233.
- **Demo 1 (host simulator, executed)**: 200 frames, 199/200 = 99.50%; parity max
  abs diff 0.0; variants 98.00 / 96.00 / 74.00 / 10.50 / 40.50%; host total ≈ 0.095 ms P50
  (laptop CPU; NOT board latency).
- **Demo 2 (illustrative sample log, NOT board data)**: mean 2.80 ms, P50 2.78, P95
  2.96, P99 3.44, FPS(mean) 357.0; block drift +4.51%; temperature 41.6 → 57.4 °C.
- **Cited reCamera FastDepth (different board, Seeed guide)**: INT8 mean 18.38 ms /
  P50 18.36 / P95 18.46 / 54.4 fps; BF16 19.55 / 51.2; YOLO11n 35.51 / 28.2; serial
  53.90 / 18.5; 20 warm-up, 300 runs; 30-minute soak stable.
- **Illustrative pipeline**: 9.5 + 5.0 + 2.8 + 0.9 + 1.3 = 19.5 ms; 30 fps period
  33.33 ms, 58.5% used, 13.83 ms headroom, 51.3 fps serial max; 60 fps overrun 2.83 ms.

Do not replace these with unverified numbers or claim host/simulated values as
on-device results.
