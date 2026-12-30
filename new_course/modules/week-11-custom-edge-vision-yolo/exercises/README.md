# Week 11 Exercises

Three formative exercises that practise the Week 11 pipeline: Label Studio JSON →
YOLO conversion, training and reading detection metrics, and ONNX export/audit with
resolution and threshold trade-offs. Each notebook states its goal, time estimate,
what to submit, and a self-check. Fully executed solutions live in
[`solutions/`](solutions/).

| # | Notebook | Goal | Time | What to submit |
|---|---|---|---|---|
| 1 | `exercise_1_labelstudio_to_yolo.ipynb` | Implement percentage → pixel → normalized YOLO `xywh` conversion from a synthetic Label Studio JSON export; validate ranges, classes, and counts; round-trip boxes and write label files | ~20 min | Completed TODOs, printed first-box pixels/YOLO values, 120-box class counts, round-trip error, three label files, four short answers |
| 2 | `exercise_2_train_and_metrics.ipynb` | Fine-tune `yolo11n` for 15 epochs (seed 42, 320 px) on the synthetic dataset; extract val/test overall and per-class P/R/AP50/AP50-95; compute a 3 × 3 confusion matrix and P/R/F1 from 13 paired outcomes | ~30 min (about 1 min GPU; longer on CPU) | Completed train/val code, two metric tables, toy confusion matrix and metrics, four interpretation answers |
| 3 | `exercise_3_onnx_and_tradeoffs.ipynb` | Export `yolo11n` to static ONNX (opset 17, batch 1, 320); audit inputs/outputs/op counts and run ONNX Runtime; compute 640/320 scaling and 1 TOPS latency arithmetic; sweep confidence and NMS IoU on the saved validation raw outputs | ~30 min | Completed ONNX audit, scaling table, confidence and NMS tables, best-F1 row, three deployment answers |

Total: about 80 minutes. Recommended: complete Exercise 1 in Session 1, Exercises 2–3
around Session 2 (Exercise 2 needs the training stack; Exercise 3 needs the shipped
artifacts from Demo 2).

Solutions:

- `solutions/exercise_1_labelstudio_to_yolo_solution.ipynb` (executed, ~0.6 s)
- `solutions/exercise_2_train_and_metrics_solution.ipynb` (executed, ~21 s on the reference GPU; training 15.0 s)
- `solutions/exercise_3_onnx_and_tradeoffs_solution.ipynb` (executed, ~2.5 s; includes a temporary `yolo11n.pt` download + ONNX export, deleted at the end)

Attempt each exercise before opening its solution.

## Setup

```bash
cd modules/week-11-custom-edge-vision-yolo
python -m pip install -r requirements.txt
```

- **Exercise 1** needs only the standard library and the shipped synthetic sample
  `demos/data/metal_defects/labelstudio_export_sample.json` (no GPU, no network).
- **Exercise 2** needs `ultralytics` + `torch` and the dataset already shipped under
  `demos/data/metal_defects/`; the first run downloads `yolo11n.pt` (~5.6 MB) into
  `exercises/exercise_work/weights/`. It sets `YOLO_AUTOINSTALL=False` and keeps
  Ultralytics settings inside `exercise_work/`; the solution deletes that folder at
  the end.
- **Exercise 3** needs `onnx`, `onnxruntime`, and `ultralytics` (for the export); it
  reads `demos/artifacts/metrics.json` and `demos/artifacts/val_raw_outputs.npz`.
  It exports about 10.6 MB of ONNX into `exercise_work/` and deletes it at the end.

The notebooks locate `demos/week11_support.py` whether opened from `exercises/` or
from the module root; no absolute paths are hard-coded. Run them top to bottom in
Jupyter with the environment where `requirements.txt` is installed.

## Submission instructions

1. Work in your own copy of each student notebook (keep the task text).
2. Complete every cell marked `TODO`, run the notebook top to bottom, and keep the
   outputs you want graded.
3. Write answers in the provided Markdown cells (replace `*Your answer:* ...`). Use
   complete sentences and name units (px, ms, percentage points).
4. Submit the executed `.ipynb` file(s) as instructed by your instructor (for example
   `exercise_1_labelstudio_to_yolo_<yourname>.ipynb`). Do not submit solution
   notebooks or large temporary files (`exercise_work/`).
5. Individual work is expected; discussing concepts is fine, but code and written
   answers must be your own.

## Self-check

**Exercise 1 — Label Studio → YOLO**

- First box: pixels `(134.0, 1.0, 32.0, 93.0)`; YOLO `(class 1, 0.46875, 0.1484375,
  0.1, 0.290625)`; class `dent → 0`, `scratch → 1`.
- `convert_tasks` returns 120 rows: 60 `dent`, 60 `scratch`; all coordinates within
  `[0, 1]`; no box past image edges.
- Round-trip maximum absolute error is `0.0 px` (up to floating-point rounding).
- Three label files (`0000.txt`, `0001.txt`, `0002.txt`) exist; first file contains
  `1 0.468750 0.148438 0.100000 0.290625`.
- Short answers mention percentages of image dimensions, top-left vs center-based
  coordinates, class-index mapping, and leakage.

**Exercise 2 — Train, validate, metrics**

- Training ran 15 epochs; `results.csv` has 15 rows. With seed 42 and the reference
  stack, validation reproduces P 0.8479, R 0.9462, mAP@0.5 0.8544, mAP@0.5:0.95
  0.6022; test P 0.9008, R 1.0000, mAP@0.5 0.9589, mAP@0.5:0.95 0.7777. Small
  differences are acceptable on different hardware.
- Per class (val): `dent` P 0.9680 / R 1.0000 / AP50 1.0000 / AP50-95 0.8362;
  `scratch` P 0.7278 / R 0.8924 / AP50 0.7088 / AP50-95 0.3683.
- Toy confusion matrix `[[4, 0, 0], [0, 5, 1], [1, 2, 0]]`; dent P 0.8 R 1.0; scratch
  P 0.7143 R 0.8333; micro TP 9, FP 3, FN 1, P 0.7500, R 0.9000, F1 0.8182.
- Answers explain the mAP50 vs mAP50-95 gap (localization), identify `scratch` as
  harder, explain small-split noise, and discuss the confidence trade-off.

**Exercise 3 — ONNX and trade-offs**

- ONNX audit: opset 17, 320 nodes, input `[1, 3, 320, 320]`, output `[1, 84, 2100]`
  for COCO `yolo11n` (`4 + 80 = 84`; `N = 2100`); ONNX Runtime run succeeds.
- Scaling: pixels 4.00×, anchors 4.00×, FLOPs 4.029× (1.5979 → 6.4377 GFLOPs), host
  median ≈3.4–3.7× (reference run 3.734, 6.717 → 25.079 ms; machine-dependent);
  valid sizes 320/480/640, not 300.
- Ideal 1 TOPS time: 320 = 1.60 ms (100%), 6.39 ms (25%); 640 = 6.44 ms (100%),
  25.75 ms (25%). Validation object heights: min 14 px at 320 → 7 px at 160 (below
  the finest stride of 8 px).
- Confidence sweep (conf 0.25 → 0.75): P 0.655 → 0.941, R 1.000 → 0.842; best F1 at
  0.75 (P 0.941, R 0.842, F1 0.889). NMS IoU at conf 0.25: 0.1 → 19 detections,
  P 1.000, R 1.000; 0.7 → 51 detections, P 0.353, R 0.947.
- Deployment answers include static batch 1 rationale, calibration from
  deployment-domain images (100–1,000, never test), the `--add_postprocess yolov11`
  CV181x limitation and raw-head + CPU postprocess workaround, and on-board
  accuracy/latency/FPS/memory/thermal measurements.

## Common issues

- **`ModuleNotFoundError: ultralytics` / `onnxruntime` in Jupyter:** the notebook
  kernel is not the environment where `requirements.txt` was installed. Install and
  register the kernel there.
- **Training is slow:** you are probably on CPU; `yolo11n` for 15 epochs on 56 images
  takes about 25 s on the reference GPU and a few minutes on CPU. Do not reduce epochs
  below 15 on this dataset without expecting much weaker metrics (the first 1–6 epochs
  are still adapting).
- **Ultralytics wants to install packages:** the notebooks set
  `YOLO_AUTOINSTALL=False` before import; keep that line, and install `onnxruntime`
  yourself if needed.
- **Exercise 3 uses the shipped artifacts:** if `demos/artifacts/val_raw_outputs.npz`
  is missing, run Demo 2 first (it creates the file).
