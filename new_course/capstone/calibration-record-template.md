# Calibration Record Template — Capstone

**Instructions.** Complete this record when you build the calibration set. It is the
reproducibility record for TPU-MLIR quantization; keep it with the raw calibration
images. Replace `<...>`. The reference values in the example are from the verified
Week 9 host run, not a board measurement.

---

# Calibration Record: <project / model name>

**Date:** <YYYY-MM-DD> · **Owner:** <name> · **Model:** <architecture, version> ·
**Tool:** TPU-MLIR <version> (Docker image <tag>)

## 1. Summary

| Field | Value |
|---|---|
| Purpose | Activation-range calibration for symmetric INT8 TPU-MLIR compilation |
| Number of images | <count> (recommended 100–1,000; Week 9 reference: 120) |
| Source split | **Training split only** — never the test split |
| Classes covered | <counts per class, e.g. class 0: 40, class 1: 42, class 2: 38> |
| Sampling rule | <random sample of training indices / stratified / selected frames> |
| Seed / indices | Seed <n>; indices file: `calibration_indices.json` (or list) |
| Collection conditions | <camera model, lens, resolution, lighting sessions, location, dates> |
| Match to deployment | <same camera, lighting, framing, preprocessing; describe differences honestly> |
| Raw image format | <PNG (or JPEG), dimensions, channels, naming `0000.png` … > |
| Raw image folder | `calibration/images/` (one file per sample, unnormalized) |
| Preprocessed representation | `calibration/calibration.npz` (optional; row k matches `images/k.png`) |
| Preprocessing | Resize <interp> to <H×W>; channel order <RGB/BGR/gray>; `/255`; normalize mean <…>, std <…>; layout <NCHW> |
| TPU-MLIR preprocessing args | `--mean <…> --scale <…> --pixel_format <gray/rgb>` |
| Intended TPU-MLIR input | <image folder / npz> |

## 2. Why this set represents deployment

<2–4 sentences: how the images cover the deployment distribution (classes, lighting,
angles, backgrounds, distances); what is not represented; why the test split is
excluded; how the preprocessing matches training and the `.cvimodel` input contract.>

## 3. Commands

```bash
# Example from the verified Week 9 TinyCNN run (host, not board):
run_calibration.py tinycnn.mlir --dataset calib --input_num 100 -o tinycnn_cali_table
```

<Replace with your project's command(s). State the working directory and how the
calibration folder is passed to TPU-MLIR.>

## 4. Outputs and verification

| Output | Value |
|---|---|
| Calibration table | <filename> (<bytes> bytes) |
| `model_deploy` command | <full command incl. `--quantize INT8 --processor cv181x --calibration_table …>` |
| Simulator check (if run) | <pass / fail; tolerance; accuracy on <n> images> |
| Notes / issues | <class imbalance, bad frames removed, retries> |
| SHA-256 of calibration table | <hash> |

## 5. Provenance checklist

- [ ] Images are from the **training** split; test split untouched.
- [ ] Count is 100–1,000 (or a reason is given).
- [ ] All classes are represented; counts per class are recorded.
- [ ] Seed / indices are recorded so the set can be regenerated.
- [ ] Raw files are unnormalized and named in a stable order.
- [ ] Preprocessing matches training and the deployment input contract.
- [ ] Conditions match deployment (camera, lighting); differences are stated.
- [ ] Command, tool version, and date are recorded.
- [ ] Calibration table and `.cvimodel` hashes are recorded.

---

## Worked reference (Week 9 verified host run — not board)

| Field | Value |
|---|---|
| Model | Week 8 TinyCNN FP32 ONNX (425,503 B), input `(1,1,28,28)` gray |
| Calibration images | 120 raw 28×28 grayscale MNIST training PNGs in `calib/` |
| Calibration run | `run_calibration.py tinycnn.mlir --dataset calib --input_num 100 -o tinycnn_cali_table` |
| Calibration table | `tinycnn_cali_table` (796 bytes) |
| Compile | `model_deploy.py --mlir tinycnn.mlir --quantize INT8 --calibration_table tinycnn_cali_table --processor cv181x --test_input tinycnn_in_f32.npz --test_reference tinycnn_top.npz --tolerance 0.85,0.45 --model tinycnn_cv181x_int8.cvimodel` |
| Output | `tinycnn_cv181x_int8.cvimodel` (111,984 bytes) |
| Preprocessing form | `(p − 33.3285) × 0.012728233` equals `(p/255 − 0.1307) / 0.3081` on raw pixels |
| Simulator accuracy | 97.75% (1,955/2,000) vs PyTorch FP32 97.80% (1,956/2,000), −0.05 pp |

Use this as a format reference, not as a target accuracy.
