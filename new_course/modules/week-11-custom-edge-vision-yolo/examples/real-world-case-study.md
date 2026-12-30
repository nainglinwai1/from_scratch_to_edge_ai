# Case Study: A Self-Contained PCB Inspection Camera That Learns Two New Defect Classes

**Week 11 — Custom Edge Vision App: Data → YOLO → NPU** · **Illustrative composite**

> **Read this first.** An original, illustrative composite from public facts and
> the Week 11 lab, not a report of a specific company's deployment. Scenario
> numbers (image counts, mAP, latencies, defect rates) are illustrative unless
> marked verified lab results. Hardware and toolchain facts are cited in §8.

## 1. Scenario and constraints

An electronics assembler inspects printed circuit boards (PCBs) after reflow. A fixed camera flags **solder bridges** (solder between adjacent pads) and
**missing components** (unpopulated footprints) before test; confidential layouts
keep images on site. The target is a LicheeRV Nano-class board with an SG2002
system-on-chip: a 1 TOPS INT8 neural processing unit (NPU) and 256 MiB memory shared
with Linux (vendor label "256 MB"; beta PCB revision 70405 is limited to 0.5 TOPS)
[1]. A board arrives every two seconds (500 ms budget); the real constraints are
recall on rare defects and false rejects operators tune out.

## 2. Why detection, not classification

A classifier says whether a defect exists, not where, how many, or which class.
A single-stage detector such as YOLO predicts boxes and class scores in one pass [4],
so each detection carries a class, confidence, and overlay coordinates; boxes suffice
for bench inspection at low annotation cost. The taxonomy is small:

| Class | Label rule | Typical size at 640 × 480 |
|---|---|---|
| `bridge` | solder connecting adjacent pads wider than 0.2 mm | 12–40 px long, 4–10 px thick |
| `missing` | footprint that should hold a component and is empty | 20–45 px across |

Dust, glare, and flux stay unboxed. A proposed "insufficient solder" class was
rejected: annotators could not agree on its boundary.

## 3. Dataset and labeling workflow

The team collects 900 images across three board revisions and four lighting settings:
420 `bridge`, 260 `missing`, and 220 clean or ambiguous. Label Studio runs locally
(`pip install label-studio`, port 8080) [2]; each project uses
`<Image>` plus `<RectangleLabels>`: annotators draw one rectangle per defect,
stored as percentages from a top-left origin [3] and converted to YOLO's normalized
`class cx cy w h` rows.

Three process decisions mattered:

- **Split by board serial, not by image.** One board's frames look nearly identical, so image-level splits leak twins across splits. Deduplicate by hash; each board's frames go wholly to train (620), validation (140), or test (140).
- **Check class order early.** Label Studio's default YOLO export sorts labels alphabetically unless `category` is set [3]; here `bridge → 0`, `missing → 1`. A swapped mapping trains with normal losses but wrong names, so check one label file against a known box before training.
- **Keep test untouched.** Test images never set thresholds or calibration. Handle rare-class imbalance by collecting more `missing` frames and reading per-class metrics.

## 4. Fine-tuning and reading the metrics

The team fine-tunes `yolo11n` for 40 epochs at 320 × 320 (seed 42) from `yolo11n.pt`
(2.6 M parameters; 6.5 B FLOPs at 640) [5]. The illustrative validation run reaches
mAP@0.5 = 0.81 and mAP@0.5:0.95 = 0.48. Per class, `missing` scores AP@0.5 0.88 /
AP50-95 0.61; `bridge` scores 0.74 / 0.35. That gap means boxes are found but not
tight: thin bridges fail at IoU 0.75 even when detected. At default
`conf=0.25`, bridge precision is 0.62 because overlapping boxes fire on one long
bridge. They plot precision/recall/F1 against confidence on validation, choose
recall ≥ 0.90 for both classes, and use NMS to clean duplicates. Test is evaluated
once.

## 5. Export, compile, and the surprise on the NPU

The detector is exported as a static batch-1 ONNX graph at 320 × 320, opset 17, with
raw output `[1, 4 + nc, N]` (2 classes: `[1, 6, 2100]`). ONNX Runtime confirms
PyTorch and ONNX agree on a validation image. TPU-MLIR compiles it for CV181x
(`--processor cv181x`) with 300 calibration frames from the training split [6].
The first INT8 `.cvimodel` passed the internal similarity check, yet decoded
predictions were **empty**: the final Sigmoid on class scores quantized to zero.
The fix: export raw heads (boxes plus pre-sigmoid logits) and run sigmoid,
filtering, NMS, and coordinate mapping on the CPU. Built-in YOLO postprocessing is
documented only for BM1684X/BM1688/CV186X [6], and the CV181x runtime expects
YOLOv3/v4-style inputs, so raw heads are today's supported path.

> **Verified Week 11 lab evidence (not scenario numbers).** Synthetic 80-image
> dataset: `yolo11n` val mAP@0.5 0.854, mAP@0.5:0.95 0.602; ONNX 320 export
> ≈10.50 MB (bytes vary with checkout path), output `[1, 6, 2100]`, 1.5979 GFLOPs
> (6.4377 at 640). Plain `output0` INT8 gave 0 detections on 12 validation images
> despite passing tensor comparison. Raw-head INT8 `.cvimodel` (2,904,320 B) held
> recall 1.000 at `conf 0.25` (P 0.594 vs host 0.655); at `conf 0.60` recall fell
> to 0.737 (host 0.947). BF16 preserved detections (5,801,384 B). Simulator only,
> no board latency.

## 6. Results (illustrative scenario)

| Metric (illustrative) | Host FP32 ONNX | INT8 raw-head `.cvimodel` |
|---|---:|---:|
| Validation mAP@0.5 | 0.81 | 0.78 (post-INT8 re-tune) |
| Validation mAP@0.5:0.95 | 0.48 | 0.43 |
| Bridge recall at chosen conf | 0.91 | 0.88 |
| Missing-component recall | 0.96 | 0.94 |
| False positives per board | 0.35 | 0.42 |
| Model size | 10.6 MB ONNX | 3.0 MB `.cvimodel` |
| Inference (320, board) | not applicable | 11–14 ms (to be measured) |

That row is a placeholder: measure median/p95 inference, end-to-end frame time,
memory, and a 30-minute thermal run; re-sweep thresholds on board.

## 7. Lessons learned

- **Class definitions matter.** Two clear classes beat four fuzzy ones.
- **Split by physical unit.** Board-level splitting prevented leakage.
- **A good mAP can hide a bad operating point.** Check per-class recall, duplicates,
  and threshold sweeps.
- **Validate decoded predictions.** The INT8 collapse passed the cosine check yet
  detected nothing.
- **Quantization changes thresholds.** Re-tune on deployment data; report board
  results separately.

## 8. Sources Consulted

All links resolved 2026-12-30; sources support hardware, toolchain, annotation, and
evaluation.

1. Sipeed Wiki. *LicheeRV Nano* — SG2002, 1 TOPS INT8 NPU (BF16), 256 MiB DDR3, beta 0.5 TOPS. https://wiki.sipeed.com/hardware/en/lichee/RV_Nano/1_intro.html (accessed 2026-12-30).
2. Label Studio. *Install Label Studio* — pip/Docker install, port 8080. https://labelstud.io/guide/install.html (accessed 2026-12-30).
3. Label Studio. *Export annotations* — JSON schema, rectangle percentages, alphabetical label sorting. https://labelstud.io/guide/export.html (accessed 2026-12-30).
4. Redmon, J., Divvala, S., Girshick, R., & Farhadi, A. *You Only Look Once: Unified, Real-Time Object Detection* (2016). https://arxiv.org/abs/1506.02640 (accessed 2026-12-30).
5. Ultralytics. *YOLO11* — `yolo11n` 2.6 M parameters, 6.5 B FLOPs at 640. https://docs.ultralytics.com/models/yolo11/ (accessed 2026-12-30).
6. Sophgo. *TPU-MLIR Appendix 02: CV18xx Guidance* (ONNX → MLIR → calibration → `.cvimodel`, `--processor cv181x`) and *Add postprocessing* (`09_add_postprocess.rst`, YOLO postprocessing on BM1684X/BM1688/CV186X). https://github.com/sophgo/tpu-mlir/blob/master/docs/quick_start/source_en/Appx.02_cv18xx_guide.rst and https://github.com/sophgo/tpu-mlir/blob/master/docs/quick_start/source_en/09_add_postprocess.rst (accessed 2026-12-30).

## 9. Discussion Questions and Instructor Notes

**Q1. Why split by board serial instead of by image?**  
Near-duplicate frames inflate validation mAP; split by board or physical unit and verify hashes.

**Q2. mAP@0.5 is 0.81 but `conf=0.25` gives low bridge precision. What first?**  
Inspect false positives; if duplicate boxes, raise `conf` or lower NMS IoU, re-check recall, and report `conf`/IoU with P/R; never tune on test.

**Q3. Why did the first INT8 compile pass the check yet detect nothing?**  
Sigmoid class scores quantized to zero while box channels dominated the check; validate decoded predictions, use raw-head export + CPU sigmoid/NMS, re-tune thresholds.

**Q4. The team wants a third class, but annotators disagree.**  
Tighten the rule with reference photos and measure agreement, or leave it unboxed; noisy labels destabilize metrics.

**Q5. A colleague proposes evaluating the board app with host latency.**  
Measure `.cvimodel` latency (median/p95) with cviruntime, end-to-end FPS, memory, and a thermal soak on board frames; host numbers are for ratios/debugging only.
