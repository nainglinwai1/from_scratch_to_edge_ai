# Week 11 References — Custom Edge Vision App: Data → YOLO → NPU

This list supports the Week 11 module and the Week 12 capstone. Section (a) covers
Ultralytics detection training, validation, prediction, export, and metrics; section
(b) covers Label Studio setup, labeling configuration, JSON export, and converter
behavior; section (c) covers TPU-MLIR, the CV181x/SG2002 path, runtime APIs, and
board documentation; section (d) covers evaluation references and foundational
papers; section (e) covers OpenCV drawing utilities. Every URL below was opened and
checked on **2026-12-30** (labeling and converter facts were additionally verified
against the installed packages and the Label Studio SDK source).

Live documentation tracks the latest release. Where a live page and the pinned
versions disagree, the installed package or versioned source file is authoritative.
The module was verified with ultralytics 8.4.265, torch 2.13.0+cu130, onnx 1.17.0,
onnxruntime 1.20.1, numpy 1.26.4, opencv-python 4.11.0, and TPU-MLIR
v1.28.1-20260429 (`sophgo/tpuc_dev:v3.4`).

## (a) Ultralytics YOLO documentation

**1. Ultralytics.** *Detect — Object Detection* (2026). https://docs.ultralytics.com/tasks/detect/. Accessed 2026-12-30.
Annotation: Task overview and `Results` fields (`.boxes`, `.conf`, `.cls`, `.names`). The live site now defaults its examples to YOLO26; the module deliberately uses the YOLO11 nano checkpoint `yolo11n.pt` and records that version.

**2. Ultralytics.** *Detection Datasets* (2026). https://docs.ultralytics.com/datasets/detect/. Accessed 2026-12-30.
Annotation: Canonical YOLO dataset layout (`images/{train,val}`, `labels/{train,val}`), the line format `class_id x_center y_center width height` normalized to 0–1, and the `data.yaml` keys (`path`, `train`, `val`, `test`, `names`). The module's `data.yaml` omits `path` so Ultralytics resolves splits relative to the YAML folder (verified in ultralytics 8.4.265).

**3. Ultralytics.** *Train Mode* (2026). https://docs.ultralytics.com/modes/train/. Accessed 2026-12-30.
Annotation: Training entry points, key defaults (`epochs=100`, `imgsz=640`, `batch=16`, `seed=0`, `workers=8`, `pretrained=True`, `plots=True`), output files (`weights/best.pt`, `results.csv`, plots), and reproducibility notes (`seed`, `deterministic`). The module overrides these with 15 epochs, 320 px, batch 16, seed 42, workers 0.

**4. Ultralytics.** *Val Mode* (2026). https://docs.ultralytics.com/modes/val/. Accessed 2026-12-30.
Annotation: Validation defaults (`conf=0.001`, `iou=0.7`, `split='val'`), metrics (`mp`, `mr`, `map50`, `map`, per-class `maps`), confusion-matrix caveats, and the explanation that summary P/R come from the F1-optimal confidence while mAP/confusion use the `conf` threshold. It warns that pooled confusion-matrix precision can differ sharply from the summary table — observed in the reference run — and that setting a higher validation `conf` (e.g. 0.25) truncates the PR curve and can lower mAP.

**5. Ultralytics.** *Export Mode* (2026). https://docs.ultralytics.com/modes/export/. Accessed 2026-12-30.
Annotation: Export arguments used by the module: `format='onnx'`, `imgsz`, `opset` (default 18 on current PyTorch; 17 pinned here), `simplify=True`, `dynamic=False`, `batch=1`, `nms=None`; `nms=None` produces raw outputs for external NMS. It notes that YOLO11 does not have an NMS-free head and falls back to raw outputs when `nms=False` is requested.

**6. Ultralytics.** *ONNX Integration* (2026). https://docs.ultralytics.com/integrations/onnx/. Accessed 2026-12-30.
Annotation: Detection ONNX input/output contract: input `images` `(batch, 3, H, W)` RGB 0–1, output `output0` `(batch, 4 + nc, N)` with N = 8,400 at 640 for 80 COCO classes (2,100 anchors at 320 × 320); explains decoding (transpose, confidence filter, cxcywh → xyxy, class-aware NMS) and stride-32 size constraints. This page anchors the audit in Demo 2 and Exercise 3.

**7. Ultralytics.** *Model Prediction* (2026). https://docs.ultralytics.com/modes/predict/. Accessed 2026-12-30.
Annotation: Inference defaults (`conf=0.25`, `iou=0.5`, `imgsz=640`, `max_det=1000`, `classes`, `agnostic_nms`) and the `Results` structure; the default confidence/NMS values are the starting point for the Week 11 threshold sweep.

**8. Ultralytics.** *YOLO Performance Metrics* (2026). https://docs.ultralytics.com/guides/yolo-performance-metrics/. Accessed 2026-12-30.
Annotation: Definitions of IoU, precision, recall, F1, AP, mAP@0.5 and mAP@0.5:0.95, confidence/NMS effects, confusion-matrix reading (background row/column), and per-class error analysis. The page notes that Ultralytics AP sampling changed slightly in 8.4.219 — compare runs within one package version.

**9. Ultralytics.** *YOLO11* (2026). https://docs.ultralytics.com/models/yolo11/. Accessed 2026-12-30.
Annotation: Official YOLO11 model table: `yolo11n` at 640 px has 2.6 M parameters, 6.5 B FLOPs, and 39.5 COCO mAP@0.5:0.95, and `yolo11n.pt` is recommended for a first detection run. The measured 640 FLOPs in Demo 2 (6.4377 GFLOPs) are 99.0% of this published value under the course's Conv+MatMul counting convention.

**10. Ultralytics.** *Model Deployment Options* (2026). https://docs.ultralytics.com/guides/model-deployment-options/. Accessed 2026-12-30.
Annotation: Comparison of ONNX, OpenVINO, TensorRT, LiteRT, NCNN, and vendor NPU formats; guidance to check operator coverage, CPU fallback, and to validate accuracy/latency on the target board. Sophgo/TPU-MLIR is not listed, which is why Week 9/11 use the Sophgo toolchain directly.

**11. Ultralytics.** *Model Training Tips* (2026). https://docs.ultralytics.com/guides/model-training-tips/. Accessed 2026-12-30.
Annotation: Practical guidance used in Lesson 1's small-data pitfalls: keep near-duplicates out of both sides of a split, use pretrained weights, early stopping, compact datasets overfit sooner, and `fraction` selects first N images in sorted order (so subsets must be curated).

**12. Ultralytics.** *Data Collection and Annotation* (2026). https://docs.ultralytics.com/guides/data-collection-and-annotation/. Accessed 2026-12-30.
Annotation: Detection data guidance: boxes are the fastest annotation for detection, class definitions drive labeling cost, annotation guidelines need consistency and review, and the guide's rough scale figure of 1,500 images / 10,000 instances per class for reliable real-world performance — far above our 80-image synthetic teaching set.

## (b) Label Studio and converters

**13. HumanSignal.** *Install Label Studio* (Label Studio documentation, 2026). https://labelstud.io/guide/install.html. Accessed 2026-12-30.
Annotation: Official install/launch instructions cited in Lesson 1: `pip install label-studio`, Docker image `heartexlabs/label-studio:latest` with port 8080, Python ≥ 3.8, 8 GB RAM minimum (16 GB recommended), and the `label-studio` launch command opening `http://localhost:8080`. Label Studio was **not** installed or run in this build environment.

**14. HumanSignal.** *Set up the labeling interface* (Label Studio documentation, 2026). https://labelstud.io/guide/setup.html. Accessed 2026-12-30.
Annotation: How project labeling configs are built from XML Object/Control/Visual tags; labels are entered one per line and saved under Settings → Labeling Interface. Used for the RectangleLabels config example in Lesson 1.

**15. HumanSignal.** *Export annotations* (Label Studio documentation, 2026). https://labelstud.io/guide/export.html. Accessed 2026-12-30.
Annotation: Export formats (JSON, CSV, COCO, Pascal VOC, YOLO), UI/console/API export routes, raw JSON structure (`data`, `annotations[].result[]` with `from_name`, `to_name`, `type`), and the key statement that rectangle `x`, `y`, `width`, `height` are **percentages of overall image dimensions** with conversion formulas. Also notes YOLO label sorting is alphabetical by default unless `<Label category="...">` is set.

**16. HumanSignal.** *Image bounding box template* (Label Studio documentation, 2026). https://labelstud.io/templates/image_bbox.html. Accessed 2026-12-30.
Annotation: Minimal `<Image>` + `<RectangleLabels>` labeling config and the meaning of `x`/`y` (top-left, percentage), `width`/`height` (percentage), and `rotation` (degrees). The module's sample export uses this control structure.

**17. HumanSignal.** *Label Studio SDK — YOLO exporter source* (2026). https://github.com/HumanSignal/label-studio-sdk/blob/master/src/label_studio_sdk/converter/exports/yolo.py. Accessed 2026-12-30.
Annotation: Current converter implementation. Its `convert_annotation_to_yolo` computes `(x + w/2)/100`, `(y + h/2)/100`, `w/100`, `h/100` — the exact formula used in Demo 1 and Exercise 1. Together with `converter.py`, it shows category ordering is alphabetical unless an explicit `category` attribute exists.

**18. HumanSignal.** *label-studio-converter (archived repository)* (2024). https://github.com/HumanSignal/label-studio-converter. Accessed 2026-12-30.
Annotation: The earlier standalone converter, archived in August 2024 and merged into the Label Studio SDK. Documents the general CLI (`label-studio-converter export -i ... -c ... -o ... -f CSV`) and the YOLO **import** layout (`images/`, `labels/`, `classes.txt`). Useful background for why small converters like Demo 1 are common in YOLO projects.

**19. HumanSignal.** *YOLO ML backend for Label Studio* (Label Studio documentation, 2026). https://labelstud.io/guide/ml_tutorials/yolo.html. Accessed 2026-12-30.
Annotation: Support table showing `RectangleLabels` (detection) supports both YOLO import and export; the rest of the page is about pre-labeling with a YOLO ML backend, which Week 11 does not use. Helps separate *dataset export* from *model-assisted annotation*.

## (c) TPU-MLIR, CV181x/SG2002, and board runtime

**20. Sophgo.** *TPU-MLIR* (GitHub repository, 2026). https://github.com/sophgo/tpu-mlir. Accessed 2026-12-30.
Annotation: Open-source MLIR compiler for Sophgo TPUs with PyTorch, ONNX, TFLite, and Caffe front ends; entry points `model_transform.py`, `run_calibration.py`, `model_deploy.py`. The module used TPU-MLIR v1.28.1-20260429; `model_transform.py --help` lists `--add_postprocess` including `yolov11`/`yolov8` and `model_deploy.py --help` lists `--processor cv181x`.

**21. Sophgo.** *TPU-MLIR Quick Start, Appendix 02: CV18xx Guidance* (2026). https://github.com/sophgo/tpu-mlir/blob/master/docs/quick_start/source_en/Appx.02_cv18xx_guide.rst. Accessed 2026-12-30.
Annotation: Official ONNX → MLIR → calibration → `.cvimodel` flow for CV18xx: `model_transform` with mean/scale/`pixel_format`/`keep_aspect_ratio`, `run_calibration` with 100–1000 images, `model_deploy --quantize INT8 --processor <chip> --calibration_table ... --tolerance 0.85,0.45`, BF16/INT8 support, static shapes (no dynamic shapes), `model_tool --combine`, and runtime sample names. Its examples use `cv183x`; `cv181x` is accepted by the toolchain (verified).

**22. Sophgo.** *TPU-MLIR Quick Start — Use Tensor Computing Processor for Postprocessing* (`09_add_postprocess.rst`, 2026). https://github.com/sophgo/tpu-mlir/blob/master/docs/quick_start/source_en/09_add_postprocess.rst. Accessed 2026-12-30.
Annotation: Documents `--add_postprocess` for YOLO/SSD, the inserted `top.YoloDetection` op and output layout `[batch, 1, keep_topk, 7]`, and — critically — states that processors currently supporting this function include **BM1684X, BM1688, and CV186X** (not CV18xx). The module's CV181x test confirmed the limitation at runtime.

**23. Sophgo.** *TPU-MLIR Quick Start — Quantization* (`07_quantization.rst`, 2026). https://github.com/sophgo/tpu-mlir/blob/master/docs/quick_start/source_en/07_quantization.rst. Accessed 2026-12-30.
Annotation: Calibration and mixed-precision workflows: calibration tables, sensitivity analysis, `search_qtable`, and `--quantize_table` (layer-name + F32/F16/BF16/INT8). Background for troubleshooting the INT8 score collapse; the module's fix was the raw-head export plus CPU postprocessing, not a quantization table.

**24. Sophgo.** *cviruntime* (GitHub repository, 2026). https://github.com/sophgo/cviruntime. Accessed 2026-12-30.
Annotation: On-device runtime library and `CVI_NN_*` API (`CVI_NN_RegisterModel`, `CVI_NN_GetInputOutputTensors`, `CVI_NN_Forward`, `CVI_NN_CleanupModel`) used by the board app outline. The CV181x simulator error in the module exposed the runtime's `yolo_detection.cpp` three-input constraint, consistent with the repository's source.

**25. Sipeed.** *LicheeRV Nano* (Sipeed Wiki, 2026). https://wiki.sipeed.com/hardware/en/lichee/RV_Nano/1_intro.html. Accessed 2026-12-30.
Annotation: Vendor board specification used throughout the course: SG2002, 1 TOPS INT8 NPU (supports BF16), 2 Gbit = 256 MiB DDR3 ("256 MB"), 1 GHz selectable C906/A53 big core, 700 MHz C906, 4-lane MIPI CSI; warns that beta PCB revision 70405 is limited to 0.5 TOPS.

**26. Seeed Studio.** *YOLO11n Model Conversion for reCamera* (reCamera Wiki, 2026). https://wiki.seeedstudio.com/model_conversion_guide/. Accessed 2026-12-30.
Annotation: Third-party (but vendor-hosted) end-to-end CV181x YOLO11n walkthrough: ONNX opset downgrade, `model_transform` with six raw head `--output_names`, `run_calibration` on ~100 images, `model_deploy --quantize INT8 --processor cv181x --quant_input --fuse_preprocess --customization_format RGB_PACKED --aligned_input`. It postprocesses on the CPU and does not use `--add_postprocess` — matching the raw-head approach that worked in our host runs.

**27. Hu, P., Lu, M., Wang, L., & Jiang, G.** *TPU-MLIR: A Compiler for TPU Using MLIR* (2022). arXiv:2210.15016. https://arxiv.org/abs/2210.15016. Accessed 2026-12-30.
Annotation: Design paper describing the MLIR dialect stack and lowering/quantization pipeline behind `model_transform`, `run_calibration`, and `model_deploy`; optional background for Session 2.

## (d) Evaluation references and foundational papers

**28. COCO Consortium.** *COCO — Detection Evaluation* (2026). https://cocodataset.org/#detection-eval. Accessed 2026-12-30.
Annotation: Definition of the COCO detection protocol: IoU-based matching, AP averaged over IoU thresholds 0.50:0.05:0.95, area ranges (small/medium/large), and max detections per image. It is the reference behind the mAP@0.5 and mAP@0.5:0.95 conventions reported by Ultralytics.

**29. Redmon, J., Divvala, S., Girshick, R., & Farhadi, A.** *You Only Look Once: Unified, Real-Time Object Detection* (2016). arXiv:1506.02640. https://arxiv.org/abs/1506.02640. Accessed 2026-12-30.
Annotation: The original single-stage YOLO detector paper: one regression network predicts boxes and class probabilities in a single pass. Historical context for why YOLO is the natural edge detector family; modern YOLO11 training details come from Ultralytics documentation.

**30. Lin, T.-Y., et al.** *Microsoft COCO: Common Objects in Context* (2014). arXiv:1405.0312. https://arxiv.org/abs/1405.0312. Accessed 2026-12-30.
Annotation: The dataset and evaluation setting behind COCO pretraining and the mAP protocol; useful background when reading YOLO11's published COCO numbers. Optional further reading.

## (e) OpenCV utilities

**31. OpenCV.** *imgproc.hpp — Image Processing module header* (OpenCV 4.x, 2026). https://github.com/opencv/opencv/blob/4.x/modules/imgproc/include/opencv2/imgproc.hpp. Accessed 2026-12-30.
Annotation: Official OpenCV source header declaring `cv::rectangle`, `cv::putText`, and related drawing functions used by the demo/Exercise visualizations. The rendered documentation at `docs.opencv.org` returned HTTP 403 to automated checks in this build environment, so this official GitHub source was verified instead.

**32. OpenCV.** *opencv-python* (GitHub repository, 2026). https://github.com/opencv/opencv-python. Accessed 2026-12-30.
Annotation: Official Python bindings repository for the `opencv-python` package used in the demos (`cv2.imread`, `cv2.imwrite`, `cv2.resize`, `cv2.cvtColor`, `cv2.rectangle`, `cv2.putText`); the module was verified with 4.11.0.

## Notes on unverified or inaccessible sources

- The Sophgo *CV180X/CV181X YOLO Series Algorithm Deployment Guide* PDF URLs found through search returned HTTP 404 on 2026-12-30 and are therefore not cited as verified.
- The Label Studio web UI, its browser exporter, and the YOLO ML backend were not run; their behavior is cited from the documentation and the SDK source, and the module's sample file is labelled synthetic.
- No LicheeRV Nano hardware was used. TPU-MLIR results are host compiler/simulator outputs; on-board latency, memory, and thermal numbers remain to be measured.
