# Week 12 References — Final Project & Showcase

This list supports the Week 12 capstone studio, the showcase, and the course
capstone package (`capstone/`). Use section (a) for the hardware and toolchain
behind the LicheeRV Nano deployment path; section (b) for the documentation and
benchmarking standards the capstone is graded against; section (c) for responsible
AI, risk, and production context; and section (d) for the Week 11 data workflow
referenced in the lessons. Every URL below was opened and checked on 2026-12-30;
live documentation follows the latest release, so when a live page and a pinned
tool version disagree, the installed tool and its source are authoritative.

## (a) Hardware, compiler, and runtime

**1. Sipeed.** *LicheeRV Nano — Introduction* (Sipeed Wiki, 2026). https://wiki.sipeed.com/hardware/en/lichee/RV_Nano/1_intro.html. Accessed 2026-12-30.
Annotation: Vendor board documentation for the facts used throughout Week 12: SG2002 with a 1 TOPS INT8 NPU supporting BF16, 256 MiB (2 Gbit, written "256 MB") DDR3, a 1 GHz big core selectable between RISC-V C906 and Arm Cortex-A53, a 700 MHz C906 coprocessor, MIPI-CSI camera interface, and the warning that beta PCB revision **70405** is limited to 0.5 TOPS (and its Wi-Fi is not fully optimized). This is the citation for the board-revision caveat in the benchmark log and rubric.

**2. Sipeed.** *LicheeRV Nano — Unboxing and Accessories* (Sipeed Wiki, 2026). https://wiki.sipeed.com/hardware/en/lichee/RV_Nano/2_unbox.html. Accessed 2026-12-30.
Annotation: Unboxing guide that names the camera accessory (model 3754) and explains the WE version, camera ribbon mounting, and optional accessories. Used in `capstone/hardware-bom.md` to mark the supported camera SKU as "confirm in the Sipeed wiki at purchase time" and to list standoffs, ribbon cable, and the CSI interface.

**3. Sipeed.** *LicheeRV Nano — Peripherals* (Sipeed Wiki, 2026). https://wiki.sipeed.com/hardware/en/lichee/RV_Nano/5_peripheral.html. Accessed 2026-12-30.
Annotation: Board peripheral notes, including camera installation and Wi-Fi/serial basics. Useful for the troubleshooting table's "camera frame black, rotated, or wrong size" row and for the pre-flight checklist.

**4. Sipeed.** *LicheeRV-Nano-Build* (GitHub repository, 2026). https://github.com/sipeed/LicheeRV-Nano-Build. Accessed 2026-12-30.
Annotation: Board SDK and image-build repository. This is the starting point for the board image, cross-compilation environment, and runtime libraries referenced by the `board/README.md` skeleton; exact include/lib paths depend on the SDK release.

**5. Sophgo.** *SG2002 TRM v1.02* (GitHub release, 2025). https://github.com/sophgo/sophgo-doc/releases/tag/sg2002-trm-v1.02. Accessed 2026-12-30.
Annotation: Release tag for the SG2002 Technical Reference Manual — the authoritative register-level document behind the NPU and memory facts used in the lessons and capstone package.

**6. Sophgo.** *TPU-MLIR* (GitHub repository, 2026). https://github.com/sophgo/tpu-mlir. Accessed 2026-12-30.
Annotation: Open-source MLIR compiler for Sophgo TPUs with PyTorch, ONNX, TFLite, and Caffe front ends. The mainline README describes `bmodel` output for BM-series targets while the CV18xx appendix covers the SG2002-class `.cvimodel` path. This is the source for the capstone's deployment chain and operator-support caveats.

**7. Sophgo.** *TPU-MLIR Quick Start, Appendix 02: CV18xx Guidance* (2026). https://github.com/sophgo/tpu-mlir/blob/master/docs/quick_start/source_en/Appx.02_cv18xx_guide.rst. Accessed 2026-12-30.
Annotation: Official ONNX → MLIR → BF16 or symmetric INT8 → `.cvimodel` flow for CV18xx targets, including the preprocessing form `y = (x − mean) × scale` (scale as multiplier), `--processor` selection (the supported list includes `cv181x`), and the runtime sample suite (classifier, BF16, fused preprocess, multi-batch) shipped in `cvitek_tpu_sdk`. This is the technical basis for the conversion-log fields and the Week 9 reference commands quoted in the lessons.

**8. Sophgo.** *cviruntime* (GitHub repository, 2026). https://github.com/sophgo/cviruntime. Accessed 2026-12-30.
Annotation: Runtime library for loading and running `.cvimodel` files. The header declares the four functions used in the board runner skeleton — `CVI_NN_RegisterModel`, `CVI_NN_GetInputOutputTensors`, `CVI_NN_Forward`, and `CVI_NN_CleanupModel` — plus tensor helpers (`CVI_NN_TensorPtr`, `CVI_NN_TensorSize`, `CVI_NN_TensorShape`, `CVI_NN_TensorQuantScale`, `CVI_NN_TensorQuantZeroPoint`).

**9. Sophgo.** *cviruntime: include/cviruntime.h* (source, 2026). https://github.com/sophgo/cviruntime/blob/master/include/cviruntime.h. Accessed 2026-12-30.
Annotation: Exact signatures, `CVI_TENSOR` fields (name, shape, fmt, count, mem_size, qscale, zero_point, pixel_format), `CVI_SHAPE`, and the helper prototypes used by `capstone/starter-code/board/cviruntime_runner.c`. `CVI_RC_SUCCESS` comes from `cvitpu_debug.h`, which `cviruntime.h` includes.

**10. Sophgo.** *cviruntime: TPU SDK Development Manual* (source, 2026). https://github.com/sophgo/cviruntime/blob/master/doc/cvitek_tpu_sdk_development_manual.md. Accessed 2026-12-30.
Annotation: Chinese-language development manual describing `CVI_TENSOR`, `CVI_SHAPE`, `CVI_FMT`, pixel formats, return codes, and the `CVI_NN_*` API semantics. Used to write the board README without inventing flags or behaviour; read the runtime header for the exact declarations.

## (b) Benchmarking, model exchange, and documentation standards

**11. MLCommons.** *MLPerf Inference Documentation* (2026). https://docs.mlcommons.org/inference/. Accessed 2026-12-30.
Annotation: Documentation for the MLPerf Inference benchmark suite — scenarios, metrics, and rules for fair, reproducible inference measurement. Useful background for the capstone's benchmark protocol: fixed workload, stated conditions, latency distributions, and accuracy constraints.

**12. MLCommons.** *MLPerf Inference* (GitHub repository, 2026). https://github.com/mlcommons/inference. Accessed 2026-12-30.
Annotation: Reference implementations and load generators for MLPerf Inference. Read for how large benchmarks separate accuracy evaluation from performance runs and report target percentiles; the capstone adapts the same discipline to a single small model.

**13. ONNX.** *Introduction to ONNX* (ONNX 1.25 documentation, 2026). https://onnx.ai/onnx/intro/. Accessed 2026-12-30.
Annotation: Describes the ONNX graph and operator-set model. The course pins opset 17 for export; this page is the general reference for the interchange format consumed by both ONNX Runtime and TPU-MLIR.

**14. ONNX.** *onnx.checker* (ONNX 1.25 documentation, 2026). https://onnx.ai/onnx/api/checker.html. Accessed 2026-12-30.
Annotation: Documents `onnx.checker.check_model`, used in Weeks 8–9 and referenced in the capstone's conversion log and README as the structural validation step before runtime or compiler checks.

**15. ONNX.** *QuantizeLinear* (ONNX 1.25 documentation, 2026). https://onnx.ai/onnx/operators/onnx__QuantizeLinear.html. Accessed 2026-12-30.
Annotation: Operator definition behind the QDQ graphs from Week 8: `y = saturate((x / y_scale) + y_zero_point)` with round-to-nearest-even and a version-13 schema in opset 17. Relevant when explaining why ONNX Runtime QDQ scales are not reused by TPU-MLIR's own symmetric calibration.

**16. ONNX Runtime.** *Quantize ONNX models* (2026). https://onnxruntime.ai/docs/performance/model-optimizations/quantization.html. Accessed 2026-12-30.
Annotation: Official guide to `quantize_dynamic` and `quantize_static`, QOperator vs QDQ, calibration, and signedness combinations. Background for the Week 8–9 comparison and for explaining the difference between ORT quantization and TPU-MLIR calibration.

**17. ONNX Runtime.** *Tune performance* (2026). https://onnxruntime.ai/docs/performance/tune-performance.html. Accessed 2026-12-30.
Annotation: Session options, threading, and profiling guidance. Supports the benchmark protocol's requirement to record device, runtime, and thread settings and to warm up before timing.

**18. Mitchell, M., Wu, S., Zaldivar, A., Barnes, P., Vasserman, L., Hutchinson, B., Spitzer, E., Raji, I. D., & Gebru, T.** *Model Cards for Model Reporting* (2019). arXiv:1810.03993. https://arxiv.org/abs/1810.03993. Accessed 2026-12-30.
Annotation: Introduces model cards: intended use, factors, metrics, evaluation and training data, quantitative analyses, ethical considerations, and caveats. The capstone's `model-card-template.md`, lesson section, and rubric Criterion 3 follow this structure.

**19. Gebru, T., Morgenstern, J., Vecchione, B., Vaughan, J. W., Wallach, H., Daumé III, H., & Crawford, K.** *Datasheets for Datasets* (2021). arXiv:1803.09010. https://arxiv.org/abs/1803.09010. Accessed 2026-12-30.
Annotation: Introduces dataset datasheets covering motivation, composition, collection, preprocessing, uses, distribution, and maintenance. The capstone's `dataset-card-template.md` and Exercise 1 use this structure plus course-specific consent, privacy, license, and split fields.

**20. Jacob, B., Kligys, S., Chen, B., Zhu, M., Tang, M., Howard, A., Adam, H., & Kalenichenko, D.** *Quantization and Training of Neural Networks for Efficient Integer-Arithmetic-Only Inference* (2018). arXiv:1712.05877. https://arxiv.org/abs/1712.05877. Accessed 2026-12-30.
Annotation: Foundational paper for affine quantization, scale/zero point, and integer-arithmetic-only inference. Supports the capstone's model/artifact choice discussion and the interpretation of accuracy deltas after INT8 compilation.

## (c) Responsible AI, risk, and production context

**21. National Institute of Standards and Technology.** *AI Risk Management Framework (AI RMF 1.0)* (2023). NIST AI 100-1. https://doi.org/10.6028/NIST.AI.100-1. Accessed 2026-12-30. (Overview: https://www.nist.gov/itl/ai-risk-management-framework.)
Annotation: Risk-management framework organized around govern, map, measure, and manage. Supports the capstone's risk register, limitations/threats section, and the "who is affected by an error" prompt in the model card and demo readiness exercise.

**22. OECD.** *OECD AI Principles* (2019, updated). https://oecd.ai/en/ai-principles. Accessed 2026-12-30.
Annotation: International principles for trustworthy AI — inclusive growth, human-centred values, transparency, robustness, and accountability. Useful framing for the publishing checklist (consent, privacy, honest claims, human oversight) in Session 2.

**23. Sculley, D., Holt, G., Golovin, D., Davydov, E., Phillips, T., Ebner, D., Chaudhary, V., Young, M., Crespo, J.-F., & Dennison, D.** *Hidden Technical Debt in Machine Learning Systems* (NeurIPS 2015). https://papers.nips.cc/paper_files/paper/2015/hash/86df7dcfd896fcaf2674f757a2463eba-Abstract.html. Accessed 2026-12-30.
Annotation: Describes the system-level costs around ML models: data dependencies, configuration debt, monitoring, and glue code. Supports the capstone's documentation and MLOps/monitoring next-step direction, and the argument that a model file is not the whole product.

**24. Google Cloud.** *MLOps: Continuous Delivery and Automation Pipelines in Machine Learning* (Architecture Center, 2026). https://cloud.google.com/architecture/mlops-continuous-delivery-and-automation-pipelines-in-machine-learning. Accessed 2026-12-30.
Annotation: Practical overview of MLOps levels, CI/CD for ML, and continuous training/monitoring. Background for the Session 2 "MLOps and monitoring" next-step direction and for the capstone's reproducibility focus.

## (d) Week 11 data workflow (referenced in Week 12)

**25. Ultralytics.** *Ultralytics Documentation* (2026). https://docs.ultralytics.com/. Accessed 2026-12-30.
Annotation: Documentation hub for the Ultralytics YOLO family used in Week 11 for custom detection training. Week 12 refers to the workflow only at a high level (Label Studio annotations → YOLO fine-tune → ONNX export → TPU-MLIR); see the Week 11 module for the exact commands.

**26. Ultralytics.** *Export Mode* (2026). https://docs.ultralytics.com/modes/export/. Accessed 2026-12-30.
Annotation: Documents exporting trained YOLO models to ONNX and related formats. Relevant to the capstone artifact list (`model.onnx` as the TPU-MLIR input) and to keeping the graph operator set simple for CV18xx compilation.

**27. Ultralytics.** *Benchmark Mode* (2026). https://docs.ultralytics.com/modes/benchmark/. Accessed 2026-12-30.
Annotation: Tools for measuring model speed and accuracy across formats and hardware. A useful reference for the "measure before you claim" habit, with the Week 12 caveat that vendor benchmark numbers do not replace a board-verified capstone measurement.

**28. HumanSignal.** *Label Studio Documentation* (2026). https://labelstud.io/guide/. Accessed 2026-12-30.
Annotation: User guide for the annotation tool used in Week 11 to build the custom dataset. Supports the capstone's dataset card, label rules, and consent/privacy discussion; the export guide (https://labelstud.io/guide/export.html) covers moving annotations into training formats.
