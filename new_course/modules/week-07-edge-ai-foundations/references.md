# Week 7 References — Edge AI & Hardware Foundations

This list supports the Week 7 module and the bridge into Weeks 8–10. Use section (a) for board and chip facts, section (b) for the compiler/runtime path, section (c) for the papers behind optimization levers, and section (d) for benchmarking and deployment practice.

Every URL below was resolved with an HTTP HEAD/GET check on **2026-12-30**; arXiv identifiers are given where applicable. Vendor wikis are updated over time, and the SG2002 datasheet is preliminary; when sources conflict, prefer the Technical Reference Manual and the Sipeed wiki, and record the uncertainty. "Verified" means the source supports the statement; it does not mean every page was read end to end.

## (a) Board, SoC, and hardware documentation

**1. Sipeed.** *LicheeRV Nano — Introduction* (Sipeed Wiki, 2026). https://wiki.sipeed.com/hardware/en/lichee/RV_Nano/1_intro.html. Accessed 2026-12-30.
Annotation: Primary vendor source for the Week 7 SG2002 facts: 1 TOPS INT8 NPU supporting BF16; 2 Gbit (256 MiB; labelled "256 MB") DDR3 SiP; 1 GHz big core selectable between RISC-V C906 and Arm Cortex-A53; 700 MHz RISC-V C906 minor core; 25–300 MHz 8051 low-power core; 4-lane MIPI CSI input; 100M RJ45 on E variants; Wi-Fi 6 + BLE on W variants; Buildroot Linux or Debian; dimensions 22.86 × 35.56 mm. It also states that beta PCB revision 70405 is limited to 0.5 TOPS and that 1.0 TOPS is not guaranteed stable on that revision.

**2. Sipeed.** *LicheeRV Nano — Unboxing Experience* (Sipeed Wiki, 2026). https://wiki.sipeed.com/hardware/en/lichee/RV_Nano/2_unbox.html. Accessed 2026-12-30.
Annotation: Describes the B, E, W, and WE versions and the accessory kit (camera model 3754, 3/5/7/10-inch displays, ribbon cables). Supports the Week 7 kit-check slide: choose the network variant (Wi-Fi 6/BLE or 100M Ethernet) and the 4-lane MIPI CSI camera before ordering.

**3. Sipeed.** *LicheeRV Nano — Image Collection* (Sipeed Wiki, 2026). https://wiki.sipeed.com/hardware/en/lichee/RV_Nano/3_images.html. Accessed 2026-12-30.
Annotation: Lists the official SDK images, mainline Buildroot images (work in progress), and the Debian Sid-based image used for board bring-up in Week 10. Confirms the Buildroot/Debian operating-system choices in the Session 1 SG2002 slide.

**4. Sipeed.** *LicheeRV Nano — Peripheral* (Sipeed Wiki, 2026). https://wiki.sipeed.com/hardware/en/lichee/RV_Nano/5_peripheral.html. Accessed 2026-12-30.
Annotation: Bring-up details for UART0, USB CDC ACM, USB RNDIS networking, and Ethernet/mDNS (`ssh root@lpirvnano-XXXX.local`), plus audio. Useful for Week 10 when students connect to the board; no board work is required in Week 7.

**5. Sipeed.** *LicheeRV Nano — Multimedia Framework (MMF) Development Guide* (Sipeed Wiki, 2026). https://wiki.sipeed.com/hardware/en/lichee/RV_Nano/8_mmf_development_guide.html. Accessed 2026-12-30.
Annotation: Introduces the MMF APIs for video input/output, ISP, and hardware encode/decode used in later camera-pipeline work. Background for the final-project “camera → preprocess → NPU → output” architecture described in Week 7 Session 2.

**6. Sophgo.** *SG2002 Technical Reference Manual v1.02* (release, 2025). https://github.com/sophgo/sophgo-doc/releases/tag/sg2002-trm-v1.02. Accessed 2026-12-30.
Annotation: Release page for the SG2002 TRM (Chinese and English PDFs, published 2025-02-27). This is the authoritative register-level reference for the chip; consult it when the wiki or a third-party page disagrees with the datasheet.

**7. Sophgo.** *SG2002 Preliminary Datasheet V1.0-alpha (Chinese)* (2023). https://cn.dl.sipeed.com/fileList/LICHEE/LicheeRV_Nano/07_Datasheet/SG2002_Preliminary_Datasheet_V1.0-alpha_CN.pdf. Accessed 2026-12-30.
Annotation: Vendor preliminary datasheet confirming the ~1.0 TOPS INT8 TPU, pin-selectable 1 GHz C906/Cortex-A53 main cores, 700 MHz C906 coprocessor, and 2 Gbit (256 MiB) DDR3. It is preliminary and Chinese-language, so cross-check against the TRM and the Sipeed wiki before quoting a number.

**8. Sipeed.** *LicheeRV-Nano-Build* (GitHub repository, 2026). https://github.com/sipeed/LicheeRV-Nano-Build. Accessed 2026-12-30.
Annotation: Board SDK and image-build repository; its README shows `defconfig sg2002_licheervnano_sd` for the C906 build and `sg2002_licheea53nano_sd` for the A53 build, documenting the pin-selectable big-core choice in build commands. Starting point for Week 10 board work.

## (b) Compiler, runtime, and deployment toolchain

**9. Sophgo.** *TPU-MLIR* (GitHub repository, 2026). https://github.com/sophgo/tpu-mlir. Accessed 2026-12-30.
Annotation: Open-source MLIR compiler for Sophgo TPUs with PyTorch, ONNX, TFLite, and Caffe front ends. The mainline README documents `bmodel` output for BM-series targets; the CV18xx appendix covers the SG2002-class `.cvimodel` path used in this course.

**10. Sophgo.** *TPU-MLIR Quick Start, Appendix 02: CV18xx Guidance* (2026). https://github.com/sophgo/tpu-mlir/blob/master/docs/quick_start/source_en/Appx.02_cv18xx_guide.rst. Accessed 2026-12-30.
Annotation: The key toolchain source for Week 7 Session 2. It states that CV18xx supports ONNX and Caffe (not TFLite), supports BF16 and symmetric INT8, uses `model_transform` → `run_calibration --dataset <folder> --input_num <n>` (normally around 100–1000 images) → `model_deploy --quantize INT8 --calibration_table ... --processor ...` → `.cvimodel`, and shows the `cviruntime` sample. Its worked example uses `cv183x`; the processor list in `model_deploy.py` (entry 11) includes `cv181x`, the Week 9 target for the SG2002.

**11. Sophgo.** *TPU-MLIR: `model_deploy.py`* (source, 2026). https://github.com/sophgo/tpu-mlir/blob/master/python/tools/model_deploy.py. Accessed 2026-12-30.
Annotation: Source of the supported `--processor` choices, which include `cv183x`, `cv182x`, `cv181x`, and `cv180x` (alongside BM-series targets), and the `--quantize` choices (F32, BF16, F16, INT8, ...). This is the page to check before claiming a processor name or flag in a command plan.

**12. Sophgo.** *cviruntime* (GitHub repository, 2026). https://github.com/sophgo/cviruntime. Accessed 2026-12-30.
Annotation: Runtime library for loading and executing `.cvimodel` files on the board. Week 10 uses it to run the compiled model; Week 7 Session 2 names it as the stage-6 runtime in the pipeline.

**13. Sophgo.** *cviruntime.h* (source, 2026). https://github.com/sophgo/cviruntime/blob/master/include/cviruntime.h. Accessed 2026-12-30.
Annotation: Declares the `CVI_NN_*` API used in the Week 7 runtime skeleton and Week 10: `CVI_NN_RegisterModel`, `CVI_NN_GetInputOutputTensors`, `CVI_NN_Forward` (and async variants), `CVI_NN_CloneModel`, and `CVI_NN_CleanupModel`.

**14. Hu, P., Lu, M., Wang, L., & Jiang, G.** *TPU-MLIR: A Compiler for TPU Using MLIR* (2022). arXiv:2210.15016. https://arxiv.org/abs/2210.15016. Accessed 2026-12-30.
Annotation: Design paper for TPU-MLIR; optional depth on how an ONNX graph is lowered and quantized before compilation. Week 7 only needs the front-end/back-end shape of the pipeline, not the compiler internals.

**15. Sophgo.** *TPU-MLIR Quick Start, Appendix 07: Supported Operations* (2026). https://github.com/sophgo/tpu-mlir/blob/master/docs/quick_start/source_en/Appx.07_supported_ops.rst. Accessed 2026-12-30.
Annotation: Entry point to the list of operators supported by TPU-MLIR; the page includes a build-generated table, so the authoritative list for a given release is the generated file in that checkout. This is why Week 7 treats the operator audit as version-specific and requires confirming `GridSample`, `NonMaxSuppression`, and other non-standard ops rather than assuming support.

**16. Seeed Studio.** *Deploy Monocular Depth Estimation (FastDepth INT8)* (reCamera wiki, 2026). https://wiki.seeedstudio.com/recamera_deploy_monocular_depth/. Accessed 2026-12-30.
Annotation: Detailed third-party walkthrough of the SG2002/CV181x-style flow on a related camera board: `--processor cv181x`, `run_calibration.py`, `model_deploy.py`, `.cvimodel`, and `cviruntime` calls. Useful for anticipating Week 9 errors; it is not a vendor specification, so prefer entries 10–13 for authoritative flags.

**17. Ultralytics.** *Export YOLO Models to ONNX, TensorRT and Other Runtimes* (2026). https://docs.ultralytics.com/modes/export/. Accessed 2026-12-30.
Annotation: Shows how YOLO models are exported to ONNX and other formats; relevant to the Week 11 capstone (YOLO → ONNX → TPU-MLIR), not to the Week 7 planning lab.

## (c) Foundational papers

**18. Jacob, B., et al.** *Quantization and Training of Neural Networks for Efficient Integer-Arithmetic-Only Inference* (2018). arXiv:1712.05877. https://arxiv.org/abs/1712.05877. Accessed 2026-12-30.
Annotation: Introduces affine quantization with scale and zero point and integer-arithmetic-only inference, the basis for the Week 8 quantization math previewed in Week 7 Session 2; also covers quantization-aware training for accuracy recovery.

**19. Han, S., Mao, H., & Dally, W. J.** *Deep Compression: Compressing Deep Neural Networks with Pruning, Trained Quantization and Huffman Coding* (2015). arXiv:1510.00149. https://arxiv.org/abs/1510.00149. Accessed 2026-12-30.
Annotation: Combines pruning, weight sharing/quantization, and Huffman coding; the course's example of optimization as a pipeline of complementary levers rather than a single trick.

**20. Han, S., Pool, J., Tran, J., & Dally, W. J.** *Learning both Weights and Connections for Efficient Neural Networks* (2015). arXiv:1506.02626. https://arxiv.org/abs/1506.02626. Accessed 2026-12-30.
Annotation: Foundational unstructured pruning work; supports the Week 7 distinction between sparse values and dense storage (and why unstructured zeros do not automatically speed up dense NPU kernels).

**21. Hinton, G., Vinyals, O., & Dean, J.** *Distilling the Knowledge in a Neural Network* (2015). arXiv:1503.02531. https://arxiv.org/abs/1503.02531. Accessed 2026-12-30.
Annotation: Introduces knowledge distillation, where a small student learns from a large teacher's soft targets; the source for the distillation row of the Session 2 optimization overview.

**22. Li, H., Kadav, A., Durdanovic, I., Samet, H., & Graf, H. P.** *Pruning Filters for Efficient ConvNets* (2017). arXiv:1608.08710. https://arxiv.org/abs/1608.08710. Accessed 2026-12-30.
Annotation: Structured filter pruning that removes whole convolutional filters; illustrates why structured pruning can speed up dense hardware while unstructured sparsity usually cannot without sparse support.

**23. Krishnamoorthi, R.** *Quantizing Deep Convolutional Networks for Efficient Inference: A Whitepaper* (2018). arXiv:1806.08342. https://arxiv.org/abs/1806.08342. Accessed 2026-12-30.
Annotation: Practical CNN quantization whitepaper covering per-channel weight quantization, asymmetric activations, and calibration; background for the Week 8 static-PTQ settings and the Week 7 quantization overview.

**24. Nagel, M., et al.** *A White Paper on Neural Network Quantization* (2021). arXiv:2106.08295. https://arxiv.org/abs/2106.08295. Accessed 2026-12-30.
Annotation: Modern PTQ and QAT pipeline with calibration and per-channel details; optional deeper reading after the Session 2 dynamic/static/QAT comparison.

**25. Gholami, A., et al.** *A Survey of Quantization Methods for Efficient Neural Network Inference* (2021). arXiv:2103.13630. https://arxiv.org/abs/2103.13630. Accessed 2026-12-30.
Annotation: Broad survey of quantization schemes, granularities, and hardware support; background for choices beyond INT8.

## (d) Benchmarking and deployment practice

**26. Reddi, V. J., et al.** *MLPerf Inference Benchmark* (2019). arXiv:1911.02549. https://arxiv.org/abs/1911.02549. Accessed 2026-12-30.
Annotation: Benchmark methodology for machine-learning inference systems, including rules for fair comparison and statistical reporting; supports the Week 7 Session 2 benchmark-planning discussion (warm-up, repeated runs, median/p95, target hardware) and the “measure on the target” message.

**27. MLCommons.** *MLPerf Inference: Datacenter* (2026). https://mlcommons.org/benchmarks/inference-datacenter/. Accessed 2026-12-30.
Annotation: Official benchmark suite and rules page; useful for students who want to see how industry defines load scenarios, latency constraints, and quality targets. Not a dataset for the course labs.

**28. ONNX.** *Introduction to ONNX* (ONNX documentation, 2026). https://onnx.ai/onnx/intro/. Accessed 2026-12-30.
Annotation: Describes the ONNX graph/IR model and operator sets; this is the export target that Week 8 produces and Week 9's TPU-MLIR consumes. Week 7 introduces it only as the interchange stage.

**29. ONNX Runtime.** *Quantize ONNX Models* (2026). https://onnxruntime.ai/docs/performance/model-optimizations/quantization.html. Accessed 2026-12-30.
Annotation: Official workflow guide for `quantize_dynamic` and `quantize_static`, QOperator vs QDQ, calibration, and signedness combinations. Week 8 turns this into the lab; Week 7 uses it to distinguish dynamic from static PTQ accurately.

**30. PyTorch.** *torch.onnx* (PyTorch 2.13 documentation, 2026). https://docs.pytorch.org/docs/2.13/onnx.html. Accessed 2026-12-30.
Annotation: API reference for `torch.onnx.export` in the pinned PyTorch version, including opset selection and `input_names`/`output_names`. Week 8 uses this for the export lab; Week 7 references the stage without executing it.

---

### Note on source status

- **Verified in Week 7 planning:** entries 1–6, 8–13, and 15 were used for the SG2002 facts, the board variant/kit lists, the TPU-MLIR CV18xx command names, the processor choices, and the `cviruntime` API. Entries 16–30 are supporting references or Week 8–11 background.
- **Not executed in Week 7:** no TPU-MLIR compilation, no `cviruntime` inference, and no ONNX export is run in this module. The Week 7 demos are pure Python/NumPy calculations and planning checks; Weeks 8–10 execute the toolchain.
- **Uncertainty to flag:** the SG2002 datasheet is preliminary; the Sipeed wiki lists BLE 5.4 on its introduction page while the unboxing page says BT 5.2, so Week 7 says “Wi-Fi 6 + BLE” without a version. Beta revision 70405 is limited to 0.5 TOPS. The CV18xx guide's worked example uses `cv183x`, while the supported processor list includes `cv181x`; Week 9 should confirm the exact processor string for the course's installed TPU-MLIR version and record it in the conversion log.
