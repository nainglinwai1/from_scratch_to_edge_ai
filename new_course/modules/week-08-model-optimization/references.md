# Week 8 References — Model Optimization in Practice

This list supports the Week 8 module and the Week 9–10 LicheeRV Nano bridge. Use
section (a) when you need exact API names, argument defaults, or version-specific
behavior — the module is verified on PyTorch 2.13.0, ONNX 1.17.0, ONNX Runtime
1.20.1, and NumPy 1.26.4; use section (b) for the concepts and trade-offs behind
each technique; use section (c) for SG2002 hardware and the TPU-MLIR deployment
path; and treat section (d) as optional depth. Every URL below was opened and
checked on 2026-12-30, and arXiv identifiers are given where applicable.
Documentation sites follow the latest release, so when a live page and the pinned
package disagree, the versioned source file or the installed function signature is
authoritative.

## (a) Official documentation and tools

**1. PyTorch.** *torch.export-based ONNX Exporter* (PyTorch 2.13 documentation, 2026). https://docs.pytorch.org/docs/2.13/onnx_export.html. Accessed 2026-12-30.
Annotation: Overview of PyTorch's ONNX export path; it states that `dynamo=True` is the recommended default since PyTorch 2.9, whereas Week 8 deliberately pins `dynamo=False`. Read it for opset selection and the status of the legacy TorchScript exporter.

**2. PyTorch.** *torch.onnx* (PyTorch 2.13 documentation, 2026). https://docs.pytorch.org/docs/2.13/onnx.html. Accessed 2026-12-30.
Annotation: Full API reference for `torch.onnx.export` for the pinned PyTorch version, including the `dynamo` default, `opset_version=None` guidance, `input_names`/`output_names`, and the deprecated `training` option. This is the page to quote when checking export arguments.

**3. PyTorch.** *torch.nn.utils.prune.l1_unstructured* (PyTorch 2.13 documentation, 2026). https://docs.pytorch.org/docs/2.13/generated/torch.nn.utils.prune.l1_unstructured.html. Accessed 2026-12-30.
Annotation: Reference for Exercise 3: magnitude-based unstructured pruning with a float fraction or an integer count, which adds `weight_orig` and `weight_mask` buffers until `prune.remove` is applied.

**4. PyTorch.** *Pruning Tutorial* (PyTorch Tutorials, 2026). https://docs.pytorch.org/tutorials/intermediate/pruning_tutorial.html. Accessed 2026-12-30.
Annotation: Hands-on walkthrough of pruning a module, inspecting masks, and making pruning permanent with `prune.remove`. Useful preparation for Exercise 3.

**5. ONNX.** *Introduction to ONNX* (ONNX 1.25.0 documentation, 2026). https://onnx.ai/onnx/intro/. Accessed 2026-12-30.
Annotation: Describes the ONNX graph and IR model and operator sets; this is the export target consumed by both ONNX Runtime and TPU-MLIR. Opset-17 semantics used in this module were checked against the installed ONNX 1.17.0.

**6. ONNX.** *onnx.checker* (ONNX 1.25.0 documentation, 2026). https://onnx.ai/onnx/api/checker.html. Accessed 2026-12-30.
Annotation: Documents `onnx.checker.check_model`, the validation step used after export; `full_check=True` additionally runs shape inference.

**7. ONNX.** *QuantizeLinear* (ONNX 1.25.0 documentation, 2026). https://onnx.ai/onnx/operators/onnx__QuantizeLinear.html. Accessed 2026-12-30.
Annotation: Defines `y = saturate((x / y_scale) + y_zero_point)` with round-to-nearest-even, output dtype ranges, and per-axis quantization; version 13 is the schema used by opset 17. This is the operator specification behind the affine quantization formula in Session 1, and its ties-to-even rule differs from the ties-away-from-zero convention in the hand-worked example (x = -0.90 gives q = 9 in ONNX Runtime).

**8. ONNX.** *DequantizeLinear* (ONNX 1.25.0 documentation, 2026). https://onnx.ai/onnx/operators/onnx__DequantizeLinear.html. Accessed 2026-12-30.
Annotation: Defines `y = (x - x_zero_point) * x_scale` and per-axis behavior; the inverse mapping behind the `x_hat = s(q - z)` formula.

**9. ONNX.** *DynamicQuantizeLinear* (ONNX 1.25.0 documentation, 2026). https://onnx.ai/onnx/operators/onnx__DynamicQuantizeLinear.html. Accessed 2026-12-30.
Annotation: Specifies the operator that computes activation scale and zero point at inference time; it appears in the dynamic INT8 graph and explains the per-call overhead measured in the demo.

**10. ONNX Runtime.** *Quantize ONNX models* (2026). https://onnxruntime.ai/docs/performance/model-optimizations/quantization.html. Accessed 2026-12-30.
Annotation: Official workflow guide for `quantize_dynamic` and `quantize_static`, QOperator versus QDQ, calibration methods, and supported signedness combinations (U8U8, U8S8, S8S8). It states that S8S8 with QDQ is the default setting and that per-channel quantization can improve accuracy when weight ranges are wide.

**11. Microsoft ONNX Runtime.** *quantize.py at v1.20.1* (2024). https://github.com/microsoft/onnxruntime/blob/v1.20.1/onnxruntime/python/tools/quantization/quantize.py. Accessed 2026-12-30.
Annotation: Pinned source for the exact 1.20.1 signatures and defaults: `quantize_dynamic(weight_type=QInt8, per_channel=False)` and `quantize_static(quant_format=QDQ, activation_type=QInt8, weight_type=QInt8, per_channel=False)`. Use this when a live documentation page describes a newer release.

**12. Microsoft ONNX Runtime.** *calibrate.py at v1.20.1* (2024). https://github.com/microsoft/onnxruntime/blob/v1.20.1/onnxruntime/python/tools/quantization/calibrate.py. Accessed 2026-12-30.
Annotation: Pinned 1.20.1 source for `CalibrationDataReader` (`get_next`, iteration helpers, `set_range`) and the calibration algorithms. It confirms that the base class and `quantize_static` neither define nor call `rewind()`.

**13. Microsoft ONNX Runtime.** *Release ONNX Runtime v1.20.1* (2024). https://github.com/microsoft/onnxruntime/releases/tag/v1.20.1. Accessed 2026-12-30.
Annotation: Release notes for the exact runtime version used in the reference run with `CPUExecutionProvider`.

**14. ONNX Runtime.** *Tune performance* (2026). https://onnxruntime.ai/docs/performance/tune-performance.html. Accessed 2026-12-30.
Annotation: Session options, threading, and profiling guidance for latency measurements; supports the lab protocol of warm-up runs, fixed thread settings, and repeated timed runs.

## (b) Foundational papers

**15. Jacob, B., et al.** *Quantization and Training of Neural Networks for Efficient Integer-Arithmetic-Only Inference* (2018). arXiv:1712.05877. https://arxiv.org/abs/1712.05877. Accessed 2026-12-30.
Annotation: Introduces affine quantization with scale and zero point and integer-arithmetic-only inference — the basis for the Session 1 formula — plus quantization-aware training for accuracy recovery.

**16. Han, S., Mao, H., & Dally, W. J.** *Deep Compression: Compressing Deep Neural Networks with Pruning, Trained Quantization and Huffman Coding* (2015). arXiv:1510.00149. https://arxiv.org/abs/1510.00149. Accessed 2026-12-30.
Annotation: Combines pruning, weight sharing/quantization, and Huffman coding; the course's example of treating optimization as a pipeline of complementary levers.

**17. Han, S., Pool, J., Tran, J., & Dally, W. J.** *Learning both Weights and Connections for Efficient Neural Networks* (2015). arXiv:1506.02626. https://arxiv.org/abs/1506.02626. Accessed 2026-12-30.
Annotation: Foundational unstructured pruning work; supports Exercise 3's distinction between sparse values and dense storage.

**18. Li, H., Kadav, A., Durdanovic, I., Samet, H., & Graf, H. P.** *Pruning Filters for Efficient ConvNets* (2017). arXiv:1608.08710. https://arxiv.org/abs/1608.08710. Accessed 2026-12-30.
Annotation: Structured filter pruning that removes whole convolutional filters; illustrates why structured pruning can speed up dense hardware while unstructured sparsity usually cannot.

**19. Molchanov, P., Mallya, A., Tyree, S., Frosio, I., & Kautz, J.** *Importance Estimation for Neural Network Pruning* (2019). arXiv:1906.10771. https://arxiv.org/abs/1906.10771. Accessed 2026-12-30.
Annotation: Compares importance criteria for structured pruning, including Taylor-expansion estimates; optional depth for the pruning trade-off discussion in Lesson 1 §3.

**20. Hinton, G., Vinyals, O., & Dean, J.** *Distilling the Knowledge in a Neural Network* (2015). arXiv:1503.02531. https://arxiv.org/abs/1503.02531. Accessed 2026-12-30.
Annotation: Introduces knowledge distillation, where a student model is trained on a teacher's soft targets; the source for the distillation row of the optimization toolbox.

## (c) Edge hardware and deployment context

**21. Sipeed.** *LicheeRV Nano* (Sipeed Wiki, 2026). https://wiki.sipeed.com/hardware/en/lichee/RV_Nano/1_intro.html. Accessed 2026-12-30.
Annotation: Vendor board documentation for the SG2002 figures used in the guide: 1 TOPS INT8 NPU, 2 Gbit (256 MiB, labelled 256 MB) DDR3 SiP, and a 1 GHz big core selectable between RISC-V C906 and Arm Cortex-A53, plus a 700 MHz C906 core. It also warns that beta PCB revision 70405 is limited to 0.5 TOPS.

**22. Sophgo.** *SG2002 TRM v1.02* (2025). https://github.com/sophgo/sophgo-doc/releases/tag/sg2002-trm-v1.02. Accessed 2026-12-30.
Annotation: Release tag for the SG2002 Technical Reference Manual; the authoritative register-level document for Weeks 9–10 board and NPU work.

**23. Sophgo.** *SG2002 Preliminary Datasheet V1.0-alpha (Chinese)* (2023). https://cn.dl.sipeed.com/fileList/LICHEE/LicheeRV_Nano/07_Datasheet/SG2002_Preliminary_Datasheet_V1.0-alpha_CN.pdf. Accessed 2026-12-30.
Annotation: Vendor preliminary datasheet confirming a ~1.0 TOPS INT8 TPU, pin-selectable 1 GHz C906/Cortex-A53 main cores, a 700 MHz C906 coprocessor, and 2 Gbit (256 MiB, labelled 256 MB) DDR3. It is preliminary and Chinese-language, so cross-check details against the TRM and Sipeed wiki.

**24. Sophgo.** *TPU-MLIR* (GitHub repository, 2026). https://github.com/sophgo/tpu-mlir. Accessed 2026-12-30.
Annotation: Open-source MLIR compiler for Sophgo TPUs with PyTorch, ONNX, TFLite, and Caffe front ends. The mainline README describes `bmodel` output for BM-series targets, while the CV18xx appendix covers the SG2002-class `.cvimodel` path.

**25. Sophgo.** *TPU-MLIR Quick Start, Appendix 02: CV18xx Guidance* (2026). https://github.com/sophgo/tpu-mlir/blob/master/docs/quick_start/source_en/Appx.02_cv18xx_guide.rst. Accessed 2026-12-30.
Annotation: Official ONNX → MLIR → calibration → `.cvimodel` flow for CV18xx targets, covering BF16 and symmetric INT8, `--processor` selection (the supported toolchain list includes `cv181x`), and the CVI_NN runtime samples. This is the technical basis for the Week 9 bridge.

**26. Sophgo.** *cviruntime* (GitHub repository, 2026). https://github.com/sophgo/cviruntime. Accessed 2026-12-30.
Annotation: Runtime library for loading and running `.cvimodel` files; `include/cviruntime.h` declares `CVI_NN_RegisterModel`, `CVI_NN_GetInputOutputTensors`, `CVI_NN_Forward`, and `CVI_NN_CleanupModel`. This is the on-device API referenced in the Week 9–10 pipeline.

**27. Sipeed.** *LicheeRV-Nano-Build* (GitHub repository, 2026). https://github.com/sipeed/LicheeRV-Nano-Build. Accessed 2026-12-30.
Annotation: Board SDK and image-build repository for the LicheeRV Nano; the starting point for board-side deployment and cross-compilation in Week 10.

**28. Hu, P., Lu, M., Wang, L., & Jiang, G.** *TPU-MLIR: A Compiler For TPU Using MLIR* (2022). arXiv:2210.15016. https://arxiv.org/abs/2210.15016. Accessed 2026-12-30.
Annotation: Design paper for TPU-MLIR; optional background for how an ONNX graph is lowered and quantized before compilation.

**29. Seeed Studio.** *Deploy Monocular Depth Estimation (FastDepth INT8)* (reCamera wiki, 2026). https://wiki.seeedstudio.com/recamera_deploy_monocular_depth/. Accessed 2026-12-30.
Annotation: Third-party but unusually detailed walkthrough of the SG2002/CV181x flow on a reCamera: `--processor cv181x`, `run_calibration.py`, `model_deploy.py`, `.cvimodel`, and on-device `cviruntime` calls. Useful for anticipating Week 9 errors; not a vendor specification.

**30. Ultralytics.** *Export YOLO Models to ONNX, TensorRT and Other Runtimes* (2026). https://docs.ultralytics.com/modes/export/. Accessed 2026-12-30.
Annotation: Shows how YOLO models are exported to ONNX and other formats; relevant to the Week 11 capstone pipeline (YOLO → ONNX → TPU-MLIR), not to Week 8's TinyCNN lab.

## (d) Optional further reading

**31. Krishnamoorthi, R.** *Quantizing deep convolutional networks for efficient inference: A whitepaper* (2018). arXiv:1806.08342. https://arxiv.org/abs/1806.08342. Accessed 2026-12-30.
Annotation: Practical CNN quantization whitepaper covering per-channel weight quantization, asymmetric activations, and calibration; supports the static PTQ configuration used in the lab.

**32. Nagel, M., et al.** *A White Paper on Neural Network Quantization* (2021). arXiv:2106.08295. https://arxiv.org/abs/2106.08295. Accessed 2026-12-30.
Annotation: Modern PTQ and QAT pipeline with calibration and per-channel details; deeper reading after Session 1's dynamic/static/QAT comparison.

**33. Gholami, A., et al.** *A Survey of Quantization Methods for Efficient Neural Network Inference* (2021). arXiv:2103.13630. https://arxiv.org/abs/2103.13630. Accessed 2026-12-30.
Annotation: Broad survey of quantization schemes, granularities, and hardware support; background for choices beyond INT8.

**34. Liang, T., et al.** *Pruning and Quantization for Deep Neural Network Acceleration: A Survey* (2021). arXiv:2101.09671. https://arxiv.org/abs/2101.09671. Accessed 2026-12-30.
Annotation: Survey tying pruning and quantization together; useful for comparing the optimization levers in Lesson 1 §3.

**35. Gou, J., Yu, B., Maybank, S. J., & Tao, D.** *Knowledge Distillation: A Survey* (2021). arXiv:2006.05525. https://arxiv.org/abs/2006.05525. Accessed 2026-12-30.
Annotation: Comprehensive distillation survey; optional reading after the one-paragraph knowledge-distillation introduction.

**36. Blalock, D., et al.** *What is the State of Neural Network Pruning?* (2020). arXiv:2003.03033. https://arxiv.org/abs/2003.03033. Accessed 2026-12-30.
Annotation: Critical review of pruning results and benchmark methodology; reinforces the week's theme that measurements must be comparable and fair.

**37. Wu, H., et al.** *Integer Quantization for Deep Learning Inference: Principles and Empirical Evaluation* (2020). arXiv:2004.09602. https://arxiv.org/abs/2004.09602. Accessed 2026-12-30.
Annotation: Empirical whitepaper on integer quantization trade-offs such as calibration and per-channel scaling; optional deeper dive for students who want to tune PTQ.

**38. Cheng, Y., Wang, D., Zhou, P., & Zhang, T.** *A Survey of Model Compression and Acceleration for Deep Neural Networks* (2017). arXiv:1710.09282. https://arxiv.org/abs/1710.09282. Accessed 2026-12-30.
Annotation: Older survey covering pruning, quantization, low-rank factorization, and compact architectures; broad historical context.

**39. Reddi, V. J., et al.** *MLPerf Inference Benchmark* (2019). arXiv:1911.02549. https://arxiv.org/abs/1911.02549. Accessed 2026-12-30.
Annotation: Benchmark methodology for machine-learning inference systems, including rules for fair comparison and statistical reporting; supports the benchmark-discipline section and the "measure on target hardware" message.
