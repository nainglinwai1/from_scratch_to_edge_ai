# Week 9 References — Compiling for the SG2002 NPU with TPU-MLIR

This list supports the Week 9 module and the Week 10–12 LicheeRV Nano work. Section
(a) covers the compiler, pipeline commands, preprocessing, calibration, and operator
support; section (b) covers the runtime, the SG2002/CV181x hardware, and a worked
deployment guide; section (c) covers ONNX, quantization, and the theoretical
background; section (d) covers Docker setup. Every URL below was opened and checked
with an HTTP request on **2026-12-30**. Documentation sites follow the latest release,
so when a live page and the pinned Week 9 environment disagree, the verified run
(`TPU-MLIR v1.28.1-20260429` in `sophgo/tpuc_dev:v3.4`) and its archived logs are
authoritative for this module.

## (a) TPU-MLIR compiler documentation

**1. Sophgo.** *TPU-MLIR* (GitHub repository). https://github.com/sophgo/tpu-mlir. Accessed 2026-12-30.
Annotation: Main repository for the MLIR-based TPU compiler, including the Python
entry points used in Week 9 (`model_transform.py`, `run_calibration.py`,
`model_deploy.py`), documentation sources, and installation guidance. Use it to trace
the pipeline stages and to check the Docker-based workflow.

**2. Sophgo.** *TPU-MLIR Appendix.02: CV18xx Guidance.*
https://github.com/sophgo/tpu-mlir/blob/master/docs/quick_start/source_en/Appx.02_cv18xx_guide.rst. Accessed 2026-12-30.
Annotation: The primary CV18xx deployment guide. It defines the preprocessing formula
`y = (x − mean) × scale`, states that CV18xx supports BF16 and symmetric INT8 (ONNX
and Caffe, not TFLite), recommends roughly 100–1,000 calibration images, and shows
the verified command pattern (`--processor cv183x` in the example, `--tolerance
0.85,0.45`). It also documents cvimodel runtime usage and the `CVI_NN_*` examples.

**3. Sophgo.** *TPU-MLIR Calibration.*
https://github.com/sophgo/tpu-mlir/blob/master/docs/developer_manual/source_en/07_calibration.rst. Accessed 2026-12-30.
Annotation: Explains why activation ranges are collected, the calibration workflow,
data screening (about 100–200 representative images in the training set), the KL
divergence histogram method with auto-tuning, and other threshold algorithms. It also
names `tpuc_dev:v3.4` and `tpuc_dev:v3.4.6-cuda`, and states that calibration
preprocessing comes from the MLIR. This is the source for the table header fields
seen in Week 9.

**4. Sophgo.** *TPU-MLIR Appendix.07: Supported Operations.*
https://github.com/sophgo/tpu-mlir/blob/master/docs/quick_start/source_en/Appx.07_supported_ops.rst. Accessed 2026-12-30.
Annotation: Entry point for the supported-operator list. The page includes a
build-generated table, so the exact operator set should be checked against the
installed version. It supports the Week 9 warning that unsupported operators may
fail conversion or fall back to CPU and that graphs should be audited before
compiling.

**5. Sophgo.** *TPU-MLIR Appendix.01: Reference for Converting a Model to ONNX.*
https://github.com/sophgo/tpu-mlir/blob/master/docs/quick_start/source_en/Appx.01_to_onnx_convert.rst. Accessed 2026-12-30.
Annotation: Reference for the ONNX handoff that precedes TPU-MLIR: converting
PyTorch, TensorFlow, and PaddlePaddle models to ONNX inside the Docker container.
Useful when students need to re-export their Week 8 model before compiling.

**6. TPU-MLIR Team.** *TPU-MLIR: A Compiler for TPU Using MLIR* (2022).
arXiv:2210.15016. https://arxiv.org/abs/2210.15016. Accessed 2026-12-30.
Annotation: The compiler's design paper. It describes the MLIR-based multi-level IR,
the lowering pipeline from framework graphs to TPU instructions, and the calibration
and quantization design. Read it for the architecture behind the three command-line
tools used in the lab.

**7. LLVM Project.** *MLIR — Multi-Level Intermediate Representation.*
https://mlir.llvm.org/. Accessed 2026-12-30.
Annotation: Documentation for the compiler infrastructure on which TPU-MLIR is
built. Useful for understanding dialects, passes, and why the `.mlir` file is a
readable intermediate representation rather than an ONNX file or binary.

## (b) Runtime, hardware, and deployment practice

**8. Sophgo.** *cviruntime* (GitHub repository). https://github.com/sophgo/cviruntime. Accessed 2026-12-30.
Annotation: The runtime library that loads `.cvimodel` files on the board. Its
README and tree contain the C/C++ implementation, headers, and runtime samples. Week
10 links against `libcviruntime` to run the Week 9 cvimodel.

**9. Sophgo.** *cviruntime C API header (`cviruntime.h`).*
https://github.com/sophgo/cviruntime/blob/master/include/cviruntime.h. Accessed 2026-12-30.
Annotation: Authoritative declarations for the Week 10 preview:
`CVI_NN_RegisterModel`, `CVI_NN_GetInputOutputTensors`, `CVI_NN_Forward`, and
`CVI_NN_CleanupModel`, plus the `CVI_TENSOR` structure with `sys_mem`, `shape`,
`fmt`, `qscale`, `zero_point`, and `pixel_format`. The exact signatures in the
lesson and slides come from this header.

**10. CVITEK / Sophgo.** *CVITEK TPU SDK Development Guide* (version 1.5.10, Chinese;
CV183x/CV182x/CV181x/CV180x). https://github.com/sophgo/cviruntime/blob/master/doc/cvitek_tpu_sdk_development_manual.md. Accessed 2026-12-30.
Annotation: Development manual covering the runtime API, tensor formats, pixel
formats, and model loading/forwarding for the CV18xx family. It confirms the
INT8/BF16 datapath support and lists the `CVI_NN_*` runtime functions.

**11. Sipeed.** *LicheeRV Nano* (Sipeed Wiki).
https://wiki.sipeed.com/hardware/en/lichee/RV_Nano/1_intro.html. Accessed 2026-12-30.
Annotation: Board introduction used for the course hardware facts: SG2002 with a
1 GHz RISC-V C906 or Arm A53 big core, a 700 MHz C906 coprocessor, a 1 TOPS INT8 NPU
supporting BF16, 2 Gbit (256 MByte, written "256 MB") DDR3, and camera/display
interfaces. It grounds the memory and NPU constraints discussed in Week 9.

**12. Sophgo.** *SG2002 Technical Reference Manual v1.02 release.*
https://github.com/sophgo/sophgo-doc/releases/tag/sg2002-trm-v1.02. Accessed 2026-12-30.
Annotation: Release page for the SG2002 TRM (English and Chinese PDFs). Use it for
register-level or subsystem detail beyond the course's scope; the course cites only
the SoC-level facts confirmed by the wiki and datasheet.

**13. Sophgo.** *SG2002 Datasheet* (sophgo-hardware repository).
https://github.com/sophgo/sophgo-hardware/tree/master/SG200X/04_SG2002/01_SG2002_Datasheet. Accessed 2026-12-30.
Annotation: Vendor datasheet folder for the SG2002 (English/Chinese documents,
pinout, and hardware guides). It is the primary reference for device specifications
and packaging; useful if students need to verify a hardware claim.

**14. Seeed Studio.** *Deploy Monocular Depth Estimation (FastDepth INT8) on reCamera.*
https://wiki.seeedstudio.com/recamera_deploy_monocular_depth/. Accessed 2026-12-30.
Annotation: A complete community/vendor workflow on an SG2002/CV181x device:
`model_transform.py` with explicit mean/scale and pixel format, `run_calibration.py`
with 500 images, `model_deploy.py --quantize INT8 --processor cv181x --tolerance
0.85,0.45`, the two validation gates, `.cvimodel` sizes, and `cviruntime` on the
device. The Week 9 module's Docker/venv mount pattern and command shapes mirror this
guide; its numbers are specific to FastDepth and are not reused.

## (c) ONNX, quantization, and background

**15. ONNX.** *Introduction to ONNX.* https://onnx.ai/onnx/intro/. Accessed 2026-12-30.
Annotation: Overview of the ONNX graph/IR model and operator sets. It explains the
portable graph representation that Week 8 exports and TPU-MLIR consumes. The module
uses ONNX 1.17.0 on the host and opset 17 for TinyCNN.

**16. ONNX.** *onnx.checker.* https://onnx.ai/onnx/api/checker.html. Accessed 2026-12-30.
Annotation: Reference for `onnx.checker.check_model`, used after export and in
Exercise 1 to validate protobuf structure, types, and shapes. It checks graph
validity, not numerical equivalence or accuracy.

**17. ONNX.** *QuantizeLinear.*
https://onnx.ai/onnx/operators/onnx__QuantizeLinear.html. Accessed 2026-12-30.
Annotation: Specification of ONNX quantization: `y = saturate((x / y_scale) +
y_zero_point)`, round-to-nearest-even, saturation ranges (`int8: [−128, 127]`,
`uint8: [0, 255]`), and per-tensor/per-axis scales. It defines the Week 8 QDQ
semantics that TPU-MLIR does **not** reuse, and explains why the rounding rule in
hand examples differs at exact ties.

**18. ONNX Runtime.** *Quantize ONNX Models.*
https://onnxruntime.ai/docs/performance/model-optimizations/quantization.html. Accessed 2026-12-30.
Annotation: Official guide for `quantize_dynamic` and `quantize_static`, QDQ versus
QOperator, calibration, and supported signedness combinations. It is the Week 8
reference for the ORT static INT8 QDQ baseline (116,881 B) compared with the Week 9
INT8 cvimodel (111,984 B).

**19. Jacob, B., Kligys, S., Chen, B., Zhu, M., Tang, M., Howard, A., Adam, H., &
Kalenichenko, D.** *Quantization and Training of Neural Networks for Efficient
Integer-Arithmetic-Only Inference* (2018). arXiv:1712.05877.
https://arxiv.org/abs/1712.05877. Accessed 2026-12-30.
Annotation: Foundational affine-quantization paper: scale `s`, zero point `z`,
integer-only inference, and quantization-aware training. Week 8 used its affine
formulas; Week 9 contrasts them with TPU-MLIR's symmetric INT8 (zero point 0).

**20. Krishnamoorthi, R.** *Quantizing Deep Convolutional Networks for Efficient
Inference: A Whitepaper* (2018). arXiv:1806.08342.
https://arxiv.org/abs/1806.08342. Accessed 2026-12-30.
Annotation: Practical overview of post-training quantization, per-channel weight
quantization, calibration, and QAT. Useful background for why calibration data must
represent deployment and why accuracy drops when ranges are chosen poorly.

## (d) Docker and build environment

**21. Docker.** *Bind mounts.*
https://docs.docker.com/engine/storage/bind-mounts/. Accessed 2026-12-30.
Annotation: Explains mounting a host directory into a container. Week 9 mounts the
TPU-MLIR venv at `/workspace/tpu_env` and a work folder at `/workspace/work` so the
container can read the artifacts and write results back; the docs describe the
read-only and path behavior used by the lab.

**22. Docker.** *Host network driver.*
https://docs.docker.com/engine/network/drivers/host/. Accessed 2026-12-30.
Annotation: Documents `--network host`, which removes network isolation and uses the
host's network stack. The module recommends it (Linux) when a container cannot
resolve hosts during `pip install`, matching the verified toolchain setup; it is also
the flag used in the lab's Docker command.

**23. Docker Hub.** *sophgo/tpuc_dev.* https://hub.docker.com/r/sophgo/tpuc_dev. Accessed 2026-12-30.
Annotation: Container image page for Sophgo's TPU-MLIR development environment. The
Week 9 verified run uses tag `v3.4` (Python 3.10 inside); students pull it with
`docker pull sophgo/tpuc_dev:v3.4` for the optional Docker rebuild in Demo 2.
