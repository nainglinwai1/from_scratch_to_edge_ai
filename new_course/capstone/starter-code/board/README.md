# Board Runner Skeleton — LicheeRV Nano / SG2002 (not run here)

`cviruntime_runner.c` is a **skeleton** for the board side of the capstone. It
is deliberately not compiled or executed in this course package: it needs the
LicheeRV Nano board SDK, a cross-compiler, and a `.cvimodel` compiled for the
SG2002/CV18xx path. Everything below is a requirement or a documented pointer,
not a claim that the commands were run.

## What the skeleton does

1. Loads a `.cvimodel` with `CVI_NN_RegisterModel`.
2. Reads the tensor metadata with `CVI_NN_GetInputOutputTensors` and prints
   each tensor's name, `fmt`, shape, `count`, `mem_size`, `qscale`,
   `zero_point`, and `pixel_format`.
3. Fills the first input tensor from a raw byte file (optional second argument)
   or zero-fills it as a placeholder. **This is not preprocessing** — see the
   `TODO(capstone)` in the source.
4. Runs one warm-up forward and N timed blocking forwards with
   `CVI_NN_Forward`, printing the mean forward time.
5. Prints the first output tensor's argmax and softmax probability for a
   small FP32 classifier, then releases the model with `CVI_NN_CleanupModel`.

The function names, signatures, struct fields, and return codes follow
`sophgo/cviruntime` `include/cviruntime.h` and `include/cvitpu_debug.h`.
`CVI_RC_SUCCESS` is `0`; other values are errors.

## Requirements

| Requirement | Why |
|---|---|
| LicheeRV Nano (SG2002) board with a working Linux image | Target hardware |
| `cviruntime` headers and shared library in your board SDK/image | Provides `cviruntime.h` and `libcviruntime` |
| Cross-compiler matching your board image (RISC-V or Arm, per your build) | Compile the runner for the board |
| A `.cvimodel` compiled for `cv181x` (INT8 or BF16) | Loaded by the runner |
| Your training preprocessing contract and class label map | Fill the input tensor correctly and interpret outputs |

The SG2002 has a pin-selectable 1 GHz RISC-V C906 or Arm Cortex-A53 big core,
a 700 MHz C906 coprocessor, a 1 TOPS INT8 NPU (BF16 supported), and 256 MiB
DDR3 SiP memory (vendor label "256 MB"). Beta PCB revision 70405 is documented
by Sipeed as limited to 0.5 TOPS. Check which image/core your board runs
before choosing a cross-compiler.

## Build and run (illustrative — adapt to your SDK)

The board SDK/image layout changes between releases; the course does not pin
one set of paths. Use the include directory, library directory, and compiler
that ship with your LicheeRV Nano image/SDK:

```bash
${CROSS_CC} -O2 -I${CVIRUNTIME_INCLUDE} cviruntime_runner.c \
    -L${CVIRUNTIME_LIB} -lcviruntime -lm -o cviruntime_runner
```

On the board:

```bash
# 1) Inspect the model/tensors (tools provided by the SDK / TPU-MLIR)
#    e.g. cvi_sample_model_info <model.cvimodel>, or model_tool --info
./cviruntime_runner <model.cvimodel> --runs 200
# 2) With a pre-produced raw input buffer (size must equal the printed mem_size):
./cviruntime_runner <model.cvimodel> <input.bin> --runs 200
```

The TPU-MLIR CV18xx guide documents four prebuilt runtime samples for the
CV18xx family — classifier, classifier BF16, classifier with fused
preprocessing, and multi-batch — and the `cvitek_tpu_sdk` release in which
they are provided. Use those samples as the reference for reading a JPEG,
preprocessing, and printing top-k labels on the board.

## Input contract warning

Read the printed tensor metadata before you fill the input buffer:

- The **Week 9 verified TinyCNN compile** (`tinycnn_cv181x_int8.cvimodel`,
  111,984 bytes) recorded an **int8** input tensor of shape `1×1×28×28` with
  `qscale ≈ 0.022216`, and a final **fp32** output tensor `1×10`
  (`logits_Gemm_f32`). That is what the compiler reported for that model.
- The TPU simulator evaluation for that model fed preprocessed normalized
  float tensors through the TPU-MLIR Python `model_runner`, not `cviruntime`
  on a board. Do not assume the board runtime accepts the same float buffer
  layout for an int8 input tensor.
- For a quantized input tensor, apply the model's input quantization
  (`q = clamp(round(x / s) + z)` with the tensor's `qscale` and `zero_point`,
  or use the SDK's preprocessing helpers) and confirm the result matches your
  training preprocessing. The exact API for camera capture and preprocessing
  on the board is covered by the board SDK samples and the Week 10/11
  pipeline.
- Keep the evaluation preprocessing identical to training: same resize,
  channel order (BGR vs RGB), normalization mean/std, and crop. A 5.0
  percentage point gap was recorded in Week 9 between normalized and raw
  pixel inputs on the first 200 test images (99.5% vs 94.5%); parity checks
  prevent this class of bug.

## Completing the runner for your capstone

Search for `TODO(capstone)` in the source and add:

1. **Camera capture** — V4L2/OpenCV or your Week 10 pipeline; timestamp frame
   capture for the end-to-end latency measurement.
2. **Preprocessing + input fill** — resize/normalize/quantize exactly as
   trained; write into `CVI_NN_TensorPtr(&inputs[0])` up to `CVI_NN_TensorSize`.
3. **Postprocessing** — softmax, top-k, confidence threshold, class labels,
   and your output/action (overlay, alert, actuation).
4. **Full benchmark loop** — record per-run inference latency, end-to-end
   latency, memory, and SoC temperature; warm up before timing; report mean,
   P50, P95, P99, FPS, and soak behaviour. Label the evidence as board-verified
   and record the board revision, core selection, runtime versions, and model
   hash in your benchmark log.

## Sources

- `sophgo/cviruntime` repository and `include/cviruntime.h` (API used here);
  `doc/cvitek_tpu_sdk_development_manual.md` (CVI_TENSOR, CVI_SHAPE, return
  codes, and API descriptions). https://github.com/sophgo/cviruntime
- Sophgo TPU-MLIR, Appendix 02 CV18xx Guidance — ONNX → MLIR → BF16/symmetric
  INT8 → `.cvimodel`, runtime sample list, and cvitek_tpu_sdk packages.
  https://github.com/sophgo/tpu-mlir/blob/master/docs/quick_start/source_en/Appx.02_cv18xx_guide.rst
- Sipeed LicheeRV Nano wiki — SG2002 specifications, beta revision 70405
  0.5 TOPS note, camera accessory, and board setup.
  https://wiki.sipeed.com/hardware/en/lichee/RV_Nano/1_intro.html
- Sipeed LicheeRV-Nano-Build — board SDK and image build.
  https://github.com/sipeed/LicheeRV-Nano-Build

Status: **skeleton, not executed**. Verified only for C syntax against an API
stub matching the documented `cviruntime.h` signatures; no board, no SDK, and
no `.cvimodel` execution is claimed.
