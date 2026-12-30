/*
 * cviruntime_runner.c - LicheeRV Nano / SG2002 board-side runner SKELETON
 *
 * STATUS: NOT compiled or executed in this course package. It requires the
 * LicheeRV Nano board SDK (cviruntime headers + library), a cross-compiler,
 * and a .cvimodel compiled for the SG2002/CV18xx path (TPU-MLIR
 * --processor cv181x). See board/README.md.
 *
 * API names and signatures follow sophgo/cviruntime include/cviruntime.h:
 *   CVI_NN_RegisterModel, CVI_NN_GetInputOutputTensors, CVI_NN_Forward,
 *   CVI_NN_CleanupModel, and the CVI_NN_Tensor* helpers.
 * Return codes: CVI_RC_SUCCESS (0) means success; see cvitpu_debug.h.
 *
 * WHAT THIS SKELETON DOES
 *   1. Registers a .cvimodel.
 *   2. Prints every input/output tensor's name, fmt, shape, count, mem_size,
 *      qscale, zero_point, and pixel_format. Inspect these before filling data.
 *   3. Fills the first input tensor from a raw byte file (optional argv[2]),
 *      or zero-fills it. This is a placeholder, NOT preprocessing: see the
 *      TODO below and match your training preprocessing contract exactly.
 *   4. Runs one warm-up forward plus N timed blocking forwards and prints the
 *      mean time. Timings from this skeleton are raw cviruntime forward times;
 *      a complete benchmark also times capture, preprocess, postprocess, and
 *      output, and records memory and temperature (see capstone templates).
 *   5. Prints the first output tensor summary (argmax and softmax probability
 *      for a 10-class FP32 classifier) and cleans up.
 *
 * BUILD (illustrative only - adapt paths to your board SDK):
 *   ${CROSS_CC} -O2 -I${CVIRUNTIME_INCLUDE} cviruntime_runner.c \
 *       -L${CVIRUNTIME_LIB} -lcviruntime -lm -o cviruntime_runner
 */
#define _POSIX_C_SOURCE 200809L
#include <cviruntime.h>
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

static double now_ms(void) {
  struct timespec ts;
  clock_gettime(CLOCK_MONOTONIC, &ts);
  return (double)ts.tv_sec * 1000.0 + (double)ts.tv_nsec / 1e6;
}

static const char *fmt_name(CVI_FMT fmt) {
  switch (fmt) {
    case CVI_FMT_FP32: return "fp32";
    case CVI_FMT_INT32: return "int32";
    case CVI_FMT_UINT32: return "uint32";
    case CVI_FMT_BF16: return "bf16";
    case CVI_FMT_INT16: return "int16";
    case CVI_FMT_UINT16: return "uint16";
    case CVI_FMT_INT8: return "int8";
    case CVI_FMT_UINT8: return "uint8";
    default: return "unknown";
  }
}

static void print_tensor(const char *role, int idx, CVI_TENSOR *tensor) {
  CVI_SHAPE shape = CVI_NN_TensorShape(tensor);
  printf("%s[%d] name=%s fmt=%s count=%zu mem_size=%zu qscale=%.6f zero_point=%d pixel_format=%d shape=[",
         role, idx, CVI_NN_TensorName(tensor), fmt_name(tensor->fmt),
         CVI_NN_TensorCount(tensor), CVI_NN_TensorSize(tensor),
         CVI_NN_TensorQuantScale(tensor), CVI_NN_TensorQuantZeroPoint(tensor),
         (int)tensor->pixel_format);
  for (size_t s = 0; s < shape.dim_size; ++s) {
    printf("%s%d", s ? "," : "", shape.dim[s]);
  }
  printf("]\n");
}

static int read_exact(const char *path, void *dst, size_t nbytes) {
  FILE *file = fopen(path, "rb");
  if (file == NULL) return -1;
  size_t got = fread(dst, 1, nbytes, file);
  fclose(file);
  return got == nbytes ? 0 : -1;
}

static int run_forward(CVI_MODEL_HANDLE model, CVI_TENSOR *inputs,
                       int32_t input_num, CVI_TENSOR *outputs,
                       int32_t output_num) {
  CVI_RC rc = CVI_NN_Forward(model, inputs, input_num, outputs, output_num);
  if (rc != CVI_RC_SUCCESS) {
    fprintf(stderr, "CVI_NN_Forward failed: rc=%d\n", rc);
    return -1;
  }
  return 0;
}

int main(int argc, char **argv) {
  if (argc < 2) {
    fprintf(stderr, "usage: %s <model.cvimodel> [input_bytes.bin] [--runs N]\n", argv[0]);
    return 1;
  }
  const char *model_path = argv[1];
  const char *input_blob = NULL;
  int runs = 1;
  for (int i = 2; i < argc; ++i) {
    if (strcmp(argv[i], "--runs") == 0 && i + 1 < argc) {
      runs = atoi(argv[++i]);
    } else if (argv[i][0] != '-' && input_blob == NULL) {
      input_blob = argv[i];
    }
  }
  if (runs < 1) runs = 1;

  CVI_MODEL_HANDLE model = NULL;
  CVI_RC rc = CVI_NN_RegisterModel(model_path, &model);
  if (rc != CVI_RC_SUCCESS) {
    fprintf(stderr, "CVI_NN_RegisterModel failed: rc=%d\n", rc);
    return 2;
  }

  CVI_TENSOR *inputs = NULL;
  CVI_TENSOR *outputs = NULL;
  int32_t input_num = 0;
  int32_t output_num = 0;
  rc = CVI_NN_GetInputOutputTensors(model, &inputs, &input_num, &outputs, &output_num);
  if (rc != CVI_RC_SUCCESS) {
    fprintf(stderr, "CVI_NN_GetInputOutputTensors failed: rc=%d\n", rc);
    CVI_NN_CleanupModel(model);
    return 2;
  }

  printf("model   : %s\n", model_path);
  printf("tensors : %d input(s), %d output(s)\n", input_num, output_num);
  for (int i = 0; i < input_num; ++i) print_tensor("input", i, &inputs[i]);
  for (int i = 0; i < output_num; ++i) print_tensor("output", i, &outputs[i]);

  if (input_num < 1 || output_num < 1) {
    fprintf(stderr, "model has no input or no output tensor\n");
    CVI_NN_CleanupModel(model);
    return 3;
  }

  /*
   * TODO(capstone): real preprocessing.
   * Fill inputs[0] with the camera frame preprocessed exactly like training
   * (resize, channel order, normalization, and any quantization required by
   * the input tensor's fmt/qscale/zero_point/pixel_format). For example, if
   * the input tensor is int8 with qscale s and zero_point z, quantize with
   * q = clamp(round(x / s) + z, -128, 127) as in the Week 8 quantization
   * formulas. Confirm the contract in your conversion log and tensor info;
   * do not assume a float input buffer works. The Week 9 TinyCNN example
   * reported an int8 1x1x28x28 input (qscale 0.022216) and an fp32 1x10
   * output ("logits_Gemm_f32"), but always read the tensors at runtime.
   */
  void *input_ptr = CVI_NN_TensorPtr(&inputs[0]);
  size_t input_bytes = CVI_NN_TensorSize(&inputs[0]);
  if (input_blob != NULL) {
    if (read_exact(input_blob, input_ptr, input_bytes) != 0) {
      fprintf(stderr, "could not read %zu bytes from %s\n", input_bytes, input_blob);
      CVI_NN_CleanupModel(model);
      return 3;
    }
    printf("input   : copied raw buffer %s (%zu bytes)\n", input_blob, input_bytes);
  } else {
    memset(input_ptr, 0, input_bytes);
    printf("input   : zero-filled %zu bytes (placeholder - add preprocessing)\n", input_bytes);
  }

  /* Warm-up (not timed), then timed blocking forwards. */
  if (run_forward(model, inputs, input_num, outputs, output_num) != 0) {
    CVI_NN_CleanupModel(model);
    return 4;
  }
  double t0 = now_ms();
  for (int r = 0; r < runs; ++r) {
    if (run_forward(model, inputs, input_num, outputs, output_num) != 0) {
      CVI_NN_CleanupModel(model);
      return 4;
    }
  }
  double elapsed_ms = now_ms() - t0;
  printf("forward : %d timed run(s), total %.3f ms, mean %.3f ms (blocking forward only)\n",
         runs, elapsed_ms, elapsed_ms / (double)runs);

  /* Summarize the first output tensor for a small FP32 classifier. */
  if (outputs[0].fmt == CVI_FMT_FP32 && CVI_NN_TensorCount(&outputs[0]) > 0 &&
      CVI_NN_TensorCount(&outputs[0]) <= 1024) {
    const float *logits = (const float *)CVI_NN_TensorPtr(&outputs[0]);
    size_t count = CVI_NN_TensorCount(&outputs[0]);
    size_t best = 0;
    double sum_exp = 0.0;
    for (size_t i = 0; i < count; ++i) {
      if (logits[i] > logits[best]) best = i;
    }
    for (size_t i = 0; i < count; ++i) {
      sum_exp += exp((double)logits[i] - (double)logits[best]);
    }
    printf("output  : argmax=%zu logit=%.4f softmax=%.4f (other outputs: apply your label map)\n",
           best, logits[best], 1.0 / sum_exp);
  } else {
    printf("output  : non-FP32 or large output tensor; postprocess it in your application\n");
  }

  CVI_NN_CleanupModel(model);
  return 0;
}
