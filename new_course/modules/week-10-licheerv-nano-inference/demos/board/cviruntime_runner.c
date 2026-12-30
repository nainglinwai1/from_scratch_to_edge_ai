/*
 * cviruntime_runner.c — minimal TinyCNN inference runner for the LicheeRV Nano
 *
 * Week 10 — Running Inference on the LicheeRV Nano (SG2002, CV181x TPU).
 *
 * STATUS: board-only source. It was NOT compiled or executed in the course
 * build environment because no LicheeRV Nano was attached. Build and run it on
 * the board (or cross-compile for the board) using the vendor toolchain and
 * the TPU SDK that matches your image. See README.md in this folder.
 *
 * API used (from Sophgo's cviruntime.h):
 *   CVI_NN_RegisterModel
 *   CVI_NN_GetModelTarget
 *   CVI_NN_GetInputOutputTensors
 *   CVI_NN_TensorPtr / CVI_NN_TensorCount / CVI_NN_TensorShape
 *   CVI_NN_Forward
 *   CVI_NN_CleanupModel
 *
 * Input contract for the Week 9 TinyCNN cvimodel:
 *   inputs[0]  FP32, count 784, shape [1, 1, 28, 28], NCHW
 *   values     x = (pixel / 255.0 - 0.1307) / 0.3081
 *   A raw binary file of 784 float32 values (3,136 bytes) is produced on the
 *   host by make_inputs.py.
 *
 * Output contract for the Week 9 TinyCNN cvimodel:
 *   outputs[0] FP32, count 10, 40 bytes, raw logits (no softmax).
 *   Runtime name and shape: logits_Gemm_f32, [1, 10, 1, 1].
 *   (The ONNX graph names it logits with shape [1, 10]; TPU-MLIR pads the
 *   runtime tensor to 4-D. The runner prints whatever the model exposes.)
 *
 * Usage:
 *   cviruntime_runner <model.cvimodel> <input.bin>
 *       [--label N] [--sample N] [--runs N] [--warmup W] [--temp-path PATH]
 *
 * Examples:
 *   ./cviruntime_runner tinycnn_cv181x_int8.cvimodel frame_000.bin --label 7
 *   ./cviruntime_runner tinycnn_cv181x_int8.cvimodel frame_000.bin \
 *       --runs 300 --warmup 20
 *
 * The runner prints machine-readable lines that week10_support.parse_benchmark_log
 * understands: MODEL, INPUT, OUTPUT, PRED, BENCH, RUN, THERMAL, MEMORY, CLEANUP.
 */

#define _POSIX_C_SOURCE 199309L /* clock_gettime(CLOCK_MONOTONIC) */

#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

#include "cviruntime.h"

#define DEFAULT_TEMP_PATH "/sys/class/thermal/thermal_zone0/temp"

static double now_ms(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec * 1000.0 + (double)ts.tv_nsec / 1e6;
}

static const char *fmt_name(CVI_FMT fmt) {
    switch (fmt) {
        case CVI_FMT_FP32:   return "FP32";
        case CVI_FMT_INT32:  return "INT32";
        case CVI_FMT_UINT32: return "UINT32";
        case CVI_FMT_BF16:   return "BF16";
        case CVI_FMT_INT16:  return "INT16";
        case CVI_FMT_UINT16: return "UINT16";
        case CVI_FMT_INT8:   return "INT8";
        case CVI_FMT_UINT8:  return "UINT8";
        default:             return "UNKNOWN";
    }
}

static void print_shape(const CVI_SHAPE *shape) {
    printf("[");
    for (size_t i = 0; i < shape->dim_size; i++) {
        printf("%s%d", i ? "," : "", shape->dim[i]);
    }
    printf("]");
}

/* Read a Linux thermal-zone value in millidegrees Celsius.
 * Returns 1 on success, 0 if the path cannot be read (thermal zones are
 * board/image specific). */
static int read_temp_c(const char *path, double *out_c) {
    FILE *f = fopen(path, "r");
    long milli = 0;
    if (!f) {
        return 0;
    }
    if (fscanf(f, "%ld", &milli) != 1) {
        fclose(f);
        return 0;
    }
    fclose(f);
    *out_c = (double)milli / 1000.0;
    return 1;
}

/* Read VmRSS from /proc/self/status in kB. Returns 1 on success. */
static int read_rss_kb(long *out_kb) {
    FILE *f = fopen("/proc/self/status", "r");
    char line[256];
    if (!f) {
        return 0;
    }
    while (fgets(line, sizeof(line), f)) {
        if (strncmp(line, "VmRSS:", 6) == 0) {
            long kb = 0;
            if (sscanf(line + 6, "%ld", &kb) == 1) {
                fclose(f);
                *out_kb = kb;
                return 1;
            }
        }
    }
    fclose(f);
    return 0;
}

static void usage(const char *program) {
    fprintf(stderr,
            "usage: %s <model.cvimodel> <input.bin> "
            "[--label N] [--sample N] [--runs N] [--warmup W] [--temp-path PATH]\n",
            program);
}

int main(int argc, char **argv) {
    if (argc < 3) {
        usage(argv[0]);
        return 2;
    }

    const char *model_file = argv[1];
    const char *input_file = argv[2];
    const char *temp_path = DEFAULT_TEMP_PATH;
    int label = -1;
    int sample_id = 0;
    int runs = 1;
    int warmup = 0;

    for (int i = 3; i < argc; i++) {
        if (strcmp(argv[i], "--label") == 0 && i + 1 < argc) {
            label = atoi(argv[++i]);
        } else if (strcmp(argv[i], "--sample") == 0 && i + 1 < argc) {
            sample_id = atoi(argv[++i]);
        } else if (strcmp(argv[i], "--runs") == 0 && i + 1 < argc) {
            runs = atoi(argv[++i]);
        } else if (strcmp(argv[i], "--warmup") == 0 && i + 1 < argc) {
            warmup = atoi(argv[++i]);
        } else if (strcmp(argv[i], "--temp-path") == 0 && i + 1 < argc) {
            temp_path = argv[++i];
        } else {
            fprintf(stderr, "unknown or incomplete option: %s\n", argv[i]);
            usage(argv[0]);
            return 2;
        }
    }
    if (runs < 1 || warmup < 0) {
        fprintf(stderr, "runs must be >= 1 and warmup >= 0\n");
        return 2;
    }

    /* 1. Register the cvimodel. This allocates ION memory for weights and
     *    command buffers; CVI_NN_CleanupModel releases it. */
    CVI_MODEL_HANDLE model = NULL;
    CVI_RC ret = CVI_NN_RegisterModel(model_file, &model);
    if (ret != CVI_RC_SUCCESS) {
        fprintf(stderr, "CVI_NN_RegisterModel failed for %s (err %d)\n",
                model_file, ret);
        return 1;
    }

    const char *target = CVI_NN_GetModelTarget(model);
    printf("MODEL file=%s target=%s\n", model_file, target ? target : "unknown");

    /* 2. Get input/output tensor metadata. This must be called before
     *    CVI_NN_Forward and allocates the tensor I/O buffers. */
    CVI_TENSOR *inputs = NULL;
    CVI_TENSOR *outputs = NULL;
    int32_t input_num = 0;
    int32_t output_num = 0;
    ret = CVI_NN_GetInputOutputTensors(model, &inputs, &input_num,
                                       &outputs, &output_num);
    if (ret != CVI_RC_SUCCESS || input_num < 1 || output_num < 1) {
        fprintf(stderr,
                "CVI_NN_GetInputOutputTensors failed (err %d, in %d, out %d)\n",
                ret, input_num, output_num);
        CVI_NN_CleanupModel(model);
        return 1;
    }

    for (int32_t i = 0; i < input_num; i++) {
        CVI_SHAPE shape = CVI_NN_TensorShape(&inputs[i]);
        printf("INPUT idx=%d name=%s fmt=%s count=%zu bytes=%zu shape=",
               i, inputs[i].name ? inputs[i].name : "?",
               fmt_name(inputs[i].fmt), CVI_NN_TensorCount(&inputs[i]),
               CVI_NN_TensorSize(&inputs[i]));
        print_shape(&shape);
        printf("\n");
    }
    for (int32_t i = 0; i < output_num; i++) {
        CVI_SHAPE shape = CVI_NN_TensorShape(&outputs[i]);
        printf("OUTPUT idx=%d name=%s fmt=%s count=%zu bytes=%zu shape=",
               i, outputs[i].name ? outputs[i].name : "?",
               fmt_name(outputs[i].fmt), CVI_NN_TensorCount(&outputs[i]),
               CVI_NN_TensorSize(&outputs[i]));
        print_shape(&shape);
        printf("\n");
    }

    CVI_TENSOR *input = &inputs[0];
    CVI_TENSOR *output = &outputs[0];

    /* This runner targets an FP32 input tensor (the Week 9 TinyCNN contract).
     * Quantized input tensors would need qscale/zero_point handling. */
    if (input->fmt != CVI_FMT_FP32) {
        fprintf(stderr, "expected inputs[0] fmt FP32, got %s\n",
                fmt_name(input->fmt));
        CVI_NN_CleanupModel(model);
        return 1;
    }
    size_t input_count = CVI_NN_TensorCount(input);
    size_t expected_bytes = input_count * sizeof(float);

    /* 3. Read the raw float32 input file produced by make_inputs.py. */
    FILE *fp = fopen(input_file, "rb");
    if (!fp) {
        fprintf(stderr, "cannot open input file: %s\n", input_file);
        CVI_NN_CleanupModel(model);
        return 1;
    }
    if (fseek(fp, 0, SEEK_END) != 0) {
        fclose(fp);
        CVI_NN_CleanupModel(model);
        return 1;
    }
    long file_size = ftell(fp);
    rewind(fp);
    if (file_size < 0 || (size_t)file_size != expected_bytes) {
        fprintf(stderr,
                "input file size %ld bytes != expected %zu bytes "
                "(count %zu x 4)\n",
                file_size, expected_bytes, input_count);
        fclose(fp);
        CVI_NN_CleanupModel(model);
        return 1;
    }
    float *host_buf = (float *)malloc(expected_bytes);
    if (!host_buf) {
        fprintf(stderr, "out of memory allocating %zu bytes\n", expected_bytes);
        fclose(fp);
        CVI_NN_CleanupModel(model);
        return 1;
    }
    size_t got = fread(host_buf, 1, expected_bytes, fp);
    fclose(fp);
    if (got != expected_bytes) {
        fprintf(stderr, "short read: %zu of %zu bytes\n", got, expected_bytes);
        free(host_buf);
        CVI_NN_CleanupModel(model);
        return 1;
    }

    /* 4. Copy the preprocessed float32 values into the input tensor buffer. */
    float *input_ptr = (float *)CVI_NN_TensorPtr(input);
    if (!input_ptr) {
        fprintf(stderr, "CVI_NN_TensorPtr(inputs[0]) returned NULL\n");
        free(host_buf);
        CVI_NN_CleanupModel(model);
        return 1;
    }
    memcpy(input_ptr, host_buf, expected_bytes);
    free(host_buf);

    /* 5. Forward once and print the top-2 logits (the model outputs raw
     *    logits; softmax is a postprocessing choice, not part of the runner). */
    ret = CVI_NN_Forward(model, inputs, input_num, outputs, output_num);
    if (ret != CVI_RC_SUCCESS) {
        fprintf(stderr, "CVI_NN_Forward failed (err %d)\n", ret);
        CVI_NN_CleanupModel(model);
        return 1;
    }
    if (output->fmt != CVI_FMT_FP32) {
        fprintf(stderr, "expected outputs[0] fmt FP32, got %s\n",
                fmt_name(output->fmt));
        CVI_NN_CleanupModel(model);
        return 1;
    }
    float *logits = (float *)CVI_NN_TensorPtr(output);
    size_t output_count = CVI_NN_TensorCount(output);
    if (!logits || output_count == 0) {
        fprintf(stderr, "output tensor is empty\n");
        CVI_NN_CleanupModel(model);
        return 1;
    }

    int best = 0;
    int second = -1;
    float best_v = logits[0];
    float second_v = -1e30f;
    for (size_t j = 1; j < output_count; j++) {
        float v = logits[j];
        if (v > best_v) {
            second = best;
            second_v = best_v;
            best = (int)j;
            best_v = v;
        } else if (v > second_v) {
            second = (int)j;
            second_v = v;
        }
    }

    printf("PRED sample=%d label=%d pred=%d", sample_id, label, best);
    if (label >= 0) {
        printf(" correct=%d", best == label ? 1 : 0);
    }
    printf(" top1_logit=%.6f top2_class=%d top2_logit=%.6f\n",
           (double)best_v, second, (double)second_v);

    /* 6. Optional timing loop: warm-up first, then timed forwards.
     *    Only CVI_NN_Forward is timed; file I/O and tensor metadata are not. */
    if (runs > 1 || warmup > 0) {
        printf("BENCH warmup=%d runs=%d batch=1\n", warmup, runs);
        for (int i = 1; i <= warmup; i++) {
            double t0 = now_ms();
            ret = CVI_NN_Forward(model, inputs, input_num, outputs, output_num);
            double t1 = now_ms();
            if (ret != CVI_RC_SUCCESS) {
                fprintf(stderr, "warmup forward %d failed (err %d)\n", i, ret);
                CVI_NN_CleanupModel(model);
                return 1;
            }
            printf("RUN phase=warmup idx=%d ms=%.4f\n", i, t1 - t0);
        }
        for (int i = 1; i <= runs; i++) {
            double t0 = now_ms();
            ret = CVI_NN_Forward(model, inputs, input_num, outputs, output_num);
            double t1 = now_ms();
            if (ret != CVI_RC_SUCCESS) {
                fprintf(stderr, "timed forward %d failed (err %d)\n", i, ret);
                CVI_NN_CleanupModel(model);
                return 1;
            }
            printf("RUN phase=timed idx=%d ms=%.4f\n", i, t1 - t0);

            /* Periodic observations. Omitted when the files are unavailable. */
            if (i % 50 == 0) {
                double temp_c = 0.0;
                if (read_temp_c(temp_path, &temp_c)) {
                    printf("THERMAL phase=timed idx=%d temp_c=%.1f\n", i, temp_c);
                }
                long rss_kb = 0;
                if (read_rss_kb(&rss_kb)) {
                    printf("MEMORY phase=timed idx=%d rss_kb=%ld\n", i, rss_kb);
                }
            }
        }
    }

    /* 7. Release the model and its ION allocations. */
    ret = CVI_NN_CleanupModel(model);
    if (ret != CVI_RC_SUCCESS) {
        fprintf(stderr, "CVI_NN_CleanupModel failed (err %d)\n", ret);
        return 1;
    }
    printf("CLEANUP status=ok\n");
    return 0;
}
