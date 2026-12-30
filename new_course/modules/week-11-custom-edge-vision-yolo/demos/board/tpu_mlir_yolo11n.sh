#!/usr/bin/env bash
# Week 11 — TPU-MLIR command template for a custom YOLO11n detector on CV181x/SG2002.
#
# Status: this exact command sequence was run on the host (Docker image
# sophgo/tpuc_dev:v3.4, TPU-MLIR v1.28.1-20260429) against the Demo 2 ONNX export
# and a 50-image calibration subset of the synthetic metal-defect training split.
# It has NOT been run on a LicheeRV Nano. See README.md for the verified results,
# including why the raw-head variant (two outputs) is used instead of output0.
#
# Layout expected inside the container's working directory (/workspace/work):
#   yolo11n_rawheads.onnx     from make_rawheads_onnx.py
#   calib/                    calibration images (deployment-domain, raw JPEG/PNG)
#   image/test.jpg            one representative test image
#
# Usage inside the container:
#   cd /workspace/work && bash tpu_mlir_yolo11n.sh

set -euo pipefail

NAME=yolo11n_raw
ONNX=yolo11n_rawheads.onnx
PROCESSOR=cv181x
QUANT=INT8

# 1) ONNX -> MLIR.  Preprocessing y = (x - mean) * scale is embedded in the graph;
#    for Ultralytics RGB 0-1 input use mean 0 and scale 1/255 (0.0039216).
#    `keep_aspect_ratio` letterboxes non-square images; our images are square 320.
model_transform.py \
  --model_name "${NAME}" \
  --model_def "${ONNX}" \
  --input_shapes "[[1,3,320,320]]" \
  --mean 0.0,0.0,0.0 \
  --scale 0.0039216,0.0039216,0.0039216 \
  --keep_aspect_ratio \
  --pixel_format rgb \
  --test_input image/test.jpg \
  --test_result "${NAME}_top.npz" \
  --mlir "${NAME}.mlir"

# 2) Calibration: 100-1,000 deployment-domain images are typical; 50 were used in the
#    host verification because the training split has only 56 images. Never use the
#    test split. The table is symmetric INT8 (TPU-MLIR chooses its own scales).
run_calibration.py "${NAME}.mlir" \
  --dataset calib \
  --input_num 50 \
  -o "${NAME}_cali_table"

# 3) Compile to a CV181x INT8 .cvimodel. The test input/reference let the compiler
#    compare simulator outputs against the float reference.
model_deploy.py \
  --mlir "${NAME}.mlir" \
  --quantize "${QUANT}" \
  --calibration_table "${NAME}_cali_table" \
  --processor "${PROCESSOR}" \
  --test_input "${NAME}_in_f32.npz" \
  --test_reference "${NAME}_top.npz" \
  --tolerance 0.85,0.45 \
  --model "${NAME}_${PROCESSOR}_${QUANT,,}.cvimodel"

# 4) Inspect the result (size, sections, ION memory).
model_tool --info "${NAME}_${PROCESSOR}_${QUANT,,}.cvimodel"

# 5) Simulator check on one preprocessed image (host only, not board latency):
#    produce an npz with key `images`, shape (1,3,320,320), RGB float32 /255,
#    then run:
#      model_runner.py --input sample.npz --model "${NAME}_${PROCESSOR}_${QUANT,,}.cvimodel" \
#        --output sample_out.npz
#    Decode: boxes = out['/model.23/Mul_2_output_0_Mul_f32'] (4, N);
#            logits = out['/model.23/Concat_1_output_0_Concat_f32'] (2, N);
#            scores = sigmoid(logits); then confidence filter + class-aware NMS.

echo "Done: ${NAME}_${PROCESSOR}_${QUANT,,}.cvimodel"
