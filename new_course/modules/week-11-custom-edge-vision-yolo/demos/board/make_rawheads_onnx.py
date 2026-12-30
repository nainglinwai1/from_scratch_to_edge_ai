#!/usr/bin/env python3
"""Rewrite a YOLO11 ONNX export to expose raw detection heads for TPU-MLIR/CPU postprocessing.

Ultralytics' default detection export ends with:

    Concat(boxes_cxcywh[1,4,N], Sigmoid(class_logits)[1,2,N]) -> output0 [1,6,N]

On the CV181x INT8 path we measured two problems with that graph:

1. The final Sigmoid (feeding the class-score channels) is quantized to INT8 with a
   scale that maps all scores to zero (see ``README.md`` in this folder).
2. TPU-MLIR's ``--add_postprocess yolov11`` is accepted by ``model_transform.py`` but
   the CV181x runtime expects YOLOv3/v4-style three-input postprocessing and aborts.

This script produces a graph whose two outputs are the pre-sigmoid class logits and
the decoded box tensor:

    /model.23/Mul_2_output_0   [1, 4, N]  boxes (cx, cy, w, h) in input pixels
    /model.23/Concat_1_output_0 [1, 2, N] class logits (apply sigmoid on the CPU)

The tensor names are stable for an Ultralytics 8.4.x YOLO11 detection export with
``nms=None``; the script asserts they exist instead of guessing. The application then
computes ``scores = sigmoid(logits)``, concatenates boxes and scores, and runs the
same confidence filter + class-aware NMS used on the host.

Usage:
    python make_rawheads_onnx.py input.onnx yolo11n_rawheads.onnx
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import onnx
from onnx import TensorProto, helper

BOX_TENSOR = "/model.23/Mul_2_output_0"
LOGITS_TENSOR = "/model.23/Concat_1_output_0"


def make_rawheads(input_path: Path, output_path: Path) -> tuple[int, int, int]:
    """Replace graph outputs with the raw box and logit tensors; return (4, nc, N)."""
    model = onnx.load(str(input_path))
    graph = model.graph
    names = {tensor.name for tensor in list(graph.value_info) + list(graph.input) + list(graph.output)}
    for node in graph.node:
        names.update(node.output)
    missing = [name for name in (BOX_TENSOR, LOGITS_TENSOR) if name not in names]
    if missing:
        raise KeyError(
            f"Expected YOLO11 raw-head tensors {missing} not found. "
            "This script targets the Ultralytics 8.4.x YOLO11 detection export with nms=None."
        )

    # Infer shapes for the two tensors from the existing graph if possible.
    inferred = onnx.shape_inference.infer_shapes(model)
    shapes = {}
    for vi in list(inferred.graph.value_info) + list(inferred.graph.output):
        dims = [d.dim_value if d.dim_value > 0 else d.dim_param for d in vi.type.tensor_type.shape.dim]
        if dims:
            shapes[vi.name] = dims

    def info(name: str):
        dims = shapes.get(name)
        if not dims or not all(isinstance(d, int) for d in dims):
            raise ValueError(f"Could not infer a static shape for {name}: {dims}")
        return helper.make_tensor_value_info(name, TensorProto.FLOAT, dims)

    del graph.output[:]
    graph.output.extend([info(BOX_TENSOR), info(LOGITS_TENSOR)])
    onnx.checker.check_model(model)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    onnx.save(model, str(output_path))
    _, channels, anchors = shapes[BOX_TENSOR]
    _, logit_channels, _ = shapes[LOGITS_TENSOR]
    return int(channels), int(logit_channels), int(anchors)


def _sigmoid(x: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-x))


def main(argv: list[str]) -> int:
    if len(argv) != 3:
        print(__doc__)
        return 2
    input_path = Path(argv[1])
    output_path = Path(argv[2])
    c, nc, n = make_rawheads(input_path, output_path)
    print(f"Wrote {output_path} with outputs:")
    print(f"  {BOX_TENSOR} [1, {c}, {n}] (boxes cx, cy, w, h in input pixels)")
    print(f"  {LOGITS_TENSOR} [1, {nc}, {n}] (class logits; apply sigmoid)")

    # Optional self-check against the original output0 if ONNX Runtime is available.
    try:
        import onnxruntime as ort
    except Exception:  # pragma: no cover
        return 0
    try:
        rng = np.random.default_rng(0)
        x = rng.random((1, 3, 320, 320), dtype=np.float32)
        sess_orig = ort.InferenceSession(str(input_path), providers=["CPUExecutionProvider"])
        sess_new = ort.InferenceSession(str(output_path), providers=["CPUExecutionProvider"])
        out0 = sess_orig.run(None, {sess_orig.get_inputs()[0].name: x})[0][0]
        boxes, logits = sess_new.run(None, {sess_new.get_inputs()[0].name: x})
        box_diff = float(np.abs(boxes[0] - out0[:4]).max())
        score_diff = float(np.abs(_sigmoid(logits[0]) - out0[4:]).max())
        print(f"Self-check on random input: box max diff {box_diff:.3g}, sigmoid(score) max diff {score_diff:.3g}")
    except Exception as exc:  # pragma: no cover
        print(f"Skipping ONNX Runtime self-check: {exc}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv))
