#!/usr/bin/env python3
"""Evaluate a cvimodel on a batch of preprocessed images with the TPU-MLIR simulator.

This is the exact procedure behind the Week 9 simulator numbers. It runs **inside
the TPU-MLIR Docker container** (or any environment with TPU-MLIR installed); it is
not an on-board LicheeRV Nano benchmark.

The batch is a `.npz` file with a single key ``input`` of shape ``(N, 1, 28, 28)``
(float32) and a labels file with shape ``(N,)``. For the Week 9 reference run:

* N = 2,000; MNIST test split indices 0..1999;
* each image preprocessed with torchvision ``ToTensor()`` then
  ``Normalize((0.1307,), (0.3081,))`` (the same normalized tensor fed to the
  Week 8 ONNX model);
* loop over images at batch 1 and call
  ``tpu_mlir.python.tools.model_runner.model_inference({"input": x}, cvimodel)``;
* take the last output tensor (``logits_Gemm_f32``) and argmax.

Usage inside the container (venv active, batch and model in the working folder):

    python eval_simulator_2000.py --batch test_batch_2000.npz \
        --labels test_labels_2000.npy \
        --cvimodel tinycnn_cv181x_int8.cvimodel \
        --output eval_int8.json

The script writes a small JSON summary (counts, accuracy, predictions) and prints
progress lines to stderr. It deliberately does not report latency: TPU simulator
timing is not a hardware measurement.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np


def load_model_runner():
    """Import TPU-MLIR's model_runner even if the package path is not on sys.path."""
    try:
        from tpu_mlir.python.tools import model_runner
        return model_runner
    except ImportError:
        import sysconfig
        site = sysconfig.get_paths()["purelib"]
        if site not in sys.path:
            sys.path.insert(0, site)
        from tpu_mlir.python.tools import model_runner
        return model_runner


def evaluate(batch_path: Path, labels_path: Path, cvimodel_path: Path) -> dict:
    model_runner = load_model_runner()
    xs = np.load(batch_path)["input"]
    ys = np.load(labels_path)
    if xs.shape[0] != ys.shape[0]:
        raise ValueError(f"batch has {xs.shape[0]} images but {ys.shape[0]} labels")
    preds = []
    t0 = time.time()
    for i in range(len(xs)):
        out = model_runner.model_inference({"input": xs[i:i + 1]}, str(cvimodel_path))
        key = list(out.keys())[-1]
        logits = np.asarray(out[key]).reshape(-1)
        preds.append(int(logits.argmax()))
        if (i + 1) % 500 == 0:
            print(f"  evaluated {i + 1}/{len(xs)}", file=sys.stderr)
    preds_arr = np.array(preds, dtype=np.int64)
    correct = int((preds_arr == ys).sum())
    return {
        "cvimodel": cvimodel_path.name,
        "batch": batch_path.name,
        "total": int(len(ys)),
        "correct": correct,
        "accuracy": correct / len(ys),
        "accuracy_percent": round(correct / len(ys) * 100, 2),
        "seconds": round(time.time() - t0, 2),
        "predictions": preds_arr.tolist(),
        "note": "TPU-MLIR simulator result on a host; not an on-board latency measurement.",
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--batch", type=Path, required=True, help="NPZ with key 'input' of shape (N,1,28,28)")
    parser.add_argument("--labels", type=Path, required=True, help="NPY labels of shape (N,)")
    parser.add_argument("--cvimodel", type=Path, required=True, help="cvimodel file")
    parser.add_argument("--output", type=Path, required=True, help="output JSON path")
    args = parser.parse_args(argv)
    result = evaluate(args.batch, args.labels, args.cvimodel)
    args.output.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(f"{result['cvimodel']}: {result['correct']}/{result['total']} = "
          f"{result['accuracy_percent']:.2f}% (simulator, {result['seconds']:.2f} s)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
