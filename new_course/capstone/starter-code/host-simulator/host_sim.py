#!/usr/bin/env python3
"""Host-simulator starter for the Week 12 capstone.

PURPOSE
    Rehearse the capstone pipeline on a laptop:
        capture -> preprocess -> parity check -> model load -> inference
        -> postprocess -> output/action -> latency log

EVIDENCE TYPE: HOST SIMULATION
    This script runs an ONNX classifier with ONNX Runtime on a laptop CPU.
    It does NOT load a .cvimodel, does NOT use cviruntime, and does NOT run on
    the LicheeRV Nano or its SG2002 NPU. Every timing is a laptop timing.
    Label any number from this script as HOST-SIMULATED, never as on-board.

CUSTOMISE
    Search for "TODO(capstone)" below: class labels, input size, normalization,
    confidence rule, and output/action are the places to adapt to your project.
    Keep the preprocessing contract identical to training and to the contract
    documented for your compiled .cvimodel.

USAGE (from this folder)
    python host_sim.py
    python host_sim.py --image samples/sample_frame_7.png --runs 100
    python host_sim.py --model models/tinycnn_fp32.onnx --out runs/host_sim_log.csv
"""
from __future__ import annotations

import argparse
import csv
import sys
import time
from pathlib import Path

import cv2
import numpy as np
import onnxruntime as ort

EVIDENCE_LABEL = "HOST-SIMULATED"
HERE = Path(__file__).resolve().parent


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Host-simulated capstone pipeline (not a board run).")
    parser.add_argument("--model", default=str(HERE / "models" / "tinycnn_fp32.onnx"),
                        help="Path to an ONNX classifier.")
    parser.add_argument("--image", default=str(HERE / "samples" / "sample_frame_7.png"),
                        help="Path to a synthetic or local test frame.")
    parser.add_argument("--out", default=str(HERE / "runs" / "host_sim_log.csv"),
                        help="Where to write the latency CSV log.")
    parser.add_argument("--warmup", type=int, default=20, help="Warm-up runs (not logged).")
    parser.add_argument("--runs", type=int, default=100, help="Timed runs.")
    parser.add_argument("--mean", type=float, default=0.1307, help="Training normalization mean.")
    parser.add_argument("--std", type=float, default=0.3081, help="Training normalization std.")
    parser.add_argument("--threshold", type=float, default=0.90, help="Confidence threshold for the action rule.")
    parser.add_argument("--labels", default="0,1,2,3,4,5,6,7,8,9",
                        help="Comma-separated class names, indexed by model output.")
    return parser.parse_args()


def softmax(logits: np.ndarray) -> np.ndarray:
    shifted = logits.astype(np.float64) - float(np.max(logits))
    exp = np.exp(shifted)
    return exp / exp.sum()


def preprocess(frame: np.ndarray, channels: int, height: int, width: int,
               mean: float, std: float) -> np.ndarray:
    """Resize, scale to [0, 1], normalize, and return NCHW float32.

    Grayscale models get a 1-channel frame; RGB models get BGR->RGB from OpenCV.
    """
    if channels == 1:
        resized = cv2.resize(frame, (width, height), interpolation=cv2.INTER_AREA)
        x = resized.astype(np.float32) / 255.0
    elif channels == 3:
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        resized = cv2.resize(rgb, (width, height), interpolation=cv2.INTER_AREA)
        x = resized.astype(np.float32) / 255.0
    else:
        raise ValueError(f"Unsupported input channel count: {channels}")
    x = (x - mean) / std
    if channels == 3:
        x = np.transpose(x, (2, 0, 1))  # HWC -> CHW
    return x[None, None, :, :].astype(np.float32) if channels == 1 else x[None, :, :, :].astype(np.float32)


def reference_preprocess(frame: np.ndarray, channels: int, height: int, width: int,
                         mean: float, std: float) -> np.ndarray:
    """Independent float64 reference of the same preprocessing contract."""
    if channels == 1:
        resized = cv2.resize(frame, (width, height), interpolation=cv2.INTER_AREA).astype(np.float64)
        x = (resized / 255.0 - mean) / std
        return x[None, None, :, :].astype(np.float32)
    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    resized = cv2.resize(rgb, (width, height), interpolation=cv2.INTER_AREA).astype(np.float64)
    x = (resized / 255.0 - mean) / std
    x = np.transpose(x, (2, 0, 1))
    return x[None, :, :, :].astype(np.float32)


def summarize(latencies_ms: list[float]) -> dict:
    v = np.asarray(latencies_ms, dtype=np.float64)
    mean_ms = float(v.mean())
    return {
        "n": int(v.size),
        "mean_ms": mean_ms,
        "p50_ms": float(np.percentile(v, 50)),
        "p95_ms": float(np.percentile(v, 95)),
        "p99_ms": float(np.percentile(v, 99)),
        "fps_from_mean": 1000.0 / mean_ms,
    }


def main() -> int:
    args = parse_args()
    model_path = Path(args.model)
    image_path = Path(args.image)
    out_path = Path(args.out)

    print("=" * 74)
    print("HOST SIMULATION - ONNX Runtime on a laptop CPU")
    print("No LicheeRV Nano, no .cvimodel, no cviruntime, no SG2002 NPU.")
    print("=" * 74)

    if not model_path.is_file():
        print(f"ERROR: model not found: {model_path.name}", file=sys.stderr)
        return 1
    if not image_path.is_file():
        print(f"ERROR: image not found: {image_path.name}", file=sys.stderr)
        return 1

    frame = cv2.imread(str(image_path), cv2.IMREAD_GRAYSCALE)  # adjusted below if needed
    frame_color = cv2.imread(str(image_path), cv2.IMREAD_COLOR)
    if frame is None or frame_color is None:
        print(f"ERROR: could not decode image: {image_path.name}", file=sys.stderr)
        return 1
    print(f"sample   : {image_path.name} (synthetic sample, not a camera capture)")

    sess_options = ort.SessionOptions()
    sess_options.intra_op_num_threads = 1
    sess_options.inter_op_num_threads = 1
    t0 = time.perf_counter()
    sess = ort.InferenceSession(str(model_path), sess_options=sess_options,
                                providers=["CPUExecutionProvider"])
    load_ms = (time.perf_counter() - t0) * 1000.0

    model_input = sess.get_inputs()[0]
    model_output = sess.get_outputs()[0]
    shape = list(model_input.shape)
    if len(shape) != 4 or not all(isinstance(d, int) for d in shape):
        print(f"ERROR: expected a static NCHW input shape, got {shape}", file=sys.stderr)
        return 1
    _, channels, height, width = shape
    frame = frame if channels == 1 else frame_color

    x = preprocess(frame, channels, height, width, args.mean, args.std)
    x_ref = reference_preprocess(frame, channels, height, width, args.mean, args.std)
    parity = float(np.max(np.abs(x - x_ref)))
    print(f"model    : {model_path.name} ({model_path.stat().st_size:,} bytes)")
    print(f"contract : input {model_input.name!r} {shape} -> output {model_output.name!r} {list(model_output.shape)}")
    print(f"load     : {load_ms:.2f} ms (host session init)")
    print(f"parity   : max |pipeline - reference| = {parity:.3e}  ({'PASS' if parity <= 1e-5 else 'FAIL'})")

    # Warm-up: bring caches and thread pools to a steady state; not logged.
    for _ in range(max(args.warmup, 0)):
        sess.run([model_output.name], {model_input.name: x})

    latencies_ms: list[float] = []
    logits = None
    for _ in range(args.runs):
        t0 = time.perf_counter_ns()
        logits = sess.run([model_output.name], {model_input.name: x})[0]
        t1 = time.perf_counter_ns()
        latencies_ms.append((t1 - t0) / 1e6)

    stats = summarize(latencies_ms)
    probs = softmax(logits[0])
    order = np.argsort(probs)[::-1]
    labels = [item.strip() for item in args.labels.split(",")]
    top3 = [(int(i), labels[i] if i < len(labels) else str(i), float(probs[i])) for i in order[:3]]
    best_idx, best_label, best_conf = top3[0]
    action = "ACCEPT_LABEL" if best_conf >= args.threshold else "ROUTE_TO_REVIEW"
    output_line = (f"OUTPUT class={best_idx} label={best_label} confidence={best_conf:.3f} "
                   f"action={action} source=HOST_SIMULATION")

    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(["run_id", "phase", "latency_ms", "evidence_label"])
        for i in range(args.runs):
            writer.writerow([f"T{i + 1:03d}", "timed", f"{latencies_ms[i]:.6f}", EVIDENCE_LABEL])

    print()
    print(f"timed    : {stats['n']} runs (warm-up {args.warmup}, excluded)")
    print(f"latency  : mean={stats['mean_ms']:.4f} ms  P50={stats['p50_ms']:.4f} ms  "
          f"P95={stats['p95_ms']:.4f} ms  P99={stats['p99_ms']:.4f} ms")
    print(f"fps      : {stats['fps_from_mean']:.1f} (batch 1, HOST CPU - machine-dependent)")
    print("top-3    : " + ", ".join(f"{label} {conf:.3f}" for _, label, conf in top3))
    print(f"action   : {action} (threshold {args.threshold:.2f})")
    print(output_line)
    print(f"log      : {out_path.name} ({stats['n']} rows, tagged {EVIDENCE_LABEL})")
    print("REMINDER : host-simulated evidence only; measure the board separately for capstone claims.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
