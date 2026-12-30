"""Shared helpers for the Week 10 host demos and exercises.

Week 10 — Running Inference on the LicheeRV Nano.

The functions in this module run on a laptop, not on the board. They cover:

* loading the shipped 200-frame MNIST test subset (`artifacts/sample_frames/`);
* synthesising a "camera-like" BGR frame around a 28x28 digit so the demo can
  exercise the capture -> resize -> colour -> normalise path;
* the TinyCNN preprocessing contract `(pixel/255 - 0.1307) / 0.3081`, CHW,
  batch 1, float32;
* small postprocessing helpers (softmax, top-k);
* parsing the line-based benchmark log written by `board/cviruntime_runner.c`.

Only NumPy, OpenCV, and matplotlib (in the notebooks) are required. No GPU, no
PyTorch, and no board are needed for the host demos.
"""

from __future__ import annotations

import csv
from pathlib import Path

import cv2
import numpy as np

# ---------------------------------------------------------------------------
# Canonical constants for this module (TinyCNN, MNIST, 28x28 grayscale)
# ---------------------------------------------------------------------------
MEAN = 0.1307
STD = 0.3081
IMAGE_H = 28
IMAGE_W = 28
INPUT_SHAPE = (1, 1, IMAGE_H, IMAGE_W)
NUM_CLASSES = 10

# The camera simulation puts a 4x nearest-neighbour upscale of the 28x28
# digit (112x112) at the centre of a 160x120 BGR frame. Keeping the ROI size
# and scale fixed makes the round-trip reproducible across runs.
CAM_WIDTH = 160
CAM_HEIGHT = 120
CAM_SCALE = 4
CAM_ROI_TOP = (CAM_HEIGHT - IMAGE_H * CAM_SCALE) // 2      # 4
CAM_ROI_LEFT = (CAM_WIDTH - IMAGE_W * CAM_SCALE) // 2      # 24
CAM_ROI_SIZE = IMAGE_H * CAM_SCALE                          # 112


# ---------------------------------------------------------------------------
# Frame loading and preprocessing
# ---------------------------------------------------------------------------
def load_sample_frames(frames_dir: str | Path) -> list[dict]:
    """Load the shipped 200-frame subset and return a list of frame records.

    Each record has keys ``frame`` (file name), ``label`` (int), ``index``
    (original MNIST test index), and ``gray`` (uint8 array, 28x28).
    """
    frames_dir = Path(frames_dir)
    manifest = frames_dir / "labels.csv"
    if not manifest.is_file():
        raise FileNotFoundError(f"missing frame manifest: {manifest}")
    records: list[dict] = []
    with manifest.open(newline="", encoding="utf-8") as handle:
        for row in csv.DictReader(handle):
            path = frames_dir / row["frame"]
            gray = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
            if gray is None:
                raise FileNotFoundError(f"cannot read frame: {path}")
            if gray.shape != (IMAGE_H, IMAGE_W):
                raise ValueError(f"unexpected frame shape {gray.shape} for {path}")
            records.append(
                {
                    "frame": row["frame"],
                    "label": int(row["label"]),
                    "index": int(row["mnist_test_index"]),
                    "gray": gray,
                }
            )
    return records


def normalize_gray(gray_u8: np.ndarray) -> np.ndarray:
    """Return the TinyCNN input tensor for an already-28x28 uint8 gray image.

    This is the exact arithmetic of torchvision's
    ``ToTensor()`` followed by ``Normalize((0.1307,), (0.3081,))``:
    divide by 255, subtract the mean, divide by the standard deviation.
    Output shape is ``(1, 1, 28, 28)``, dtype float32.
    """
    if gray_u8.ndim != 2 or gray_u8.shape != (IMAGE_H, IMAGE_W):
        raise ValueError(f"expected a 28x28 grayscale image, got {gray_u8.shape}")
    x = gray_u8.astype(np.float32) / 255.0
    x = (x - MEAN) / STD
    return x.reshape(INPUT_SHAPE)


def synthesize_camera_frame(
    gray_u8: np.ndarray,
    width: int = CAM_WIDTH,
    height: int = CAM_HEIGHT,
    scale: int = CAM_SCALE,
) -> np.ndarray:
    """Create a synthetic 3-channel BGR "camera frame" around a 28x28 digit.

    The digit is upscaled with nearest-neighbour interpolation and pasted on
    a dark background. This exercises colour-channel handling and resizing in
    the demo without needing a physical camera. It is not a photograph and is
    not meant to model a real sensor's noise or optics.
    """
    if gray_u8.shape != (IMAGE_H, IMAGE_W):
        raise ValueError("synthesize_camera_frame expects a 28x28 gray image")
    canvas = np.full((height, width, 3), 20, dtype=np.uint8)  # dark BGR frame
    side = IMAGE_H * scale
    upscaled = cv2.resize(gray_u8, (side, side), interpolation=cv2.INTER_NEAREST)
    top = (height - side) // 2
    left = (width - side) // 2
    canvas[top : top + side, left : left + side] = upscaled[:, :, None]
    return canvas


def camera_roi_to_tensor(bgr: np.ndarray) -> np.ndarray:
    """Preprocess a synthetic 160x120 BGR camera frame into a TinyCNN tensor.

    Steps: crop the centred digit ROI, convert BGR to grayscale, resize the
    112x112 ROI down to 28x28 with INTER_AREA, then apply the TinyCNN
    normalisation contract. Returns ``(1, 1, 28, 28)`` float32.
    """
    top, left, side = CAM_ROI_TOP, CAM_ROI_LEFT, CAM_ROI_SIZE
    roi = bgr[top : top + side, left : left + side]
    gray = cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY)
    small = cv2.resize(gray, (IMAGE_W, IMAGE_H), interpolation=cv2.INTER_AREA)
    return normalize_gray(small)


def camera_frame_to_tensor_whole(bgr: np.ndarray) -> np.ndarray:
    """Wrong-path variant: resize the whole 160x120 frame to 28x28.

    Used to show why cropping/letterboxing matters: squashing a 4:3 frame into
    a square changes the digit's aspect ratio.
    """
    gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
    small = cv2.resize(gray, (IMAGE_W, IMAGE_H), interpolation=cv2.INTER_AREA)
    return normalize_gray(small)


def softmax(logits: np.ndarray) -> np.ndarray:
    """Numerically stable softmax over the last axis."""
    logits = np.asarray(logits, dtype=np.float64)
    shifted = logits - np.max(logits, axis=-1, keepdims=True)
    exp = np.exp(shifted)
    return exp / np.sum(exp, axis=-1, keepdims=True)


def top_k(logits: np.ndarray, k: int = 3) -> list[tuple[int, float]]:
    """Return ``(class_index, probability)`` for the top *k* classes."""
    probs = softmax(logits)
    order = np.argsort(-probs)[:k]
    return [(int(i), float(probs[i])) for i in order]


# ---------------------------------------------------------------------------
# Benchmark log parsing (format written by board/cviruntime_runner.c)
# ---------------------------------------------------------------------------
def _parse_kv(tokens: list[str]) -> dict:
    out: dict[str, str] = {}
    for token in tokens:
        if "=" in token:
            key, value = token.split("=", 1)
            out[key] = value
    return out


def parse_benchmark_log(path: str | Path) -> dict:
    """Parse a line-based cviruntime_runner log.

    Recognised records (anything after ``#`` is ignored):

    * ``META key=value ...``
    * ``MODEL key=value ...``
    * ``BENCH warmup=20 runs=300 batch=1``
    * ``RUN phase=timed idx=1 ms=2.719`` (phase is ``warmup`` or ``timed``)
    * ``THERMAL phase=timed idx=50 temp_c=41.6``
    * ``MEMORY phase=timed idx=50 rss_kb=18420``
    * ``PRED sample=0 label=7 pred=7 correct=1 top1_logit=...``

    Returns a dictionary with the parsed records. Latency lists are in
    milliseconds and preserve log order.
    """
    path = Path(path)
    parsed: dict = {
        "meta": {},
        "model": {},
        "bench": {},
        "warmup_ms": [],
        "timed_ms": [],
        "thermal": [],
        "memory": [],
        "predictions": [],
    }
    with path.open(encoding="utf-8") as handle:
        for raw_line in handle:
            line = raw_line.strip()
            if not line or line.startswith("#"):
                continue
            parts = line.split()
            tag, rest = parts[0], parts[1:]
            if tag == "META":
                parsed["meta"].update(_parse_kv(rest))
            elif tag == "MODEL":
                parsed["model"].update(_parse_kv(rest))
            elif tag == "BENCH":
                parsed["bench"].update(_parse_kv(rest))
            elif tag == "RUN":
                kv = _parse_kv(rest)
                value = float(kv["ms"])
                if kv.get("phase") == "warmup":
                    parsed["warmup_ms"].append(value)
                elif kv.get("phase") == "timed":
                    parsed["timed_ms"].append(value)
            elif tag in ("THERMAL", "MEMORY", "PRED"):
                kv = _parse_kv(rest)
                if tag == "THERMAL":
                    kv["idx"] = int(kv.get("idx", 0))
                    kv["temp_c"] = float(kv["temp_c"]) if "temp_c" in kv else None
                    parsed["thermal"].append(kv)
                elif tag == "MEMORY":
                    kv["idx"] = int(kv.get("idx", 0))
                    kv["rss_kb"] = int(kv["rss_kb"]) if "rss_kb" in kv else None
                    parsed["memory"].append(kv)
                else:
                    kv["sample"] = int(kv["sample"])
                    kv["label"] = int(kv["label"])
                    kv["pred"] = int(kv["pred"])
                    kv["correct"] = int(kv.get("correct", -1))
                    parsed["predictions"].append(kv)
    return parsed


def latency_summary(values_ms: list[float] | np.ndarray) -> dict:
    """Compute mean/P50/P95/P99/min/max, FPS, and standard deviation.

    Percentiles use NumPy's default linear interpolation; state the method
    whenever two implementations could disagree at the boundary.
    """
    arr = np.asarray(values_ms, dtype=np.float64)
    if arr.size == 0:
        raise ValueError("latency_summary needs at least one value")
    mean = float(arr.mean())
    p50 = float(np.percentile(arr, 50))
    p95 = float(np.percentile(arr, 95))
    p99 = float(np.percentile(arr, 99))
    return {
        "n": int(arr.size),
        "mean_ms": mean,
        "p50_ms": p50,
        "p95_ms": p95,
        "p99_ms": p99,
        "min_ms": float(arr.min()),
        "max_ms": float(arr.max()),
        "std_ms": float(arr.std(ddof=1)) if arr.size > 1 else 0.0,
        "fps_mean": 1000.0 / mean,
        "fps_p50": 1000.0 / p50,
    }


def block_drift(
    values_ms: list[float] | np.ndarray, n_blocks: int = 3
) -> list[dict]:
    """Split a timed series into equal blocks and return block means.

    Useful for a first look at slow drift across a soak. It is a descriptive
    summary, not a statistical test: a handful of slow outliers inside one
    block can move its mean.
    """
    arr = np.asarray(values_ms, dtype=np.float64)
    if arr.size < n_blocks:
        raise ValueError("need at least as many runs as blocks")
    blocks = np.array_split(arr, n_blocks)
    return [
        {
            "block": i + 1,
            "n": int(block.size),
            "mean_ms": float(block.mean()),
            "p95_ms": float(np.percentile(block, 95)),
        }
        for i, block in enumerate(blocks)
    ]
