#!/usr/bin/env python3
"""Convert 28x28 grayscale PNG frames into raw float32 inputs for the board.

Run this on your laptop (host), not on the LicheeRV Nano. For each PNG it
writes a little-endian float32 binary file with shape (1, 1, 28, 28) that
follows the TinyCNN preprocessing contract:

    x = (pixel / 255.0 - 0.1307) / 0.3081        (CHW, batch 1, float32)

The binary file is exactly 784 * 4 = 3,136 bytes. `cviruntime_runner` reads
that byte stream directly into `inputs[0]` (FP32, count 784).

Usage:
    python make_inputs.py --frames-dir ../artifacts/sample_frames \
        --out-dir sample_inputs
"""

from __future__ import annotations

import argparse
import csv
from pathlib import Path

import cv2
import numpy as np

MEAN = 0.1307
STD = 0.3081
SIZE = 28


def preprocess(png_path: Path) -> np.ndarray:
    gray = cv2.imread(str(png_path), cv2.IMREAD_GRAYSCALE)
    if gray is None:
        raise FileNotFoundError(f"cannot read image: {png_path}")
    if gray.shape != (SIZE, SIZE):
        raise ValueError(f"expected 28x28 image, got {gray.shape}: {png_path}")
    x = gray.astype(np.float32) / 255.0
    x = (x - MEAN) / STD
    return np.ascontiguousarray(x.reshape(1, 1, SIZE, SIZE), dtype="<f4")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--frames-dir",
        type=Path,
        default=Path(__file__).resolve().parent.parent / "artifacts" / "sample_frames",
        help="folder containing frame_*.png and labels.csv",
    )
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=Path(__file__).resolve().parent / "sample_inputs",
        help="destination for .bin files and manifest.txt",
    )
    args = parser.parse_args()

    manifest_in = args.frames_dir / "labels.csv"
    if not manifest_in.is_file():
        raise SystemExit(f"missing {manifest_in}")
    args.out_dir.mkdir(parents=True, exist_ok=True)

    lines: list[str] = []
    with manifest_in.open(newline="", encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
    for row in rows:
        png = args.frames_dir / row["frame"]
        stem = Path(row["frame"]).stem
        bin_name = f"{stem}.bin"
        tensor = preprocess(png)
        (args.out_dir / bin_name).write_bytes(tensor.tobytes())
        lines.append(f"{bin_name} {int(row['label'])}")

    manifest_out = args.out_dir / "manifest.txt"
    manifest_out.write_text("\n".join(lines) + "\n", encoding="utf-8")
    expected = SIZE * SIZE * 4
    first = (args.out_dir / f"{Path(rows[0]['frame']).stem}.bin").stat().st_size
    print(f"wrote {len(lines)} input files to {args.out_dir}")
    print(f"expected bytes per file: {expected}; first file: {first} bytes")
    if first != expected:
        print("WARNING: byte size does not match the TinyCNN input contract")
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
