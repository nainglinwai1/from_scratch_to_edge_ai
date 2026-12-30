#!/usr/bin/env python3
"""Train the Week 8 baseline TinyCNN on MNIST and save a FP32 checkpoint.

Recipe (matches the instructor guide): TinyCNN, 3 epochs, Adam lr=1e-3,
batch size 256, seed 42. The trained model is evaluated on the full 10,000-image
MNIST test set and written to ``demos/artifacts/tinycnn_mnist_fp32.pt`` with
metadata (state dict, architecture, parameter count, seed, test accuracy, and
library versions).

Run from anywhere:

    python demos/train_baseline.py

MNIST is read from ``W08_MNIST_ROOT`` if set, else a sibling ``week5/data``
folder if it already contains ``MNIST/raw``, else downloaded to ``demos/data``.
Training on CPU takes roughly 1-2 minutes on a typical laptop.
"""

from __future__ import annotations

import argparse
import sys
from datetime import datetime, timezone
from pathlib import Path

import torch

# Allow running as `python demos/train_baseline.py` from any working directory.
sys.path.insert(0, str(Path(__file__).resolve().parent))

import week08_support as w8  # noqa: E402


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument(
        "--output",
        type=Path,
        default=w8.DEFAULT_CHECKPOINT,
        help="checkpoint path (default: demos/artifacts/tinycnn_mnist_fp32.pt)",
    )
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--seed", type=int, default=w8.SEED)
    parser.add_argument("--device", default="cpu", help="torch device (default: cpu)")
    parser.add_argument(
        "--no-eval", action="store_true", help="skip the full test-set evaluation"
    )
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    output = Path(args.output)
    if not output.is_absolute():
        output = (w8.DEMO_DIR / output).resolve()

    root, needs_download = w8.resolve_mnist_root()
    print(f"MNIST root: {root}" + (" (will download)" if needs_download else ""))
    train_ds, test_ds = w8.get_mnist_datasets(root)
    print(f"Train images: {len(train_ds):,} | Test images: {len(test_ds):,}")

    model = w8.TinyCNN()
    params = w8.count_parameters(model)
    print(f"Model: TinyCNN | parameters: {params:,}")

    model = w8.train_model(
        train_ds,
        epochs=args.epochs,
        lr=args.lr,
        batch_size=args.batch_size,
        seed=args.seed,
        device=args.device,
        verbose=True,
    )
    model.to(args.device).eval()

    test_accuracy = None
    if not args.no_eval:
        test_accuracy = w8.evaluate_torch_accuracy(model, test_ds, device=args.device)
        print(
            f"Full test set ({len(test_ds):,} images): "
            f"accuracy = {100.0 * test_accuracy:.2f}%"
        )

    metadata = {
        "arch": "TinyCNN",
        "params": params,
        "seed": args.seed,
        "epochs": args.epochs,
        "optimizer": "Adam",
        "lr": args.lr,
        "batch_size": args.batch_size,
        "test_accuracy": None if test_accuracy is None else float(test_accuracy),
        "test_accuracy_percent": None
        if test_accuracy is None
        else round(100.0 * test_accuracy, 2),
        "test_set_size": len(test_ds),
        "versions": w8.library_versions(),
        "dataset": "MNIST",
        "trained_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
    }
    w8.save_checkpoint(model, output, **metadata)

    size_bytes = output.stat().st_size
    print(f"Saved checkpoint: {output}")
    print(f"File size: {size_bytes:,} bytes ({size_bytes / 1024:.1f} KiB)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
