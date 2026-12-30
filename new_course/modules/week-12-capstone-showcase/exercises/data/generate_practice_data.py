#!/usr/bin/env python3
"""Regenerate the clearly-labelled illustrative practice CSVs for Exercise 2.

Everything in these files is synthetic practice data for calculation drills.
They are NOT measurements from the LicheeRV Nano or any other board.

Usage (from the module root or the exercises/ folder):
    python exercises/data/generate_practice_data.py
"""
from __future__ import annotations

import csv
from pathlib import Path

import numpy as np

SEED = 2026
DATA_DIR = Path(__file__).resolve().parent

LATENCY_HEADER = [
    "sample_id",
    "phase",
    "elapsed_s",
    "latency_ms",
    "end_to_end_ms",
    "peak_rss_mib",
    "soc_temp_c",
    "evidence_label",
]
ACCURACY_HEADER = [
    "model_variant",
    "evidence_source",
    "split",
    "images",
    "correct",
    "accuracy_pct",
    "evidence_label",
]


def make_log(seed: int = SEED) -> tuple[list[dict], list[dict]]:
    rng = np.random.default_rng(seed)
    rows: list[dict] = []

    for i in range(20):
        latency = float(np.clip(24.9 + rng.normal(0, 0.5), 23.0, 27.0))
        rows.append(
            {
                "sample_id": f"W{i + 1:02d}",
                "phase": "warmup",
                "elapsed_s": 0.0,
                "latency_ms": latency,
                "end_to_end_ms": latency + 6.4 + rng.normal(0, 0.3),
                "peak_rss_mib": 68.0 + 0.04 * i + rng.normal(0, 0.2),
                "soc_temp_c": 44.0 + 0.05 * i + rng.normal(0, 0.1),
                "evidence_label": "SYNTHETIC-PRACTICE",
            }
        )

    for i in range(240):
        elapsed = 2.0 * (i + 1)
        latency = 24.0 + 0.5 * (1.0 - np.exp(-elapsed / 100.0)) + rng.normal(0, 0.5)
        if (i + 1) % 37 == 0:
            latency += 4.5
        if (i + 1) % 89 == 0:
            latency += 8.0
        latency = float(max(latency, 22.5))
        overhead = 6.1 + rng.normal(0, 0.3) + (2.4 if (i + 1) % 47 == 0 else 0.0)
        memory = 68.5 + 4.0 * (1.0 - np.exp(-elapsed / 80.0)) + rng.normal(0, 0.3)
        temp = 44.0 + 18.5 * (1.0 - np.exp(-elapsed / 120.0)) + rng.normal(0, 0.3)
        rows.append(
            {
                "sample_id": f"T{i + 1:03d}",
                "phase": "timed",
                "elapsed_s": elapsed,
                "latency_ms": latency,
                "end_to_end_ms": latency + overhead,
                "peak_rss_mib": float(memory),
                "soc_temp_c": float(temp),
                "evidence_label": "SYNTHETIC-PRACTICE",
            }
        )

    accuracy = [
        {
            "model_variant": "Baseline FP32 (host)",
            "evidence_source": "Illustrative practice run",
            "split": "held-out test subset",
            "images": 1000,
            "correct": 942,
            "accuracy_pct": 94.20,
            "evidence_label": "SYNTHETIC-PRACTICE",
        },
        {
            "model_variant": "INT8 compiled model (illustrative)",
            "evidence_source": "Illustrative practice run",
            "split": "held-out test subset",
            "images": 1000,
            "correct": 937,
            "accuracy_pct": 93.70,
            "evidence_label": "SYNTHETIC-PRACTICE",
        },
    ]
    return rows, accuracy


def _rounded(rows: list[dict]) -> list[dict]:
    out: list[dict] = []
    for row in rows:
        item = dict(row)
        for key in ("latency_ms", "end_to_end_ms", "peak_rss_mib", "soc_temp_c", "elapsed_s"):
            item[key] = round(float(item[key]), 3)
        out.append(item)
    return out


def main() -> None:
    rows, accuracy = make_log()
    with (DATA_DIR / "practice_benchmark_log.csv").open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=LATENCY_HEADER)
        writer.writeheader()
        writer.writerows(_rounded(rows))
    with (DATA_DIR / "practice_accuracy_summary.csv").open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=ACCURACY_HEADER)
        writer.writeheader()
        writer.writerows(accuracy)
    print(f"Wrote {len(rows)} practice log rows (20 warmup + 240 timed, synthetic)")
    print(f"Wrote {len(accuracy)} practice accuracy rows (synthetic)")


if __name__ == "__main__":
    main()
