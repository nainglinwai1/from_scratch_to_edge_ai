#!/usr/bin/env python3
"""Generate the Week 11 synthetic metal-defect detection dataset.

The dataset is deliberately tiny (80 images, 320 x 320 JPEG) so it trains in
seconds on a laptop GPU and fits comfortably in the course repository. It is
synthetic: every image is a brushed-metal-like background with one or two
rendered defects, either a ``dent`` (shaded elliptical depression) or a
``scratch`` (bright, slightly bent line with a shadow edge).

Outputs (all under ``demos/data/metal_defects/``):

    raw/images/0000.jpg ... 0079.jpg     80 generated images
    annotations/annotations_pixels.json  pixel-space boxes (x, y, w, h)
    annotations/splits.json              deterministic train/val/test image ids

The script is deterministic: rerunning it reproduces identical images and
annotations. Class indices follow Label Studio's default alphabetical YOLO
ordering: 0 = dent, 1 = scratch (the YOLO conversion happens in Demo 1).

Usage:
    python make_tiny_dataset.py
"""

from __future__ import annotations

import json
from pathlib import Path

import cv2
import numpy as np

SEED = 42
IMAGE_SIZE = 320
N_IMAGES = 80
N_TRAIN, N_VAL, N_TEST = 56, 12, 12
CLASSES = ["dent", "scratch"]  # alphabetical: matches Label Studio default export order

OUT_ROOT = Path(__file__).resolve().parent / "data" / "metal_defects"
RAW_DIR = OUT_ROOT / "raw" / "images"
ANN_DIR = OUT_ROOT / "annotations"


def _smooth_1d(rng: np.random.Generator, n: int, width: int) -> np.ndarray:
    """Random signal smoothed by a box filter, returning values in [-1, 1]."""
    raw = rng.normal(0.0, 1.0, size=n + width)
    kernel = np.ones(width) / width
    smooth = np.convolve(raw, kernel, mode="valid")[:n]
    return smooth / (np.std(smooth) + 1e-6)


def metal_background(rng: np.random.Generator, size: int) -> np.ndarray:
    """Create a brushed-metal-like RGB float image in [0, 255]."""
    # Three restrained metal palettes: steel, aluminium, darker blued steel.
    palettes = np.array(
        [
            [158.0, 162.0, 166.0],
            [176.0, 175.0, 170.0],
            [120.0, 126.0, 134.0],
            [142.0, 148.0, 140.0],
        ]
    )
    base = palettes[rng.integers(0, len(palettes))]

    # Horizontal brushed streaks: each row has a slightly different brightness,
    # smoothed along x to look like brush marks.
    row_gain = _smooth_1d(rng, size, 9) * 6.0
    streak = np.zeros((size, size), dtype=np.float32)
    for y in range(0, size, 2):
        width = int(rng.integers(20, 70))
        line = _smooth_1d(rng, size, width)
        streak[y : y + 2, :] = line * rng.uniform(2.0, 5.0)
    streak += row_gain[:, None]

    # Slow illumination gradient and fine grain.
    yy, xx = np.mgrid[0:size, 0:size].astype(np.float32)
    gx = rng.uniform(-12.0, 12.0)
    gy = rng.uniform(-12.0, 12.0)
    gradient = gx * (xx / size - 0.5) + gy * (yy / size - 0.5)
    grain = rng.normal(0.0, 3.0, size=(size, size)).astype(np.float32)

    luminance = streak + gradient + grain
    img = base[None, None, :] + luminance[:, :, None]

    # A few very faint broad smudges so backgrounds are not perfectly flat.
    for _ in range(int(rng.integers(1, 4))):
        cx, cy = int(rng.integers(0, size)), int(rng.integers(0, size))
        sigma = float(rng.uniform(25, 60))
        amp = float(rng.uniform(-5.0, 5.0))
        blob = amp * np.exp(-(((xx - cx) ** 2 + (yy - cy) ** 2) / (2 * sigma**2)))
        img += blob[:, :, None]

    return np.clip(img, 0, 255).astype(np.float32)


def draw_dent(
    img: np.ndarray, rng: np.random.Generator, cx: int, cy: int
) -> tuple[int, int, int, int]:
    """Render an elliptical dent with a shaded interior and a lit rim."""
    rx = int(rng.integers(10, 19))
    ry = int(rng.integers(8, 16))
    angle = float(rng.uniform(0, 180))
    h, w = img.shape[:2]
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    theta = np.deg2rad(angle)
    dx, dy = xx - cx, yy - cy
    u = dx * np.cos(theta) + dy * np.sin(theta)
    v = -dx * np.sin(theta) + dy * np.cos(theta)
    r = np.sqrt((u / rx) ** 2 + (v / ry) ** 2)
    inside = r <= 1.0

    # Concave dish: darker toward the center, with a directional highlight
    # (light from the upper-left) that depends on the x/y position inside.
    depth = -46.0 * np.clip(1.0 - r**2, 0.0, None) ** 1.2
    directional = 22.0 * (-u / rx) + 14.0 * (-v / ry)
    shading = np.where(inside, depth + directional, 0.0)

    # Bright rim just inside the boundary, stronger on the upper-left side.
    rim = np.exp(-(((r - 0.92) / 0.075) ** 2))
    rim_gain = 34.0 + 18.0 * np.clip((-u / rx - v / ry) * 0.5, -1, 1)
    shading = np.where(inside | (r < 1.08), shading + rim * rim_gain, shading)

    img += shading[:, :, None]
    # Bounding box of the ellipse in pixels, clipped to the image.
    x0 = int(max(0, np.floor(cx - np.sqrt((rx * np.cos(theta)) ** 2 + (ry * np.sin(theta)) ** 2))))
    x1 = int(min(w - 1, np.ceil(cx + np.sqrt((rx * np.cos(theta)) ** 2 + (ry * np.sin(theta)) ** 2))))
    y0 = int(max(0, np.floor(cy - np.sqrt((rx * np.sin(theta)) ** 2 + (ry * np.cos(theta)) ** 2))))
    y1 = int(min(h - 1, np.ceil(cy + np.sqrt((rx * np.sin(theta)) ** 2 + (ry * np.cos(theta)) ** 2))))
    return x0, y0, x1 - x0 + 1, y1 - y0 + 1


def draw_scratch(
    img: np.ndarray, rng: np.random.Generator, cx: int, cy: int
) -> tuple[int, int, int, int]:
    """Render a bright, slightly bent scratch with a dark shadow edge."""
    length = float(rng.uniform(55, 105))
    angle = float(rng.uniform(0, np.pi))
    bend = float(rng.uniform(-0.16, 0.16)) * length
    width = int(rng.integers(2, 4))

    # Three control points: start, bent midpoint, end.
    ux, uy = np.cos(angle), np.sin(angle)
    px, py = -uy, ux
    p0 = (cx - ux * length / 2, cy - uy * length / 2)
    p2 = (cx + ux * length / 2, cy + uy * length / 2)
    p1 = (cx + px * bend, cy + py * bend)

    # Sample a quadratic Bezier curve into integer points.
    ts = np.linspace(0.0, 1.0, 25)
    xs = (1 - ts) ** 2 * p0[0] + 2 * (1 - ts) * ts * p1[0] + ts**2 * p2[0]
    ys = (1 - ts) ** 2 * p0[1] + 2 * (1 - ts) * ts * p1[1] + ts**2 * p2[1]
    pts = np.round(np.stack([xs, ys], axis=1)).astype(np.int32)

    h, w = img.shape[:2]
    shadow = np.zeros((h, w), dtype=np.uint8)
    core = np.zeros((h, w), dtype=np.uint8)
    for i in range(len(pts) - 1):
        a, b = tuple(pts[i]), tuple(pts[i + 1])
        cv2.line(shadow, (a[0] + 1, a[1] + 2), (b[0] + 1, b[1] + 2), 255, width + 2, cv2.LINE_AA)
        cv2.line(core, a, b, 255, width, cv2.LINE_AA)

    shadow_f = cv2.GaussianBlur(shadow.astype(np.float32) / 255.0, (5, 5), 0.9)
    core_f = cv2.GaussianBlur(core.astype(np.float32) / 255.0, (3, 3), 0.5)
    strength = float(rng.uniform(55, 95))
    img -= shadow_f[:, :, None] * 0.55 * (strength + 15.0)
    img += core_f[:, :, None] * strength

    all_pts = np.concatenate([pts, pts + np.array([1, 2])], axis=0)
    x0 = int(max(0, all_pts[:, 0].min() - 2))
    x1 = int(min(w - 1, all_pts[:, 0].max() + 2))
    y0 = int(max(0, all_pts[:, 1].min() - 2))
    y1 = int(min(h - 1, all_pts[:, 1].max() + 2))
    return x0, y0, x1 - x0 + 1, y1 - y0 + 1


def boxes_overlap(a: tuple[int, int, int, int], b: tuple[int, int, int, int], pad: int = 8) -> bool:
    ax0, ay0, aw, ah = a
    bx0, by0, bw, bh = b
    return not (
        ax0 + aw + pad <= bx0
        or bx0 + bw + pad <= ax0
        or ay0 + ah + pad <= by0
        or by0 + bh + pad <= ay0
    )


def place_objects(
    rng: np.random.Generator, labels: list[str], size: int = IMAGE_SIZE
) -> list[tuple[str, int, int, int, int]]:
    """Choose non-overlapping object centers and bounding boxes."""
    margin = 26
    placed: list[tuple[str, int, int, int, int]] = []
    attempts = 0
    for label in labels:
        for _ in range(400):
            cx = int(rng.integers(margin, size - margin))
            cy = int(rng.integers(margin, size - margin))
            rx = 18 if label == "dent" else 56
            ry = 16 if label == "dent" else 56
            # Provisional box for overlap checks; the drawn box is slightly larger.
            candidate = (cx - rx, cy - ry, 2 * rx, 2 * ry)
            if all(
                not boxes_overlap(candidate, (x, y, w, h), pad=10)
                for _, x, y, w, h in placed
            ):
                placed.append((label, cx, cy, 0, 0))
                break
            attempts += 1
        else:  # pragma: no cover - practically unreachable for 2 objects
            raise RuntimeError(f"Could not place {label} after {attempts} attempts")
    return placed


def render_image(seed: int, labels: list[str]) -> tuple[np.ndarray, list[dict]]:
    rng = np.random.default_rng(seed)
    img = metal_background(rng, IMAGE_SIZE)
    placements = place_objects(rng, labels)
    boxes = []
    for label, cx, cy, _, _ in placements:
        if label == "dent":
            x, y, w, h = draw_dent(img, rng, cx, cy)
        else:
            x, y, w, h = draw_scratch(img, rng, cx, cy)
        boxes.append({"label": label, "x": int(x), "y": int(y), "w": int(w), "h": int(h)})
    img = np.clip(img, 0, 255).astype(np.uint8)
    # OpenCV uses BGR; convert to RGB before saving with PIL-compatible array.
    rgb = cv2.cvtColor(img, cv2.COLOR_RGB2BGR)
    return rgb, boxes


def build_split() -> dict[str, list[int]]:
    """Create a deterministic, class-balanced image split."""
    rng = np.random.default_rng(SEED)
    order = rng.permutation(N_IMAGES).tolist()
    train = sorted(order[:N_TRAIN])
    val = sorted(order[N_TRAIN : N_TRAIN + N_VAL])
    test = sorted(order[N_TRAIN + N_VAL :])
    return {"train": train, "val": val, "test": test}


def main() -> int:
    RAW_DIR.mkdir(parents=True, exist_ok=True)
    ANN_DIR.mkdir(parents=True, exist_ok=True)

    # Build a balanced pool: 120 object slots = 60 dent + 60 scratch.
    # 40 images carry one object, 40 carry two objects.
    object_labels: list[str] = ["dent"] * 60 + ["scratch"] * 60
    rng = np.random.default_rng(SEED + 1)
    rng.shuffle(object_labels)
    per_image: list[list[str]] = []
    idx = 0
    for i in range(N_IMAGES):
        n_obj = 1 if i < 40 else 2
        per_image.append(object_labels[idx : idx + n_obj])
        idx += n_obj
    assert idx == len(object_labels)

    annotations = []
    for i, labels in enumerate(per_image):
        bgr, boxes = render_image(SEED + 1000 + i, sorted(labels))
        name = f"{i:04d}.jpg"
        path = RAW_DIR / name
        cv2.imwrite(str(path), bgr, [cv2.IMWRITE_JPEG_QUALITY, 92])
        annotations.append(
            {
                "id": i,
                "image": name,
                "width": IMAGE_SIZE,
                "height": IMAGE_SIZE,
                "boxes": boxes,
            }
        )

    splits = build_split()
    (ANN_DIR / "annotations_pixels.json").write_text(
        json.dumps(annotations, indent=2) + "\n", encoding="utf-8"
    )
    (ANN_DIR / "splits.json").write_text(
        json.dumps({"seed": SEED, "classes": CLASSES, **splits}, indent=2) + "\n",
        encoding="utf-8",
    )

    # Report class and object counts per split.
    by_id = {a["id"]: a for a in annotations}
    print(f"Wrote {N_IMAGES} images to {RAW_DIR.relative_to(OUT_ROOT.parent.parent)}")
    print(f"Classes (alphabetical): {CLASSES}")
    for split, ids in splits.items():
        counts = {c: 0 for c in CLASSES}
        objs = 0
        for image_id in ids:
            for box in by_id[image_id]["boxes"]:
                counts[box["label"]] += 1
                objs += 1
        print(f"  {split:5s}: {len(ids):2d} images, {objs:2d} objects, per-class {counts}")
    total_bytes = sum(p.stat().st_size for p in RAW_DIR.glob("*.jpg"))
    print(f"Total JPEG bytes: {total_bytes:,} ({total_bytes / 1e6:.2f} MB)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
