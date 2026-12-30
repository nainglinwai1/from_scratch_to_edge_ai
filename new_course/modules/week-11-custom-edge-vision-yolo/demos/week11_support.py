#!/usr/bin/env python3
"""Shared helpers for the Week 11 custom edge vision demos and exercises.

The module keeps the dataset conversion, YOLO post-processing, evaluation, and
ONNX auditing code readable on purpose: students are expected to understand
each step rather than treat it as a black box.

No absolute paths are hard-coded. Functions accept paths relative to the
module's ``demos/`` folder, which ``find_demo_dir`` locates from the notebook's
working directory.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np

SEED = 42
IMAGE_SIZE = 320
CLASSES = ["dent", "scratch"]  # alphabetical; matches Label Studio's default YOLO export order
CLASS_TO_ID = {name: i for i, name in enumerate(CLASSES)}
ID_TO_CLASS = {i: name for i, name in enumerate(CLASSES)}


# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------
def find_demo_dir() -> Path:
    """Locate the ``demos/`` directory from a notebook running in demos/ or module root."""
    for base in [Path.cwd(), *Path.cwd().parents]:
        candidate = base if (base / "week11_support.py").exists() else base / "demos"
        if (candidate / "week11_support.py").exists():
            return candidate.resolve()
    raise FileNotFoundError("Could not find week11_support.py; run from demos/ or the module root.")


def rel(path: Path, start: Path | None = None) -> str:
    """Return a portable relative path string for printing."""
    start = start or Path.cwd()
    try:
        return str(Path(path).resolve().relative_to(Path(start).resolve()))
    except ValueError:
        return Path(path).name


# ---------------------------------------------------------------------------
# Label Studio JSON <-> YOLO conversion
# ---------------------------------------------------------------------------
def pixel_box_to_ls_value(
    x: float, y: float, w: float, h: float, image_w: int, image_h: int
) -> dict:
    """Convert a pixel-space top-left box to a Label Studio ``rectanglelabels`` value.

    Label Studio stores x, y, width, and height as percentages of the image's
    overall width and height (0-100), with (x, y) at the top-left corner.
    """
    return {
        "x": round(100.0 * x / image_w, 4),
        "y": round(100.0 * y / image_h, 4),
        "width": round(100.0 * w / image_w, 4),
        "height": round(100.0 * h / image_h, 4),
        "rotation": 0,
        "rectanglelabels": None,  # filled per object
    }


def ls_result_to_yolo(value: dict, class_to_id: dict[str, int]) -> tuple[int, float, float, float, float]:
    """Convert one Label Studio rectangle value (percent) to YOLO normalized xywh.

    Formula:
        x_center% = x% + width% / 2
        y_center% = y% + height% / 2
        normalized = percent / 100
    """
    labels = value.get("rectanglelabels") or []
    if len(labels) != 1:
        raise ValueError(f"Expected exactly one rectangle label, got {labels!r}")
    name = labels[0]
    if name not in class_to_id:
        raise KeyError(f"Unknown class label {name!r}; known: {sorted(class_to_id)}")
    x, y, w, h = (float(value[k]) for k in ("x", "y", "width", "height"))
    if w <= 0 or h <= 0:
        raise ValueError(f"Non-positive box size: width={w}, height={h}")
    cx = (x + w / 2.0) / 100.0
    cy = (y + h / 2.0) / 100.0
    return class_to_id[name], cx, cy, w / 100.0, h / 100.0


def boxes_to_ls_tasks(annotations: list[dict], image_url_prefix: str = "/data/local-files/?d=raw/images/") -> list[dict]:
    """Build a synthetic Label Studio JSON export (list of tasks) from pixel annotations.

    The structure follows Label Studio's JSON export: each task carries ``data``
    and ``annotations``; each result has ``from_name``, ``to_name``,
    ``type='rectanglelabels'``, ``original_width``, ``original_height``, and a
    ``value`` with percentage coordinates.
    """
    tasks = []
    for task_idx, ann in enumerate(annotations):
        results = []
        for box_idx, box in enumerate(ann["boxes"]):
            value = pixel_box_to_ls_value(
                box["x"], box["y"], box["w"], box["h"], ann["width"], ann["height"]
            )
            value["rectanglelabels"] = [box["label"]]
            results.append(
                {
                    "id": f"box_{task_idx:03d}_{box_idx}",
                    "from_name": "label",
                    "to_name": "image",
                    "type": "rectanglelabels",
                    "original_width": ann["width"],
                    "original_height": ann["height"],
                    "image_rotation": 0,
                    "value": value,
                }
            )
        tasks.append(
            {
                "id": task_idx + 1,
                "data": {"image": f"{image_url_prefix}{ann['image']}"},
                "annotations": [
                    {
                        "id": task_idx + 1,
                        "result": results,
                        "was_cancelled": False,
                        "ground_truth": False,
                        "result_count": len(results),
                    }
                ],
                "predictions": [],
            }
        )
    return tasks


def image_name_from_url(url: str) -> str:
    """Extract the image file name from a plain path, URL, or LS local-files URL."""
    from urllib.parse import parse_qs, urlparse

    parsed = urlparse(url)
    if parsed.query:
        query = parse_qs(parsed.query)
        if "d" in query and query["d"]:
            return Path(query["d"][0]).name
    return Path(parsed.path).name


def parse_ls_tasks(tasks: list[dict], class_to_id: dict[str, int] = CLASS_TO_ID) -> list[dict]:
    """Parse RectangleLabels tasks into pixel boxes and validate their fields."""
    parsed = []
    for task in tasks:
        image_name = image_name_from_url(task["data"]["image"])
        anns = task.get("annotations") or []
        for ann in anns:
            if ann.get("was_cancelled"):
                continue
            for result in ann.get("result", []):
                if result.get("type") != "rectanglelabels":
                    continue
                if result.get("from_name") != "label" or result.get("to_name") != "image":
                    raise ValueError(f"Unexpected control names in {image_name}: {result.get('from_name')}/{result.get('to_name')}")
                width = int(result["original_width"])
                height = int(result["original_height"])
                value = result["value"]
                for key in ("x", "y", "width", "height"):
                    if key not in value:
                        raise KeyError(f"Missing {key!r} in rectangle value for {image_name}")
                    if not (0.0 <= float(value[key]) <= 100.0):
                        raise ValueError(f"{key}={value[key]} outside 0-100 for {image_name}")
                if value["x"] + value["width"] > 100.0 + 1e-6 or value["y"] + value["height"] > 100.0 + 1e-6:
                    raise ValueError(f"Box extends past image edge for {image_name}: {value}")
                cls_id, cx, cy, w, h = ls_result_to_yolo(value, class_to_id)
                if not (0.0 <= cx <= 1.0 and 0.0 <= cy <= 1.0 and 0.0 < w <= 1.0 and 0.0 < h <= 1.0):
                    raise ValueError(f"Normalized YOLO box out of range for {image_name}")
                parsed.append(
                    {
                        "image": image_name,
                        "image_width": width,
                        "image_height": height,
                        "class_id": cls_id,
                        "class_name": value["rectanglelabels"][0],
                        "cx": cx,
                        "cy": cy,
                        "w": w,
                        "h": h,
                        "result_id": result.get("id"),
                    }
                )
    return parsed


def yolo_row_to_pixels(cx: float, cy: float, w: float, h: float, image_w: int, image_h: int) -> tuple[float, float, float, float]:
    """Convert normalized YOLO xywh to pixel-space top-left x, y, w, h."""
    pw, ph = w * image_w, h * image_h
    return (cx * image_w - pw / 2.0, cy * image_h - ph / 2.0, pw, ph)


def pixel_box_to_yolo_row(x: float, y: float, w: float, h: float, image_w: int, image_h: int) -> tuple[float, float, float, float]:
    """Convert pixel-space top-left x, y, w, h to normalized YOLO xywh."""
    cx = (x + w / 2.0) / image_w
    cy = (y + h / 2.0) / image_h
    return cx, cy, w / image_w, h / image_h


def write_yolo_dataset(
    tasks: list[dict],
    splits: dict[str, list[int]],
    source_images: Path,
    output_root: Path,
    class_names: list[str] = CLASSES,
) -> dict:
    """Convert Label Studio tasks into the Ultralytics YOLO dataset layout.

    Image ids in ``splits`` refer to the 0-based position in the task list
    (``task.id - 1``). Each image is copied into ``images/<split>/`` and its
    boxes are written to ``labels/<split>/<stem>.txt``.
    """
    import shutil

    output_root = Path(output_root)
    # Map image name -> parsed YOLO rows from the Label Studio JSON.
    rows_by_image: dict[str, list[tuple[int, float, float, float, float]]] = {}
    for item in parse_ls_tasks(tasks, {name: i for i, name in enumerate(class_names)}):
        rows_by_image.setdefault(item["image"], []).append(
            (item["class_id"], item["cx"], item["cy"], item["w"], item["h"])
        )

    image_names = [image_name_from_url(task["data"]["image"]) for task in tasks]

    counts = {}
    for split, ids in splits.items():
        img_dir = output_root / "images" / split
        lbl_dir = output_root / "labels" / split
        img_dir.mkdir(parents=True, exist_ok=True)
        lbl_dir.mkdir(parents=True, exist_ok=True)
        obj_count = 0
        for image_id in ids:
            name = image_names[image_id]
            shutil.copy2(source_images / name, img_dir / name)
            rows = rows_by_image.get(name, [])
            label_path = lbl_dir / f"{Path(name).stem}.txt"
            with label_path.open("w", encoding="utf-8") as fh:
                for cls_id, cx, cy, w, h in rows:
                    fh.write(f"{cls_id} {cx:.6f} {cy:.6f} {w:.6f} {h:.6f}\n")
                    obj_count += 1
        counts[split] = {"images": len(ids), "objects": obj_count}

    yaml_lines = [
        "# Week 11 synthetic metal-defect dataset (generated by week11_support.py)",
        "# `path` is omitted, so Ultralytics resolves train/val relative to this YAML's folder.",
        "train: images/train",
        "val: images/val",
        "test: images/test",
        "names:",
    ]
    for idx, name in enumerate(class_names):
        yaml_lines.append(f"  {idx}: {name}")
    (output_root / "data.yaml").write_text("\n".join(yaml_lines) + "\n", encoding="utf-8")
    return counts


def file_sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def validate_yolo_dataset(root: Path, class_names: list[str] = CLASSES) -> dict:
    """Check ranges, class ids, label/image pairing, duplicates, and split leakage."""
    root = Path(root)
    report = {"splits": {}, "problems": [], "duplicates": [], "leakage": []}
    hashes: dict[str, list[str]] = {}
    stems: dict[str, set[str]] = {}
    for split in ("train", "val", "test"):
        img_dir = root / "images" / split
        lbl_dir = root / "labels" / split
        images = sorted(p for p in img_dir.glob("*") if p.suffix.lower() in {".jpg", ".jpeg", ".png"})
        labels = sorted(lbl_dir.glob("*.txt"))
        img_stems = {p.stem for p in images}
        lbl_stems = {p.stem for p in labels}
        stems[split] = img_stems
        if img_stems - lbl_stems:
            report["problems"].append(f"{split}: images without labels: {sorted(img_stems - lbl_stems)[:3]}")
        if lbl_stems - img_stems:
            report["problems"].append(f"{split}: labels without images: {sorted(lbl_stems - img_stems)[:3]}")
        per_class = {name: 0 for name in class_names}
        n_objects = 0
        n_empty = 0
        for img in images:
            digest = file_sha256(img)
            hashes.setdefault(digest, []).append(f"{split}/{img.name}")
        for lbl in labels:
            lines = [ln.strip() for ln in lbl.read_text(encoding="utf-8").splitlines() if ln.strip()]
            if not lines:
                n_empty += 1
                continue
            for ln in lines:
                parts = ln.split()
                if len(parts) != 5:
                    report["problems"].append(f"{split}/{lbl.name}: expected 5 fields, got {len(parts)}")
                    continue
                try:
                    cls_id = int(parts[0])
                    cx, cy, w, h = (float(v) for v in parts[1:])
                except ValueError:
                    report["problems"].append(f"{split}/{lbl.name}: non-numeric field")
                    continue
                if cls_id < 0 or cls_id >= len(class_names):
                    report["problems"].append(f"{split}/{lbl.name}: class id {cls_id} out of range")
                if not (0.0 <= cx <= 1.0 and 0.0 <= cy <= 1.0 and 0.0 < w <= 1.0 and 0.0 < h <= 1.0):
                    report["problems"].append(f"{split}/{lbl.name}: box out of range ({cx},{cy},{w},{h})")
                if cx - w / 2 < -1e-6 or cx + w / 2 > 1 + 1e-6 or cy - h / 2 < -1e-6 or cy + h / 2 > 1 + 1e-6:
                    report["problems"].append(f"{split}/{lbl.name}: box extends outside image edge")
                per_class[class_names[cls_id]] += 1
                n_objects += 1
        report["splits"][split] = {
            "images": len(images),
            "label_files": len(labels),
            "objects": n_objects,
            "empty_label_files": n_empty,
            "per_class": per_class,
        }
    report["duplicates"] = [names for names in hashes.values() if len(names) > 1]
    for a, b in (("train", "val"), ("train", "test"), ("val", "test")):
        overlap = stems[a] & stems[b]
        if overlap:
            report["leakage"].append(f"{a}/{b}: {sorted(overlap)[:5]}")
    if report["duplicates"] or report["leakage"]:
        report["problems"].append("duplicate images or split leakage detected")
    report["ok"] = not report["problems"]
    return report


# ---------------------------------------------------------------------------
# YOLO raw output decoding, NMS, and matching
# ---------------------------------------------------------------------------
def xywh_to_xyxy(boxes: np.ndarray) -> np.ndarray:
    """Convert (cx, cy, w, h) rows to (x1, y1, x2, y2)."""
    boxes = np.asarray(boxes, dtype=np.float32)
    out = np.empty_like(boxes)
    out[:, 0] = boxes[:, 0] - boxes[:, 2] / 2.0
    out[:, 1] = boxes[:, 1] - boxes[:, 3] / 2.0
    out[:, 2] = boxes[:, 0] + boxes[:, 2] / 2.0
    out[:, 3] = boxes[:, 1] + boxes[:, 3] / 2.0
    return out


def xyxy_to_xywh(boxes: np.ndarray) -> np.ndarray:
    boxes = np.asarray(boxes, dtype=np.float32)
    out = np.empty_like(boxes)
    out[:, 0] = (boxes[:, 0] + boxes[:, 2]) / 2.0
    out[:, 1] = (boxes[:, 1] + boxes[:, 3]) / 2.0
    out[:, 2] = boxes[:, 2] - boxes[:, 0]
    out[:, 3] = boxes[:, 3] - boxes[:, 1]
    return out


def box_iou(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """IoU between one box ``a`` (4,) and an array of boxes ``b`` (N, 4), xyxy."""
    a = np.asarray(a, dtype=np.float32)
    b = np.asarray(b, dtype=np.float32).reshape(-1, 4)
    if b.size == 0:
        return np.zeros((0,), dtype=np.float32)
    x1 = np.maximum(a[0], b[:, 0])
    y1 = np.maximum(a[1], b[:, 1])
    x2 = np.minimum(a[2], b[:, 2])
    y2 = np.minimum(a[3], b[:, 3])
    inter = np.clip(x2 - x1, 0, None) * np.clip(y2 - y1, 0, None)
    area_a = max(0.0, (a[2] - a[0]) * (a[3] - a[1]))
    area_b = np.clip(b[:, 2] - b[:, 0], 0, None) * np.clip(b[:, 3] - b[:, 1], 0, None)
    union = area_a + area_b - inter
    return np.where(union > 0, inter / np.maximum(union, 1e-9), 0.0)


def nms_per_class(boxes: np.ndarray, scores: np.ndarray, classes: np.ndarray, iou_thr: float) -> np.ndarray:
    """Greedy class-aware non-maximum suppression; returns kept indices."""
    keep_all = []
    for cls in np.unique(classes):
        idx = np.where(classes == cls)[0]
        order = idx[np.argsort(-scores[idx])]
        while order.size:
            i = int(order[0])
            keep_all.append(i)
            if order.size == 1:
                break
            ious = box_iou(boxes[i], boxes[order[1:]])
            order = order[1:][ious <= iou_thr]
    return np.array(sorted(keep_all), dtype=int)


def decode_yolo_raw(
    raw: np.ndarray,
    conf_thr: float = 0.25,
    iou_thr: float = 0.5,
    nc: int = 2,
    imgsz: int = 320,
) -> dict:
    """Decode Ultralytics raw detection output ``(1, 4+nc, N)`` into boxes.

    The exported graph returns ``[cx, cy, w, h, class_scores...]`` per anchor in
    *input-pixel* units (0..imgsz). No objectness channel is present. Returns
    boxes in input pixels as xyxy plus scores and class ids.
    """
    arr = np.asarray(raw, dtype=np.float32)
    if arr.ndim == 3:
        arr = arr[0]
    if arr.shape[0] == 4 + nc:
        pred = arr.T  # (N, 4+nc)
    elif arr.shape[1] == 4 + nc:
        pred = arr
    else:
        raise ValueError(f"Unexpected raw output shape {arr.shape}; expected (*, {4 + nc}, N)")
    boxes_cxcywh = pred[:, :4]
    class_scores = pred[:, 4 : 4 + nc]
    scores = class_scores.max(axis=1)
    classes = class_scores.argmax(axis=1).astype(np.int64)
    keep = scores >= conf_thr
    if not np.any(keep):
        return {
            "boxes": np.zeros((0, 4), dtype=np.float32),
            "scores": np.zeros((0,), dtype=np.float32),
            "classes": np.zeros((0,), dtype=np.int64),
        }
    boxes = xywh_to_xyxy(boxes_cxcywh[keep])
    scores = scores[keep]
    classes = classes[keep]
    keep_idx = nms_per_class(boxes, scores, classes, iou_thr)
    return {"boxes": boxes[keep_idx], "scores": scores[keep_idx], "classes": classes[keep_idx]}


def match_detections(
    boxes: np.ndarray,
    classes: np.ndarray,
    gt_boxes: np.ndarray,
    gt_classes: np.ndarray,
    iou_thr: float = 0.5,
) -> tuple[int, int, int]:
    """Greedy class-aware matching at one IoU threshold.

    Returns (tp, fp, fn). Predictions are matched in descending score order to
    the unmatched ground-truth box of the same class with the highest IoU.
    """
    boxes = np.asarray(boxes, dtype=np.float32).reshape(-1, 4)
    gt_boxes = np.asarray(gt_boxes, dtype=np.float32).reshape(-1, 4)
    tp = fp = 0
    matched = np.zeros(len(gt_boxes), dtype=bool)
    for i in range(len(boxes)):
        best_iou, best_j = 0.0, -1
        for j in range(len(gt_boxes)):
            if matched[j] or int(gt_classes[j]) != int(classes[i]):
                continue
            iou = float(box_iou(boxes[i], gt_boxes[j])[0])
            if iou > best_iou:
                best_iou, best_j = iou, j
        if best_j >= 0 and best_iou >= iou_thr:
            matched[best_j] = True
            tp += 1
        else:
            fp += 1
    fn = int((~matched).sum())
    return tp, fp, fn


def prf(tp: int, fp: int, fn: int) -> dict:
    precision = tp / (tp + fp) if (tp + fp) else 0.0
    recall = tp / (tp + fn) if (tp + fn) else 0.0
    f1 = 2 * precision * recall / (precision + recall) if (precision + recall) else 0.0
    return {"tp": tp, "fp": fp, "fn": fn, "precision": precision, "recall": recall, "f1": f1}


def evaluate_detections(
    raw_by_image: dict[str, np.ndarray],
    gt_by_image: dict[str, dict],
    conf_thr: float = 0.25,
    iou_thr: float = 0.5,
    nc: int = 2,
    imgsz: int = 320,
) -> dict:
    """Evaluate raw YOLO outputs against ground truth at one (conf, IoU) point.

    Precision/recall use class-aware greedy matching at IoU >= iou_thr. The
    confusion matrix uses class-agnostic matching: an unmatched prediction is a
    false positive (background column), an unmatched ground-truth box is a
    missed object (background row), and a matched pair with different classes
    is an off-diagonal confusion.
    """
    tp = fp = fn = 0
    per_class = {c: {"tp": 0, "fp": 0, "fn": 0, "gt": 0, "pred": 0} for c in range(nc)}
    cm = np.zeros((nc + 1, nc + 1), dtype=np.int64)
    total_preds = 0
    for stem, gt in gt_by_image.items():
        raw = raw_by_image[stem]
        det = decode_yolo_raw(raw, conf_thr=conf_thr, iou_thr=iou_thr, nc=nc, imgsz=imgsz)
        boxes, classes = det["boxes"], det["classes"]
        scores = det["scores"]
        total_preds += len(scores)
        gt_boxes, gt_classes = gt["boxes"], gt["classes"]
        for c in range(nc):
            per_class[c]["gt"] += int((gt_classes == c).sum())
            per_class[c]["pred"] += int((classes == c).sum())
        # Class-aware matching for precision/recall.
        order = np.argsort(-scores)
        matched_gt = np.zeros(len(gt_boxes), dtype=bool)
        for i in order:
            best_iou, best_j = 0.0, -1
            for j in range(len(gt_boxes)):
                if matched_gt[j] or int(gt_classes[j]) != int(classes[i]):
                    continue
                iou = float(box_iou(boxes[i], gt_boxes[j])[0])
                if iou > best_iou:
                    best_iou, best_j = iou, j
            if best_j >= 0 and best_iou >= iou_thr:
                matched_gt[best_j] = True
                tp += 1
                per_class[int(classes[i])]["tp"] += 1
            else:
                fp += 1
                per_class[int(classes[i])]["fp"] += 1
        fn += int((~matched_gt).sum())
        for c in range(nc):
            per_class[c]["fn"] = per_class[c]["gt"] - per_class[c]["tp"]

        # Class-agnostic matching for the confusion matrix.
        matched_gt2 = np.zeros(len(gt_boxes), dtype=bool)
        for i in order:
            best_iou, best_j = 0.0, -1
            for j in range(len(gt_boxes)):
                if matched_gt2[j]:
                    continue
                iou = float(box_iou(boxes[i], gt_boxes[j])[0])
                if iou > best_iou:
                    best_iou, best_j = iou, j
            pred_cls = int(classes[i])
            if best_j >= 0 and best_iou >= iou_thr:
                matched_gt2[best_j] = True
                cm[int(gt_classes[best_j]), pred_cls] += 1
            else:
                cm[nc, pred_cls] += 1
        for j in range(len(gt_boxes)):
            if not matched_gt2[j]:
                cm[int(gt_classes[j]), nc] += 1
    overall = prf(tp, fp, fn)
    for c in range(nc):
        pc = per_class[c]
        metrics = prf(pc["tp"], pc["fp"], pc["fn"])
        pc.update({k: (round(v, 4) if isinstance(v, float) else v) for k, v in metrics.items()})
    return {
        "conf": conf_thr,
        "iou": iou_thr,
        "tp": tp,
        "fp": fp,
        "fn": fn,
        "precision": round(overall["precision"], 4),
        "recall": round(overall["recall"], 4),
        "f1": round(overall["f1"], 4),
        "detections": int(total_preds),
        "per_class": per_class,
        "confusion_matrix": cm.tolist(),
    }


def load_val_ground_truth(dataset_root: Path, split: str = "val") -> dict[str, dict]:
    """Load YOLO labels for a split as input-pixel xyxy boxes (images are 320x320)."""
    from PIL import Image

    dataset_root = Path(dataset_root)
    out = {}
    for label_path in sorted((dataset_root / "labels" / split).glob("*.txt")):
        image_path = next((dataset_root / "images" / split).glob(label_path.stem + ".*"))
        with Image.open(image_path) as im:
            w, h = im.size
        boxes, classes = [], []
        for line in label_path.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            cls_id, cx, cy, bw, bh = line.split()
            cx, cy, bw, bh = float(cx), float(cy), float(bw), float(bh)
            boxes.append([(cx - bw / 2) * w, (cy - bh / 2) * h, (cx + bw / 2) * w, (cy + bh / 2) * h])
            classes.append(int(cls_id))
        out[label_path.stem] = {
            "image": image_path.name,
            "width": w,
            "height": h,
            "boxes": np.array(boxes, dtype=np.float32).reshape(-1, 4),
            "classes": np.array(classes, dtype=np.int64),
        }
    return out


# ---------------------------------------------------------------------------
# ONNX audit helpers
# ---------------------------------------------------------------------------
def onnx_audit(model_path: Path) -> dict:
    """Check an ONNX file and summarize its interface, ops, and size."""
    import onnx

    model_path = Path(model_path)
    model = onnx.load(str(model_path))
    onnx.checker.check_model(model)
    graph = model.graph
    opset = [{"domain": op.domain or "ai.onnx", "version": op.version} for op in model.opset_import]
    op_counts: dict[str, int] = {}
    for node in graph.node:
        op_counts[node.op_type] = op_counts.get(node.op_type, 0) + 1

    def tensor_info(vi):
        dims = []
        for d in vi.type.tensor_type.shape.dim:
            dims.append(d.dim_value if d.dim_value > 0 else (d.dim_param or "?"))
        return {"name": vi.name, "shape": dims, "dtype": onnx.TensorProto.DataType.Name(vi.type.tensor_type.elem_type)}

    return {
        "path": model_path.name,
        "bytes": model_path.stat().st_size,
        "ir_version": model.ir_version,
        "opsets": opset,
        "producer": f"{model.producer_name} {model.producer_version}".strip(),
        "nodes": len(graph.node),
        "initializers": len(graph.initializer),
        "op_counts": dict(sorted(op_counts.items(), key=lambda kv: (-kv[1], kv[0]))),
        "inputs": [tensor_info(v) for v in graph.input if v.name not in {i.name for i in graph.initializer}],
        "outputs": [tensor_info(v) for v in graph.output],
    }


def count_onnx_flops(model_path: Path) -> dict:
    """Estimate MACs/FLOPs for Conv, Gemm, and MatMul nodes using ONNX shape inference.

    Bias additions and element-wise/activation ops are ignored; for a YOLO
    convolutional detector these sparse ops are a small fraction of total
    arithmetic. Returns counts and per-op breakdown.
    """
    import onnx
    from onnx import shape_inference

    model = onnx.load(str(model_path))
    inferred = shape_inference.infer_shapes(model)
    graph = inferred.graph

    shapes: dict[str, tuple[int, ...]] = {}
    for vi in list(graph.input) + list(graph.value_info) + list(graph.output):
        dims = tuple(d.dim_value for d in vi.type.tensor_type.shape.dim)
        if dims and all(d > 0 for d in dims):
            shapes[vi.name] = dims
    for init in graph.initializer:
        shapes[init.name] = tuple(init.dims)

    macs_by_op: dict[str, int] = {}
    total_macs = 0
    for node in graph.node:
        macs = 0
        if node.op_type == "Conv":
            w_shape = shapes.get(node.input[1])
            out_shape = shapes.get(node.output[0])
            in_shape = shapes.get(node.input[0])
            if not w_shape or not out_shape:
                continue
            group = 1
            for attr in node.attribute:
                if attr.name == "group":
                    group = attr.i
            cout, cin_g, kh, kw = w_shape
            n, _, oh, ow = out_shape
            macs = int(n) * int(cout) * int(oh) * int(ow) * int(cin_g) * int(kh) * int(kw)
            if group > 1 and in_shape:
                pass  # cin_g already equals Cin/group
        elif node.op_type == "Gemm":
            a_shape = shapes.get(node.input[0])
            b_shape = shapes.get(node.input[1])
            if a_shape and b_shape:
                trans_b = False
                for attr in node.attribute:
                    if attr.name == "transB":
                        trans_b = bool(attr.i)
                m, k = int(a_shape[0]), int(a_shape[1])
                n = int(b_shape[0]) if trans_b else int(b_shape[1])
                macs = m * k * n
        elif node.op_type == "MatMul":
            a_shape = shapes.get(node.input[0])
            b_shape = shapes.get(node.input[1])
            if a_shape and b_shape and len(a_shape) >= 2 and len(b_shape) >= 2:
                macs = int(np.prod(a_shape[:-1])) * int(a_shape[-1]) * int(b_shape[-1])
        if macs:
            macs_by_op[node.op_type] = macs_by_op.get(node.op_type, 0) + macs
            total_macs += macs
    return {
        "macs": int(total_macs),
        "flops": int(2 * total_macs),
        "gflops": round(2 * total_macs / 1e9, 4),
        "macs_by_op": macs_by_op,
        "note": "Conv + Gemm + MatMul only; bias adds and element-wise ops excluded.",
    }


def json_dump(obj, path: Path) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, indent=2) + "\n", encoding="utf-8")


# ---------------------------------------------------------------------------
# Ultralytics console capture (keeps executed notebooks readable and portable)
# ---------------------------------------------------------------------------
class _LogCapture:
    """Context manager that silences Ultralytics logging/tqdm output.

    Ultralytics prints progress bars and absolute save paths to the console.
    Executed course notebooks should contain clean, portable outputs, so the
    demo notebooks capture these logs and print their own summaries instead.
    The logger streams are restored on exit, so normal use is unaffected.
    """

    def __init__(self) -> None:
        self.buffer = None
        self._old: list[tuple[object, object]] = []

    def __enter__(self):
        import contextlib
        import io

        from ultralytics.utils import LOGGER

        self.buffer = io.StringIO()
        self._old = [(handler, handler.stream) for handler in LOGGER.handlers]
        for handler, _ in self._old:
            handler.setStream(self.buffer)
        self._ctx = contextlib.ExitStack()
        self._ctx.enter_context(contextlib.redirect_stdout(self.buffer))
        self._ctx.enter_context(contextlib.redirect_stderr(self.buffer))
        return self.buffer

    def __exit__(self, exc_type, exc, tb):
        try:
            self._ctx.close()
        finally:
            for handler, stream in self._old:
                handler.setStream(stream)
        return False


def capture_ultralytics_logs() -> _LogCapture:
    """Return a context manager capturing Ultralytics console output."""
    return _LogCapture()
