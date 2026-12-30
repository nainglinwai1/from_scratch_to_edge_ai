"""Shared helpers for Week 9 — Compiling for the SG2002 NPU with TPU-MLIR.

Original course helper module used by the demo notebooks, the lab script, and the
exercise notebooks. It reads the archived TPU-MLIR artifacts shipped under
``demos/artifacts/tpu_mlir/`` and can optionally re-run the four TPU-MLIR commands
in the ``sophgo/tpuc_dev:v3.4`` Docker image when a TPU-MLIR virtual environment is
mounted into the container.

Conventions
-----------
* Model input: NCHW float32, batch 1, ``(1, 1, 28, 28)`` grayscale MNIST.
* Host preprocessing: ``ToTensor()`` then ``Normalize((0.1307,), (0.3081,))``.
* TPU-MLIR preprocessing at the image node: ``(pixel - mean) * scale`` with
  ``mean = 33.3285`` and ``scale = 0.012728233`` for raw 0..255 pixels.
* The compiled cvimodel is fed the already-normalized float32 tensor when it is
  called directly through ``model_runner.model_inference`` (the simulator path used
  in Week 9). Week 10 will confirm the same contract on the LicheeRV Nano.
* All accuracy numbers in the archived results are simulator results, not on-board
  measurements.

No absolute paths are hard-coded. The module resolves its own folder from
``__file__``; the Docker rebuild helper takes the TPU-MLIR venv path as an argument
(for example from the ``W09_TPU_ENV`` environment variable).
"""

from __future__ import annotations

import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from typing import Any, Iterable

import numpy as np
from PIL import Image

SEED = 42

MNIST_MEAN = 0.1307
MNIST_STD = 0.3081
TPU_MEAN = 33.3285
TPU_SCALE = 0.012728233
TPU_IMAGE = "sophgo/tpuc_dev:v3.4"
TPU_IMAGE_NAME = "tinycnn_cv181x_int8.cvimodel"
BF16_IMAGE_NAME = "tinycnn_cv181x_bf16.cvimodel"

DEMO_DIR = Path(__file__).resolve().parent
MODULE_DIR = DEMO_DIR.parent
ARTIFACTS_DIR = DEMO_DIR / "artifacts" / "tpu_mlir"
LOGS_DIR = ARTIFACTS_DIR / "logs"
RESULTS_JSON = ARTIFACTS_DIR / "tpu_mlir_results.json"

#: Files shipped with the module (relative to ARTIFACTS_DIR).
EXPECTED_SIZES = {
    "tinycnn_fp32.onnx": 425503,
    "tinycnn.mlir": 4160,
    "tinycnn_cali_table": 796,
    "tinycnn_cv181x_int8.cvimodel": 111984,
    "tinycnn_cv181x_bf16.cvimodel": 217624,
}


# ---------------------------------------------------------------------------
# Path and environment helpers
# ---------------------------------------------------------------------------

def find_demos_dir(start: Path | None = None) -> Path:
    """Locate the ``demos/`` folder whether a notebook runs in demos/ or exercises/."""
    start = Path.cwd() if start is None else Path(start)
    for base in [start, *start.parents]:
        cand = base / "demos" / "week09_support.py"
        if cand.exists():
            return cand.parent
        if (base / "week09_support.py").exists():
            return base
    return DEMO_DIR


def load_results() -> dict[str, Any]:
    """Load the archived Week 9 results JSON (canonical reference numbers)."""
    return json.loads(RESULTS_JSON.read_text())


def rel(path: Path) -> str:
    """Return a display path relative to the module folder or the current folder."""
    path = Path(path).resolve()
    for base in (Path.cwd().resolve(), MODULE_DIR):
        try:
            return str(path.relative_to(base))
        except ValueError:
            continue
    return path.name


# ---------------------------------------------------------------------------
# Preprocessing arithmetic
# ---------------------------------------------------------------------------

def normalization_to_mean_scale(mean: float, std: float, pixel_max: float = 255.0) -> tuple[float, float]:
    """Convert a ``(p/pixel_max - mean) / std`` recipe into TPU-MLIR mean and scale.

    TPU-MLIR computes ``(pixel - mean_px) * scale`` on raw 0..255 pixels, where
    ``pixel / pixel_max - mean = (pixel - mean * pixel_max) / pixel_max``.
    """
    mean_px = mean * pixel_max
    scale = 1.0 / (pixel_max * std)
    return mean_px, scale


def preprocess_pixels(pixels: np.ndarray, mean_px: float = TPU_MEAN, scale: float = TPU_SCALE) -> np.ndarray:
    """Apply TPU-MLIR's image-node preprocessing: ``(pixel - mean) * scale``."""
    arr = np.asarray(pixels, dtype=np.float32)
    return (arr - np.float32(mean_px)) * np.float32(scale)


def load_png_gray(path: Path) -> np.ndarray:
    """Load an 8-bit grayscale PNG as a ``uint8`` array."""
    with Image.open(path) as im:
        return np.array(im.convert("L"), dtype=np.uint8)


# ---------------------------------------------------------------------------
# Artifact parsers
# ---------------------------------------------------------------------------

def parse_calibration_table(path: Path) -> tuple[dict[str, Any], dict[str, dict[str, float]]]:
    """Parse a TPU-MLIR calibration table into header metadata and op rows."""
    meta: dict[str, Any] = {"ops": []}
    rows: dict[str, dict[str, float]] = {}
    for line in Path(path).read_text(encoding="utf-8").splitlines():
        if line.startswith("#") or not line.strip():
            if "mlir version" in line:
                meta["mlir_version"] = line.split(":", 1)[1].split("cali version")[0].strip()
            elif "quantization threshold calculation method" in line:
                meta["method"] = line.split(":", 1)[1].strip()
            elif "histogram number" in line:
                meta["histogram_number"] = int(line.split(":", 1)[1])
            elif "sample number" in line:
                meta["sample_number"] = int(line.split(":", 1)[1])
            elif "tune number" in line:
                meta["tune_number"] = int(line.split(":", 1)[1])
            continue
        parts = line.split()
        if parts[0] == "op_name":
            continue
        name = parts[0]
        rows[name] = {
            "threshold": float(parts[1]),
            "min": float(parts[2]),
            "max": float(parts[3]),
            "qscale": float(parts[1]) / 127.0,
        }
        meta["ops"].append(name)
    return meta, rows


def parse_tensor_info(path: Path) -> list[dict[str, Any]]:
    """Parse ``*_tensor_info.txt`` (cmdbuf layer/tensor table) into row dicts."""
    rows: list[dict[str, Any]] = []
    lines = Path(path).read_text(encoding="utf-8").splitlines()
    for line in lines[1:]:
        if not line.strip():
            continue
        p = line.split()
        if len(p) < 10:
            continue
        rows.append({
            "layer_id": int(p[0]),
            "tensor_name": p[1],
            "in_group": p[2] == "true",
            "ignore": p[3] == "true",
            "gaddr": p[4],
            "g_shape": p[5],
            "lg_idx_slice": p[6],
            "laddr": p[7],
            "qtype": p[8],
            "qscale": None if p[9] == "x" else float(p[9]),
        })
    return rows


def parse_mlir_input_preprocess(path: Path) -> dict[str, Any]:
    """Extract the top.Input preprocessing attributes and module FLOPs from MLIR."""
    text = Path(path).read_text(encoding="utf-8")
    out: dict[str, Any] = {}
    m = re.search(r'module\.FLOPs = (\d+)', text)
    if m:
        out["module_flops"] = int(m.group(1))
    m = re.search(r'"top\.Input"\([^)]*\)\s*\{([^}]*)\}', text)
    if not m:
        return out
    body = m.group(1)
    for key, pat in [
        ("mean", r'mean = \[([^\]]+)\]'),
        ("scale", r'scale = \[([^\]]+)\]'),
        ("pixel_format", r'pixel_format = "([^"]+)"'),
        ("channel_format", r'channel_format = "([^"]+)"'),
        ("do_preprocess", r'do_preprocess = (true|false)'),
    ]:
        mm = re.search(pat, body)
        if not mm:
            continue
        val = mm.group(1)
        if key in ("mean", "scale"):
            out[key] = [float(x) for x in val.split(",")]
        elif key == "do_preprocess":
            out[key] = val == "true"
        else:
            out[key] = val
    return out


def read_image_set(calib_dir: Path) -> dict[str, Any]:
    """Summarize an image-folder calibration set (counts, sizes, pixel statistics)."""
    files = sorted(p for p in Path(calib_dir).iterdir() if p.is_file())
    sizes: set[tuple[int, int]] = set()
    modes: set[str] = set()
    extensions: dict[str, int] = {}
    mins: list[float] = []
    maxs: list[float] = []
    means: list[float] = []
    for f in files:
        extensions[f.suffix] = extensions.get(f.suffix, 0) + 1
        with Image.open(f) as im:
            sizes.add(im.size)
            modes.add(im.mode)
            arr = np.array(im.convert("L"), dtype=np.float32)
        mins.append(float(arr.min()))
        maxs.append(float(arr.max()))
        means.append(float(arr.mean()))
    return {
        "count": len(files),
        "sizes": sorted(sizes),
        "modes": sorted(modes),
        "extensions": extensions,
        "pixel_min": min(mins) if mins else None,
        "pixel_max": max(maxs) if maxs else None,
        "mean_pixel": float(np.mean(means)) if means else None,
    }


# ---------------------------------------------------------------------------
# TPU-MLIR artifact / size comparisons
# ---------------------------------------------------------------------------

def size_comparison() -> dict[str, Any]:
    """Read the archived size comparison block."""
    return load_results()["size_comparison"]


def artifact_inventory() -> dict[str, int]:
    """Actual file sizes of the shipped TPU-MLIR artifacts."""
    return {name: (ARTIFACTS_DIR / name).stat().st_size for name in sorted(EXPECTED_SIZES)}


# ---------------------------------------------------------------------------
# Optional Docker rebuild (verified in the course environment; skipped otherwise)
# ---------------------------------------------------------------------------

def tpu_env_from_env() -> Path | None:
    """Return the host path of the TPU-MLIR venv from ``W09_TPU_ENV`` if set."""
    raw = os.environ.get("W09_TPU_ENV", "").strip()
    if not raw:
        return None
    p = Path(raw).expanduser()
    return p if p.is_dir() else None


def docker_image_available(image: str = TPU_IMAGE) -> bool:
    """True if the Docker CLI can see the requested image."""
    try:
        res = subprocess.run(
            ["docker", "image", "inspect", image],
            stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, timeout=30,
        )
        return res.returncode == 0
    except (OSError, subprocess.SubprocessError):
        return False


_SINGLE_IMAGE_SCRIPT = r'''
import json, sys, sysconfig
import numpy as np
site = sysconfig.get_paths()["purelib"]
sys.path.insert(0, site)
from tpu_mlir.python.tools import model_runner

x = np.load("tinycnn_in_f32.npz")["input"]
out = {}
for name in ("int8", "bf16"):
    result = model_runner.model_inference(
        {"input": x}, f"tinycnn_cv181x_{name}.cvimodel")
    key = list(result.keys())[-1]
    out[name] = np.asarray(result[key]).reshape(-1).tolist()
json.dump(out, open("one_out.json", "w"), indent=2)
'''


def _count(pattern: str, text: str, flags: int = 0) -> int:
    return len(re.findall(pattern, text, flags))


def _tail(text: str, n: int = 8) -> str:
    lines = [ln for ln in text.replace("\r", "\n").splitlines() if ln.strip()]
    return "\n".join(lines[-n:])


def run_docker_pipeline(
    tpu_env: Path,
    *,
    image: str = TPU_IMAGE,
    calib_dir: Path | None = None,
    onnx_path: Path | None = None,
    test_image: Path | None = None,
    keep_workdir: bool = False,
) -> dict[str, Any]:
    """Re-run the four TPU-MLIR commands from the lab in the Docker image.

    Inputs default to the archived artifacts. The TPU-MLIR venv ``tpu_env`` is
    mounted read-only at ``/workspace/tpu_env`` and the temporary working folder at
    ``/workspace/work``. Returns a JSON-serialisable summary; no absolute host paths
    are included in the returned dictionary. Raises RuntimeError on failure.
    """
    tpu_env = Path(tpu_env)
    if not tpu_env.is_dir():
        raise RuntimeError("TPU-MLIR venv folder not found")
    if not docker_image_available(image):
        raise RuntimeError(f"Docker image {image} is not available")
    calib_src = Path(calib_dir) if calib_dir else ARTIFACTS_DIR / "calib"
    onnx_src = Path(onnx_path) if onnx_path else ARTIFACTS_DIR / "tinycnn_fp32.onnx"
    test_src = Path(test_image) if test_image else ARTIFACTS_DIR / "test_0.png"

    work = Path(tempfile.mkdtemp(prefix="w09_tpu_lab_"))
    logs = work / "logs"
    logs.mkdir()
    try:
        shutil.copy2(onnx_src, work / "tinycnn_fp32.onnx")
        shutil.copy2(test_src, work / "test_0.png")
        shutil.copytree(calib_src, work / "calib")
        (work / "one_image.py").write_text(_SINGLE_IMAGE_SCRIPT, encoding="utf-8")

        def run(cmd: str, log_name: str) -> tuple[int, str, float]:
            t0 = time.time()
            full = [
                "docker", "run", "--rm", "--network", "host",
                "-v", f"{tpu_env}:/workspace/tpu_env:ro",
                "-v", f"{work}:/workspace/work",
                "-w", "/workspace/work",
                image,
                "bash", "-lc", f"source ../tpu_env/bin/activate && {cmd}",
            ]
            res = subprocess.run(full, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, timeout=600)
            elapsed = round(time.time() - t0, 2)
            (logs / log_name).write_text(res.stdout, encoding="utf-8", errors="replace")
            return res.returncode, res.stdout, elapsed

        commands = {
            "model_transform": (
                "model_transform.py --model_name tinycnn --model_def tinycnn_fp32.onnx "
                "--input_shapes [[1,1,28,28]] --mean 33.3285 --scale 0.012728233 "
                "--pixel_format gray --test_input test_0.png --test_result tinycnn_top.npz "
                "--mlir tinycnn.mlir"
            ),
            "run_calibration": (
                "run_calibration.py tinycnn.mlir --dataset calib --input_num 100 "
                "-o tinycnn_cali_table"
            ),
            "deploy_int8": (
                "model_deploy.py --mlir tinycnn.mlir --quantize INT8 "
                "--calibration_table tinycnn_cali_table --processor cv181x "
                "--test_input tinycnn_in_f32.npz --test_reference tinycnn_top.npz "
                "--tolerance 0.85,0.45 --model tinycnn_cv181x_int8.cvimodel"
            ),
            "deploy_bf16": (
                "model_deploy.py --mlir tinycnn.mlir --quantize BF16 --processor cv181x "
                "--test_input tinycnn_in_f32.npz --test_reference tinycnn_top.npz "
                "--tolerance 0.85,0.45 --model tinycnn_cv181x_bf16.cvimodel"
            ),
        }
        summary: dict[str, Any] = {"commands": commands, "steps": {}, "timings_s": {}}
        for step, cmd, log_name in [
            ("model_transform", commands["model_transform"], "model_transform.log"),
            ("run_calibration", commands["run_calibration"], "run_calibration.log"),
            ("deploy_int8", commands["deploy_int8"], "model_deploy_int8.log"),
            ("deploy_bf16", commands["deploy_bf16"], "model_deploy_bf16.log"),
        ]:
            rc, out, elapsed = run(cmd, log_name)
            summary["timings_s"][step] = elapsed
            if rc != 0:
                raise RuntimeError(f"{step} failed (exit {rc}): {_tail(out)}")
            summary["steps"][step] = {"exit_code": rc, "seconds": elapsed}

        transform_log = (logs / "model_transform.log").read_text(errors="replace")
        m_eq = re.search(r"(\d+) equal, (\d+) close, (\d+) similar", transform_log)
        summary["model_transform"] = {
            "layers_compared": int((re.search(r"(\d+) compared", transform_log) or [0, 0])[1]),
            "passed": int((re.search(r"(\d+) passed", transform_log) or [0, 0])[1]),
            "failed": int((re.search(r"(\d+) failed", transform_log) or [0, 0])[1]),
            "equal": int(m_eq.group(1)) if m_eq else None,
            "close": int(m_eq.group(2)) if m_eq else None,
            "similar": int(m_eq.group(3)) if m_eq else None,
            "npz_compare_passed": "npz compare PASSED" in transform_log,
            "min_similarity_line": next(
                (ln.strip() for ln in transform_log.splitlines() if "min_similiarity" in ln), ""),
        }

        meta, rows = parse_calibration_table(work / "tinycnn_cali_table")
        summary["calibration"] = {
            "sample_number": meta.get("sample_number"),
            "method": meta.get("method"),
            "histogram_number": meta.get("histogram_number"),
            "tune_number": meta.get("tune_number"),
            "rows": rows,
        }
        summary["sizes"] = {
            "int8_cvimodel": (work / TPU_IMAGE_NAME).stat().st_size,
            "bf16_cvimodel": (work / BF16_IMAGE_NAME).stat().st_size,
            "cali_table": (work / "tinycnn_cali_table").stat().st_size,
            "mlir": (work / "tinycnn.mlir").stat().st_size,
        }
        deploy_int8_log = (logs / "model_deploy_int8.log").read_text(errors="replace").replace("\r", "\n")
        deploy_bf16_log = (logs / "model_deploy_bf16.log").read_text(errors="replace").replace("\r", "\n")
        summary["deploy"] = {
            "int8": {
                "passed_gates": deploy_int8_log.count("npz compare PASSED"),
                "gate_lines": [ln.strip() for ln in deploy_int8_log.splitlines() if "min_similiarity" in ln],
            },
            "bf16": {
                "passed_gates": deploy_bf16_log.count("npz compare PASSED"),
                "gate_lines": [ln.strip() for ln in deploy_bf16_log.splitlines() if "min_similiarity" in ln],
            },
        }

        # Single-image inference with the rebuilt INT8 and BF16 cvimodels.
        rc, out, elapsed = run("python one_image.py", "one_out.log.txt")
        summary["timings_s"]["one_image"] = elapsed
        if rc != 0:
            raise RuntimeError(f"single-image inference failed (exit {rc}): {_tail(out)}")
        one = json.loads((work / "one_out.json").read_text())
        summary["single_image_logits"] = one
        top = np.load(work / "tinycnn_top.npz")["logits_Gemm"].reshape(-1)
        summary["single_image_argmax"] = {
            "int8": int(np.argmax(one["int8"])),
            "bf16": int(np.argmax(one["bf16"])),
            "fp32": int(np.argmax(top)),
        }
        summary["single_image_max_abs_diff"] = {
            "int8": round(float(np.abs(np.array(one["int8"]) - top).max()), 6),
            "bf16": round(float(np.abs(np.array(one["bf16"]) - top).max()), 6),
        }
        summary["kept_workdir"] = bool(keep_workdir)
        if keep_workdir:
            summary["workdir"] = str(work)
        return summary
    finally:
        if not keep_workdir:
            shutil.rmtree(work, ignore_errors=True)


if __name__ == "__main__":
    # Small self-check when executed directly.
    meta, rows = parse_calibration_table(ARTIFACTS_DIR / "tinycnn_cali_table")
    print("calibration ops:", len(rows), "sample number:", meta.get("sample_number"))
    print("tensor_info rows:", len(parse_tensor_info(ARTIFACTS_DIR / "tinycnn_cv181x_int8_tensor_info.txt")))
    print("mlir preprocess:", parse_mlir_input_preprocess(ARTIFACTS_DIR / "tinycnn.mlir"))
    print("artifact sizes:", artifact_inventory())
    print("image set:", read_image_set(ARTIFACTS_DIR / "calib"))
