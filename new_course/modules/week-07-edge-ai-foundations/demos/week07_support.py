"""Week 7 planning helpers: edge-AI budgets, worksheets, and pipeline checks.

Pure Python + NumPy. Every number in the Week 7 demos, lessons, slides, quiz,
and solutions is produced by the functions in this module (or by arithmetic
shown in the lessons), so the module has one canonical set of numbers.

Conventions
-----------
* Decimal MB = 10^6 bytes; binary MiB = 2^20 = 1,048,576 bytes.
* FP32 = 4 bytes, FP16 = 2 bytes, INT8 = 1 byte per parameter/activation.
* 1 MAC (multiply-accumulate) = 2 FLOPs. The course treats 1 TOPS as 10^12
  FLOPs/s; vendor TOPS definitions can differ, so state the convention.
* Peak GPU/NPU times are floors (FLOPs / peak throughput), not predictions.

Hardware facts are planning constants from the Sipeed LicheeRV Nano wiki and
the SG2002 documentation cited in ``references.md``. Model specs are defined
in this file; illustrative inputs are labelled as such.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

SEED = 42

MB = 1_000_000
MIB = 1_048_576
BYTES_PER_VALUE = {"FP32": 4, "FP16": 2, "INT8": 1}
DTYPES = ("FP32", "FP16", "INT8")

#: SG2002 / LicheeRV Nano planning constants (verified against vendor docs).
SG2002 = {
    "soc": "Sophgo SG2002",
    "big_core": "1 GHz RISC-V Xuantie C906 or Arm Cortex-A53, pin-selectable",
    "minor_core": "700 MHz RISC-V Xuantie C906 coprocessor",
    "low_power_core": "8051 low-power core (25-300 MHz per Sipeed wiki)",
    "npu": "1 TOPS INT8; BF16 supported",
    "memory": "256 MiB DDR3 SiP (2 Gbit; vendor label '256 MB')",
    "storage": "TF card or SD NAND (bootable)",
    "camera": "4-lane MIPI CSI input (22-pin), dual CSI split supported",
    "display": "2-lane MIPI DSI output (31-pin)",
    "usb": "1 x USB 2.0 OTG Type-C",
    "wireless": "Wi-Fi 6 + BLE on W variants",
    "ethernet": "100M RJ45 on E variants",
    "os": "Buildroot Linux or Debian",
    "beta_note": "beta PCB revision 70405 is limited to 0.5 TOPS",
    "toolchain": "TPU-MLIR CV18xx path (--processor cv181x; examples use cv183x)",
}

#: Peak NPU throughput used for arithmetic floors (FLOPs/s).
NPU_TOPS = 1.0
NPU_PEAK_FLOPS = NPU_TOPS * 1e12

# ---------------------------------------------------------------------------
# Model definitions
# ---------------------------------------------------------------------------

# Layer rows use output spatial size for convolutions, matching the formula
# MACs = H x W x Cout x Cin x Kh x Kw. Bias terms are included in parameters
# and omitted from MACs (one add per output; negligible at this scale).
TINYCNN_LAYERS = [
    {"name": "conv1", "type": "conv", "cin": 1, "cout": 16, "k": 3, "out_hw": (28, 28)},
    {"name": "pool1", "type": "pool", "k": 2, "out_hw": (14, 14)},
    {"name": "conv2", "type": "conv", "cin": 16, "cout": 32, "k": 3, "out_hw": (14, 14)},
    {"name": "pool2", "type": "pool", "k": 2, "out_hw": (7, 7)},
    {"name": "fc1", "type": "linear", "in": 1568, "out": 64},
    {"name": "fc2", "type": "linear", "in": 64, "out": 10},
]

CIFAR10CNN_LAYERS = [
    {"name": "conv1", "type": "conv", "cin": 3, "cout": 32, "k": 3, "out_hw": (32, 32)},
    {"name": "conv2", "type": "conv", "cin": 32, "cout": 32, "k": 3, "out_hw": (32, 32)},
    {"name": "pool1", "type": "pool", "k": 2, "out_hw": (16, 16)},
    {"name": "conv3", "type": "conv", "cin": 32, "cout": 64, "k": 3, "out_hw": (16, 16)},
    {"name": "conv4", "type": "conv", "cin": 64, "cout": 64, "k": 3, "out_hw": (16, 16)},
    {"name": "pool2", "type": "pool", "k": 2, "out_hw": (8, 8)},
    {"name": "conv5", "type": "conv", "cin": 64, "cout": 128, "k": 3, "out_hw": (8, 8)},
    {"name": "pool3", "type": "pool", "k": 2, "out_hw": (4, 4)},
    {"name": "fc1", "type": "linear", "in": 2048, "out": 256},
    {"name": "fc2", "type": "linear", "in": 256, "out": 10},
]

MODELS = {
    "TinyCNN": {
        "display": "TinyCNN (MNIST)",
        "input_shape": (1, 1, 28, 28),
        "layers": TINYCNN_LAYERS,
        "largest_activation_elems": 16 * 28 * 28,
        "largest_activation_note": "16 x 28 x 28 (first convolution output)",
        "source": "Week 8 TinyCNN architecture; 105,866 parameters",
    },
    "CIFAR10CNN": {
        "display": "CIFAR10CNN (CIFAR-10)",
        "input_shape": (1, 3, 32, 32),
        "layers": CIFAR10CNN_LAYERS,
        "largest_activation_elems": 32 * 32 * 32,
        "largest_activation_note": "32 x 32 x 32 (first two convolution outputs)",
        "source": "Week 6 CIFAR10CNN architecture; 666,538 parameters",
    },
    "Detector-D": {
        "display": "Detector-D (illustrative 30M)",
        "input_shape": (1, 3, 640, 640),
        "params": 30_000_000,
        "total_macs": 23_600_000_000,
        "conv_macs": 23_600_000_000,
        "linear_macs": 0,
        "largest_activation_elems": 32 * 320 * 320,
        "largest_activation_note": (
            "32 x 320 x 320 after an assumed stride-2 first convolution"
        ),
        "source": "Illustrative 640x640 detector planning spec (47.2 GFLOPs); "
        "not a specific published model",
    },
}

# ---------------------------------------------------------------------------
# Memory and arithmetic
# ---------------------------------------------------------------------------


def weight_bytes(parameters: int, dtype: str) -> int:
    """Bytes needed for *parameters* stored at *dtype* (FP32/FP16/INT8)."""
    return int(parameters) * BYTES_PER_VALUE[dtype]


def to_mb(nbytes: float) -> float:
    """Decimal megabytes: 1 MB = 10^6 bytes."""
    return nbytes / MB


def to_mib(nbytes: float) -> float:
    """Binary mebibytes: 1 MiB = 2^20 bytes."""
    return nbytes / MIB


def conv_params(cin: int, cout: int, k: int, bias: bool = True) -> int:
    """Parameters of a dense k x k convolution (groups = 1)."""
    return cout * (cin * k * k + (1 if bias else 0))


def conv_macs(cin: int, cout: int, out_h: int, out_w: int, k: int) -> int:
    """MACs of a dense k x k convolution (groups = 1), bias excluded."""
    return out_h * out_w * cout * cin * k * k


def linear_params(fan_in: int, fan_out: int, bias: bool = True) -> int:
    """Parameters of a fully connected layer."""
    return fan_in * fan_out + (fan_out if bias else 0)


def linear_macs(fan_in: int, fan_out: int) -> int:
    """MACs of a fully connected layer, bias excluded."""
    return fan_in * fan_out


def layer_table(layers: list[dict]) -> list[dict]:
    """Per-layer parameter and MAC rows for the course's small CNNs."""
    rows = []
    for layer in layers:
        if layer["type"] == "conv":
            h, w = layer["out_hw"]
            rows.append(
                {
                    "name": layer["name"],
                    "type": "conv",
                    "params": conv_params(layer["cin"], layer["cout"], layer["k"]),
                    "macs": conv_macs(
                        layer["cin"], layer["cout"], h, w, layer["k"]
                    ),
                }
            )
        elif layer["type"] == "linear":
            rows.append(
                {
                    "name": layer["name"],
                    "type": "linear",
                    "params": linear_params(layer["in"], layer["out"]),
                    "macs": linear_macs(layer["in"], layer["out"]),
                }
            )
        else:  # pool/activation rows carry no weights or MACs in this estimate
            rows.append({"name": layer["name"], "type": layer["type"], "params": 0, "macs": 0})
    return rows


def model_stats(name: str) -> dict:
    """Return parameters, MACs/FLOPs, memory, and peak time for a model."""
    spec = MODELS[name]
    if "layers" in spec:
        rows = layer_table(spec["layers"])
        params = sum(r["params"] for r in rows)
        conv_m = sum(r["macs"] for r in rows if r["type"] == "conv")
        linear_m = sum(r["macs"] for r in rows if r["type"] == "linear")
        rows_out = rows
    else:
        params = spec["params"]
        conv_m = spec["conv_macs"]
        linear_m = spec["linear_macs"]
        rows_out = []
    total_macs = conv_m + linear_m
    total_flops = 2 * total_macs
    peak_s = total_flops / NPU_PEAK_FLOPS
    act_elems = spec["largest_activation_elems"]
    out = {
        "name": name,
        "display": spec["display"],
        "params": params,
        "conv_macs": conv_m,
        "linear_macs": linear_m,
        "total_macs": total_macs,
        "total_flops": total_flops,
        "mflops": total_flops / 1e6,
        "gflops": total_flops / 1e9,
        "input_shape": list(spec["input_shape"]),
        "largest_activation_elems": act_elems,
        "largest_activation_note": spec["largest_activation_note"],
        "source": spec["source"],
        "peak_ms_at_1tops": peak_s * 1000.0,
        "peak_us_at_1tops": peak_s * 1e6,
        "layers": rows_out,
        "weight_bytes": {d: weight_bytes(params, d) for d in DTYPES},
        "weight_mb": {d: to_mb(weight_bytes(params, d)) for d in DTYPES},
        "weight_mib": {d: to_mib(weight_bytes(params, d)) for d in DTYPES},
        "activation_bytes": {
            d: 2 * act_elems * BYTES_PER_VALUE[d] for d in DTYPES
        },
        "activation_mib": {
            d: to_mib(2 * act_elems * BYTES_PER_VALUE[d]) for d in DTYPES
        },
    }
    out["runtime_mib"] = {
        d: out["weight_mib"][d] + out["activation_mib"][d] for d in DTYPES
    }
    return out


# ---------------------------------------------------------------------------
# SG2002 memory budget
# ---------------------------------------------------------------------------

#: Planning reserves on the 256 MiB board (MiB). Replace with board measurements.
SG2002_BUDGET = {
    "total_mib": 256,
    "os_mib": 64,
    "runtime_mib": 24,
    "io_mib": 16,
    "headroom_mib": 32,
}


def working_memory_mib(budget: dict | None = None) -> dict:
    """Subtract planning reserves from the 256 MiB board memory."""
    b = dict(SG2002_BUDGET if budget is None else budget)
    reserved = b["os_mib"] + b["runtime_mib"] + b["io_mib"] + b["headroom_mib"]
    b["reserved_mib"] = reserved
    b["working_mib"] = b["total_mib"] - reserved
    return b


def memory_fit(stats: dict, working_mib: float, dtype: str = "INT8") -> dict:
    """Compare a model's weight + activation estimate with *working_mib*."""
    total = stats["runtime_mib"][dtype]
    return {
        "dtype": dtype,
        "weights_mib": stats["weight_mib"][dtype],
        "activations_mib": stats["activation_mib"][dtype],
        "total_mib": total,
        "fits": bool(total <= working_mib),
        "headroom_mib": working_mib - total,
        "overflow_mib": max(0.0, total - working_mib),
    }


# ---------------------------------------------------------------------------
# Latency, throughput, and frame budgets
# ---------------------------------------------------------------------------


def fps_from_latency_ms(latency_ms: float) -> float:
    """Frames per second at batch 1 from per-inference latency."""
    return 1000.0 / latency_ms


def latency_ms_from_fps(fps: float) -> float:
    """Frame period in milliseconds for a target frame rate."""
    return 1000.0 / fps


def frame_budget(fps: float, overhead_ms: float) -> dict:
    """Split a frame period into overhead and inference budget."""
    period = latency_ms_from_fps(fps)
    return {
        "fps": fps,
        "period_ms": period,
        "overhead_ms": overhead_ms,
        "inference_budget_ms": period - overhead_ms,
    }


# ---------------------------------------------------------------------------
# Bandwidth, transfer, and energy arithmetic
# ---------------------------------------------------------------------------


def raw_frame_bytes(width: int = 1920, height: int = 1080, channels: int = 3) -> int:
    """Uncompressed RGB frame size in bytes (uint8)."""
    return width * height * channels


def transfer_ms(nbytes: float, link_mbps: float) -> float:
    """Time to move *nbytes* over a link rated in decimal megabits per second."""
    return (nbytes * 8.0) / (link_mbps * 1e6) * 1000.0


def cloud_roundtrip_ms(
    nbytes: float, link_mbps: float, rtt_ms: float, cloud_inference_ms: float
) -> dict:
    """Transfer + round-trip time + cloud inference for one frame."""
    transfer = transfer_ms(nbytes, link_mbps)
    total = transfer + rtt_ms + cloud_inference_ms
    return {
        "link_mbps": link_mbps,
        "transfer_ms": transfer,
        "rtt_ms": rtt_ms,
        "cloud_inference_ms": cloud_inference_ms,
        "total_ms": total,
        "effective_fps": 1000.0 / total,
    }


def energy_budget(
    battery_mah: float = 10_000.0,
    battery_v: float = 3.7,
    active_w: float = 3.0,
    sleep_w: float = 0.05,
    active_s: float = 60.0,
    period_s: float = 600.0,
) -> dict:
    """Illustrative battery/duty-cycle arithmetic (not a board measurement)."""
    battery_wh = battery_mah / 1000.0 * battery_v
    battery_j = battery_wh * 3600.0
    duty = active_s / period_s
    avg_w = duty * active_w + (1.0 - duty) * sleep_w
    return {
        "battery_mah": battery_mah,
        "battery_v": battery_v,
        "battery_wh": battery_wh,
        "battery_j": battery_j,
        "active_w": active_w,
        "sleep_w": sleep_w,
        "duty_fraction": duty,
        "average_w": avg_w,
        "hours_at_active_w": battery_wh / active_w,
        "hours_at_average_w": battery_wh / avg_w,
        "days_at_average_w": battery_wh / avg_w / 24.0,
        "kwh_per_year": avg_w * 8760.0 / 1000.0,
    }


# ---------------------------------------------------------------------------
# Cloud-versus-edge decision worksheet
# ---------------------------------------------------------------------------

#: Criteria scored 0-2; higher means a stronger case for processing at the edge.
WORKSHEET_CRITERIA = {
    "L": "Latency: 2 hard real-time (<100 ms), 1 interactive (seconds), 0 tolerant (minutes+)",
    "B": "Bandwidth: 2 stream exceeds link, 1 constrained/metered link, 0 ample link",
    "P": "Privacy: 2 must stay on site, 1 sensitive/confidential, 0 non-sensitive",
    "R": "Autonomy: 2 offline/battery/solar, 1 intermittent/mobile, 0 reliable mains+network",
    "S": "Scale: 2 many endpoints, 1 a few, 0 one central service",
}

WORKSHOP_SCENARIOS = [
    {
        "id": "warehouse_robot",
        "title": "Warehouse safety camera, 20 mobile robots",
        "scores": {"L": 2, "B": 2, "P": 1, "R": 1, "S": 1},
        "model": "Detector-D",
        "deploy_dtype": "INT8",
    },
    {
        "id": "crop_camera",
        "title": "Solar crop-monitoring camera, 200 field nodes",
        "scores": {"L": 1, "B": 2, "P": 1, "R": 2, "S": 2},
        "model": "CIFAR10CNN",
        "deploy_dtype": "INT8",
    },
    {
        "id": "clinic_screening",
        "title": "Clinic image triage, 5 sites, sensitive images",
        "scores": {"L": 1, "B": 1, "P": 2, "R": 0, "S": 1},
        "model": None,
        "deploy_dtype": None,
    },
    {
        "id": "archive_analytics",
        "title": "Archived drone imagery analytics",
        "scores": {"L": 0, "B": 0, "P": 0, "R": 0, "S": 0},
        "model": None,
        "deploy_dtype": None,
    },
]


def worksheet_decision(total: int) -> str:
    """Map a 0-10 worksheet score to edge, hybrid, or cloud."""
    if total >= 7:
        return "edge"
    if total >= 4:
        return "hybrid"
    return "cloud"


def worksheet_report(working_mib: float) -> list[dict]:
    """Score each scenario and add an SG2002 fit check where relevant."""
    rows = []
    for scenario in WORKSHOP_SCENARIOS:
        scores = scenario["scores"]
        total = sum(scores.values())
        row = {
            "id": scenario["id"],
            "title": scenario["title"],
            "scores": dict(scores),
            "total": total,
            "decision": worksheet_decision(total),
            "model": scenario["model"],
            "deploy_dtype": scenario["deploy_dtype"],
        }
        if scenario["model"] is not None:
            stats = model_stats(scenario["model"])
            fit_int8 = memory_fit(stats, working_mib, "INT8")
            fit_fp32 = memory_fit(stats, working_mib, "FP32")
            row["fit"] = {
                "INT8": fit_int8,
                "FP32": fit_fp32,
            }
        rows.append(row)
    return rows


# ---------------------------------------------------------------------------
# Pipeline checklist helpers
# ---------------------------------------------------------------------------

PIPELINE_STAGES = [
    {
        "stage": 1,
        "name": "Train and freeze in PyTorch",
        "artifact": "model.pt + model card",
        "owner": "Week 6 (model) / Week 7 (plan)",
    },
    {
        "stage": 2,
        "name": "Export to ONNX and validate parity",
        "artifact": "model.onnx (opset 17, batch 1)",
        "owner": "Week 8",
    },
    {
        "stage": 3,
        "name": "Audit operators and plan fallback",
        "artifact": "op inventory + risk list",
        "owner": "Week 7 plan / Week 9 execution",
    },
    {
        "stage": 4,
        "name": "Prepare calibration images",
        "artifact": "image folder (~100-1,000 train images)",
        "owner": "Week 8 / Week 9",
    },
    {
        "stage": 5,
        "name": "Compile with TPU-MLIR (CV18xx path)",
        "artifact": ".cvimodel (INT8 symmetric)",
        "owner": "Week 9",
    },
    {
        "stage": 6,
        "name": "Run with cviruntime on the SG2002",
        "artifact": "edge application",
        "owner": "Week 10",
    },
    {
        "stage": 7,
        "name": "Benchmark and validate on target",
        "artifact": "metrics.json + report",
        "owner": "Week 10-12",
    },
]

#: Per-op audit labels. Statuses are planning guidance; verify against the
#: supported-operations list for the installed TPU-MLIR version.
OP_AUDIT = {
    "Conv": ("NPU-eligible", "standard convolution"),
    "Relu": ("NPU-eligible", "standard activation"),
    "MaxPool": ("NPU-eligible", "standard pooling"),
    "Flatten": ("NPU-eligible", "static shape; confirm layout handling"),
    "Gemm": ("NPU-eligible", "standard dense layer"),
    "Reshape": ("Needs static shape", "dynamic target shapes are risky"),
    "GridSample": ("Fallback risk", "verify support; replace or budget CPU fallback"),
    "NonMaxSuppression": ("Post-processing", "keep on CPU outside the NPU graph"),
}

NPU_ELIGIBLE_OPS = {"Conv", "Relu", "MaxPool", "Flatten", "Gemm"}

PIPELINE_PROFILES = {
    "A": {
        "title": "Profile A - TinyCNN-MNIST (clean graph)",
        "op_counts": {"Conv": 2, "Relu": 3, "MaxPool": 2, "Flatten": 1, "Gemm": 2},
        "source": "Week 8 reference ONNX graph: 10 nodes, 5 op types",
    },
    "B": {
        "title": "Profile B - Detector-320 (illustrative risky graph)",
        "op_counts": {
            "Conv": 4,
            "Relu": 4,
            "MaxPool": 2,
            "GridSample": 1,
            "NonMaxSuppression": 1,
        },
        "source": "Illustrative planning profile: 12 nodes, 5 op types",
    },
    "B_fixed": {
        "title": "Profile B after fixes (NMS moved to CPU post-processing, GridSample replaced)",
        "op_counts": {"Conv": 4, "Relu": 4, "MaxPool": 2},
        "source": "Illustrative remediation: 10 NPU nodes",
    },
}


def audit_ops(op_counts: dict) -> dict:
    """Count NPU-eligible nodes and list risky operators."""
    rows = []
    eligible = 0
    total = 0
    for op, count in op_counts.items():
        status, note = OP_AUDIT.get(op, ("Needs review", "check supported-ops list"))
        rows.append({"op": op, "count": count, "status": status, "note": note})
        total += count
        if op in NPU_ELIGIBLE_OPS:
            eligible += count
    return {
        "rows": rows,
        "total_nodes": total,
        "eligible_nodes": eligible,
        "eligible_pct": 100.0 * eligible / total if total else 0.0,
        "risky_ops": [r["op"] for r in rows if r["op"] not in NPU_ELIGIBLE_OPS],
    }


def calibration_plan(
    n_total: int = 300, classes: int = 10, seed: int = SEED, hw=(32, 32), channels: int = 3
) -> dict:
    """Plan and size a calibration set (design numbers, not collected data)."""
    per_class = n_total // classes
    counts = [n_total // classes + (1 if k < n_total % classes else 0) for k in range(classes)]
    h, w = hw
    return {
        "n_total": n_total,
        "classes": classes,
        "per_class": per_class,
        "class_counts": counts,
        "seed": seed,
        "split": "train",
        "within_recommended_100_1000": bool(100 <= n_total <= 1000),
        "raw_bytes": n_total * channels * h * w,
        "raw_mb": to_mb(n_total * channels * h * w),
        "preprocessed_bytes": n_total * channels * h * w * 4,
        "preprocessed_mb": to_mb(n_total * channels * h * w * 4),
        "preprocessed_mib": to_mib(n_total * channels * h * w * 4),
    }


def simulate_benchmark(
    seed: int = SEED,
    warmup_runs: int = 100,
    timed_runs: int = 1000,
    base_ms: float = 18.0,
    noise_sd: float = 0.7,
    spike_rate: float = 0.04,
    spike_min_ms: float = 8.0,
    spike_max_ms: float = 14.0,
    overhead_ms: float = 8.0,
    target_fps: float = 30.0,
) -> dict:
    """Deterministic synthetic timing experiment used to teach protocol.

    This is a simulator, not an SG2002 measurement. The warm-up runs start
    slow (35-22 ms); steady-state runs sit near ``base_ms`` with Gaussian
    noise and occasional background spikes. Median/p95/p99 are reported.
    """
    rng = np.random.default_rng(seed)
    warm = np.linspace(35.0, 22.0, warmup_runs) + rng.normal(0.0, 0.5, warmup_runs)
    timed = base_ms + rng.normal(0.0, noise_sd, timed_runs)
    spikes = rng.random(timed_runs) < spike_rate
    timed[spikes] += rng.uniform(spike_min_ms, spike_max_ms, int(spikes.sum()))
    timed = np.clip(timed, 15.5, None)

    period_ms = 1000.0 / target_fps
    inference_budget_ms = period_ms - overhead_ms
    stats = {
        "timed_runs": timed_runs,
        "warmup_runs": warmup_runs,
        "warmup_mean_ms": float(warm.mean()),
        "first_ten_mean_ms": float(np.concatenate([warm, timed])[:10].mean()),
        "first_ten_fps": float(1000.0 / np.concatenate([warm, timed])[:10].mean()),
        "spike_runs": int(spikes.sum()),
        "median_ms": float(np.median(timed)),
        "p95_ms": float(np.percentile(timed, 95)),
        "p99_ms": float(np.percentile(timed, 99)),
        "mean_ms": float(timed.mean()),
        "min_ms": float(timed.min()),
        "max_ms": float(timed.max()),
        "median_fps": float(1000.0 / np.median(timed)),
        "p95_fps": float(1000.0 / np.percentile(timed, 95)),
        "p99_fps": float(1000.0 / np.percentile(timed, 99)),
        "overhead_ms": overhead_ms,
        "target_fps": target_fps,
        "frame_period_ms": period_ms,
        "inference_budget_ms": inference_budget_ms,
        "e2e_median_ms": float(np.median(timed) + overhead_ms),
        "e2e_p95_ms": float(np.percentile(timed, 95) + overhead_ms),
        "e2e_p99_ms": float(np.percentile(timed, 99) + overhead_ms),
        "e2e_median_fps": float(1000.0 / (np.median(timed) + overhead_ms)),
        "e2e_p95_fps": float(1000.0 / (np.percentile(timed, 95) + overhead_ms)),
        "e2e_p99_fps": float(1000.0 / (np.percentile(timed, 99) + overhead_ms)),
        "deadline_misses": int((timed > inference_budget_ms).sum()),
        "deadline_miss_pct": float(100.0 * (timed > inference_budget_ms).mean()),
        "runs_above_p95": int((timed > np.percentile(timed, 95)).sum()),
    }
    return stats


#: Illustrative base profile for a 320x320 detector-class model on the NPU.
BASE_NPU_PROFILE = {
    "label": "Illustrative 320x320 detector-class NPU profile",
    "median_ms": 18.0,
    "p95_ms": 21.5,
}

#: Illustrative fallback costs for two CPU-bound operators.
FALLBACK_COST = {
    "cpu_op_ms": {"GridSample": 6.0, "NonMaxSuppression": 4.0},
    "boundary_transfers": 2,
    "transfer_ms_each": 1.5,
}


def fallback_report(overhead_ms: float = 8.0, target_fps: float = 30.0) -> dict:
    """Latency impact of two CPU-fallback ops versus a clean NPU graph."""
    added = sum(FALLBACK_COST["cpu_op_ms"].values())
    added += FALLBACK_COST["boundary_transfers"] * FALLBACK_COST["transfer_ms_each"]
    base_med = BASE_NPU_PROFILE["median_ms"]
    base_p95 = BASE_NPU_PROFILE["p95_ms"]
    out = {
        "base_median_ms": base_med,
        "base_p95_ms": base_p95,
        "fallback_added_ms": added,
        "overhead_ms": overhead_ms,
        "target_fps": target_fps,
        "frame_period_ms": 1000.0 / target_fps,
    }
    out["clean"] = {
        "inference_median_ms": base_med,
        "inference_p95_ms": base_p95,
        "e2e_median_ms": base_med + overhead_ms,
        "e2e_p95_ms": base_p95 + overhead_ms,
        "median_fps": 1000.0 / (base_med + overhead_ms),
        "p95_fps": 1000.0 / (base_p95 + overhead_ms),
    }
    out["fallback"] = {
        "inference_median_ms": base_med + added,
        "inference_p95_ms": base_p95 + added,
        "e2e_median_ms": base_med + added + overhead_ms,
        "e2e_p95_ms": base_p95 + added + overhead_ms,
        "median_fps": 1000.0 / (base_med + added + overhead_ms),
        "p95_fps": 1000.0 / (base_p95 + added + overhead_ms),
    }
    return out


def readiness_gates(profile_key: str, calibration: dict) -> dict:
    """Paper readiness audit for a pipeline profile (planning gates)."""
    profile = PIPELINE_PROFILES[profile_key]
    audit = audit_ops(profile["op_counts"])
    gates = [
        {
            "id": "input_contract",
            "label": "Fixed input contract: batch 1, NCHW, dtype, preprocessing documented",
            "status": "PASS",
        },
        {
            "id": "onnx_plan",
            "label": "ONNX export and parity plan defined (opset 17; Week 8 executes)",
            "status": "PASS",
        },
        {
            "id": "operator_coverage",
            "label": "All graph nodes NPU-eligible, or fallback explicitly budgeted",
            "status": "PASS" if audit["eligible_pct"] == 100.0 else "FAIL",
        },
        {
            "id": "calibration_plan",
            "label": "Calibration: 100-1,000 train images, stratified, seed recorded",
            "status": "PASS" if calibration["within_recommended_100_1000"] else "FAIL",
        },
        {
            "id": "benchmark_plan",
            "label": "Benchmark protocol: warm-up, 1,000 runs, median/p95/p99, memory, soak",
            "status": "PASS",
        },
    ]
    passed = sum(1 for g in gates if g["status"] == "PASS")
    return {
        "profile": profile_key,
        "title": profile["title"],
        "source": profile["source"],
        "audit": audit,
        "gates": gates,
        "passed": passed,
        "total_gates": len(gates),
        "verdict": "READY" if passed == len(gates) else "NOT READY",
    }


# ---------------------------------------------------------------------------
# Complete report builders
# ---------------------------------------------------------------------------


def build_budget_report() -> dict:
    """Assemble every number used by Demo 1."""
    budget = working_memory_mib()
    working = budget["working_mib"]
    models = {}
    for name in MODELS:
        stats = model_stats(name)
        models[name] = {
            "display": stats["display"],
            "params": stats["params"],
            "conv_macs": stats["conv_macs"],
            "linear_macs": stats["linear_macs"],
            "total_macs": stats["total_macs"],
            "total_flops": stats["total_flops"],
            "mflops": stats["mflops"],
            "gflops": stats["gflops"],
            "input_shape": stats["input_shape"],
            "weight_bytes": stats["weight_bytes"],
            "weight_mb": stats["weight_mb"],
            "weight_mib": stats["weight_mib"],
            "activation_bytes": stats["activation_bytes"],
            "activation_mib": stats["activation_mib"],
            "runtime_mib": stats["runtime_mib"],
            "peak_ms_at_1tops": stats["peak_ms_at_1tops"],
            "peak_us_at_1tops": stats["peak_us_at_1tops"],
            "largest_activation_note": stats["largest_activation_note"],
            "fit_int8": memory_fit(stats, working, "INT8"),
            "fit_fp32": memory_fit(stats, working, "FP32"),
            "source": stats["source"],
        }

    # Latency / frame budget examples
    overhead = 8.0
    frame_30 = frame_budget(30.0, overhead)
    frame_25 = frame_budget(25.0, overhead)
    frame_15 = frame_budget(15.0, overhead)
    latency_examples = []
    for label, latency in [
        ("compute floor, Detector-D at 320", 11.8),
        ("illustrative NPU profile (median)", 18.0),
        ("illustrative NPU profile (p95)", 21.5),
        ("inference budget at 30 FPS", frame_30["inference_budget_ms"]),
        ("example inference, median", 24.0),
        ("example inference, p95", 28.0),
        ("frame period at 30 FPS", 1000.0 / 30.0),
        ("Detector-D peak floor at 640", 47.2),
        ("example slow inference", 60.0),
    ]:
        latency_examples.append(
            {"label": label, "latency_ms": latency, "fps": fps_from_latency_ms(latency)}
        )

    # Resolution scaling for Detector-D
    res_640 = {
        "resolution": "640x640",
        "pixels": 640 * 640,
        "gflops": models["Detector-D"]["gflops"],
        "peak_ms": models["Detector-D"]["peak_ms_at_1tops"],
        "at_25pct_ms": models["Detector-D"]["peak_ms_at_1tops"] / 0.25,
        "at_50pct_ms": models["Detector-D"]["peak_ms_at_1tops"] / 0.50,
    }
    res_320 = {
        "resolution": "320x320",
        "pixels": 320 * 320,
        "gflops": models["Detector-D"]["gflops"] / 4.0,
        "peak_ms": models["Detector-D"]["peak_ms_at_1tops"] / 4.0,
        "at_25pct_ms": models["Detector-D"]["peak_ms_at_1tops"] / 4.0 / 0.25,
        "at_50pct_ms": models["Detector-D"]["peak_ms_at_1tops"] / 4.0 / 0.50,
    }

    # Bandwidth and cloud transfer
    raw = raw_frame_bytes()
    jpeg = raw / 10.0
    bw = {
        "raw_frame_bytes": raw,
        "raw_frame_mb": to_mb(raw),
        "raw_frame_mib": to_mib(raw),
        "raw_30fps_mbps": raw * 30 * 8 / 1e6,
        "raw_30fps_mbyte_per_s": raw * 30 / 1e6,
        "raw_8cam_gbps": raw * 30 * 8 * 8 / 1e9,
        "jpeg_frame_bytes": jpeg,
        "jpeg_frame_mb": to_mb(jpeg),
        "jpeg_30fps_mbps": jpeg * 30 * 8 / 1e6,
        "jpeg_30fps_mbyte_per_s": jpeg * 30 / 1e6,
        "jpeg_8cam_gbps": jpeg * 30 * 8 * 8 / 1e9,
        "daily_1cam_jpeg_gb": jpeg * 30 * 86400 / 1e9,
        "daily_8cam_jpeg_gb": jpeg * 30 * 86400 * 8 / 1e9,
        "daily_1cam_raw_gb": raw * 30 * 86400 / 1e9,
        "transfer": [],
    }
    for link in (10.0, 100.0, 1000.0):
        bw["transfer"].append(
            {
                "link_mbps": link,
                "jpeg": cloud_roundtrip_ms(jpeg, link, 40.0, 25.0),
                "raw": cloud_roundtrip_ms(raw, link, 40.0, 25.0),
            }
        )
    edge_local_ms = 25.0 + overhead
    bw["edge_local_ms"] = edge_local_ms
    ten_mbit = next(row for row in bw["transfer"] if row["link_mbps"] == 10.0)
    bw["edge_vs_cloud_10m_jpeg_speedup"] = ten_mbit["jpeg"]["total_ms"] / edge_local_ms
    bw["edge_vs_cloud_10m_raw_speedup"] = ten_mbit["raw"]["total_ms"] / edge_local_ms
    bw["model_upload_30mb_s"] = {
        str(link): 30.0 * 1e6 * 8 / (link * 1e6) for link in (10, 100, 1000)
    }

    energy = energy_budget()

    fixed_without_headroom = (
        budget["os_mib"] + budget["runtime_mib"] + budget["io_mib"]
    )
    available_without_headroom = budget["total_mib"] - fixed_without_headroom
    full_memory_check = {
        "total_mib": budget["total_mib"],
        "os_runtime_io_mib": fixed_without_headroom,
        "available_before_headroom_mib": available_without_headroom,
        "detector_fp32_free_mib": available_without_headroom
        - models["Detector-D"]["runtime_mib"]["FP32"],
        "detector_int8_free_mib": available_without_headroom
        - models["Detector-D"]["runtime_mib"]["INT8"],
    }

    return {
        "seed": SEED,
        "conventions": {
            "mb": "10^6 bytes",
            "mib": "2^20 = 1,048,576 bytes",
            "mac_to_flops": "1 MAC = 2 FLOPs",
            "tops": "1 TOPS = 10^12 FLOPs/s; peak floor = FLOPs / peak",
        },
        "sg2002": SG2002,
        "memory_budget": budget,
        "models": models,
        "max_utilization": {
            name: {
                "peak_ms": models[name]["peak_ms_at_1tops"],
                "at_10pct_ms": models[name]["peak_ms_at_1tops"] / 0.10,
                "at_25pct_ms": models[name]["peak_ms_at_1tops"] / 0.25,
                "at_50pct_ms": models[name]["peak_ms_at_1tops"] / 0.50,
            }
            for name in MODELS
        },
        "frame_budgets": {"30fps": frame_30, "25fps": frame_25, "15fps": frame_15},
        "latency_examples": latency_examples,
        "resolution_scaling": {"640": res_640, "320": res_320},
        "bandwidth": bw,
        "energy": energy,
        "full_memory_check": full_memory_check,
        "worksheet": worksheet_report(working),
    }


def build_pipeline_report() -> dict:
    """Assemble every number used by Demo 2."""
    calib_32 = calibration_plan(300, 10, SEED, (32, 32), 3)
    calib_640 = calibration_plan(300, 10, SEED, (640, 640), 3)
    profiles = {}
    for key in PIPELINE_PROFILES:
        profiles[key] = readiness_gates(key, calib_32)
    sim = simulate_benchmark()
    fallback = fallback_report()
    return {
        "seed": SEED,
        "stages": PIPELINE_STAGES,
        "op_audit_labels": {k: {"status": v[0], "note": v[1]} for k, v in OP_AUDIT.items()},
        "profiles": profiles,
        "calibration": {"32x32": calib_32, "640x640": calib_640},
        "benchmark_sim": sim,
        "fallback": fallback,
        "soak": {
            "minutes": 30,
            "fps": 30,
            "frames": 30 * 60 * 30,
        },
        "benchmark_duration_s": {
            "runs_per_model": sim["warmup_runs"] + sim["timed_runs"],
            "one_model_at_18ms": (sim["warmup_runs"] + sim["timed_runs"]) * 18.0 / 1000.0,
            "three_models_at_18ms": 3 * (sim["warmup_runs"] + sim["timed_runs"]) * 18.0 / 1000.0,
        },
        "runs_above_p95": {
            "n_1000": int(round(0.05 * 1000)),
            "n_200": int(round(0.05 * 200)),
        },
    }


def write_json(path: str | Path, payload: dict) -> Path:
    """Write deterministic, human-readable JSON (UTF-8, 2-space indent)."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return path


def fmt_mib(value: float) -> str:
    """Three-decimal MiB string used in tables."""
    return f"{value:.3f}"


def fmt_mb(value: float) -> str:
    """Three-decimal decimal-MB string used in tables."""
    return f"{value:.3f}"
