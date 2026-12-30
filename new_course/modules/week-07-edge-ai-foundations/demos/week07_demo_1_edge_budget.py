#!/usr/bin/env python3
"""Week 7 Demo 1 - Edge budget calculator (pure Python/NumPy + optional plot).

Computes and writes the canonical Week 7 numbers:
  * parameter memory in FP32 / FP16 / INT8 (bytes, MB, MiB);
  * convolution MACs and FLOPs for TinyCNN, CIFAR10CNN, and Detector-D;
  * latency/FPS and frame budgets;
  * a 256 MiB SG2002 memory budget with activation estimates;
  * bandwidth, transfer, and energy arithmetic;
  * a cloud-versus-edge decision worksheet with SG2002 fit checks.

Run from the module root or from demos/:
    python demos/week07_demo_1_edge_budget.py
Outputs:
    demos/artifacts/edge_budget_results.json
    demos/artifacts/memory_budget_chart.png (if Matplotlib is available)
"""

from __future__ import annotations

from pathlib import Path

import week07_support as w7


def _print_summary(report: dict) -> None:
    budget = report["memory_budget"]
    print("Week 7 edge budget - canonical numbers")
    print("=" * 72)
    print(
        f"SG2002 memory: {budget['total_mib']} MiB total - "
        f"{budget['os_mib']} OS - {budget['runtime_mib']} runtime - "
        f"{budget['io_mib']} I/O - {budget['headroom_mib']} headroom "
        f"= {budget['working_mib']} MiB working budget"
    )
    print("\nModels")
    print(
        f"{'Model':<24}{'Params':>12}{'MFLOPs':>10}"
        f"{'FP32 MiB':>10}{'INT8 MiB':>10}{'Run INT8':>10}{'Run FP32':>10}"
    )
    for name, m in report["models"].items():
        print(
            f"{name:<24}{m['params']:>12,}{m['mflops']:>10.3f}"
            f"{m['weight_mib']['FP32']:>10.3f}{m['weight_mib']['INT8']:>10.3f}"
            f"{m['runtime_mib']['INT8']:>10.3f}{m['runtime_mib']['FP32']:>10.3f}"
        )
    print("\nMemory fit against 120 MiB working budget")
    for name, m in report["models"].items():
        i8 = m["fit_int8"]
        f32 = m["fit_fp32"]
        print(
            f"  {name:<12} INT8 {i8['total_mib']:>7.3f} MiB "
            f"{'FITS' if i8['fits'] else 'OVER'}   |  FP32 "
            f"{f32['total_mib']:>8.3f} MiB "
            f"{'FITS' if f32['fits'] else 'OVER by %.3f' % f32['overflow_mib']}"
        )
    print("\nFrame budgets (8 ms capture/pre/post overhead)")
    for key in ("30fps", "25fps", "15fps"):
        fb = report["frame_budgets"][key]
        print(
            f"  {fb['fps']:.0f} FPS: period {fb['period_ms']:.3f} ms -> "
            f"inference budget {fb['inference_budget_ms']:.3f} ms"
        )
    bw = report["bandwidth"]
    print("\nBandwidth (1080p RGB, 30 FPS, JPEG 10:1)")
    print(
        f"  raw frame {bw['raw_frame_bytes']:,} B ({bw['raw_frame_mb']:.3f} MB, "
        f"{bw['raw_frame_mib']:.3f} MiB); raw 30 FPS = "
        f"{bw['raw_30fps_mbps']:.3f} Mbit/s; 8 cams = {bw['raw_8cam_gbps']:.3f} Gbit/s"
    )
    print(
        f"  JPEG frame {bw['jpeg_frame_bytes']:,.0f} B; 30 FPS = "
        f"{bw['jpeg_30fps_mbps']:.3f} Mbit/s; 8 cams = "
        f"{bw['jpeg_8cam_gbps']:.3f} Gbit/s"
    )
    for row in bw["transfer"]:
        print(
            f"  {row['link_mbps']:>6.0f} Mbit/s  JPEG round trip "
            f"{row['jpeg']['total_ms']:>8.3f} ms  |  raw {row['raw']['total_ms']:>9.3f} ms"
        )
    e = report["energy"]
    print("\nEnergy (illustrative: 10,000 mAh 3.7 V, 3 W active 10% duty, 0.05 W sleep)")
    print(
        f"  battery {e['battery_wh']:.1f} Wh; active-only "
        f"{e['hours_at_active_w']:.2f} h; duty-cycle average "
        f"{e['average_w']:.3f} W -> {e['hours_at_average_w']:.1f} h "
        f"({e['days_at_average_w']:.2f} days)"
    )
    print("\nCloud-vs-edge worksheet")
    for row in report["worksheet"]:
        fit = ""
        if "fit" in row:
            f32 = row["fit"]["FP32"]
            i8 = row["fit"]["INT8"]
            fit = (
                f" | {row['model']}: FP32 "
                f"{'fits' if f32['fits'] else 'over'}, INT8 "
                f"{'fits' if i8['fits'] else 'over'}"
            )
        print(
            f"  {row['title']}: {row['total']}/10 -> {row['decision'].upper()}{fit}"
        )


def _make_chart(report: dict, path: Path) -> bool:
    """Create the two-panel memory-budget chart if Matplotlib is installed."""
    try:
        import warnings

        warnings.filterwarnings("ignore", message="Unable to import Axes3D.*")
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except Exception:  # pragma: no cover - optional dependency
        return False

    b = report["memory_budget"]
    fig, (ax1, ax2) = plt.subplots(
        1, 2, figsize=(11.5, 4.2), gridspec_kw={"width_ratios": [1.0, 1.35]}
    )
    fig.patch.set_facecolor("white")

    # Left: 256 MiB board memory budget as labelled bars.
    labels = [
        f"Working budget for weights + activations",
        f"Safety headroom",
        f"Camera + I/O buffers",
        f"Runtime + driver + app",
        f"OS + services",
    ]
    widths = [b["working_mib"], b["headroom_mib"], b["io_mib"], b["runtime_mib"], b["os_mib"]]
    colors = ["#2563eb", "#cbd5e1", "#94a3b8", "#64748b", "#334155"]
    bars = ax1.barh(labels, widths, color=colors, height=0.62)
    for bar, width in zip(bars, widths):
        ax1.text(
            width + 3,
            bar.get_y() + bar.get_height() / 2,
            f"{width} MiB",
            va="center",
            fontsize=8.5,
            color="#0f172a",
        )
    ax1.set_xlim(0, b["total_mib"] + 36)
    ax1.set_xlabel("MiB (total board memory = 256 MiB)")
    ax1.set_title("Reserves and working budget", fontsize=11, loc="left")
    ax1.tick_params(axis="y", labelsize=8.5)
    ax1.spines[["top", "right"]].set_visible(False)

    # Right: estimated runtime memory vs working budget (log scale).
    order = [
        ("TinyCNN INT8", report["models"]["TinyCNN"]["runtime_mib"]["INT8"], True),
        ("CIFAR10CNN INT8", report["models"]["CIFAR10CNN"]["runtime_mib"]["INT8"], True),
        ("Detector-D INT8", report["models"]["Detector-D"]["runtime_mib"]["INT8"], True),
        ("Detector-D FP32", report["models"]["Detector-D"]["runtime_mib"]["FP32"], False),
    ]
    names = [o[0] for o in order][::-1]
    values = [o[1] for o in order][::-1]
    fits = [o[2] for o in order][::-1]
    bar_colors = ["#d97706" if not ok else "#0d9488" for ok in fits]
    bars = ax2.barh(names, values, color=bar_colors, height=0.55)
    ax2.set_xscale("log")
    ax2.set_xlim(0.05, 1200)
    ax2.axvline(b["working_mib"], color="#2563eb", linestyle="--", linewidth=1.6)
    ax2.text(
        b["working_mib"] * 1.08,
        3.35,
        f"{b['working_mib']} MiB\nworking budget",
        color="#2563eb",
        fontsize=8,
        va="top",
    )
    for bar, value in zip(bars, values):
        text = f"{value:.3f} MiB" if value < 1 else f"{value:.2f} MiB"
        if value > 0.5:
            ax2.text(
                value / 1.12,
                bar.get_y() + bar.get_height() / 2,
                text,
                va="center",
                ha="right",
                fontsize=8,
                color="white",
                fontweight="bold",
            )
        else:
            ax2.text(
                value * 1.12,
                bar.get_y() + bar.get_height() / 2,
                text,
                va="center",
                fontsize=8,
            )
    ax2.set_xlabel("Estimated runtime memory: weights + activations (MiB, log scale)")
    ax2.set_title("Fit check against the working budget", fontsize=11, loc="left")
    ax2.spines[["top", "right"]].set_visible(False)
    ax2.tick_params(axis="y", labelsize=8.5)

    fig.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=160, facecolor="white")
    plt.close(fig)
    return True


def main() -> None:
    artifacts = Path(__file__).resolve().parent / "artifacts"
    report = w7.build_budget_report()
    json_path = w7.write_json(artifacts / "edge_budget_results.json", report)
    chart_path = artifacts / "memory_budget_chart.png"
    made_chart = _make_chart(report, chart_path)
    _print_summary(report)
    print("\nArtifacts")
    print(f"  {json_path.name}: written ({json_path.stat().st_size:,} bytes)")
    if made_chart:
        print(f"  {chart_path.name}: written ({chart_path.stat().st_size:,} bytes)")
    else:
        print("  chart skipped (Matplotlib not installed)")


if __name__ == "__main__":
    main()
