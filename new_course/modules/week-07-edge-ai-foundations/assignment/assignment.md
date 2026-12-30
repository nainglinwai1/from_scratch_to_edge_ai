# Week 7 Assignment — Edge Deployment Feasibility Brief

**Course:** From Scratch to Edge AI (12 weeks)
**Week:** 7 of 12
**Points:** 20
**Work mode:** Individual
**Estimated time:** 2–3 hours
**Due:** Before Week 8, Session 1
**Submission:** One zip containing the `feasibility/` folder

---

## 1. Purpose

The purpose of this assignment is to decide whether an edge-AI application is feasible on the **LicheeRV Nano** (SG2002: 1 TOPS INT8 NPU, 256 MiB memory — vendor label "256 MB") and to defend that decision with budgets, trade-offs, pipeline stages, and hardware risks. You will choose one application/model, compute its memory, compute, latency, and throughput budgets, compare cloud and edge processing, recommend optimization levers, map the deployment pipeline, and list the hardware risks and kit you need for the final project.

This is a planning document, not a deployment. It prepares the inputs that Week 8 (ONNX export and INT8 quantization), Week 9 (TPU-MLIR compilation), and Week 10 (on-device inference) will execute. A clear, honest feasibility brief saves weeks of debugging later.

> **There is no single correct answer.** Accuracy and latency depend on your assumptions and model. You are graded on correct arithmetic, explicit assumptions, internal consistency, and sound engineering judgement. Do not copy numbers from the Week 7 demos without showing how they apply to your chosen scenario.

## 2. Choose one scenario

Use **one** scenario and one model throughout the brief. Options 1 and 2 are provided; Option 3 lets you use your own Week 5/6 model or an application you care about.

| # | Scenario | Model / workload | Key constraints |
|---|---|---|---|
| **1** | **Warehouse safety camera** on 20 mobile robots | **Detector-D**: 30,000,000 parameters, 640×640 RGB input, 23.6 GMACs (47.2 GFLOPs), largest feature map 3,276,800 elements | 30 FPS target; 8.0 ms capture/pre/post overhead; 10 Mbit/s site uplink; JPEG 10:1; 40 ms RTT; 25 ms cloud inference; 33 ms local edge path; battery-powered robots; 20 nodes |
| **2** | **Solar crop-monitoring camera** on 200 field nodes | **CIFAR10CNN**: 666,538 parameters, 32×32 RGB input, 29,723,136 MACs, largest feature map 32,768 elements | One image every 10 minutes; decision within 2.0 s; 640×640 RGB capture resized to 32×32; 8.0 ms overhead; low-power link 0.1 Mbit/s effective; JPEG 10:1; 100 ms RTT; 25 ms cloud inference; solar/battery; 200 nodes; illustrative energy: 10,000 mAh at 3.7 V, 3.0 W active 1 min per 10 min, 0.05 W sleep |
| **3** | **Your own edge vision application** | Your model from Weeks 5–6, or a small CNN you define; state parameters, input shape, MACs, and largest activation map | State your own latency target, link, overhead, RTT, cloud inference, deployment scale, and power/connectivity constraints; get instructor approval if the model is unusual |

**Hardware reference (all scenarios):** SG2002 / LicheeRV Nano — 1 TOPS INT8 NPU supporting BF16; 256 MiB DDR3 SiP; working budget **120 MiB** for weights + activations after planning reserves (64 MiB OS, 24 MiB runtime/driver, 16 MiB camera/I/O, 32 MiB headroom); 4-lane MIPI CSI camera; Buildroot Linux or Debian; Wi-Fi 6/BLE on W variants, 100M Ethernet on E variants; beta PCB revision 70405 limited to 0.5 TOPS.

For the cloud path use an edge local latency of **33 ms** (25 ms inference + 8 ms overhead) unless your scenario states otherwise.

## 3. Learning objectives assessed

| LO | How this assignment assesses it |
|---|---|
| **LO1** | Compare cloud and edge processing for your scenario using latency, bandwidth, privacy, and power; use "ultra-low latency", not "zero latency". |
| **LO2** | Identify the embedded constraints (RAM, storage, power, thermal) that shape your design and match the workload to CPU/GPU/NPU. |
| **LO3** | Use the SG2002 / LicheeRV Nano architecture correctly (cores, NPU, memory, camera, connectivity, OS, beta revision limit) and check kit needs. |
| **LO4** | Compute parameter memory (FP32/FP16/INT8, bytes/MB/MiB) and MACs/FLOPs for your model. |
| **LO5** | Compute latency, FPS, frame/decision budgets, and explain median vs p95. |
| **LO6** | Build a memory and compute budget against the 120 MiB working budget, including activations and reserves; judge fit. |
| **LO7** | Recommend optimization levers (quantization, pruning, distillation, resolution reduction) with benefits, risks, and ordering. |
| **LO8** | Map the deployment pipeline (PyTorch → ONNX → TPU-MLIR CV18xx → `.cvimodel` → `cviruntime`), plan calibration and benchmarking, and identify operator-fallback risk. |

## 4. What you will submit

Create one folder `feasibility/` with these files:

```text
feasibility/
├── budget.py  or  budget.ipynb   # computes every number from your assumptions
├── budget.json                   # machine-readable results (schema below)
├── pipeline.md                   # ordered pipeline, calibration plan, benchmark plan, operator risks
├── brief.md                      # 400–600 word feasibility report + "Tools used" disclosure
└── assumptions.md                # scenario choice, sources of specs/assumptions, model card
```

Required content:

| File | Required content |
|---|---|
| `budget.py` or `budget.ipynb` | Reproducible code (Python + NumPy) that computes all numbers from explicit inputs. If a notebook, run it top to bottom and leave outputs. No hard-coded absolute paths. |
| `budget.json` | Valid JSON with the fields in Section 6, filled with your numbers (no `null` placeholders). |
| `pipeline.md` | Seven-stage pipeline table in execution order; the artifact passed between stages; TPU-MLIR commands/artifacts at a planning level (ONNX + calibration → `.cvimodel`; `cviruntime` on the SG2002); calibration-set design; benchmark protocol (warm-up, repeats, median/p95, soak); operator-compatibility audit with fallback risk. |
| `brief.md` | 400–600 words (excluding headings, tables, code) covering: scenario and constraints; model budget verdict; cloud-vs-edge decision; optimization levers and why; pipeline summary; hardware risks and kit; and the required "Tools used" disclosure. |
| `assumptions.md` | Scenario/model choice; model card (params, input, ops, source); every non-given assumption with a number and justification (link, overhead, latency target, energy, calibration count); which numbers are given by the course, which you derived, and which are illustrative. |

## 5. Rules, units, and formulas

- **Units:** decimal MB = `10^6` B; binary MiB = `2^20` B; state which unit you mean. 1 byte = 8 bits. Link rates are decimal Mbit/s (`10^6` bits/s).
- **Precision:** FP32 = 4 bytes, FP16 = 2, INT8 = 1 per parameter or activation.
- **Weights:** `weight_bytes = parameters × bytes_per_parameter`.
- **Convolution:** `MACs = H × W × Cout × Cin × Kh × Kw` (dense, output size H×W); dense layer `MACs = fan_in × fan_out`; `FLOPs = 2 × MACs`; bias additions omitted from MACs but bias parameters count.
- **Peak compute:** `peak_ms = FLOPs / 10^12 × 1000`; at utilization `u`, `time_ms = peak_ms / u`. Course convention: 1 TOPS = `10^12` FLOPs/s.
- **Latency/throughput:** `FPS = 1000 / latency_ms`; `frame_period_ms = 1000 / target_FPS`; `inference_budget_ms = frame_period_ms − overhead_ms`.
- **Runtime memory (planning estimate):** `weights_bytes + 2 × largest_activation_elements × bytes_per_value`, converted to MiB. Compare with the **120 MiB** working budget.
- **Transfer:** `transfer_ms = nbytes × 8 / (link_mbps × 10^6) × 1000`; `cloud_ms = transfer_ms + RTT_ms + cloud_inference_ms`; raw RGB frame = `w × h × 3`; JPEG 10:1 = raw / 10.
- **Decision worksheet (optional but recommended):** score L (latency), B (bandwidth), P (privacy), R (autonomy), S (scale) each 0–2; total ≥ 7 edge, 4–6 hybrid, ≤ 3 cloud.
- **Energy (illustrative if used):** `Wh = mAh / 1000 × V`; average power = duty × active power + (1 − duty) × sleep power.

## 6. Step-by-step task list

| Step | Task | Time |
|---|---|---:|
| 1 | Choose the scenario and write the model/constraint card in `assumptions.md` | 10 min |
| 2 | Compute weight memory and FLOPs/MACs; write `budget.py`/`.ipynb` | 25 min |
| 3 | Compute latency/FPS/frame budgets and cloud transfer arithmetic | 25 min |
| 4 | Build the memory budget (weights + activations + reserves); decide fit | 20 min |
| 5 | Decide cloud vs edge; choose and order optimization levers | 20 min |
| 6 | Write `pipeline.md` (stages, calibration, benchmark, operator risk) | 25 min |
| 7 | Write `budget.json` and `brief.md` (including Tools used) | 30 min |
| 8 | Run the self-check and package the zip | 10 min |

### Step 1 — Scenario and assumptions

Pick Option 1, 2, or 3. Copy the given constraints into `assumptions.md`; add any missing ones (e.g., calibration count, target latency, link reliability). State clearly what is **given**, what you **assumed**, and what is **illustrative**. If you choose Option 3, include the model card and all constraints.

### Step 2 — Model memory and arithmetic

Implement functions (or use your own code) for:
- `weight_bytes(params, dtype)` and a table of FP32/FP16/INT8 sizes in bytes, MB, MiB;
- `conv_macs`/`linear_macs` and `model_totals` if your model is defined layer by layer; for supplied aggregate models (Detector-D), state the given MACs and derive FLOPs;
- `peak_ms(flops, utilization)` at 100%, 50%, and 25% utilization.

Show at least one worked line of arithmetic in `brief.md` or `assumptions.md` (formula → substitution → result with units).

### Step 3 — Latency, FPS, and cloud transfer

Compute:
- target frame/decision period and inference budget after overhead;
- a latency/FPS example (use the given measured profile or define one and label it illustrative): compute end-to-end median and p95 FPS;
- for the cloud path: raw and JPEG frame sizes, transfer times, round trip with RTT and cloud inference, and the ratio versus the 33 ms edge path;
- for Option 2, also compute daily data volume per node and for the fleet if all images were uploaded.

State whether the target is met at the median and at p95. If you use a measured latency, say where it came from; if it is an assumption, say so.

### Step 4 — Memory budget and fit

Use the 120 MiB working budget. Compute for INT8 and FP32:
- weights in MiB;
- activation estimate (`2 × largest_activation_elements × bytes_per_value`) in MiB;
- total runtime memory in MiB;
- verdict: fits, or over by how many MiB.

Also state the full-board check if a model is over budget ignoring headroom. Explain in one or two sentences why weights alone are not the whole memory story.

### Step 5 — Cloud vs edge and optimization levers

Write a clear recommendation: **edge**, **hybrid**, or **cloud**; justify with at least three of latency, bandwidth, privacy, power/autonomy, and scale. If your worksheet score says edge but the model does not fit, say so explicitly and treat optimization as the enabling step.

Choose at least **two** optimization levers from: quantization (dynamic, static PTQ, QAT), pruning (structured/unstructured), knowledge distillation, input-resolution reduction. For each: what it changes, expected benefit for your scenario, main risk, and hardware requirement. Give an order in which you would apply them and explain why (for example, why static PTQ is the NPU path rather than dynamic quantization). State the accuracy check you would run after each change.

### Step 6 — Pipeline, calibration, and benchmark plan

Write `pipeline.md` with:
- a seven-stage table in execution order (train/freeze → export ONNX → operator audit → calibration → TPU-MLIR compile → `cviruntime` → benchmark), with the artifact produced at each stage;
- the SG2002 toolchain path: ONNX + calibration image folder (about 100–1,000 training images) → TPU-MLIR CV18xx (`--processor cv181x`, symmetric INT8) → `.cvimodel` → `cviruntime` (`CVI_NN_*` API);
- operator audit: list your model's operator types (if your model is supplied without a graph, state the expected standard operator types and one risky operator you would watch, such as NMS or GridSample); explain what CPU fallback would cost in latency and why you would keep NMS on the CPU;
- calibration plan: count, split (training only), stratification, preprocessing parity, seed/indices;
- benchmark plan: one fixed input, batch 1, warm-up ≥ 20 (preferably 100), timed runs ≥ 200 (preferably 1,000), median and p95 (and p99/miss count if possible), end-to-end stages, memory, and a sustained thermal soak (for example 30 minutes at the target frame rate).

### Step 7 — `budget.json` schema

Use this structure; values are numbers, not strings or nulls. Add fields if useful, but keep these keys.

```json
{
  "scenario": "warehouse_safety_camera",
  "model": {
    "name": "Detector-D",
    "params": 30000000,
    "input_shape": [1, 3, 640, 640],
    "macs": 23600000000,
    "flops": 47200000000,
    "largest_activation_elements": 3276800
  },
  "weights": {
    "FP32": {"bytes": 0, "MB": 0.0, "MiB": 0.0},
    "FP16": {"bytes": 0, "MB": 0.0, "MiB": 0.0},
    "INT8": {"bytes": 0, "MB": 0.0, "MiB": 0.0}
  },
  "compute": {
    "peak_ms_100pct": 0.0,
    "time_ms_50pct": 0.0,
    "time_ms_25pct": 0.0
  },
  "latency": {
    "target_fps": 30.0,
    "frame_period_ms": 0.0,
    "overhead_ms": 8.0,
    "inference_budget_ms": 0.0,
    "example_median_ms": 0.0,
    "example_p95_ms": 0.0,
    "e2e_median_ms": 0.0,
    "e2e_p95_ms": 0.0,
    "fps_median": 0.0,
    "fps_p95": 0.0
  },
  "memory": {
    "working_budget_mib": 120.0,
    "INT8": {"weights_mib": 0.0, "activations_mib": 0.0, "total_mib": 0.0, "fits": true},
    "FP32": {"weights_mib": 0.0, "activations_mib": 0.0, "total_mib": 0.0, "fits": false}
  },
  "cloud": {
    "raw_frame_bytes": 0,
    "jpeg_frame_bytes": 0,
    "link_mbps": 10.0,
    "raw_transfer_ms": 0.0,
    "jpeg_transfer_ms": 0.0,
    "raw_roundtrip_ms": 0.0,
    "jpeg_roundtrip_ms": 0.0,
    "edge_local_ms": 33.0,
    "jpeg_speedup_vs_edge": 0.0
  },
  "worksheet": {"L": 0, "B": 0, "P": 0, "R": 0, "S": 0, "total": 0, "decision": "edge"},
  "calibration": {"count": 0, "split": "train", "seed": 42},
  "assumptions": ["max 6 short strings"]
}
```

### Step 8 — `brief.md` (400–600 words) and self-check

Write 400–600 words (excluding headings, tables, code) with these sections:

1. **Scenario and constraints** (what you are building and the hard limits).
2. **Model budget verdict** (memory, compute, latency; what fits and what does not).
3. **Cloud vs edge** (decision and evidence).
4. **Optimization plan** (at least two levers, order, risks, accuracy check).
5. **Pipeline summary** (the stages in one paragraph; point to `pipeline.md`).
6. **Hardware risks and kit needs** (at least three specific risks; the kit list).
7. **Tools used (required disclosure).** In one to three sentences, disclose any AI assistants, code-generation tools, or external resources you used and how you used them (for example: "Used an AI assistant to explain the TPU-MLIR CV18xx calibration flow; all calculations, code, and prose are mine."). Using tools as tutors is allowed, but submitted code, numbers, and prose must be your own.

## 7. Evaluation summary

Your brief is worth 20 points. The full descriptors are in `assignment/rubric.md`.

| Criterion | Points | What the grader checks |
|---|---:|---|
| Completeness, consistency, reproducibility | 4 | All five files present; `budget.json` valid and complete; code reruns and reproduces the numbers; brief 400–600 words; units consistent; "Tools used" present. |
| Model memory, compute, latency/FPS budget | 5 | Correct weight bytes (FP32/FP16/INT8; MB/MiB), MACs/FLOPs, peak floor, latency/FPS, frame budget; assumptions explicit; arithmetic traceable. |
| Cloud-vs-edge decision and optimization levers | 4 | Decision supported by ≥ 3 criteria and numbers; at least two levers compared by mechanism, benefit, risk, hardware; sensible order; static PTQ recognized as the NPU path. |
| Deployment pipeline, calibration, benchmark, fallback | 4 | Seven stages in correct order; artifacts; TPU-MLIR CV18xx → `.cvimodel` → `cviruntime`; calibration 100–1,000 train-only representative; benchmark protocol median/p95 and soak; operator fallback risk. |
| Hardware risks, kit needs, communication | 3 | ≥ 3 specific risks (memory, thermal, fallback, beta 0.5 TOPS, power/connectivity, camera); kit includes board variant, camera, power, storage, network; clear, concise, honest writing. |
| **Total** | **20** |  |

## 8. Academic integrity and the "Tools used" disclosure

- This is an **individual** assignment. You may discuss concepts and troubleshoot with classmates, and you may consult official documentation (Sipeed, Sophgo, TPU-MLIR, PyTorch, ONNX).
- Write your own code, produce your own numbers from your chosen assumptions, and write your own brief. Do not copy another student's files, numbers, or prose.
- Cite any external code or data you reuse. The Week 7 demo/support code may be reused and adapted; say so in `assumptions.md` and `brief.md`.
- Do not fabricate measurements or label assumptions as measured data. If you use the provided illustrative latency (18.0 ms median / 21.5 ms p95), label it as illustrative. If you measure something on your own laptop, say so and do not imply it predicts the SG2002.
- Include the **"Tools used" disclosure** in `brief.md`. Course policy: `docs/assessment-plan.md` §5. Assistants may be used as tutors; submitted code, numbers, and prose must be your own, and you must be able to explain every part.
- Suspected violations are handled under the course academic integrity policy.

## 9. Submission instructions

1. Run the self-check in Section 10.
2. Create one zip containing the `feasibility/` folder. Suggested name: `week07_<lastname>_<firstname>_feasibility.zip` (follow your course platform's naming convention if it differs).
3. Include all five files. Do not include datasets, virtual environments, or notebook checkpoints.
4. Verify the zip opens, `budget.json` parses, and the code runs top to bottom from documented commands.
5. Submit before **Week 8, Session 1**. Late submissions follow the course policy.

If your platform limits file size, remove caches and unrelated files; do not remove required deliverables.

## 10. Self-check before submitting

Tick every box. If you cannot tick a box, fix it before you submit.

- [ ] `feasibility/` contains `budget.py` or `budget.ipynb`, `budget.json`, `pipeline.md`, `brief.md`, and `assumptions.md`.
- [ ] I used one scenario and one model consistently across every file.
- [ ] `budget.json` parses, has no `null` values, and matches the numbers printed by `budget.py`/`budget.ipynb`.
- [ ] Weight memory is shown for FP32, FP16, and INT8 in bytes, MB, and MiB; MB and MiB are labelled and not mixed.
- [ ] MACs/FLOPs and the peak compute floor at 1 TOPS are shown with units; if utilization is discussed, the arithmetic is shown.
- [ ] Latency/FPS: the 30 FPS frame period (or my scenario's decision period) is computed; overhead is subtracted; median and p95 are both evaluated; end-to-end FPS is shown.
- [ ] Runtime memory includes weights + activations + the 120 MiB working budget; INT8 and FP32 fit verdicts are stated; if a model is over, the overflow is quantified.
- [ ] Cloud vs edge: raw and JPEG frame sizes, transfer times, round trip (RTT + cloud inference), and comparison with the 33 ms edge path are shown; the decision names at least three criteria.
- [ ] At least two optimization levers are compared by mechanism, benefit, risk, and hardware; the order is justified; static PTQ is named for the NPU path.
- [ ] `pipeline.md` lists the seven stages in order, the artifact passed, the TPU-MLIR CV18xx path (`--processor cv181x`), `.cvimodel`, `cviruntime`, calibration plan (100–1,000 training images), benchmark plan (median/p95, warm-up, soak), and operator fallback risk.
- [ ] At least three hardware risks are specific (not generic), and the kit list includes board variant, camera, power, storage, and network.
- [ ] `brief.md` is 400–600 words excluding headings/tables/code, and contains the "Tools used" disclosure.
- [ ] `assumptions.md` separates given facts from my assumptions and labels illustrative numbers.
- [ ] The code runs top to bottom without errors from documented commands; no absolute paths; no copied work.

**End of assignment.**
