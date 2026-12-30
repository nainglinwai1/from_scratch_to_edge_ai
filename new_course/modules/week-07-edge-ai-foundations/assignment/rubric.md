# Week 7 Assignment Rubric — Edge Deployment Feasibility Brief

**Course:** From Scratch to Edge AI (12 weeks)
**Week:** 7 of 12
**Total:** 20 points
**Applies to:** `assignment/assignment.md`

This rubric matches the assessment summary in the Week 7 instructor guide (§8): completeness, consistency, and reproducibility (4); model memory, compute, and latency/FPS budget (5); cloud-vs-edge decision and optimization levers (4); deployment pipeline, calibration, benchmark, and fallback (4); hardware risks, kit needs, and communication (3).

## How to use this rubric

- Grade each criterion independently from the submitted `feasibility/` folder. Open the files; do not grade from `brief.md` alone.
- Choose the performance level that best matches the observable evidence, then award the points shown. When evidence sits between two levels, use the lower level unless it clearly meets the higher one.
- There is no single correct number. Judge the method, internal consistency, explicit assumptions, and interpretation, not whether the student matched a reference value.
- Record one or two feedback notes per criterion.

## At a glance

| Criterion | Max | Exemplary | Proficient | Developing | Beginning |
|---|---:|---:|---:|---:|---:|
| 1. Completeness, consistency, reproducibility | 4 | 4 | 3 | 2 | 0–1 |
| 2. Model memory, compute, latency/FPS budget | 5 | 5 | 4 | 2–3 | 0–1 |
| 3. Cloud-vs-edge decision and optimization levers | 4 | 4 | 3 | 2 | 0–1 |
| 4. Pipeline, calibration, benchmark, fallback | 4 | 4 | 3 | 2 | 0–1 |
| 5. Hardware risks, kit needs, communication | 3 | 3 | 2 | 1 | 0 |
| **Total** | **20** |  |  |  |  |

---

## 1. Completeness, consistency, reproducibility — 4 points

| Level | Points | Descriptor |
|---|---:|---|
| **Exemplary** | 4 | All five files are present (`budget.py` or `.ipynb`, `budget.json`, `pipeline.md`, `brief.md`, `assumptions.md`). `budget.json` is valid JSON, complete, and has no `null` placeholders; every value matches the code output and the numbers in `brief.md` and `pipeline.md`. The code runs top to bottom from the documented command and reproduces the numbers. `brief.md` is 400–600 words excluding headings/tables/code and includes a clear "Tools used" disclosure. One scenario and one model are used consistently. `assumptions.md` separates given facts, derived values, and illustrative assumptions. |
| **Proficient** | 3 | All core files are present and internally consistent, but one minor gap remains: for example, `brief.md` is slightly outside 400–600 words (±10%), the "Tools used" disclosure is present but vague, one assumption is unstated, or the rerun instructions require a small clarification. Reproduction is still possible and the numbers are traceable. |
| **Developing** | 2 | One or more required files is missing or poorly documented; `budget.json` is incomplete or contains placeholders; numbers in the code, JSON, and brief disagree; or the scenario/model changes between files. Reproduction requires guessing key steps or assumptions. |
| **Beginning** | 0–1 | The submission is seriously incomplete or disorganized: missing `brief.md` or `budget.json`, numbers cannot be traced to code, or the files contradict each other. |

**Observable checks:** list `feasibility/`; parse `budget.json`; run the documented code command; diff the printed values against the JSON and brief; count words in `brief.md`; check the "Tools used" section; read `assumptions.md`.

---

## 2. Model memory, compute, latency/FPS budget — 5 points

| Level | Points | Descriptor |
|---|---:|---|
| **Exemplary** | 5 | Weight memory is correct for FP32, FP16, and INT8 in bytes, decimal MB, and binary MiB, with units labelled. MACs and FLOPs are correct (or the supplied aggregate is used correctly), the 1 TOPS peak floor is computed with unit conversion (ms or µs), and at least one utilization scenario (50% or 25%) is derived. Latency is handled correctly: frame/decision period, overhead subtraction, inference budget, end-to-end median and p95 FPS, and a clear verdict on whether each meets the target. Runtime memory correctly adds `weights + 2 × largest_activation_elements × bytes_per_value` for INT8 and FP32, compares with the 120 MiB working budget, and states fit/overflow in MiB. Every non-given assumption is explicit and labelled. At least one worked line of arithmetic is shown. |
| **Proficient** | 4 | All main calculations are present and correct, with one minor slip: for example, one MB/MiB conversion rounds incorrectly, the peak floor is given in only one unit, the utilization scenario is missing, or one fit verdict lacks the overflow figure. The error does not change the overall conclusion. |
| **Developing** | 2–3 | Several calculation types are missing or wrong: for example, weight memory omits a precision or uses the wrong bytes per value; FLOPs forget the factor of 2; latency omits the overhead or only reports the median; runtime memory omits activations or ignores the working budget. Numbers are inconsistent between files, or assumptions are not stated. |
| **Beginning** | 0–1 | The budget is missing or unusable: no weight/FLOPs/latency arithmetic, or numbers are fabricated or contradict the model spec. "Fits" is asserted without arithmetic. |

**Observable checks:** recompute weight bytes (`params × 4/2/1`), MB (`/10^6`), and MiB (`/2^20`); recompute `2 × MACs` and `FLOPs / 10^12 × 1000`; check frame period and overhead; check runtime memory and fit; verify units. Accept equivalent rounding within ±0.001 MiB / ±0.01 FPS / ±0.5 ms.

---

## 3. Cloud-vs-edge decision and optimization levers — 4 points

| Level | Points | Descriptor |
|---|---:|---|
| **Exemplary** | 4 | The recommendation (edge, hybrid, or cloud) is explicit and supported by at least three criteria with numbers: latency (with transfer + RTT + cloud inference vs 33 ms local), bandwidth (raw/JPEG rates and link capacity), privacy, power/autonomy, or scale. If the decision is edge but the baseline model does not fit, the student says so and treats optimization as enabling. At least two optimization levers are compared by mechanism, benefit for this scenario, main risk, and hardware requirement, and an application order is justified. Static PTQ is identified as the NPU path; dynamic quantization is correctly described as not the NPU path; QAT is named as the accuracy fallback. An accuracy check on a held-out set is specified. |
| **Proficient** | 3 | The decision is clear and supported by numbers, and two levers are described, but one element is weak: for example, only two criteria are used, the transfer arithmetic is only partly shown, one lever lacks a risk or hardware requirement, or the order is asserted without reasoning. Static PTQ is still identified as the NPU path. |
| **Developing** | 2 | The decision is asserted with weak or generic support; only one lever is described meaningfully; or a key misconception appears (for example, "zero latency", "dynamic quantization is the NPU path", or "unstructured pruning speeds up dense NPUs"). |
| **Beginning** | 0–1 | No defensible decision or optimization plan; numbers are absent or contradicted; the analysis is generic and ignores the scenario. |

**Observable checks:** read the decision paragraph; verify the transfer arithmetic; check the lever table/section; look for the phrase "ultra-low latency" rather than "zero latency"; confirm static PTQ/calibration is named; check the accuracy evaluation plan.

---

## 4. Deployment pipeline, calibration, benchmark, fallback — 4 points

| Level | Points | Descriptor |
|---|---:|---|
| **Exemplary** | 4 | `pipeline.md` lists the seven stages in the correct dependency order (train/freeze → export ONNX → operator audit → calibration → TPU-MLIR compile → `cviruntime` → benchmark), with the artifact passed at each stage. The SG2002 path is correct: ONNX + calibration image folder → TPU-MLIR CV18xx (`--processor cv181x`, symmetric INT8) → `.cvimodel` → `cviruntime` (`CVI_NN_*`). The calibration plan uses 100–1,000 training-split images, stratified, preprocessing matched to inference, with seed/indices. The benchmark plan specifies one fixed input, batch 1, warm-up, repeated timed runs, median and p95 (ideally p99/miss count), end-to-end stages, memory, and a sustained thermal soak. The operator audit names the model's operator types (or expected standard types) and identifies at least one fallback risk (NMS kept on CPU; GridSample replaced or budgeted), explaining the latency cost of fallback. |
| **Proficient** | 3 | The pipeline order, TPU-MLIR path, calibration, and benchmark are present and mostly correct, but one detail is missing or imprecise: for example, the artifact hand-off is implied rather than listed, calibration count/split lacks one property, p95 or soak is missing, or the operator risk is named without the fallback cost. The plan is still usable. |
| **Developing** | 2 | The pipeline has an ordering error (for example, calibration before export, or benchmark before runtime), or confuses `.cvimodel` with `.pt`/`.onnx`; calibration or benchmark planning is generic or missing; operator compatibility is not addressed. |
| **Beginning** | 0–1 | No usable pipeline plan; wrong artifact chain (for example, running a PyTorch `.pt` directly on the NPU); no calibration or benchmark plan; no operator/fallback discussion. |

**Observable checks:** read `pipeline.md`; verify stage order and artifact names; check `--processor cv181x`, `.cvimodel`, and `cviruntime`; verify calibration count/split/preprocessing; check benchmark warm-up/repeats/median/p95/soak; check the operator risk and fallback discussion.

---

## 5. Hardware risks, kit needs, communication — 3 points

| Level | Points | Descriptor |
|---|---:|---|
| **Exemplary** | 3 | At least three specific hardware/engineering risks are identified with a mitigation each: for example, 256 MiB shared memory and activation peaks; thermal throttling and fanless soak; operator fallback; beta PCB revision 70405 limited to 0.5 TOPS; power/battery or solar duty cycle; camera interface/4-lane MIPI CSI; connectivity variant (W vs E); storage/TF card. The kit list is complete for the scenario: board variant (B/E/W/WE), 4-lane MIPI CSI camera module, USB-C power/data, TF card, network path (Wi-Fi 6/BLE or 100M Ethernet), and any display/actuator. The brief is clear, concise, honest about assumptions, and free of major factual errors about the SG2002. |
| **Proficient** | 2 | Risks and kit are present but one element is thin or generic: for example, only two specific risks, a mitigation missing for one risk, or the kit omits one item (such as storage or network). Hardware facts are accurate. |
| **Developing** | 1 | Risks are generic ("it might be slow") or factually wrong (for example, "256 GB memory", "10 TOPS", "both Arm and RISC-V big cores run at once without selecting"); the kit is incomplete or mismatched to the scenario. |
| **Beginning** | 0 | No risk or kit discussion, or the brief is missing/incoherent. |

**Observable checks:** read the risks and kit sections; check board variant, camera, power, storage, and network; verify SG2002 facts against the Week 7 reference sheet; check for mitigations, not just a list.

---

## Instructor grading notes

- **Grade the artifacts.** Open `feasibility/` and every file. Run `budget.py` (or execute the notebook) if feasible. If the code reproduces the JSON and brief numbers, Criterion 1's reproducibility element is met.
- **Both provided scenarios and the own-project option are acceptable.** Do not favor Option 1 over Option 2 or vice versa. The arithmetic differs, but the rubric criteria are the same. For Option 3, verify the model card and constraints are internally sufficient to check the arithmetic.
- **No single correct numbers.** Latency assumptions, link rates, and calibration counts may legitimately vary if stated. Grade method, units, internal consistency, and interpretation. Do not require a specific latency value or a specific optimization choice; do require the NPU path to use static PTQ (or QAT) rather than dynamic quantization.
- **Reference anchors for the provided scenarios (use to check, not as targets):**
  - Detector-D: FP32 weights 120.000 MB / 114.441 MiB; INT8 30.000 MB / 28.610 MiB; 47.2 GFLOPs → 47.2 ms peak; 320×320 → 11.8 GFLOPs / 11.8 ms peak / 47.2 ms at 25% / 23.6 ms at 50%; INT8 runtime 34.860 MiB (fits 120); FP32 runtime 139.441 MiB (over by 19.441 MiB).
  - CIFAR10CNN: FP32 2.666 MB / 2.543 MiB; INT8 0.667 MB / 0.636 MiB; 59,446,272 FLOPs → 59.45 µs peak; INT8 runtime 0.698 MiB; FP32 2.793 MiB.
  - Detector-D at 640×640, 10 Mbit/s, JPEG 10:1: raw 1,228,800 B, JPEG 122,880 B; transfer 983.040 ms / 98.304 ms; round trip 1,048.040 ms / 163.304 ms; 31.76× / 4.95× the 33 ms edge path.
  - Frame budget at 30 FPS with 8 ms overhead: 33.333 ms period, 25.333 ms inference budget.
  - Calibration 300 images: 30 per class for 10 classes; 32×32 float32 set = 3.686 MB = 3.516 MiB; 640×640 float32 set = 1.475 GB = 1,406.250 MiB.
- **Common student errors.** Confusing MB and MiB; forgetting the factor of 2 for FLOPs or activations; omitting overhead from FPS; calling 30M INT8 weights "120 MB"; saying "zero latency"; claiming both Arm and RISC-V big cores run simultaneously; treating 256 MiB as 256 GB; recommending dynamic quantization for the NPU; expecting unstructured pruning to speed up dense NPU kernels; calibrating on the test split; running `.pt` directly on the NPU; putting NMS inside the NPU graph without budgeting fallback.
- **Word count.** 400–600 words excluding headings, tables, and code. A ±10% deviation is acceptable when all sections are complete; larger deviations should be reflected in Criteria 1 and 5.
- **Tools used.** If missing, cap Criterion 1 at Proficient (3) and note it; if obviously borrowed prose or numbers mismatch the code, treat as an academic integrity concern.
- **Partial credit.** Award the level matching the majority of observable evidence. When between levels, use the lower unless evidence clearly meets the higher. Record one or two notes per criterion.
- **Connection to Week 8.** A strong brief should be directly usable as the Week 8 planning input: a chosen model, a real memory/compute budget, a calibration plan, and a pipeline/fallback list. If the brief identifies an operator or memory risk that Week 8 should address, mention it in the feedback and encourage the student to carry it into the Optimization Readiness Package.
