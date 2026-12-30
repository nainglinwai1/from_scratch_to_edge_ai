# Course Capstone Package — Final Project & Showcase

**Course:** From Scratch to Edge AI (12 weeks)
**Value:** 50% of the course grade (50 points)
**Week 12 module:** `../modules/week-12-capstone-showcase/`
**Status:** Reviewed with Week 12 — approved with minor revisions (2026-12-30; see
`../review/week-12-quality-review.md`); all findings and residuals are closed. Published in
the course repository and on the course portal: https://nainglinwai1.github.io/from_scratch_to_edge_ai/

This package is the self-contained student and instructor kit for the capstone. It
is consistent with the Week 12 module and the course assessment plan
(`../docs/assessment-plan.md`): proposal and checkpoints 10 points (20% of the
capstone), working artifact + on-device benchmark 20 points (40%), technical report
10 points (20%), and demo and presentation 10 points (20%).

## Goal in one sentence

Build, benchmark, document, and demo a small camera-to-output edge vision
application that runs an INT8 `.cvimodel` on the LicheeRV Nano's SG2002 NPU (1 TOPS
INT8, 256 MiB shared — vendor label "256 MB") and reports honest, evidence-labelled
results.

## Files

| File | What it is | When to use it |
|---|---|---|
| `project-brief.md` | Goal, hardware/toolchain constraints, data/licence/privacy/ethics rules, deliverables, individual/team policy, timeline, evaluation criteria | Start here |
| `hardware-bom.md` | Kit list with the board-revision warning (beta 70405 0.5 TOPS), camera SKU note, cost ranges "check current reseller", safety notes, Sipeed citations | Before ordering or kit check (Week 9–10) |
| `milestones.md` | Week 10 proposal, Week 11 checkpoint, Week 12 final, Week 12 demo — checklists, deliverables, exit criteria | Planning and checkpoints |
| `rubric.md` | Self-contained 50-point rubric: four criteria, four levels each, observable checks, grading notes | Share with students before the proposal |
| `report-template.md` | Structured technical report template (abstract → problem → data → model → compile → deployment → benchmark → limitations → lessons → Tools used → references) | Technical report |
| `model-card-template.md` | Model card following Mitchell et al. (2019) plus input/output contract, hashes, metrics with evidence levels, ethics | Documentation package |
| `dataset-card-template.md` | Dataset card following Gebru et al. (2021) plus consent, privacy, licence, splits, calibration subset | Documentation package |
| `calibration-record-template.md` | Reproducibility record for the TPU-MLIR calibration set (count, split, seed, preprocessing, command, outputs) | During calibration |
| `conversion-log-template.md` | Record for ONNX → MLIR → calibration → `.cvimodel`, tensor info, simulator check, failures | During compilation |
| `benchmark-log-template.csv` | CSV header plus clearly labelled `EXAMPLE-ONLY` rows for per-run latency/end-to-end/memory/temp logging | Benchmarking |
| `demo-day-guide.md` | Run of show, roles, 5+3 format, evidence rules, fallback ladder, pre-flight checklist, peer review, judging, consent | Session 2 preparation |
| `peer-review-form.md` | Structured peer-review form with evidence check and level ratings | Session 2 |
| `starter-code/README.md` | Explains which starter runs where | Before coding |
| `starter-code/host-simulator/` | Runnable laptop starter (`host_sim.py`) using ONNX Runtime + OpenCV, plus TinyCNN ONNX and a synthetic frame; clearly labelled host simulation | Pipeline rehearsal |
| `starter-code/board/` | `cviruntime_runner.c` skeleton using the documented `CVI_NN_*` API, plus `README.md` with board/SDK requirements and caveats; **not compiled or run here** | Board deployment |

## Mapping to Week 12 deliverables and assessment

| Week 12 deliverable | Module location | Capstone package files | Assessment |
|---|---|---|---|
| Session 1 lesson (integration & evidence) | `modules/week-12-capstone-showcase/lessons/session-1.md` | `project-brief.md`, `milestones.md` | LO1–LO4, LO6 |
| Session 2 lesson (showcase) | `modules/week-12-capstone-showcase/lessons/session-2.md` | `demo-day-guide.md`, `peer-review-form.md` | LO5, LO7, LO8 |
| Demo 1 — host-simulated pipeline | `modules/.../demos/week12_demo_1_integration_checklist_and_simulator.ipynb` | Related to `starter-code/host-simulator/host_sim.py` | Supports Criterion 2 |
| Demo 2 — benchmark report generator | `modules/.../demos/week12_demo_2_benchmark_report_generator.ipynb` | Related to `benchmark-log-template.csv`, `report-template.md` | Supports Criterion 2–3 |
| Exercise 1 — scoping/risk | `modules/.../exercises/exercise_1_capstone_scoping_risk_register.ipynb` | Related to `project-brief.md`, `milestones.md` | Formative for Criterion 1 |
| Exercise 2 — benchmark analysis | `modules/.../exercises/exercise_2_benchmark_log_analysis.ipynb` | Related to `benchmark-log-template.csv` | Formative for Criterion 2 |
| Exercise 3 — demo readiness/peer review | `modules/.../exercises/exercise_3_demo_readiness_peer_review.ipynb` | Related to `demo-day-guide.md`, `peer-review-form.md` | Formative for Criterion 4 |
| Quiz (30 pts) | `modules/.../quiz/` | — | Comprehensive readiness |
| Assignment — Capstone Final Submission | `modules/.../assignment/assignment.md` | `project-brief.md`, `milestones.md`, `report-template.md`, all templates | 50-point rubric |
| Assignment rubric | `modules/.../assignment/rubric.md` | `rubric.md` (same criteria and levels) | 10 + 20 + 10 + 10 |
| Case study (illustrative) | `modules/.../examples/real-world-case-study.md` | — | Context for pilot limitations/ethics |
| References | `modules/.../references.md` | `project-brief.md` / `hardware-bom.md` cite the same sources | Traceability |
| Instructor guide | `modules/.../instructor-guide.md` | `demo-day-guide.md` | Delivery |

## Assessment plan alignment

| Capstone part | Points | Weight of capstone | Due | Rubric criterion |
|---|---:|---:|---|---|
| Proposal & dataset plan | 10 | 20% | End of Week 10 | 1. Proposal and checkpoints |
| Working artifact + on-device benchmark | 20 | 40% | Week 12 Session 1 | 2. Working artifact + on-device benchmark |
| Technical report | 10 | 20% | Week 12 Session 1 | 3. Technical report |
| Demo & presentation | 10 | 20% | Week 12 Session 2 | 4. Demo and presentation |
| **Total** | **50** | **100%** | | |

The capstone is 50% of the course grade. Each criterion uses four levels
(Exemplary, Proficient, Developing, Beginning) with observable checks. A
host-simulated-only benchmark is capped at Developing for Criterion 2; board-verified
evidence is required for the top levels.

## Quick start

1. Read `project-brief.md` and the rubric; check the hardware BOM and board revision.
2. Fill `proposal/proposal.md` by end of Week 10 using the milestones checklist.
3. Run the host simulator to rehearse the pipeline:
   ```bash
   cd starter-code/host-simulator
   python -m pip install -r requirements.txt
   python host_sim.py
   ```
   It prints a host-simulation banner and writes `runs/host_sim_log.csv` tagged
   `HOST-SIMULATED`. It is not a board measurement.
4. Compile and run on the board using the board SDK; fill
   `calibration-record.md`, `conversion-log.md`, and the benchmark CSV.
5. Write the report from `report-template.md`, attach the completed cards/records,
   and prepare the demo with `demo-day-guide.md` and `peer-review-form.md`.
6. Run the self-check in the Week 12 assignment before submitting.

## Evidence labels (short version)

- `BOARD-VERIFIED` — measured on the LicheeRV Nano with `cviruntime`.
- `SIMULATOR (not board)` — TPU-MLIR / TPU simulator result (e.g. Week 9: 97.75% vs
  97.80% on 2,000 images, −0.05 pp; INT8 `.cvimodel` 111,984 B).
- `HOST-SIMULATED` — laptop ONNX Runtime or synthetic log (e.g. Demo 1 10/10 checks,
  parity 2.384 × 10⁻⁷; Demo 2 mean 19.489 ms synthetic).

No number may be reported at a higher level than the evidence that produced it.

## Status

Reviewed and approved with minor revisions together with Week 12 (2026-12-30; see
`../review/week-12-quality-review.md`); all findings and residuals are closed. Published in
the course repository and on the course portal: https://nainglinwai1.github.io/from_scratch_to_edge_ai/
