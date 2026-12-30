# Capstone Project Brief — Edge Vision Application on the LicheeRV Nano

**Course:** From Scratch to Edge AI (12 weeks)
**Value:** 50% of the course grade (50-point rubric)
**Work mode:** Individual, or teams of up to three with instructor approval
**Timeline:** Proposal end of Week 10 → Week 11 checkpoint → artifact + report before Week 12 Session 1 → demo in Week 12 Session 2

---

## 1. Goal

Design, build, and benchmark a small edge vision application that runs on the
LicheeRV Nano:

```text
camera frame -> preprocessing -> INT8 .cvimodel on the SG2002 NPU
  -> postprocessing -> meaningful output (class label, detection overlay, alert,
     or actuation signal)
```

The application must be more than a model file. It must connect the camera to a
useful output, run a compiled `.cvimodel` through `cviruntime`, report honest
measurements with their conditions, and be documented so that another person can
reproduce the work.

## 2. Constraints

### Hardware and toolchain

- **Board:** LicheeRV Nano with SG2002 — 1 TOPS INT8 NPU with BF16 support, 256 MiB
  DDR3 SiP memory shared with Linux (vendor label "256 MB"), pin-selectable 1 GHz
  RISC-V C906 or Arm Cortex-A53 big core, 700 MHz C906 coprocessor.
- **Revision warning:** beta PCB revision **70405** is documented by Sipeed as
  limited to **0.5 TOPS**. Record your board revision, core selection, runtime
  version, and model hash in the benchmark log.
- **Deployment chain:** PyTorch (or an existing trained model) → FP32 ONNX (opset
  17, batch 1) → TPU-MLIR on the CV18xx path (`--processor cv181x`) → INT8
  `.cvimodel` → `cviruntime` on the board.
- **Preprocessing contract:** training, host simulator, and board preprocessing must
  produce the same tensor. Verify numerically (`max |diff| ≤ 1e-5`) with a failing
  negative control. Calibration images come from the training split and match
  deployment conditions.
- **Benchmark conditions:** batch 1, one fixed input, warm-up ≥ 20 runs, timed
  ≥ 200 runs (or a justified sample), stated device/runtime/thread settings.
- **Model choice:** free — the Week 8 TinyCNN/MNIST reference, a Week 6 CIFAR-10
  model, or a Week 11 YOLO/custom model. Consistency and evidence are graded, not
  the absolute accuracy.

### Data, licensing, privacy, ethics

- Use data you are permitted to use; record source, license, and restrictions in the
  dataset card.
- Images of people require consent for this use. Do not include faces, names, IDs, or
  personal data unless consented and necessary; blur or exclude.
- Keep the test split held out: never train, calibrate, or tune thresholds on it.
- State intended use, out-of-scope uses, and who could be harmed by an error in the
  model card.
- Cite external code and datasets with licenses.
- **Nothing is published or deployed outside the course without explicit approval**
  from the instructor or Course Director.

### Evidence rules

Every number is labelled by its evidence level:

- `BOARD-VERIFIED` — measured on the LicheeRV Nano with `cviruntime` (and camera
  where applicable); on-device latency, accuracy, memory, thermal.
- `SIMULATOR` — compiled with TPU-MLIR and evaluated in the TPU simulator on the
  host; compiler path and accuracy proxy, not on-board behaviour.
- `HOST-SIMULATED` — laptop pipeline with ONNX Runtime on an ONNX model; pipeline
  wiring, parity, protocol, not NPU or `.cvimodel` evidence.

Never write a host-simulated or simulator number as "on the board". A host-only
benchmark cannot earn the top levels of the artifact criterion. If board access
failed for a documented reason, submit labelled host/simulator evidence plus a
validation plan.

## 3. Deliverables

| Component | Points | Contents |
|---|---:|---|
| **1. Proposal and checkpoints** | 10 | 1-page proposal (scope canvas, dataset plan, model/calibration plan, milestone plan, risk register); checkpoint log (Week 10 proposal, Week 11 checkpoint, final) |
| **2. Working artifact + on-device benchmark** | 20 | Source code, `model.onnx`, `.cvimodel`, calibration images + record, board runner/host simulator, raw benchmark log CSV/JSON, benchmark summary, benchmark report |
| **3. Technical report** | 10 | 1,500–2,500-word report following `report-template.md`, plus model card, dataset card, calibration record, conversion log, Tools used |
| **4. Demo and presentation** | 10 | 5-minute demo + 3-minute Q&A, fallback ladder ready, peer-review form, reflection |

The complete package structure and submission checklist are in
`modules/week-12-capstone-showcase/assignment/assignment.md`. Templates for each
document are in this folder.

## 4. Individual and team policy

- Individual work is the default. Teams of up to three require instructor approval at
  proposal time; the proposal states roles (data, model/compile, application/board,
  documentation/demo).
- A team submits one package and one demo with an **individual contribution
  statement** and a shared evidence log.
- Every member must be able to explain any part of the submission and rerun the
  benchmark live; inability to explain voids credit for that component.
- Graded work is individual unless a team is approved. Discussion of concepts and
  troubleshooting is allowed; copying code, measurements, or prose is not.

## 5. Timeline and evaluation

| Milestone | Due | Evaluated by |
|---|---|---|
| Proposal and dataset plan | End of Week 10 | Criterion 1 (proposal) |
| Week 11 checkpoint | Week 11 Session 2 | Criterion 1 (checkpoints) |
| Working artifact + on-device benchmark | Before Week 12 Session 1 | Criterion 2 |
| Technical report | Before Week 12 Session 1 | Criterion 3 |
| Demo and presentation | Week 12 Session 2 | Criterion 4 |

The 50-point rubric is in `rubric.md` (identical to the module assignment rubric).
It has four criteria with four performance levels each: Exemplary, Proficient,
Developing, Beginning. The capstone is 50% of the course grade, split 20% / 40% /
20% / 20% across the four components.

## 6. Quick references

- `hardware-bom.md` — what to buy and the board-revision warning.
- `milestones.md` — milestone checklists and exit criteria.
- `rubric.md` — the 50-point rubric.
- `report-template.md`, `model-card-template.md`, `dataset-card-template.md`,
  `calibration-record-template.md`, `conversion-log-template.md`,
  `benchmark-log-template.csv` — documentation templates.
- `demo-day-guide.md`, `peer-review-form.md` — showcase run of show and peer review.
- `starter-code/` — runnable host simulator and board-runner skeleton.
- `../modules/week-12-capstone-showcase/` — lessons, demos, exercises, quiz, and the
  full assignment brief.
