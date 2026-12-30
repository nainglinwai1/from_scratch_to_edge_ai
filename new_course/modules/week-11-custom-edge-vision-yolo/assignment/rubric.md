# Week 11 Assignment Rubric — Custom Edge Vision Mini-Project Package

**Course:** From Scratch to Edge AI (12 weeks)
**Week:** 11 of 12
**Total:** 20 points
**Applies to:** `assignment/assignment.md`

This rubric matches `instructor-guide.md` §8: problem framing & dataset card (4),
Label Studio workflow & dataset integrity (4), training/validation & error analysis
(4), ONNX export/audit & deployment/trade-off plan (4), and report, reproducibility &
integrity (4).

## How to use this rubric

- Grade the artifacts in the submitted `project/` folder as well as `report.md`. Open
  the files; do not grade from the report alone.
- Choose the performance level that best matches the observable evidence; when
  between levels, use the lower unless the evidence clearly meets the higher one.
- Point ranges are shown per level; the maximum is 20.
- There is no single correct accuracy, latency, or `.cvimodel` size. Reward correct
  method, internal consistency, honest labelling of what ran, and grounded
  interpretation.
- Board execution is optional. A strong plan that never claims board results can earn
  full marks; claiming unrun board results is an integrity issue.

## At a glance

| Criterion | Max | Exemplary | Proficient | Developing | Beginning |
|---|---:|---:|---:|---:|---:|
| 1. Problem framing & dataset card | 4 | 4 | 3 | 2 | 0–1 |
| 2. Label Studio workflow & dataset integrity | 4 | 4 | 3 | 2 | 0–1 |
| 3. Training, validation & error analysis | 4 | 4 | 3 | 2 | 0–1 |
| 4. ONNX export/audit & deployment plan | 4 | 4 | 3 | 2 | 0–1 |
| 5. Report, reproducibility & integrity | 4 | 4 | 3 | 2 | 0–1 |
| **Total** | **20** |  |  |  |  |

---

## 1. Problem framing & dataset card — 4 points

| Level | Points | Descriptor |
|---|---:|---|
| **Exemplary** | 4 | `task_definition.md` states the problem, argues for detection with concrete reasons (location/count/class), and defines exactly two classes with operational label rules (what counts, what is excluded, typical sizes). Numeric edge constraints are stated (input resolution, target latency/FPS, 256 MiB shared memory, board revision caveat if relevant) and connected to a measurable success criterion (per-class recall/precision or mAP target). `dataset_card.md` records source and licence, image count, per-class objects, split sizes, balance, image size, split method/seed/unit, and at least two concrete limitations (synthetic domain, lighting, imbalance, small split). |
| **Proficient** | 3 | Both files are complete and coherent, but one element is thin: label rules somewhat subjective, success criteria qualitative only, one limitation generic, or edge constraints mentioned without numbers. |
| **Developing** | 2 | Files exist but classes are vague ("bad parts"), or detection vs classification is asserted without reasoning, or the dataset card lacks counts/splits/balance. Constraints or limitations are missing or generic. |
| **Beginning** | 0–1 | Task definition or dataset card is missing or unusable; no class rules, or edge constraints are absent; dataset claims cannot be traced to the submitted files. |

**Observable checks:** read both files; confirm two classes appear in the dataset
with matching names; check that numbers in the card match `dataset/` counts.

---

## 2. Label Studio workflow & dataset integrity — 4 points

| Level | Points | Descriptor |
|---|---:|---|
| **Exemplary** | 4 | `annotation/` contains an Image + RectangleLabels config XML with at least two labels, install/launch steps consistent with official docs (with source links), an export JSON (real or clearly labelled synthetic), and a reproducible converter implementing percentage → pixel → normalized YOLO `xywh` with an explicit class mapping. The workflow states honestly whether Label Studio was run; any synthetic sample is labelled as such everywhere. `dataset/` has train/val/test `images/` + `labels/`, `data.yaml` whose `names` matches the converter, and a `validation_report.json` covering per-split/per-class counts, 5-field lines, class/range checks, image-box bounds, image/label pairing, duplicates (hash), and split leakage; all pass. `split_indices.json` records seed and IDs. Splits are image/unit-level. |
| **Proficient** | 3 | Workflow and dataset are usable and validated, but one gap: e.g., one validation check missing, class mapping documented only in code, converter not rerunnable without a small fix, or the "synthetic sample" note is only in the report rather than next to the export. No integrity issue. |
| **Developing** | 2 | Converter or dataset exists but has a substantive flaw: box-level splitting, no duplicate/leakage check, mismatched class mapping between `data.yaml` and labels, boxes out of range, missing test split, or Label Studio steps omitted. The work can be repaired with guidance. |
| **Beginning** | 0–1 | No usable converted dataset or converter; `data.yaml`/labels missing or inconsistent; claims Label Studio was run without evidence or mislabels a synthetic sample as real UI output. |

**Observable checks:** open the config and JSON; rerun or trace the converter;
open `data.yaml` and a few label files; validate counts and ranges independently;
check hashes/stems across splits; look for input images used in more than one split.

---

## 3. Training, validation & error analysis — 4 points

| Level | Points | Descriptor |
|---|---:|---|
| **Exemplary** | 4 | `training/` contains an executed script/notebook (or traceable code) with base model, epochs, imgsz, batch, seed, device, and timing recorded. `metrics.json` reports val **and** test overall P/R/mAP@0.5/mAP@0.5:0.95 and per-class metrics, plus an operating point (`conf`, `iou`) with TP/FP/FN, P/R/F1, and a 3×3 confusion matrix (`class 0`, `class 1`, `background`). Test was not used for tuning; validation drove model/threshold selection. Error analysis names the harder class and distinguishes misses, duplicates, and localization (using mAP@0.5 vs mAP@0.5:0.95 and/or per-class results). Plots/CSV exist and match `metrics.json`. |
| **Proficient** | 3 | Metrics and confusion matrix are present and consistent, but one gap: test missing or only val, per-class table thin, error analysis generic ("scratch is harder") without evidence, or operating-point thresholds not stated. |
| **Developing** | 2 | Training ran, but metrics are incomplete or inconsistent (e.g., only mAP50, no per-class, confusion matrix at an unstated threshold, numbers contradict the CSV), or error analysis is absent. Threshold/model choices appear to use test. |
| **Beginning** | 0–1 | No traceable training run, or metrics are fabricated/inconsistent, or `metrics.json` missing essential fields; training claims cannot be reproduced from submitted code. |

**Observable checks:** open `results.csv` and check epoch count/config; verify
per-class values and confusion-matrix totals against `metrics.json`; inspect the
training code for `split="test"` usage; compare `val_predictions.png` with reported
behaviour.

---

## 4. ONNX export/audit & deployment/trade-off plan — 4 points

| Level | Points | Descriptor |
|---|---:|---|
| **Exemplary** | 4 | `onnx/` documents a static batch-1 export with opset 17 and `simplify=True` (or an equivalent valid export); `onnx_audit.json` records bytes, opset, node/op counts, input/output names and shapes consistent with the lane count (`[1, 4+nc, N]`), and FLOPs estimate. `equivalence.json` reports PyTorch vs ONNX max abs diff (boxes and scores or decoded agreement) and it is small/explained. `deployment/tpu_mlir_plan.md` gives exact CV181x commands (`model_transform.py` with input shape/mean/scale/pixel format/keep_aspect_ratio, `run_calibration.py`, `model_deploy.py --quantize INT8 --processor cv181x --calibration_table ... --tolerance 0.85,0.45 --model ...cvimodel`), a calibration design (deployment-domain training frames, 100–1,000, never test, preprocessing matched), and a correct account of YOLO postprocess on CV181x (including the `--add_postprocess yolov11` limitation and raw-head + CPU decode workaround, or another documented valid approach). `tradeoff_analysis.json` quantifies 320 vs 640 scaling, a confidence sweep over ≥ 4 thresholds with P/R/F1/detections, an NMS comparison, and a 1 TOPS latency/memory budget with a justified recommendation and risks. `board_app_outline.md` covers the camera → NPU → postprocess → display path using `CVI_NN_*` calls and the benchmark protocol (warm-up, repeated runs, median/p95, FPS, memory, thermal). |
| **Proficient** | 3 | Export/audit and plan are sound, but one element is thin: e.g., FLOPs estimate missing, equivalence only qualitative, calibration count/source vague, trade-off sweep has only 2–3 thresholds, budget lacks utilization assumptions, or the app outline lacks the benchmark protocol. No incorrect toolchain claim. |
| **Developing** | 2 | Export exists but audit is incomplete or inconsistent (shapes not matching class count, opset/dynamic/batch undocumented), equivalence absent, or the deployment plan has a substantive flaw: calibration from test data, wrong processor/flag, no `.cvimodel` output step, claiming `--add_postprocess yolov11` works on CV181x without evidence, or trade-off analysis missing/just asserts "320 is faster". |
| **Beginning** | 0–1 | No usable ONNX export/audit, or deployment plan missing commands; fabricated toolchain claims; no trade-off analysis. |

**Observable checks:** load `model.onnx` with `onnx.checker` if present; inspect input
and output shapes; compare `onnx_audit.json` with the file; read the TPU-MLIR commands
for flags and processor; check that calibration never references test; verify sweep
numbers and the 1 TOPS arithmetic; look for honest "not run on board" disclosure.

---

## 5. Report, reproducibility & integrity — 4 points

| Level | Points | Descriptor |
|---|---:|---|
| **Exemplary** | 4 | `report.md` is 400–600 words (excluding tables/headings/code) with Method, Results, Trade-offs, Risks, and Next steps, using the student's own numbers consistent with `metrics.json`/`tradeoff_analysis.json`. It clearly separates what was executed (host training/export, Label Studio if run) from what was planned (TPU-MLIR/board) and states at least two specific threats to validity. The required "Tools used" section lists tools, versions, and their roles honestly. A reader can rerun the package from the documented commands and seed (small environment differences excepted). No absolute paths, secrets, or personal data. The self-check is completed. |
| **Proficient** | 3 | Report and package are reproducible and honest, but one gap: word count slightly outside range, one section thin (e.g., risks generic), "Tools used" vague, or a minor inconsistency between report and JSON that does not change conclusions. |
| **Developing** | 2 | Report is missing a required section or is far outside 400–600 words; numbers disagree with artifacts or are copied from the reference run without attribution; threats generic; "Tools used" missing; reproducibility requires guessing steps. |
| **Beginning** | 0–1 | Report missing or contradicts the artifacts; fabricated or copied measurements; claims tools/board runs that did not occur; absolute paths or personal data included; academic integrity concern. |

**Observable checks:** count words in `report.md`; cross-check every reported number
with JSON/CSV; compare "Tools used" with file versions; try the documented commands;
scan for absolute paths; read the self-check.

---

## Instructor grading notes

- **Both dataset choices are acceptable.** The provided synthetic `metal_defects`
  data is fully acceptable and keeps packages comparable; a student-collected
  2-class dataset is welcome if it meets ≥ 60 images, both classes in every split,
  and the same validation checks. Do not reward dataset size over documentation
  quality or penalize the synthetic set.
- **No single correct accuracy.** A 15-epoch reference run on the synthetic set
  reaches val mAP@0.5 0.854 / mAP@0.5:0.95 0.602, but a student may use different
  epochs/imgsz/augmentation and get different values. Grade internal consistency,
  correct metric definitions, and honest interpretation. If a package reports
  exactly the reference numbers, ask how they were produced.
- **Label Studio honesty.** Most students will not install Label Studio for a
  homework; using the provided synthetic export is fine **if** it is labelled
  synthetic in `annotation/` and the report, and the install/labeling/export steps
  are documented from official sources. Claiming "I labeled these in Label Studio"
  when using the synthetic sample is an integrity issue (Criterion 5).
- **Board execution.** Optional. A plan that matches the Week 11 verified
  `--add_postprocess yolov11` caveat and uses raw heads + CPU postprocess (or another
  documented approach) is strong. If a student did run on a board, require separate
  reporting of board accuracy/latency/memory/thermal and penalize mixing simulator
  or host numbers with board numbers.
- **Threshold and calibration hygiene.** Watch for test-split calibration, threshold
  tuning on test, or a calibration set drawn from synthetic/validation data without
  explanation. Point to the held-out test rule in feedback.
- **Word count.** 400–600 words excluding tables, headings, and code; ±10% is
  acceptable when content is complete. Larger deviations affect Criteria 1 and 5 as
  specified.
- **Partial credit.** Award the level matching the majority of observable evidence;
  when between levels use the lower unless evidence clearly meets the higher. Record
  one or two feedback notes per criterion.
- **Academic integrity.** Look for identical artifacts across students, metrics
  copied from the reference without attribution, or an inability to explain code.
  Follow the course policy; ask for a live explanation if uncertain.
- **Connection to Week 12.** A complete package is directly reusable as the
  capstone's data/model/benchmark backbone. Tell students which deliverables need
  extension for Week 12: larger/real dataset, board measurement, integrated app,
  and final presentation.
