# Week 8 Assignment Rubric — Optimization Readiness Package

**Course:** From Scratch to Edge AI (12 weeks)
**Week:** 8 of 12
**Total:** 20 points
**Applies to:** `assignment/assignment.md`

This rubric matches the assessment summary in the Week 8 instructor guide (§8):
completeness & reproducibility (4), ONNX export & validation (4), calibration set
quality (3), benchmark methodology & results (5), and analysis & NPU readiness (4).

## How to use this rubric

- Grade each criterion independently from the artifacts in the student's `export/`
  folder. Open the files; do not grade from the report alone.
- Choose the performance level that best matches the observable evidence, then award
  the points shown for that level. When evidence sits between two levels, use the
  lower level unless it clearly meets the higher one.
- Point ranges within a level are shown; the maximum possible total is 20.
- There is no single correct accuracy, file size, or latency. Judge the method,
  internal consistency, and interpretation, not whether the student matched a
  reference number.

## At a glance

| Criterion | Max | Exemplary | Proficient | Developing | Beginning |
|---|---:|---:|---:|---:|---:|
| 1. Completeness & reproducibility | 4 | 4 | 3 | 2 | 0–1 |
| 2. ONNX export & validation | 4 | 4 | 3 | 2 | 0–1 |
| 3. Calibration set quality | 3 | 3 | 2 | 1 | 0 |
| 4. Benchmark methodology & results | 5 | 5 | 4 | 2–3 | 0–1 |
| 5. Analysis & NPU readiness | 4 | 4 | 3 | 2 | 0–1 |
| **Total** | **20** |  |  |  |  |

---

## 1. Completeness & reproducibility — 4 points

| Level | Points | Descriptor |
|---|---:|---|
| **Exemplary** | 4 | All required artifacts are present with the specified paths: `model.onnx`, `model_dynamic_int8.onnx`, `model_static_int8.onnx`, `baseline.pt`, `model_card.md`, `calibration/` (`images/` with 200 raw PNGs, `calibration.npz` with the same 200 preprocessed samples, `calibration_indices.json`, `README.md`), `benchmark.py` or `benchmark.ipynb`, `metrics.json`, and `report.md`. `metrics.json` is valid JSON with every required field populated by measured numbers and no `null` placeholders. The report is 400–600 words (excluding table, headings, and code) and includes the required "Tools used" disclosure. A reader can rerun the documented commands with the recorded seed and reproduce the reported accuracy and file sizes (latency may vary within normal machine noise). The chosen model (CIFAR10CNN or TinyCNN) is stated and used consistently across the model card, metrics, and report. The checkpoint is included, or a clear reference explains why it is not. |
| **Proficient** | 3 | All core artifacts are present and the package is usable, but there is one minor gap: for example, the calibration note is thin, one protocol field is missing, the "Tools used" disclosure is missing or vague, the report is slightly outside 400–600 words, or the rerun instructions require a small inference. Reproduction is still possible with minor clarification. The model choice is stated and the numbers are traceable to the submitted code. |
| **Developing** | 2 | Several required artifacts are missing or poorly documented. `metrics.json` is incomplete, not valid JSON, or contains placeholders/unmeasured values. Reproduction requires guessing key steps, paths, or data. The report is missing sections or is well outside the word range. |
| **Beginning** | 0–1 | The package is seriously incomplete or disorganized. `model.onnx`, `metrics.json`, or `report.md` is missing, or the numbers cannot be traced to the submitted code and are internally contradictory. |

**Observable checks:** list `export/`; parse `metrics.json`; open `report.md` and count
words; try the documented run command or trace its imports and paths.

---

## 2. ONNX export & validation — 4 points

| Level | Points | Descriptor |
|---|---:|---|
| **Exemplary** | 4 | `model.onnx` loads and passes `onnx.checker.check_model`; it uses opset 17; the input shape is `(1, C, H, W)` and matches the dataset and `model_card.md`; input/output names appear in the graph and are documented. The export was made after `.eval()` with `dynamo=False` (or equivalent valid settings), and preprocessing matches the model card. Numerical equivalence is demonstrated against PyTorch FP32 on the same batch-1 input (preferably a preprocessed test image), with the max absolute difference reported and small (the reference TinyCNN demo reports about `1.4e-6`; the student's value may differ slightly but should be small and explained). |
| **Proficient** | 3 | The export loads and passes the checker with batch 1 and correct shapes, and equivalence is shown. One documentation detail is missing or imprecise: for example, the opset is not stated, the comparison input is unspecified, or the input/output names are not listed in the model card. The validation is still usable. |
| **Developing** | 2 | The export works only with a workaround, or there is a mismatch (wrong opset, shape inconsistent with the model card, undocumented names). The equivalence check is missing, or it was performed with preprocessing that does not match inference; a large difference is present but not investigated. |
| **Beginning** | 0–1 | No usable ONNX export, or `onnx.checker` fails, or ONNX Runtime outputs clearly do not match PyTorch (large difference) without explanation. |

**Observable checks:** `onnx.checker.check_model`; `sess.get_inputs()` /
`sess.get_outputs()`; opset import; compare outputs on one batch-1 input.

---

## 3. Calibration set quality — 3 points

| Level | Points | Descriptor |
|---|---:|---|
| **Exemplary** | 3 | Exactly 200 images from the training split, covering all 10 classes (for example, 20 per class), saved in both required forms: 200 raw (unnormalized) PNG files in `calibration/images/` for Week 9's TPU-MLIR image-folder calibration, and the same 200 images preprocessed with the evaluation pipeline (no random crop or horizontal flip) in `calibration.npz` with clear shape and dtype. Row `k` of the `.npz` matches `images/{k:04d}.png`. `calibration_indices.json` records the seed, split, count, and 200 indices, so the set can be regenerated exactly. The note correctly explains why the images represent the deployment distribution, why the test split must stay held out, and why preprocessing matches inference. |
| **Proficient** | 2 | 200 training-split images with indices/seed saved and correct preprocessing, but one requirement is incomplete: for example, only one of the two representations is provided (raw PNG folder or preprocessed `.npz`), class balance is not verified, or the note is brief or generic. The set is still usable and from the correct split. |
| **Developing** | 1 | A calibration set exists but has a substantive flaw: images come from the test split; the set is dominated by one or a few classes; it uses augmented/noisy images or wrong preprocessing; it has fewer than 100 images without justification; or indices/seed are missing. The note misstates why the test set is excluded. |
| **Beginning** | 0 | Calibration data is missing or cannot be traced/regenerated, or test data is used without acknowledgment. |

**Observable checks:** inspect `calibration_indices.json`; check indices against the
training split (CIFAR-10 train is 50,000; MNIST train is 60,000); confirm
`calibration/images/` has 200 raw PNGs and `calibration.npz` has the matching 200
preprocessed samples; inspect preprocessing in the script/notebook; read
`calibration/README.md`.

---

## 4. Benchmark methodology & results — 5 points

| Level | Points | Descriptor |
|---|---:|---|
| **Exemplary** | 5 | Accuracy for ONNX FP32, dynamic INT8, and static INT8 is measured on the full held-out test split under the same preprocessing, batch 1. The static model uses the brief's mandated configuration — `QuantFormat.QDQ`, `QuantType.QUInt8` activations, `QuantType.QInt8` weights, `per_channel=True` — confirmed in the submitted code/model card; any deviation is documented and justified. All three file sizes are reported in bytes. Latency is measured with at least 20 warm-up runs and at least 200 timed runs (the reference demo uses 100 and 1,000), batch 1, one fixed input, and the same machine/thread settings for every model. Median and p95 are reported for each model. `metrics.json` records warm-up, timed runs, batch size, device, provider, thread settings, and machine. Results are consistent across `metrics.json`, the report table, and the report text; there is no cherry-picking of best runs or conditions; the report notes that latency is machine-dependent. |
| **Proficient** | 4 | All three models have accuracy, file size, median, and p95 latency under a sound protocol, and the quantization runs, but there is one weakness in rigour or reporting: for example, the mandated static settings (QDQ, QUInt8 activations, QInt8 weights, per-channel) differ from the brief or are not documented, warm-up/timed counts are at the minimum and not documented, p95 is missing for one model, thread settings are not recorded, or accuracy uses a subset without justification. The weakness does not invalidate the comparison. |
| **Developing** | 2–3 | Measurements exist but the protocol is flawed: single or few runs, no warm-up, mean only, batch greater than 1 reported as batch-1 latency, models measured on different machines or thread settings without acknowledgment, or one model's results are missing. Results are partly inconsistent, or the conclusions overstate precision. |
| **Beginning** | 0–1 | Latency or accuracy is missing for multiple models; numbers are fabricated or inconsistent; comparisons confound different conditions; there is no evidence of measurement, or the results cannot be reproduced from the submitted script/notebook. |

**Observable checks:** read the protocol fields; inspect the timing loop (warm-up,
number of runs, batch size, same input); confirm the `quantize_static` call uses
`QuantFormat.QDQ`, `activation_type=QuantType.QUInt8`, `weight_type=QuantType.QInt8`,
and `per_channel=True`; compare file sizes with `stat`; recompute accuracies if
feasible; check that the report table matches `metrics.json`.

---

## 5. Analysis & NPU readiness — 4 points

| Level | Points | Descriptor |
|---|---:|---|
| **Exemplary** | 4 | The report contains method and results, and interprets the size–accuracy–latency trade-off with the student's own numbers. The accuracy delta is correctly computed in percentage points against a stated FP32 baseline (correct sign and magnitude). Measured ONNX sizes are compared with theoretical weight bytes, with the overhead explained. The report explains why CPU latency does not predict NPU latency and relates quantization to one other Week 8 lever (pruning, distillation, or resolution reduction). It gives 2–3 specific threats to validity. It lists the operator types from the actual ONNX graph, identifies any risky ops or constructs, and gives a reasoned readiness statement for TPU-MLIR compilation and the SG2002 INT8 NPU, linking the package to Week 9. |
| **Proficient** | 3 | Covers method, results, the accuracy delta in pp, and the operator list. Interpretation and threats are accurate but somewhat generic, or only one threat is specific. NPU readiness is stated with limited reasoning. A minor arithmetic or rounding slip does not change the conclusion. |
| **Developing** | 2 | Mostly descriptive: method and results are present, but interpretation of the trade-offs is weak or missing. The accuracy delta is wrong or confuses percentage points with percent. Threats are generic or absent. The operator list is missing or incomplete, and NPU readiness is asserted without evidence. Claims such as "INT8 is always faster" appear without qualification. |
| **Beginning** | 0–1 | Essential report sections are missing. Conclusions are inaccurate or contradict the results. There is no operator list or NPU readiness discussion, and unsupported claims are made (for example, that CPU latency predicts NPU latency or that lower precision is always faster). |

**Observable checks:** read `report.md`; verify the pp calculation against
`metrics.json`; compare the operator list with `{node.op_type}` from `model.onnx`;
check that risks and readiness claims are grounded in the graph and the measured
results.

---

## Instructor grading notes

- **Grade the artifacts.** Open the `export/` folder and every required file. If
  `benchmark.py`/notebook runs in the grader's environment without undocumented steps
  and reproduces accuracy and file sizes, the reproducibility part of Criterion 1 is
  met. If it only runs on a personal machine or Colab with undocumented paths, check
  whether the documentation is sufficient; reflect the gap in Criterion 1.
- **Both models are acceptable.** Do not penalize the TinyCNN fallback or a lower
  absolute accuracy. The requirement is that one model is used consistently across
  all three formats and described accurately. The Week 6 reference run reports
  77.66% on CIFAR-10 (the original source package reported 77.60%; see the Week 6
  module), and the instructor guide's TinyCNN reference reports 98.49%
  FP32; these are context, not targets. Do not require any particular accuracy.
- **No single correct benchmark number.** Latency depends on CPU model, thread
  settings, frequency scaling, and background load; accuracy and file sizes depend on
  the student's checkpoint and calibration sample. Check that the student's numbers
  are internally consistent and reproducible from their code. Do not compare them
  with the instructor guide's reference TinyCNN latencies (0.0394 ms FP32, 0.0592 ms
  dynamic, 0.0236 ms static) or with another student's machine. If a CIFAR-10 package
  reports 98.49% or a latency copied verbatim from the guide, investigate the source.
- **Accuracy delta.** Compute it yourself from the student's data:
  `(accuracy_quantized - accuracy_fp32) × 100` in percentage points. Verify the sign.
  A small drop is expected (the instructor guide's reference TinyCNN static INT8 run
  dropped 0.05 pp); on CIFAR-10 the drop may be larger. A positive delta can occur and
  is acceptable if it is measured honestly and discussed; do not assume it is an error.
- **File sizes.** Measured ONNX sizes exceed theoretical weights and quantized files
  do not shrink by exactly 4× because of graph metadata, scales/zero points, and
  non-quantized tensors. This is expected and is a good analysis point. If a student
  claims an exact 4.00× ONNX-size reduction without noting overhead, treat it as a
  small inaccuracy under Criterion 5, not a failure of Criterion 4.
- **Word count.** 400–600 words excluding the results table, headings, and code.
  Small deviations (about ±10%) are acceptable when the content is complete; larger
  deviations should be reflected in Criterion 1 and/or 5.
- **Calibration.** 200 images from the training split, ideally 20 per class. The
  demo uses 300 for TinyCNN; this assignment requires 200 so packages are comparable,
  and both values are within the 100–500 range. Never accept the test split. For the
  TinyCNN fallback, confirm the indices come from the 60,000-image MNIST training
  split, not the 10,000-image test split. If test images were used for calibration,
  score Criterion 3 at Developing and note the held-out evaluation is compromised in
  Criterion 5; if the use was hidden, treat it as an academic integrity concern.
- **Test-set reuse.** If the student used test accuracy to choose between methods or
  hyperparameters, the test split is no longer a clean holdout. Note this as a threat
  to validity and reflect it in Criterion 5 (and Criterion 3 if test data entered
  calibration). Do not apply an automatic zero unless the conclusions are invalid.
- **Export variants.** The guide uses `torch.onnx.export(..., dynamo=False,
  opset_version=17)` after `.eval()`. Accept equivalent valid exports if they use
  opset 17, batch 1, pass `onnx.checker`, and validate numerically; do not penalize
  the exporter choice alone. If the student evaluates accuracy at batch greater than 1
  with a batch-1 export, confirm the model accepts it or was re-exported; the reported
  model must be the one benchmarked, with opset 17.
- **Partial credit.** Award the level matching the majority of observable evidence.
  When between levels, use the lower unless the evidence clearly meets the higher.
  Record one or two notes per criterion for feedback.
- **Academic integrity.** Discussion of concepts and troubleshooting is allowed;
  submitted code, numbers, and prose must be the student's own. Look for identical
  metrics across different machines, copied report text, or unexplained reference
  numbers. Follow the course academic integrity policy when concerns arise.
- **Connection to Week 9.** A complete package should be directly reusable by
  TPU-MLIR: `model.onnx` with simple operators, a fixed batch-1 input, and a
  calibration set. If the package is strong, tell the student it is ready to carry
  into Week 9; if an operator or calibration issue would block compilation, flag it
  in the Criterion 5 feedback.
