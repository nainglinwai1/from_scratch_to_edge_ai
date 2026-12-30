# Week 9 Assignment — Compile and Validate an INT8 cvimodel Package

**Course:** From Scratch to Edge AI (12 weeks)
**Week:** 9 of 12
**Points:** 20
**Work mode:** Individual
**Estimated time:** 2–3 hours
**Due:** Before Week 10, Session 1
**Submission:** One zip containing the package folder and report

---

## 1. Purpose

The purpose of this assignment is to produce a small, reproducible **INT8 cvimodel
package** for the SG2002/CV181x NPU path and to defend its correctness, size, and
accuracy with evidence. You will document the four TPU-MLIR commands, verify the
compiler gates, interpret the compiled artifacts, evaluate the INT8 model on the
same 2,000-image test subset as the FP32 baseline, analyze failure modes, and write
a short report with a required "Tools used" disclosure.

Week 10 will copy a validated `.cvimodel` to the LicheeRV Nano and run it through
`cviruntime`. A clean Week 9 package saves debugging time on the board. This
assignment is not a report about the board: **do not claim on-board latency or
on-board accuracy**. All accuracy and gate numbers you submit are host-side
compiler/simulator results.

## 2. Scenario

You are preparing an edge vision model for the LicheeRV Nano final project. The
board has an SG2002 system-on-chip (SoC) with a 1 TOPS (trillion operations per
second) INT8 NPU and 256 MiB of memory shared with Linux (vendor label "256 MB").
Your Week 8 package contains a trained FP32 ONNX model and raw calibration images.
The Week 9 compiler turns them into a binary the board runtime can load.

Use the provided **TinyCNN** model (`demos/artifacts/tpu_mlir/tinycnn_fp32.onnx`,
120 calibration PNGs in `demos/artifacts/tpu_mlir/calib/`) **or an approved Week 8
package**. If you use a different model, confirm in writing that its ONNX graph
compiles for `cv181x`, its input/output shapes are fixed, and its dataset supports a
2,000-image held-out evaluation; otherwise use TinyCNN.

## 3. Tasks

### Task 1 — Package inventory and reproducibility

Create a package folder (see §5). Record:

- model name, parameter count, ONNX file size, opset, input/output names and shapes;
- input preprocessing as the exact `(pixel − mean) × scale` recipe for raw 0..255
  pixels, or for an approved package the raw-image preprocessing used before ONNX;
- calibration set: number of images, source split, image size/mode, and how the
  images were produced (no test-split images);
- toolchain versions: TPU-MLIR banner (expected `v1.28.1-20260429`), Docker image
  `sophgo/tpuc_dev:v3.4`, host Python and ONNX/NumPy versions.

**State which lab path you used:** Docker rebuild in `sophgo/tpuc_dev:v3.4` or the
archived-validation path (if Docker is not available; contact the instructor before
the deadline if you need this path for your own package).

### Task 2 — Run `model_transform.py` and verify the FP32 MLIR

Document the exact command and save the full log. The command must include the model
name, ONNX definition, `--input_shapes`, `--mean`, `--scale`, `--pixel_format`,
`--test_input`, `--test_result`, and `--mlir`. Check and report:

- layer comparison counts (for TinyCNN: **7 compared, 7 passed, 2 equal, 5 close**)
  and `npz compare PASSED`;
- the `top.Input` mean, scale, pixel format, and channel format recorded in the MLIR;
- the preprocessed test input range in `tinycnn_in_f32.npz` (TinyCNN: −0.4242129 ..
  2.8214865) and that it matches the expected preprocessing;
- the ONNX-to-MLIR fusion example (for TinyCNN, `Relu` is fused into `Conv`/`MatMul`
  with `do_relu = true`; `Flatten` becomes a reshape).

### Task 3 — Calibrate and interpret the table

Document the exact `run_calibration.py` command (`--dataset`, `--input_num`, `-o`) and
save the log and table. Report:

- dataset image count and sample number used (TinyCNN: 120 images, 100 sampled);
- calibration header (method, histogram bins, sample number, tune number);
- the `input` threshold and qscale (`qscale = threshold / 127`) and whether they match
  the normalized input range;
- at least two rows where the KL/auto-tune threshold is below the observed maximum
  (outlier clipping) and why that happens;
- the zero point (symmetric signed INT8 = 0).

If you use your own package, explain how the calibration images match the deployment
distribution and why the test split was not used.

### Task 4 — Compile INT8 (and BF16 comparison) with `model_deploy.py`

Document the exact INT8 command (`--quantize INT8`, `--calibration_table`,
`--processor cv181x`, `--test_input`, `--test_reference`, `--tolerance 0.85,0.45`,
`--model`). Save the log, the `.cvimodel`, and `tensor_info.txt`. Report:

- both validation gates: similarity values, tolerance, PASSED/FAILED, and the
  second gate result;
- cvimodel size and header platform (`cv181x`) — beware: a wrong processor such as
  `cv183x` still builds and passes gates but targets the wrong chip;
- runtime layer list: number of rows, runtime vs ignored rows, qtype counts, input
  qscale, fused-group qscales, classifier/ logits qscales, and the final output dtype;
- optional BF16 command and size (TinyCNN: 217,624 B; no calibration table).

Explain why the gates are one-image similarity smoke tests, not held-out accuracy.

### Task 5 — Simulator accuracy versus FP32 on 2,000 images

Evaluate the INT8 cvimodel and the FP32 baseline on the **same 2,000 MNIST test
images** (indices 0–1999), using `ToTensor()` + `Normalize((0.1307,), (0.3081,))`
and batch 1. For TinyCNN, use `demos/eval_simulator_2000.py` or the loop documented
in `demos/README.md`. Report in a table and JSON:

- FP32 correct/total and accuracy (TinyCNN: 1,956/2,000 = 97.80%);
- INT8 correct/total and accuracy (1,955/2,000 = 97.75%);
- delta in percentage points (pp) and number of extra errors (TinyCNN: −0.05 pp,
  one extra error);
- optional BF16 result (1,955/2,000 = 97.75%);
- the preprocessing contract and a check that raw 0..255 pixels violate it (TinyCNN:
  99.5% normalized vs 94.5% raw on the first 200 images);
- an explicit statement that these are **TPU-MLIR simulator results on a host, not
  on-board accuracy or latency**.

If you use your own package, evaluate on your own held-out 2,000-image subset and
state the dataset and split clearly; do not compare numbers across different subsets.

### Task 6 — Interpret the artifacts and size trade-offs

Write a short interpretation (a table plus 3–5 sentences) covering:

| Artifact | What it contains | One number from your run |
|---|---|---|
| `tinycnn.mlir` | FP32 IR, preprocessing node, lowered/fused ops, shapes | mean / scale / FLOPs |
| calibration table | per-op threshold, min, max | input threshold and qscale |
| `tensor_info.txt` | command-buffer tensor list, qtype, qscale | runtime/ignored row counts |
| `.cvimodel` | weights, packed biases, cmdbuf, I/O metadata, platform | bytes and platform |

Then compare file sizes for TinyCNN (or your package): ONNX FP32, ORT static INT8
QDQ from Week 8, INT8 cvimodel, BF16 cvimodel, and raw INT8 weights. For TinyCNN
report the factors: 3.80× smaller than FP32 ONNX; BF16 1.94× larger than INT8; 1.96×
smaller than FP32 ONNX (not "BF16 1.96× larger than INT8"); 4,897 B smaller than ORT
static QDQ; 6,118 B overhead over raw INT8 weights. Explain what the extra bytes are.
State why file size is not runtime memory.

### Task 7 — Failure-mode analysis

Analyze **at least four** failure scenarios. For each, give: symptom/evidence, likely
cause, fix, and one prevention step. You may use the module's verified experiments
and the exercise scenarios, but write the explanations in your own words and connect
them to your own run. Required coverage (choose four or more):

- preprocessing scale/mean error (for example `--scale 78.5655` → input threshold
  17,415.73, qscale 137.13);
- wrong processor (`cv183x` builds 111,720 B, header `cv183x`);
- calibration on an unrelated distribution (noise calibration passes gates but
  accuracy 97.35% vs 97.75%);
- uppercase `.JPG` test input (`AssertionError` in `model_validate`);
- unsupported pooling/ops or dynamic shapes (transform failure or CPU fallback);
- accuracy drop on a harder task (calibration data → preprocessing → BF16 →
  QAT/mixed precision; never just lower tolerance);
- setup errors (`model_transform.py: command not found` / `npz_tool.py` import failure from an inactive venv, `tpu_mlir[all]` install, container DNS).

### Task 8 — Report (400–600 words) with "Tools used" disclosure and self-check

Write a 400–600 word report (excluding tables, commands, and appendix) covering:
what you compiled, the four commands and evidence, artifact interpretation, size and
accuracy results, failure modes, what is verified vs not verified, and what Week 10
must measure. Include a **"Tools used"** section disclosing any AI assistants, IDE
helpers, or external tools used and how you used them (tutors, debugging, none,
etc.). All code, commands, and measurements must be your own work and reproducible.

## 4. Deliverables

Submit one zip named `week09_<lastname>_<studentid>.zip` containing:

```text
week09_<lastname>_<studentid>/
├── report.md                  # 400–600 words + Tools used + self-check
├── artifacts/
│   ├── model.onnx             # FP32 ONNX (or tinycnn_fp32.onnx with note)
│   ├── calibration/           # raw calibration images used (100–300)
│   ├── tinycnn.mlir           # or your model's .mlir
│   ├── calibration_table      # calibration table
│   ├── int8.cvimodel          # INT8 cvimodel for cv181x
│   ├── tensor_info.txt        # INT8 tensor list
│   └── optional_bf16.cvimodel # if you built BF16
├── logs/
│   ├── model_transform.log
│   ├── run_calibration.log
│   ├── model_deploy_int8.log
│   └── eval_simulator.json    # 2,000-image results (counts/accuracy)
└── commands.md                # exact commands + environment versions + path used
```

Do not submit `.cvimodel` files larger than 20 MB. Do not include host absolute
paths, credentials, or personal data.

## 5. Submission and self-check

1. Zip the folder above and submit it by the deadline. Name files exactly as above
   or clearly map them in `commands.md`.
2. Before submitting, run the self-check:

- [ ] `commands.md` has the four exact commands, toolchain versions, and states
  Docker-rebuild or archived-validation path.
- [ ] `model_transform` log shows all layers PASSED (`7/7`, 2 EQUAL, 5 CLOSE for
  TinyCNN) and `npz compare PASSED`.
- [ ] Calibration table shows `sample number` (100 for TinyCNN), method `kl`,
  histogram 2048, and input threshold matching the normalized range (2.8214865).
- [ ] INT8 deploy log shows `chip=cv181x`, `mode=INT8`, both gates PASSED, and the
  cvimodel header platform is `cv181x`; size is 111,984 B for TinyCNN.
- [ ] `tensor_info.txt` is interpreted: 8 runtime rows + 5 ignored rows for TinyCNN,
  7 int8 + 1 fp32 output, qscales matched to calibration rows.
- [ ] Simulator accuracy table uses the same 2,000 images for FP32 and INT8, reports
  counts and percentage points, and states "simulator, not on-board".
- [ ] `report.md` is 400–600 words, contains "Tools used", and separates verified
  compiler/simulator results from Week 10 board work.
- [ ] At least four failure scenarios have symptom, cause, fix, prevention.
- [ ] Zip opens cleanly and contains no absolute host paths.

## 6. Academic integrity and "Tools used"

- You may use AI assistants as tutors (explaining concepts, reviewing errors,
  generating practice questions) and must disclose tool use in the **"Tools used"**
  section. All submitted code, commands, measurements, and prose must be your own
  work and reproducible.
- Copying another student's package, fabricating logs or accuracy numbers, or
  submitting AI-generated work as your own without understanding it is a violation.
- Instructors may ask you to explain any line of your package or rerun commands
  live; inability to explain the work voids credit for that component.
- Datasets and external code must be cited with license information (MNIST is used
  under its course-provided copy; cite the source and split).

## 7. Grading

The assignment is worth **20 points**. The rubric in `rubric.md` has six criteria
summing to 20: package completeness and reproducibility (4), `model_transform` and
validation (4), calibration design and interpretation (3), INT8 deploy and artifact
interpretation (4), simulator evaluation and honest reporting (3), and failure-mode
analysis and report quality (2). The rubric lists four performance levels and
observable checks for each criterion. A submission that reports simulator numbers as
on-board measurements, omits the "Tools used" disclosure, or cannot be reproduced
will lose credit in the relevant criteria (and the disclosure omission caps the
report criterion at 1/2).
