# Week 9 Assignment Rubric — Compile and Validate an INT8 cvimodel Package

**Course:** From Scratch to Edge AI (12 weeks)
**Week:** 9 of 12
**Total:** 20 points
**Submission:** one zip per `assignment.md` §4

The rubric has six criteria. Each has four performance levels (Exemplary,
Proficient, Developing, Incomplete) and observable checks. Partial points are allowed
only as shown in the point bands. A submission that reports simulator numbers as
on-board measurements cannot earn the "honest reporting" criterion above Developing,
and a missing **"Tools used"** disclosure caps criterion 6 at 1.0 point.

| Criterion | LO | Points |
|---|---|---:|
| 1. Package completeness and reproducibility | LO2, LO8 | 4 |
| 2. `model_transform` and validation | LO3 | 4 |
| 3. Calibration design and table interpretation | LO4 | 3 |
| 4. INT8 deploy and artifact interpretation | LO6, LO7 | 4 |
| 5. Simulator evaluation and honest reporting | LO7, LO8 | 3 |
| 6. Failure-mode analysis and report quality | LO1, LO5, LO8 | 2 |
| **Total** | | **20** |

---

## 1. Package completeness and reproducibility — 4 points

**Observable checks**

- Zip opens cleanly and contains `report.md`, `commands.md`, `artifacts/`,
  `logs/`.
- `artifacts/` contains `model.onnx`, the calibration image folder, `.mlir`,
  calibration table, INT8 `.cvimodel`, `tensor_info.txt` (and optional BF16).
- `logs/` contains `model_transform.log`, `run_calibration.log`,
  `model_deploy_int8.log`, `eval_simulator.json`.
- `commands.md` lists the four exact commands, toolchain versions, and whether the
  Docker-rebuild or archived-validation path was used.
- No host absolute paths, credentials, or personal data are present.

| Level | Points | Description |
|---|---:|---|
| **Exemplary** | 4 | All deliverables present and correctly named; `commands.md` is complete (versions + path used); a peer could rerun the package from the files provided; no absolute paths or clutter. |
| **Proficient** | 3 | One minor item missing or misnamed (for example optional BF16 absent with a note); commands otherwise complete and reproducible. |
| **Developing** | 2 | Two or three required items missing or logs incomplete; commands partially specified; reproduction would need instructor help. |
| **Incomplete** | 0–1 | Multiple required files or logs missing; zip unusable or unreproducible; absolute paths or unrelated junk dominate. |

---

## 2. `model_transform` and validation — 4 points

**Observable checks**

- Command uses `--model_name`, `--model_def`, `--input_shapes [[1,1,28,28]]`
  (TinyCNN), `--mean 33.3285`, `--scale 0.012728233`, `--pixel_format gray`,
  `--test_input`, `--test_result`, `--mlir`.
- Log shows **7 compared, 7 passed (2 EQUAL, 5 CLOSE)** and `npz compare PASSED`
  for TinyCNN (or all layers PASSED for an approved model).
- Report/MLIR evidence shows the `top.Input` mean, scale, pixel format, and channel
  format; `tinycnn_in_f32.npz` range −0.4242129..2.8214865 (TinyCNN) matches the
  normalized input.
- Explains the fusion example (`Relu` → `do_relu = true`; `Flatten` → reshape) and
  that the 7/7 check is a one-image graph validation, not test accuracy.

| Level | Points | Description |
|---|---:|---|
| **Exemplary** | 4 | Exact preprocessing flags; logs prove 7/7 and NPZ compare; MLIR attributes and input range verified; explains fusion and the limits of the gate. |
| **Proficient** | 3 | Command and logs correct; one small verification or explanation missing (for example does not quote the in_f32 range). |
| **Developing** | 2 | Transform ran, but a preprocessing flag or verification is missing/incorrect (for example wrong mean/scale caught only in the report), or fusion explanation is absent. |
| **Incomplete** | 0–1 | Transform failed or not provided; wrong input shape/preprocessing without correction; no validation evidence. |

---

## 3. Calibration design and table interpretation — 3 points

**Observable checks**

- Calibration dataset is raw images from the training/deployment distribution
  (100–300 for the student package; no test-split images).
- `run_calibration.py` command includes `--dataset`, `--input_num`, `-o`; log or
  table shows `sample number` (100 for TinyCNN), method `kl`, histogram `2048`,
  tune `5`.
- Table interpretation: `input` threshold 2.8214865 and qscale 0.022216;
  `qscale = threshold / 127`; zero point 0; at least two clipped rows (for example
  ReLU1 4.4593589 < 4.8708630) explained.
- Explains that preprocessing is read from the MLIR and that ORT QDQ scales are not
  reused.

| Level | Points | Description |
|---|---:|---|
| **Exemplary** | 3 | Representative calibration data justified; header and input row verified; qscale formula and zero point correct; clipping explained with two examples; ORT difference stated. |
| **Proficient** | 2 | Calibration correct; one interpretation element missing (for example clipping explanation or ORT rationale). |
| **Developing** | 1 | Calibration ran but uses questionable samples (or no justification); table interpretation mostly descriptive without qscale/clipping understanding. |
| **Incomplete** | 0 | No calibration evidence, or calibration on the test split/unrelated images with no recognition of the problem. |

---

## 4. INT8 deploy and artifact interpretation — 4 points

**Observable checks**

- Command includes `--quantize INT8`, `--calibration_table`, `--processor cv181x`,
  `--test_input`, `--test_reference`, `--tolerance 0.85,0.45`, `--model`.
- Deploy log shows `chip=cv181x mode=INT8`, both gates PASSED with metrics (TinyCNN:
  cosine 0.999923, Euclidean 0.982147, SQNR 35.12 dB; second gate EQUAL), and the
  cvimodel header platform `cv181x`.
- INT8 cvimodel is 111,984 B for TinyCNN (or the student package's reported size);
  BF16 comparison noted (217,624 B, no calibration table) if built.
- `tensor_info` interpreted: 13 rows = 8 runtime + 5 ignored; 7 int8 + 1 fp32 output;
  qscales matched to calibration rows; fused groups 0.036059 / 0.067357; classifier
  0.172265; logits 0.151569; `logits_Gemm_f32` fp32 1.0.
- Size comparison correct: 3.80× smaller than FP32 ONNX; BF16 1.94× larger than
  INT8 and 1.96× smaller than FP32 ONNX (direction stated correctly); 4,897 B smaller
  than ORT static QDQ; 6,118 B overhead over raw INT8 weights; file size ≠ runtime
  memory.
- States that gates are one-image similarity smoke tests, not accuracy proof.

| Level | Points | Description |
|---|---:|---|
| **Exemplary** | 4 | All command/gate/platform evidence present; `tensor_info` fully interpreted with correct qscales; size ratios and directions correct; gate limitation stated. |
| **Proficient** | 3 | Deploy correct; one interpretation gap or one minor metric/ratio missing; gate limitation mentioned. |
| **Developing** | 2 | cvimodel produced, but interpretation is shallow or contains an error (for example confuses BF16/INT8/FP32 ratios or cannot match fused qscales); gate evidence partial. |
| **Incomplete** | 0–1 | No cvimodel or wrong processor/mode; no artifact interpretation or fabricated numbers. |

---

## 5. Simulator evaluation and honest reporting — 3 points

**Observable checks**

- Evaluates FP32 and INT8 on the **same 2,000 images** (indices 0–1999 for TinyCNN),
  batch 1, preprocessing `ToTensor` + `Normalize((0.1307,), (0.3081,))`.
- Reports counts and percentages: FP32 1,956/2,000 = 97.80%; INT8 1,955/2,000 =
  97.75%; delta −0.05 pp, one extra error (or the student's own package equivalents).
- JSON/table includes per-model counts; optional BF16 1,955/2,000 = 97.75%.
- Preprocessing contract stated; ablation or equivalent check shows raw 0..255
  pixels are not valid input (TinyCNN: 99.5% vs 94.5% on first 200).
- Explicitly labels results as host-side TPU-MLIR simulator results, not on-board
  accuracy or latency; does not compare across different test subsets without saying so.

| Level | Points | Description |
|---|---:|---|
| **Exemplary** | 3 | Same-subset evaluation with correct numbers; JSON present; preprocessing contract and ablation; board boundary explicit; no subset conflation. |
| **Proficient** | 2 | Evaluation correct; one element missing (for example ablation or explicit subset note), or a minor arithmetic slip. |
| **Developing** | 1 | Some evaluation performed, but subset/preprocessing unclear or results incomplete; board boundary weak. |
| **Incomplete** | 0 | No evaluation, or simulator results presented as on-board measurements, or fabricated/inconsistent numbers. |

---

## 6. Failure-mode analysis and report quality — 2 points

**Observable checks**

- At least four failure scenarios, each with symptom/evidence, cause, fix, and
  prevention.
- Report is 400–600 words (excluding tables/commands/appendix), clearly structured,
  and includes what is verified vs what Week 10 must measure.
- **"Tools used"** disclosure is present and specific.
- Self-check checklist completed in `report.md`.

| Level | Points | Description |
|---|---:|---|
| **Exemplary** | 2 | Four or more rich failure analyses with concrete evidence; report 400–600 words, well organized; Tools used specific; self-check complete; verified vs not verified separated. |
| **Proficient** | 1.5 | Four failure analyses with one weak entry; report close to word range; Tools used present; minor clarity issues. |
| **Developing** | 1 | Three failure analyses or generic report outside word range; Tools used present but vague; some conflation of board and simulator. |
| **Incomplete** | 0–0.5 | Fewer than three failure analyses; report missing/short; or no self-check. (A missing Tools used disclosure caps this criterion at 1.0; see note.) |

**Note on "Tools used":** if the disclosure is missing entirely, criterion 6 is
capped at **1.0 point** regardless of other quality (the report may otherwise be
strong). An inconsistent or fabricated disclosure is handled under the academic
integrity policy.

---

## Scoring notes and grade bands

- Add the six criterion scores; maximum 20 points.
- Example mapping to percentage (instructor may apply course grade bands): 18–20 A,
  16–17 B, 14–15 C, 12–13 D, below 12 F.
- Regrade/reproduction: the instructor may request a live rerun of any command or
  explanation of any line; failure to explain voids credit for that component.
- Rubric is shared with students before submission; all observable checks are stated
  in `assignment.md` and the self-check.

## Learning-objective coverage

| LO | Rubric criteria |
|---|---|
| LO1 | Criterion 6 (failure analysis explains lowering/support issues) |
| LO2 | Criterion 1 (package/artifacts), Criterion 4 (artifact roles) |
| LO3 | Criterion 2 (transform/preprocessing) |
| LO4 | Criterion 3 (calibration) |
| LO5 | Criterion 6 (setup failures) |
| LO6 | Criterion 4 (deploy/gates/processor) |
| LO7 | Criterion 4 (interpretation/size), Criterion 5 (accuracy) |
| LO8 | Criterion 1 (package), Criterion 5 (board boundary), Criterion 6 (report) |
