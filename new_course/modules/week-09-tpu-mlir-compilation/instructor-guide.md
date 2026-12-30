# Week 9 Instructor Guide — Compiling for the SG2002 NPU with TPU-MLIR

**Course:** From Scratch to Edge AI
**Week:** 9 of 12
**Format:** 2 sessions × 105 minutes (planned for 90–120 min slots)
**Audience:** Students who completed Week 8 (ONNX export, quantization, calibration)
**Hardware needed this week:** Laptop with Python 3.12 for the host notebooks. Docker with
`sophgo/tpuc_dev:v3.4` and a TPU-MLIR venv are optional for the lab; the archived verified
run supports a no-Docker path. **No LicheeRV Nano board is required until Week 10.**
**Primary demo files:** `demos/week09_demo_1_onnx_to_mlir_artifacts.ipynb`,
`demos/week09_demo_2_tpu_mlir_lab.ipynb`, `demos/week09_support.py`
**Reference run:** `demos/artifacts/tpu_mlir/tpu_mlir_results.json` and logs in
`demos/artifacts/tpu_mlir/logs/`

---

## 1. At a glance

| Item | Detail |
|---|---|
| Central task | Compile the Week 8 TinyCNN ONNX model to an INT8 (and BF16) `.cvimodel` for the SG2002/CV181x NPU path with TPU-MLIR, interpret the artifacts, and validate on the 2,000-image simulator subset |
| Demo model | `TinyCNN`: 105,866 parameters, 28×28 grayscale MNIST input, 10 classes; ONNX 425,503 B, 10 nodes, 5 op types |
| Toolchain | TPU-MLIR v1.28.1-20260429 (`tpu_mlir[onnx]==1.28.1`, Python 3.10) in Docker `sophgo/tpuc_dev:v3.4`; host lab Python 3.12, ONNX 1.17.0, ONNX Runtime 1.20.1, NumPy 1.26.4 |
| Pipeline | ONNX → `model_transform.py` (mean 33.3285, scale 0.012728233, gray) → 7/7 layers PASSED → `run_calibration.py` (100 of 120 images) → `model_deploy.py --processor cv181x --quantize INT8` → `.cvimodel` |
| Reference sizes | FP32 ONNX 425,503 B; INT8 cvimodel 111,984 B (3.80× smaller); BF16 cvimodel 217,624 B (1.94× larger than INT8); ORT static QDQ 116,881 B; raw INT8 weights 105,866 B |
| Reference accuracy (2,000 MNIST test images, simulator) | FP32 97.80% (1,956/2,000); INT8 97.75% (1,955/2,000); BF16 97.75% (1,955/2,000); delta −0.05 pp each |
| Preprocessing ablation | First 200 images, INT8: normalized 99.5% (199/200) vs raw 94.5% (189/200) |
| Key gate evidence | INT8: cos 0.999923, euc 0.982147, SQNR 35.12 dB; BF16: cos 0.999997, euc 0.995985; second gate EQUAL |
| Assessment evidence | Exercises 1–3, 30-point quiz, 20-point "Compile and validate an INT8 cvimodel package" assignment |
| Bridge | Week 10 runs `tinycnn_cv181x_int8.cvimodel` with `cviruntime` on the LicheeRV Nano and measures on-board latency/FPS/memory |

### The one-sentence takeaway

> A `.cvimodel` comes from a pipeline — lower the graph, calibrate on representative images,
> compile for the target, and validate. The compiler's choices, not the ONNX file, decide
> what runs on the NPU.

Repeat a companion reminder in both sessions: **compiler and simulator results are not
on-board measurements.**

---

## 2. Learning objectives and evidence

| # | Objective | Evidence in module | Instructor checks for |
|---|---|---|---|
| LO1 | Explain why a high-level ONNX/PyTorch graph needs a compiler and how operators lower and fuse for the NPU | Lesson 1 §2, slides 4–8, Exercise 1 Task 2, Quiz A2, B1 | Names lowering, fusion, quantization, memory/scheduling; identifies fused ReLU and static shapes |
| LO2 | Describe the TPU-MLIR CV181x pipeline and the roles of `.mlir`, calibration table, `tensor_info.txt`, `.cvimodel` | Lesson 1 §3, slides 8, 17–18; Lesson 2 §1–3; Exercise 2; Quiz A1, A3, B2 | Matches each artifact to its content and consumer; knows `cvimodel` is binary for `cviruntime` |
| LO3 | Configure `model_transform.py` preprocessing (input shapes, `--mean`, `--scale` as multiplier, `--pixel_format`, test input/result) and compute equivalent mean/scale | Lesson 1 §4, slides 9–12, Demo 1 §2, Exercise 1 Task 3/4, Quiz A5, C1 | Converts `(p/255 − m)/s` to `(p − 255m) × 1/(255s)`; catches the 78.5655 divisor error |
| LO4 | Explain symmetric INT8 calibration (image folder, 100–1,000 images, MLIR preprocessing, KL/auto-tune thresholds) and read a calibration table | Lesson 1 §5, slides 13–15, Demo 1 §3–4, Exercise 2 Task 1, Quiz A4, A10, B3 | Zero point 0, qscale = T/127; explains clipping; does not reuse ORT QDQ scales |
| LO5 | Set up the toolchain and diagnose common setup errors (venv activation and PATH/helper import failure, `[all]` dependency, container DNS) | Lesson 1 §7.1, slide 21, Lesson 2 §5.1, Exercise 3 Task 2/3, Quiz B4 | Uses Docker + `tpu_mlir[onnx]==1.28.1` + psutil + CPU torch; activates venv; uses `--network host` if DNS fails |
| LO6 | Compile ONNX to INT8 (and BF16) `.cvimodel` for `cv181x` with `model_deploy.py`; interpret gates/tolerance; diagnose failures | Lesson 1 §6–7 and Session 1 slides 16, 20, 22 (introduced); Lesson 2 §3, 5 and Session 2 lab (primary); Demo 2; Exercise 3; Quiz A6, A9 (B5 secondary) | Uses `--quantize INT8 --calibration_table ... --processor cv181x --tolerance 0.85,0.45`; knows BF16 needs no table; explains gates are one-image smoke tests |
| LO7 | Interpret compiled artifacts (calibration table, `tensor_info` qscales/layers) and compare size/accuracy across ONNX FP32, ORT static INT8, INT8 cvimodel, BF16 | Lesson 1 §5–6 and Session 1 slides 15, 18, 19 (introduced); Lesson 2 §3–4 and Session 2 lab (primary); Demo 1 §5–6; Exercise 2; Quiz A7, A8, C2 | qscale = T/127; fused groups use MaxPool scales; output cast fp32; 3.80×, 1.94×, 1.96× ratios and −0.05 pp |
| LO8 | Plan Week 10 on-board validation with the `cviruntime` C API and distinguish simulator/compiler from board results | Session 1 preview: Lesson 1 §7.3, slides 24, 26; primary: Lesson 2 §5.2, Session 2 slide 21; Exercise 3 Task 4; Quiz B5 (A9 secondary) | Names `CVI_NN_RegisterModel` → `CVI_NN_GetInputOutputTensors` → `CVI_NN_Forward` → `CVI_NN_CleanupModel`; states normalized input contract; refuses to call simulator timing latency |

A student who only runs a demo has not met the objectives. Ask them to interpret a
qscale, a gate, a size ratio, and a failure from evidence.

---

## 3. Session 1 plan (105 minutes) — Why an NPU needs a compiler

| Time | Section | Content | Instructor action | Materials / slides |
|---|---|---|---|---|
| 0:00–0:07 | 1. Welcome & roadmap | Week 8 → Week 9 → Week 10; takeaway; what a compiler is for | Show pipeline; read takeaway twice; state that no board is used today | Slides 1–4 |
| 0:07–0:20 | 2. Why compile; lowering; support | High-level graph vs NPU; compiler responsibilities; TinyCNN lowering (10 nodes, 5 op types, fused ReLU); Checkpoint 1; operator support, CPU fallback, static shapes; pipeline diagram | Derive the gap; walk lowering diagram; run Checkpoint 1; correct answers; stress static shapes and fallback | Slides 5–8; `compiler-lowering.svg`, `tpu-mlir-pipeline.svg` |
| 0:20–0:47 | 3. Transform, calibrate, deploy | `model_transform` flags; preprocessing arithmetic and wrong-scale evidence; Checkpoint 2; shapes/pixel format/7-7 gate; calibration folder and MLIR preprocessing; symmetric INT8 and KL clipping; TinyCNN cali table; Checkpoint 3 (logits qscale); `model_deploy` gates | Work the mean/scale derivation live; run Checkpoint 2; read table rows and run Checkpoint 3 at 0:42; show INT8 gate metrics 0.999923/0.982147; state gate ≠ accuracy | Slides 9–16 |
| 0:47–0:57 | Break | — | — | — |
| 0:57–1:19 | 4. Artifacts, size, BF16, toolchain | Artifact roles; `tensor_info` layers/qscales/fused groups/fp32 output; size accounting 425,503 → 111,984; BF16 217,624; Docker + venv and three traps | Have students match qscales to calibration rows; compute ratios; demonstrate `[all]`/venv/DNS traps | Slides 17–21; `size_comparison.png` |
| 1:19–1:39 | 5. Failure modes, checkpoint, runtime preview, misconceptions | Five verified failure modes; Checkpoint 4 diagnosis; `cviruntime` call sequence and input contract; five misconceptions | Reveal diagnoses with evidence; read C API order; correct the 1.94/1.96 ratio; explicitly mark board steps unexecuted | Slides 22–25 |
| 1:39–1:45 | 6. Wrap-up & homework | Verified vs unverified table; Exercise 1; bring Week 8 ONNX/calibration images; Session 2 preview; exit ticket | Separate verified compiler/simulator results from board work; assign Exercise 1 | Slide 26 |

### Session 1 teaching notes

- **Begin with the mismatch, not the tool.** The NPU does not execute ONNX or Python; a
  compiler decides lowering, fusion, precision, memory, and commands. Ask students to
  name two things the NPU cannot do with an ONNX file before showing the table.
- **Make fusion concrete.** TinyCNN's 10 ONNX nodes include 3 `Relu`; `tinycnn.mlir` has
  no `top.Relu`. `Conv`/`MatMul` carry `do_relu = true`. This is a good place to show
  that the compiled graph is not a one-to-one translation.
- **Spend time on the arithmetic.** The `(p − 33.3285) × 0.012728233` derivation is the
  most error-prone step. Have students compute `33.3285 = 0.1307 × 255` and
  `0.012728233 = 1/(255 × 0.3081)` before revealing. The wrong-scale evidence (input
  threshold 17,415.73, qscale 137.13) is memorable.
- **Calibration thresholds are not always max-abs.** KL/auto-tune clips outliers: ReLU1
  threshold 4.4593589 < observed max 4.8708630; MaxPool1 4.5794709 < 4.8708630; ReLU2
  7.3118972 < 8.5543261. Symmetric means zero point 0, not that T equals max.
- **Gates are smoke tests.** The tolerance pair `0.85,0.45` gates cosine and Euclidean
  similarity; SQNR 35.12 dB is printed but not gated. Gate 1 compares one test input;
  Gate 2 compares the packed model with the TPU output and is exact. Passing does not
  prove held-out accuracy (see noise-calibration 97.35%).
- **Sizes:** `425,503 / 111,984 = 3.7997` (3.80×); `217,624 / 111,984 = 1.9433` (1.94×
  larger than INT8); `425,503 / 217,624 = 1.9552` (1.96× smaller than FP32 ONNX);
  ORT static QDQ 116,881 B is 4,897 B larger than the cvimodel; the cvimodel is 6,118 B
  larger than raw INT8 weights. Correct the "BF16 1.96× larger than INT8" slip.
- **Toolchain traps:** `tpu_mlir[all]` pulls paddlepaddle 2.5.0 / paddle2onnx 1.0.8; the
  venv must be activated so `model_transform.py` is on `PATH` and helper subprocesses
  (`tpuc-opt`, `model_tool`, `npz_tool.py`) use the right Python—otherwise you see
  `model_transform.py: command not found` or an `npz_tool.py` import error; container
  pip DNS failures are fixed with `--network host` on Linux.

---

## 4. Session 2 plan (105 minutes) — Lab: compile TinyCNN and validate

| Time | Section | Content | Instructor action | Materials / slides |
|---|---|---|---|---|
| 0:00–0:08 | 1. Welcome & reference results | Lab goals; four commands; verified table; simulator vs board; two run modes | Read takeaway; show target table; state no board | Slides 1–3 |
| 0:08–0:25 | 2. Part A — setup, transform, calibration | Inputs; Docker/archive modes; run `model_transform`; 7/7 PASSED; inspect MLIR; preprocessing checkpoint; run calibration (100/120) and read the table | Run Demo 2 live (or read logs); verify MLIR mean/scale; have students compute range and constant origins; point out MLIR-derived preprocessing | Slides 4–8; Demo 2; `preprocessing_histogram.png`, `calib_grid.png` |
| 0:25–0:48 | 3. Part B — deploy, artifacts, gates | Run INT8 deploy (gates, 111,984 B); inspect `tensor_info`; BF16 217,624 B; gates explanation; qscale checkpoint; inventory | Show cali table and tensor list side by side; run qscale checkpoint; check sizes; point out fp32 output cast; break at 0:48 | Slides 9–14; Demo 2; logs |
| 0:48–0:58 | Break | — | — | — |
| 0:58–1:15 | 4. Simulator evaluation and interpretation | 2,000-image procedure and results (97.80/97.75/97.75); extra error indices; single-image logits; preprocessing ablation 99.5% vs 94.5%; verified vs not verified; size chart | Show eval log; compute −0.05 pp; explain subset difference from Week 8; emphasize no board latency | Slides 15–18; `size_comparison.png` |
| 1:15–1:39 | 5. Failure clinic, Week 10 plan, assignment, exercises | Scale/processor/`.JPG` evidence; noise calibration 97.35%; unsupported ops and accuracy remedies; Week 10 C API plan; 20-point assignment rubric; exercise clinic | Walk diagnostics logs; ask students to explain each evidence line; brief assignment and rubric; take questions | Slides 19–23; diagnostics logs; `assignment/`, `exercises/` |
| 1:39–1:45 | 6. Wrap-up & exit ticket | Summary; exit ticket; Week 10 preview | Collect exit tickets; preview board bring-up | Slide 24 |

### Session 2 teaching notes

- **The demo must be live when Docker is available.** Run Demo 2 so students see the
  venv activation, the four commands, and the gate lines. If Docker is unavailable, use
  the archived logs and explicitly say the archived verified run is being inspected.
- **Input contract check first.** `test_0.png` → `tinycnn_in_f32.npz`:
  `mean = 33.3285`, `scale = 0.012728233`, range −0.4242129..2.8214865. If a student's
  in_f32 range is different, stop and fix preprocessing before calibration.
- **Calibration:** 100 of 120 images, table 796 B, 8 ops. The calibration folder is 120
  raw 28×28 grayscale PNGs (pixel range 0..255). `run_calibration` uses the MLIR
  preprocessing.
- **Deploy:** show `processor-assign chip=cv181x mode=INT8`, `asymmetric=False`, gate 1
  (cos 0.999923, euc 0.982147, SQNR 35.12 dB), gate 2 (EQUAL). The resulting cvimodel is
  111,984 B with platform `cv181x`. BF16 is 217,624 B; gates 0.999997 / 0.995985.
- **Interpret `tensor_info`:** 13 rows; 5 ignored packed rows; 8 runtime tensors (7 int8
  + 1 fp32 output). Fused groups use MaxPool scales 0.036059 and 0.067357; classifier
  0.172265; logits int8 0.151569; final cast fp32 1.0.
- **Simulator evaluation:** 2,000 MNIST test indices 0–1999, batch 1, normalized; FP32
  1,956/2,000 = 97.80%; INT8 1,955/2,000 = 97.75%; BF16 1,955/2,000 = 97.75%. Extra
  errors: index 950 (INT8), 1364 (BF16). Do not compare with Week 8's 10,000-image
  98.49% without naming the subset difference.
- **Ablation:** normalized 199/200 = 99.5% vs raw 189/200 = 94.5% on the first 200
  images. The cvimodel expects the normalized tensor. On-board: normalize in host code
  or rebuild with fused preprocessing.
- **Failure clinic evidence:** wrong scale 78.5655 → input threshold 17,415.73, qscale
  137.13; wrong processor cv183x → 111,720 B, header cv183x; noise calibration → gates
  pass but accuracy 97.35% (−0.40 pp vs 97.75%, −0.45 pp vs FP32); uppercase `.JPG`
  test input → `AssertionError`; calibration folder loader is case-insensitive. Never
  fix accuracy by lowering tolerance.
- **Board boundary:** Week 9 has no on-board latency, FPS, memory, camera, or soak data.
  The `cviruntime` preview is a plan, not a measurement.

---

## 5. Core content and worked examples

### 5.1 The pipeline and artifacts

```text
ONNX (FP32) --model_transform.py--> tinycnn.mlir + tinycnn_in_f32.npz + tinycnn_top.npz
tinycnn.mlir --run_calibration.py (image folder)--> tinycnn_cali_table
tinycnn.mlir + cali table --model_deploy.py --quantize INT8 --processor cv181x--> cvimodel + tensor_info
tinycnn.mlir --model_deploy.py --quantize BF16 --processor cv181x--> BF16 cvimodel (no calibration table)
cvimodel --Week 10 cviruntime--> SG2002 NPU
```

| Artifact | Content | Reading it |
|---|---|---|
| `tinycnn.mlir` | FP32 top MLIR: `top.Input` (mean/scale/gray/nchw), fused `top.Conv` (`do_relu=true`), `top.MaxPool`, `top.Reshape`, `top.MatMul`, `module.FLOPs = 2,290,698` | 4,160 B; confirms preprocessing and static shapes |
| `tinycnn_cali_table` | 8 rows: threshold, min, max; header KL, 2048 bins, 100 samples, tune 5 | 796 B; qscale = T/127 |
| `tinycnn_cv181x_int8_tensor_info.txt` | 13 rows: 8 runtime + 5 ignored packed; tensor, shape, qtype, qscale | 1,164 B; coverage and integer flow |
| `tinycnn_cv181x_int8.cvimodel` | Binary: weights, biases, cmdbuf, I/O metadata, platform `cv181x` | 111,984 B; loaded by `cviruntime` |
| `tinycnn_in_f32.npz` / `tinycnn_top.npz` | Preprocessed `test_0.png` (3,400 B) / FP32 reference activations (106,182 B) | Used by transform validation and deploy gates |

### 5.2 Preprocessing conversions

TPU-MLIR: `y = (pixel − mean) × scale`, where `scale` is a multiplier. For
`(p/255 − m)/s`, use `mean_px = 255m`, `scale = 1/(255s)`.

- MNIST: `m = 0.1307`, `s = 0.3081` → mean `33.3285`, scale `1/78.5655 = 0.012728233`.
  - `p=0`: `(0 − 33.3285) × 0.012728233 = −0.4242129`
  - `p=128`: `(128 − 33.3285) × 0.012728233 = 94.6715 × 0.012728233 = 1.2050009`
  - `p=255`: `(255 − 33.3285) × 0.012728233 = 221.6715 × 0.012728233 = 2.8214865`
- Wrong divisor as multiplier: `(255 − 33.3285) × 78.5655 = 17,415.73`; qscale
  `17,415.73/127 = 137.13`.
- Practice conversion: `(p/255 − 0.5)/0.5` → mean 127.5, scale 0.007843137;
  `(p/255 − 0.485)/0.229` → mean 123.675, scale 0.01712475 per channel.

### 5.3 Symmetric INT8 and calibration

For symmetric signed INT8 (`qmin = −128`, `qmax = 127`, zero point 0):
`qscale = T / 127`; `q = clamp(round(x/qscale), −128, 127)`; `x_hat = q × qscale`.
`T` is chosen by KL histogram (2048 bins) plus auto-tune across 5 images. Outlier
clipping means `T` can be below observed max.

TinyCNN table values: input T 2.8214865 → qscale 0.022216; ReLU1 T 4.4593589 →
0.035113; MaxPool1 T 4.5794709 → 0.036059; ReLU2 T 7.3118972 → 0.057574; MaxPool2 /
Flatten T 8.5543261 → 0.067357; classifier ReLU T 21.8776302 → 0.172265; logits T
19.2492561 → 0.151569.

Worked size calculation: `217,624 / 111,984 = 1.9433`; `425,503 / 217,624 = 1.9552`;
`425,503 / 111,984 = 3.7997`; `116,881 − 111,984 = 4,897`; `111,984 − 105,866 = 6,118`.
Percentages: INT8 is 73.68% smaller than FP32 ONNX; BF16 is 94.33% larger than INT8;
the cvimodel is 4,897 B (4.19%) smaller than the ORT static QDQ file.

Worked accuracy calculation (2,000 images): `1,956/2,000 = 97.80%`;
`1,955/2,000 = 97.75%`; delta `(1,955 − 1,956)/2,000 × 100 = −0.05 pp` (one image).
First 200 ablation: `199/200 = 99.5%`; `189/200 = 94.5%`; drop 5.0 pp (10 images).

### 5.4 Failure evidence (secondary experiments, verified)

| Experiment | Evidence | Lesson |
|---|---|---|
| `--scale 78.5655` | in_f32 range −2,618.47..17,415.73; cali input T 17,415.7324; qscale 137.131751 | Multiplier vs divisor; check input range |
| `--processor cv183x` | Build succeeds, gates pass, 111,720 B, platform `cv183x` | Valid but wrong chip; check platform/header |
| 100 random-noise calibration PNGs | Gates pass, 111,984 B, 2,000-image accuracy 97.35% (1,947); thresholds logits 9.014 vs 19.249, classifier 12.831 vs 21.878 | Calibration data must match distribution |
| `--test_input test_0.JPG` | `AssertionError` at `assert file.endswith('.npy')` in `model_validate` | Uppercase `.JPG` not in test-input whitelist; calibration folder is case-insensitive |

---

## 6. Demo and lab specification

### 6.1 Files

| File | Purpose |
|---|---|
| `demos/week09_support.py` | Preprocessing math; calibration/tensor-info/MLIR parsers; image-set summary; artifact inventory; optional Docker rebuild helper |
| `demos/week09_demo_1_onnx_to_mlir_artifacts.ipynb` | Host demo: ONNX audit, preprocessing check and wrong-scale arithmetic, calibration set review, cali table + tensor_info interpretation, size/accuracy tables, figures; ~1–3 s headless (measured 1.3 s) |
| `demos/week09_demo_2_tpu_mlir_lab.ipynb` | Lab notebook: documents the four commands, re-runs them in Docker when `W09_TPU_ENV` is set and the image exists, compares sizes/gates/thresholds with the archive, reads simulator results; ~8–20 s with Docker (measured 7.6 s headless), ~1–2 s without |
| `demos/eval_simulator_2000.py` | Standalone simulator evaluation loop; run inside the container with a 2,000-image batch |
| `demos/artifacts/tpu_mlir/` | Verified artifacts, calib PNGs, logs, results JSON, diagnostics |
| `demos/artifacts/figures/` | `preprocessing_histogram.png`, `calib_grid.png`, `size_comparison.png` |

### 6.2 Demo 1 flow

1. Locate `demos/week09_support.py` and load canonical results JSON.
2. ONNX audit: `onnx.checker.check_model`, 10 nodes, 5 op types, shapes, initializer
   bytes 423,464, file 425,503 (+2,039 B metadata), params 105,866.
3. Preprocessing: derive mean/scale, apply to `test_0.png`, compare with
   `tinycnn_in_f32.npz` (0.0 max diff), compute wrong-scale range, parse MLIR
   `top.Input`, plot histograms.
4. Calibration set: 120 PNGs, 28×28, mode L, range 0..255, mean pixel ~32.06; table
   header 100 samples, KL, 2048 bins, tune 5; plot first 12 images.
5. Calibration table + tensor info: print 8 rows with qscales; identify clipped rows;
   print 13 rows, runtime 8, ignored 5; match qscales to table ops; explain fused
   groups and fp32 output.
6. Size/accuracy tables: compute ratios and overheads; compare Week 9 2,000-image
   simulator accuracy with Week 8 full-10k reference; plot size chart.
7. Simulator evaluation section: procedure, counts, mismatches, single-image logits,
   ablation, caveats.

### 6.3 Demo 2 flow

1. Detect Docker image `sophgo/tpuc_dev:v3.4`, `W09_TPU_ENV`, and `W09_RUN_DOCKER`
   (`auto` default; `0` skips; `1` requires).
2. Inventory inputs and sizes; verify `calib/` and `test_0.png`.
3. If enabled, call `w9.run_docker_pipeline(tpu_env)`: mounts venv read-only at
   `/workspace/tpu_env`, work dir at `/workspace/work`, runs the four commands plus a
   one-image inference script, captures logs in a temp dir, returns sanitized summary;
   writes `demos/artifacts/tpu_mlir/rerun_check.json`.
4. Check: 7 compared/7 passed/2 equal/5 close; cali table thresholds match archive;
   sizes 111,984 / 217,624 / 796 / 4,160 match; gate lines; single-image argmax 7 and
   max diffs 0.203 (INT8) / 0.056 (BF16).
5. Read artifacts: cali table, runtime rows, cvimodel platform `cv181x`.
6. Display archived simulator evaluation (97.80 / 97.75 / 97.75; ablation 99.5 vs 94.5;
   extra errors 950 / 1364); state no on-board execution.

**Independent rebuild verified:** 2026-12-30 with the same image/venv reproduced 7/7
layers, identical calibration thresholds, identical cvimodel sizes (111,984 / 217,624),
and matching single-image outputs. Rebuilt cvimodel binaries differ byte-for-byte
because a build timestamp is embedded; compare sizes, gates, tensor lists, and accuracy.

### 6.4 Simulator evaluation procedure and reference results

Procedure: MNIST test indices 0–1999 (2,000 images), `ToTensor` +
`Normalize((0.1307,), (0.3081,))`, batch 1; inside the container, call
`tpu_mlir.python.tools.model_runner.model_inference({"input": x}, cvimodel)` per
image; take the last output (`logits_Gemm_f32`) and argmax. FP32 PyTorch TinyCNN and
ONNX Runtime agree on all 2,000 predictions.

| Model | Correct | Accuracy |
|---|---:|---:|
| FP32 PyTorch | 1,956 / 2,000 | 97.80% |
| INT8 cvimodel | 1,955 / 2,000 | 97.75% |
| BF16 cvimodel | 1,955 / 2,000 | 97.75% |
| INT8, first 200, normalized | 199 / 200 | 99.5% |
| INT8, first 200, raw 0..255 | 189 / 200 | 94.5% |

Single image `test_0.png` (label 7): FP32 logits class 7 = 12.6185, INT8 12.4375,
BF16 12.5625; all argmax 7; max abs logit diff vs FP32 0.203 (INT8) and 0.056 (BF16).
Extra errors vs FP32: INT8 index 950, BF16 index 1364; INT8 vs BF16 differ on 2
predictions. The 2,000-image FP32 accuracy (97.80%) is not the Week 8 full-10k 98.49%.

### 6.5 Troubleshooting

| Symptom | Likely cause | Fix |
|---|---|---|
| `model_transform.py: command not found`, or `npz_tool.py` fails with `ModuleNotFoundError: No module named 'tpu_mlir.python'` | TPU-MLIR venv not activated (`bin/` not on PATH) or wrong Python for helper subprocesses | `source ../tpu_env/bin/activate` |
| `tpu_mlir[all]` install fails | Pulls paddlepaddle/paddle2onnx | `pip install tpu_mlir[onnx]==1.28.1 psutil` + CPU torch |
| pip cannot resolve hosts in container | Network/DNS isolation | `docker run --network host` (Linux) |
| `AssertionError` with `.JPG` test image | Uppercase extension not in test-input whitelist | Rename lowercase `.jpg`/`.png` or pass `.npz` |
| Cali input threshold ~17,000 | `--scale 78.5655` divisor used as multiplier | `--scale 0.012728233`; verify in_f32 range |
| Build succeeds, wrong platform in header | Wrong `--processor` (for example cv183x) | `--processor cv181x`; check header |
| Gates pass but accuracy low | Calibration domain/preprocessing mismatch | Representative calibration images; check normalized input; held-out eval |
| `run_calibration` dataset error | Wrong path or unsupported file type | Point to image folder; verify files count/extension |
| Accuracy differs from module | Different test subset/calibration/preprocessing | Use 2,000-image subset, same normalization and calibration set |

---

## 7. Exercises (specification)

| Exercise | Goal | Time | Deliverable |
|---|---|---|---|
| 1 — ONNX operator audit and preprocessing | Audit ops/shapes/bytes, map ONNX ops to MLIR, assess compatibility risk, derive/verify mean/scale, explain static shape and normalized-input contract | 25 min | Completed TODOs and written answers |
| 2 — Calibration, tensor info, size/accuracy | Parse cali table, compute qscales, match tensor_info layers/qscales, compute size ratios/overheads, analyze 2,000-image results and ablation | 30 min | Completed TODOs and written answers |
| 3 — Commands and fault diagnosis | Assemble four commands, spot wrong flags, fill 8-scenario diagnosis table, order `cviruntime` calls, explain preprocessing contract | 25 min | Completed command lists, table, answers |

Solutions in `exercises/solutions/` are fully executed; student notebooks have zero
outputs and no answers. Key self-check values are in `exercises/README.md`.

---

## 8. Assessment summary

- **Quiz (30 points, 30 min, individual, closed-book):** Part A 10 MCQ × 1,
  Part B 5 short answer × 2, Part C 2 applied/calculation × 5. Covers pipeline order,
  flags/processor, mean/scale, calibration, artifacts, size/accuracy deltas, simulator
  vs board. Answer key includes reasoning, LO map, marking guidance.
- **Assignment (20 points): "Compile and validate an INT8 cvimodel package."** Use
  TinyCNN or an approved Week 8 package. Submit model, calibration image folder, four
  commands and logs, artifacts, 2,000-image simulator accuracy vs FP32, artifact
  interpretation, failure-mode analysis, 400–600 word report with "Tools used"
  disclosure and self-check.
- **Rubric (20):** package completeness & reproducibility 4; `model_transform` &
  validation 4; calibration design 3; deploy & artifact interpretation 4; simulator
  evaluation & honest reporting 3; failure analysis & report 2.
- **Evidence map:** LO1–LO5 via Session 1, Exercises 1/3, quiz A/B/C; LO6–LO8 via
  Session 2 lab, Exercise 2/3, quiz, assignment.

---

## 9. Bridge to Week 10 and the LicheeRV Nano final project

Week 9 ends with a validated `cvimodel` and a precise input contract: normalized
float32 `(1, 1, 28, 28)` matching `(p/255 − 0.1307)/0.3081`, and simulator predictions
that match FP32 within 0.05 pp on 2,000 images. Week 10 copies
`tinycnn_cv181x_int8.cvimodel` to the LicheeRV Nano and runs:

```text
CVI_NN_RegisterModel -> CVI_NN_GetInputOutputTensors -> fill normalized input
-> CVI_NN_Forward -> read 10 fp32 logits -> CVI_NN_CleanupModel
```

Then it measures parity on `test_0.png`, median/p95 latency, FPS, memory, camera
preprocessing parity, and stability. Only then can the course claim on-board
performance. The capstone in Week 12 reuses the same pipeline with a custom model:
collect data → train/export ONNX → TPU-MLIR calibration and deploy → `cviruntime`
application → honest benchmark.

---

## 10. Source list

See `references.md` for the full annotated list. Core sources used in this guide:

- Sophgo TPU-MLIR repository and the CV18xx Appx.02 guide — pipeline commands,
  preprocessing formula, calibration guidance, BF16/INT8 support, tolerance example.
- TPU-MLIR calibration chapter — KL/auto-tune threshold method, 2048-bin histograms,
  calibration data screening, `tpuc_dev:v3.4`.
- `cviruntime` repository, `cviruntime.h`, and the CVITEK TPU SDK development manual —
  `CVI_NN_*` API signatures and tensor structure.
- Seeed reCamera FastDepth deployment guide — SG2002/CV181x workflow with
  `model_transform`, 500-image calibration, `--processor cv181x`, tolerance `0.85,0.45`.
- Sipeed LicheeRV Nano wiki and Sophgo SG2002 TRM/datasheet — SG2002 hardware facts
  (1 TOPS INT8 NPU, 256 MiB shared memory).
- ONNX documentation (`QuantizeLinear`, checker), Jacob et al. (2018), and
  Krishnamoorthi (2018) — quantization background and round-to-nearest-even semantics.
- Docker documentation (bind mounts, host networking) — toolchain isolation and DNS
  workaround.
