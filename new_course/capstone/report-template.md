# Technical Report Template — Capstone Final Submission

**Instructions.** Replace every `<...>` placeholder with your content. Target
**1,500–2,500 words** excluding tables, references, and code. Every table and
figure caption must state its evidence level (`BOARD-VERIFIED`, `SIMULATOR (not
board)`, or `HOST-SIMULATED`). Numbers must match `benchmark/benchmark_log.csv` and
`benchmark/benchmark_summary.json`. Delete the guidance notes before submitting.

---

# <Project title>: <one-line description>

**Author(s):** <name(s)> · **Date:** <YYYY-MM-DD> · **Board revision / core:** <…> ·
**Runtime / model hash:** <…>

## Abstract

<150–200 words: the problem, the approach (camera → preprocessing → INT8 `.cvimodel`
on SG2002 → postprocessing → output), the key results with evidence levels, and the
main limitation. Do not include numbers that are not supported in the body.>

## 1. Problem, user, and requirements

- **Problem:** <one concrete task and why it matters.>
- **User / operator:** <who uses the output or action.>
- **Input:** <camera, resolution, channels, conditions.>
- **Output / action:** <label, overlay, alert, or actuation; failure behaviour.>
- **Success metric:** <metric + split + condition, e.g. "≥ 90% accuracy on a
  600-image held-out test set and median end-to-end latency ≤ 33.3 ms on the board at
  batch 1".>
- **Constraints:** <board revision, memory/latency budget, data collection, time.>
- **Non-goals:** <what you explicitly did not build.>
- **Baseline:** <FP32 model, split, measured metric.>

## 2. Dataset and preprocessing

<Describe collection, consent/privacy, license, classes, counts, split rule and
sizes, label rules, and known biases. Summarize the dataset card here; attach the
full card as Appendix A.>

| Split | Images | Notes |
|---|---:|---|
| Train | <n> | <…> |
| Validation | <n> | <…> |
| Test (held out) | <n> | <never used for calibration or tuning> |

<Preprocessing contract: resize interpolation, channel order, normalization
mean/scale, dtype/layout. State that the test split was untouched.>

## 3. Model and training

<Architecture, parameter count, input/output contract, framework versions (PyTorch
<ver>, torchvision <ver>), training recipe (optimizer, learning rate, epochs, batch
size, seed), augmentation, and evaluation protocol. If fine-tuned from a pretrained
model, name it and its license. Summarize the model card here; attach as Appendix B.>

<Parameter and size arithmetic: parameters × bytes/parameter (FP32 = 4,
INT8 = 1); file sizes in bytes and decimal MB.>

## 4. Optimization and compilation

<Summarize the calibration record (Appendix C) and conversion log (Appendix D):
ONNX export (opset 17, batch 1, names/shapes), `onnx.checker`, PyTorch vs ONNX
Runtime max absolute difference, calibration count/split/seed/preprocessing, TPU-MLIR
commands and versions, `--processor cv181x`, INT8 (BF16 if used), tolerance, and
`.cvimodel` size/hash. List tensor info: input/output names, shapes, formats, qscale
and zero_point where reported. Record unsupported operators, CPU fallbacks, and
workarounds.>

## 5. Deployment and integration

<Describe the six-stage integration contract and where each stage ran (board or
host-simulated):

| Stage | Implementation (board / host) | Check | Result |
|---|---|---|---|
| Capture | <…> | Frame decodes; shape/format | <pass/fail> |
| Preprocess | <…> | Parity max abs diff ≤ 1e-5; negative control fails | <value / pass> |
| Load model | <cviruntime / ONNX Runtime> | Names, shapes, formats | <…> |
| Inference | <…> | Finite outputs; protocol complete | <…> |
| Postprocess | <…> | Label/box valid; threshold applied | <…> |
| Output/action | <…> | Output logged; evidence tag | <…> |

State the verified preprocessing parity value and why label agreement is not parity.
Describe the fallback/output behaviour (e.g., low-confidence review) and any
board-specific findings (camera format, rotation, light).>

## 6. Benchmark results

**Protocol.** Warm-up <n> runs (excluded); timed <n> runs; batch 1; one fixed input;
device <board revision/core>, runtime <versions>, threads <settings>; percentile
method <linear interpolation>; evidence tags per table.

### 6.1 Accuracy

| Model | Evidence level | Split (images) | Correct | Metric | Value |
|---|---|---|---:|---|---:|
| <FP32 baseline> | <HOST-SIMULATED / SIMULATOR / BOARD-VERIFIED> | <split, n> | <…> | <accuracy / mAP@0.5> | <…%> |
| <INT8 `.cvimodel`> | <…> | <same split, n> | <…> | <…> | <…%> |

Accuracy delta: **<±x.xx> percentage points** (relative <±x.xx>%); one image on
<n> images = <x.xx> pp. <State per-class results or failure examples if useful.>

### 6.2 Latency and throughput

| Metric | Inference latency (ms) | End-to-end latency (ms) |
|---|---:|---:|
| Mean | <…> | <…> |
| P50 | <…> | <…> |
| P95 | <…> | <…> |
| P99 | <…> | <…> |
| Min / max | <…> / <…> | <…> / <…> |
| FPS from mean | <…> | <…> |

<Compare with the frame budget: 30 FPS = 33.3 ms (or your target). State which
statistics fit and which tail statistics exceed the budget. State evidence level.>

### 6.3 Memory and thermal

- **Peak RSS:** min <…> MiB, mean <…> MiB, max <…> MiB; max is <…>% of 256 MiB
  (vendor label "256 MB").
- **SoC temperature:** start <…> °C, end <…> °C, max <…> °C, mean <…> °C; rise
  <±…> °C over a <n>-minute soak; plateau/throttling: <…>.
- **Evidence level:** <BOARD-VERIFIED / HOST-SIMULATED>; include board revision,
  core, runtime, and model hash.

## 7. Limitations and threats to validity

<At least four specific limitations, each with a mitigation or next measurement.
Examples: small test set; one camera/lighting condition; simulator-only or
host-only evidence; short soak; class imbalance; beta PCB 70405 at 0.5 TOPS; no
enclosure effects; threshold chosen on validation only; out-of-distribution
behaviour unknown. State who is affected by an error and what is out of scope.>

## 8. Lessons learned and next steps

<What worked, what failed, what you would change. Describe your 30-day next-step
plan: one direction (TinyML/microcontrollers, advanced NPU/RISC-V,
MLOps/monitoring, or efficient generative AI at the edge), one measurable outcome,
and the first experiment. If publishing is planned, state that approval and the
consent/privacy/license checks are required.>

## 9. Tools used

<List every AI assistant/code generator (name and what it was used for), libraries
and versions, datasets with source and license, external code/snippets with links
and licenses, and what you verified yourself. Example format in the assignment §7.>

```text
Tools used
- <AI assistant / tool> (name): <what it helped with; what you wrote/tested yourself>.
- Libraries: <name + version>, ...
- Datasets: <name, source, license>.
- External code: <link, license, what was reused>.
```

## 10. References

<Numbered list with authors/title/year/link or DOI; include dataset and model
licenses. Use the course `references.md` style.>

## Appendices (linked files or included sections)

- **Appendix A — Dataset card** (`dataset-card.md`)
- **Appendix B — Model card** (`model-card.md`)
- **Appendix C — Calibration record** (`calibration-record.md`)
- **Appendix D — Conversion log** (`conversion-log.md`)
- **Appendix E — Benchmark log and summary** (`benchmark_log.csv`,
  `benchmark_summary.json`)
- **Appendix F — Source code** (`src/`, `README.md`)

---

## Pre-submission report checklist

- [ ] 1,500–2,500 words excluding tables, references, and code.
- [ ] Every table/figure caption states the evidence level.
- [ ] Accuracy delta is in percentage points and matches the log.
- [ ] Latency table includes mean, P50, P95, P99 and protocol (warm-up, n, batch 1,
      device/runtime/threads, inference vs end-to-end).
- [ ] Memory/thermal include units, soak duration, and the share of 256 MiB.
- [ ] Numbers match `benchmark_log.csv` and `benchmark_summary.json`.
- [ ] Limitations are specific with mitigations/next measurements.
- [ ] Tools used disclosure is present and specific.
- [ ] No test-split data was used for training, calibration, or tuning.
- [ ] References and licenses are present.
