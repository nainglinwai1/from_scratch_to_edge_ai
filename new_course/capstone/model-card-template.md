# Model Card Template — Capstone

**Instructions.** Follow the model-card structure of Mitchell et al. (2019) and add
the course's deployment fields. Replace `<...>`; keep it concise (1–2 pages). Every
metric must state its dataset, split size, and evidence level. Do not delete the
"Out of scope" or "Ethical considerations" sections; write "not assessed" only if
that is true and explain why.

---

# Model Card: <model name and version>

**Version / artifact hash:** <sha256 of `model.cvimodel` and `model.onnx`> ·
**Date:** <YYYY-MM-DD> · **Owner:** <name/team>

## 1. Model details

- **Architecture:** <family and structure, e.g. small CNN classifier; YOLO-n detector>;
  <parameter count> parameters.
- **Input:** <tensor name, shape, dtype, preprocessing (resize, channel order,
  /255, mean/std), source (camera model/resolution)>.
- **Output:** <tensor name, shape, dtype, postprocessing (softmax, threshold,
  top-k, NMS), label map>.
- **Artifacts:**
  - `model.onnx`: <bytes> B, opset <17>, batch <1>.
  - `model.cvimodel`: <bytes> B, INT8 (or BF16), compiled with TPU-MLIR
    `--processor cv181x`, <TPU-MLIR version>.
- **Runtime:** `cviruntime` <version> on LicheeRV Nano / SG2002 (<board revision>,
  <core>); training framework <PyTorch version>.
- **License:** <license of weights/code or "course project, not for redistribution
  without approval">.

## 2. Intended use

- **Primary use:** <task, user, environment, e.g. "suggest a material class at one
  sorting table; operator confirms">.
- **Out of scope:** <at least three: other environments, other object classes,
  safety-critical decisions, unattended operation, ...>.
- **Users:** <who operates/reads the output; training required>.
- **Human oversight:** <how the operator can accept/reject; low-confidence review
  rule>.

## 3. Factors

- **Relevant factors:** <lighting, camera angle, object size, background, class
  imbalance, occlusion, motion blur, board revision (beta 70405 0.5 TOPS vs 1 TOPS),
  input resolution>.
- **Groups studied / not studied:** <lighting sessions, camera models, users; what
  was not covered>.

## 4. Metrics

| Metric | Evidence level | Dataset / split | Value | Notes |
|---|---|---|---:|---|
| <accuracy / mAP@0.5> | <BOARD-VERIFIED / SIMULATOR / HOST-SIMULATED> | <split, n> | <…%> | <baseline, delta pp> |
| <accuracy / mAP@0.5> | <…> | <same split, n> | <…%> | <INT8 `.cvimodel`, delta pp> |
| Inference latency (mean/P50/P95/P99) | <BOARD-VERIFIED> | <n runs, batch 1> | <… ms> | <protocol> |
| End-to-end latency (mean/P50/P95/P99) | <BOARD-VERIFIED> | <n runs> | <… ms> | <capture→output> |
| Peak RSS | <BOARD-VERIFIED> | <soak> | <… MiB> | <share of 256 MiB> |
| SoC temperature | <BOARD-VERIFIED> | <n-min soak> | <start→end, max> | <throttling> |
| Per-class recall / mAP (optional) | <…> | <split, n> | <…> | <weakest class> |

**Accuracy delta:** <±x.xx> percentage points vs FP32 baseline on <n> images;
one image = <x.xx> pp. **Evidence note:** <state clearly what is not board-verified.>

## 5. Evaluation and training data

- **Training data:** <dataset name, source, license, count, classes, collection
  conditions; summarized in the dataset card>.
- **Calibration data:** <count, from training split, seed/indices, preprocessing,
  match to deployment>.
- **Evaluation data:** <held-out test split, count, conditions; never used for
  training/calibration/tuning>.
- **Data limitations:** <small test set, one lighting condition, class imbalance,
  ...>.

## 6. Quantitative analyses

<Summarize per-class results, confusion matrix highlights, failure cases (for
example: bottle class recall 81% vs paper 91% — replace with your values), and
threshold behaviour. Include one or two concrete failure examples and the evidence
level. Note any slice where performance drops (lighting, angle, class).>

## 7. Ethical considerations

- **Who could be harmed by an error?** <operator, people in frame, downstream
  process; how; severity>.
- **Mitigations:** <human confirmation, low-confidence review, no faces/IDs,
  consent, operator training, restricted use>.
- **Privacy and consent:** <images of people? consent recorded? personal data
  excluded/blurred? storage/retention>.
- **Bias and fairness:** <class imbalance, lighting/skin-tone/object variation not
  represented; what is unknown>.
- **Environmental / resource:** <device power, e-waste, data collection cost>.
- **Publishing:** <nothing published or deployed without approval; checklist
  completed (consent, privacy, licenses, claims, board facts)>.

## 8. Caveats and recommendations

- <Known limitations with mitigations or next measurements.>
- <Recommended operating conditions and a "do not use when..." statement.>
- <Recommended monitoring/recalibration triggers (lighting change, camera change,
  drift).>

## 9. References

<Model paper/template (Mitchell et al., 2019), dataset license, pretrained weights
license, TPU-MLIR and cviruntime versions/docs.>

---

## Checklist

- [ ] Input/output contract and preprocessing match the conversion log and code.
- [ ] Artifact sizes and hashes match `conversion-log.md`.
- [ ] Every metric carries evidence level, split, and n.
- [ ] "Out of scope" has at least three concrete items.
- [ ] "Who could be harmed" is answered specifically.
- [ ] Consent/privacy/license statements are present.
- [ ] Limitations are specific and paired with mitigations.
