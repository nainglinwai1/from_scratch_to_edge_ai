# Case Study: From a Classroom Capstone to a Six-Week Sorting Pilot

**Week 12 — Final Project & Showcase** · **Illustrative composite**

> **Read this first.** An original illustrative composite, not a report of a
> specific organization. Scenario numbers are invented for
> teaching; hardware facts are cited in §6. Verified Week 9 numbers are labelled.

## 1. Scenario and constraints

A community recycling centre runs a manual sorting table where volunteers place
items into three containers: paper, plastic, or returnable bottles. The centre wants
a camera-and-display assistant that suggests a class; the operator keeps the final
decision. There is no server room or reliable Wi-Fi at the table, and images must
not be uploaded to a cloud service.

The target is a LicheeRV Nano class board with an SG2002 system on chip: a 1 TOPS
INT8 neural processing unit (NPU) with BF16 support, and 256 MiB of DDR3 memory
shared with Linux — the vendor writes "256 MB" [1]. The pilot target: suggest a
class for one item with median end-to-end latency at most 40 ms (25 FPS), P99 at
most 60 ms, and at least 85% accuracy on a held-out set collected at the table.

## 2. The classroom prototype

The prototype began as a Week 11–12 capstone: a 640,000-parameter RGB classifier,
96×96 input, three classes, trained on phone-camera frames from the centre. In
classroom terms it looked successful:

- FP32 PyTorch accuracy: **88.33%** on a 120-image held-out set (106/120).
- INT8 `.cvimodel` compiled with TPU-MLIR (`--processor cv181x`), evaluated in the
  TPU simulator: **87.50%** (105/120), a difference of **−0.83 percentage points**
  (illustrative; the verified Week 9 example is 97.75% vs 97.80% on 2,000 images).
- Input frame: 96 × 96 × 3 = 27,648 bytes uint8 (110,592 bytes as float32); 640,000
  INT8 parameters are 640,000 bytes = 0.64 MB of weights.

The report's honest evidence levels exposed what was missing: **no board-verified
accuracy, no board latency, no thermal data, and a 120-image test set** where one
image is 0.83 percentage points.

## 3. What changed for the pilot

**(a) Scope and user.** One user, one table, one action: suggest a class, and show
"review" below 0.90 confidence. Item counting and weight estimation were dropped
and written as non-goals, along with cloud upload, automatic actuation, hazardous
waste, and faces.

**(b) Data and calibration.** The team collected 600 frames at the table over three
sessions with different daylight and overhead lighting: 360 training, 120
validation, 120 test. They drew **180 calibration images from the training split**,
balanced across classes and captured with the deployment camera and lighting. The
calibration record listed the split, seed, class counts, preprocessing, and command;
raw PNGs were stored as an image folder for TPU-MLIR.

**(c) Integration contract.** The six-stage checklist was filled on the board:
capture; preprocess to 96×96 RGB float32; parity check against an independent
reference (max difference 1.9 × 10⁻⁷, with a failing raw 0–255 negative control);
load with `cviruntime`; inference (20 warm-up, 200 timed, batch 1, fixed input);
softmax at threshold 0.90; display output. Tensor information went into the
conversion log: the input was int8, so the input fill was quantized to match the
compiled contract rather than assumed float.

**(d) Board evidence.** The report separated three levels:

| Evidence | Setting | Result |
|---|---|---|
| Accuracy | TPU simulator, 120-image test split | 87.50% (105/120) |
| Accuracy | **Board-verified**, same images through the camera path | **86.67% (104/120)** |
| Latency | Board-verified, 200 timed runs after 20 warm-up | Inference mean 21.8 ms, P99 29.6 ms (45.87 FPS); end-to-end mean 26.4 ms (37.88 FPS), P99 34.8 ms, max 38.1 ms |
| Memory | Board-verified peak RSS | 74 MiB = 28.9% of 256 MiB |
| Thermal | Board-verified, 30-minute soak | 43.0 → 58.5 °C (+15.5 °C); no throttling observed |

Board accuracy was **1.67 pp below FP32** and 0.83 pp below the simulator, with the
gap concentrated in the bottle class (recall 81% vs 91% for paper). Because
low-confidence frames are routed to review, the team reported per-class recall
alongside the headline.

**(e) Documentation and rehearsal.** The package had the seven artifacts: README
with exact commands; model card; dataset card (source, licence, consent, split);
calibration record; conversion log; benchmark report with protocol and labels; Tools
used. The demo rehearsed five beats with a timer and ended its fallback ladder at
static images plus saved logs.

## 4. What the pilot taught

- **Scope to one user and one action.** Dropping item counting kept the work
  finishable and the success metric testable.
- **Board accuracy can differ from simulator accuracy.** The −0.83 pp gap pointed to
  input handling and camera conditions; calling the simulator number "board
  accuracy" would have been wrong.
- **A small test set turns one image into almost a full point.** Report counts and
  per-class recall, and collect more test data before a precise claim.
- **Calibration must match the table.** In-domain training-split images captured
  with the deployment camera made the quantized model useful under the overhead
  lamp.
- **Documentation is part of the product.** The run-sheet, calibration record, and
  evidence labels let a second volunteer reproduce the work and recalibrate.

## 5. Discussion questions and instructor answers

**Q1. Why report 86.67% board accuracy and 87.50% simulator accuracy on the same
images?**
*Instructor answer:* The simulator result explains the compiled model; the board
result proves the device with real input handling. Label them `SIMULATOR (not
board)` and `BOARD-VERIFIED`; the higher number alone hides a gap.

**Q2. What would you change before making a stronger accuracy claim from 120
test images?**
*Instructor answer:* Collect more held-out images across lighting and classes, keep
them untouched for evaluation, and report counts, per-class recall, and uncertainty.

**Q3. Why calibrate with 180 table images instead of the earlier phone images?**
*Instructor answer:* Calibration fixes activation ranges. Images matching deployment
lighting, colour response, and framing give representative ranges; phone images may
shift them. Never calibrate on the test split.

**Q4. A volunteer wants to publish camera frames and accuracy on a public blog.
What must happen first?**
*Instructor answer:* Consent from people shown; privacy review (blur or exclude
faces, names, IDs); licence review; evidence labels and conditions on every number;
recorded board facts; and explicit approval from the centre and the
instructor/Course Director.

**Q5. The pilot's mean end-to-end latency was 26.4 ms, but P99 was 34.8 ms and max
38.1 ms. What should the report say?**
*Instructor answer:* State the targets and every statistic with its protocol: mean,
P95, P99, max over 200 timed runs after warm-up, batch 1, fixed input, board
revision and runtime. Say the mean and P99 fit the 40 ms and 60 ms targets for this
sample, and report the tail; never claim "every frame is under 27 ms."

## 6. Sources

1. Sipeed. *LicheeRV Nano* (Sipeed Wiki, 2026). https://wiki.sipeed.com/hardware/en/lichee/RV_Nano/1_intro.html. Accessed 2026-12-30. — SG2002: 1 TOPS INT8 NPU with BF16, 256 MiB (labelled "256 MB"), 1 GHz RISC-V C906 or Arm Cortex-A53, 700 MHz C906, beta 70405 0.5 TOPS note.
2. Sophgo. *TPU-MLIR Quick Start, Appendix 02: CV18xx Guidance* (2026). https://github.com/sophgo/tpu-mlir/blob/master/docs/quick_start/source_en/Appx.02_cv18xx_guide.rst. Accessed 2026-12-30. — ONNX → MLIR → INT8 → `.cvimodel`, calibration, `--processor cv181x`.
3. Sophgo. *cviruntime* (GitHub repository, 2026). https://github.com/sophgo/cviruntime. Accessed 2026-12-30. — Runtime API (`CVI_NN_*`) and tensor metadata.
4. Mitchell, M., et al. *Model Cards for Model Reporting* (2019). https://arxiv.org/abs/1810.03993. Accessed 2026-12-30. — Model-card fields.
5. Gebru, T., et al. *Datasheets for Datasets* (2021). https://arxiv.org/abs/1803.09010. Accessed 2026-12-30. — Dataset-card fields.
6. NIST. *AI Risk Management Framework (AI RMF 1.0)* (2023). https://doi.org/10.6028/NIST.AI.100-1. Accessed 2026-12-30. — Risk framing for limitations and affected users.

*Scenario numbers are invented for this case study. The verified Week 9 run is in
the module lessons: TinyCNN FP32 ONNX 425,503 B → INT8 `.cvimodel` 111,984 B; TPU
simulator 97.75% vs 97.80% on 2,000 images (−0.05 pp), not board data.*
