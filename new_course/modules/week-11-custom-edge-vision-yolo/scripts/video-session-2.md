# Week 11 · Session 2 — Video recording script

## From detector to deployment plan

| Field | Value |
|---|---|
| **Module** | Week 11 — Custom Edge Vision App: Data → YOLO → NPU (From Scratch to Edge AI) |
| **Session** | 2 of 2 — ONNX audit, TPU-MLIR CV181x findings, trade-offs, board plan |
| **Target runtime** | 105 minutes (fits a 90–120 minute slot) |
| **Slide count** | 26 slides (1–26, deck order) |
| **Slide deck source** | `modules/week-11-custom-edge-vision-yolo/slides/session-2.md` (Marp Markdown; theme `slides/theme.css`) |
| **Exported deck** | `modules/week-11-custom-edge-vision-yolo/slides/export/session-2.html` · `session-2.pptx` |
| **Recording assets** | Slides above; `slides/assets/week11-pipeline.svg`; `demos/artifacts/resolution_scaling.png`; canonical numbers in `demos/artifacts/metrics.json` and `demos/board/artifacts/toolchain_results.json`; Demo 2 and Demo 3 notebooks (optional screen inserts) |
| **Presenter** | Lead instructor, on camera (picture-in-picture) with 1080p slide screen-capture |
| **Format** | Recorded lesson: presenter + slide narration + live annotation + pause-and-attempt activities; no live board execution; 10-minute break at 0:45 |

**Takeaway sentence (read twice at the open and twice at the close):** “A custom edge detector is built in three honest steps — data you can trust, metrics you can interpret, and a deployment budget you can defend.”

**Production notes**

- Screen-capture 1080p, 30 fps; presenter picture-in-picture; cursor highlighting on. Never leave the pointer over a formula.
- Caption-friendly: short sentences, numbers in groups, explicit units (“gigabytes”, “megabytes”, “milliseconds”, “percentage points”, “mebibytes”), distinct “host”, “simulator”, and “board” labels whenever latency is mentioned.
- Define acronyms on first use: ONNX, NPU, TOPS, INT8, BF16, mAP, IoU, NMS, TP, FP, FN, ION, RSS, FPS, `CVI_NN_*`.
- Canonical numbers, matching `demos/artifacts/metrics.json` and `demos/board/artifacts/toolchain_results.json`: ONNX 320 10,500,507 B at the reference checkout (exact bytes vary by a few dozen with the checkout path embedded in ONNX metadata; ≈10.50 MB), 320 nodes, 195 initializers, opset 17, input `images [1,3,320,320]`, output `[1,6,2100]`, 1.5979 GFLOPs, equivalence 1.2512 × 10⁻³ px / 2.0862 × 10⁻⁶ scores; 640 10,576,162 B (≈10.58 MB), `[1,6,8400]`, 6.4377 GFLOPs, ratio 4.029; host ORT 320 median 6.717 ms p95 7.004; 640 median 25.079 p95 26.206; one-run ratios 3.734 / 3.740 (≈3.4–3.7 across reruns; machine-dependent); TPU-MLIR v1.28.1-20260429, cv181x, 50 calibration images; output0 INT8 2,905,168 B, ION 4.76 MB, 0 detections; raw-head INT8 2,904,320 B, ION 4.74 MB, conf 0.25 P 0.594 / R 1.000 vs host P 0.655 / R 1.000, conf 0.60 P 0.737 / R 0.737 vs host P 0.818 / R 0.947; BF16 5,801,384 B, ION 8.05 MB; `--add_postprocess yolov11` class_num 80, simulator assertion `_bottoms.size() == 3`; conf sweep 0.25/0.40/0.50/0.60/0.75 values; NMS at conf 0.25: 0.1 → 19 det P 1.000 R 1.000, 0.5 → 29 det P 0.655, 0.7 → 51 det P 0.353 R 0.947; budget 320 1.60/3.20/6.39/15.98 ms, 640 6.44/12.88/25.75/64.38 ms at 100/50/25/10%; 6.39 ms = 19.2% of 33.3 ms; 2.60 MB INT8 weights, 10.50 MB ONNX, input 307,200 / 1,228,800 B, output 50,400 / 201,600 B.
- `[PAUSE]` cues are silent holds. Scripted `[SAY]` narration is 3,192 words (about 23 minutes of continuous speech at 140 wpm); pauses, live annotation, student work in Checkpoints 1 and 2, answer discussion, and the 10-minute break occupy the rest. Do not pad.
- Honesty: host toolchain and simulator ran; the LicheeRV Nano did not. Label Studio is documented, not run. Never imply board latency was measured.

---

## Run of show

| Timestamp range | Slide number(s) | Segment title | Mode |
|---|---|---|---|
| 0:00–0:07 | 1–4 | Sprint goals, host-verified vs board-only, takeaway | presenter camera + slide narration |
| 0:07–0:19 | 5–8 | Static ONNX export, output layout, audit, equivalence | slide narration + live arithmetic |
| 0:19–0:37 | 9–13 | TPU-MLIR flow, calibration, three lab findings | slide narration + question |
| 0:37–0:45 | 14–15 | Checkpoint 1 and answers | student activity + answer discussion |
| 0:45–0:55 | 16 | Break | break |
| 0:55–1:16 | 17–21 | Board pipeline, resolution, small objects, thresholds, budget | slide narration + live arithmetic |
| 1:16–1:27 | 22–23 | Checkpoint 2 and answers | student activity + answer discussion |
| 1:27–1:32 | 24 | Benchmarking and reporting | slide narration |
| 1:32–1:37 | 25 | Common misconceptions | slide narration + discussion |
| 1:37–1:45 | 26 | Capstone handoff, summary, homework | presenter camera + slide narration |

**Timing notes.** Timestamps match the deck's speaker notes: goals 0:00–0:07; ONNX 0:07–0:19; TPU-MLIR and findings 0:19–0:37; Checkpoint 1 0:37–0:45; break 0:45–0:55; board pipeline and tuning 0:55–1:16; Checkpoint 2 1:16–1:27; benchmarking 1:27–1:32; misconceptions 1:32–1:37; handoff 1:37–1:45. Activity blocks combine independent calculation, pair discussion, and silent pauses.

---

## Detailed script

**[0:00–0:01:30] Slide 1 — From detector to deployment plan**

[ON SCREEN] Title slide, session line, takeaway box.

[SAY] Welcome to Session 2, the deployment sprint. In Session 1 we built a trustworthy dataset and a fine-tuned YOLO detector. Today we make its deployment defensible. We will export and audit ONNX, compile with TPU-MLIR for CV181x, confront three real findings from the lab, quantify resolution and threshold trade-offs, and plan the camera application and benchmark. Here is the takeaway again: “A custom edge detector is built in three honest steps — data you can trust, metrics you can interpret, and a deployment budget you can defend.” Say it with me. “A custom edge detector is built in three honest steps — data you can trust, metrics you can interpret, and a deployment budget you can defend.”

[DO] Read takeaway twice; cut to camera.

[TRANSITION] First, define what "deployed" means.

**[0:01:30–0:03:30] Slide 2 — Sprint goals: what “deployed” must mean**

[ON SCREEN] Five numbered goals; Week 11 pipeline SVG.

[SAY] Five things make a deployment defensible. One: an audited ONNX graph with static batch one, opset seventeen, checked shapes, operators, and FLOPs, and a PyTorch-versus-ONNX comparison. Two: an INT8 `.cvimodel` compiled for CV181x with calibration from deployment-domain training images. Three: predictions validated at the detection level against the host model on held-out images. Four: an application and benchmark plan — camera, letterbox, NPU, CPU postprocess, overlay, and measurements for median, p95, FPS, memory, and thermal. Five: an honest report that keeps host, simulator, and board numbers separate. Follow the six stages on the diagram: stages one to three were Session 1; stages four to six are today.

[DO] Point stage by stage across the diagram.

[TRANSITION] Let's be precise about what was actually run.

**[0:03:30–0:05:00] Slide 3 — Host-verified vs board-only**

[ON SCREEN] Status table; warning quote.

[SAY] We ran the host toolchain: TPU-MLIR version 1.28.1 in the Sophgo Docker image, processor cv181x, calibration on fifty training images, INT8 and BF16 compilation, and the CV181x simulator on twelve validation images. We also ran training, validation, ONNX export and audit, and host ONNX Runtime timing on the laptop. We did not run the LicheeRV Nano. There is no board latency, no board FPS, no camera memory measurement. The simulator validates graphs and rough numerical deltas; it does not predict milliseconds on hardware. Every table today is labelled by status, and your assignment must do the same.

[DO] Point to the toolchain results file; underline "NOT run".

[TRANSITION] Here is the plan for the session.

**[0:05:00–0:07:00] Slide 4 — Session 2 at a glance**

[ON SCREEN] LO5–LO8; agenda with break at 0:45.

[SAY] Four objectives today. Export static batch-one ONNX and audit shapes, operators, FLOPs, and equivalence. Explain CV181x TPU-MLIR preparation: calibration, INT8 compilation, postprocess handling, and prediction validation. Quantify resolution and threshold trade-offs against a one TOPS budget. And plan the board app and benchmark protocol for the Week 12 handoff. Agenda: fifteen minutes on ONNX, twenty-three on TPU-MLIR and the lab findings, Checkpoint 1 at 0:37, break at 0:45, then twenty-one minutes on the board pipeline and tuning, Checkpoint 2 at 1:16, benchmarking, misconceptions, and handoff. The demo notebooks and compiled `.cvimodel` are in `demos/`.

[DO] Walk the agenda; hold on "Break at 0:45".

[TRANSITION] Start with the export that the compiler consumes.

**[0:07:00–0:10:00] Slide 5 — Static ONNX export: settings that matter**

[ON SCREEN] Export code; settings table; warning note.

[SAY] Here is the export call. Format ONNX, image size 320, opset 17, simplify true, dynamic false, batch one. Why each? The CV18xx compiler needs static shapes; the guide explicitly says dynamic shapes are not supported. Batch one matches one camera and keeps activations small. Opset 17 matches the course and the installed ONNX 1.17. Simplification folded constants and removed unused nodes, from 355 down to 320. The default NMS argument stays None, so the graph ends at raw predictions. Do not bake NMS into the ONNX graph for this pipeline; postprocessing is a separate decision, and on CV181x it matters a great deal.

[DO] Point to each flag; mention 355 → 320 nodes.

[TRANSITION] What shape comes out of that graph?

**[0:10:00–0:13:00] Slide 6 — Output layout: `[1, 4 + nc, N]`**

[ON SCREEN] Shape bullets; table of 320/640/COCO.

[SAY] One output, `output0`, shape batch by channels by anchors. Channels are four box values plus one score per class; there is no objectness channel. The last dimension is anchors across strides eight, sixteen, and thirty-two. Work it live: at 320, forty squared is 1600, twenty squared 400, ten squared 100, total 2,100. With two classes, four plus two is six channels: `[1, 6, 2100]`. At 640, eighty squared plus forty squared plus twenty squared is 8,400: `[1, 6, 8400]`. A stock COCO model has eighty classes, so 84 channels: `[1, 84, 2100]`. These 2,100 rows are candidates, not objects; most scores are near zero. Only a few survive confidence filtering and NMS.

[PAUSE 20 s] Ask students to compute N for 480 × 480 with 3 classes.

[DO] Write the arithmetic; reveal `[1, 7, 4725]`.

[TRANSITION] Here is the audit we recorded for the reference model.

**[0:13:00–0:16:00] Slide 7 — ONNX audit — the reference model**

[ON SCREEN] Audit table; top ops; FLOPs convention; byte footnote.

[SAY] Reference export at 320: 10.50 megabytes, 10,500,507 bytes at the reference checkout; exact bytes shift by a few dozen with the checkout path because the ONNX metadata stores the data path. 320 nodes, 195 initializers, opset 17, IR version 8. Input `images`, shape one by three by 320 by 320, float32. Output `output0`, one by six by 2,100. The 640 temporary export is 10.58 megabytes, 10,576,162 bytes, with output one by six by 8,400. Look how little the file size changes: weights dominate. The output tensor grows from 50,400 bytes to 201,600, but that is tiny beside ten megabytes. FLOPs: 797 million MACs in convolutions plus 1.92 million in matrix multiplies; double for FLOPs, 1.598 billion, or 1.5979 GFLOPs. At 640, 6.4377 GFLOPs. Top operators are Conv, Mul, Sigmoid, Concat, Add, Reshape, Split, MaxPool; no exotic op that would threaten compilation.

[DO] Point at bytes, output shapes, FLOPs; explain MAC ×2.

[TRANSITION] An audit also needs numerical equivalence.

**[0:16:00–0:19:00] Slide 8 — Equivalence and scaling cross-checks**

[ON SCREEN] Equivalence bullets; host latency table; warning.

[SAY] On one validation image, PyTorch float32 and ONNX Runtime differ by at most 1.25 thousandths of a pixel on box coordinates and two millionths on scores. Both decode to the same single detection at confidence 0.25. That is numerical reordering, not an export bug. Now scaling. FLOPs ratio 640 over 320 is 4.029, close to the four you expect from pixels. Host ONNX Runtime, CPU, batch one, four threads, thirty warm-up runs: at 320, median 6.717 milliseconds and p95 7.004 across 200 runs. At 640, median 25.079 and p95 26.206 across 100 runs. Ratios: 3.734 median and 3.740 p95 on this run; reruns gave 3.4 to 3.7. Remember: these are host CPU timings on one machine. The portable ratios are FLOPs at 4.029 and pixels at 4.00; use the host latency ratio only as a rough 3.4-to-3.7 guide, never the milliseconds, to predict the board.

[DO] Point at 4.029 and the ≈3.4–3.7 ratio; cross out "board" next to ms.

[TRANSITION] The compiler takes this graph and this preprocessing contract.

**[0:19:00–0:22:00] Slide 9 — TPU-MLIR CV181x flow and preprocessing**

[ON SCREEN] Three commands; four bullets.

[SAY] Three commands. Model transform: name, ONNX definition, input shape one three 320 320, mean zero, scale 0.0039216, keep aspect ratio, pixel format RGB, test input image, reference output, and MLIR. Run calibration over an image folder with input num 50. Model deploy: MLIR, INT8, calibration table, processor cv181x, test input and reference, tolerance 0.85 and 0.45, model output `.cvimodel`. Two details. TPU-MLIR preprocessing is x minus mean, times scale. Scale is a multiplier, not a divisor; 0.0039216 is one over 255, matching RGB values scaled to zero-one. Keep aspect ratio letterboxes non-square frames; ours are square. And tolerance only gates the compiler's similarity check; it is not our final validation. `model_tool --info` reports size and ION memory.

[DO] Point at --mean, --scale, --processor, --tolerance; stress "multiplier".

[TRANSITION] Calibration deserves its own slide because it is where deployment data enters.

**[0:22:00–0:25:00] Slide 10 — Calibration: deployment-domain, training-split only**

[ON SCREEN] Six calibration rules; warning quote.

[SAY] Static INT8 fixes activation ranges from forward passes over a small sample. The source must be the training split, never test; using test contaminates the holdout estimate. The CV18xx guide suggests one hundred to one thousand images. We used fifty of our fifty-six training images, which is a floor and a compromise for a tiny synthetic set. The images must match the deployment camera: same lens, lighting, exposure, distance, and preprocessing. Cover both classes, clean backgrounds, and typical defect sizes. Record the seed and indices. Narrow ranges clip; outlier-heavy ranges coarsen ordinary values. TPU-MLIR computes its own symmetric INT8 scales; Week 8's ORT QDQ scales are not reused.

[PAUSE 20 s] Ask what goes wrong with calibration on twenty laptop-exported images.

[DO] Point at "training split only" and "100–1,000".

[TRANSITION] Now the first lab finding, and it is a surprise.

**[0:25:00–0:29:00] Slide 11 — Lab finding 1: plain `output0` INT8 detects nothing**

[ON SCREEN] Five bullets; cautionary quote.

[SAY] We compiled the standard output-0 graph to INT8. It produced a 2,905,168-byte `.cvimodel`, ION memory 4.76 megabytes, and the compiler's internal similarity compare passed. Then we decoded predictions on twelve validation images at confidence 0.25: zero detections, nineteen missed objects. Why? In the tensor info, the class-score tensor was quantized with scale 2.533. One integer step is larger than the entire score range zero to one, so every score quantized to code zero and dequantized to zero. The four box channels survived, and because they are large numbers they dominated the cosine similarity, so the check passed. The lesson is the slide: validate decoded predictions, not only tensor similarity. A `.cvimodel` that loads and passes similarity can still be useless.

[DO] Circle "2.533", "0.0", "0 detections"; pause after "why did the check pass?"

[TRANSITION] How do we fix it?

**[0:29:00–0:33:00] Slide 12 — Lab finding 2: raw heads work; thresholds shift**

[ON SCREEN] Comparison table; raw-head/BF16 numbers; bold recall drop.

[SAY] The fix is to rewrite the graph so it outputs the boxes and the pre-sigmoid class logits separately, then apply sigmoid, confidence filtering, and NMS on the CPU. The raw-head INT8 `.cvimodel` is 2,904,320 bytes, ION 4.74 megabytes. Compare predictions with host ONNX on the twelve validation images. At confidence 0.25, host has 29 detections, 19 true positives, 10 false positives, precision 0.655, recall 1.0. The INT8 simulator has 32 detections, same 19 true positives, 13 false positives, precision 0.594, recall 1.0. At confidence 0.60, host precision 0.818 and recall 0.947; simulator precision 0.737 and recall 0.737. Five objects missed. Boxes differ by a mean of 3.5 to 7.4 pixels; scores by 0.0004 to 0.0023 on average, with a few outliers. BF16 preserves detections at confidence 0.25 and 0.75 but is 5,801,384 bytes, about twice the size, and is not the INT8 path. The operational lesson: re-sweep thresholds after INT8.

[DO] Point at the two rows; underline "0.947 → 0.737".

[TRANSITION] And what about the postprocess flag everyone hopes for?

**[0:33:00–0:37:00] Slide 13 — Lab finding 3: `--add_postprocess yolov11` on CV181x**

[ON SCREEN] Four bullets; verified-path quote.

[SAY] Model transform's help lists `yolov11` among add-postprocess choices, so it is tempting. Our transform accepted the graph and inserted a YoloDetection operator, with hard-coded defaults: class num 80, keep topk 200, object threshold 0.5, NMS threshold 0.5. For a custom two-class model, class num 80 is already wrong. Model deploy compiled it for cv181x, but running the CV181x simulator aborted with an assertion: bottoms size equals three. The runtime expects YOLOv3 or YOLOv4-style three input tensors. TPU-MLIR's postprocess chapter states built-in YOLO and SSD postprocessing is supported on BM1684X, BM1688, and CV186X; the CV18xx lowering source only handles yolov3, yolov3 spp, yolov3 tiny, and yolov4. So the verified path on CV181x today is raw heads plus CPU sigmoid, filtering, NMS, and coordinate mapping. This matches the reCamera YOLO11 guide. Re-test on future toolchains.

[DO] Point at the assertion; emphasize "not usable on CV181x".

[TRANSITION] Checkpoint 1 checks shapes, calibration, and debugging.

**[0:37:00–0:41:00] Slide 14 — Checkpoint 1 — shapes, calibration, debugging**

[ON SCREEN] Three questions; three-minute timer.

[SAY] Three minutes. One: a three-class detector exported at 480 by 480. What is the output shape? Show N. Two: why must calibration come from the training split and match the camera, and why is fifty a minimum? Three: a compiled `.cvimodel` passes similarity but decoded predictions are empty. List two likely causes and the first check for each. Work alone for two minutes, then compare with a neighbour for one. Hints: for one, do not forget the four plus three channels; for three, think about the two lab findings and about preprocessing.

[PAUSE 2:30] Timer visible; circulate.

[DO] Note common mistakes; do not reveal answers.

[TRANSITION] Let's check.

**[0:41:00–0:45:00] Slide 15 — Checkpoint 1 — answers**

[ON SCREEN] Three answers.

[SAY] One: N is sixty squared plus thirty squared plus fifteen squared: 3,600 plus 900 plus 225, 4,725. Channels four plus three, seven. Shape one by seven by 4,725. Two: calibration fixes activation ranges. Test data contaminates the holdout, and mismatched camera or lighting clips or coarsens deployment activations. The guide suggests 100 to 1,000 images; fifty is a fallback for a tiny dataset and can miss rare conditions. Three: likely causes are the score sigmoid quantized to zero, as in our plain output-0 case; preprocessing mismatch, such as zero to 255 versus zero to one, BGR versus RGB, or wrong letterbox; wrong output reshape or order; or thresholds tuned on host applied to quantized scores. First check: print raw output min and max per channel and compare with host on the same preprocessed image, then decode manually before NMS.

[DO] Walk each part; stress the debugging order.

[TRANSITION] We take ten minutes; then the board pipeline and the tuning decisions.

**[0:45:00–0:55:00] Slide 16 — Break — 10 minutes**

[BREAK — 10 minutes]

[ON SCREEN] Break slide with return time 0:55.

[DO] Break timer visible; no narration.

**[0:55:00–0:59:00] Slide 17 — Board app pipeline: camera → NPU → postprocess → display**

[ON SCREEN] ASCII pipeline; cviruntime calls; three bullets.

[SAY] Here is the application we are planning for the board. A camera frame, say 640 by 480, is letterboxed to 320 square with stride-32 padding, converted to RGB, floored to float32 zero-one, and laid out NCHW. `cviruntime` loads the model, fetches input and output tensors, calls forward, and cleans up. The model returns boxes one by four by 2,100 and logits one by two by 2,100. On the CPU we apply sigmoid to the logits, filter by confidence, take the class, convert centre boxes to corners, run class-aware NMS, map boxes back from the letterboxed 320 frame to the original camera frame, and overlay. Three things to remember: the four `CVI_NN` calls come from Week 10; preprocessing must match our host contract; and CPU postprocessing is outside the NPU budget, so time it. On a 1 GHz core, a careless Python loop over 2,100 candidates can cost more than the NPU inference.

[DO] Trace the pipeline with the pointer; emphasize un-letterboxing.

[TRANSITION] Why 320? Let's look at the measured scaling.

**[0:59:00–1:03:00] Slide 18 — Resolution: 640 → 320**

[ON SCREEN] Scaling table; stride note.

[SAY] Doubling both input dimensions multiplies pixel positions, anchors, convolution FLOPs, and activation memory by four. At 320: 102,400 pixels, 2,100 anchors, 1.5979 GFLOPs. At 640: 409,600 pixels, 8,400 anchors, 6.4377 GFLOPs. Ratios: pixels 4.00, anchors 4.00, FLOPs 4.029, host median latency about 3.7 on this run, 3.4 to 3.7 across reruns. ONNX bytes barely move, 1.007, because weights dominate. The stride constraint: YOLO's maximum stride is 32, so input size should be a multiple of 32. 320, 480, 640 are valid. 300 is not: 300 divided by 32 is 9.375, and Ultralytics rounds it to 320 rather than giving you cheaper 300 arithmetic. Choose resolutions deliberately.

[DO] Point at table; write 300/32 = 9.375.

[TRANSITION] The catch is small objects.

**[1:03:00–1:07:00] Slide 19 — Small-object risk and the smallest defect**

[ON SCREEN] Pixel size bullets; stride note; quote; resolution_scaling.png.

[SAY] The chart on this slide shows the measured scaling moved from the previous table: pixels, anchors, and FLOPs at four, host latency at three point seven. Our dataset objects are ten to one hundred ten pixels wide and nine to ninety-five tall at 320. The smallest validation object is fourteen pixels tall; the dataset minimum is nine. If we downsampled to 160, the smallest validation object would be seven pixels, below the finest stride of eight. Anchors have strides eight, sixteen, and thirty-two; an object smaller than one stride-eight cell is hard to assign and localize. Always compute object size in pixels at the network input, not millimetres on the part. If small defects dominate, keep 320 or 480, move the camera closer, or tile the image. Resolution is a four-times compute lever with a small-object accuracy risk. A real example: a half-millimetre scratch with a 100 millimetre field of view across 320 pixels is only about one and a half pixels; no network will find it without better optics.

[PAUSE 20 s] Ask students to compute a defect's pixel height for their own field of view.

[DO] Show 14 → 7 px; write the field-of-view formula.

[TRANSITION] Resolution is one dial. Confidence and NMS are the others.

**[1:07:00–1:12:00] Slide 20 — Confidence and NMS thresholds (validation sweep)**

[ON SCREEN] Confidence table; NMS rows.

[SAY] A validation sweep at NMS IoU 0.5. At confidence 0.25: 29 detections, 19 true positives, 10 false positives, precision 0.655, recall 1.0, F1 0.792. At 0.40: precision 0.704, recall 1.0. At 0.50: 24 detections, one miss, precision 0.75, recall 0.947, F1 0.837. At 0.60: 22 detections, precision 0.818, recall 0.947, F1 0.878. At 0.75: 17 detections, precision 0.941, recall 0.842, F1 0.889, the best F1 here, but three misses. Now NMS at confidence 0.25. IoU 0.1 gives 19 detections, precision 1.0, recall 1.0. IoU 0.3 gives 24 detections, precision 0.792. IoU 0.5 gives 29, precision 0.655. IoU 0.7 gives 51, precision 0.353 and recall 0.947. Tightening NMS removes duplicate scratch boxes here because our synthetic objects never overlap. On real PCBs, adjacent objects can overlap, and a low IoU may suppress a real neighbor. Recommended starting point: 320, confidence 0.60, NMS IoU 0.5. Re-sweep on camera frames and after INT8, where recall at 0.60 fell.

[PAUSE 20 s] Ask: "For a defect alarm, which error costs more?" Discuss recall-first.

[DO] Point at 0.60 row; mark recommended point.

[TRANSITION] Now put the compute budget around that operating point.

**[1:12:00–1:16:00] Slide 21 — Latency and memory budget for 1 TOPS**

[ON SCREEN] Formula; budget table; memory bullets; warning.

[SAY] One TOPS INT8 means one trillion operations per second. If one FLOP counts as one operation, that is 1,000 GFLOP/s at 100 percent. Ideal time is GFLOPs divided by 1000 times utilization, times 1000 for milliseconds. At 320, 1.5979 GFLOPs: 1.60 milliseconds at 100 percent, 3.20 at 50, 6.39 at 25, 15.98 at 10. At 640, 6.4377 GFLOPs: 6.44, 12.88, 25.75, 64.38. A 30 FPS frame is 33.3 milliseconds. At 25 percent utilization, 320 inference is 6.39 milliseconds, 19.2 percent of the frame, leaving room for capture, letterbox, NMS, and display. 640 at 25 percent is 25.75 milliseconds, leaving only 7.5 milliseconds for everything else, and at 10 percent it exceeds the frame. Memory knowns: INT8 weight payload 2.60 megabytes, FP32 ONNX 10.50 megabytes, input 307,200 bytes at 320 or 1,228,800 at 640, raw output 50,400 or 201,600 bytes. The board has 256 mebibytes shared with Linux; compiled model, activations, and runtime buffers must be measured. These are budgets, not board measurements.

[DO] Compute 6.39 / 33.3 = 19.2%; write the formula with units.

[TRANSITION] Checkpoint 2: thresholds and budget.

**[1:16:00–1:22:00] Slide 22 — Checkpoint 2 — thresholds and budget**

[ON SCREEN] Three questions; five-minute timer.

[SAY] Five minutes. One: at confidence 0.50 the detector has 24 detections, 18 true positives, 6 false positives, 1 false negative. Compute precision, recall, F1. For a recall-first defect alarm, would you move to confidence 0.60 or 0.75? Use the table. Two: a model at 320 needs 1.6 GFLOPs, and the frame period is 33.3 milliseconds. At 12.5 percent of one TOPS utilization, compute the ideal inference time and its fraction of the frame. What happens at 640? Three: lowering NMS IoU to 0.1 gives precision 1.0 on validation. Why might that fail on real PCBs? Show formulas and units.

[PAUSE 4:00] Timer visible; circulate; hint 12.5% of 1000 is 125.

[DO] Watch for unit errors and missing frame-budget reasoning.

[TRANSITION] Answers.

**[1:22:00–1:27:00] Slide 23 — Checkpoint 2 — answers**

[ON SCREEN] Three answers.

[SAY] One. Precision 18 over 24 is 0.750. Recall 18 over 19 is 0.947. F1 is two times 0.75 times 0.947 divided by 1.697, 0.837. For a recall-first alarm choose confidence 0.60: recall stays 0.947 while precision rises to 0.818. Confidence 0.75 drops recall to 0.842, three misses. Two. 12.5 percent of 1000 is 125 GFLOP/s. 1.6 divided by 125 is 0.0128 seconds, 12.8 milliseconds. 12.8 over 33.3 is 38.4 percent of the frame. At 640, 6.4 divided by 125 is 51.2 milliseconds, larger than 33.3, so it exceeds the frame at that utilization. Exact numbers: 12.78 and 51.50 milliseconds. Three. Synthetic objects never overlap, so low IoU removes only duplicates. Real PCBs have adjacent pads, components, and defects; IoU 0.1 can suppress a genuine same-class neighbor and cut recall. Validate NMS on dense real frames.

[DO] Walk each part; highlight recall-first choice and 640 exceeding frame.

[TRANSITION] Now turn the measurements into a board benchmark.

**[1:27:00–1:32:00] Slide 24 — Benchmarking and reporting on the board**

[ON SCREEN] Six bullets; quote.

[SAY] The protocol: warm up at least twenty frames, then time at least two hundred frames, or thirty seconds of video, batch one, same power mode and resolution. Report median and p95 for each stage: capture, preprocessing, NPU inference, postprocessing, and end-to-end. FPS is 1000 divided by end-to-end median milliseconds. Report peak memory and a thirty-minute thermal run. Accuracy must be measured on at least twenty to thirty held-out board frames: precision and recall or mAP at stated thresholds, plus the INT8-versus-host delta in percentage points. Record resolution, thresholds, calibration source and count, model bytes, board revision, and runtime version. Board revision 70405 is limited to 0.5 TOPS; say which board you used. Never mix host, simulator, and board numbers in one column. A benchmark is a protocol, a condition list, and a result, not one timer reading.

[DO] Walk the reporting checklist; emphasize p95 for conveyor timing.

[TRANSITION] Some myths to clear up before the handoff.

**[1:32:00–1:37:00] Slide 25 — Common misconceptions**

[ON SCREEN] Six-row myth/reality table.

[SAY] "Export ONNX and it runs on the NPU unchanged": CV181x compiles static INT8 with its own calibration, and our plain output-0 INT8 gave zero detections. "The compiler similarity passed, so the model is fine": box channels dominated the check while class scores were zero; compare decoded detections. "`--add_postprocess yolov11` moves YOLO postprocess to the NPU": docs list BM1684X, BM1688, and CV186X, and the CV181x runtime aborted expecting YOLOv3 or v4 inputs. "Calibrate on test because it matches deployment": calibration uses training-split deployment images; test stays held out. "FP32 thresholds transfer to INT8": our raw-head INT8 recall at confidence 0.60 fell from 0.947 to 0.737. "320 is always better because it is four times faster": small objects shrink, fourteen pixels to seven at 160, below stride eight. Pause after each myth and ask a student to restate it in their own words.

[PAUSE 20 s] after each myth; prompt restatement.

[DO] Reveal row by row; connect each to evidence.

[TRANSITION] Let's hand this to Week 12.

**[1:37:00–1:45:00] Slide 26 — Capstone handoff, summary, and homework**

[ON SCREEN] Package list; summary numbers; homework; takeaway box.

[SAY] Your package for Week 12: task definition and dataset card; Label Studio workflow and converter; validated YOLO dataset; trained model and metrics; audited ONNX; raw-head ONNX and conversion script; TPU-MLIR plan and calibration set; app outline; trade-off report. Summary numbers: ONNX 320 is about 10.50 megabytes, output one by six by 2,100, 1.5979 GFLOPs; the CV181x raw-head INT8 `.cvimodel` is 2,904,320 bytes; INT8 shifts thresholds; 640 costs 4.03 times FLOPs and about 3.4 to 3.7 times host median latency. Homework: finish Exercises 2 and 3; complete the mini-project assignment, twenty points, 400 to 600 word report with Tools used and self-check; review quiz objectives. Next week you integrate camera, NPU, postprocess, and display on the LicheeRV Nano, measure on hardware, and rehearse the live demo. Here is the takeaway one last time: “A custom edge detector is built in three honest steps — data you can trust, metrics you can interpret, and a deployment budget you can defend.” Thank you.

[DO] Read takeaway twice; cut to camera; hold end card.

[TRANSITION] End of Session 2.
