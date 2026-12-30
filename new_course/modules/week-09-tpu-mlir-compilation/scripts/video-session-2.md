# Week 9 · Session 2 — Video recording script

## Lab: compile TinyCNN and validate

| Field | Value |
|---|---|
| **Module** | Week 9 — Compiling for the SG2002 NPU with TPU-MLIR (From Scratch to Edge AI) |
| **Session** | 2 of 2 — Lab: compile TinyCNN and validate |
| **Target runtime** | 105 minutes (fits a 90–120 minute slot) |
| **Slide count** | 24 slides (1–24, deck order) |
| **Slide deck source** | `modules/week-09-tpu-mlir-compilation/slides/session-2.md` (Marp Markdown; theme `slides/theme.css`) |
| **Exported deck** | `modules/week-09-tpu-mlir-compilation/slides/export/session-2.html` · `session-2.pptx` |
| **Recording assets** | Slides above; `slides/figures/tpu-mlir-pipeline.svg`; `demos/artifacts/figures/preprocessing_histogram.png`; `demos/artifacts/figures/calib_grid.png`; `demos/artifacts/figures/size_comparison.png`; demos `demos/week09_demo_1_onnx_to_mlir_artifacts.ipynb` and `demos/week09_demo_2_tpu_mlir_lab.ipynb`; results `demos/artifacts/tpu_mlir/tpu_mlir_results.json`; logs in `demos/artifacts/tpu_mlir/logs/` |
| **Presenter** | Lead instructor, on camera (picture-in-picture) with 1080p slide and notebook screen-capture |
| **Format** | Recorded lab: presenter camera + slide narration + live Jupyter notebook cells + pause-and-attempt student activities; 10-minute break at 0:48 |

**Takeaway sentence (read twice at the open and twice at the close):** “A `.cvimodel` comes from a pipeline — lower the graph, calibrate on representative images, compile for the target, and validate. Compiler and simulator results are not on-board measurements.”

**Production notes**

- Screen-capture at 1080p (1920 × 1080, 30 fps); slide full-frame, notebook cut-ins at readable zoom (≥ 16 px code font), presenter in a corner picture-in-picture.
- Cursor highlighting on for every annotation and notebook click; hover a cell before running it, then point at the exact output line being discussed.
- Caption-friendly delivery: short sentences, steady pace, numbers read in groups (“one hundred eleven thousand, nine hundred eighty-four bytes”), explicit units (“bytes”, “percentage points”, “simulator”). Pause at full stops; do not talk over cell execution or timed pauses.
- Define each acronym on first spoken use: ONNX, INT8, BF16, FP32, MLIR, NPZ, KL, SQNR, CV18xx, API, FPS. Spell key terms on screen first: calibration table, tensor_info, cosine similarity, Euclidean similarity, qscale, cvimodel.
- Do not read slide text verbatim. Explain the “why” and the exact notebook action; let printed outputs carry the canonical numbers.
- Canonical numbers only, exactly as in `tpu_mlir_results.json`: ONNX 425,503 B; 10 nodes, 5 op types; 7/7 layers PASSED (2 EQUAL, 5 CLOSE); 120 calibration PNGs, 100 sampled, table 796 B, 8 ops; input threshold 2.8214865; INT8 cvimodel 111,984 B; BF16 cvimodel 217,624 B; gates INT8 cos 0.999923 / euc 0.982147 / SQNR 35.12 dB; BF16 cos 0.999997 / euc 0.995985; 2,000-image accuracies 97.80% / 97.75% / 97.75% (1,956 / 1,955 / 1,955); extra errors at index 950 (INT8) and 1364 (BF16); ablation 199/200 = 99.5% vs 189/200 = 94.5%; single-image logits max diff 0.203 (INT8) / 0.056 (BF16), class-7 logit 12.6185 / 12.4375 / 12.5625; ratios 3.80×, 1.94×, 1.96×; overhead 6,118 B; ORT difference 4,897 B; wrong scale 17,415.73 / 137.13; wrong processor 111,720 B / cv183x; noise calibration 97.35%; `.JPG` AssertionError.
- `[PAUSE]` cues are real silent holds; keep the question slide or timer card up and do not fill the silence. Timestamps are targets for a live-recorded session: the scripted spoken narration (about 2,254 words) covers the core explanations, while live notebook actions (`[DO]`), cell execution and output reading, timed pauses, student work, and the break occupy the rest of each segment; do not pad the narration to fill time.

---

## Run of show

| Timestamp range | Slide number(s) | Segment title | Mode |
|---|---|---|---|
| 0:00–0:08 | 1–3 | Welcome, lab goals, and the verified reference run | presenter camera + slide narration |
| 0:08–0:25 | 4–8 | Setup, `model_transform`, preprocessing checkpoint, calibration | slide narration + live notebook + student activity |
| 0:25–0:48 | 9–14 | INT8 deploy, package inspection, BF16, gates, checkpoints, inventory | slide narration + live notebook + student activity |
| 0:48–0:58 | — | Break | break |
| 0:58–1:15 | 15–18 | Simulator evaluation, one-image differences, ablation, interpretation | slide narration + live notebook + student activity |
| 1:15–1:39 | 19–23 | Failure clinics, Week 10 plan, assignment briefing, exercises clinic | slide narration + student activity |
| 1:39–1:45 | 24 | Wrap-up and exit ticket | presenter camera + slide narration |

**Timing notes.** Timestamps match the deck's speaker notes and the session plan: welcome and reference run 0:00–0:08; setup through calibration 0:08–0:25; deploy through inventory 0:25–0:48; break 0:48–0:58; simulator evaluation through interpretation 0:58–1:15; failure clinics, Week 10 plan, assignment, and exercises clinic 1:15–1:39; wrap-up 1:39–1:45. Checkpoints occur at 0:15 (preprocessing), 0:42 (qscale matching), and 0:46 (inventory). The spoken `[SAY]` lines total about 2,254 words — roughly 16 minutes of continuous speech at 140 wpm — by design: the rest of each segment is for live notebook actions, execution, output reading, timed pauses, student work, and the break, not continuous narration.

---

## Detailed script

**[0:00–0:01:30] Slide 1 — Lab: compile TinyCNN and validate**

[ON SCREEN] Title slide, lab line, takeaway box.

[SAY] Welcome to the Week 9 lab. Last session we explained why a graph needs a compiler and walked the TPU-MLIR pipeline. Today we compile TinyCNN end to end. Here is the takeaway, twice. “A `.cvimodel` comes from a pipeline — lower the graph, calibrate on representative images, compile for the target, and validate. Compiler and simulator results are not on-board measurements.” “A `.cvimodel` comes from a pipeline — lower the graph, calibrate on representative images, compile for the target, and validate. Compiler and simulator results are not on-board measurements.” Keep your notebook open. We will predict each output before running it. No board is needed; on-board measurement is Week 10.

[DO] Read the takeaway twice; cut to presenter camera.

[TRANSITION] Here is what the lab must produce.

**[0:01:30–0:04:00] Slide 2 — Today's lab: commands, artifacts, success criteria**

[ON SCREEN] Pipeline diagram; four tasks: run commands or validate archive; inspect artifacts; 2,000-image evaluation; plan Week 10; no board latency claims.

[SAY] Our lab has four tasks. First, run the four commands — or, if Docker is unavailable, validate the archived verified run. Second, inspect `.mlir`, the calibration table, `tensor_info`, and both cvimodels. Third, evaluate on two thousand MNIST test images and interpret the differences. Fourth, diagnose common failures and plan the Week 10 board validation. Success is not just “it ran”: you must be able to explain what each artifact contains and what the numbers do and do not prove. We do not measure on-board latency today.

[DO] Trace the pipeline; check off each success criterion.

[TRANSITION] Here is the verified target.

**[0:04:00–0:08:00] Slide 3 — The verified reference run at a glance**

[ON SCREEN] Reference table: TinyCNN, ONNX, preprocessing, calibration, 7/7, 111,984 / 217,624, accuracies, ablation; simulator note.

[SAY] This is the target from the verified run on TPU-MLIR v1.28.1 in the version 3.4 Docker image. TinyCNN has one hundred five thousand, eight hundred sixty-six parameters. The ONNX file is four hundred twenty-five thousand, five hundred three bytes. The transform step passes seven of seven layers. Calibration uses one hundred of the one hundred twenty images. The INT8 cvimodel is one hundred eleven thousand, nine hundred eighty-four bytes; BF16 is two hundred seventeen thousand, six hundred twenty-four. On two thousand test images the simulator gives 97.80 percent for FP32, 97.75 for INT8, and 97.75 for BF16. On the first two hundred images, normalized inputs give 99.5 percent, raw pixels 94.5. Everything in this table is compiler or simulator output on a host.

[DO] Point to each row; circle “2,000-image simulator accuracy”.

[TRANSITION] Let's set up the lab.

**[0:08:00–0:11:00] Slide 4 — Lab setup: two ways to run**

[ON SCREEN] Docker rebuild vs archived validation; inputs list; docker run command.

[SAY] There are two ways to run the lab. With Docker, Demo 2 re-runs the four commands in `sophgo/tpuc_dev:v3.4`, mounting the TPU-MLIR venv at `/workspace/tpu_env` read-only and a temporary work folder at `/workspace/work`. The container uses host networking and activates the venv before running each command. Without Docker, the notebook validates the archived verified artifacts and logs. Both paths run top to bottom. The inputs — the ONNX model, one hundred twenty calibration PNGs, the test image, the preprocessed tensor, and the FP32 reference — are all shipped in the module.

[DO] Show the docker command; point to the artifact list; open Demo 2 if live.

[TRANSITION] Step one: translate the graph.

**[0:11:00–0:15:00] Slide 5 — Step 1 — model_transform.py**

[ON SCREEN] Command; expected output 7/7 PASSED (2 EQUAL, 5 CLOSE); artifact sizes.

[SAY] Run `model_transform.py` with the verified flags: input shape one by one by twenty-eight by twenty-eight; mean 33.3285; scale 0.012728233; pixel format gray; test image `test_0.png`; reference result `tinycnn_top.npz`; output `tinycnn.mlir`. The log should show seven compared, seven passed, two equal, five close, zero failed, and NPZ compare passed. The three artifacts are `tinycnn.mlir` at 4,160 bytes, `tinycnn_in_f32.npz` at 3,400 bytes, and `tinycnn_top.npz` at 106,182 bytes. If your command fails, check that the venv is active and that your extensions are lowercase.

[DO] Run the cell live; pause on the 7/7 line; point to file sizes.

[TRANSITION] Now verify the preprocessing on that test image.

**[0:15:00–0:18:00] Slide 6 — Step 1 checkpoint — verify preprocessing**

[ON SCREEN] Histogram figure; input range; formula; where constants come from.

[SAY] Here is the preprocessing check. `test_0.png` has pixels from zero to 255. The archived `tinycnn_in_f32.npz` has range minus 0.4242129 to 2.8214865. Applying `(p − 33.3285) × 0.012728233` to the PNG reproduces the archived tensor exactly in float32; the maximum difference is zero. Where do the constants come from? Thirty-three point three two eight five is 0.1307 times 255. Zero point zero one two seven two eight two three three is one over 255 times 0.3081, which is one over 78.5655. If a student gets a max difference that is not tiny, their formula or image is wrong.

[PAUSE 30 s] Students compute where the two constants come from before the reveal.

[REVEAL] 0.1307 × 255 = 33.3285; 1 / (255 × 0.3081) = 0.012728233.

[DO] Point to the histogram; write the two conversions.

[TRANSITION] Calibration is next.

**[0:18:00–0:22:00] Slide 7 — Step 2 — run_calibration.py**

[ON SCREEN] Calibration grid image; command; 100 of 120; table header; 796 B.

[SAY] Calibration uses the MLIR and the image folder. The command is `run_calibration.py tinycnn.mlir --dataset calib --input_num 100 -o tinycnn_cali_table`. The log reports input_num 100 and real input_num 100. The table header records sample number 100, method KL, histogram 2048, tune 5, and eight calibrated ops; the file is 796 bytes. The tool preprocesses each image using the parameters in the MLIR, so you do not pass mean or scale again. If you get an error about the dataset, check the path; if the sample number is not 100, check the folder contents and count. Do not use the test split for calibration.

[DO] Run calibration live; open the table; point to the header.

[TRANSITION] Read the table's numbers.

**[0:22:00–0:25:00] Slide 8 — Reading the calibration table**

[ON SCREEN] Eight-row table: operator, threshold, observed max, qscale; clipped rows note.

[SAY] The table has eight operators. The qscale is the threshold divided by 127 — that is the symmetric signed INT8 scale with zero point zero. Look at the clipped rows: the first ReLU threshold 4.459 is below its observed max 4.871; the first MaxPool 4.579 below 4.871; the second ReLU 7.312 below 8.554. Those thresholds deliberately clip outliers. The input threshold 2.8214865 matches the normalized tensor range. Keep this table in view for the next slide, because the compiled tensor scales are derived from it.

[PAUSE 20 s] Ask students to compute the qscale for the logits row: 19.2492561 / 127.

[REVEAL] 0.151569.

[DO] Point to threshold/qscale columns; circle clipped rows.

[TRANSITION] Deploy the calibrated graph.

**[0:25:00–0:30:00] Slide 9 — Step 3 — model_deploy.py (INT8)**

[ON SCREEN] Command; processor assign; two gates with metrics; 111,984 B; platform cv181x.

[SAY] The INT8 deploy command passes the MLIR, quantize INT8, the calibration table, processor cv181x, test input, reference, tolerance 0.85 comma 0.45, and the output name. The log shows processor assign chip cv181x mode INT8, import calibration table with asymmetric false, convert to TPU ops, layer grouping, address assignment, and codegen. Gate one: quantized TPU versus FP32 top on the test input gives cosine 0.999923, Euclidean 0.982147, and SQNR 35.12 decibels — passed against 0.85 and 0.45. Gate two: the packed cvimodel against the TPU model is exactly equal. The output is `tinycnn_cv181x_int8.cvimodel`, 111,984 bytes, with platform cv181x in the header.

[DO] Run deploy live; read the two gate lines; check the file size and platform string.

[TRANSITION] Let's open the compiled package.

**[0:30:00–0:34:00] Slide 10 — Inside the INT8 package**

[ON SCREEN] Runtime tensor table; 13 total, 8 runtime, 5 ignored; 7 int8 + 1 fp32.

[SAY] `tensor_info` lists the command-buffer layers. Thirteen rows, but five are packed weight or bias rows marked ignore. The runtime rows are eight. The input is int8 at 0.022216. The first conv group uses 0.036059; the second group 0.067357; the classifier 0.172265; the logits are int8 at 0.151569; then `logits_Gemm_f32` casts the logits to FP32 with qscale 1.0. Seven int8 runtime tensors and one fp32 output. The qscales 0.036059 and 0.067357 come from the MaxPool calibration rows because the compiler fused conv, ReLU, and MaxPool. All seven compute layers are present, so this package is a good candidate for the NPU.

[DO] Point to rows 3/4 and 7/8; circle the final fp32 cast.

[TRANSITION] Build the BF16 comparison.

**[0:34:00–0:38:00] Slide 11 — Step 3b — BF16 comparison**

[ON SCREEN] BF16 command without calibration table; comparison table FP32/INT8/BF16.

[SAY] The BF16 command is almost the same but quantizes BF16 and has no calibration table. It builds a 217,624-byte cvimodel. The first gate is cosine 0.999997 and Euclidean 0.995985; gate two is equal. On the two thousand images, BF16 scores 97.75 percent, same as INT8 at two decimals; FP32 scores 97.80. BF16 is 1.94 times larger than INT8 and 1.96 times smaller than the FP32 ONNX file. Use BF16 only if INT8 accuracy is insufficient; the SG2002 NPU is rated at one TOPS for INT8.

[DO] Run BF16 deploy; compare the two files; point to the 1.94× ratio.

[TRANSITION] Before moving on, explain exactly what the gates measure.

**[0:38:00–0:42:00] Slide 12 — How the gates work — and what they do not prove**

[ON SCREEN] Tolerance pair = cosine, Euclidean; gate 1 vs gate 2; one image; not accuracy, not speed; don't loosen tolerance.

[SAY] The tolerance pair is cosine similarity and Euclidean similarity. The tool also prints SQNR, but the pair gates cosine and Euclidean. Gate one compares the quantized TPU MLIR with the FP32 top MLIR on the single test input; gate two compares the packed cvimodel simulator with the TPU MLIR using an internal 0.99 comma 0.90 tolerance, and here it is exact. These gates catch broken preprocessing, wrong shapes, and bad lowering. They do not prove held-out accuracy or speed because they use one image. If a gate fails, investigate preprocessing, calibration data, and operators; do not simply lower tolerance.

[PAUSE 20 s] Ask: “What could pass both gates but still be wrong?” Answer: calibration on the wrong distribution, or accuracy loss on a broader test set.

[DO] Write “cosine, Euclidean” under tolerance; strike through “proves accuracy”.

[TRANSITION] Check that you can read the qscales.

**[0:42:00–0:46:00] Slide 13 — Checkpoint — match the qscales**

[ON SCREEN] Three questions.

[SAY] In pairs, ninety seconds. One: which calibration-table row explains qscale 0.036059 on `features.1/Relu`? Two: what is the qscale of `logits_Gemm`, and why is `logits_Gemm_f32` fp32 with qscale 1.0? Three: how many runtime tensors are int8 and how many fp32? How many rows are ignored?

[PAUSE 1:30] Pair work; timer card up.

[REVEAL] One: the features.2 MaxPool threshold 4.5794709 divided by 127 gives 0.036059; the fused group uses the MaxPool scale. Two: logits qscale is 19.2492561 divided by 127 = 0.151569; the final tensor is a cast to fp32, so qscale 1.0. Three: seven int8 runtime tensors, one fp32 runtime tensor, and five ignored packed rows.

[DO] Reveal each answer; point to the matching rows.

[TRANSITION] Quick inventory before the break.

**[0:46:00–0:48:00] Slide 14 — Lab inventory check**

[ON SCREEN] Expected file sizes table; break note.

[SAY] Check your artifacts against these sizes: ONNX 425,503 bytes; MLIR 4,160; in_f32 3,400; top 106,182; calibration table 796; INT8 cvimodel 111,984; BF16 cvimodel 217,624; tensor info 1,164; and 120 PNGs in `calib`. If your rebuild matches these and the gates, you are consistent with the verified run. Take a ten-minute break. After the break we evaluate two thousand images, diagnose failures, plan Week 10, and brief the assignment.

[DO] Hold the table; start break timer at 0:48.

**[0:48–0:58] Break — 10 minutes**

[BREAK — 10 minutes]

Keep a timer card on screen: “Break · resume at 0:58 · Session 2 continues with the simulator evaluation”. Do not narrate over the break. Resume with Slide 15 at 0:58.

**[0:58:00–1:03:00] Slide 15 — Step 4 — simulator evaluation on 2,000 images**

[ON SCREEN] Procedure box; results table 97.80 / 97.75 / 97.75; deltas; extra error indices; simulator note.

[SAY] Welcome back. We evaluate MNIST test indices zero through one thousand nine hundred ninety-nine: two thousand images, preprocessed with ToTensor and Normalize 0.1307 and 0.3081, batch one. Inside the TPU-MLIR container, each image goes through `model_runner.model_inference`; the last output tensor is `logits_Gemm_f32`. Results: FP32 PyTorch one thousand nine hundred fifty-six correct, 97.80 percent; INT8 one thousand nine hundred fifty-five, 97.75; BF16 one thousand nine hundred fifty-five, 97.75. INT8 and BF16 are each down 0.05 percentage points, one extra error: index 950 for INT8 and index 1364 for BF16. This is simulator output, not board accuracy or latency.

[DO] Show the eval log; point to 1,956 / 1,955 / 1,955.

[TRANSITION] Look at the per-image differences.

**[1:03:00–1:07:00] Slide 16 — One-image differences and single-image logits**

[ON SCREEN] test_0.png label 7; table of argmax and max abs logit diff; class-7 logit values.

[SAY] For `test_0.png`, the label is seven, and all three models predict seven. The maximum absolute logit difference against FP32 is 0.203 for INT8 and 0.056 for BF16. The class-7 logit is 12.6185 in FP32, 12.4375 in INT8, and 12.5625 in BF16. BF16 is numerically closer on this image, but on two thousand images both score 97.75 percent. Small per-image differences are expected from quantization; what matters is whether they change the argmax or the held-out accuracy.

[PAUSE 20 s] Ask students to compute the class-7 change: about 0.18 for INT8, 0.06 for BF16.

[REVEAL] 12.6185 → 12.4375 is −0.181; 12.6185 → 12.5625 is −0.056.

[DO] Point to the diff column; note argmax unchanged.

[TRANSITION] Now test the input contract.

**[1:07:00–1:11:00] Slide 17 — Preprocessing ablation: 99.5% vs 94.5%**

[ON SCREEN] Table normalized 199/200 = 99.5% vs raw 189/200 = 94.5%; drop 5.0 pp; input range evidence; Week 10 options.

[SAY] On the first two hundred test images, the INT8 cvimodel gets 199 right when fed normalized tensors: 99.5 percent. Feed raw pixels zero to 255 and it gets 189 right: 94.5 percent. That is a five percentage point drop, ten images, purely from violating the input contract. The calibration table's input range, minus 0.424 to 2.821, proves the model expects the normalized tensor. On the board in Week 10, either apply the same normalization in the host program or rebuild with TPU-MLIR's fused-preprocessing options and validate again.

[DO] Point to the two rows; emphasize “input contract”.

[TRANSITION] Step back and summarize what we can claim.

**[1:11:00–1:15:00] Slide 18 — Size vs accuracy: what these numbers prove**

[ON SCREEN] Size chart; ratios; verified vs not verified list.

[SAY] The size summary: INT8 cvimodel is 3.80 times smaller than FP32 ONNX, 4,897 bytes smaller than ORT static QDQ, and 1.94 times smaller than BF16. Accuracy on the same two thousand images is 97.80 for FP32 and 97.75 for INT8: minus 0.05 percentage points, one image. What is verified: compiler outputs, artifact sizes, layer checks, gates, and simulator accuracy. What is not verified: on-board latency, FPS, memory, camera preprocessing, and long-run stability. Do not mix the two-thousand-image 97.80 with Week 8's ten-thousand-image 98.49.

[DO] Point to chart and the two-column verified/not list; circle “not verified”.

[TRANSITION] Now put on the debugger hat.

**[1:15:00–1:20:00] Slide 19 — Failure clinic 1 — scale, processor, extension**

[ON SCREEN] Wrong scale evidence; wrong processor 111,720 B / cv183x; uppercase `.JPG` AssertionError; fixes.

[SAY] Three verified failures. First, passing 78.5655 as scale — the divisor — produced an input range of minus 2,618 to 17,415, calibration input threshold 17,415.73, and qscale 137.13. Fix: use 0.012728233. Second, using processor cv183x compiles and passes gates but produces a 111,720-byte cvimodel whose header says cv183x; the SG2002 needs cv181x. Fix: change the processor and check the header. Third, an uppercase `.JPG` test input raises an AssertionError because the test-input suffix whitelist is lowercase; rename to lowercase or pass an NPZ. The calibration folder loader is case-insensitive, but use lowercase everywhere.

[DO] Open a diagnostics log; point to the evidence lines.

[TRANSITION] Two more failure classes.

**[1:20:00–1:24:00] Slide 20 — Failure clinic 2 — calibration domain and ops**

[ON SCREEN] Noise calibration 97.35%; thresholds; unsupported op/dynamic shape; accuracy drop remedies; environment errors.

[SAY] Calibration on one hundred uniform noise images is a striking case: the build passes its gates and produces an identical 111,984-byte cvimodel, but two-thousand-image accuracy falls to 97.35 percent — 0.40 percentage points below good calibration, 0.45 below FP32. Thresholds shrink too: logits threshold 9.014 instead of 19.249, classifier 12.831 instead of 21.878. Unsupported ops or dynamic shapes cause transform errors or CPU fallback; check the supported list, fix shapes, inspect the layer list. For a real accuracy drop: representative calibration data, preprocessing check, more images, then BF16 or QAT/mixed precision; never lower tolerance to hide it. Environment errors: activate the venv if `model_transform.py` is not found or a helper such as `npz_tool.py` fails importing `tpu_mlir.python`; use `--network host` if pip DNS fails.

[DO] Point to the noise calibration numbers; list the escalation order.

[TRANSITION] Here is the plan for the board.

**[1:24:00–1:29:00] Slide 21 — Week 10 on-board validation plan**

[ON SCREEN] Copy cvimodel; cviruntime API sequence; parity check; measurements; not executed.

[SAY] Week 10 starts by copying the cvimodel to the LicheeRV Nano. The C API sequence: register the model, get input and output tensors, fill the input with the normalized tensor, forward, read ten fp32 logits, clean up. First check parity on `test_0.png`: argmax seven, and logits close to the simulator — the simulator difference against FP32 was 0.203 for INT8. Then measure latency and FPS with warm-up and repeated runs, report median and p95, record memory, and check camera preprocessing parity. Report board results separately from today's simulator numbers. None of this is executed in Week 9.

[DO] Trace the API sequence; circle “not executed in Week 9”.

[TRANSITION] Brief the assignment.

**[1:29:00–1:34:00] Slide 22 — Assignment briefing — 20-point cvimodel package**

[ON SCREEN] Deliverables; report requirement; rubric 20 points; self-check.

[SAY] The assignment is a twenty-point reproducible package: compile and validate an INT8 cvimodel using TinyCNN or your approved Week 8 package. Submit the ONNX model, a calibration image folder, the four commands with logs, the four artifacts, two-thousand-image simulator accuracy against FP32, artifact interpretation, failure-mode analysis, and a 400 to 600 word report with a “Tools used” disclosure. The rubric has six criteria: package completeness and reproducibility 4; transform and validation 4; calibration design 3; deploy and artifact interpretation 4; simulator evaluation and honest reporting 3; failure analysis and report 2. Self-check includes correct sizes and commands, gates logged, accuracy on the same subset, and simulator versus board kept separate.

[DO] Walk the rubric rows; show `assignment/assignment.md` and `rubric.md`.

[TRANSITION] Use the exercises to sharpen each skill.

**[1:34:00–1:39:00] Slide 23 — Exercises and troubleshooting clinic**

[ON SCREEN] Exercise list; troubleshooting list; “finish the lab notebook”.

[SAY] Three exercises practise the pieces: Exercise 1 audits the ONNX graph and preprocessing; Exercise 2 reads the calibration table, tensor info, and size/accuracy evidence; Exercise 3 assembles the commands and diagnoses failures. Solutions are available after an attempt. If your lab rebuild failed, check the common traps: venv activation, the onnx extra instead of all, host networking for pip, lowercase extensions, the processor flag, and calibration data for an accuracy drop. Finish the lab notebook, compare your sizes and accuracies with the verified run, and note any mismatch before the assignment.

[DO] Point students to `exercises/`; take questions.

[TRANSITION] Close the session.

**[1:39:00–1:45:00] Slide 24 — Wrap-up and exit ticket**

[ON SCREEN] Takeaway; exit ticket; Week 10 preview.

[SAY] Summary: lower the graph, calibrate on representative images, compile for cv181x, and validate on a held-out evaluation — then measure the board separately in Week 10. Exit ticket, two minutes: name two pieces of evidence that the INT8 cvimodel is ready for Week 10, and one thing Week 9 did not measure. Examples of evidence: seven of seven layer checks, gates passed, a 111,984-byte cv181x cvimodel, 97.75 percent on two thousand images, normalized-input parity. One thing not measured: on-board latency, FPS, memory, camera pipeline, or stability. Next week: board bring-up and first inference on the LicheeRV Nano. “A `.cvimodel` comes from a pipeline — lower the graph, calibrate on representative images, compile for the target, and validate. Compiler and simulator results are not on-board measurements.” Thanks, everyone.

[DO] Read the takeaway twice at the close; cut to presenter camera; hold 5 seconds.

[END]
