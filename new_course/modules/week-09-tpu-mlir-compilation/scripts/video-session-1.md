# Week 9 · Session 1 — Video recording script

## Why an NPU needs a compiler

| Field | Value |
|---|---|
| **Module** | Week 9 — Compiling for the SG2002 NPU with TPU-MLIR (From Scratch to Edge AI) |
| **Session** | 1 of 2 — Why an NPU needs a compiler |
| **Target runtime** | 105 minutes (fits a 90–120 minute slot) |
| **Slide count** | 26 slides (1–26, deck order) |
| **Slide deck source** | `modules/week-09-tpu-mlir-compilation/slides/session-1.md` (Marp Markdown; theme `slides/theme.css`) |
| **Exported deck** | `modules/week-09-tpu-mlir-compilation/slides/export/session-1.html` · `session-1.pptx` |
| **Recording assets** | Slides above; `slides/figures/deployment-pipeline.svg`; `slides/figures/compiler-lowering.svg`; `slides/figures/tpu-mlir-pipeline.svg`; `demos/artifacts/figures/size_comparison.png`; canonical numbers `demos/artifacts/tpu_mlir/tpu_mlir_results.json` |
| **Presenter** | Lead instructor, on camera (picture-in-picture) with 1080p slide screen-capture |
| **Format** | Recorded lesson: presenter camera + slide narration + live annotation + pause-and-attempt student activities; no live demo; 10-minute break at 0:47 |

**Takeaway sentence (read twice at the open and twice at the close):** “A `.cvimodel` comes from a pipeline — lower the graph, calibrate on representative images, compile for the target, and validate. The compiler's choices, not the ONNX file, decide what runs on the NPU.”

**Production notes**

- Screen-capture at 1080p (1920 × 1080, 30 fps); slide full-frame with the presenter in a corner picture-in-picture.
- Cursor highlighting on; point at the command flag or number being discussed; never park the pointer over an equation.
- Caption-friendly delivery: short sentences, steady pace, numbers read in groups (“thirty-three point three two eight five”, “one hundred eleven thousand, nine hundred eighty-four bytes”), explicit units (“bytes”, “percentage points”, “bytes per second” only for latency, never here). Pause at full stops and never talk over timed pauses.
- Define each acronym on first spoken use: ONNX, NPU, SoC, TOPS, INT8, FP32, BF16, MLIR, NPZ, KL, QDQ, API. Spell key terms on screen first: calibration, symmetric, threshold, qscale, zero point.
- Do not read slide text verbatim. Explain the “why”; paraphrase tables while pointing at the relevant row; use the worked arithmetic in Lessons Session 1 §5.
- Canonical numbers only, exactly as in `tpu_mlir_results.json`: 105,866 parameters; ONNX 425,503 B; 10 nodes, 5 operator types; mean 33.3285, scale 0.012728233; 120 calibration PNGs, 100 sampled, table 796 B, 8 ops, input threshold 2.8214865; 7/7 layers PASSED (2 EQUAL, 5 CLOSE); INT8 cvimodel 111,984 B; BF16 cvimodel 217,624 B; gates cosine 0.999923 / Euclidean 0.982147 / SQNR 35.12 dB for INT8 and 0.999997 / 0.995985 for BF16; size ratios 3.80× and 1.94×; 1.96× is FP32/BF16; 2,000-image simulator accuracies 97.80% / 97.75% / 97.75%; ablation 99.5% vs 94.5%; wrong scale 17,415.73 and 137.13; wrong processor 111,720 B and platform cv183x; noise calibration 97.35%. Latency is not measured in Week 9.
- `[PAUSE]` cues are real silent holds; keep the question slide or timer card up and do not fill the silence. Timestamps are targets for a live-recorded session: the scripted spoken narration (about 2,733 words) covers the core explanations, while timed pauses, student activities, checkpoints, and the break occupy the rest of each segment; do not pad the narration to fill time.

---

## Run of show

| Timestamp range | Slide number(s) | Segment title | Mode |
|---|---|---|---|
| 0:00–0:07 | 1–4 | Welcome, roadmap, and why a graph needs a compiler | presenter camera + slide narration + student activity |
| 0:07–0:20 | 5–8 | What the compiler does to TinyCNN, operator support, pipeline | slide narration + student activity |
| 0:20–0:47 | 9–16 | `model_transform`, preprocessing, calibration, `model_deploy` | slide narration + student activity |
| 0:47–0:57 | — | Break | break |
| 0:57–1:19 | 17–21 | Artifacts, INT8 package, size accounting, BF16, toolchain setup | slide narration + student activity |
| 1:19–1:39 | 22–25 | Failure modes, diagnosis checkpoint, runtime preview, misconceptions | student activity + slide narration |
| 1:39–1:45 | 26 | Summary, homework, and Session 2 preview | presenter camera + slide narration |

**Timing notes.** Timestamps match the deck's speaker notes and the session plan: welcome 0:00–0:07; lowering and pipeline 0:07–0:20; transform, preprocessing, calibration, and deploy 0:20–0:47; break 0:47–0:57; artifacts through toolchain 0:57–1:19; failure modes, checkpoint, runtime preview, and misconceptions 1:19–1:39; wrap-up 1:39–1:45. Checkpoint 1 follows the lowering diagram (0:11), Checkpoint 2 follows preprocessing (0:27), Checkpoint 3 is the calibration-table qscale at 0:42, and Checkpoint 4 follows the failure modes (1:24). The spoken `[SAY]` lines total about 2,733 words — roughly 20 minutes of continuous speech at 140 wpm — by design: the remaining segment time is for `[DO]` actions, silent `[PAUSE]` time, student work, answer discussion, and the break, not continuous talk.

---

## Detailed script

**[0:00–0:01:30] Slide 1 — Why an NPU needs a compiler**

[ON SCREEN] Title slide, session line, takeaway box.

[SAY] Welcome to Week 9. Last week we exported an FP32 model to ONNX and built a calibration set. Today we ask the next question: how does a high-level graph become something the SG2002 neural processing unit can actually execute? Here is our compass for both sessions. “A `.cvimodel` comes from a pipeline — lower the graph, calibrate on representative images, compile for the target, and validate. The compiler's choices, not the ONNX file, decide what runs on the NPU.” Let me say that again. “A `.cvimodel` comes from a pipeline — lower the graph, calibrate on representative images, compile for the target, and validate. The compiler's choices, not the ONNX file, decide what runs on the NPU.” No board is needed today. Session 2 is the lab where we run this pipeline on TinyCNN.

[DO] Read the takeaway twice; cut to presenter camera.

[TRANSITION] Let's place Week 9 on the road to the board.

**[0:01:30–0:03:30] Slide 2 — Where we are: from ONNX to the NPU**

[ON SCREEN] Deployment pipeline diagram; Week 8 ONNX and calibration images; Week 9 compiler; Week 10 on-board runtime.

[SAY] Read the diagram as four stages. Stage one trains in PyTorch. Stage two exports an FP32 ONNX model; Week 8 gave us `tinycnn_fp32.onnx`, four hundred twenty-five thousand, five hundred three bytes, and a folder of raw calibration images. Stage three is today: TPU-MLIR compiles that ONNX graph into a `.cvimodel`. Stage four is Week 10: we copy the cvimodel to the LicheeRV Nano and run it with `cviruntime` on the SG2002 NPU. Notice where we are: compiler stage, on a laptop. Not the board.

[DO] Point at stages two, three, and four; circle “Week 9: stage 3”.

[TRANSITION] Here is what you will be able to do by the end of today.

**[0:03:30–0:05:00] Slide 3 — Session 1 at a glance**

[ON SCREEN] LO bullets for LO1–LO8 (primary / introduced / preview); 105-minute agenda with break at 0:47 and checkpoint times 0:11, 0:27, 0:42, 1:24.

[SAY] Today's outcomes: explain why a graph needs a compiler and how operators lower and fuse; describe the CV181x pipeline and its artifacts; configure `model_transform` preprocessing correctly; explain symmetric INT8 calibration and read its table; set up the toolchain and diagnose common setup failures. We also introduce `model_deploy` and gates, and reading `tensor_info` and size/accuracy evidence; those two become primary in Session 2's lab. We preview the Week 10 `cviruntime` sequence and the simulator-versus-board boundary. The plan is seven minutes to frame it, thirteen minutes on why and how we compile, twenty-seven minutes on transform, calibration, and deploy, a ten-minute break at 0:47, twenty-two minutes on artifacts, size, and toolchain, twenty minutes on the failure clinic, runtime preview, and misconceptions, and six minutes to wrap up. Checkpoints are at 0:11, 0:27, 0:42, and 1:24.

[DO] Walk the outcomes; hold on “Break at 0:47”; point to the checkpoint times.

[TRANSITION] Start with the fundamental mismatch.

**[0:05:00–0:07:30] Slide 4 — A graph is not a program for an NPU**

[ON SCREEN] Comparison table ONNX/PyTorch graph vs SG2002 NPU; “The NPU does not execute ONNX.”

[SAY] Why can't we copy an ONNX file to the board and run it? Because ONNX and an NPU are different worlds. ONNX describes mathematics with generic operators and FP32 tensors; a runtime can interpret or compile it. The SG2002 NPU is a fixed integer engine: arrays of INT8 multiply-accumulate units, small local memories, a limited instruction set, and no Python or ONNX interpreter. It also expects static shapes. So a compiler must bridge the gap: lower each operator, fuse some of them, choose precision and scales, plan memory and tiling, and emit commands and weights. That bridge is TPU-MLIR.

[PAUSE 20 s] Ask: “Name two things the NPU cannot do with an ONNX file.” Timer card: “It does not interpret ONNX.”

[REVEAL] Share: no ONNX interpreter, no Python, limited operator set, static shapes, fixed integer datapath.

[DO] Point at the table rows; circle “compiler decides”.

[TRANSITION] Let's watch the compiler work on our TinyCNN graph.

**[0:07:30–0:11:00] Slide 5 — What the compiler does to TinyCNN**

[ON SCREEN] Lowering diagram: ONNX graph → MLIR → cvimodel package; TinyCNN 10 nodes, 5 op types, 105,866 parameters.

[SAY] Follow the three panels. On the left is the ONNX graph: ten nodes, five operator types, one hundred five thousand, eight hundred sixty-six parameters. In the middle, TPU-MLIR lowers them into MLIR: `top.Input` carries the preprocessing; `top.Conv` has `do_relu` set to true, so the separate ReLU node is absorbed; `top.MaxPool`; `top.Reshape` for Flatten; `top.MatMul` for Gemm. After calibration, these ops get quantized types and per-tensor scales. On the right is the cvimodel: INT8 weights and packed biases, command buffers, I/O tensors, qscales, and metadata — everything the runtime needs.

[PAUSE 30 s] Students write the five ONNX op types and predict which one disappears as a separate MLIR op.

[REVEAL] ReLU disappears into `Conv`/`MatMul` via `do_relu = true`; the MLIR `top.*` ops are Input, Conv, MaxPool, Reshape, MatMul, and Weight.

[DO] Trace each panel; annotate “fused ReLU” on the middle panel.

[TRANSITION] Let's check that mapping with a quick checkpoint.

**[0:11:00–0:13:30] Slide 6 — Checkpoint 1 — trace TinyCNN through the compiler**

[ON SCREEN] Three checkpoint questions; answers hidden.

[SAY] In pairs, sixty seconds. Question one: which ONNX operator disappears as a separate node in `tinycnn.mlir`, and where does it go? Question two: what does Flatten become? Question three: which runtime tensor holds the final logits, and what dtype does the caller receive?

[PAUSE 1:00] Students answer in pairs while the timer runs.

[REVEAL] Answers: ReLU is fused into Conv and MatMul with `do_relu = true`; Flatten becomes `top.Reshape`; the final logits are `logits_Gemm_f32`, which casts the int8 result to FP32, so the caller receives ten float32 values.

[SAY] Good. Hold on to the third answer: the final cast is why the output of a quantized model is still FP32 logits. We will see that tensor again in `tensor_info`.

[DO] Reveal each answer one at a time; point to the MLIR and tensor list references.

[TRANSITION] Lowering works for these five operators. What about operators the compiler does not know?

**[0:13:30–0:17:00] Slide 7 — Operator support, CPU fallback, and static shapes**

[ON SCREEN] Bullets: subset of ONNX/Caffe; CV18xx not TFLite; CPU fallback; static shapes; audit the graph.

[SAY] TPU-MLIR supports a broad but limited subset of operators and attributes. The CV18xx guide says the series supports ONNX and Caffe, not TFLite. If the graph contains an unsupported op or an unusual attribute, two things can happen: conversion can fail, or the op can be placed on the CPU. CPU fallback is risky because it adds memory copies and latency in the middle of the graph. So “it compiled” does not automatically mean “everything runs on the NPU” — inspect the layer list and `tensor_info`, and later profile on the board. Also, a cvimodel has static shapes: batch and resolution are fixed at compile time. A different shape needs a new compilation.

[PAUSE 30 s] Students list one operator they would be suspicious of in a camera model (for example adaptive pooling, custom ops, dynamic reshapes).

[REVEAL] Check the supported-operations appendix; replace or simplify suspicious ops; keep the graph static and standard.

[DO] Underline “static shapes” and “CPU fallback”.

[TRANSITION] Here is the whole pipeline on one slide.

**[0:17:00–0:20:00] Slide 8 — The TPU-MLIR CV181x pipeline**

[ON SCREEN] Pipeline diagram: ONNX → model_transform → MLIR + in_f32/top npz → run_calibration → cali table → model_deploy → INT8 cvimodel + tensor_info; BF16 branch; Week 10 box.

[SAY] Read the top row left to right. `model_transform.py` takes the ONNX model, shapes, mean, scale, pixel format, and a test image; it emits the top MLIR, the preprocessed test input `tinycnn_in_f32.npz`, and FP32 reference activations `tinycnn_top.npz`. `run_calibration.py` reads the MLIR and a folder of images and writes `tinycnn_cali_table`. `model_deploy.py` uses the calibration table, the test input, and the reference to build `tinycnn_cv181x_int8.cvimodel` plus `tensor_info`. The BF16 branch skips calibration. The bottom box is Week 10: copy the cvimodel to the board and run it with `cviruntime`.

[DO] Trace each arrow and box; point to the gate boxes.

[TRANSITION] Start with the first command.

**[0:20:00–0:23:00] Slide 9 — model_transform.py: the translation step**

[ON SCREEN] Command with `--input_shapes`, `--mean`, `--scale`, `--pixel_format`, `--test_input`, `--test_result`, `--mlir`; outputs and 7/7 result.

[SAY] `model_transform` is the translation step. The flags are a recipe: model name and ONNX file; input shape `[[1,1,28,28]]`; mean 33.3285; scale 0.012728233; pixel format gray; one test image; the reference result file; and the MLIR output. Inside, it does constant folding, shape inference, and ONNX simplification, and it writes a `top.Input` preprocessing node into the MLIR. It then compares the FP32 MLIR with the ONNX reference layer by layer on the preprocessed test image: seven compared, seven passed, two equal, five close, and the NPZ compare passes.

[PAUSE 20 s] Students predict what `tinycnn_in_f32.npz` contains before the next slide.

[REVEAL] It is the preprocessed `test_0.png` tensor — the image after mean and scale.

[DO] Run a pointer along each flag; write “mean/scale baked into MLIR” on the board.

[TRANSITION] That formula deserves its own slide.

**[0:23:00–0:27:00] Slide 10 — Preprocessing: mean and scale are a recipe**

[ON SCREEN] Formula `y = (pixel − mean) × scale`; MNIST derivation; table p=0/128/255; warning about 78.5655.

[SAY] TPU-MLIR's image node computes pixel minus mean, then multiplies by scale. Scale is a multiplier, not a divisor. Convert the Week 8 recipe by hand. Week 8 divides the pixel by 255, subtracts 0.1307, and divides by 0.3081. Rewrite that: subtract 0.1307 times 255, which is 33.3285, and multiply by one over 255 times 0.3081. The denominator is 78.5655, so the multiplier is 0.012728233. Check the endpoints: pixel zero gives minus 0.4242129; pixel 255 gives 2.8214865. If you pass 78.5655 as scale, you multiply by 78.5 instead of one over 78.5; the input range becomes minus 2,618 to 17,415, and the input threshold later becomes 17,415.73 with qscale 137.13 instead of 0.022216. That is why the verified run checks the input range.

[PAUSE 30 s] Students verify p=128 with a calculator: 128 divided by 255, minus 0.1307, divided by 0.3081 ≈ 1.2050009.

[REVEAL] 1.2050009, matching `(128 − 33.3285) × 0.012728233`.

[DO] Write both forms of the formula on the board; underline “multiplier”.

[TRANSITION] Try a conversion yourself.

**[0:27:00–0:30:00] Slide 11 — Checkpoint 2 — convert a normalization recipe**

[ON SCREEN] Two recipes to convert; answers hidden.

[SAY] Ninety seconds. First: a model expects pixel divided by 255, minus 0.5, divided by 0.5. What mean and scale does TPU-MLIR need? Second: a colour model expects `(p/255 − 0.485) / 0.229` per channel. What are the mean and scale?

[PAUSE 1:30] Students calculate; timer card up.

[REVEAL] First: mean 0.5 × 255 = 127.5; scale 1 / (255 × 0.5) = 1 / 127.5 = 0.007843137. Second: mean 0.485 × 255 = 123.675; scale 1 / (255 × 0.229) = 1 / 58.395 = 0.01712475 for each channel.

[SAY] Same pattern every time: mean is in pixel units; scale is one over the pixel range times the standard deviation.

[DO] Reveal both; write the general formula `mean_px = mean × 255`, `scale = 1 / (255 × std)`.

[TRANSITION] Shapes and the validation gate are the other half of the transform step.

**[0:30:00–0:33:00] Slide 12 — Shapes, pixel format, and the 7/7 validation gate**

[ON SCREEN] Input shape `[[1,1,28,28]]`; gray; test input/result; 7/7 PASSED (2 EQUAL, 5 CLOSE); gate is not accuracy.

[SAY] `--input_shapes [[1,1,28,28]]` must match the ONNX input exactly: batch one, one channel, twenty-eight by twenty-eight, NCHW. Pixel format gray is right for a one-channel image; camera models use rgb or bgr, and you must check the channel order. The test input is preprocessed with the mean and scale and saved as `tinycnn_in_f32.npz`; the reference activations are saved as `tinycnn_top.npz`. The 7/7 layer check is a strong sanity check for preprocessing, shapes, and lowering — but it uses one image, so it is not test accuracy.

[DO] Point at the validation lines; circle “one image”.

[TRANSITION] With a valid MLIR, we need activation ranges. That is calibration.

**[0:33:00–0:36:30] Slide 13 — Calibration: an image folder, not a tensor**

[ON SCREEN] Image-folder calibration; 100–1,000 images; preprocessing from MLIR; command; 100 of 120.

[SAY] Calibration is not training. It does not change weights; it runs representative images through the model and observes activation ranges so the compiler can choose clipping thresholds. The input is a folder of images, not a `.npz` tensor. The CV18xx guide says normally around one hundred to one thousand images. The command takes the MLIR, the dataset folder, the input count, and an output table. The FAQ confirms that `run_calibration` applies the preprocessing stored in the MLIR, so you do not pass mean or scale again. The shipped folder has 120 raw images; we sample 100; the table header records sample number 100. No labels are needed, and the test split stays held out.

[DO] Point to `--dataset calib`, `--input_num 100`, `-o tinycnn_cali_table`.

[TRANSITION] What does the table record, and how does it become scales?

**[0:36:30–0:40:00] Slide 14 — Symmetric INT8: thresholds and qscales**

[ON SCREEN] Symmetric INT8, zero point 0, qscale = T/127, quantize/dequantize, KL + auto-tune, examples.

[SAY] The CV18xx path supports BF16 and symmetric INT8. Symmetric means the zero point is zero. For each activation, calibration chooses a threshold T, and the scale is T divided by 127. Quantization divides the value by the scale, rounds, and clamps to minus 128 to 127; dequantization multiplies the integer by the scale. T comes from a KL divergence search over a 2048-bin histogram, then auto-tune; because outliers are clipped, T can be smaller than the largest observed activation. For TinyCNN, the input threshold 2.8214865 gives qscale 0.022216; the logits threshold 19.2492561 gives 0.151569. Week 8's ONNX Runtime QDQ scales are not reused: different scheme and different tool.

[PAUSE 20 s] Ask: “What is the zero point of TPU-MLIR symmetric INT8?” Answer: zero.

[DO] Write `q = clamp(round(x / (T/127)), -128, 127)`; circle “zero point 0”.

[TRANSITION] Read the actual table with me.

**[0:40:00–0:43:00] Slide 15 — Reading TinyCNN's calibration table**

[ON SCREEN] Eight-row calibration table with threshold, observed max, qscale; note on clipped rows.

[SAY] Eight calibrated operators. Read the input row first: threshold 2.8214865, observed range minus 0.424 to 2.821, qscale 0.022216 — exactly the normalized range. Now look for rows where the threshold is below the observed maximum: the first ReLU has threshold 4.459 below its observed max 4.871; the first MaxPool 4.579 below 4.871; the second ReLU 7.312 below 8.554. That is KL clipping: rare outliers are cut so more levels cover the bulk of the distribution. The table header records one hundred samples, KL method, 2048 bins, tune five, eight ops, and the file is 796 bytes.

[PAUSE 30 s] Checkpoint 3: students compute the qscale for the last logits tensor, 19.2492561 divided by 127.

[REVEAL] 0.151569.

[DO] Point to the clipped rows; write `T/127` next to one row; run Checkpoint 3 at 0:42.

[TRANSITION] Now deploy the calibrated MLIR to a cvimodel.

**[0:43:00–0:47:00] Slide 16 — model_deploy.py: gates before the .cvimodel**

[ON SCREEN] Deploy command; processor assign; two gates with metrics; output size 111,984 B; platform cv181x.

[SAY] The deploy command passes the MLIR, quantize INT8, the calibration table, the target processor cv181x, test input, test reference, tolerance 0.85 comma 0.45, and the output model. It assigns the processor chip cv181x in INT8 mode, imports the calibration table with asymmetric false, converts the top graph to TPU ops, groups layers, assigns addresses, and generates code. Two gates run. The first compares the quantized TPU output with the FP32 top reference on the test input: cosine 0.999923 and Euclidean 0.982147, well above the 0.85 and 0.45 thresholds; the printed SQNR is 35.12 decibels. The second compares the packed cvimodel simulator output with the TPU output and is exactly equal. The output is `tinycnn_cv181x_int8.cvimodel`, one hundred eleven thousand, nine hundred eighty-four bytes, with platform cv181x in its header. That is the end of the pre-break material.

[DO] Point at the gate lines and the output file; hold on the break slide note.

[TRANSITION] We take a ten-minute break at 0:47. When we return, we will open the artifacts.

**[0:47–0:57] Break — 10 minutes**

[BREAK — 10 minutes]

Keep a timer card on screen: “Break · resume at 0:57 · Session 1 continues with the artifacts”. Do not narrate over the break. Resume with Slide 17 at 0:57.

**[0:57:00–1:02:00] Slide 17 — The four artifacts and what each one is for**

[ON SCREEN] Artifact roles table: `.mlir`, `_cali_table`, `_tensor_info.txt`, `.cvimodel`; note on the two NPZ files.

[SAY] Welcome back. Fix four names. `tinycnn.mlir` is the textual FP32 intermediate representation: the preprocessing node, operations, shapes, and module metadata. `tinycnn_cali_table` holds the clipping thresholds and observed ranges. `tinycnn_cv181x_int8_tensor_info.txt` is the command-buffer layer list: tensor names, shapes, qtype, and qscale. And `tinycnn_cv181x_int8.cvimodel` is the binary package loaded by `cviruntime`: weights, biases, commands, and I/O metadata. Keep the two NPZ files in mind too: `tinycnn_in_f32.npz` is the preprocessed test input, and `tinycnn_top.npz` is the FP32 reference. When an assignment asks you to interpret the artifacts, this table is the map.

[DO] Point to each row; ask students to name which artifact holds preprocessing (the MLIR).

[TRANSITION] Let's look inside the compiled package.

**[1:02:00–1:07:00] Slide 18 — Inside the INT8 package: layers and qscales**

[ON SCREEN] Runtime tensor table: 8 rows with id, tensor, shape, qtype, qscale; note 13 rows total, 5 ignored.

[SAY] `tensor_info` has thirteen rows, but five are packed weight or bias loads marked ignore true. The eight runtime rows are the data path. Input `load_0` is int8 at qscale 0.022216. The first conv plus ReLU and the MaxPool use qscale 0.036059; the second group uses 0.067357. Why those numbers? They are the MaxPool thresholds 4.5794709 and 8.5543261 divided by 127, because the compiler fused conv, ReLU, and MaxPool into one group. The classifier ReLU uses 0.172265; the int8 logits use 0.151569; then `logits_Gemm_f32` casts them to fp32 with qscale 1.0. Seven int8 runtime tensors, one fp32 output, and all seven compute layers are present.

[PAUSE 30 s] Students find the calibration row that explains qscale 0.036059.

[REVEAL] The features.2 MaxPool row: 4.5794709 / 127 = 0.036059.

[DO] Point to row 3/4 and the matching calibration row; circle `logits_Gemm_f32`.

[TRANSITION] Now count the bytes.

**[1:07:00–1:11:00] Slide 19 — Size accounting: 425,503 → 111,984 bytes**

[ON SCREEN] Size bar chart; 3.80×, 1.94×, 1.96×, 4,897 B, 6,118 B; file size vs runtime memory.

[SAY] The FP32 ONNX file is four hundred twenty-five thousand, five hundred three bytes. The INT8 cvimodel is one hundred eleven thousand, nine hundred eighty-four bytes. Divide: 3.80 times smaller, or 73.68 percent smaller. The BF16 cvimodel is two hundred seventeen thousand, six hundred twenty-four bytes: 1.94 times larger than INT8, and 1.96 times smaller than FP32 ONNX. Watch the direction: 1.96 is FP32 over BF16, not BF16 over INT8. Week 8's ONNX Runtime static QDQ file is 116,881 bytes, so the cvimodel is 4,897 bytes smaller. The raw INT8 weights are 105,866 bytes; the cvimodel adds 6,118 bytes for scales, biases, command buffers, and metadata. Remember: file size is not runtime memory; activations, runtime overhead, and Linux still share the board's 256 mebibytes.

[DO] Point at each bar; write the four ratios; circle “file size ≠ runtime memory”.

[TRANSITION] What if INT8 accuracy is not enough? Meet BF16.

**[1:11:00–1:14:00] Slide 20 — BF16: a bigger, higher-precision branch**

[ON SCREEN] BF16 command with no calibration table; 217,624 B; gates; 97.75%; fallback; INT8 rating.

[SAY] The BF16 branch skips calibration: you specify the MLIR, quantize BF16, processor cv181x, test input and reference, tolerance, and the model name. It builds a 217,624-byte cvimodel, and the gates are slightly closer to FP32: cosine 0.999997 and Euclidean 0.995985. On the same two thousand images, BF16 scores 97.75 percent, the same as INT8 at two decimals, versus 97.80 for FP32. BF16 is useful as an accuracy fallback if INT8 drops too far on a harder task, but it is 1.94 times larger, and the SG2002 NPU's 1 TOPS rating is for INT8. Treat BF16 as a fallback to validate on the board, not a free upgrade.

[DO] Point to “no calibration table” and the size; contrast INT8 vs BF16.

[TRANSITION] Before the lab, let's set expectations about the toolchain.

**[1:14:00–1:19:00] Slide 21 — Toolchain setup: Docker + venv, and three traps**

[ON SCREEN] Docker image, venv packages, separate host lab; three traps: `[all]`, venv activation/PATH, container DNS.

[SAY] The toolchain is a Docker image plus a virtual environment. The image is `sophgo/tpuc_dev:v3.4`, with Python 3.10 inside. Inside it, create a venv and install `tpu_mlir[onnx]==1.28.1`, `psutil`, and a CPU torch; the verified banner is TPU-MLIR v1.28.1-20260429. Keep the host notebook environment at Python 3.12 with ONNX 1.17 and ONNX Runtime 1.20, separate from the container venv. Three traps. First, `tpu_mlir[all]` pulls paddlepaddle and paddle2onnx, which we do not need for ONNX and which can fail; use the onnx extra. Second, if the venv is not activated, `model_transform.py` is not on the path and you get command not found; or, if a helper subprocess such as `npz_tool.py` runs with the wrong Python, it fails with `ModuleNotFoundError: No module named 'tpu_mlir.python'`. Activate the venv first. Third, if pip inside the container cannot resolve hosts, use Docker's host networking: `--network host`. The lab notebook automates the correct invocation.

[DO] Show the three trap lines; point to the exact package names.

[TRANSITION] With a working toolchain, what goes wrong most often?

**[1:19:00–1:24:00] Slide 22 — Five failure modes and how to read them**

[ON SCREEN] Failure table: wrong scale, wrong processor, unrelated calibration, uppercase `.JPG`, unsupported op; accuracy drop note.

[SAY] Read these as diagnostic patterns. One: input threshold 17,415.73 and qscale 137.13 — the divisor 78.5655 was passed as scale; use 0.012728233. Two: the build succeeds with a 111,720-byte file whose header says cv183x — the processor flag was wrong; the SG2002 needs cv181x. Three: gates pass, but held-out accuracy is 97.35 instead of 97.75 after calibration on random noise; calibration data must represent deployment. Four: an `AssertionError` about `file.endswith('.npy')` with an uppercase `.JPG` test input; rename lowercase or pass `.npz`. Five: a transform error or an unexpected CPU layer for adaptive pooling or dynamic shapes; replace the op with a supported equivalent and fix shapes. For a real accuracy drop, improve calibration data and check preprocessing, then consider BF16 or QAT/mixed precision. Never fix a real drop by lowering tolerance.

[PAUSE 45 s] Students pick the failure they think is most dangerous and explain why to a partner.

[REVEAL] Wrong processor and unrelated calibration are especially dangerous because the build gates pass; they need header/held-out checks.

[DO] Point to the evidence column; underline “gates pass” rows.

[TRANSITION] Test yourself on three pieces of evidence.

**[1:24:00–1:29:00] Slide 23 — Checkpoint 4 — diagnose the evidence**

[ON SCREEN] Three mini-cases; answers hidden.

[SAY] Give the cause and the next step for each. One: the calibration table's input row shows threshold 17,415.7324 and qscale 137.13. Two: deploy succeeds and writes a 111,720-byte cvimodel; its header says cv183x. Three: gates pass on the test image, but two-thousand-image accuracy is 97.35 percent after calibration on random noise images.

[PAUSE 1:30] Pair discussion; timer card up.

[REVEAL] One: the scale multiplier error; regenerate with 0.012728233. Two: wrong processor cv183x; recompile with cv181x. Three: calibration-data mismatch; recalibrate on representative images and evaluate on a held-out set. None of these is caught by the 7/7 transform check alone.

[DO] Reveal one at a time; note the evidence to cite.

[TRANSITION] The cvimodel is ready for Week 10. Here is how it will run.

**[1:29:00–1:34:00] Slide 24 — Week 10 preview: running the cvimodel with cviruntime**

[ON SCREEN] C API sequence; `CVI_TENSOR`; normalized input contract; “not executed in Week 9”.

[SAY] In Week 10 we will use the `cviruntime` C API from `cviruntime.h`. Register the model to get a handle. Ask for the input and output tensor arrays. Fill the input tensor's memory with the preprocessed float32 tensor — the normalized input contract we verified. Call `CVI_NN_Forward`. Read the ten fp32 logits from the output tensor. Finally, call `CVI_NN_CleanupModel`. The `CVI_TENSOR` struct carries memory pointer, shape, format, qscale, zero point, and pixel format. TPU-MLIR also supports fused preprocessing options for camera pipelines, but our verified build does not use them. This is a preview: no board was used in Week 9, and no on-board latency was measured.

[DO] Read the six C lines in order; circle “normalized input contract”.

[TRANSITION] Let's clear up five common misconceptions.

**[1:34:00–1:39:00] Slide 25 — Common misconceptions**

[ON SCREEN] Five misconceptions and corrections: INT8 always faster; gate proves accuracy; ONNX is the NPU model; BF16 1.96× larger; calibration needs test labels.

[SAY] Five corrections. One: INT8 is not automatically faster; it needs INT8 hardware. Week 8's dynamic INT8 was slower than FP32 on a desktop CPU, and Week 9 has no NPU timing at all. Two: passing the tolerance gate does not prove accuracy; the gate uses one image. Three: the ONNX file is not the NPU model; the compiler lowers, quantizes, and schedules it into a different binary. Four: BF16 is 1.94 times larger than INT8; 1.96 is the FP32 ONNX file over BF16. Five: calibration does not need the labelled test set; it needs an unlabelled, representative image folder, and the test split stays held out.

[PAUSE 20 s] Ask students to restate the BF16/INT8 ratio correctly.

[REVEAL] 217,624 / 111,984 = 1.94; 425,503 / 217,624 = 1.96.

[DO] Cross out each misconception as you correct it.

[TRANSITION] Let's close.

**[1:39:00–1:45:00] Slide 26 — Summary, homework, and Session 2 preview**

[ON SCREEN] Takeaway; verified vs not verified table; homework; Session 2 preview.

[SAY] Summary: lower the graph, calibrate on representative images, compile for cv181x, and validate with a held-out evaluation. The compiler decides what runs on the NPU. Week 9 verified the layer checks, calibration, both cvimodels, and simulator accuracy: 97.80 percent FP32, 97.75 percent INT8, 97.75 percent BF16 on two thousand images. Week 9 did not measure on-board latency, FPS, memory, camera preprocessing, or long-run stability; those are Week 10. Homework: Exercise 1, read the lessons, and bring your Week 8 ONNX model and calibration images. Session 2 is the lab: compile TinyCNN, inspect every artifact, run the 2,000-image evaluation, and diagnose failures. Exit ticket: name one thing the tolerance gate does not prove. “A `.cvimodel` comes from a pipeline — lower the graph, calibrate on representative images, compile for the target, and validate. The compiler's choices, not the ONNX file, decide what runs on the NPU.” See you in the lab.

[DO] Read the takeaway twice at the close; cut to presenter camera; hold 5 seconds.

[END]
