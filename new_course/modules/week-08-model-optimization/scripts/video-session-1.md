# Week 8 · Session 1 — Video recording script

## Thinking like an edge optimizer

| Field | Value |
|---|---|
| **Module** | Week 8 — Model Optimization in Practice (From Scratch to Edge AI) |
| **Session** | 1 of 2 — Thinking like an edge optimizer |
| **Target runtime** | 105 minutes (fits a 90–120 minute slot) |
| **Slide count** | 27 slides (1–27, deck order) |
| **Slide deck source** | `modules/week-08-model-optimization/slides/session-1.md` (Marp Markdown; theme `slides/theme.css`) |
| **Exported deck** | `modules/week-08-model-optimization/slides/export/session-1.html` · `modules/week-08-model-optimization/slides/export/session-1.pptx` |
| **Recording assets** | Slides above; quantization mapping diagram `shared/diagrams/quantization-mapping.svg`; canonical numbers `modules/week-08-model-optimization/demos/artifacts/benchmark_results.json`; benchmark chart `modules/week-08-model-optimization/demos/artifacts/benchmark_chart.png` (reference only; shown in Session 2); no demo notebooks in Session 1 |
| **Presenter** | Lead instructor, on camera (picture-in-picture) with 1080p slide screen-capture |
| **Format** | Recorded lesson: presenter camera + slide narration + live annotation + pause-and-attempt student activities; no live demo; 10-minute break at 0:47 |

**Takeaway sentence (read twice at the open and twice at the close):** “Optimization is an evidence-based trade-off: measure model size, accuracy, and latency before and after every change, and only trust numbers you measured fairly.”

**Production notes**

- Screen-capture at 1080p (1920 × 1080, 30 fps); slide full-frame with the presenter in a corner picture-in-picture.
- Cursor highlighting on; point at the number being discussed and annotate the formula card and number line; never park the pointer over an equation.
- Caption-friendly delivery: short sentences, steady pace, numbers read in groups (“one hundred five thousand, eight hundred sixty-six”), explicit units (“bytes”, “decimal megabytes”, “mebibytes”, “percentage points”); pause at full stops and never talk over timed pauses.
- Define each acronym on first spoken use: SoC, NPU, TOPS, INT8, FP32, FP16, MB/MiB, ONNX, MAC, FLOPs, FPS, PTQ, QAT, QDQ, GPU. Spell key terms on screen first: affine, symmetric, asymmetric, per-channel, calibration.
- Do not read slide text verbatim. Explain the “why”; use the lesson’s analogies and worked arithmetic; paraphrase each table while pointing at its row.
- Read the Week 8 takeaway twice at the open and twice at the close, slowly.
- Canonical numbers only, exactly as in `benchmark_results.json` and the instructor guide: 105,866 parameters; 423,464 B of FP32 weights; ONNX files 425,503 / 113,843 / 116,881 B; 3.74× and 3.64× smaller; accuracies 98.49% / 98.48% / 98.44%; medians 0.0394 / 0.0592 / 0.0236 ms; 2,039 B overhead; 1.371 × 10⁻⁶ max absolute difference. Latency is machine-dependent; make no unscripted claim about other hardware.
- `[PAUSE]` cues are real silent holds; keep the slide or timer card up and do not fill the silence. Timestamps are targets for a live-recorded session: the scripted spoken narration (about 4,100 words) covers the core explanations, while timed pauses, live annotation, student activities, checkpoints, and the break occupy the rest of each segment; do not pad the narration to fill time.

---

## Run of show

| Timestamp range | Slide number(s) | Segment title | Mode |
|---|---|---|---|
| 0:00–0:07 | 1–4 | Welcome, roadmap, and the SG2002 memory budget | presenter camera + slide narration + student activity |
| 0:07–0:27 | 5–11 | Measure before you optimize, with Checkpoint 1 | slide narration + student activity |
| 0:27–0:47 | 12–14 | The optimization toolbox: pruning, distillation, resolution, quantization | slide narration + student activity |
| 0:47–0:57 | — | Break | break |
| 0:57–1:25 | 15–21 | Quantization deep dive: affine map, worked examples, calibration, methods | slide narration + student activity |
| 1:25–1:40 | 22–25 | Checkpoint 2, answers, and common misconceptions | student activity + slide narration |
| 1:40–1:45 | 26–27 | Key takeaways, homework, and Session 2 preview | presenter camera + slide narration |

**Timing notes.** Timestamps match the deck’s notes and the session plan: roadmap 0:00–0:07; measurement 0:07–0:27 (Checkpoint 1, 4–5 minutes including its walkthrough, right after FLOPs); toolbox 0:27–0:47; break 0:47–0:57; deep dive 0:57–1:25; checkpoints and misconceptions 1:25–1:40 (Checkpoint 2: 4 minutes for part 1 plus 2 minutes of pair discussion); wrap-up 1:40–1:45. Activity blocks combine independent calculation, pair discussion, and timed pauses. The spoken `[SAY]` lines total about 4,100 words — roughly 29–30 minutes of continuous speech at 140 wpm — by design: the remaining segment time is for `[DO]` actions, silent `[PAUSE]` time, student work, answer discussion, and the break, not continuous talk.

---

## Detailed script

**[0:00–0:01:30] Slide 1 — Thinking like an edge optimizer**

[ON SCREEN] Title slide, session line, takeaway box.

[SAY] Welcome to Week 8. Last week we asked why edge AI needs optimization: memory, compute, and power. Today we start answering the harder question — how do we make a model fit, and how do we prove we improved it? Here is our compass for both sessions. “Optimization is an evidence-based trade-off: measure model size, accuracy, and latency before and after every change, and only trust numbers you measured fairly.” Let me say that again. “Optimization is an evidence-based trade-off: measure model size, accuracy, and latency before and after every change, and only trust numbers you measured fairly.” By the end of today you can estimate weight memory, count a convolution’s arithmetic, and compute an affine quantization by hand. Session 2 is the lab where those estimates become measurements. No board is needed today.

[DO] Read the takeaway twice; cut to presenter camera.

[TRANSITION] Let’s place Week 8 on the road to the board.

**[0:01:30–0:03:30] Slide 2 — Where we are: from theory to a deployable model**

[ON SCREEN] Weeks 7–12 roadmap table; Week 8 highlighted; Week 9 TPU-MLIR and `.cvimodel`.

[SAY] Read the table as a pipeline, not a list. Week 7 named the constraints. Week 8 produces two concrete artifacts: an FP32 model in ONNX, the Open Neural Network Exchange format, and a set of calibration images. Week 9 compiles that FP32 ONNX model for the neural processing unit, or NPU, using TPU-MLIR, the NPU compiler, which emits a `.cvimodel` file. Week 10 runs that file on the LicheeRV Nano. Week 12 is the capstone. Notice where “measure” sits: between theory and deployment. Everything in Week 9 depends on getting the model and the calibration images right here.

[DO] Point Week 7 → Week 8 → Week 9 → Week 10; circle “measure”.

[TRANSITION] Here is what you will be able to do today.

**[0:03:30–0:05:00] Slide 3 — Session 1 at a glance**

[ON SCREEN] LO1–LO5 bullets; agenda with break at 0:47.

[SAY] Five outcomes today. You will estimate parameter memory in FP32 — 32-bit floating point — FP16, 16-bit float, and INT8, 8-bit integer; explain latency, throughput in frames per second, and the size–accuracy–latency trade-off; compare four optimization levers; compute affine quantization with a scale and a zero point; and choose between dynamic quantization, static post-training quantization — PTQ — and quantization-aware training, QAT, for an NPU target. Here is the shape of the session. We measure for about twenty minutes, spend twenty minutes on the toolbox, take a ten-minute break at 0:47, spend twenty-eight minutes on the quantization deep dive, then use the last fifteen minutes before wrap-up for the second checkpoint and the misconceptions. There is also a short checkpoint right after the arithmetic. Session 2 turns every calculation into a measurement.

[DO] Walk the objectives, then the agenda; hold on “Break (10)”.

[TRANSITION] First, the budget that makes all of this necessary.

**[0:05:00–0:07:00] Slide 4 — The edge question: what has to fit?**

[ON SCREEN] SG2002: 1 TOPS INT8 NPU, 256 MiB shared with Linux; Week 6 CNN 666,538 parameters at 2.67 / 1.33 / 0.67 MB; 30M detector 120.0 MB FP32.

[SAY] Start with the board. The LicheeRV Nano’s SG2002 system-on-chip — SoC — contains a neural processing unit, an NPU, rated at one TOPS: one trillion operations per second, for INT8, 8-bit integer arithmetic. It also has 256 mebibytes of memory, shared with Linux. The vendor spec writes “256 MB”, but the board reports binary mebibytes, so we say 256 MiB and we keep headroom. Now look at models. Our Week 6 CIFAR-10 convolutional neural network — a CNN — has 666,538 parameters: 2.67 decimal megabytes in 32-bit floating point, FP32; 1.33 MB in 16-bit FP16; 0.67 MB in INT8. A 30-million-parameter detector would be 120.0 MB in FP32 — 114.4 MiB — nearly half the board before Linux and activations. So weights, activations, runtime, and Linux must all fit together. Why is that a problem, and what could we change?

[PAUSE 45 s] Students write two reasons; timer card “Why doesn’t 120 MB fit on 256 MiB?”

[REVEAL] Share: 114.4 MiB; activations scale with input; Linux shares the memory.

[DO] Point to 256 MiB, then 120.0 MB; underline “shared with Linux”.

[TRANSITION] To reason without a benchmark, count what is stored and computed.

**[0:07:00–0:11:00] Slide 5 — Measure first: parameter memory**

[ON SCREEN] Parameter vs activation; formula card; TinyCNN/CIFAR-10 table; MB/MiB note.

[SAY] A parameter is a learnable weight or bias. After training it is fixed, and it lives in the model file. An activation is an intermediate tensor produced during inference. Its memory is not fixed: it grows with input size and batch size. That is why we separate them. Derive the formula live: weight bytes equal parameter count times bytes per parameter. FP32 stores each number in four bytes, FP16 in two, INT8 in one. Take TinyCNN, our model for the week. Before I reveal the table, predict its INT8 weight size: 105,866 parameters times one byte.

[PAUSE 1:00] Students predict TinyCNN’s INT8 weight size (105,866 × 1 byte) for 30 seconds, then compare with the revealed 105,866 B and 0.106 MB.

[SAY] The answer is 105,866 bytes, about 0.106 MB. In FP32 it is 105,866 times four — 423,464 bytes, or 0.423 MB. Now the unit trap. A decimal megabyte is one million bytes; a mebibyte is 2 to the twentieth, 1,048,576 bytes. The ratio is 1.048576: a byte count reads about 4.6 percent smaller in MiB, which is the same fact as one mebibyte being 4.86 percent larger than one decimal megabyte. TinyCNN’s 0.423 MB is 0.404 MiB, and the 30-million-parameter detector’s 120.0 MB is 114.4 MiB. State the unit every time.

[DO] Write formula; cover INT8 column; reveal; underline 423,464.

[TRANSITION] Weights are only part of the bill.

**[0:11:00–0:13:30] Slide 6 — A model file is not the whole memory bill**

[ON SCREEN] File = weights + metadata, never activations; +2,039 B (+0.48%); 224×224 RGB = 602,112 B; 16 channels = 3,211,264 B (3.2 MB).

[SAY] This slide is the most common budgeting mistake, so slow down. A model file contains weights and graph metadata: names, shapes, operator fields. It never contains activation buffers. Check the arithmetic: a 224 by 224 RGB — red, green, blue — input is 224 times 224 times 3, which is 150,528 values. At four bytes each that is 602,112 bytes, about 0.60 MB for one image. Give that tensor 16 channels — 16 times 224 times 224 times 4 bytes, which is 3,211,264 bytes — and you are at about 3.2 MB. That can dwarf a 0.4 MB model file. The FP32 file is 425,503 bytes against 423,464 bytes of raw weights; the 2,039-byte gap is graph metadata, 0.48 percent. So answer “will it fit?” with a runtime budget: weights plus activation buffers plus runtime overhead plus the operating system.

[PAUSE 30 s] Verify 224 × 224 × 3 × 4 = 602,112 B; name the unit.

[DO] Annotate the multiplication; circle “never”.

[TRANSITION] Do real files shrink by four? Look at what we measured.

**[0:13:30–0:16:00] Slide 7 — Measured ONNX file sizes: why not exactly 4×?**

[ON SCREEN] Table 425,503 / 113,843 / 116,881 B; 1.00× / 3.74× / 3.64×; static +3,038 B (~2.7%).

[SAY] Ask the question with me: if INT8 weights are four times smaller, will the ONNX file be exactly one quarter of the FP32 file? Write down yes or no.

[PAUSE 30 s] Students predict whether the ONNX file will be exactly one quarter of the FP32 file.

[SAY] No. Raw INT8 weights are indeed four times smaller: 105,866 bytes against 423,464 bytes. But the measured files shrink 3.74 times for the dynamic model and 3.64 times for the static model. Why? The files also carry graph metadata, plus scales, zero points, and QDQ nodes — QuantizeLinear to DequantizeLinear — and a few tensors that are not one-byte weights. Static is 3,038 bytes, about 2.7 percent, larger than dynamic, because it writes those quantization parameters explicitly into the graph. That is the price of fixed scales an NPU compiler can use. Report measured size, not the theoretical four times. File sizes reproduce from the shipped checkpoint; latency does not, because it depends on the machine.

[REVEAL] Reveal the INT8 rows; point to 3.74× and 3.64×.

[DO] Cover INT8 rows until after the pause; underline 3,038 B.

[TRANSITION] Size is one axis. The other is time.

**[0:16:00–0:19:00] Slide 8 — Latency: one timing is not a measurement**

[ON SCREEN] Latency/FPS; median/p95; 100 warm-up + 1,000 timed; medians 0.0394 / 0.0592 / 0.0236 ms; desktop note.

[SAY] Latency is the time for one inference at batch 1, usually in milliseconds. Throughput is frames per second, or FPS, and at batch 1 it is simply 1,000 divided by latency in milliseconds. For the FP32 median, 1,000 divided by 0.0394 is about 25,400 frames per second — ignoring camera capture, preprocessing, and post-processing. One timing is not a measurement. Report the median, the typical run, and the p95, the threshold that 95 percent of runs meet or beat, so five percent are slower. Warm up first: the reference discards 100 warm-up runs, then times 1,000. Keep machine, runtime, thread settings, and dtype constant, and never compare numbers measured under different conditions. Look at the table: FP32 0.0394 median, dynamic 0.0592, static 0.0236. Hold that middle number — it is the surprise of the week.

[PAUSE 45 s] Compute static FPS (≈ 42,400); write one sentence on p95.

[DO] Point along the table; annotate “median vs p95”; circle the desktop note.

[TRANSITION] Time depends on arithmetic. How do we count it?

**[0:19:00–0:22:00] Slide 9 — FLOPs and MACs: counting the arithmetic**

[ON SCREEN] FLOPs vs MAC (1 MAC = 2 FLOPs); convolution formula; 903,168 and 442,368 MACs; 1.81 µs floor.

[SAY] FLOPs, floating-point operations, count arithmetic. A MAC, a multiply–accumulate, counts one multiplication plus one addition as a single step. So one MAC is two FLOPs. For a dense convolution, multiply output height and width by output channels, input channels, and kernel area. Work the first example on your paper: 14 times 14 times 32 times 16 times 3 times 3.

[PAUSE 60 s] Students compute the first example on paper.

[SAY] That is 903,168 MACs; double it for 1,806,336 FLOPs, about 1.81 million FLOPs. The second: 32 times 32 times 16 times 3 times 3 times 3 is 442,368 MACs, 884,736 FLOPs. H and W are output sizes because we count output positions. Biases add one addition per output — negligible here, but they still count as parameters. Against one TOPS, 1.81 million FLOPs is 1.81 microseconds at peak — a floor, not a prediction. Memory movement and underused units add time. FLOPs compare architectures; they do not predict latency.

[PAUSE 60 s] Students finish the second example; presenter checks both numbers aloud.

[DO] Write the chain; circle “output” in H and W; underline “1 MAC = 2 FLOPs”.

[TRANSITION] Let’s combine size and arithmetic before changing the model.

**[0:22:00–0:25:00] Slide 10 — Checkpoint 1 — estimate before you benchmark**

[ON SCREEN] Two problems: Week 6 CNN size; 3×3 conv, 32→64 channels, 8×8 output.

[SAY] Two problems, paper only. Problem 1: the Week 6 CIFAR-10 network has 666,538 parameters. Find the INT8 weight bytes, express that in MB, compare it with FP32 raw weights, and answer whether the quantized ONNX file will be exactly four times smaller. Problem 2: a 3×3 convolution with 32 input channels, 64 output channels, and an 8×8 output. Find the MACs, the FLOPs, and the factor change if the output were 4×4. Check units first, then the formula.

[PAUSE 2:30] Students work on paper; timer card “Checkpoint 1 — 2:30”; presenter silent. With the 2-minute answer walkthrough this is the notes’ 4–5 minute checkpoint.

[DO] Advance after the timer; reveal nothing here.

[TRANSITION] Time’s up. Let’s check the arithmetic.

**[0:25:00–0:27:00] Slide 11 — Checkpoint 1 — answers**

[ON SCREEN] Answers: 666,538 B; 0.67 MB; 4× raw; not 4× file; 1,179,648 MACs; 2.36 MFLOPs; quarter at 4×4.

[SAY] Problem 1. Part a: one byte per parameter gives 666,538 bytes. Part b: divide by one million — 0.667 MB, which rounds to 0.67 MB; the binary value is 0.636 MiB, from 666,538 divided by 1,048,576. Part c: FP32 is four bytes per parameter, 2,666,152 bytes, 2.67 MB, so raw weights are exactly four times smaller. Part d: no. Files also carry graph metadata, scales, zero points, and possibly tensors that are not one-byte weights. TinyCNN shrank 3.74 times dynamic and 3.64 times static; expect a little under four and report the measured size. Problem 2. Part a: 8 times 8 times 64 times 32 times 3 times 3 equals 1,179,648 MACs. Part b: double it — 2,359,296 FLOPs, about 2.36 MFLOPs. Part c: at 4×4, 4 times 4 times 64 times 32 times 3 times 3 is 294,912 MACs, exactly one quarter. Why? Halving each output dimension quarters the output area.

[REVEAL] Worked answers appear; point to each part.

[DO] Point to (1b), (1d), then (2a)–(2c).

[TRANSITION] Now that we can measure, what levers can we pull?

**[0:27:00–0:34:00] Slide 12 — The optimization toolbox: four levers, different trade-offs**

[ON SCREEN] Five-row trade-off table; bottom rule “change one factor at a time”.

[SAY] There are four levers here, not five: pruning splits into unstructured and structured. Read the table as a set of trades, not a menu of magic. Pruning removes weights — individual low-magnitude ones or whole filters. Knowledge distillation trains a small student to imitate a large teacher’s softened class probabilities; inference needs no special hardware. Input-resolution reduction shrinks height and width, and because convolution work scales with output area, halving both dimensions cuts MACs and activation memory roughly fourfold. Quantization lowers precision from FP32 to INT8: about four times smaller weights and integer throughput, but only where kernels support it. The rule at the bottom matters most: change one factor at a time. A common order is distillation, then pruning, then quantization, so any accuracy change is attributable. Now a quick practice round.

[DO] Point to each row; annotate “one change at a time”; cut to the practice card.

[ON SCREEN — practice card] “Match each failure to a lever, then name one risk. A: model does not fit. B: latency too high. C: file size only. D: small-model accuracy too low. E: excess sensor resolution.” Timer 4:00 for pairs plus 1:00 to share.

[PAUSE 5:00] Pairs match five cases and name a risk for 4:00; then two shares in the final minute.

[REVEAL] A: quantize; B: INT8 then structured pruning; C: quantization; D: distill; E: reduce input.

[TRANSITION] Let’s start with the lever people most often misunderstand: pruning.

**[0:34:00–0:40:00] Slide 13 — Pruning: removing weights is not always a speedup**

[ON SCREEN] Unstructured vs structured table; `l1_unstructured` keeps dense tensor + mask; Deep Compression 240 MB → 6.9 MB (35×).

[SAY] Pruning is where students expect magic, so be precise. Unstructured pruning removes individual low-magnitude weights. The result is a dense tensor with scattered zeros — and PyTorch keeps a mask alongside it. Dense hardware still multiplies by zero; without a sparse format the file does not shrink. That is exactly what Exercise 3 measures. Structured pruning removes whole filters or channels, which yields genuinely smaller dense tensors and real speedups on ordinary hardware, but the granularity is coarser and you usually need fine-tuning. The classic result, Deep Compression by Han and colleagues in 2015, shrank AlexNet from 240 MB to 6.9 MB, thirty-five times, without accuracy loss. But look at what it combined: pruning, quantization, and lossless Huffman coding. A pipeline, not pruning alone. If your only problem is file size, reach for quantization; unstructured pruning pays off only with sparse storage.

[PAUSE 3:00] Predict Exercise 3: accuracy, file size, and speed after 50% pruning and `prune.remove()` for 2:00, then two shares. Presenter note: before `prune.remove()`, PyTorch stores `weight_orig` plus a mask, so the checkpoint is larger.

[DO] Point to “dense tensor plus a mask”; annotate the 240 MB → 6.9 MB arrow.

[TRANSITION] Pruning changes which weights exist. Quantization changes how many bits each uses.

**[0:40:00–0:47:00] Slide 14 — Quantization: fewer bits, integer datapaths**

[ON SCREEN] FP32 → FP16 → INT8 (4×, 256 levels); 1 TOPS INT8 NPU; benefits/risks; 98.49% → 98.44% (−0.05 pp).

[SAY] Quantization is the hero of the week, but keep it as one lever among four. Going from a 4-byte weight to a 1-byte weight cuts weight storage and memory traffic by four; 8-bit integers give 256 levels, from 0 to 255, or minus 128 to 127 when signed. The SG2002 NPU is built from integer multiply–accumulate arrays rated at one TOPS for INT8 — FP32 is not its native mode. The benefits are roughly four times smaller weights, integer MAC throughput, and lower memory bandwidth. The costs are accuracy loss, calibration effort, and missing INT8 kernels or operator support. On MNIST — the handwritten-digit dataset — static INT8 moves 98.49 percent to 98.44 percent: minus 0.05 percentage points. Notice the unit — percentage points, not percent. On harder tasks, like detection, the drop can be much larger. That is why we measure. In pairs, name one benefit and one risk you would accept for each of the four levers, and be ready to say why the SG2002 makes quantization central.

[PAUSE 4:00] Pairs discuss one benefit and one risk per lever for 3:00; then two shares in the final minute; listen for percent vs percentage points.

[REVEAL] Integer datapath is the hardware reason; accuracy and operator support are the risks.

[DO] Point to “256 levels” and the 1 TOPS line; underline “−0.05 percentage points (pp)”.

[TRANSITION] Break time. When we come back, we open up the affine map.

---

[BREAK — 10 minutes]

[ON SCREEN — during the break] “Break — we return at 0:57” card, 10:00 countdown, two prompts: “1. What is a zero point for? 2. Why does the SG2002 prefer static scales?” Week 8 takeaway at the bottom; low music.

[DO] Stop lecture capture and keep the break card running; resume recording at 0:57.

[RE-ENTRY] “Welcome back. We stopped with the affine formula; now let’s pin down the scale and the zero point.”

[TRANSITION] Continue at Slide 15 at 0:57.

---

**[0:57:00–1:02:00] Slide 15 — Affine quantization: scale s and zero point z**

[ON SCREEN] Formula card for s, z, quantize, dequantize; error ≤ about s/2; clipping note.

[SAY] Affine quantization is a mapping between two number lines, built from two numbers. The scale s is the real value of one integer step: the real range width divided by the number of code steps. The zero point z is the integer code that represents real zero. To quantize, divide by s, round, add z, and clamp to the code limits. To dequantize, subtract z and multiply by s. Rounding snaps a value to the nearest grid point, spaced s apart, so the error is at most about s over two before clipping. Clipping is much worse than rounding: a value of 2.5 outside the calibrated range [-1.0, 2.0] clamps to code 255 and comes back as 2.0 — a half-unit error. The zero point shifts the grid so real zero lands on an exact integer code. For our example range [-1.0, 2.0] with unsigned 8-bit codes, what are s and z? Work it on paper.

[PAUSE 1:30] Derive s = 3/255 and z for [-1.0, 2.0]; timer card “Compute s and z”.

[DO] Write the four formulas, spelling “affine”; circle “clamp”.

[TRANSITION] Let’s see that mapping on a number line.

**[1:02:00–1:06:00] Slide 16 — The mapping, visually**

[ON SCREEN] Number-line diagram: real -1.0..2.0 → codes 0..255; code 85 = zero; x = 0.55 → q = 132 → x_hat = 0.55294.

[SAY] Follow the diagram from left to right. The real number line runs from minus 1.0 to 2.0; the integer code line runs from 0 to 255. The endpoints line up: code 0 represents minus 1.0, code 255 represents 2.0, and code 85 is real zero. Now trace the example. Take x equals 0.55. Divide by s: 0.55 divided by 0.0117647 is 46.75. Round to 47, add the zero point 85, and q equals 132. Dequantize: 0.0117647 times 132 minus 85 — times 47 — gives 0.55294. The error is plus 0.00294.

[PAUSE 1:30] Trace x = 0.55 yourself; check that q = 132 lies between 0 and 255 and that the error is smaller than s over two. Compare with the printed values.

[SAY] The formula card on the right is the whole method: compute s and z from the range, quantize with divide-round-add-clamp, dequantize with subtract-multiply. Notice that q equals 0 maps to minus 1.0 and q equals 255 maps to 2.0 for this range.

[DO] Trace the diagram; circle q = 132 and x_hat = 0.55294.

[TRANSITION] Now let’s run the table and check every error.

**[1:06:00–1:10:30] Slide 17 — Worked example: unsigned 8-bit on [-1.0, 2.0]**

[ON SCREEN] Unsigned table; s = 0.0117647, z = 85; s/2 = 0.00588; tie q = 8 vs Python/ORT q = 9.

[SAY] Let’s work x equals minus 0.25 step by step. Divide by s: minus 0.25 divided by 0.0117647 is minus 21.25. Round to minus 21. Add 85, and q is 64. Dequantize: 0.0117647 times 64 minus 85 — times minus 21 — is minus 0.24706. The error is plus 0.00294. Every error in the table is below s over two, 0.00588. Why does z equal 85 exist? For unsigned types, real zero must map to an integer code; here it is 85, and it round-trips exactly, so padding zeros stay zeros, and the full range uses all 256 codes. Forcing z equals 0 would clip the negatives. Now the tie case, and this is subtle. At x equals minus 0.90, x over s is minus 76.5. Our course rule for hand calculations rounds ties away from zero, so minus 76.5 goes to minus 77 and q equals 8 — the value in the table. Python’s built-in round and ONNX Runtime’s QuantizeLinear use round-half-to-even, so at this exact tie they return q equals 9. Non-tie values agree. Exercise 2 implements the tie rule explicitly; the quiz avoids tie values.

[PAUSE 2:00] Compute q and x_hat for x = 1.37 (q = 201, x_hat = 1.36471, error −0.00529); write the tie-rule note.

[DO] Write the quantize formula and “s/2 = 0.00588”; annotate tie row “course q = 8; Python/ORT q = 9”.

[TRANSITION] Unsigned is one choice. Weights usually use the symmetric signed version.

**[1:10:30–1:14:00] Slide 18 — Worked example: symmetric signed 8-bit on [-0.5, 0.5]**

[ON SCREEN] Symmetric table; s = 0.00393701, z = 0; −0.5 maps to −127, code −128 unused.

[SAY] Symmetric quantization sets the zero point to 0, so real zero is exact automatically. The scale uses the larger absolute endpoint divided by 127, not 128: 0.5 divided by 127 is 0.00393701. Check the examples. Minus 0.31 divided by s is about minus 78.74, which rounds to minus 79, and dequantizes to minus 0.31102. 0.20 divided by s is about 50.8, which rounds to 51, giving 0.20079. 0.50 divided by s is exactly 127, giving 0.50000. Notice that minus 0.5 maps to minus 127, not minus 128. Dividing by 127 keeps the positive endpoint exact; code minus 128 stays unused. That is a convention, and the quantizer and runtime must agree on it. Trained weights cluster near zero, so symmetric quantization — often per-channel — is natural for them. Outputs after a ReLU — a rectified linear unit, max of zero and x — are non-negative, so asymmetric quantization fits those activations.

[PAUSE 1:30] Compute q and x_hat for x = 0.20 and x = 0.50 without looking at the table.

[DO] Underline 127; circle “−0.5 maps to −127”; annotate “z = 0 → zero is exact”.

[TRANSITION] So which scheme should you use where — and how finely?

**[1:14:00–1:17:30] Slide 19 — Symmetric vs asymmetric; per-tensor vs per-channel**

[ON SCREEN] Symmetric/asymmetric table; per-tensor vs per-channel; [-1, 1] vs [-100, 100] example; `per_channel=True` for weights.

[SAY] Neither scheme is universally better; each matches a shape of data. Symmetric fixes the zero point at 0 and centers the range on zero, which suits weights that cluster around zero. Asymmetric computes the zero point and can represent arbitrary ranges, often with unsigned codes, which suits one-sided data such as post-ReLU activations. Now the second distinction: per-tensor versus per-channel. Per-tensor uses one scale and one zero point for the whole tensor. Per-channel uses one per channel — each output channel of a convolution, or each row of a weight matrix. Why does that matter? Suppose one channel spans minus 1 to 1 and another spans minus 100 to 100. A single per-tensor scale derived from 100 squeezes the first channel into a handful of codes; you lose resolution where the values are small. Per-channel gives each channel its own scale, at the cost of a few extra values and more complex kernels. In Session 2, `per_channel=True` applies to weights; activations stay per-tensor. Confirm what your toolchain supports; Week 9 shows TPU-MLIR’s expectations.

[PAUSE 1:30] Pairs answer: which scheme for weights, which for post-ReLU activations, and why per-channel helps.

[DO] Point to the table rows; draw two bars for [-1, 1] and [-100, 100].

[TRANSITION] Ranges have to come from somewhere. That is calibration.

**[1:17:30–1:21:00] Slide 20 — Calibration set: representative, not convenient**

[ON SCREEN] Forward passes only; training split; 100–500 inputs, demo 300/seed 42; preprocessing; record indices.

[SAY] Static quantization needs to know the range of every activation before deployment. It finds those ranges by running forward passes only — no gradients, no weight updates — over a small representative sample, recording minima and maxima. Five rules. Draw from the training split, never the test split, because the test set must stay held out. One hundred to five hundred inputs is a typical starting point; the demo uses 300 training images with seed 42. Match deployment preprocessing exactly: normalization, resize, channel order, dtype. Sample across classes and conditions, not one class or only clean images, and record the seed and indices. Narrow ranges clip; ranges stretched by an outlier coarsen ordinary values. Calibration is cheap, so choose deployment-like data. What goes wrong if you calibrate on test images? You contaminate the held-out estimate. Now design a calibration set for a traffic-sign detector in one sentence — which images, how many, and why.

[PAUSE 1:30] Write a one-sentence calibration plan for a traffic-sign detector; two shares.

[DO] Circle “training split only” and “forward passes only”; annotate “300 · seed 42”.

[TRANSITION] With calibration in hand, we compare the three methods.

**[1:21:00–1:25:00] Slide 21 — Dynamic, static PTQ, or QAT?**

[ON SCREEN] Dynamic/static PTQ/QAT table; path “static PTQ → audit → QAT”.

[SAY] Three methods. Dynamic quantization converts weights to INT8 ahead of time and computes activation scales during every inference. It needs no calibration data, which is convenient, but that per-inference work can outweigh the savings on a small CPU model — CPU means central processing unit. Treat it as a quick CPU baseline, not the NPU path. Static post-training quantization freezes activation scales from calibration data; that fixed-point graph is exactly what an INT8 NPU expects. It is the standard starting point. Quantization-aware training, QAT, simulates quantization during training so the weights adapt to rounding error. It costs the most and is the fallback when static PTQ loses too much accuracy — and even then, validate on the held-out test set. For an INT8 NPU the order is: static PTQ first, then audit calibration and per-channel weights, then QAT if the drop is unacceptable. Quick check: for each case — NPU deployment, a CPU-only quick baseline, and a static model that misses accuracy — name the method.

[PAUSE 2:00] Write the method for the three scenarios; 30 seconds of pair comparison.

[REVEAL] NPU: static PTQ. CPU baseline: dynamic. Static misses accuracy: audit, then QAT.

[DO] Point to the three rows; annotate “static PTQ → audit → QAT”.

[TRANSITION] Let’s test all of this with two checkpoints.

**[1:25:00–1:31:30] Slide 22 — Checkpoint 2 — math and method choice**

[ON SCREEN] Part 1: [-2.0, 6.0] affine math; Part 2: SG2002 detector, FP32 71.2% mAP, static 67.9%, bar 70%, dynamic 70.7%.

[SAY] Two parts. Part 1: unsigned 8-bit, codes 0 to 255, observed range minus 2.0 to 6.0. Compute the scale and zero point; encode 0.0 and 6.0 with q, x-hat, and error; and check whether the error on 6.0 is within s over two. Hint: compute s first, then z is round of zero minus minus 2.0 over s, so x equals zero maps to q equals z exactly. Part 2: a detector targets the SG2002 NPU. FP32 reaches 71.2 percent mean average precision — mAP. Static PTQ reaches 67.9 percent, below the 70 percent launch requirement. Dynamic quantization reaches 70.7 percent on their CPU. They have 20,000 labeled training images and one GPU-day — one graphics processing unit day. What do you recommend, in order? You have four minutes for part 1, then two minutes to discuss part 2 with a neighbour.

[PAUSE 5:30] 4:00 on part 1; at 4:00 cue “pair discussion for part 2” for the remaining 1:30; timer card shows both phases (the notes’ 2 minutes for part 2 includes the share-out on the answer slide).

[DO] Advance after the timer; reveal nothing here.

[TRANSITION] Let’s work the answers.

**[1:31:30–1:35:00] Slide 23 — Checkpoint 2 — answers**

[ON SCREEN] Worked: s = 0.0313725, z = 64; x = 6 → 255, 5.99216, −0.00784; s/2 = 0.01569; audit then QAT.

[SAY] Part 1. The scale is the range width 8.0 divided by 255: 0.0313725. The zero point is round of 0 minus minus 2.0 over s, which is round of 63.75, so 64. For x equals 0: q is 0 plus 64, so 64; x-hat is 0.0313725 times 0, so 0.0; error 0.0. For x equals 6.0: 6.0 divided by s is 191.25, which rounds to 191; adding 64 gives 255; x-hat is 0.0313725 times 191, which is 5.99216; error minus 0.00784. Is that within s over two? s over two is 0.01569, and 0.00784 is smaller, so yes. Real zero round-trips exactly. Part 2. Do not ship the dynamic model. It looks attractive at 70.7 percent, but it quantizes activations at runtime, while the NPU executes fixed-point scales. It is a CPU baseline, not the deployment path. Audit the static run first: a 3.3-point drop from 71.2 to 67.9 can come from calibration on the wrong split, wrong preprocessing, or too few samples. Use training-split data, 100 to 500 representative samples, deployment-matched preprocessing, per-channel weights, and held-out accuracy. If static still misses 70 percent, use QAT from the FP32 checkpoint. One GPU-day is tight, so keep the fine-tune short — and leave margin above 70, because NPU arithmetic can differ from ONNX Runtime.

[REVEAL] Worked answers appear; point to each number.

[DO] Underline “s/2 = 0.01569” and “−0.00784”; annotate “do not ship dynamic → audit static → QAT”.

[TRANSITION] Let’s clear up the myths these numbers invite.

**[1:35:00–1:37:30] Slide 24 — Common misconceptions (1 of 2)**

[ON SCREEN] Three myths vs realities: 0.0394 / 0.0592 (slower) / 0.0236 ms; file ≠ runtime memory; pruning.

[SAY] Three myths. First, “lower precision always means lower latency.” Not on this desktop CPU: FP32 was 0.0394 milliseconds median, dynamic INT8 was slower at 0.0592, and static INT8 was faster at 0.0236. Speed depends on efficient INT8 kernels and on whether the model is compute- or memory-bound; INT8 pays off on integer datapaths such as the SG2002 NPU. Second, “a smaller file means less runtime memory.” The file holds weights and metadata; runtime memory also includes activations, runtime overhead, and the operating system, and activations can dominate. Third, “pruning always shrinks the file and speeds up inference.” Unstructured pruning leaves dense tensors; dense hardware still multiplies by zero, and the file does not shrink without a sparse format. Structured pruning gives dense speedups but usually needs fine-tuning. Exercise 3 will show you a pruned dense file whose disk size does not drop.

[PAUSE 1:00] Cover the reality column; restate one reality in your own words; then reveal.

[DO] Reveal the reality column; point to 0.0592 ms and circle “slower”.

[TRANSITION] Three more myths.

**[1:37:30–1:40:00] Slide 25 — Common misconceptions (2 of 2)**

[ON SCREEN] Three myths vs realities: 98.44% vs 98.49% (0.05 pp); test-set calibration; dynamic is not the NPU path.

[SAY] Fourth, “quantization is just coarse rounding that ruins accuracy.” No: it is a deliberate affine map with scale and zero point, often per-channel weights, and calibration for activations. Here static INT8 scores 98.44 percent against 98.49 percent for FP32 — 0.05 percentage points. Harder tasks can lose more, which is why we measure and keep QAT in reserve. Fifth, “calibrate on the test set, because that is the real data.” The test set must stay held out; using it to choose activation ranges contaminates your accuracy estimate. Calibrate on the training split with deployment-matched preprocessing. Sixth, “dynamic quantization is the obvious choice because it needs no calibration data, so ship it to the NPU.” Dynamic is convenient for a CPU baseline, but NPUs expect fixed calibrated scales. Static PTQ — or QAT when accuracy demands — is the path to an INT8 NPU.

[PAUSE 1:00] Cover the reality column; restate one myth; then reveal.

[DO] Reveal after the pause; underline “0.05 pp” and “held out”.

[TRANSITION] Let’s collect the rules of thumb.

**[1:40:00–1:42:30] Slide 26 — Key takeaways**

[ON SCREEN] Six takeaways; Week 8 takeaway box.

[SAY] Six rules to carry into the lab. Estimate first: weight bytes are parameters times four, two, or one; MB is decimal, MiB is binary; file size is not runtime memory. Count arithmetic: MACs equal output area times output channels times input channels times kernel area; one MAC is two FLOPs; FLOPs compare architectures and do not predict latency. Measure fairly: warm up, run many, report median and p95, keep conditions constant. There are four levers; change one factor at a time. Affine quantization is a scale and a zero point; symmetric for weights, asymmetric for activations; per-channel weights; error at most about s over two before clipping. For an INT8 NPU, calibrate on 100 to 500 representative training images, start with static PTQ, and use QAT only if accuracy drops too far. One last retrieval: model does not fit — quantize and budget activations; latency too high — INT8 where accelerated, then structured pruning; file size only — quantization; small-model accuracy too low — distill; excess sensor resolution — reduce input and check small objects. Now our takeaway, twice. “Optimization is an evidence-based trade-off: measure model size, accuracy, and latency before and after every change, and only trust numbers you measured fairly.” Again: “Optimization is an evidence-based trade-off: measure model size, accuracy, and latency before and after every change, and only trust numbers you measured fairly.”

[DO] Walk the six bullets; read the takeaway twice; hold on the presenter camera.

[TRANSITION] Here is what to do before Session 2.

**[1:42:30–1:45:00] Slide 27 — Homework & next session**

[ON SCREEN] Exercise 1 (~20 min); install ONNX 1.17.0 / ONNX Runtime 1.20.1; references; Session 2 preview.

[SAY] Before Session 2, do three things. First, Exercise 1, about twenty minutes: weight memory in FP32, FP16, and INT8 and convolution FLOPs and MACs for TinyCNN and the Week 6 CNN, then decide what fits the 256 MiB board after activations and Linux. Submit notebook cells with units on every number, no MB and MiB mixing, and one MAC equals two FLOPs. Second, install and verify the Session 2 stack: run `python -m pip install -r requirements.txt`, then check that ONNX is 1.17.0 and ONNX Runtime is 1.20.1. If you see `ModuleNotFoundError: onnxruntime` in Jupyter, the kernel is in a different environment — install into the kernel’s environment. Third, read the annotated references for ONNX Runtime quantization, `torch.onnx.export`, Jacob et al. 2018, Han et al. 2015, and Hinton et al. 2015. Next time we export TinyCNN with opset 17 — ONNX operator set 17 — validate it with `onnx.checker` and ONNX Runtime — the reference maximum absolute difference is 1.371 times ten to the minus six — then quantize with 300 calibration images and benchmark on the full 10,000-image test set with 100 warm-up runs and 1,000 timed runs.

[DO] Show the install command; end card: “Session 2 — Export, quantize, benchmark.”

[TRANSITION] End of Session 1. In Session 2, the estimates become measurements.
