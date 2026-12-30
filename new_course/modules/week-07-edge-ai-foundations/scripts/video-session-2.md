# Week 7 · Session 2 — Video recording script

## Thinking like an edge engineer

| Field | Value |
|---|---|
| **Module** | Week 7 — Edge AI & Hardware Foundations (From Scratch to Edge AI) |
| **Session** | 2 of 2 — Thinking like an edge engineer: budgets, levers, and the pipeline |
| **Target runtime** | 105 minutes (fits a 90–120 minute slot) |
| **Slide count** | 27 slides (1–27, deck order) |
| **Slide deck source** | `modules/week-07-edge-ai-foundations/slides/session-2.md` (Marp Markdown; theme `slides/theme.css`) |
| **Exported deck** | `modules/week-07-edge-ai-foundations/slides/export/session-2.html` · `slides/export/session-2.pptx` |
| **Recording assets** | Slides above; figures `slides/figures/memory-budget.svg`, `optimization-workflow.svg`, `deployment-pipeline.svg`; canonical numbers `demos/artifacts/edge_budget_results.json` and `demos/artifacts/pipeline_readiness.json`; demo notebooks `demos/week07_demo_1_edge_budget.ipynb`, `demos/week07_demo_2_deployment_pipeline_checklist.ipynb` (shown/summarized in segments; not run live) |
| **Presenter** | Lead instructor, on camera (picture-in-picture) with 1080p slide screen capture |
| **Format** | Recorded lesson: presenter camera + slide narration + live annotation + pause-and-attempt student activities; walkthrough of pre-executed demo outputs; no live toolchain or board; 10-minute break at 0:47 |

**Takeaway sentence (read twice at the open and twice at the close):** “Edge AI trades a network round trip for a local computation budget: know which constraint binds — latency, bandwidth, privacy, power, memory, or compute — and check it with arithmetic.”

**Production notes**

- Screen-capture at 1080p (1920 × 1080, 30 fps); slide full-frame with presenter in a corner picture-in-picture.
- Cursor highlighting on; point at the number being discussed and annotate the memory-budget chart, the fallback table, and the pipeline diagram; never park the pointer over a formula.
- Caption-friendly delivery: short sentences, steady pace, numbers read in groups (“eighteen point zero four two milliseconds”), explicit units (“bytes”, “decimal megabytes”, “mebibytes”, “milliseconds”, “microseconds”, “gigaflops”, “percentage points”).
- Define each acronym on first spoken use: MAC, FLOPs, FPS, p95, PTQ, QAT, ONNX, NMS, NPU, CV18xx, TPU-MLIR, CVI. Spell key terms on screen first: quantization, calibration, structured pruning, distillation, fallback.
- Do not read slide text verbatim; explain the “why”, use the lesson’s arithmetic, paraphrase tables while pointing at rows.
- Canonical numbers only, exactly as in `edge_budget_results.json` and `pipeline_readiness.json`: 105,866 / 666,538 / 30,000,000 parameters; weight bytes and MB/MiB; 1,117,056 / 29,723,136 / 23,600,000,000 MACs; 2.234 MFLOPs / 59.446 MFLOPs / 47.2 GFLOPs; 2.234 µs / 59.45 µs / 47.2 ms; 120 MiB working budget; 0.125 / 0.698 / 34.860 / 139.441 MiB; 47.2 / 23.6 / 47.2 ms at 320×320; CIFAR10CNN INT8 runtime 0.698 MiB; fallback +13.0 ms; 38.46 / 33.90 FPS clean, 25.64 / 23.53 FPS fallback; benchmark simulator 34.241 / 18.042 / 19.490 / 30.161 ms; 37/1,000 deadline misses; 38.40 / 36.38 / 26.20 FPS end-to-end; 300 calibration images, 30 per class, seed 42; coverage 10/10, 10/12, 10/10; gates 5/5, 4/5, 5/5; 54,000 frames in a 30-minute soak at 30 FPS. The SG2002 has 1 TOPS INT8, 256 MiB DDR3 SiP, pin-selectable 1 GHz C906/A53 big core, 700 MHz C906 coprocessor, 8051 low-power core; beta 70405 is 0.5 TOPS.
- `[SAY]` narration is intentionally not continuous. Timestamps are targets: the scripted spoken narration (3,699 `[SAY]` words; 3,788 including `[REVEAL]`) covers core explanations, while timed pauses, annotation, student calculations, checkpoints, and the break occupy the rest; do not pad.
- Never say “zero latency”. Never claim a CPU measurement predicts SG2002 NPU latency; label the 18.0/21.5 ms profile and the benchmark simulator as illustrative, not measured hardware.

---

## Run of show

| Timestamp range | Slide number(s) | Segment title | Mode |
|---|---|---|---|
| 0:00–0:07 | 1–3 | Welcome, recap, the four questions | presenter camera + slide narration |
| 0:07–0:47 | 4–13 | Weight memory, FLOPs, latency, resolution, memory budget, Checkpoints 3 and 4 | slide narration + student activity |
| 0:47–0:57 | 14 | Break | break |
| 0:57–1:15:30 | 15–19 | Checkpoint 4 answers, optimization levers, ordering and measurement | slide narration + student activity |
| 1:15:30–1:32 | 20–23 | Operator fallback, deployment pipeline, TPU-MLIR, readiness gates | slide narration + demo-output walkthrough |
| 1:32–1:45 | 24–27 | Benchmark planning, capstone brief and kit check, assignment, wrap-up | slide narration + student activity |

**Timing notes.** Timestamps match the deck’s speaker notes and the lesson plan: welcome and four questions 0:00–0:07; metrics 0:07–0:25:30 (Checkpoint 3 at 0:18:30–0:25:30); memory budget 0:25:30–0:47 (Checkpoint 4 at 0:40–0:47); break 0:47–0:57; answers, levers, ordering 0:57–1:15:30; fallback and pipeline 1:15:30–1:32; benchmark, capstone, assignment, wrap-up 1:32–1:45. Activity blocks combine independent calculation, pair discussion, and silent pauses. The spoken `[SAY]` lines total 3,699 words (3,788 including `[REVEAL]`) — roughly 26.4 minutes at 140 wpm — by design; the rest is for `[DO]` actions, silent `[PAUSE]` time, student work, answer discussion, and the break.

---

## Detailed script

**[0:00–0:01:30] Slide 1 — Thinking like an edge engineer**

[ON SCREEN] Title slide, session line, takeaway box.

[SAY] Welcome back to Week 7. Session 1 explained why edge AI exists and what is inside the SG2002. Today we turn that into engineering: measure memory and compute, check fit, choose levers, and map the pipeline to the NPU. Here is the takeaway again. “Edge AI trades a network round trip for a local computation budget: know which constraint binds — latency, bandwidth, privacy, power, memory, or compute — and check it with arithmetic.” Say it with me. “Edge AI trades a network round trip for a local computation budget: know which constraint binds — and check it with arithmetic.” No board is needed today. Week 8 starts the measurement lab; today we plan.

[DO] Read the takeaway twice; cut to presenter camera.

[TRANSITION] Here is the map for the next 105 minutes.

**[0:01:30–0:04:00] Slide 2 — Recap and Session 2 at a glance**

[ON SCREEN] LO4–LO8 bullets; agenda with break at 0:47 and checkpoints at 0:18:30 and 0:40.

[SAY] Five outcomes today. You will compute parameter memory in FP32, FP16, and INT8, in bytes, decimal megabytes, and mebibytes; compute convolution MACs and FLOPs; compute latency, FPS, and frame budgets and explain median versus p95; build a memory and compute budget against the 120 mebibyte working budget; compare quantization, pruning, distillation, and resolution; and map the deployment pipeline from PyTorch to dot-cvimodel and cviruntime, including calibration, benchmarking, and operator fallback. The shape: about seven minutes of welcome and framing, then metrics until 0:25:30 with Checkpoint 3; memory budget and resolution until the break at 0:47 with Checkpoint 4; after the break, answers and optimization levers until 1:15:30; then operator fallback and the deployment pipeline until 1:32; benchmark, capstone, assignment, and wrap-up to 1:45. Everything comes from two demo notebooks and the JSON files they write.

[DO] Walk the objectives, then the agenda; hold on “Break (10)”.

[TRANSITION] Before the numbers, here are the four questions we are answering.

**[0:04:00–0:07:00] Slide 3 — The edge engineer's four questions**

[ON SCREEN] Four questions: fit, fast, change, ship; “a feasibility brief answers these four questions with numbers”.

[SAY] Every edge project answers four questions. Does it fit? Weights plus activations plus runtime plus OS must fit 256 mebibytes; for planning we use a 120 mebibyte working budget. Is it fast enough? FLOPs, utilization, latency, and p95 must meet the frame or decision budget. What do we change? Quantization, pruning, distillation, or resolution — chosen by which budget binds. How do we ship it? PyTorch to ONNX, operator audit, calibration, TPU-MLIR to dot-cvimodel, cviruntime on the board, and a fair benchmark. The Week 7 assignment is a feasibility brief that answers these four questions with numbers. Keep this slide in mind; every segment maps to one of these questions.

[PAUSE 30 s] Students write the four questions in their notes and circle the one they expect to find hardest.

[DO] Point to each question; hold on “a feasibility brief answers these four questions with numbers”.

[TRANSITION] Start with the first question: does it fit? That starts with parameters and memory.

**[0:07:00–0:11:00] Slide 4 — Parameters and weight memory**

[ON SCREEN] Formula card: weight_bytes = parameters × bytes_per_parameter; FP32 4, FP16 2, INT8 1; MB = 10^6, MiB = 2^20; definitions of parameter and activation; 120,000,000 B = 120.000 MB = 114.441 MiB.

[SAY] Parameters are the weights and biases that training adjusts and then freezes; they are what the saved model contains. Activations are the temporary tensors created as data passes through the layers; their cost depends on the input size and the batch. Weight memory is parameters times bytes per parameter: 4 bytes for FP32, 2 for FP16, 1 for INT8. Decimal megabytes divide by one million; mebibytes divide by 1,048,576. Ask yourself: TinyCNN has 105,866 parameters. What is its INT8 size? 105,866 times one byte is 105,866 bytes, 0.106 megabytes, 0.101 mebibytes. Raw weight bytes are the first estimate; a model file adds graph metadata and names. Watch the units: 120,000,000 bytes is 120.000 decimal megabytes, but 114.441 mebibytes. Every number in the quiz and the assignment needs a unit. A model file is not the whole memory bill, because activations are not in the file.

[PAUSE 30 s] Students predict TinyCNN FP32 and INT8 sizes before the table appears.

[REVEAL] TinyCNN FP32 423,464 B (0.423 MB / 0.404 MiB); INT8 105,866 B (0.106 MB / 0.101 MiB).

[DO] Write the formula; point to 120.000 MB vs 114.441 MiB.

[TRANSITION] Here are three models with the arithmetic worked out.

**[0:11:00–0:14:00] Slide 5 — Worked example: three models' weight memory**

[ON SCREEN] Table: TinyCNN, CIFAR10CNN, Detector-D; FP32/FP16/INT8 with bytes, MB, MiB; notes: 4× INT8, 45% of board, measured files larger.

[SAY] Three models. TinyCNN: 105,866 parameters; FP32 423,464 bytes, 0.423 megabytes, 0.404 mebibytes; INT8 105,866 bytes, 0.106 megabytes, 0.101 mebibytes. CIFAR10CNN: 666,538 parameters; FP32 2,666,152 bytes, 2.666 megabytes, 2.543 mebibytes; INT8 666,538 bytes, 0.667 megabytes, 0.636 mebibytes. Detector-D, our illustrative 30-million-parameter detector: FP32 120,000,000 bytes, 120.000 megabytes, 114.441 mebibytes; INT8 30,000,000 bytes, 30.000 megabytes, 28.610 mebibytes. FP32 to INT8 cuts weight bytes four times; FP16 cuts them two times. The Detector-D FP32 weights alone are 45 percent of the 256 mebibyte board. Remember, Detector-D is an illustrative planning spec, not a specific published model; Week 8 measures a small TinyCNN instead. Measured ONNX files in Week 8 will be slightly larger than raw weights; report measured bytes, not the theoretical four-times reduction.

[DO] Point at each row; ask students to convert 30,000,000 bytes to MiB before revealing.

[TRANSITION] Memory is only half the budget. What about arithmetic?

**[0:14:00–0:18:30] Slide 6 — FLOPs and MACs**

[ON SCREEN] Formula card: MACs = H × W × Cout × Cin × Kh × Kw; FLOPs = 2 × MACs; peak_ms = FLOPs / 10^12 × 1000; model table; per-model notes; “FLOPs compare architectures; they do not predict latency”.

[SAY] A MAC is a multiply–accumulate: a times b plus c. One MAC is two FLOPs. For a dense convolution, MACs equal output height times output width times output channels times input channels times kernel height times kernel width. Let’s do TinyCNN’s second convolution: 14 times 14 times 32 times 16 times 3 times 3. 14 times 14 is 196; 196 times 32 is 6,272; times 16 is 100,352; times 9 is 903,168 MACs. Add conv1’s 112,896: 1,016,064 convolution MACs. The dense layers add 100,992; total 1,117,056 MACs, doubled to 2,234,112 FLOPs, or 2.234 megaflops. CIFAR10CNN: five convolutions sum to 29,196,288 MACs; dense layers add 526,848; total 29,723,136 MACs, 59,446,272 FLOPs, 59.446 megaflops. Detector-D: 23.6 giga-MACs, 47.2 gigaflops. At 1 TOPS, that is 2.234 microseconds, 59.45 microseconds, and 47.2 milliseconds. FLOPs compare architectures; they do not predict latency.

[PAUSE 45 s] Students compute conv1 for TinyCNN and the peak floor for Detector-D. Timer card: “14 × 14 × 32 × 16 × 3 × 3”.

[REVEAL] 112,896 MACs for conv1; 47.2 ms peak for Detector-D.

[DO] Work the 14 × 14 × 32 × 16 × 3 × 3 multiplication live; point at the peak column.

[TRANSITION] Time for you to do three of these yourself.

**[0:18:30–0:23:00] Slide 7 — Checkpoint 3 — estimate before you benchmark**

[ON SCREEN] Three questions: CIFAR10CNN weight memory/MACs/peak; TinyCNN peak at 10%; 24/28 ms latency question.

[SAY] Three questions. One: CIFAR10CNN, 666,538 parameters. Compute FP32 and INT8 weight bytes, megabytes, and mebibytes; total MACs and FLOPs; and the peak floor at 1 TOPS in microseconds. Two: TinyCNN, 1,117,056 MACs. What is the peak floor, and what is the time at 10 percent utilization? Three: a model has 24.0 milliseconds median and 28.0 milliseconds p95 inference, with 8 milliseconds overhead. What end-to-end FPS does each give, and which meets 30 FPS? Three minutes on paper. Check units before checking arithmetic. For part three, add the overhead first, then divide 1000 by milliseconds.

[PAUSE 3:00] Students work individually. Circulate; look for MB/MiB slips and forgotten factors of 2.

[REVEAL] Do not reveal; next slide.

[DO] Hold the three questions; timer card.

[TRANSITION] Let’s check the arithmetic.

**[0:23:00–0:25:30] Slide 8 — Checkpoint 3 — answers**

[ON SCREEN] Worked answers 1–3.

[SAY] One. CIFAR10CNN. FP32: 666,538 times 4 is 2,666,152 bytes, 2.666 megabytes, 2.543 mebibytes. INT8: 666,538 bytes, 0.667 megabytes, 0.636 mebibytes. Total MACs 29,723,136; FLOPs 59,446,272, or 59.446 megaflops. Peak: 59,446,272 divided by ten to the twelfth is 59.45 microseconds, or 0.0594 milliseconds. Two. TinyCNN: 2,234,112 divided by ten to the twelfth is 2.234 microseconds; at 10 percent, divide by 0.10: 22.34 microseconds, or 0.0223 milliseconds. Three. Median: 24 plus 8 is 32 milliseconds; 1000 divided by 32 is 31.25 frames per second — meets 30. p95: 28 plus 8 is 36 milliseconds; 1000 divided by 36 is 27.78 frames per second — misses 30. The median passes, the tail fails. Real-time products fail on the tail, not the average.

[DO] Walk each answer; ask where the percentage error appeared.

[TRANSITION] Let’s make the latency and p95 idea precise.

**[0:25:30–0:29:00] Slide 9 — Latency, throughput, median, and p95**

[ON SCREEN] Definitions; 30 FPS → 33.333 ms period, 25.333 ms budget; 24/28 ms example; median/p95 reporting; keep conditions constant.

[SAY] Latency is time per inference at batch 1, in milliseconds. Throughput in frames per second is 1000 divided by latency, excluding capture and post-processing. A 30 frames-per-second target is a 33.333 millisecond frame period; with 8 milliseconds of overhead, the inference budget is 25.333 milliseconds. Our example: 24 milliseconds median and 28 milliseconds p95, plus 8 milliseconds overhead. Median 32 milliseconds is 31.25 frames per second and meets 30. p95 36 milliseconds is 27.78 frames per second and misses. Report median, the typical run, and p95, the threshold that 95 percent of runs meet or beat; 5 percent are slower. One timing is not a measurement. Warm up before timing, and keep machine, runtime, batch size, and threads constant. A model can pass at the median and still miss the frame deadline at p95.

[PAUSE 30 s] Ask: “What does a 30 FPS product experience when p95 is 36 ms?” Answer: about one frame in twenty is late.

[DO] Write 1000/30 = 33.333; subtract 8 → 25.333; point to median vs p95.

[TRANSITION] One more lever before the memory budget: input resolution.

**[0:29:00–0:32:30] Slide 10 — Resolution: the quadratic lever**

[ON SCREEN] Table 640×640 vs 320×320: pixels, GFLOPs, peak, 25%, 50%; 4×; 23.6 ms at 50%; risk; flatten retraining.

[SAY] Convolution work scales with the number of output positions, so halving both image dimensions cuts pixel positions and convolution FLOPs by four, not two. Detector-D at 640 by 640: 409,600 pixels, 47.2 gigaflops, 47.2 milliseconds at peak, 188.8 at 25 percent, 94.4 at 50 percent. At 320 by 320: 102,400 pixels, 11.8 gigaflops, 11.8 milliseconds at peak, 47.2 at 25 percent, and 23.6 at 50 percent. Recall the 30 frames-per-second inference budget is 25.333 milliseconds: 640 misses even at 100 percent; 320 misses at 25 percent but fits at 50 percent. Resolution alone is not enough; it buys headroom that quantization and efficient kernels convert into speed. The risk is accuracy: small or distant objects lose pixels. Check per-class recall, not just overall accuracy. And a fixed flattened input like TinyCNN’s flatten-to-dense needs retraining if the shape changes.

[PAUSE 30 s] Students compute the 4× factor and the 23.6 ms figure: 11.8 / 0.50.

[DO] Point to the 4× reduction; underline “check per-class recall”.

[TRANSITION] Now the memory budget on the 256 MiB board.

**[0:32:30–0:36:30] Slide 11 — The 256 MiB memory budget**

[ON SCREEN] `memory-budget.svg`: reserves 64/24/16/32 → 120 MiB working; fit bars for TinyCNN, CIFAR10CNN, Detector-D INT8 and FP32; note on activation estimate.

[SAY] Read the left panel. The SG2002 has 256 mebibytes shared with Linux. Our planning reserves are 64 for the OS and services, 24 for runtime and driver, 16 for camera and I/O buffers, and 32 for safety headroom. 256 minus 64 minus 24 minus 16 minus 32 is 120 mebibytes for weights plus activations. On the right, TinyCNN INT8 is 0.125 mebibytes; CIFAR10CNN INT8 is 0.698; Detector-D INT8 is 34.860; Detector-D FP32 is 139.441 and crosses the 120 line. The activation estimate is two times the largest feature map: an input and an output buffer. It is a first-order planning check, not a measured peak; replace it with a board measurement in Week 10. The largest maps are 12,544 elements for TinyCNN, 32,768 for CIFAR10CNN, and 3,276,800 for Detector-D. Why does the FP32 bar cross the line? The weights alone are 114.441 mebibytes, but activations add 25 mebibytes.

[PAUSE 30 s] Students write the reserve arithmetic and compute the FP32 activation size: 2 × 3,276,800 × 4 B = 25.000 MiB.

[REVEAL] 26,214,400 B = 25.000 MiB; total 139.441 MiB; over by 19.441 MiB.

[DO] Point at each segment; trace the 120 MiB dashed line.

[TRANSITION] Let’s write the verdict as a table.

**[0:36:30–0:40:00] Slide 12 — Does it fit? The Detector-D verdict**

[ON SCREEN] Fit table; FP32 weights look okay but activations break it; full-board check 12.559 MiB left; INT8 34.860; activation formula.

[SAY] Here is the verdict in a table. TinyCNN INT8: 0.101 weights plus 0.024 activations, 0.125 mebibytes, fits. CIFAR10CNN INT8: 0.636 plus 0.062, 0.698, fits. Detector-D INT8: 28.610 plus 6.250, 34.860 mebibytes, fits with 85.140 mebibytes to spare. Detector-D FP32: 114.441 plus 25.000, 139.441 mebibytes, over by 19.441. Why is this a trap? Because the FP32 weights alone, 114.441 mebibytes, look as if they fit the 120 mebibyte budget. The activations break it. Even if you ignore the 32 mebibytes of headroom, 256 minus 104 minus 139.441 leaves only 12.559 mebibytes on the whole board: no usable margin. INT8 reduces total runtime memory four times to 34.860 mebibytes. Quantization is the enabling lever for a 30-million-parameter detector on this board. The activation formula is two times 3,276,800 times bytes per value: 25.000 mebibytes in FP32, 6.250 in INT8.

[PAUSE 30 s] Students compute the INT8 activation and total without looking: 2 × 3,276,800 × 1 B = 6.250 MiB; 28.610 + 6.250 = 34.860 MiB.

[DO] Point to “weights alone look okay” and “25.000 MiB activations”; underline 139.441.

[TRANSITION] Now combine the worksheet with the budget for the warehouse scenario.

**[0:40:00–0:47:00] Slide 13 — Checkpoint 4 — the warehouse budget decision**

[ON SCREEN] Scenario: 7/10 edge; baseline Detector-D 640×640, 30 FPS, 8 ms overhead, 120 MiB; four questions.

[SAY] A warehouse robot scenario scores seven out of ten on the worksheet: latency 2, bandwidth 2, privacy 1, autonomy 1, scale 1 — edge. Its baseline is Detector-D at 640 by 640, 30 frames per second, 8 milliseconds of overhead, and a 120 mebibyte working budget. Four questions. One: does the baseline fit? Does it meet the compute floor for 30 frames per second at 1 TOPS? Two: what changes the fit verdict, and what is the new runtime memory? Three: at 320 by 320, does it meet 25.333 milliseconds at 25 percent utilization? At 50 percent? Four: the worksheet says edge but the baseline does not fit — what do you recommend? Two minutes on your own; we will resolve after the break. Remember, “edge” is a placement decision and “it fits” is a separate budget check.

[PAUSE 2:30] Students answer individually, then compare. Do not reveal.

[REVEAL] Hold answers until after the break.

[DO] Hold the four questions; announce the break at 0:47 and return at 0:57.

[TRANSITION] Break time. When we come back, we resolve the warehouse decision and then open the optimization toolbox.

---

**[0:47:00–0:57:00] Slide 14 — Break — 10 minutes**

[ON SCREEN] Break slide: return at 0:57; prompt: which lever would you pull first, and what would you measure?

[SAY] Break for ten minutes. We return at 0:57. While you are away, think about the warehouse baseline: if it does not fit, which lever would you pull first — quantization, pruning, distillation, or resolution — and what would you measure to know it worked?

[BREAK — 10 minutes]

[ON SCREEN — during the break] “Break — we return at 0:57” card with 10:00 countdown and the prompt: “Which lever first — and what would you measure?” Week 7 takeaway at the bottom; low music.

[DO] Stop lecture capture and keep the break card running; resume recording at 0:57.

[RE-ENTRY] Welcome back. Let’s resolve the warehouse decision, then open the optimization toolbox.

[TRANSITION] Continue at Slide 15 at 0:57.

---

**[0:57:00–1:00:00] Slide 15 — Checkpoint 4 — answers**

[ON SCREEN] Answers 1–4.

[SAY] One: fit? No — FP32 runtime is 139.441 mebibytes, 19.441 over the 120 budget. Compute? No — the floor is 47.2 milliseconds at 100 percent, above 25.333 milliseconds. Two: INT8. Weights 28.610 plus activations 6.250 is 34.860 mebibytes, fitting with 85.140 to spare. Three: at 320 by 320, 11.8 gigaflops. At 25 percent: 11.8 divided by 0.25 is 47.2 milliseconds — misses. At 50 percent: 11.8 divided by 0.50 is 23.6 milliseconds — fits. Four: recommend edge, but only after static INT8 post-training quantization plus resolution 320 by 320, with a measured utilization check. The decision is sound; the baseline is not deployable as-is. What if accuracy drops too much at 320 by 320? Check per-class recall; improve calibration; consider quantization-aware training; or keep 640 and accept lower FPS. No free lever.

[DO] Walk each answer; ask what would change if accuracy fails.

[TRANSITION] That is the “what do we change?” question. Here are the levers.

**[1:00:00–1:04:00] Slide 16 — Optimization levers: four trade-offs**

[ON SCREEN] Dense table: quantization; pruning unstructured; pruning structured; knowledge distillation; input-resolution reduction.

[SAY] Four levers, four different costs. Quantization stores weights and activations in fewer bits: about four times less weight storage, integer kernels, and lighter memory traffic, paid for with accuracy risk, calibration work, operator support, and the need for INT8 hardware. Unstructured pruning drops scattered small weights; a sparse format can store fewer values, but dense NPU kernels still multiply the zeros, so speedup is unlikely and accuracy can slip. Structured pruning deletes whole filters or channels, so dense tensors really shrink and speedup is real, but the accuracy hit is coarser and fine-tuning is usually needed. Distillation trains a compact student to reproduce a larger teacher, improving a small model at the cost of a teacher and extra training. Resolution reduction feeds smaller images: convolution FLOPs and activations fall about four times when both sides halve, but small objects may vanish. The assignment asks you to compare at least two.

[PAUSE 45 s] Students pick the lever they would try first for the warehouse robot and justify it in one sentence.

[REVEAL] There is no single right answer; listen for “static PTQ first, then resolution” or “both, measured separately”.

[DO] Point to each row; hold on “one factor at a time”.

[TRANSITION] Quantization is the lever the SG2002 cares about most; let’s preview it carefully.

**[1:04:00–1:08:00] Slide 17 — Quantization preview: dynamic, static PTQ, QAT**

[ON SCREEN] Table: dynamic vs static PTQ vs QAT; calibration 100–1,000; course 300 train images, 30/class; Week 8 reference numbers; “lower precision is not automatically faster”.

[SAY] Three methods. Dynamic quantization stores weights at low precision and works out activation scaling on every call. It needs no calibration data, and it is a CPU baseline rather than the NPU route. Static post-training quantization freezes both pieces: weights are converted ahead of time, and activation ranges are measured on a calibration sample — roughly 100 to 1,000 images, with the course plan using 300 training-split images, 30 per class, seed 42. Those fixed ranges are what an INT8 NPU expects. Quantization-aware training simulates the rounding loss while the network is still learning; it is the accuracy fallback when static PTQ drops too far, and it costs more training time. INT8 offers 256 levels and one byte per value; the SG2002 NPU is rated for INT8. Week 8’s TinyCNN reference: FP32 reaches 98.49 percent, static INT8 reaches 98.44 percent — minus 0.05 percentage points. Dynamic INT8 was slower than FP32 on a desktop CPU, 0.0592 versus 0.0394 milliseconds, while static INT8 was faster at 0.0236. Lower precision is not automatically faster; the datapath and kernels decide.

[PAUSE 30 s] Students write one sentence: why is static PTQ the NPU path but dynamic is not?

[DO] Point to “ranges fixed by calibration”; underline −0.05 pp and “dynamic slower on CPU”.

[TRANSITION] The other three levers are useful, but each has a catch.

**[1:08:00–1:12:00] Slide 18 — Pruning, distillation, and resolution**

[ON SCREEN] Five bullets: unstructured pruning, structured pruning, Deep Compression 240 MB → 6.9 MB, knowledge distillation, resolution 4×.

[SAY] Unstructured pruning sets scattered small weights to zero. Dense hardware still multiplies those zeros, and the stored tensor stays the same size unless a sparse format is used. That is why unstructured pruning rarely makes an NPU faster. Structured pruning deletes entire filters or channels, so the remaining dense tensors are smaller and can run faster; the cost is a coarser accuracy hit and usually some fine-tuning. Han and colleagues' Deep Compression paper in 2015 stacked three techniques — dropping small weights, quantizing and sharing weights, and Huffman coding — and brought AlexNet from 240 megabytes to 6.9 megabytes. No single step did that by itself. Knowledge distillation, from Hinton and colleagues in 2015, trains a compact student to imitate the probability distribution produced by a larger teacher. That extra signal helps the small model; only the student reaches the device, but the cost is the training setup and the teacher. Input resolution: half-width, half-height images cut convolution work and activation memory about four times, but check per-class recall on small objects.

[PAUSE 30 s] Students explain to a neighbour why unstructured pruning may not speed up the NPU.

[DO] Point to “zeros still multiplied” and “240 MB → 6.9 MB”; note “teacher only in training”.

[TRANSITION] How do you combine levers without fooling yourself?

**[1:12:00–1:15:30] Slide 19 — Choosing levers and measuring**

[ON SCREEN] Bullets on one factor at a time, order, pp; `optimization-workflow.svg`; note that Week 8 runs it on TinyCNN.

[SAY] Change one factor at a time so you know what caused any accuracy movement. Many teams try distillation, then pruning, then quantization; whatever the order, re-evaluate on the same held-out split and report deltas in percentage points, not percent. Memory over budget: quantize and count activations. Latency over budget: INT8 where the hardware accelerates it, then structured pruning or smaller inputs. File size only: quantization. A small model that underfits: distill. The figure shows the Week 8 workflow — FP32 baseline, ONNX export and validation, INT8 quantization, benchmark, and a readiness package — measured on TinyCNN. If you change resolution and quantization together and accuracy drops two percentage points, which change caused it? You cannot tell. That is why one factor at a time.

[PAUSE 30 s] Students identify which lever they would pull for “file size only” and for “small model accuracy too low”.

[DO] Point at the workflow steps; hold on “one factor at a time”.

[TRANSITION] Now the part that breaks real deployments: operators the NPU cannot run.

**[1:15:30–1:19:30] Slide 20 — Operator compatibility and CPU fallback**

[ON SCREEN] Profiles A/B/B_fixed coverage; fallback +13.0 ms; clean vs fallback table; “fallback is a budget decision”.

[SAY] The NPU executes the operations its compiler supports. An unsupported operator may fall back to the CPU, splitting the NPU graph and adding memory copies. Profile A, the TinyCNN reference graph: Conv twice, Relu three times, MaxPool twice, Flatten once, Gemm twice — 10 of 10 nodes, 100 percent NPU-eligible. Profile B, an illustrative detector graph: Conv four, Relu four, MaxPool two, GridSample one, NonMaxSuppression one — 10 of 12, 83.33 percent. GridSample is a fallback risk; non-maximum suppression should move to CPU post-processing. After those fixes, 10 of 10. Now the cost, using an illustrative 320-by-320 detector-class profile: 18.0 milliseconds median, 21.5 p95; these are planning numbers, not an SG2002 measurement. GridSample costs 6 milliseconds, NMS costs 4, and two boundary transfers at 1.5 each add 3: 13 milliseconds. The clean graph: 18 plus 8 overhead is 26 milliseconds, 38.46 FPS; p95 21.5 plus 8 is 29.5, 33.90 FPS. With fallback: 31 plus 8 is 39 milliseconds, 25.64 FPS; p95 34.5 plus 8 is 42.5, 23.53 FPS. Both miss 30. Fallback is a budget decision, not a footnote. Keep NMS outside the NPU graph.

[PAUSE 45 s] Students compute the fallback arithmetic: 6 + 4 + 2 × 1.5 = 13 ms; verify 39 ms → 25.64 FPS.

[DO] Point to the coverage percentages and the +13.0 ms arithmetic; circle 25.64.

[TRANSITION] That table is the bridge to the deployment pipeline. Where does each stage happen?

**[1:19:30–1:24:00] Slide 21 — The deployment pipeline**

[ON SCREEN] `deployment-pipeline.svg`; note with seven stages and Week 7–10 ownership.

[SAY] Trace the figure. Stage one: train and freeze in PyTorch, producing a model dot-pt and a model card. Stage two: export to ONNX, opset 17, batch 1, validate parity — Week 8. Stage three: audit operators and plan fallback. Stage four: prepare a calibration image folder of about 100 to 1,000 training images. Stage five: compile with TPU-MLIR on the CV18xx path into a symmetric INT8 dot-cvimodel — Week 9. Stage six: run with cviruntime on the SG2002 — Week 10. Stage seven: benchmark and validate on the target. Week 7 plans; Weeks 8 to 10 execute; Week 12 is the capstone. Dependencies matter: an operator audit before calibration saves a recompile; calibration images must exist before run_calibration; benchmark after on-device execution, because laptop latency does not predict NPU latency. Why can you not skip ONNX and feed PyTorch directly to the NPU? Because the NPU does not run Python or PyTorch; it runs compiled instructions for its own architecture.

[PAUSE 30 s] Students write the seven stages in order from memory.

[DO] Trace each stage; point to Week 8, Week 9, Week 10 badges.

[TRANSITION] Let’s look at the toolchain stage in more detail.

**[1:24:00–1:28:30] Slide 22 — TPU-MLIR CV18xx path and `cviruntime`**

[ON SCREEN] Code block: model_transform, run_calibration, model_deploy --processor cv181x; runtime API sequence; plan-only note.

[SAY] The SG2002 uses the CV18xx path. The official appendix illustrates with cv183x; model_deploy supports cv181x, which is our target. First, model_transform turns the ONNX model into MLIR. The input shape, mean, and scale must match your training preprocessing; the example shows RGB zero to 255 scaled by one over 255. Second, run_calibration reads an image folder and an input count — about 100 to 1,000, here 300 — and writes a calibration table. Third, model_deploy with quantize INT8, the calibration table, and processor cv181x produces a symmetric INT8 dot-cvimodel. On the board, cviruntime registers the model, gets the input and output tensors, calls CVI_NN_Forward, and cleans up. We are not running these commands today; Week 9 runs TPU-MLIR in its Docker environment and Week 10 runs the runtime. Confirm the exact processor string and the supported-operator list for your installed TPU-MLIR version. Never invent a flag; check the official guide or the tool’s help.

[PAUSE 30 s] Students identify which command consumes the calibration table and which command produces the dot-cvimodel.

[REVEAL] model_deploy consumes the calibration table and produces the dot-cvimodel; run_calibration produces the table from the image folder.

[DO] Point to `--processor cv181x`, `--calibration_table`, and `.cvimodel`; note “plan only”.

[TRANSITION] How do we know a profile is ready before we spend a compile?

**[1:28:30–1:32:00] Slide 23 — Readiness gates and the two profiles**

[ON SCREEN] Five gates; table A/B/B_fixed with coverage, gates, verdict; fixes; calibration plan.

[SAY] Five planning gates: fixed input contract; ONNX export and parity plan; operator coverage; calibration plan; benchmark plan. Profile A, TinyCNN-MNIST: 10 of 10 nodes eligible, 5 of 5 gates, READY. Profile B, Detector-320: 10 of 12 nodes, 4 of 5 gates, NOT READY. Profile B after moving NMS to CPU post-processing and replacing GridSample: 10 of 10, 5 of 5, READY. The calibration plan is 300 training-split images, 30 per class, seed 42, preprocessing matched to inference. These are paper gates in Week 7: Week 8 executes export and quantization, Week 9 compiles. The gates are deliberately concrete so you can audit your own project before a compile fails. Which gate fails for B, and what evidence would change the verdict? The operator gate; a re-audit at 100 percent eligibility changes it.

[PAUSE 30 s] Students name which gate fails for B and what artifact proves the fix.

[DO] Point to 5/5, 4/5, 5/5; write “NMS → CPU post-processing; GridSample → replace”.

[TRANSITION] The last gate is the benchmark. How do we plan one that tells the truth?

**[1:32:00–1:36:00] Slide 24 — Benchmark planning**

[ON SCREEN] Protocol bullets; simulator numbers; 37/1,000 misses; end-to-end numbers; “report the distribution and the misses”.

[SAY] Benchmark protocol: one fixed preprocessed input, batch 1; warm up at least 20 runs, preferably 100; time at least 200, preferably 1,000; report median, p95, p99, and max, plus the number of frames that miss the budget; keep machine, power mode, clock governor, and threads constant; measure end-to-end stages; and run a sustained soak, for example 30 minutes at 30 frames per second — 54,000 frames. Now the simulator, seed 42, synthetic, not SG2002 hardware. Naive first-10 mean: 34.241 milliseconds, 29.20 FPS — misleading because it includes warm-up. Steady median: 18.042 milliseconds, 55.43 FPS. p95: 19.490, 51.31 FPS. p99: 30.161, 33.16 FPS. 37 of 1,000 frames exceed the 25.333 millisecond inference budget: 3.70 percent. p95 hides the spike tail; p99 exposes it. Add 8 milliseconds overhead: median 26.042 milliseconds, 38.40 FPS; p95 27.490, 36.38; p99 38.161, 26.20. A 1,000-run benchmark leaves about 50 runs above p95; 200 runs leaves about 10. Report the distribution and the misses, not just the median.

[PAUSE 45 s] Students compute the first-10 FPS and the 37/1,000 percentage. Timer card: “1000 / 34.241; 37 / 1000”.

[REVEAL] 29.20 FPS; 3.70 percent deadline misses.

[DO] Point to 18.042, 19.490, 30.161; underline “p95 hides; p99 exposes”.

[TRANSITION] That is the plan for measuring. Now the project you are planning for.

**[1:36:00–1:40:30] Slide 25 — Final project brief and kit check**

[ON SCREEN] Capstone flow; kit checklist; beta 70405 warning; calibration images from deployment camera.

[SAY] The capstone is an edge vision application on the LicheeRV Nano: camera, preprocessing, INT8 dot-cvimodel on the SG2002 NPU, post-processing, and a meaningful output — a label, a detection overlay, an alert, or an actuation signal. Kit check before Week 8. Board variant: B basic, E with 100 megabit Ethernet, W with Wi-Fi 6 and BLE, or WE with both. Camera: a 4-lane MIPI CSI module, 22-pin; Sipeed’s camera 3754 is one option. Power: USB Type-C cable and a 5 volt supply. Storage: a TF card or SD NAND with the Buildroot or Debian image. Network: Wi-Fi 6, 100 megabit Ethernet, or USB RNDIS for setup. Optional: display, enclosure, mount; plan a thermal soak in the enclosure. Check the revision: beta PCB 70405 is limited to 0.5 TOPS. Collect calibration images from the deployment camera and lighting early. Week 11 covers Label Studio and Ultralytics YOLO for custom detection; a classification project can start from an existing dataset.

[PAUSE 30 s] Students write their kit list and mark what they still need to order.

[DO] Hold the kit list; ask which variant students need; point to the 70405 warning.

[TRANSITION] Finally, the assignment and the exercises that rehearse it.

**[1:40:30–1:43:00] Slide 26 — Assignment briefing and homework**

[ON SCREEN] Feasibility brief 20 points; scenarios; deliverables; rubric weights; homework: Exercise 2 and 3, brief, kit read.

[SAY] The Week 7 assignment is an Edge Deployment Feasibility Brief, 20 points, due before Week 8, Session 1. Choose one scenario: the warehouse safety camera with Detector-D, the solar crop camera with CIFAR10CNN, or your own application with approval. Submit a feasibility folder with budget code, budget JSON, pipeline dot-md, a 400-to-600-word brief with the required “Tools used” disclosure, and an assumptions file. The rubric: completeness and reproducibility four points; model budget five; cloud-versus-edge and levers four; pipeline, calibration, and benchmark four; risks, kit, and communication three. Homework: Exercise 2, model budget, about 30 minutes; Exercise 3, deployment pipeline, about 30 minutes; finish the brief; complete the kit check; read references entries 9 to 14 and 18 to 23. The two exercises are the rehearsal; solutions are available after a full attempt.

[DO] Walk the deliverable list and rubric weights; stress “Tools used”.

[TRANSITION] Let’s close with the takeaway and one exit ticket.

**[1:43:00–1:45:00] Slide 27 — Summary, exit ticket, and Week 8**

[ON SCREEN] Fit/fast/change/ship bullets; exit ticket; Week 8 preview.

[SAY] Fit: the 120 mebibyte budget; Detector-D FP32 is 139.441, over; INT8 is 34.860, fits. Fast: 30 frames per second is a 25.333 millisecond inference budget; the 24 and 28 millisecond example gives 31.25 and 27.78 FPS; the median passes, p95 misses. Change: quantization — static PTQ is the NPU path — pruning, distillation, resolution; operator fallback adds 13 milliseconds and turns 38.46 into 25.64 FPS. Ship: PyTorch to ONNX, audit, calibration, TPU-MLIR CV18xx with processor cv181x, dot-cvimodel, cviruntime, benchmark. Exit ticket, one minute: name the first lever you would pull for the warehouse robot and the measurement that proves it worked. Here is the takeaway one last time: “Edge AI trades a network round trip for a local computation budget: know which constraint binds — and check it with arithmetic.” Next week: ONNX export, dynamic and static INT8 quantization, full-test accuracy, and a fair latency benchmark. Thank you.

[PAUSE 1:00] Exit ticket; take two volunteers; stop recording at 1:45:00.

[DO] Hold the exit ticket; recite the takeaway; cut to presenter camera.
