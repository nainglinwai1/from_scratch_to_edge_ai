# Week 12 · Session 1 — Video recording script

## Capstone studio: integrate, measure, document

| Field | Value |
|---|---|
| **Module** | Week 12 — Final Project & Showcase (From Scratch to Edge AI) |
| **Session** | 1 of 2 — Capstone studio: integration & evidence |
| **Target runtime** | 105 minutes (fits a 90–120 minute slot) |
| **Slide count** | 24 slides (1–24, deck order) |
| **Slide deck source** | `modules/week-12-capstone-showcase/slides/session-1.md` (Marp Markdown; theme `slides/theme.css`) |
| **Exported deck** | `modules/week-12-capstone-showcase/slides/export/session-1.html` · `modules/week-12-capstone-showcase/slides/export/session-1.pptx` |
| **Recording assets** | Slides above; deployment pipeline `shared/diagrams/deployment-pipeline.svg`; capstone milestones `slides/assets/capstone-milestones.svg`; integration contract `slides/assets/integration-pipeline.svg`; evidence levels `slides/assets/evidence-levels.svg`; fallback ladder `slides/assets/demo-fallback.svg`; Demo 2 synthetic log `demos/artifacts/illustrative_benchmark_log.csv`; Demo 2 report `demos/artifacts/benchmark_report_section.md`; no board required |
| **Presenter** | Lead instructor, on camera (picture-in-picture) with 1080p slide screen-capture; studio segments switch to wide classroom camera |
| **Format** | Recorded studio session: slide narration + timed pauses + student work intervals + a 10-minute break at 0:45; live demo notebooks are shown in Session 2's course, not run in Session 1 (the instructor may open Demo 1 briefly in the clinic segment) |

**Takeaway sentence (read twice at the open and twice at the close):** “A capstone is not a model that works once; it is a pipeline you can explain, measure, document, and repeat.”

**Production notes**

- Screen-capture at 1080p (1920 × 1080, 30 fps); slides full-frame with the presenter in a corner picture-in-picture. During the studio sweep, cut to the classroom wide shot and show a timer card.
- Screen text is not read verbatim. Point at the diagram stage being discussed; never park the pointer over a formula or table.
- Caption-friendly delivery: short sentences, nouns repeated instead of loose pronouns, numbers read in groups (“nineteen point four eight nine milliseconds”), explicit units (“percentage points”, “mebibytes”, “bytes”); pause at full stops.
- Define each acronym on first spoken use: NPU, TOPS, INT8, BF16, ONNX, TPU-MLIR, `.cvimodel`, `cviruntime`, RSS, P99, mAP, pp. Spell “calibration”, “quantization”, “parity”, “cvimodel” clearly.
- Canonical numbers only: SG2002 1 TOPS INT8, BF16 supported, 256 MiB shared (vendor label “256 MB”), beta PCB 70405 limited to 0.5 TOPS; Week 9 verified: ONNX 425,503 B, INT8 cvimodel 111,984 B, BF16 217,624 B, simulator 97.75% vs 97.80% on 2,000 images, −0.05 pp, qscale 0.022216, output fp32 1×10; Demo 2 synthetic log: mean 19.489 ms, P50 19.279, P95 19.995, P99 25.081, FPS 51.31; end-to-end mean 24.818, P95 25.877, P99 30.526, max 34.002, FPS 40.29; memory max 66.9 MiB = 26.1% of 256 MiB; temperature 42.2 → 60.2 °C, max 60.6, rise +18.0 °C; soak 600 s; one image of 2,000 = 0.05 pp.
- `[PAUSE]` and `[STUDIO WORK]` cues are real holds. The spoken narration below (about 3,621 words, roughly 26 minutes at 140 wpm) deliberately covers only the explanations; timed pauses, student drafting, the eight-minute studio sweep, the clinic, and the ten-minute break occupy the rest. Do not pad the narration to fill time.
- Do not claim any board measurement. Both demo notebooks are host simulations; the Week 9 numbers are host compiler/TPU-simulator results. Say “not on-board” whenever those numbers appear.

---

## Run of show

| Timestamp range | Slide number(s) | Segment title | Mode |
|---|---|---|---|
| 0:00–0:08 | 1–4 | Welcome, roadmap, and the capstone in one page | presenter camera + slide narration |
| 0:08–0:45 | 5–14 | Scoping, design, integration contract, evidence levels, benchmark protocol, worked example | slide narration + student drafting + timed pauses |
| 0:45–0:55 | — | Break | break |
| 0:55–1:28 | 15–22 | Studio brief, documentation package, rehearsal and fallback, team management, clinic triage | slide narration + student work intervals |
| 1:28–1:36 | 23 | Studio sweep (8 minutes of student work) and exit ticket | classroom camera + timer card |
| 1:36–1:45 | 24 | Summary, submission, Session 2 preview | presenter camera + slide narration |

**Timing notes.** Timestamps match the deck's speaker notes and the instructor-guide plan: welcome and map 0:00–0:08; concepts 0:08–0:45 (with short drafting pauses after Slides 5, 6, and 9 and a show-of-hands after Slide 14); break 0:45–0:55; studio brief and documentation 0:55–1:28 (each artifact slide ends with a 1-minute “apply it to your project” interval); studio sweep 1:28–1:36; wrap-up 1:36–1:45. The spoken `[SAY]` lines total about 3,621 words — roughly 26 minutes of continuous speech — by design: the remainder is for drafting, pauses, student work, clinic questions, and the break.

---

## Detailed script

**[0:00–0:01:30] Slide 1 — Capstone studio: integrate, measure, document**

[ON SCREEN] Title slide, session line, takeaway box.

[SAY] Welcome to the capstone studio. We are not learning a new algorithm today. We are taking the pieces from Weeks 7 through 11 and making one application out of them, with evidence you can defend. Here is our sentence for the week. “A capstone is not a model that works once; it is a pipeline you can explain, measure, document, and repeat.” Let me say it again. “A capstone is not a model that works once; it is a pipeline you can explain, measure, document, and repeat.” Two rules apply to every number you show today. First, label where it came from: host simulator, TPU simulator, or board. Second, never replace a board measurement with a laptop number. No board is needed for the host demo notebooks, but bring your board if you have one for the studio clinic.

[DO] Read the takeaway twice; cut to presenter camera.

[TRANSITION] Let’s place this week at the end of the road we have been walking.

**[0:01:30–0:03:30] Slide 2 — Where we are: the last mile**

[ON SCREEN] Weeks 7–12 table: what you built and what carries into the capstone.

[SAY] Read this table as one pipeline, not six separate courses. Week 7 gave you the constraints: latency, memory, and power. Week 8 gave you an ONNX model, a calibration set, and a fair latency protocol. Week 9 compiled that ONNX model with TPU-MLIR for the CV18xx path into an INT8 `.cvimodel` and checked it in the TPU simulator. Week 10 ran a compiled model with `cviruntime` on the LicheeRV Nano, with a camera. Week 11 added the Label Studio and YOLO workflow for your own data. Each week produced a piece. None of them asked you to connect everything, measure the whole system, document it, and defend it. That is Week 12. Today is integration, evidence, documentation, and rehearsal. Session 2 is the showcase.

[DO] Point Week 7 → 8 → 9 → 10 → 11 → 12 as you speak; circle “Capstone”.

[TRANSITION] Here is the map for the next hundred minutes.

**[0:03:30–0:05:30] Slide 3 — Session 1 at a glance**

[ON SCREEN] Six objectives; agenda with the break at 0:45.

[SAY] Six outcomes today. You can scope the capstone with measurable requirements, milestones, and a risk register. You can verify the six-stage integration contract, including numeric preprocessing parity. You can state and run a benchmark protocol with accuracy, latency, memory, and thermal evidence. You can assemble a reproducible documentation package. You can rehearse a five-minute demo with a fallback plan. And you can evaluate limitations, risks, and responsible-use requirements; we will also practise triaging common integration failures under time pressure. The session has two halves. Before the break, we build the mental model: scope, design, the integration contract, evidence levels, and the benchmark protocol, with a worked example. After the break, we assemble the documentation package, rehearse the demo, and spend the last part in a studio sweep with the clinic open. Break is at 0:45.

[DO] Walk the objectives, then the agenda; hold on “Break (10)”.

[TRANSITION] First, the whole capstone on one page.

**[0:05:30–0:08:00] Slide 4 — The capstone in one page**

[ON SCREEN] Goal; SG2002 facts; beta 70405 warning; deliverables; milestone diagram with 10 / 20 / 10 / 10 points.

[SAY] Here is the contract for the project. The goal is a camera input, preprocessing, an INT8 `.cvimodel` running on the SG2002 NPU, postprocessing, and a meaningful output: a class label, a detection overlay, an alert, or an actuation signal. The target is the LicheeRV Nano. Its SG2002 system on chip has a one TOPS INT8 NPU that also supports BF16, 256 mebibytes of DDR3 memory shared with Linux, and a big core you can pin to either a one gigahertz RISC-V C906 or an Arm Cortex-A53, plus a 700 megahertz C906 coprocessor. One warning: Sipeed documents beta PCB revision 70405 as limited to 0.5 TOPS. Record your board revision in your benchmark log. The four milestones carry fifty points: proposal and plan, ten points, due at the end of Week 10; working artifact and on-device benchmark, twenty points; technical report, ten points; demo and presentation, ten points. Today you finish the artifact and report. Session 2 is the demo.

[DO] Point to the 0.5 TOPS warning, then walk the milestone strip left to right.

[TRANSITION] Let’s begin where most projects succeed or fail: the requirement.

**[0:08:00–0:11:00] Slide 5 — From idea to requirements**

[ON SCREEN] Scope canvas fields; three measurable success examples; baseline rule; “one project, one claim, one baseline”.

[SAY] A capstone fails most often at scoping, not at coding. Use a scope canvas. What problem are you solving? Who is the user? What is the input? What is the output or action? What is the measurable success? What are the constraints? And what is explicitly out of scope? Make the target measurable. “Detects defects” is not a requirement. “Reaches at least ninety percent accuracy on the held-out test set, and a median end-to-end latency of at most 33.3 milliseconds on the board” is a requirement. Set the baseline before you optimize: the FP32 PyTorch model, then the compiled INT8 model, on the same split. Keep one project, one claim, one baseline. Non-goals are part of the scope: for example, not multi-camera, not battery-powered. Take sixty seconds and write your requirement as a number with a condition.

[PAUSE 60 s] Timer card: “Write your success metric as a number + condition.” Play soft music-free hold.

[REVEAL] Ask two students to read their metric; sharpen one vague example aloud.

[DO] Stand by the timer card; do not fill the silence.

[TRANSITION] Once the requirement is clear, the hardware sets the budget.

**[0:11:00–0:14:00] Slide 6 — Design under the SG2002 budget**

[ON SCREEN] Shared memory; frame-size arithmetic; design levers; 33.3 ms frame budget; record-the-decision note.

[SAY] The SG2002 has 256 mebibytes of memory, shared by Linux, your runtime, the model weights, and every activation buffer. A 224 by 224 RGB frame in eight-bit integers is 150,528 bytes, about 0.15 decimal megabytes. As float32, it is four times that: 602,112 bytes, about 0.60 megabytes. That is before a single layer runs. So the design levers matter: input resolution, class count, model size, inference cadence, and output form. At 30 frames per second, a frame lasts 33.3 milliseconds. Split that budget across capture, preprocessing, inference, postprocessing, and output. Then write down why you chose this resolution, this model, and this threshold. That is your design log, and you will need it in the report. Take forty seconds and write your frame budget: thirty-three point three milliseconds, minus your estimated capture, preprocessing, postprocessing, and output.

[PAUSE 40 s] Timer card: “33.3 ms → capture + preprocess + inference + postprocess + output.”

[REVEAL] Sample answer: 2 ms capture, 3 ms preprocess, 25 ms inference, 3 ms postprocess and output = 33 ms.

[DO] Write the split on the board; leave room for the inference budget.

[TRANSITION] The design also decides what data and calibration you need.

**[0:14:00–0:17:00] Slide 7 — Dataset, model, and calibration plan**

[ON SCREEN] Dataset card fields; model card fields; calibration rules; Week 9 reference; Week 11 workflow.

[SAY] Two documents grow with the project from today: the dataset card and the model card. The dataset card records the source and license, consent and privacy, classes, collection conditions, the split into training, validation, and test, and the label rules. The model card records architecture, parameter count, the input contract, training data, metrics, intended use, limitations, and a version or hash. Now calibration. Draw calibration images from the training split, never the test split. They must look like deployment: the same camera, same lighting, same preprocessing. Roughly one hundred to one thousand images is the usual range; the Week 9 reference used 120 raw twenty-eight by twenty-eight grayscale PNGs and a calibration run with input-num 100. In the Week 11 workflow, those deployment images come from your own Label Studio and YOLO pipeline. If your calibration set is from a phone camera and your deployment is a laptop webcam, your accuracy will tell you about it later. Better to say it in the report.

[DO] Point to “never the test split”; then to the Week 9 calibration line.

[TRANSITION] With data and calibration planned, recall what you already built.

**[0:17:00–0:21:00] Slide 8 — Optimization and compilation: what you already have**

[ON SCREEN] Deployment pipeline diagram; TPU-MLIR CV18xx flags; verified Week 9 numbers; mean/scale contract.

[SAY] This is the pipeline from Weeks 8 through 10. PyTorch exports to an FP32 ONNX graph. TPU-MLIR lowers the graph through MLIR, applies its own symmetric INT8 calibration, and emits a `.cvimodel`. On the board, `cviruntime` loads that file with `CVI_NN_RegisterModel`, reads tensors with `CVI_NN_GetInputOutputTensors`, runs inference with `CVI_NN_Forward`, and releases the model with `CVI_NN_CleanupModel`. Let me read the verified Week 9 result, and label it carefully. On the host, in a TPU-MLIR one point twenty-eight container, the TinyCNN ONNX file of 425,503 bytes compiled for the CV18xx path with processor cv181x to an INT8 `.cvimodel` of 111,984 bytes. A BF16 build was 217,624 bytes. In the TPU simulator, on the first 2,000 MNIST test images, the INT8 model scored 97.75 percent and the PyTorch FP32 model scored 97.80 percent. That is a delta of minus 0.05 percentage points. These are compiler and simulator results, not board measurements. Also note the preprocessing contract: the TPU-MLIR mean and scale form, pixel minus 33.3285 times 0.012728233, equals the training normalization, pixel over 255 minus 0.1307, divided by 0.3081. The ONNX Runtime QDQ scales from Week 8 are not reused. Your conversion log should record this whole chain.

[DO] Point at the four stages in turn; hold on “not board measurements”.

[TRANSITION] The compiled model is one stage. The application has six.

**[0:21:00–0:25:30] Slide 9 — The integration contract**

[ON SCREEN] Six-stage integration diagram with each stage’s check; host-simulator note.

[SAY] Here is the contract for the whole application. Six stages. One: capture, from the MIPI CSI camera, with a timestamp. Check: the frame decodes with the expected shape. Two: preprocess, resize, divide by 255, normalize, and arrange as NCHW float32, exactly as in training. Check: numeric parity, plus a negative control that must fail. Three: load the model. On the board, `cviruntime` loads the `.cvimodel`; in a host simulator, ONNX Runtime loads an ONNX file. Check: input and output names, shapes, and formats. Four: inference. Warm up, then time runs. Check: outputs are finite and the latency protocol is complete. Five: postprocess. Softmax, threshold, top-k, labels, or non-maximum suppression for detection. Check: the label is in range and the confidence is valid. Six: output or action. A label, an overlay, an alert, an actuation signal. Check: the output was emitted and logged with its evidence tag. A stage is done when its check passes, not when the code merely runs. The host simulator replaces stages three and four only; everything else follows the same discipline. Take one minute and write which of the six stages is currently weakest in your project.

[PAUSE 60 s] Timer card: “Which of the six stages is your weakest? Write the check that fails.”

[REVEAL] Common answers: “calibration set”, “camera format”, “no parity check”. Point to the clinic later.

[DO] Walk the six boxes left to right; then let students write.

[TRANSITION] The check that catches the most silent bugs is parity.

**[0:25:30–0:29:30] Slide 10 — Preprocessing parity: compare tensors, not labels**

[ON SCREEN] Training contract; TPU-MLIR equivalent; parity threshold; negative control; Week 9 raw-versus-normalized evidence.

[SAY] Preprocessing is where silent bugs live. For the TinyCNN example, training resizes to twenty-eight by twenty-eight, divides by 255, subtracts 0.1307, and divides by 0.3081. TPU-MLIR writes the same transform as pixel minus 33.3285, times 0.012728233. The scale is a multiplier, not a divisor. Write two implementations of your preprocessing and compare the tensors. Do not compare the final labels. On the Demo 1 synthetic frame, the pipeline and the reference differ by 2.384 times ten to the minus seven, well inside the one times ten to the minus five threshold. Then run a negative control: feed raw 0 to 255 pixels without normalization. The difference is about 236, so the parity check fails. And here is why labels cannot be your check: on this easy synthetic frame, the raw-pixel input still predicted label 7. In the Week 9 record, raw pixels scored 94.5 percent and normalized inputs scored 99.5 percent on the first 200 images. A single easy frame can hide the bug; the tensor check cannot. If you change anything in preprocessing, rerun the parity check and the negative control.

[DO] Point at 2.384e-7 and 236; underline “compare tensors, not labels”.

[TRANSITION] Parity tells you the stages connect. It does not tell you what you measured.

**[0:29:30–0:33:00] Slide 11 — Three evidence levels — never blur them**

[ON SCREEN] Evidence-level diagram: host simulator, TPU simulator, board; what each proves; report-as tags.

[SAY] Every table in your report must state its evidence level. There are three. The host simulator runs on a laptop with ONNX Runtime and an FP32 ONNX file. It proves the pipeline stages connect, the parity check works, and the timing protocol is repeatable. It cannot prove anything about the NPU, the `.cvimodel`, board memory, or temperature. The TPU simulator runs the TPU-MLIR compiler and a simulated INT8 `.cvimodel` on the host. It proves the compiler path and gives an accuracy proxy: the Week 9 example is 97.75 percent versus 97.80 percent, with a 111,984-byte model. It still does not give on-board latency or thermal data. The board, running `cviruntime` with the compiled model and the camera, is the only source of on-device latency, accuracy, memory, and thermal evidence. When both exist, report both: the simulator explains the model, the board proves the device. If you only have host evidence, say so on every table.

[DO] Point to each column and its “REPORT AS” tag; stress the minus lines.

[TRANSITION] Now the protocol for the numbers that carry the most weight.

**[0:33:00–0:36:00] Slide 12 — Benchmark protocol I — accuracy and conditions**

[ON SCREEN] Held-out split; metric; pp formula; Week 9 example; conditions block.

[SAY] Accuracy first. Use the same held-out test split for the baseline and the compiled model. Never use the test split for training, calibration, or threshold tuning. State the metric: accuracy, or mean average precision at 0.5 intersection over union, or the range from 0.5 to 0.95 for detection. Compute the accuracy delta in percentage points: quantized accuracy minus FP32 accuracy, times one hundred. In the Week 9 example, 97.75 minus 97.80 is minus 0.05 percentage points. Keep the scale in mind: on 2,000 images, one image is 0.05 percentage points, so that difference is one prediction. Always state the conditions block: dataset and split size, preprocessing, calibration source, runtime, and evidence level. A table without conditions is not evidence.

[DO] Write the delta formula on the board; circle “pp not percent”.

[TRANSITION] Accuracy is one axis. The other is time.

**[0:36:00–0:39:30] Slide 13 — Benchmark protocol II — latency, throughput, memory, thermal**

[ON SCREEN] Timing protocol; mean/P50/P95/P99; FPS formula; memory/thermal; percentile warning.

[SAY] For timing: warm up at least twenty runs. Then time at least two hundred runs; the Demo 2 log has three hundred. Batch size one. One fixed input. The same device, runtime, and thread settings for every row you compare. Report mean, P50, P95, and P99, and name what you timed: inference only, or end-to-end including capture, preprocessing, postprocessing, and output. For a single stream, frames per second equals one thousand divided by the mean latency in milliseconds. On the synthetic log, one thousand divided by 19.489 is 51.31 for inference; one thousand divided by 24.818 is 40.29 end-to-end. For memory, report peak resident set size in mebibytes and its share of 256 mebibytes. For thermal, report start, end, maximum, and the soak duration, and say whether it plateaued. A percentile without the sample count and the protocol is not evidence.

[DO] Point at warm-up, n, batch 1, and the FPS formula; note “inference vs end-to-end”.

[TRANSITION] Let’s put the protocol on a real row of numbers.

**[0:39:30–0:45:00] Slide 14 — Worked example: from a log to a claim (illustrative)**

[ON SCREEN] Demo 2 synthetic log summary: 20 warm-up + 300 timed over 600 s; latency and end-to-end statistics; accuracy delta; memory/thermal; evidence tag.

[SAY] This is Demo 2’s synthetic log, clearly labelled illustrative. Twenty warm-up runs, excluded, and three hundred timed samples taken every two seconds across a ten-minute soak. Inference latency: mean 19.489 milliseconds, P50 19.279, P95 19.995, P99 25.081, maximum 28.842. Frames per second from the mean: one thousand divided by 19.489 equals 51.31. End-to-end latency: mean 24.818, P95 25.877, P99 30.526, maximum 34.002. That maximum is above the 33 point 3 millisecond budget for 30 FPS. End-to-end FPS is 40.29. The mean fits; the tail does not. That is why we report percentiles. Accuracy, using the verified Week 9 simulator rows on 2,000 images: 97.80 percent FP32 and 97.75 percent INT8, a delta of minus 0.05 percentage points, one image. Memory peaks at 66.9 mebibytes, 26.1 percent of 256 mebibytes. Temperature rises from 42.2 to 60.2 degrees Celsius, plus 18.0 degrees, maximum 60.6. Now the claim: “The LicheeRV Nano runs at 51 FPS” is wrong, because none of these are board numbers. The correct claim names the synthetic log and the evidence level. Let’s compute one number together: what is the FPS if the mean latency is 25.0 milliseconds?

[PAUSE 30 s] Timer card: “FPS = 1000 / mean latency. 25.0 ms → ?”

[REVEAL] Answer: 1000 / 25.0 = 40.0 FPS. Say it; connect to the 33.3 ms / 30 FPS budget.

[DO] Reveal 40.0 FPS; then take the break at 0:45 sharp.

[BREAK — 10 minutes]

**[0:55:00–0:57:30] Slide 15 — After the break: what you leave with today**

[ON SCREEN] Four studio deliverables; clinic rule.

[SAY] Welcome back. For the next forty minutes the session is a studio. By 1:36 you should have four things for your own project. One: a six-stage integration checklist with pass or fail evidence. Two: a benchmark log, as CSV or JSON, and a report table generated from it. Three: the documentation package skeleton: README, model card, dataset card, calibration record, conversion log, benchmark report, risks, and Tools used. Four: a rehearsed demo outline with a fallback ladder and the fallback files saved locally. The clinic rule is simple: bring one blocked stage, the exact error, and what you tried. “It doesn’t work” is not a clinic question. As we go through the next slides, apply each one to your project during the short work intervals.

[DO] Write the four deliverables on the board; point to the clinic rule.

[TRANSITION] Start with the package a reader sees first.

**[0:57:30–1:01:30] Slide 16 — Documentation package: seven artifacts**

[ON SCREEN] Artifact table: README, model card, dataset card, calibration record, conversion log, benchmark report, Tools used; reproducibility test.

[SAY] The documentation package has seven artifacts. The README says what the project does, which hardware it needs, how to set it up, the exact commands to run, and where every file lives. The model card covers intended use, architecture, the input and output contract, metrics, and limitations. The dataset card covers source, license, consent, classes, splits, collection, and labels. The calibration record records the count, split, seed or indices, preprocessing, command, and date. The conversion log records the ONNX hash, the TPU-MLIR commands and versions, the `.cvimodel` size and hash, the tensor information, and the simulator check if you ran it. The benchmark report holds the protocol, tables, limitations, and a pointer to the raw log. And the Tools used disclosure lists every AI assistant, library, dataset, and external code, with what each contributed. The test of the package is simple: could a reader rerun your commands and reproduce your accuracy and file sizes without asking you a question? Spend one minute: open your README and check whether the commands are exact.

[STUDIO WORK — 60 s] Students check their README commands; instructor circulates.

[REVEAL] Common gap: README says “run the notebook” but does not name the environment or the model path.

[DO] Move between tables; ask one team for their README command.

[TRANSITION] Two cards carry most of the documentation marks.

**[1:01:30–1:05:30] Slide 17 — Model card and dataset card**

[ON SCREEN] Model card sections (Mitchell et al., 2019); dataset card sections (Gebru et al., 2021); course-specific additions; harm question.

[SAY] Model cards and dataset cards have established templates; both are cited in the references. The model card covers model details, intended use, factors, metrics, evaluation data, training data, quantitative analyses, ethical considerations, and caveats. For this course, add the input and output contract, parameter count, file hash, artifact size, and exact preprocessing. The dataset card covers motivation, composition, collection, preprocessing and cleaning, uses, distribution, and maintenance. For this course, add consent, privacy, license, class balance, the split rule, and known biases. Here is the test for the model card: if you cannot state who could be harmed by a wrong prediction and what is explicitly out of scope, the card is not finished. Spend one minute and write the “who could be harmed” sentence for your project.

[STUDIO WORK — 60 s] Students draft the harm/out-of-scope sentence; instructor samples two.

[REVEAL] Example: “Wrong alerts waste operator time; the system is not a safety-certified decision-maker.”

[DO] Point to the two citation templates on the slide.

[TRANSITION] The next two records make your compile reproducible.

**[1:05:30–1:09:30] Slide 18 — Calibration record and conversion log**

[ON SCREEN] Calibration fields and Week 9 example; conversion log fields; tensor info; record failures.

[SAY] The calibration record should let someone rebuild your calibration set: count, split, seed or indices, class counts, preprocessing, the raw PNG folder, and the exact command. Week 9 used 120 raw PNGs and input-num 100. The conversion log records the ONNX file and hash, the TPU-MLIR version and container, the model_transform mean and scale, the model_deploy command with INT8 and processor cv181x, the tolerance, and the output `.cvimodel` size and hash. Copy the tensor information line. For the Week 9 TinyCNN, the input was INT8, one by one by twenty-eight by twenty-eight, with qscale 0.022216; the final output was FP32, one by ten. Record failures too: which operators fell back to CPU, which settings you changed, and what the simulator reported. Spend one minute: paste your conversion command into your conversion log and check it includes the processor and quantization flags.

[STUDIO WORK — 60 s] Students copy the exact conversion command and tensor info.

[REVEAL] Missing fields most often: processor flag, calibration count, tensor qscale, model hash.

[DO] Show the Demo conversion-log template in the capstone package.

[TRANSITION] Now the report that turns logs into claims.

**[1:09:30–1:13:30] Slide 19 — Benchmark report and evidence package**

[ON SCREEN] Report structure; evidence-level captions; four companions; generate from log; graded limitations.

[SAY] The benchmark section has a fixed order: protocol, accuracy, latency and throughput, memory and thermal, limitations, next step. Put the evidence level in every table caption, not only in a footer. Every number needs four companions: what it measures, where it came from, how it was measured, and what it does not prove. Generate the tables from the raw log, the way Demo 2 builds its Markdown report from the CSV; then the report cannot drift from the data, and you ship the log and the script with it. Limitations are graded, not hidden. A small test set, one lighting condition, simulator-only accuracy, a ten-minute soak, or beta board revision 70405 at 0.5 TOPS are all real limitations to state. Give yourself one minute: open your latest result table and add the evidence level to its caption.

[STUDIO WORK — 60 s] Students add evidence-level captions to one table.

[REVEAL] Check: does the caption state dataset/split, protocol, and evidence level?

[DO] Point to Demo 2 report section in the demos folder.

[TRANSITION] With the package in shape, prepare the five minutes on stage.

**[1:13:30–1:18:30] Slide 20 — Demo rehearsal and fallback plan**

[ON SCREEN] Fallback ladder diagram; 5+3 format; five beats; record video 48 h before; pre-flight.

[SAY] The demo is five minutes plus three minutes of questions. Rehearse out loud with a visible timer, at least twice. Use five beats. Thirty seconds: the problem. Forty-five seconds: the pipeline. Two minutes: the live run, including one easy and one hard case. One minute: the evidence, one accuracy table with the delta in percentage points and one latency table with mean, P50, P95, and P99. Forty-five seconds: limitations and next step. The fallback ladder has four rungs: live board demo, recorded video, static images plus saved logs, and the host simulator. Rehearse every rung. Record the video forty-eight hours before, store all fallback files locally instead of relying on the network, and run the pre-flight checklist at T minus thirty and T minus five. If the live rung stalls for more than thirty seconds, switch down the ladder without commentary. It is good engineering, not failure. Spend one minute: write your five beat timings and decide what you will record.

[STUDIO WORK — 60 s] Students draft the five beats and choose the fallback clip to record.

[REVEAL] Show the exact 30 / 45 / 120 / 60 / 45 second beats on the timer card.

[DO] Point at each rung of the ladder; hold on “record 48 h before”.

[TRANSITION] Time management is what makes rehearsal possible.

**[1:18:30–1:23:00] Slide 21 — Time and team management**

[ON SCREEN] Critical path; buffer; daily stand-up; integration owner; team roles.

[SAY] The critical path runs from dataset to calibration, compilation, integration, benchmarking, documentation, and rehearsal. Work backwards from the due dates and add a twenty percent buffer. Freeze features twenty-four hours before the showcase; late features are how demos fail. Hold a ten-minute daily stand-up: what passed, what is blocked, who owns the next step. Give one person ownership of integration, and have everyone run the documented commands before submitting. In a team, split roles across data, model and compile, application and board, and documentation and demo. Keep a shared evidence log, and state individual contributions. With the remaining studio time, choose the single most important thing to finish next, and put it on the shared task list.

[STUDIO WORK — 45 s] Teams write one “next action, owner, time” line and share it.

[DO] Point to the critical path; ask one team for their next action.

[TRANSITION] When you get stuck, use the triage table.

**[1:23:00–1:28:00] Slide 22 — Instructor clinic and troubleshooting triage**

[ON SCREEN] Triage table: symptom, likely cause, first checks; 20-minute rule; three-attempt rule.

[SAY] Use this table when a stage blocks. A `.cvimodel` that will not load is usually a target or runtime mismatch: check the processor flag, inspect the model with the model tool, and compare the board image and runtime versions. A black, rotated, or wrong-sized camera frame is usually a sensor SKU or a format and rotation setting; test the camera with the board’s known-good tool first. Accuracy collapsing on the board points to preprocessing or calibration mismatch: run the parity check, verify the mean and scale and channel order, and recalibrate with in-domain images. Latency far above expectation suggests CPU fallback or a pipeline stall: inspect the TPU-MLIR operator assignment and time each stage separately. If the demo dies on stage, switch to the fallback rung and never debug live. And use the twenty-minute rule: if you make no progress in twenty minutes, switch to the host simulator and bring the problem to the clinic. Log each hypothesis and attempt; change one thing at a time. Now the clinic is open for the next four minutes.

[CLINIC — 4 min] Instructor takes blocked stages at the front; students continue the studio sweep.

[DO] Pick two clinic items; ask for the error text and what was tried.

[TRANSITION] Let’s finish with the studio sweep.

**[1:28:00–1:36:00] Slide 23 — Studio sweep and exit ticket**

[ON SCREEN] Six-point sweep checklist; exit-ticket question.

[SAY] You have eight minutes for the studio sweep. Work through the checklist and tick only the boxes you can support with a file. The six-stage integration checklist with pass or fail evidence. A benchmark log and a report table generated from it. README commands that run from a clean shell. The model card, dataset card, calibration record, and conversion log. A rehearsed demo outline with fallback video or static files saved locally. And every number labelled host-simulated, simulator, or board-verified. At the end, submit the exit ticket: what is the weakest evidence in your package today, and what will you do about it before Session 2? Typical answers are “accuracy only from the simulator” or “no thermal soak”. Both are fine if they are labelled and have a plan.

[STUDIO WORK — 8 min] Timer card; instructor circulates and collects exit tickets at 1:35.

[REVEAL] Share two exit-ticket examples without names.

[DO] Keep the timer visible; do not lecture during the sweep.

[TRANSITION] Here is what to submit and what happens next.

**[1:36:00–1:45:00] Slide 24 — Summary, submission, and Session 2 preview**

[ON SCREEN] Submission list; Session 2 format; what to bring; honesty rule; takeaway.

[SAY] Before Session 2, submit the working artifact: source code, the `.cvimodel`, the model card, dataset card, calibration record, and conversion log. Submit the technical report with the benchmark, whether it is board-verified or clearly labelled host and simulator evidence. Session 2 is the showcase: five minutes of demo, three minutes of questions, peer review, rubric assessment, course reflection, and the next-step roadmap. Bring a charged board and cable, the camera, the `.cvimodel`, fallback files on local disk, and a timer. The honesty rule for the submission is the same one we used all session: submit what you measured, label every number, and state what you could not measure. Let me read our takeaway once more. “A capstone is not a model that works once; it is a pipeline you can explain, measure, document, and repeat.” One last time. “A capstone is not a model that works once; it is a pipeline you can explain, measure, document, and repeat.” Good luck with the final polish; I will see you at the showcase.

[DO] Read the takeaway twice; cut to presenter camera; end recording.

**End of Session 1 script.**
