# Week 7 · Session 1 — Video recording script

## Why edge AI? Constraints, chips, and the SG2002

| Field | Value |
|---|---|
| **Module** | Week 7 — Edge AI & Hardware Foundations (From Scratch to Edge AI) |
| **Session** | 1 of 2 — Why edge AI? Constraints, chips, and the SG2002 |
| **Target runtime** | 105 minutes (fits a 90–120 minute slot) |
| **Slide count** | 27 slides (1–27, deck order) |
| **Slide deck source** | `modules/week-07-edge-ai-foundations/slides/session-1.md` (Marp Markdown; theme `slides/theme.css`) |
| **Exported deck** | `modules/week-07-edge-ai-foundations/slides/export/session-1.html` · `slides/export/session-1.pptx` |
| **Recording assets** | Slides above; figures `slides/figures/edge-vs-cloud.svg` and `slides/figures/sg2002-block.svg`; canonical numbers `demos/artifacts/edge_budget_results.json`; `demos/week07_demo_1_edge_budget.py` (reference only; no notebook run in Session 1) |
| **Presenter** | Lead instructor, on camera (picture-in-picture) with 1080p slide screen capture |
| **Format** | Recorded lesson: presenter camera + slide narration + live annotation + pause-and-attempt student activities; no live demo; 10-minute break at 0:47 |

**Takeaway sentence (read twice at the open and twice at the close):** “Edge AI trades a network round trip for a local computation budget: know which constraint binds — latency, bandwidth, privacy, power, memory, or compute — and check it with arithmetic.”

**Production notes**

- Screen-capture at 1080p (1920 × 1080, 30 fps); slide full-frame with the presenter in a corner picture-in-picture.
- Cursor highlighting on; point at the number being discussed and annotate the cloud timeline and the SG2002 block diagram; never park the pointer over a formula.
- Caption-friendly delivery: short sentences, steady pace, numbers read in groups (“four hundred ninety-seven point six six four milliseconds”), explicit units (“bytes”, “decimal megabytes”, “mebibytes”, “milliseconds”, “microseconds”, “percentage points”).
- Define each acronym on first spoken use: SoC, NPU, CPU, GPU, MAC, TOPS, INT8, BF16, RTT, FPS, MIPI CSI, DSI, BLE, OS. Say “RISC-V Xuantie C906” and “Arm Cortex-A53” clearly.
- Do not read slide text verbatim; explain the “why”, use the lesson’s arithmetic, paraphrase tables while pointing at rows.
- Canonical numbers only, exactly as in `demos/artifacts/edge_budget_results.json` and the instructor guide: 6,220,800 B raw frame; 622,080 B JPEG 10:1; 1.493 Gbit/s raw and 149.299 Mbit/s JPEG per camera; 1.194 Gbit/s and 11.944 Gbit/s for 8 cameras; 497.664 ms transfer; 562.664 ms cloud round trip; 5,041.64 ms raw round trip; 33 ms edge; 17.05× and 152.78×; 37 Wh; 0.345 W; 107.2 h; 120 MiB working budget; 47.2 ms / 94.4 ms / 188.8 ms; 11.8 ms / 23.6 ms at 320×320. The board has 256 MiB (2 Gbit; vendor label “256 MB”), a pin-selectable 1 GHz C906/A53 big core, a 700 MHz C906 coprocessor, an 8051 low-power core, a 1 TOPS INT8 NPU with BF16 support, and beta PCB revision 70405 is limited to 0.5 TOPS.
- `[PAUSE]` cues are real silent holds; keep the slide or timer card up and do not fill the silence. Timestamps are targets for a live-recorded session: the scripted spoken narration (3,623 `[SAY]` words; 3,683 including `[REVEAL]`) covers the core explanations, while timed pauses, live annotation, student activities, checkpoints, and the break occupy the rest of each segment; do not pad the narration to fill time.
- Never say “zero latency”. If a student or slide prompt uses it, correct it to “ultra-low latency”.

---

## Run of show

| Timestamp range | Slide number(s) | Segment title | Mode |
|---|---|---|---|
| 0:00–0:05 | 1–3 | Welcome, roadmap, and session map | presenter camera + slide narration |
| 0:05–0:29:30 | 4–11 | What edge AI is, the cloud round trip, Three Ls, worked example, Checkpoint 1 | slide narration + student activity |
| 0:29:30–0:47 | 12–16 | Embedded constraints, CPU/GPU/NPU, Checkpoint 2 | slide narration + student activity |
| 0:47–0:57 | 17 | Break | break |
| 0:57–1:19:30 | 18–23 | Checkpoint 2 answers, TOPS, SG2002, LicheeRV Nano, design implications | slide narration + student activity |
| 1:19:30–1:33 | 24–26 | Applications, misconceptions, key takeaways | slide narration + student activity |
| 1:33–1:45 | 27 | Homework, exit ticket, next session | presenter camera + student activity |

**Timing notes.** Timestamps match the deck’s speaker notes and the lesson plan: roadmap 0:00–0:05; why edge AI 0:05–0:29:30 (Checkpoint 1 at 0:23–0:27); constraints and processors 0:29:30–0:47 (Checkpoint 2 at 0:43–0:47); break 0:47–0:57; answers, TOPS, SG2002 and implications 0:57–1:19:30; applications, misconceptions, takeaways 1:19:30–1:33; wrap-up 1:33–1:45. Activity blocks combine independent calculation, pair discussion, and silent pauses. The spoken `[SAY]` lines total 3,623 words (3,683 including `[REVEAL]`) — roughly 25.9 minutes at 140 wpm — by design: the remaining segment time is for `[DO]` actions, silent `[PAUSE]` time, student work, answer discussion, the exit ticket, and the break, not continuous talk.

---

## Detailed script

**[0:00–0:01:30] Slide 1 — Why edge AI? Constraints, chips, and the SG2002**

[ON SCREEN] Title slide, session line, takeaway box.

[SAY] Welcome to Week 7. Weeks 1 through 6 built models that run on a laptop. Today we ask a different question: what changes when that model has to run on a small, cheap, fanless board in the physical world? Here is our compass for both sessions. “Edge AI trades a network round trip for a local computation budget: know which constraint binds — latency, bandwidth, privacy, power, memory, or compute — and check it with arithmetic.” Let me say that again. “Edge AI trades a network round trip for a local computation budget: know which constraint binds — latency, bandwidth, privacy, power, memory, or compute — and check it with arithmetic.” Session 1 is concepts and hardware. Session 2 turns them into budgets, optimization choices, and a deployment plan. No board is needed today.

[DO] Read the takeaway twice; cut to presenter camera.

[TRANSITION] Let’s place Week 7 on the road from a trained model to a shipped device.

**[0:01:30–0:03:30] Slide 2 — Where we are: from model to edge**

[ON SCREEN] Weeks 1–12 roadmap table; Week 7 highlighted; Week 8 ONNX and INT8; Week 9 TPU-MLIR; Week 10 LicheeRV Nano; Week 12 capstone.

[SAY] Read the table as a pipeline, not a list. Weeks 1 to 6 built your Python, data, machine-learning, PyTorch, and CNN skills. Week 6 ended with a trained CIFAR-10 classifier and a saved checkpoint. Week 7 is the planning week: why edge AI exists, what constraints bind, and what has to fit. Week 8 is the measurement and optimization lab: export to ONNX, quantize to INT8, and benchmark fairly. Week 9 compiles the model for the neural processing unit with TPU-MLIR into a dot-cvimodel file. Week 10 runs it on the LicheeRV Nano with a camera. Week 11 builds a custom dataset and YOLO workflow; Week 12 is the capstone. Notice that Week 7 has no notebook lab of its own: it is where you learn to think before you measure.

[DO] Point to the Week 7 row, then Week 8 and Week 9; circle “planning week”.

[TRANSITION] Here is what you will be able to do by the end of this session.

**[0:03:30–0:05:00] Slide 3 — Session 1 at a glance**

[ON SCREEN] LO1–LO3 bullets; agenda with break at 0:47 and checkpoints at 0:23 and 0:43.

[SAY] Three outcomes today. First, compare cloud and edge AI across latency, bandwidth, privacy, and power — and use the phrase “ultra-low latency”, never “zero latency”. Second, explain the embedded constraints — RAM, storage, power, and thermal — and match a workload to a CPU, a GPU, or an NPU. Third, describe the SG2002 and LicheeRV Nano subsystems with the correct facts and limits. Here is the shape of the session: about five minutes of welcome, twenty-four and a half minutes on why edge AI, seventeen and a half on constraints and processors, a ten-minute break at 0:47, twenty-two and a half on TOPS and the SG2002, thirteen and a half on applications, misconceptions, and takeaways, and twelve for homework and your exit ticket. There are two checkpoints, one before the break and one right before it.

[DO] Walk the objectives, then the agenda; hold on “Break (10)”.

[TRANSITION] First, what do we actually mean by edge AI?

**[0:05:00–0:08:00] Slide 4 — What is edge AI?**

[ON SCREEN] Edge AI vs cloud AI definitions; doorbell and phone examples; “a placement decision, not a slogan”.

[SAY] Edge AI means running inference on or near the device that produces the data: a camera, a robot, a phone, a field sensor. Cloud AI means the model runs in a remote data centre, and the device sends data and waits for a result. The real question is where computation happens and what crosses the network. It is not “no cloud anywhere”. A doorbell that detects a wake word locally and uploads only an event clip is an edge design with a cloud component. An app that uploads every frame is a cloud design, even though it runs on a phone. Think about the products you used today. Your phone’s face unlock is edge inference. A photo search that runs in the cloud is cloud inference. Edge AI is a placement decision, not a slogan.

[PAUSE 30 s] Students write one edge and one cloud AI product they used today.

[REVEAL] Ask two students to share; name the placement decision in each.

[DO] Point to the two examples; keep the definition short.

[TRANSITION] Once data leaves the device, what does it actually cost in time?

**[0:08:00–0:11:00] Slide 5 — The cloud round trip**

[ON SCREEN] Chain: capture → encode → uplink → RTT → cloud inference → downlink → action; five latency components; 25 + 8 = 33 ms locally; ultra-low, not zero.

[SAY] Follow the chain. Capture and encode on the device. Uplink transfer. Network round-trip time, RTT. Cloud inference: queuing, preprocessing, model execution, post-processing. Downlink and action. Only one of those five components is “the model”. The network can dominate. If the model takes 25 milliseconds and the network adds 500, optimizing the model buys you almost nothing for latency. The local edge path still has capture, preprocessing, inference, and post-processing; it removes transfer, RTT, and downlink. In our planning numbers, inference is 25 milliseconds and capture plus pre- and post-processing is 8 milliseconds, for 33 milliseconds locally. That is ultra-low latency — not zero latency, because the computation and the camera still take time. Make this sentence yours: edge removes the network round trip, not the computation.

[PAUSE 20 s] Ask: “Where does the 33 ms go, and where does the 562 ms go?” Students write two lists.

[DO] Trace each link of the chain with the pointer; underline “ultra-low latency — not zero”.

[TRANSITION] That gives us one axis. There are four that matter.

**[0:11:00–0:14:00] Slide 6 — Cloud vs edge: four axes**

[ON SCREEN] Dense table: latency, bandwidth, privacy/law, power, best at.

[SAY] Four axes. Latency: cloud depends on link, RTT, and queuing; edge is local and predictable, but not zero. Bandwidth: cloud must carry raw or compressed sensor data; edge carries results, alerts, or small events, and can run offline. Privacy and law: cloud data leaves the site; edge data can stay on-device, though the device itself must be secured. Power: the cloud is constrained by data-centre cost, not battery, but the device still spends energy on the radio; edge is constrained by battery, solar, or Power over Ethernet. And the “best at” row is the honest one: the cloud is better for training, large models, batch analytics, central data, and updates. Edge is better for real-time decisions, constrained links, offline operation, and data localisation. Edge moves complexity from the data centre to the device. Memory, thermal, compiler, and field maintenance become your problem.

[DO] One concrete example per axis; hold on “privacy is not automatic”.

[TRANSITION] These four axes compress into a memorable shorthand: the Three Ls.

**[0:14:00–0:16:30] Slide 7 — The Three Ls**

[ON SCREEN] Latency, Limits of bandwidth, Law/privacy, plus power/autonomy.

[SAY] The Three Ls. Latency: a robot that must stop before hitting a person cannot wait for a network round trip plus a cloud queue. Local processing removes the network from the critical path. Limits of bandwidth: eight 1080p cameras at 30 frames per second need about 1.19 gigabits per second even with ten-to-one JPEG compression, and about 11.94 gigabits per second raw. A 10 megabit uplink carries neither. Law and privacy: medical images, identity documents, factory drawings, and personal video may be regulated or sensitive. Keeping raw data on-site reduces legal risk and data volume; sending features or alerts is a middle path. And a fourth practical driver: power and autonomy. A solar field node or battery robot must work when mains power or the network is absent. In many deployments the Ls push the same way, but not always: a clinic may want local capture and cloud specialist review — that is hybrid.

[PAUSE 30 s] Students match each L to one of the upcoming Checkpoint 1 scenarios.

[DO] Point to each L; note “often aligned, not always”.

[TRANSITION] Let’s put numbers on the bandwidth L with a worked example.

**[0:16:30–0:20:30] Slide 8 — Worked example: eight cameras on a 10 Mbit/s uplink**

[ON SCREEN] `edge-vs-cloud.svg`: cloud path 562.664 ms, edge path 33 ms; note with frame sizes and rates.

[SAY] Eight 1080p RGB cameras at 30 frames per second. A raw frame is 1920 times 1080 times 3 bytes: 6,220,800 bytes, or 6.221 decimal megabytes, or 5.933 mebibytes. At ten-to-one JPEG, a frame is 622,080 bytes. Now the rates: raw is 6,220,800 times 30 times 8, which is 1,492,992,000 bits per second — 1.493 gigabits per second per camera; eight cameras are 11.944 gigabits per second. JPEG is 149.299 megabits per second per camera; eight are 1.194 gigabits per second. The uplink delivers 10 megabits per second, which is 1.25 megabytes per second. One JPEG frame takes 622,080 times 8 divided by ten million: 497.664 milliseconds. Add 40 milliseconds of RTT and 25 milliseconds of cloud inference: 562.664 milliseconds. The edge path is 25 plus 8, or 33 milliseconds. That is 17.05 times lower than the cloud JPEG path. The raw path is 5,041.64 milliseconds, 152.78 times lower. Why is raw so much worse? Because it is ten times the data. And why does this matter at scale? Continuous JPEG from one camera is 1,612.4 gigabytes per day; eight cameras are 12,899.5 gigabytes per day. Edge systems upload decisions and events, not raw streams.

[PAUSE 45 s] Students compute one row: “If the link were 100 Mbit/s, what would the JPEG round trip be?” Timer card: “transfer + RTT + inference”.

[REVEAL] 49.766 ms transfer + 40 + 25 = 114.766 ms; still 3.48× the 33 ms edge path.

[DO] Point at each box in the figure as you speak; annotate 497.664 + 40 + 25.

[TRANSITION] Edge is not always the answer. When does the cloud still win?

**[0:20:30–0:23:00] Slide 9 — When the cloud still wins**

[ON SCREEN] Worksheet table with four scenarios and scores; thresholds; “discussion aid, not a law”.

[SAY] Here is a five-criterion worksheet: latency, bandwidth, privacy, autonomy, and scale, each scored zero to two; seven or more recommends edge, four to six hybrid, three or less cloud. The warehouse safety camera scores seven: edge. The solar crop camera scores eight: edge. The clinic triage scores five: hybrid. The archived drone imagery scores zero: cloud. Notice the archive row: batch, non-sensitive, latency-tolerant data belong on a central GPU cluster. The clinic row is the interesting one: privacy pushes local capture or pre-screening; specialist review and model updates push a cloud component. The worksheet is a discussion aid, not a law. It makes your assumptions visible. The hardware fit check and the accuracy requirement still decide. Which row would you challenge, and why?

[PAUSE 45 s] Pairs challenge one row; listen for “what about model updates?” and “what about privacy?”.

[DO] Point to archive and clinic rows; underline the thresholds.

[TRANSITION] Let’s test the worksheet on three new scenarios.

**[0:23:00–0:27:00] Slide 10 — Checkpoint 1 — cloud, edge, or hybrid?**

[ON SCREEN] Three scenarios: conveyor grommets at 20 parts/s; 50,000 archived drone images; clinic triage 500 images/day.

[SAY] Three scenarios. One: a factory detects missing grommets on a conveyor moving 20 parts per second. Drawings are confidential. The line runs 24 hours a day. Two: a research group analyzes 50,000 archived drone images for a monthly crop-yield report. The images are public and already in the cloud. Three: a clinic network triages 500 images per day. Patient images are regulated, and specialist review happens centrally. Decide edge, hybrid, or cloud for each, and name the strongest reason. Two minutes on your own, then compare with a neighbour. Think about which L is binding, not which technology sounds impressive.

[PAUSE 3:00] Students work individually, then in pairs. Timer card with the three scenarios. Circulate; listen for “real-time”, “bandwidth”, “privacy”, “batch”.

[REVEAL] Do not reveal answers yet; tell students the answers are on the next slide.

[DO] Hold each scenario up; point to “20 parts per second”, “public”, “regulated”.

[TRANSITION] Let’s compare your reasoning.

**[0:27:00–0:29:30] Slide 11 — Checkpoint 1 — answers**

[ON SCREEN] Answers 1–3 with binding constraints.

[SAY] One: edge, or mostly edge. Hard real time at 20 parts per second, confidential drawings, and a continuous stream favor local inference; only counts and defect records need to leave the line. Two: cloud. Latency-tolerant, batch, non-sensitive, and central compute scales more cheaply than hundreds of small boards. Three: hybrid. Regulation favors local capture or pre-screening; central specialist review and model updates justify a cloud component, but raw sensitive images should not be uploaded. If you answered edge for everything, re-read the archive case. If you answered cloud for everything, re-read the factory case. The binding constraint decides, not the fashion. Now that we know why edge exists, what makes an edge device different from a laptop?

[DO] Reveal each answer; ask who changed their mind and what fact did it.

[TRANSITION] Four constraints define the edge device.

**[0:29:30–0:33:00] Slide 12 — Embedded constraints: the four walls**

[ON SCREEN] Four walls: RAM (256 MiB, 120 MiB budget), storage (TF/SD NAND; 120 MB vs 30 MB), power (USB-C/battery/solar), thermal (fanless, throttling).

[SAY] Four walls. RAM: the SG2002 has 256 mebibytes of DDR3 in the package — 2 gigabits, which the vendor labels “256 MB” — shared with Linux. Our planning reserves are 64 mebibytes for the OS, 24 for runtime and driver, 16 for camera and I/O buffers, and 32 for safety headroom. That leaves 256 minus 64 minus 24 minus 16 minus 32: 120 mebibytes for weights plus activations. Storage: TF card or SD NAND. A 30-million-parameter FP32 model needs 120 megabytes of raw weights, or 30 megabytes in INT8; datasets, logs, and model versions compete for space. Power: USB Type-C at 5 volts is typical, or a battery or solar panel; energy per inference and average power matter, not just peak current. Thermal: no fan in a sealed enclosure. When the chip reaches its temperature limit, thermal throttling lowers clocks and power, so short bursts overstate sustained performance.

[PAUSE 30 s] Students write the 120 MiB arithmetic and one consequence of each wall.

[DO] Write 256 - 64 - 24 - 16 - 32 = 120 MiB; point to “throttling”.

[TRANSITION] These constraints do not act alone.

**[0:33:00–0:36:00] Slide 13 — Constraints interact**

[ON SCREEN] Energy example 37 Wh, 12.3 h at 3 W, 0.345 W duty → 107.2 h / 4.47 days; memory shared; thermal sustained; design changes.

[SAY] They interact. Take energy. A 10,000 milliamp-hour battery at 3.7 volts stores 37 watt-hours. At 3 watts continuously, that lasts 37 divided by 3, about 12.3 hours. But with a 10 percent duty cycle — 3 watts for 1 minute every 10 minutes, and 0.05 watts asleep — the average is 0.1 times 3 plus 0.9 times 0.05, or 0.345 watts. Then 37 divided by 0.345 is 107.2 hours, about 4.47 days. These are illustrative planning numbers, not a board measurement, but they show why duty cycling can matter more than shaving milliseconds off inference. Memory is shared: weights, activations, runtime, and OS compete; a model file alone is not a memory budget. Thermal limits are sustained limits: a sealed box keeps out rain and dust but traps heat, so soak-test in the enclosure. Power and thermal can force a design change: lower resolution, a smaller model, or a lower frame rate. The binding constraint is rarely the one students expect. Compute the budget before choosing the model.

[PAUSE 30 s] Students calculate the battery runtime at 5 W continuous; answer 7.4 h.

[DO] Work the duty-cycle arithmetic line by line; underline “0.345 W”.

[TRANSITION] Now the processors that run inside that budget.

**[0:36:00–0:40:00] Slide 14 — CPU, GPU, NPU: three designs, three jobs**

[ON SCREEN] Dense table comparing design, strength, weakness, role on the LicheeRV Nano.

[SAY] Three designs. A CPU has a few complex cores, branch prediction, and large caches; it is good at sequential logic, control, general-purpose code, and the operating system, but has lower parallel throughput for dense matrix math. A GPU has many simple parallel cores; it is great for training and parallel workloads, but high power and area make it too large for a tiny board. An NPU is a fixed-function array of multiply–accumulate units with local SRAM and reduced precision; it is efficient for dense tensor operations, especially INT8, but has narrow operator support and needs a compiler and a converted model. On the LicheeRV Nano, the CPU runs Linux, the camera pipeline, preprocessing, post-processing, and networking; the NPU executes the compiled dot-cvimodel; the 8051 low-power core handles simple always-on tasks while the big cores sleep. Put each job on the right processor: training a 10-million-parameter model is a GPU in the cloud; classifying a frame at 30 frames per second is the NPU; resizing frames is the CPU.

[DO] Point to the “role” column; ask students where training goes (not the board).

[TRANSITION] Let’s look inside that NPU.

**[0:40:00–0:43:00] Slide 15 — Inside the NPU**

[ON SCREEN] MAC arrays, local SRAM and data reuse, 1 TOPS INT8 plus BF16, operator support; CPU does pre/post.

[SAY] Inside the NPU are arrays of multiply–accumulate units. One MAC computes a times b plus c; a two-dimensional array computes many dot products in parallel, which is exactly what a convolution or a dense layer needs. Local SRAM and a dataflow that reuses weights and activations avoid expensive main-memory traffic. That is why an NPU delivers throughput at low power: most energy in a large model goes to moving data, not doing arithmetic. Two consequences. First, precision matters. The SG2002 NPU is rated at 1 TOPS for INT8, 8-bit integer arithmetic, and it supports BF16, 16-bit brain floating point. The 1 TOPS rating is for INT8, not for every precision; do not invent a BF16 TOPS number. Second, operator support matters. The NPU runs the operations its compiler knows. An unsupported activation or custom layer may fall back to the CPU, splitting the graph and adding memory copies. That becomes a checklist in Session 2 and a compiler job in Week 9.

[PAUSE 30 s] Students write one reason NPUs are efficient and one reason they are fragile.

[DO] Point to “1 TOPS INT8” and “BF16”; note “CPU still does real work”.

[TRANSITION] Quick check before the break.

**[0:43:00–0:47:00] Slide 16 — Checkpoint 2 — match the processor**

[ON SCREEN] Four jobs: Linux/SSH/preprocess; 30 FPS classifier; train a 10M model; low-power button press.

[SAY] Four jobs. One: run Linux, handle SSH, and preprocess camera frames. Two: execute a 30 frames-per-second CNN classifier on the 1 TOPS INT8 NPU. Three: train a 10-million-parameter model on a large image dataset. Four: stay alive at very low power and detect a button press while the big cores sleep. Write your answers; we will check them after the break. Two minutes on your own, one minute to compare. Think about the processor classes we just described, and remember that the NPU runs the compiled model, not Python.

[PAUSE 3:00] Students answer; timer card with the four jobs. Circulate; listen for “NPU” on job 2 and “8086” or “GPU” on job 4.

[REVEAL] Do not reveal until after the break.

[DO] Hold on the break card next; announce “we return at 0:57”.

[TRANSITION] Break time. When we come back, we check the answers and then ask why 1 TOPS is not a promise.

---

**[0:47:00–0:57:00] Slide 17 — Break — 10 minutes**

[ON SCREEN] Break slide: return at 0:57; prompt about the binding constraint for the final-project idea.

[SAY] Break for ten minutes. We return at 0:57. While you are away, think about your final-project idea: which constraint binds — latency, bandwidth, privacy, power, memory, or compute? Keep a note; we will use it in Session 2.

[BREAK — 10 minutes]

[ON SCREEN — during the break] “Break — we return at 0:57” card with 10:00 countdown and the prompt: “Which constraint binds in your final-project idea?” Week 7 takeaway at the bottom; low music.

[DO] Stop lecture capture and keep the break card running; resume recording at 0:57.

[RE-ENTRY] Welcome back. We stopped at the Checkpoint 2 questions; let’s resolve them, then ask why 1 TOPS is not a promise.

[TRANSITION] Continue at Slide 18 at 0:57.

---

**[0:57:00–0:59:30] Slide 18 — Checkpoint 2 — answers**

[ON SCREEN] Answers 1–4 with processor classes.

[SAY] One: the CPU big core — the 1 gigahertz RISC-V C906 or Arm Cortex-A53 — runs Linux and general-purpose control and preprocessing. Two: the NPU executes the dense INT8 tensor operations; the CPU still handles capture, preprocessing, and post-processing. Three: a GPU cluster in the cloud; training needs high throughput and flexible precision, and the embedded NPU is an inference device. Four: the 8051 low-power core — simple always-on tasks at low power while the main cores sleep. A common slip is “the CPU runs the model because PyTorch is Python”. On this board, the NPU runs the compiled dot-cvimodel; Python or C plus-plus application code runs on the CPU. Now, if the NPU is rated 1 TOPS, why can’t I just divide my FLOPs by one trillion?

[DO] Reveal each answer; ask for a one-line reason.

[TRANSITION] Because 1 TOPS is a peak, not a promise.

**[0:59:30–1:03:00] Slide 19 — TOPS is a peak, not a promise**

[ON SCREEN] 1 TOPS = 10^12 ops/s; 1 MAC = 2 FLOPs; Detector-D 47.2 GFLOPs → 47.2 / 94.4 / 188.8 ms; 320×320 → 11.8 / 23.6 / 47.2 ms; TinyCNN 2.234 µs; CIFAR 59.45 µs.

[SAY] One TOPS is ten to the twelfth operations per second. Our convention is one MAC equals two FLOPs, so state the convention when you compare vendors. The peak floor is FLOPs divided by ten to the twelfth, times a thousand for milliseconds. Detector-D is 47.2 gigaflops: 47.2 milliseconds at peak, 94.4 at 50 percent, 188.8 at 25 percent. For a 30 frames-per-second target with 8 milliseconds of overhead, the inference budget is 25.333 milliseconds; the 640-by-640 detector misses even at 100 percent. Cut the input to 320 by 320: 11.8 gigaflops, 11.8 milliseconds at peak, 47.2 at 25 percent, and 23.6 at 50 percent. It fits only at high utilization. For TinyCNN, the floor is 2.234 microseconds; CIFAR10CNN is 59.45 microseconds. Real latency is dominated by capture, preprocessing, and overhead. FLOPs compare architectures; they do not predict latency.

[PAUSE 30 s] Students compute Detector-D at 320×320 and 50%: 11.8 / 0.5 = 23.6 ms; compare with 25.333 ms.

[DO] Write 47.2 × 10^9 / 10^12 = 47.2 ms; then 47.2 / 0.25 = 188.8 ms.

[TRANSITION] Now the chip that packages all of this.

**[1:03:00–1:07:00] Slide 20 — SG2002 at a glance**

[ON SCREEN] Spec list: big core, coprocessor, low-power, NPU, memory, camera, network, OS, beta caveat.

[SAY] The SG2002. A 1 gigahertz big core that is pin-selectable between the RISC-V Xuantie C906 and the Arm Cortex-A53 — selectable, not simultaneous. A 700 megahertz RISC-V C906 coprocessor. An 8051 low-power core. A 1 TOPS INT8 NPU with BF16 support. 256 mebibytes of DDR3 in the package — 2 gigabits, vendor label “256 MB” — shared with Linux. A 4-lane MIPI CSI camera input, 22-pin, with dual CSI split. Wi-Fi 6 and BLE on W variants; 100 megabit Ethernet on E variants. Buildroot Linux or Debian. And the caveat: beta PCB revision 70405 is limited to 0.5 TOPS. Two facts students often get wrong: the big core is selectable, not a simultaneous RISC-V plus Arm pair; and “256 MB” is 2 gigabits, which is 256 mebibytes, not 256 million bytes.

[PAUSE 30 s] Students write the three CPU classes and the beta revision limit from memory.

[DO] Read the list; underline “pin-selectable” and “70405 = 0.5 TOPS”.

[TRANSITION] Here is how the blocks connect on the board.

**[1:07:00–1:11:30] Slide 21 — Inside the SG2002**

[ON SCREEN] `sg2002-block.svg`: SoC blocks, memory, NPU, OS, board peripherals, beta warning.

[SAY] Trace the diagram. Top row: the three CPU classes — big core, coprocessor, low-power core. Middle: the NPU with its MAC arrays, local SRAM, and the compiled symmetric INT8 dot-cvimodel; and the 256 mebibytes of DDR3 shared by Linux, runtime, camera buffers, weights, and activations. Below: Buildroot Linux or Debian; cviruntime loads the model, while camera, preprocessing, and post-processing run on the CPU. On the right, the board adds a 4-lane MIPI CSI camera, a 2-lane MIPI DSI display output, TF card or SD NAND storage, one USB 2.0 Type-C port, and the network variants. The board is 22.86 by 35.56 millimetres with two 14-pin headers. Remember the warning: beta revision 70405 is limited to 0.5 TOPS. Check your board revision before quoting performance.

[PAUSE 30 s] Students name the three CPU classes, the NPU rating, and the memory size while looking at the diagram.

[DO] Point to each block as you name it; circle the NPU and the 256 MiB memory.

[TRANSITION] The board comes in four variants; choose before you order.

**[1:11:30–1:15:30] Slide 22 — LicheeRV Nano: variants, interfaces, OS**

[ON SCREEN] Variant table B/E/W/WE; camera, display, storage, USB, size, OS.

[SAY] Four variants: B is basic; E adds 100 megabit Ethernet; W adds Wi-Fi 6 and BLE; WE has both. For the camera, you need the 4-lane MIPI CSI module, 22-pin; Sipeed’s camera model 3754 is one option. The board also has a 2-lane MIPI DSI display output and supports optional 3, 5, 7, or 10-inch screens. Storage is a TF card or SD NAND; there is one USB 2.0 Type-C port. The board is 22.86 by 35.56 millimetres with two 14-pin headers and reset and boot buttons. It runs Buildroot Linux or Debian. Which variant matches your final-project network path? A fixed lab bench is convenient with E or WE; a field node wants W or WE. The kit check becomes an assignment item in Session 2, so start thinking now.

[PAUSE 30 s] Students write their intended variant and one reason.

[DO] Point to the camera row and the variant table; note “camera is a separate accessory”.

[TRANSITION] What does all of this mean for your model?

**[1:15:30–1:19:30] Slide 23 — From datasheet to design**

[ON SCREEN] Four implications: 120 MiB budget; INT8 NPU path; CPU pre/post; beta revision.

[SAY] Four implications. First, memory is shared and modest: keep the 120 mebibyte working budget in mind; INT8 weights are four times smaller than FP32, and activations must be estimated, not ignored. Second, the NPU is the fast path, but it is INT8-centric: a symmetric INT8 dot-cvimodel can use the 1 TOPS NPU; an arbitrary FP32 PyTorch checkpoint cannot. The path runs through ONNX, TPU-MLIR, and cviruntime. Third, the CPU still does real work: capture, resize, normalize, non-maximum suppression, display, and networking run on the CPU or specialized blocks. A fast NPU does not rescue slow preprocessing, and one CPU-fallback operator can consume the latency budget. Fourth, the board revision matters: beta 70405 is 0.5 TOPS; benchmark the exact board that ships. Do not ask “how many TOPS?” alone. Ask: which operator runs where, with what memory, at what sustained utilization?

[PAUSE 30 s] Turn to a neighbour and restate one implication in your own words.

[DO] Point to the 120 MiB line and the INT8 dot-cvimodel line.

[TRANSITION] Where are these boards actually used?

**[1:19:30–1:23:30] Slide 24 — Real-world edge AI applications**

[ON SCREEN] Six categories: smart cameras, industrial inspection, robotics/drones/automotive, agriculture, wearables/health, retail/warehouses/smart home.

[SAY] Six categories. Smart cameras and security detect people or events on-device and upload clips or metadata, not 24/7 video; privacy and bandwidth bind. Industrial inspection catches defects on a moving line in real time; latency and reliability bind. Robotics, drones, and automotive need ultra-low latency and offline operation; safety certification adds requirements beyond this course. Agriculture uses solar field nodes to classify leaves or spot weeds; bandwidth, power, and autonomy bind. Wearables and health keep sensitive data local and save radio energy. Retail, warehouses, and smart home run shelf inspection, barcode reading, safety monitoring, and wake-word detection on-device at low power. The pattern: the binding constraint determines the architecture, and the hardware follows. Week 7’s case study is a solar crop camera, not the conveyor inspection camera from Week 8.

[PAUSE 30 s] Students pick one application and name the binding constraint.

[DO] Point to each category; ask for the L that binds in two of them.

[TRANSITION] Let’s clear up the myths that survive into exams and project proposals.

**[1:23:30–1:28:30] Slide 25 — Common misconceptions**

[ON SCREEN] Five myth/reality rows.

[SAY] Five myths. “Edge AI means zero latency.” No: local work still takes time; capture plus inference plus pre- and post-processing is 33 milliseconds in our plan. Say ultra-low latency; never zero. “Edge AI is always better than cloud.” No: batch analytics, large-model training, central data, elastic scale, and frequent updates favor the cloud; hybrid designs are common. “The SG2002 runs RISC-V and Arm cores together.” No: the 1 gigahertz big core is pin-selectable, C906 or A53; the 700 megahertz C906 is a separate coprocessor; an 8051 handles low-power tasks. “256 MB means 256 million bytes.” No: it is 2 gigabits, which is 256 mebibytes, or 268.4 decimal megabytes. “1 TOPS means my 47 gigaflop model runs in 47 milliseconds.” No: 47.2 milliseconds is the peak floor at 100 percent; at 25 percent utilization it is 188.8 milliseconds. And beta board 70405 is limited to 0.5 TOPS.

[PAUSE 45 s] Cover the Reality column; students correct each myth aloud.

[REVEAL] Reveal one row at a time; insist on “ultra-low” and “pin-selectable”.

[DO] Point to each row; hold on the zero-latency correction.

[TRANSITION] Let’s bring it together.

**[1:28:30–1:33:00] Slide 26 — Key takeaways**

[ON SCREEN] Five takeaway bullets and the takeaway sentence.

[SAY] Five takeaways. The Three Ls — latency, limits of bandwidth, law and privacy — plus power and autonomy as a fourth driver. Constraints: RAM, storage, power, and thermal; 256 mebibytes shared with Linux leaves a 120 mebibyte working budget; thermal throttling is a sustained limit. Processors: CPU for control and sequential work, GPU for parallel throughput at higher power, NPU for dense low-precision MACs. The SG2002: pin-selectable 1 gigahertz C906 or A53 big core, 700 megahertz C906 coprocessor, 8051 low-power core, 1 TOPS INT8 NPU with BF16, 256 mebibytes of DDR3, 4-lane MIPI CSI; beta 70405 is 0.5 TOPS. TOPS is a peak: 47.2 gigaflops is 47.2 milliseconds at 100 percent and 188.8 milliseconds at 25 percent; FLOPs do not predict latency. Here is the takeaway again: “Edge AI trades a network round trip for a local computation budget: know which constraint binds — and check it with arithmetic.” Say it with me.

[DO] Recite the takeaway with students; cut to presenter camera.

[TRANSITION] Before you go, the homework and your exit ticket.

**[1:33:00–1:45:00] Slide 27 — Homework, exit ticket & next session**

[ON SCREEN] Exercise 1 (~25 min); references 1, 2, 6, 7, 10; kit check; exit ticket; Session 2 preview.

[SAY] Before Session 2: complete Exercise 1, the cloud-versus-edge latency and bandwidth notebook, about 25 minutes. Read references entries 1, 2, 6, 7, and 10 — the Sipeed wiki, the SG2002 TRM and datasheet, and the TPU-MLIR CV18xx guide. Start the kit check: which LicheeRV Nano variant, camera, power, storage, and network will you need? Bring one question to Session 2. Now the exit ticket, one minute on paper: name one application, state edge, cloud, or hybrid, and name the binding constraint. Remember the warehouse robot, the solar crop camera, and the archive—each has a different answer. Session 2 turns these ideas into budgets: three models, four budgets, four levers, and one pipeline from PyTorch to dot-cvimodel and cviruntime. We will also brief the 20-point feasibility assignment and the final-project kit. Thank you; see you in Session 2.

[PAUSE 1:00] Exit ticket; then take two or three volunteers.

[DO] Hold the exit-ticket prompt; collect responses; stop recording at 1:45:00.
