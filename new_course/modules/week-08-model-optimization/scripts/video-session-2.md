# Week 8 · Session 2 — Video recording script

## Export, quantize, benchmark

| Field | Value |
|---|---|
| **Module** | Week 8 — Model Optimization in Practice (From Scratch to Edge AI) |
| **Session** | 2 of 2 — Export, quantize, benchmark lab |
| **Target runtime** | 105 minutes (fits a 90–120 minute slot) |
| **Slide count** | 23 slides (1–23, deck order) |
| **Slide deck source** | `modules/week-08-model-optimization/slides/session-2.md` (Marp Markdown; theme `slides/theme.css`) |
| **Exported deck** | `modules/week-08-model-optimization/slides/export/session-2.html` · `modules/week-08-model-optimization/slides/export/session-2.pptx` |
| **Recording assets** | Slides above; Demo 1 `modules/week-08-model-optimization/demos/week08_demo_1_export_onnx.ipynb`; Demo 2 `modules/week-08-model-optimization/demos/week08_demo_2_quantization_benchmark.ipynb`; support `modules/week-08-model-optimization/demos/week08_support.py`; checkpoint `modules/week-08-model-optimization/demos/artifacts/tinycnn_mnist_fp32.pt`; benchmark chart `modules/week-08-model-optimization/demos/artifacts/benchmark_chart.png`; results `modules/week-08-model-optimization/demos/artifacts/benchmark_results.json`; diagrams `shared/diagrams/optimization-workflow.svg` and `shared/diagrams/deployment-pipeline.svg` |
| **Presenter** | Lead instructor, on camera (picture-in-picture) with 1080p slide and notebook screen-capture |
| **Format** | Recorded lab: presenter camera + slide narration + live Jupyter notebook demos + pause-and-attempt student activities; 10-minute break at 0:50 |

**Takeaway sentence (read twice at the open and twice at the close):** “Optimization is an evidence-based trade-off: measure model size, accuracy, and latency before and after every change, and only trust numbers you measured fairly.”

**Production notes**

- Screen-capture at 1080p (1920 × 1080, 30 fps); slide full-frame, notebook cut-ins at readable zoom (≥ 16 px code font), presenter in a corner picture-in-picture.
- Cursor highlighting on for every annotation and notebook click; hover the cell before running it and point at the exact output line being discussed.
- Caption-friendly delivery: short sentences, steady pace, numbers read in groups (“four hundred twenty-five thousand, five hundred three”), and explicit units (“bytes”, “decimal megabytes”, “mebibytes”, “percentage points”, “milliseconds”). Pause at full stops; do not talk over cell execution or timed pauses.
- Define each acronym on first spoken use: ONNX, ORT, INT8, FP32, PTQ, QDQ, QAT, NPU, TOPS, GPU, MLIR, CV18xx, JSON. Spell key terms on screen first: `onnx.checker`, QuantizeLinear, DequantizeLinear, CalibrationDataReader, per-channel.
- Do not read slide text verbatim. Explain the “why” and the exact notebook action; let the printed output carry the canonical numbers.
- Read the Week 8 takeaway twice at the open and twice at the close, slowly.
- Canonical numbers only, exactly as in `benchmark_results.json` and the instructor guide: 105,866 parameters; 425,503 / 113,843 / 116,881 B; 3.74× and 3.64× smaller; 98.49% / 98.48% / 98.44%; medians 0.0394 / 0.0592 / 0.0236 ms; p95 0.0429 / 0.0631 / 0.0248 ms; 2,039 B overhead; max abs diff 1.371 × 10⁻⁶; calibration 300 training images, seed 42. Say that latency is machine-dependent and never generalize desktop timings to the NPU. Avoid unscripted claims.
- `[PAUSE]` cues are real silent holds; keep the question slide or timer card up and do not fill the silence. Timestamps are targets for a live-recorded session: the scripted spoken narration (about 3,050 words) covers the core explanations, while live notebook actions, cell execution and output reading, timed pauses, student activities, checkpoints, and the break occupy the rest of each segment; do not pad the narration to fill time.

---

## Run of show

| Timestamp range | Slide number(s) | Segment title | Mode |
|---|---|---|---|
| 0:00–0:08 | 1–4 | Recap, lab workflow, TinyCNN, and setup | presenter camera + slide narration + student activity |
| 0:08–0:30 | 5–8 | Export PyTorch → ONNX and validate (Demo 1) | slide narration + live demo + student activity |
| 0:30–0:50 | 9–11 | Quantize with ONNX Runtime: dynamic and static PTQ (Demo 2) | slide narration + live demo + student activity |
| 0:50–1:00 | — | Break | break |
| 1:00–1:25 | 12–16 | Benchmark protocol, results, and interpretation (Demo 2) | slide narration + live demo + student activity |
| 1:25–1:40 | 17–21 | Checkpoints, troubleshooting, exercises, and assignment | student activity + slide narration |
| 1:40–1:45 | 22–23 | Week 9 bridge, summary, and exit ticket | slide narration + presenter camera |

**Timing notes.** Timestamps match the deck’s speaker notes and the session plan: recap 0:00–0:08; export and Demo 1 0:08–0:30; quantization and Demo 2 0:30–0:50; break 0:50–1:00; benchmark and interpretation 1:00–1:25; checkpoints, troubleshooting, exercises, and assignment 1:25–1:40; Week 9 bridge, summary, and exit ticket 1:40–1:45. The checkpoints use the notes’ two minutes per question. The spoken `[SAY]` lines total about 3,050 words — roughly 22 minutes of continuous speech at 140 wpm — by design: the rest of each segment is for live notebook actions (`[DO]`), cell execution and output reading, timed pauses, student work, and the break, not continuous narration.

---

## Detailed script

**[0:00–0:01:00] Slide 1 — Export, quantize, benchmark**

[ON SCREEN] Title slide: “Export, quantize, benchmark”, “105 minutes · Laptop or Colab · Demo 1 + Demo 2”, takeaway box.

[SAY] Welcome to the Week 8 lab. Last session we estimated sizes, FLOPs, latency, and quantization error on paper. Today those estimates become measurements on TinyCNN. Here is the takeaway again, twice. “Optimization is an evidence-based trade-off: measure model size, accuracy, and latency before and after every change, and only trust numbers you measured fairly.” “Optimization is an evidence-based trade-off: measure model size, accuracy, and latency before and after every change, and only trust numbers you measured fairly.” Both demo notebooks ship with artifacts, so you can run them top to bottom without training. Keep your laptop open; we will pause at each cell so you can predict the output before it appears.

[DO] Read the takeaway twice; cut to presenter camera for the welcome.

[TRANSITION] Let’s turn the workflow on the next slide into a plan for the lab.

**[0:01:00–0:03:30] Slide 2 — Today's lab: turn estimates into evidence**

[ON SCREEN] Five-stage workflow diagram (`optimization-workflow.svg`): FP32 baseline → export & validate → INT8 quantization → benchmark → readiness package; success criteria; reference target.

[SAY] Follow the workflow from left to right. Stage 1 is the FP32, 32-bit floating point, baseline: TinyCNN, 105,866 parameters, PyTorch accuracy 98.49% on the full test set, and an FP32 file of 425,503 bytes. Stage 2 exports to ONNX — the Open Neural Network Exchange format — and validates: `onnx.checker`, then an output comparison whose reference maximum absolute difference is 1.371 times ten to the minus six. Stage 3 quantizes to INT8, 8-bit integer: dynamic INT8 gives 113,843 bytes; static post-training quantization, PTQ, gives 116,881 bytes. Stage 4 benchmarks accuracy on all 10,000 test images and latency with warm-up, 1,000 runs, median, and 95th-percentile latency; the reference static target is 98.44% at 0.0236 milliseconds median. Stage 5 packages `model.onnx`, the calibration set, a metrics file, and a short report for Week 9. Your lab succeeds when `onnx.checker` passes; outputs match to about 1e-6; both INT8 models run; accuracy stays within 0.1 percentage points of FP32; median and p95 are reported; and the metrics file and chart are saved.

[PAUSE 30 s] Students read the success criteria and write down the one they are most likely to skip.

[REVEAL] The most-skipped criterion is usually a fair latency protocol or the saved metrics file; both are graded.

[DO] Trace the five stages on the diagram; circle “change one factor at a time”.

[TRANSITION] Before we export it, meet the model we are measuring.

**[0:03:30–0:06:00] Slide 3 — Demo model: TinyCNN (105,866 parameters)**

[ON SCREEN] TinyCNN block table (parameter column covered until after the pause): Stem Conv 1→16 (160 params), Block 2 Conv 16→32 (4,640), Flatten (0), Classifier Linear 1568→64 (100,416), Output Linear 64→10 (650), total 105,866; input (1, 1, 28, 28) grayscale MNIST, 10 classes; FP32 423,464 B, FP16 211,732 B, INT8 105,866 B.

[SAY] TinyCNN, a small convolutional neural network, or CNN, takes one 28×28 grayscale image and outputs ten logits. Count the parameters with me before the table gives them away. The first convolution is 1 input channel to 16 output channels, 3×3, plus 16 biases: 1 times 16 times 3 times 3, plus 16, is 160. The second is 16 to 32, 3×3, plus 32 biases: 16 times 32 times 9, plus 32, is 4,640. Flatten stores nothing. The classifier is 1,568 inputs to 64 outputs, plus 64 biases: 1,568 times 64, plus 64, is 100,416. The output layer is 64 to 10, plus 10: 650. Total: 105,866. In FP32 that is 105,866 times 4 — 423,464 bytes, or 0.423 decimal megabytes. FP16 is 211,732 bytes; INT8 is 105,866 bytes. ReLU — a rectified linear unit — is max of zero and x; MaxPool halves the spatial size.

[PAUSE 45 s] Students compute the first and second convolution parameter counts on paper before the table is revealed.

[REVEAL] 160 and 4,640; total 105,866. Point out that biases are included.

[DO] Reveal the table; annotate the four layer counts; underline 105,866.

[TRANSITION] Now check that your environment can run the two notebooks.

**[0:06:00–0:08:00] Slide 4 — Setup, files, and runtime**

[ON SCREEN] Files table (Demo 1, Demo 2, `week08_support.py`, `artifacts/`); install command; verified stack Python 3.12, PyTorch 2.13.0, ONNX 1.17.0, ONNX Runtime 1.20.1, NumPy 1.26.4; runtimes ~10 s, ~10–30 s (reference 7–9 s), retraining ~1 min 20 s.

[SAY] Two notebooks and one shared support module. Demo 1 exports, validates, and inspects the graph. Demo 2 quantizes, evaluates, benchmarks, and saves the metrics file and chart. Install `requirements.txt` into the same Python environment as your Jupyter kernel; if you see `ModuleNotFoundError: onnxruntime` inside the notebook, the kernel is in a different environment. Demo 1 takes about ten seconds with the shipped checkpoint; Demo 2 takes ten to thirty seconds, about seven to nine in the reference run. Training only happens if the checkpoint is missing, and that is about one minute twenty on the CPU — the central processing unit — slower on low-core laptops. MNIST resolves from your `W08_MNIST_ROOT`, then a sibling Week 5 data folder, then downloads about 12 MB. No graphics processing unit, GPU, is required.

[PAUSE 30 s] Students verify that `onnx` and `onnxruntime` import in their notebook kernel.

[DO] Show the two notebook files in the Jupyter file browser; open Demo 1.

[TRANSITION] Why do we export to ONNX at all?

**[0:08:00–0:11:00] Slide 5 — Why ONNX? One graph, many runtimes**

[ON SCREEN] ONNX definition; nodes = operators, edges = tensors, initializers = weights; fixed input shape; translation, not retraining; NPU operator support note.

[SAY] ONNX, the Open Neural Network Exchange format, is an open graph format for moving a model between frameworks and tools. ONNX Runtime, or ORT, executes it; Week 9’s TPU-MLIR, the compiler for the neural processing unit, or NPU, consumes it. A graph is a directed acyclic network: nodes are operators such as Conv, Relu, MaxPool, Flatten, and Gemm — general matrix multiply; edges are tensors; initializers hold the weights. Export copies the trained weights and records the operations for a fixed input shape. It is a translation, not retraining, so accuracy should not change and outputs should match within floating-point tolerance. Keep the graph simple: support on an NPU is narrower than ORT’s, and an unsupported operator may fall back to the CPU or fail to compile in Weeks 9 and 10. That is why a graph with only familiar operators is an advantage.

[PAUSE 30 s] Ask students to explain, to a neighbour, why a simple ONNX graph helps an NPU compiler.

[REVEAL] Narrower operator support and fewer fallbacks; check with the Week 9 toolchain.

[DO] Point to a node, an edge, and an initializer in the graph description; circle “translation, not retraining”.

[TRANSITION] Here is the checklist that prevents silent export bugs.

**[0:11:00–0:14:30] Slide 6 — Export checklist: prevent silent bugs**

[ON SCREEN] Seven-row settings table: `model.eval()`, `torch.no_grad()`, `opset_version=17`, `dynamo=False`, input/output names, fixed shape (1, 1, 28, 28) float32 batch 1, `export_params=True` and `do_constant_folding=True`.

[SAY] Each row prevents a specific bug. `model.eval()` matters most: in training mode dropout stays active and BatchNorm — batch normalization — uses batch statistics, so outputs differ from training-mode PyTorch in ways that look like broken export. `torch.no_grad()` keeps the reference pass lightweight. We pin `opset_version=17`, the operator set version this course verifies with ONNX 1.17.0. `dynamo=False` selects the TorchScript-based exporter used here; on PyTorch 2.13 it prints a deprecation warning, and the notebook silences that one message deliberately. Name the tensors `input` and `logits` so later ORT sessions, quantization, and Week 9 all find stable names. Fix the input at `(1, 1, 28, 28)`, float32, batch 1 — the export and benchmark convention. `export_params=True` embeds the trained weights; `do_constant_folding=True` folds constant expressions. The biggest silent bug is leaving the model in train mode.

[PAUSE 45 s] Students predict what changes if the model is exported in training mode.

[REVEAL] Dropout stays active and BatchNorm uses batch statistics, so outputs differ; `.eval()` turns both off and uses running statistics.

[DO] Point down the “why” column; annotate “eval() = dropout off + running stats”; circle `dynamo=False`.

[TRANSITION] Let’s run that export for real in Demo 1.

**[0:14:30–0:18:30] Slide 7 — Export in code**

[ON SCREEN] Code block calling `torch.onnx.export`; bullet: fixed `(1, 1, 28, 28)` dummy, names `input`/`logits`; reference output `artifacts/tinycnn_fp32.onnx`, 425,503 bytes.

[SAY] Switch to Demo 1. `load_or_train_model()` loads the shipped checkpoint or retrains if it is missing. `model.eval()` switches off dropout and uses running statistics. `torch.randn(1, 1, 28, 28)` fixes the shape and batch for the trace. Inside `torch.no_grad()`, `torch.onnx.export` writes the graph with `export_params=True`, opset 17, constant folding on, `input_names=["input"]`, `output_names=["logits"]`, and `dynamo=False`. The two tensor names are not decoration: every later ORT session and quantization call uses them.

[DO] Cut to Demo 1. Run the import cell; hover the export cell in Section 3; read the call aloud without reading every line.

[PAUSE 30 s] Before the cell is run, students predict whether the file will be exactly 423,464 bytes (the raw weights) or larger.

[REVEAL] Run the cell. Expected output: “Exported: …/tinycnn_fp32.onnx” and “Size : 425,503 bytes” — 2,039 bytes larger than the raw FP32 weights.

[TRANSITION] A file on disk is not proof of correctness. Check structure first, then numbers.

**[0:18:30–0:30:00] Slide 8 — Validate: structure, then numbers**

[ON SCREEN] `onnx.checker` PASS (structure, opset, types, shapes, not accuracy); 10 nodes, 5 operator types table (Conv ×2, Relu ×3, MaxPool ×2, Flatten ×1, Gemm ×2); max absolute logit difference 1.371 × 10⁻⁶; file 425,503 B vs 423,464 B = +2,039 B (+0.48%).

[SAY] Two different checks. First, structure: `onnx.checker.check_model` validates the graph against the ONNX specification — operators, opset, tensor types, and shapes. It does not prove numerical correctness or accuracy. Second, numbers: feed the same input to PyTorch and to ONNX Runtime and compare raw logits. The reference maximum absolute difference is 1.371 times ten to the minus six on one test image at batch 1. That is expected: both runtimes compute the same float32 arithmetic, but convolution and matrix-multiply kernels sum terms in a different order. A difference around 1e-6 is fine; a difference of 0.1, or a changed prediction, means a real bug — training mode, different preprocessing, wrong input name or dtype, or wrong weights. The graph has 10 nodes and five operator types: two Convs, three Relus, two MaxPools, one Flatten, two Gemms. The file is 425,503 bytes against 423,464 bytes of raw FP32 weights: 2,039 bytes of graph metadata, 0.48 percent.

[DO] Cut to Demo 1, Section 4. Run the cell. Point at the output: `onnx.checker.check_model: PASS`; `Opset imports: [('ai.onnx', 17)]`; `Graph has 10 nodes, 5 operator types:` Conv ×2, Flatten ×1, Gemm ×2, MaxPool ×2, Relu ×3; input `'input'` shape `[1, 1, 28, 28]` dtype FLOAT; output `'logits'` shape `[1, 10]` dtype FLOAT.

[PAUSE 45 s] After the graph prints, students predict which operator type appears most often.

[REVEAL] Relu ×3; Conv, MaxPool, and Gemm ×2; Flatten ×1.

[DO] Hover Section 5 (ORT compare) and run it. Expected output: ORT input `input [1, 1, 28, 28] tensor(float)`; ORT output `logits [1, 10] tensor(float)`; Test sample label 7; PyTorch and ORT both predict 7; `Max abs difference: 1.371e-06`; `PASS: ONNX FP32 matches PyTorch FP32 within 1e-4.`

[PAUSE 60 s] “The difference is 1.371 × 10⁻⁶, not zero. Is the export broken?” Students write yes or no and one reason.

[REVEAL] No — floating-point summation order differs between kernels; a large difference or changed argmax would indicate a bug.

[DO] Hover Section 6 (file vs weights) and run it. Expected output: measured ONNX FP32 file 425,503 bytes = 0.4255 MB = 0.4058 MiB; theoretical FP32 weights 423,464 bytes = 0.4235 MB; graph + metadata difference +2,039 bytes (+0.48% of weights); raw INT8 weights would be 105,866 bytes = 0.106 MB (4.00x smaller).

[PAUSE 45 s] Students write one sentence explaining the 2,039-byte gap to a neighbour. Presenter listens for “metadata, names, shapes, protobuf framing”.

[TRANSITION] The FP32 model is validated. Now quantize it — first dynamically.

**[0:30:00–0:36:00] Slide 9 — Dynamic quantization: INT8 weights, runtime activations**

[ON SCREEN] `quantize_dynamic` code with `weight_type=QuantType.QUInt8`; no calibration data; result 113,843 B, 3.74× smaller, 98.48%, 0.0592 ms median (p95 0.0631 ms); operators `DynamicQuantizeLinear`, `ConvInteger`, `MatMulInteger` plus float glue.

[SAY] Dynamic quantization converts supported weights to 8-bit ahead of time and leaves activations in float32 until inference, when it computes activation scales and quantizes on the fly. That means no calibration data and one call: `quantize_dynamic` with `weight_type=QuantType.QUInt8` — unsigned 8-bit weights. The reference file is 113,843 bytes, 3.74 times smaller than FP32, and it scores 98.48% on the 10,000 test images. Its median latency is 0.0592 milliseconds with a p95 of 0.0631. The graph shows why it is not the NPU path: `DynamicQuantizeLinear`, `ConvInteger`, and `MatMulInteger`, plus float glue such as Add, Cast, Mul, and Reshape. Fixed-point NPUs expect static scales, not a runtime range computation.

[DO] Switch to Demo 2, Section 1 cell (loads `tinycnn_fp32.onnx`, 425,503 bytes; MNIST 60,000 train / 10,000 test); run it. Hover the Section 2 dynamic cell.

[PAUSE 30 s] Before running, students predict the file size class: near 100 KB or near 400 KB?

[REVEAL] Run the cell. Expected output: the informational `WARNING:root:Please consider to run pre-processing before quantization` lines; `Dynamic INT8 model: tinycnn_dynamic_int8.onnx`; `file size: 113,843 bytes`; `operators (10 types): ['Add', 'Cast', 'ConvInteger', 'DynamicQuantizeLinear', 'Flatten', 'MatMulInteger', 'MaxPool', 'Mul', 'Relu', 'Reshape']`. 113,843 bytes is 3.74× smaller than FP32.

[TRANSITION] Dynamic needs no calibration. Static does, and the reader contract is the usual stumbling block.

**[0:36:00–0:44:00] Slide 10 — Static PTQ: calibrate with a data reader**

[ON SCREEN] Code: 300 training images with seed 42 via `random.Random(SEED).sample(range(len(train_ds)), CALIBRATION_COUNT)`; `MnistCalibrationDataReader("input", calib)`; `quantize_static` with QDQ, QUInt8 activations, QInt8 per-channel weights.

[SAY] Static post-training quantization fixes activation ranges before deployment, so it needs a calibration set. The demo draws 300 preprocessed training images with `random.Random(42)` — deterministic, and the training split only, because the test set stays held out. Each tensor is `(1, 1, 28, 28)` float32. A `CalibrationDataReader` requires one method: `get_next()` returns `{input_name: array}` with one sample, then `None` when the set is exhausted. Our `MnistCalibrationDataReader` implements that contract and adds `rewind()` as a convenience reset — the base class does not require `rewind()`. In the demo we pass the FP32 session so the reader discovers the input name `input`; the helper also accepts the name directly, as the slide shows. Then `quantize_static` runs with `QuantFormat.QDQ` — QuantizeLinear to DequantizeLinear nodes — `activation_type=QuantType.QUInt8`, `weight_type=QuantType.QInt8` for signed 8-bit weights, and `per_channel=True`, one scale per weight channel. The preprocessing warnings are informational: the inputs are already normalized float32 tensors.

[DO] Run Section 3’s calibration cell. Expected output: `Calibration images: 300`; `Seed: 42 | first 10 indices: [41905, 7296, 1639, 48598, 18024, 16049, 14628, 9144, 48265, 6717]`; `Each tensor: shape=(1, 1, 28, 28) dtype=float32`; class counts `{0: 37, 1: 26, 2: 26, 3: 36, 4: 18, 5: 29, 6: 25, 7: 45, 8: 23, 9: 35}`.

[PAUSE 60 s] Students write the three calibration rules they would check first.

[REVEAL] Training split only; preprocessing matches deployment; shape `(1, 1, 28, 28)` and representative sampling.

[DO] Run the static quantization cell. Expected output: `CalibrationDataReader input name: 'input', samples: 300`; `Static INT8 (QDQ) model: tinycnn_static_int8.onnx`; `file size: 116,881 bytes`; `operators (6 types): ['Conv', 'DequantizeLinear', 'Flatten', 'Gemm', 'MaxPool', 'QuantizeLinear']`.

[TRANSITION] What do those QDQ nodes actually encode?

**[0:44:00–0:50:00] Slide 11 — Static PTQ: QDQ graph and results**

[ON SCREEN] QDQ formulas: QuantizeLinear `q = clamp(round(x / s) + z)`, DequantizeLinear `x_hat = s × (q − z)`; scales and zero points stored as initializers; ORT fuses QDQ at session load; QUInt8 activations, QInt8 per-channel weights; reader contract; 116,881 B, 3.64×, 98.44%, 0.0236 ms median (p95 0.0248 ms); static 3,038 B (~2.7%) larger than dynamic.

[SAY] `QuantFormat.QDQ` writes QuantizeLinear and DequantizeLinear nodes around operators. QuantizeLinear applies the affine map we derived in Session 1: divide by scale, round, add the zero point, clamp. DequantizeLinear reverses it: subtract the zero point, multiply by scale. Scales and zero points are stored as initializers, so the graph exposes its quantization parameters to any tool that reads it. At session load, ORT recognizes QDQ patterns and fuses them into integer kernels. `activation_type=QuantType.QUInt8` makes activations unsigned 8-bit, asymmetric — the zero point may be nonzero — with one scale per activation tensor; `weight_type=QuantType.QInt8` makes weights signed 8-bit, and `per_channel=True` gives each weight channel its own scale. The reference static file is 116,881 bytes, 3.64 times smaller than FP32, and scores 98.44%. It is 3,038 bytes, about 2.7 percent, larger than the dynamic file because QDQ adds scales, zero points, and nodes — but it carries the fixed activation scales an NPU needs.

[PAUSE 45 s] “The static file is larger than the dynamic file. Why is it still the NPU path?”

[REVEAL] Dynamic quantizes activations at runtime; static fixes them in the graph as calibration-derived scales, matching the NPU’s fixed-point execution model.

[DO] Point to the 6-operator list; annotate the two QDQ formulas, spelling QuantizeLinear and DequantizeLinear; compare 113,843 and 116,881; underline 3,038 B.

[TRANSITION] With both INT8 models built, we can benchmark. First, the protocol.

---

[BREAK — 10 minutes]

[ON SCREEN — during the break] “Break — we return at 1:00” card with a 10:00 countdown and two prompts: “1. What three settings must stay identical across models? 2. Why does the test set never appear in calibration?” Week 8 takeaway at the bottom; low music.

[DO] Stop lecture capture and keep the break card running; resume recording at 1:00.

[RE-ENTRY] “Welcome back. We have both INT8 files on disk; now we measure accuracy, size, and latency under one protocol.”

[TRANSITION] Continue at Slide 12 at 1:00.

---

**[1:00:00–1:05:00] Slide 12 — Benchmark protocol: same conditions or no comparison**

[ON SCREEN] Protocol bullets: full 10,000-image test set, batch 1; fixed input `test_ds[0]`; 100 warm-up, 1,000 timed runs; median/p95; `time.perf_counter()`; ORT 1.20.1 CPUExecutionProvider, default threads 0, sequential, ORT_ENABLE_ALL; reference machine; quiet machine and record environment.

[SAY] Before comparing, lock the conditions. Accuracy uses the full 10,000-image MNIST test set — the handwritten-digit dataset — batch 1, never the calibration data. Latency uses one fixed test image, `test_ds[0]`, batch 1: 100 warm-up runs are discarded, then 1,000 timed runs with `time.perf_counter()`. Report the median and the p95; exclude warm-up and session creation. All three models use identical session options: ONNX Runtime 1.20.1, `CPUExecutionProvider`, default intra- and inter-op thread counts of 0, sequential execution, and `ORT_ENABLE_ALL`. Same machine, same library versions: the reference is an Intel Core Ultra 7 255HX desktop CPU, Python 3.12, PyTorch 2.13.0, NumPy 1.26.4. Run on a quiet machine, repeat, and record the environment. Latency will differ on your laptop; accuracy and file sizes reproduce from the shipped checkpoint.

[PAUSE 45 s] A classmate times FP32 with 10 runs and no warm-up on an idle laptop, then static INT8 with 50 runs on a busy laptop and a different runtime. Students list what is wrong.

[REVEAL] Different machines, run counts, warm-up, load, and runtime; redo with one machine and runtime, 100 warm-up + 1,000 runs, median and p95.

[DO] Walk the bullets; annotate “same machine, runtime, threads, batch, dtype”; circle `test_ds[0]`.

[TRANSITION] Now run the three models and fill the table.

**[1:05:00–1:10:30] Slide 13 — Reference results (full 10,000-image test set)**

[ON SCREEN] Results table (covered until after the pause): ONNX FP32 425,503 B / 1.00× / 98.49% / 0.0394 / 0.0429 ms; dynamic INT8 113,843 B / 3.74× / 98.48% / 0.0592 / 0.0631 ms; static INT8 (QDQ) 116,881 B / 3.64× / 98.44% / 0.0236 / 0.0248 ms; note PyTorch FP32 98.49% (9,849/10,000).

[SAY] Fill the table in your notes before we run it: for each model, file bytes, size ratio, accuracy, median, and p95. The reference values are: ONNX FP32, 425,503 bytes, 98.49%, 0.0394 milliseconds median, 0.0429 p95. Dynamic INT8, 113,843 bytes, 3.74 times smaller, 98.48%, 0.0592 median, 0.0631 p95. Static INT8 QDQ, 116,881 bytes, 3.64 times smaller, 98.44%, 0.0236 median, 0.0248 p95. PyTorch FP32 accuracy on the same test set is also 98.49%, 9,849 out of 10,000. These are the canonical numbers recorded in `benchmark_results.json`; your latency will differ.

[PAUSE 60 s] The table is covered; students write their predicted rows in their notes from the protocol and the previous slides.

[REVEAL] Uncover the full table: ONNX FP32 425,503 B / 1.00× / 98.49% / 0.0394 ms / 0.0429 ms; dynamic INT8 113,843 B / 3.74× / 98.48% / 0.0592 / 0.0631; static INT8 (QDQ) 116,881 B / 3.64× / 98.44% / 0.0236 / 0.0248. Point to the 3.74×, 3.64×, accuracies, and medians.

[DO] Cut to Demo 2, Section 4 (evaluate all three). Run it. Expected output: ONNX FP32 98.49% (9,849/10,000); ONNX dynamic INT8 98.48% (9,848/10,000); ONNX static INT8 (QDQ) 98.44% (9,844/10,000); accuracy change vs ONNX FP32: dynamic −0.01 percentage points, static −0.05 percentage points.

[DO] Run Section 5 (latency benchmark). Expected output: fixed input `test_ds[0]`, shape `(1, 1, 28, 28)`, label 7; session options intra_op_num_threads=0, inter_op_num_threads=0, ORT_SEQUENTIAL, ORT_ENABLE_ALL; ONNX FP32 median=0.0394 ms, p95=0.0429 ms, mean=0.0579 ms; dynamic median=0.0592 ms, p95=0.0631 ms, mean=0.0655 ms; static median=0.0236 ms, p95=0.0248 ms, mean=0.0234 ms.

[DO] Run Section 6 (comparison table). Expected table: ONNX FP32 425,503 / 1.00x / 98.49% / 0.0394 / 0.0429; ONNX dynamic INT8 113,843 / 3.74x / 98.48% / 0.0592 / 0.0631; ONNX static INT8 (QDQ) 116,881 / 3.64x / 98.44% / 0.0236 / 0.0248. Below it: dynamic 3.74x smaller, accuracy −0.01 pp, median latency 1.50x FP32; static 3.64x smaller, accuracy −0.05 pp, median latency 0.60x FP32.

[TRANSITION] The chart shows the same three stories in one frame.

**[1:10:30–1:14:00] Slide 14 — The same results, visually**

[ON SCREEN] Three-panel benchmark chart (`demos/artifacts/benchmark_chart.png`): file size in decimal MB, accuracy on 10,000 test images with y-axis starting at 98.0%, latency with bars = median and diamonds = p95; note on the zoomed axis.

[SAY] Three panels, one colour per model. The left panel is file size in decimal megabytes: 0.426 MB, 0.114 MB, and 0.117 MB — 425,503, 113,843, and 116,881 bytes. The middle panel is accuracy, and look at the axis: it starts at 98.0%, not zero. That zoom makes a 0.05-percentage-point difference look like a cliff, so say it explicitly and read the printed values, not the bar heights. The right panel is latency in milliseconds, lower is better: bars are the median, diamonds are the p95. FP32 sits at 0.039 with p95 0.043; dynamic at 0.059 with p95 0.063; static at 0.024 with p95 0.025. The p95 diamonds sit just above the medians, so the timings are stable. Demo 2 generated this chart in its chart section and saved it as `benchmark_chart.png`.

[PAUSE 30 s] Students read the chart and say which model wins on size, which on accuracy, and which on latency.

[REVEAL] Dynamic is smallest, FP32 is most accurate, static INT8 is fastest on this CPU; the differences in accuracy are tiny.

[DO] Open the chart image or the notebook output; point to each panel; circle “y-axis starts at 98.0% (zoomed)”.

[TRANSITION] Let’s convert accuracy into images, because that makes the trade-off concrete.

**[1:14:00–1:17:30] Slide 15 — Accuracy: five images in ten thousand**

[ON SCREEN] Table: FP32 98.49% / 9,849; dynamic 98.48% / 9,848 / −1 image (−0.01 pp); static 98.44% / 9,844 / −5 images (−0.05 pp); one image = 0.01 pp.

[SAY] On 10,000 test images, one image is 0.01 percentage points. FP32 gets 98.49% — 9,849 correct. Dynamic INT8 at 98.48% is 9,848: one fewer image, minus 0.01 percentage points. Static INT8 at 98.44% is 9,844: five fewer images, minus 0.05 percentage points. Five images show the effect on this task is tiny — not that quantization helps or hurts in general. Compare the delta with your product tolerance rather than assuming it is acceptable. And always evaluate on the held-out test set, never on calibration data.

[PAUSE 45 s] Students compute how many correct images 98.44% represents and how many images one percentage point would be.

[REVEAL] 9,844 correct; one percentage point is 100 images.

[DO] Annotate the table; underline “one image = 0.01 pp”.

[TRANSITION] Size and accuracy behave as expected. Latency has a surprise.

**[1:17:30–1:25:00] Slide 16 — Latency: the surprise is the lesson**

[ON SCREEN] Medians: FP32 0.0394, dynamic 0.0592 (slower), static 0.0236 ms (faster); why dynamic is slower; why static is faster; desktop ≠ NPU; Week 9 compiles FP32 with TPU-MLIR, Week 10 measures on the board.

[SAY] On this desktop CPU, FP32 has a 0.0394-millisecond median, dynamic INT8 is slower at 0.0592, and static INT8 is faster at 0.0236. At batch 1 those correspond to roughly 25,381, 16,892, and 42,373 frames per second — ignoring capture, preprocessing, and post-processing. Why is dynamic slower? It computes activation ranges, scales, and zero points inside every inference, then quantizes and dequantizes. For a 105,866-parameter model that fits in cache, that per-call overhead outweighs the memory savings, and the CPU gains little from smaller weights at this size. Why is static faster? Scales are fixed in the graph; ORT fuses QDQ into integer kernels with no per-call range computation. Does that make INT8 pointless? No. The SG2002 NPU is built from INT8 multiply–accumulate units rated at one TOPS, one trillion operations per second; FP32 is not its native mode, and it executes fixed-point graphs with calibration-derived scales — exactly the static PTQ execution model. Neither desktop result predicts NPU speed. Week 9 compiles with TPU-MLIR; Week 10 measures on the board.

[PAUSE 90 s] Pairs discuss: “Dynamic is slower than FP32 on this CPU; why is the NPU still the target?”

[REVEAL] INT8 is the NPU’s native datapath and it requires fixed calibrated scales; CPU timings depend on kernels and model size.

[DO] Point to the three medians; annotate the frames-per-second values; circle “desktop ≠ NPU”; underline “Week 9 compiles, Week 10 measures”.

[TRANSITION] Let’s put the interpretation to work in two checkpoints.

**[1:25:00–1:29:00] Slide 17 — Checkpoints — interpret the evidence**

[ON SCREEN] Question 1: which model would you ship to the SG2002 NPU, and why? Use size, accuracy, latency. Question 2: a student calibrates with 100 test images, different normalization, reader yields `(1, 28, 28)`; after adding an axis it runs, but static accuracy collapses. Name at least three mistakes and give the corrected procedure.

[SAY] Two questions, two minutes each with a partner. Question 1: which model would you ship to the SG2002 NPU — FP32, dynamic INT8, or static INT8 — and why? Cite size, accuracy, and latency, and the execution model. Question 2: a student calibrates with 100 test images, uses a different normalization than training, and their reader yields `(1, 28, 28)`. After adding an axis it runs, but static accuracy collapses. Name at least three mistakes and give the corrected procedure. Separate the reader-shape mistake from data-selection and preprocessing mistakes — there are at least four.

[PAUSE 4:00] 2:00 on Question 1; at 2:00 cue “move to Question 2” for the remaining 2:00. Timer card shows both phases. Presenter silent.

[DO] Reveal nothing on this slide; advance after the timer.

[TRANSITION] Let’s compare answers.

**[1:29:00–1:33:00] Slide 18 — Checkpoints — answers**

[ON SCREEN] Answer 1: ship static INT8 — 116,881 B (3.64× smaller), 98.44% (−0.05 pp, five test images), fastest median 0.0236 ms; QDQ graph carries fixed activation scales, the NPU execution model; dynamic smaller (113,843 B) and 98.48% but runtime activations, a CPU baseline; QAT only if static accuracy falls below requirement; NPU latency unknown until Week 10. Answer 2: mistakes and corrected procedure.

[SAY] Question 1: ship static INT8. It is 116,881 bytes, 3.64 times smaller, 98.44% — minus 0.05 percentage points, five test images — and the fastest median at 0.0236 milliseconds. More importantly, its QDQ graph carries fixed activation scales, which is the INT8 NPU execution model. Dynamic is smaller at 113,843 bytes and scores 98.48%, but it quantizes activations at runtime, making it a CPU baseline. Quantization-aware training, QAT, only if static accuracy falls below the requirement. NPU latency is unknown until Week 10. Question 2: four mistakes. Test-set calibration contaminates the held-out estimate — use the training split. Preprocessing mismatch shifts activation ranges. The reader yields rank-3 `(1, 28, 28)` instead of `(1, 1, 28, 28)`. And 100 undocumented images may be unrepresentative and irreproducible. The fix: confirm the pipeline with the FP32 ONNX model; sample 300 training images with seed 42; preprocess as in training; yield `(1, 1, 28, 28)` per call, and use `rewind()` if you reuse the reader; calibrate; then evaluate on the full held-out test set.

[REVEAL] Worked answers appear; point to each metric.

[DO] Annotate “static → fixed scales”; check off the four mistakes; underline “300 training images, seed 42”.

[TRANSITION] Most lab failures fall into a short troubleshooting table.

**[1:33:00–1:35:30] Slide 19 — Troubleshooting: common lab failures**

[ON SCREEN] Troubleshooting table: rank 3 vs 4 error; ORT mismatch; export `aten::` error; accuracy collapse after static quantization; dynamic slower than FP32; `ModuleNotFoundError: onnxruntime`.

[SAY] Use this as a clinic. `Invalid rank for input: input Got: 3 Expected: 4` means the calibration reader yielded `(C, H, W)`; add a batch axis so the shape is `(1, C, H, W)`. If ORT output does not match PyTorch, suspect training mode, different preprocessing, or the wrong input name or dtype; call `.eval()`, compare raw tensors, and inspect `sess.get_inputs()`. An export error mentioning `aten::` — a PyTorch internal operator name — means an unsupported op or data-dependent control flow; simplify or restructure, confirm the opset, or consider the dynamo exporter. Accuracy collapsing after static quantization points to calibration data or preprocessing; recalibrate on representative training images and inspect the ranges. Dynamic INT8 slower than FP32 is expected on a tiny CPU model; benchmark static PTQ and the target device. `ModuleNotFoundError: onnxruntime` means the notebook kernel is not the environment where requirements were installed.

[PAUSE 30 s] Students identify which row matches the error they saw, if any.

[DO] Point down the symptom column; circle “add a batch axis”; underline “expected — benchmark static PTQ”.

[TRANSITION] The two remaining exercises reinforce today’s arithmetic and tools.

**[1:35:30–1:37:30] Slide 20 — Exercises: practice the arithmetic and the tools**

[ON SCREEN] Exercise table: 1 Model budget (~20 min); 2 Affine quantization from scratch (~25 min); 3 Pruning and sparsity (~25 min); note to start Exercises 2 and 3 in the clinic.

[SAY] Exercise 1, about twenty minutes, is the Session 1 homework: weight memory in FP32, FP16, and INT8 and convolution FLOPs and MACs for TinyCNN and the Week 6 CNN, then decide what fits the 256 MiB board after activations and Linux. Exercise 2, about twenty-five minutes, implements `quantize_affine` and `dequantize_affine` in NumPy, including the round-ties-away-from-zero rule, measures maximum and mean error, and tests symmetric int8 and unsigned uint8. Exercise 3, about twenty-five minutes, uses `torch.nn.utils.prune.l1_unstructured` to prune 50% of TinyCNN’s convolution weights, measures sparsity, accuracy change, and file size, and explains why the disk size does not drop. Start Exercises 2 and 3 in the clinic; finish them outside class.

[DO] Point down the table; hold on the Exercise 2 tie rule and Exercise 3 file-size explanation.

[TRANSITION] The assignment packages this week’s pipeline for grading and for Week 9.

**[1:37:30–1:40:00] Slide 21 — Assignment: Optimization Readiness Package (20 points)**

[ON SCREEN] Brief bullets: Week 6 CIFAR-10 CNN or TinyCNN; `export/` folder with `model.onnx`, 200-image calibration set from training split, metrics JSON, 400–600-word report; demo 300 vs assignment 200; rubric 4 / 4 / 3 / 5 / 4 = 20.

[SAY] The assignment is the Optimization Readiness Package, twenty points. Work from your Week 6 CIFAR-10 CNN, or TinyCNN if that checkpoint is missing. Deliver a reproducible `export/` folder containing `model.onnx`, a 200-image calibration set drawn from the training split, a metrics JSON file — JavaScript Object Notation — and a 400-to-600-word report. You need dynamic and static INT8, held-out accuracy, a latency benchmark, and ONNX validation. The demo uses 300 calibration images; the assignment asks for 200 — follow the brief. The rubric: completeness and reproducibility, 4 points; ONNX export and validation, 4; calibration set quality, 3; benchmark methodology and results, 5; analysis and NPU readiness, 4. The FP32 ONNX model and calibration images in this package are the direct input to Week 9’s TPU-MLIR compilation, so keep it reproducible.

[DO] Walk the rubric rows; annotate “200, not 300” and “calibration images as files”; hold on “analysis and NPU readiness”.

[TRANSITION] That package is exactly what the Week 9 compiler consumes. Here is the bridge.

**[1:40:00–1:42:30] Slide 22 — Bridge to Week 9: TPU-MLIR and the SG2002 NPU**

[ON SCREEN] Deployment pipeline diagram (`deployment-pipeline.svg`): PyTorch → ONNX → TPU-MLIR + calibration → `.cvimodel` → `cviruntime` on SG2002 NPU; notes on `--processor cv181x`, MLIR, symmetric INT8 calibration, ~100–1,000 images, ORT QDQ scales not reused.

[SAY] Week 9’s tool is TPU-MLIR, Sophgo’s compiler for the SG2002 and the CV18xx chip family, invoked with `--processor cv181x`. It lowers the FP32 `model.onnx` through MLIR, Multi-Level Intermediate Representation, applies its own symmetric INT8 calibration from an image folder — the docs describe roughly 100 to 1,000 images — and emits a `.cvimodel` that `cviruntime` runs on the SG2002 NPU. Its inputs are what you built today: the FP32 `model.onnx` plus calibration images saved as files. The QDQ scales in the ONNX Runtime static model are not reused — TPU-MLIR computes its own. Keep the graph simple; operators the NPU does not support may fall back to the CPU or fail. Do not assume ORT INT8 accuracy equals NPU accuracy; validate on the board in Week 10. Stage 1–2 and the calibration set come from Week 8, stage 3 is Week 9, stage 4 is Week 10, and the capstone is Week 12. (BM-series Sophgo targets emit `.bmodel`; the SG2002 uses the CV18xx `.cvimodel` path.)

[DO] Trace the diagram stage by stage; circle stage 3; annotate “FP32 ONNX + calibration image files”; underline “ORT QDQ scales not reused”.

[TRANSITION] Let’s close with the summary and your exit ticket.

**[1:42:30–1:45:00] Slide 23 — Summary and exit ticket**

[ON SCREEN] Summary bullets: 1.371 × 10⁻⁶ max absolute logit difference; 10-node, 5-operator graph; static PTQ 98.44% (9,844/10,000) with fixed scales; fair benchmark median/p95 over 1,000 runs after 100 warm-ups; dynamic slower, static faster; desktop numbers do not predict the NPU. Exit ticket: “Which model would you ship to the SG2002 NPU, and why?” Takeaway box repeated.

[SAY] You exported TinyCNN to ONNX, verified numerical equivalence at 1.371 times ten to the minus six, and inspected a simple 10-node, 5-operator graph. You applied dynamic and static INT8 quantization; static PTQ reached 98.44%, 9,844 out of 10,000, with fixed activation scales for the NPU. You benchmarked fairly: median and p95 over 1,000 runs after 100 warm-ups. Dynamic was slower on this CPU, static was faster, and neither predicts the NPU. Before you leave, submit the exit ticket in one sentence: which model would you ship to the SG2002 NPU, and why? Expected: static INT8 — 116,881 bytes, 3.64 times smaller, 98.44% with minus 0.05 percentage points, the fastest median at 0.0236 milliseconds, and fixed calibrated scales that match the NPU’s fixed-point execution. NPU latency is unknown until Week 10. Now the Week 8 takeaway, twice. “Optimization is an evidence-based trade-off: measure model size, accuracy, and latency before and after every change, and only trust numbers you measured fairly.” Again: “Optimization is an evidence-based trade-off: measure model size, accuracy, and latency before and after every change, and only trust numbers you measured fairly.”

[DO] Show the exit-ticket card; read the takeaway twice; end card: “Week 9 — TPU-MLIR and the SG2002 NPU.”

[TRANSITION] End of Session 2. Next week, TPU-MLIR turns your FP32 ONNX model and calibration images into a `.cvimodel`.
