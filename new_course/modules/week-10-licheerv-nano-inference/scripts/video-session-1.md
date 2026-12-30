# Video Script — Week 10, Session 1: Board bring-up and first NPU inference

**Course:** From Scratch to Edge AI (12 weeks)
**Module:** Week 10 — Running Inference on the LicheeRV Nano
**Session:** 1 of 2 · 105 minutes (including a 10-minute break)
**Slides:** `slides/session-1.md` (27 slides)
**Recording format:** screen capture of slides + presenter camera + optional board b-roll

## Production notes

- **Do not fake board footage.** No LicheeRV Nano was attached in the course build environment. Any board visuals must be clearly labelled as b-roll or as a mock; never narrate illustrative log values (`sample_board_log.txt`) or host-simulator timings as on-device measurements.
- The runner on screen is `demos/board/cviruntime_runner.c`; its output format is real, but the numbers in the slides are format examples unless a slide explicitly cites the Week 9 simulator or Seeed's reCamera guide.
- Keep the Week 9 references precise: INT8 cvimodel 111,984 bytes; simulator 97.75% vs FP32 97.80% on 2,000 MNIST images; first 200 images 99.5% normalized vs 94.5% raw. These are not board results.
- When a slide has a checkpoint, pause for the stated time, invite answers, then reveal the answer from the speaker notes.
- The break is at 0:45–0:55. Stop recording or leave a 10-minute break card; do not narrate through it.
- Pronunciation: LicheeRV = “lee-chee-R-V”; SG2002 = “S-G two thousand two”; cviruntime = “C-V-I runtime”; cvimodel = “C-V-I model”; cv181x = “C-V one-eight-one-x”.
- **Spoken length:** the `[SAY]` narration totals **3,381 words**. At the target rate of 130–150 spoken words per minute that is about **22–26 minutes of speech**. The remaining time is the 10-minute break, the guided lab, checkpoint pauses, and on-screen walkthroughs where the presenter demonstrates rather than narrates. Do not read every slide cue aloud or try to fill all 105 minutes with speech.

## Run of show

| Time | Slides | Segment | Notes |
|---|---|---|---|
| 0:00–0:05 | 1–3 | Welcome, roadmap, objectives | State the takeaway. |
| 0:05–0:15:30 | 4–8 | Hardware, variants, revision, Checkpoint 1 | Show board b-roll if available; label it. |
| 0:15:30–0:25:30 | 9–12 | OS image, flashing, boot, network | Emphasise image/board specifics. |
| 0:25:30–0:31 | 13–14 | Stock demo and asset transfer | Emphasise disabling rc.local; 3,136-byte input check. |
| 0:31–0:45 | 15–18 | Runtime overview, API, tensors, preprocessing | Work the mean/scale arithmetic live. |
| 0:45–0:55 | 19 | Break | 10 minutes. |
| 0:55–1:03:30 | 20–22 | Building the runner, first run, host verification | Label board-only status. |
| 1:03:30–1:11:30 | 23–24 | Latency protocol; memory, thermal, soak | Use the illustrative 12.4 ms example. |
| 1:11:30–1:26 | 25 | Guided practice | Demo/board activity; pause for lab. |
| 1:26–1:35 | 26 | Pitfalls and misconceptions | Invite lab failures. |
| 1:35–1:45 | 27 | Wrap-up, homework, preview | Restate takeaway. |

## Slide-by-slide script

**[0:00–0:01:30] Slide 1 — Board bring-up and first NPU inference**

[ON SCREEN] Title slide, Week 10 Session 1, takeaway quote.

[SAY] Welcome to Week 10. For two weeks we have been preparing a model for this board: Week 8 produced an ONNX graph and a calibration set, and Week 9 compiled that graph into an INT8 dot C-V-I model. Neither week ran a single instruction on the neural processing unit that actually sits on the LicheeRV Nano. Today we close that gap. We will bring the board up, load the compiled model with the cviruntime library, check that the board reproduces our host predictions, and measure latency, memory, and temperature honestly. The takeaway is simple: a model is not deployed until you have evidence that the board runs it correctly and predictably.

[DO] Hold up the board if available. Otherwise show a labelled still. Do not imply the build environment measured it.

[PAUSE 3 seconds]

[TRANSITION] Let us place today in the course pipeline.

---

**[0:01:30–0:03:30] Slide 2 — Where we are: the road to the board**

[ON SCREEN] Week table and Week 9 simulator numbers.

[SAY] Here is the road. Week 8 asked how to shrink and measure; it gave us the FP32 ONNX model, the calibration images, and ONNX Runtime metrics. Week 9 asked how the NPU compiler lowers the graph; it gave us tinycnn_cv181x_int8.cvimodel at 111,984 bytes. This week asks whether it runs correctly and predictably on the board. Week 11 adds a custom dataset and detector, and Week 12 is the capstone. The Week 9 reference package gives us a target: on two thousand MNIST test images the TPU simulator scored 97.75 percent for INT8 against 97.80 percent for FP32, a difference of one image. On the first two hundred images it scored 99.5 percent with normalized inputs and 94.5 percent with raw pixels. Those are simulator numbers, not board numbers — today we check the real thing.

[DO] Point to Week 10 row. Circle the phrase “simulator results”.

[TRANSITION] Before we can run anything, we need to know the hardware.

---

**[0:03:30–0:05:30] Slide 3 — Session 1 at a glance**

[ON SCREEN] Objectives LO1–LO5, LO7 and agenda.

[SAY] By the end of this session you should be able to do six things. Identify the board, its variants, and its revision limits, and bring it up. Explain the cviruntime lifecycle and run a C runner that loads a cvimodel. Verify the TinyCNN input contract and preprocessing parity. Measure latency with warm-up, repeated runs, and percentiles. Record memory and thermal behaviour. And diagnose common bring-up and runtime problems. Notice the break at 0:45. The lab starts at 1:11:30 and has a board track and a host fallback, so everyone leaves with evidence for the assignment.

[DO] Read the agenda timings; note the break.

[TRANSITION] Start with the board itself.

---

**[0:05:30–0:07:00] Slide 4 — Meet the LicheeRV Nano**

[ON SCREEN] Board facts: 22.86 × 35.56 mm, SG2002, 1 TOPS INT8, 256 MiB, CSI, DSI, USB-C, variants, OS.

[SAY] The LicheeRV Nano is a small board, about twenty-three by thirty-six millimetres, built around the Sophgo SG2002. The Sipeed wiki lists a one-TOPS INT8 NPU with BF16 support, 256 mebibytes of DDR3, a four-lane MIPI CSI camera input on a 22-pin connector, a two-lane MIPI DSI display output, USB 2.0 OTG Type-C, optional 100-megabit Ethernet on E variants, WiFi 6 on W variants, and boot from a TF card or SD NAND. Two numbers shape every project. One TOPS is a peak rating, not a latency promise. And the 256 mebibytes are shared by Linux, weights, activations, and camera buffers. The vendor writes 256 MB; we say 256 MiB to keep the units honest.

[DO] If board is present, point to the CSI connector, USB-C, TF slot, and headers.

[TRANSITION] Let us look inside the chip.

---

**[0:07:00–0:09:00] Slide 5 — Inside the SG2002**

[ON SCREEN] Board block diagram.

[SAY] The big core is a one-gigahertz RISC-V C906 or an Arm Cortex-A53, selectable by pin and build configuration. There is also a 700-megahertz C906 coprocessor and a low-power 8051 running between 25 and 300 megahertz. The NPU is rated one TOPS for INT8 and supports BF16; TPU-MLIR's path for this chip is the CV18xx path, and we used the cv181x processor target in Week 9. The 256 mebibytes of DDR3 are integrated in the package. For our TinyCNN model the compiled file is only 111,984 bytes, about 0.042 percent of that memory, but a detector plus camera buffers plus Linux will use much more. The block diagram is a map of the constraints, not just a parts list.

[DO] Trace the diagram from CSI through the SoC to memory. Point out the beta 0.5 TOPS note.

[TRANSITION] The board comes in several versions.

---

**[0:09:00–0:11:00] Slide 6 — Variants, kits, and the camera**

[ON SCREEN] B/E/W/WE table; camera model 3754; Bluetooth discrepancy.

[SAY] There are four networking variants: B with no networking accessory, E with a 100-megabit Ethernet port, W with a WiFi 6 and Bluetooth module plus an antenna connector, and WE with both, where the Ethernet module mounts on standoffs and a ribbon. Know which one you have; it changes how you reach the board and what you can stream. The camera accessory is listed as model 3754 on the unboxing page, with a 22-pin ribbon to the CSI connector. One documentation wrinkle: the introduction table says the W variant has BLE 5.4, while the unboxing page describes a WiFi 6 and Bluetooth 5.2 module whose Bluetooth is disabled by default until you fit four tiny resistors. Do not assume Bluetooth works out of the box. Record your exact kit in every report.

[DO] Show the variant table; mention the camera ribbon orientation.

[TRANSITION] There is one more hardware fact that affects every benchmark.

---

**[0:11:00–0:13:00] Slide 7 — Revision check: 1 TOPS or 0.5 TOPS?**

[ON SCREEN] Beta PCB 70405 limits; beta camera config; record list.

[SAY] Sipeed states that beta PCB revision 70405 only supports NPU operation at 0.5 TOPS, and that running it at one TOPS does not guarantee stability. The same page says WiFi on 70405 was not fully optimized and is slower. So the first thing you record is the PCB revision. If it is 70405, you are benchmarking a 0.5 TOPS beta board, and you must not present the result as a one-TOPS measurement. For the camera on a beta board, the wiki says touch slash boot slash alpha and copy sensor_cfg dot ini dot alpha to sensor_cfg dot ini; the official path removes that flag and copies the beta config. The file naming is confusing, so copy the exact commands from the wiki for your revision. Record revision, variant, image version, and OS build.

[DO] Show a photo of the PCB marking if available, labelled.

[PAUSE 2 seconds]

[TRANSITION] Let us test that with a checkpoint.

---

**[0:13:00–0:15:30] Slide 8 — Checkpoint 1 — read the board before you code**

[ON SCREEN] Question about a 70405 board run at the 1 TOPS profile.

[SAY] Here is a scenario. A student's board silkscreen says 70405, but they ran the one-TOPS profile and wrote up the result as a one-TOPS measurement. Take a minute and decide: is that valid for the report, what must be recorded, and what could explain unstable or slower numbers? Think about what a reader of the report would assume.

[PAUSE 60 seconds]

[REVEAL] It is not valid. The wiki limits 70405 to 0.5 TOPS and does not guarantee stability at 1.0 TOPS. The report must identify the revision and variant, state that this is a beta 0.5 TOPS unit, and not label the run as one TOPS. Slower or unstable numbers may be evidence about the revision rather than the model. And a classmate's one-TOPS board cannot be compared directly on absolute latency.

[DO] Take one or two answers before revealing.

[TRANSITION] Hardware understood; now the software image.

---

**[0:15:30–0:17:30] Slide 9 — Choose an OS image**

[ON SCREEN] Three image families; xz; release example.

[SAY] The Sipeed image page lists three families. Official SDK images include the MMF samples, camera scripts, and TPU runtime; this is the recommended start for this week because the commands we use assume it. Mainline Buildroot SDK images are explicitly work in progress. There is also a Debian Sid image for a Debian userland. Images are compressed with xz. The flashing page's example is release 20240124 with a file named licheervnano-20230124.img.xz, but releases change, so check the releases page and note the exact image name in your report. The image is part of the experiment: a different image can have different credentials, different camera scripts, and a different boot demo.

[DO] Point to the release example; caution against copying old filenames.

[TRANSITION] Once downloaded, it has to go on a card.

---

**[0:17:30–0:20:00] Slide 10 — Flash the image**

[ON SCREEN] Three steps and the dd example.

[SAY] The flashing page is short. Decompress the xz image, write it to the microSD card with Rufus, Win32 Disk Imager, or dd, and verify the card. On Linux the wiki shows xzcat piped into dd of slash dev slash sdX with conv equals sync, with an explicit warning to replace sdX with your card's device node. Treat that warning seriously: dd overwrites the target without asking. Use a 16 to 32 gigabyte Class 10 or A1 card, and a card reader rather than a phone cable. If writing fails, suspect the card or reader first. Note the image version and date; you will need it for reproducibility.

[DO] Show the command, highlight sdX.

[TRANSITION] Power it up and get a console.

---

**[0:20:00–0:22:30] Slide 11 — First boot: serial console**

[ON SCREEN] UART0 pins and baud, USB-C gadget, credentials note.

[SAY] To see the first boot, connect UART0: ground, pin A16 for TX, pin A17 for RX, at 115200 baud. The same page notes UART0 is also available on the SBU pins of USB-C with an adapter. When USB-C is connected to a computer, the image also provides a CDC ACM serial gadget and an RNDIS network gadget. The board README uses 115200 for the USB serial gadget; the peripheral wiki's CDC snippet shows 9600. Match your image and try the other rate if you see garbage. First boot can take longer while the overlay partition is initialized. A login prompt is the first success signal. Credentials are image-dependent: the board README lists root and cvitek, while the wiki's RNDIS example shows root and root. Check the release notes or banner.

[DO] Show UART wiring diagram if available.

[TRANSITION] Once you can log in, reach the board over the network.

---

**[0:22:30–0:25:30] Slide 12 — Network paths: RNDIS, Ethernet, WiFi**

[ON SCREEN] Three paths and their checks.

[SAY] There are three documented paths. USB RNDIS exposes a network interface, and the PC gets an address by DHCP. The wiki's example takes the PC's address, ten dot forty-four dot fifty-five dot sixty-six, and replaces the last digit with one for the board. That is an example pattern, not a universal rule: inspect your host's interface and routes. Ethernet on E and WE gets DHCP, and mDNS is enabled, so avahi-browse dash art with grep lpirvnano lists the device, and ssh root at lpirvnano-XXXX dot local uses the advertised name. If mDNS fails, avahi-resolve-host-name gives the address. WiFi uses wpa_supplicant dot conf and slash opt slash wifi dot sh, with the antenna fitted; append the script to rc dot local to run at boot. Confirm with ssh, uname, and uptime. From then on, transfer with scp.

[DO] Show the table; point out the RNDIS rule is an example.

[TRANSITION] Now for the surprise that spoils benchmarks.

---

**[0:25:30–0:28:30] Slide 13 — SSH and the stock boot demo**

[ON SCREEN] rc.local stress-test-all; disable commands; smoke tests.

[SAY] The stock image is a demonstration, not a benchmark platform. Its rc dot local launches slash opt slash stress-test slash stress-test-all dot sh in the background. That script starts WiFi, network stress, audio stress, a TPU stress test, the framebuffer script, the camera-to-LCD demo, the touch driver, and the vendor test program. If you measure on top of that, your latency includes competing workloads, and the camera and TPU may already be held. The wiki and board README both show disabling it by clearing rc dot local and rebooting. Do that before any measurement, and confirm the processes are gone. For a smoke test of the vendor TPU path, the image ships slash opt slash tpu-test dot sh and slash opt slash nn_runner_test; run them once so you know the board's TPU works before blaming your model. The reCamera's supervisor stop command is a different board's documented example.

[DO] Show the two shell lines; pause on “reboot”.

[TRANSITION] With a quiet board, move the model over.

---

**[0:28:30–0:31:00] Slide 14 — Transferring the model and inputs**

[ON SCREEN] scp commands; 111,984 bytes; 3,136-byte inputs.

[SAY] Two scp commands move the model and inputs. The INT8 model is 111,984 bytes; the BF16 variant is 217,624 bytes. The 200 raw inputs are frame underscore X-X-X dot bin, each exactly 3,136 bytes: seven hundred eighty-four float32 values for a one-one-twenty-eight-twenty-eight tensor. The manifest pairs each file with its ground-truth label so the subset script can print correct zero or one. The make_inputs script builds the binary files on the host from the shipped PNGs. The file size is your first contract check: if a bin is not 3,136 bytes, stop and fix the transfer or preprocessing before running anything. The raw bins are already normalized float32 values, not raw pixels.

[DO] Show `ls -l` output if available; highlight byte sizes.

[TRANSITION] Let us see what the runtime actually executes.

---

**[0:31:00–0:33:30] Slide 15 — What cviruntime executes**

[ON SCREEN] Shared deployment pipeline diagram, Week 10 highlighted.

[SAY] This is the course deployment pipeline. Week 8 built the ONNX graph and calibration set; Week 9 compiled the graph through TPU-MLIR into a cvimodel. Week 10 is the fourth box: load the cvimodel with cviruntime, preprocess, run on the SG2002 NPU, postprocess, and output. A cvimodel is not a Python model and not an ONNX file. It is a compiled graph with an NPU schedule, weights, command buffers, and input and output tensor descriptions. The runtime does not know your dataset, your camera, or your preprocessing function. That is why the contract comes next: your code has to hand it exactly the tensor it expects and interpret the logits it returns.

[DO] Point at stage 4 in the shared diagram.

[TRANSITION] Here is the lifecycle in code.

---

**[0:33:30–0:37:00] Slide 16 — API lifecycle**

[ON SCREEN] Lifecycle diagram: Register, Get tensors, Fill, Forward, Read, Cleanup.

[SAY] The API is small. First, C-V-I-N-N-Register-Model loads the cvimodel and gives you an opaque model handle; it allocates ION memory for weights and command buffers. Second, C-V-I-N-N-Get-Input-Output-Tensors returns arrays of CVI_TENSOR descriptors for inputs and outputs and allocates the I/O buffers; it must be called before any forward. Third, you copy your preprocessed float32 values into the input tensor buffer. Fourth, C-V-I-N-N-Forward runs the NPU and fills the output tensors. Fifth, you read the logits and postprocess. Finally, C-V-I-N-N-Cleanup-Model releases the model and its memory. The official classifier sample checks C-V-I-R-C-success, which is zero. In a loop you register once, forward many times, and clean up once; never register per frame. The Seeed reCamera guide shows the same five calls.

[DO] Walk the six boxes with the pointer; pause at Cleanup.

[TRANSITION] What exactly is inside those tensors?

---

**[0:37:00–0:40:00] Slide 17 — CVI_TENSOR: metadata you must check**

[ON SCREEN] Input/output table and GetInputOutputTensors snippet.

[SAY] Before running, check the metadata. For the Week 9 TinyCNN model the input is named input, format FP32, count seven hundred eighty-four, shape one by one by twenty-eight by twenty-eight. The ONNX output is named logits with shape one by ten, but the compiled cvimodel's runtime output is named logits_Gemm_f32, format FP32, count ten, shape one by ten by one by one. The runner prints an INPUT line and an OUTPUT line at startup, so the runtime contract is visible in every log. A CVI_TENSOR carries the name, shape, format, count, memory pointer, quantisation scale and zero point, pixel format, and mean and scale fields. Our runner uses the FP32 tensor path, so we do not need to quantise the input ourselves. If your board prints a different format or shape, stop: accuracy and latency numbers from the wrong tensor are meaningless. The header is cviruntime dot h in Sophgo's cviruntime repository.

[DO] Show the C snippet; highlight the metadata check.

[TRANSITION] Now the arithmetic that ties the model to training.

---

**[0:40:00–0:45:00] Slide 18 — The preprocessing contract**

[ON SCREEN] mean/scale derivation, pixel values, buffer sizes, raw vs normalized.

[SAY] This is the heart of the session. TinyCNN was trained with ToTensor and Normalize with mean 0.1307 and standard deviation 0.3081. That means a pixel p in zero to 255 becomes p divided by 255, minus 0.1307, divided by 0.3081. TPU-MLIR expresses preprocessing as y equals x minus mean, times scale, where scale multiplies. Week 9 used mean 33.3285 and scale 0.012728233. Check the arithmetic: 0.1307 times 255 is 33.3285; 0.3081 times 255 is 78.5655, and one over that is 0.012728233. So pixel zero maps to minus 0.42421 and pixel 255 maps to 2.82149. The input buffer is seven hundred eighty-four times four equals 3,136 bytes; the output is ten times four equals 40 bytes. Feed normalized float32 values, not raw pixels. On the first two hundred images the simulator scored 99.5 percent normalized against 94.5 percent raw. Ask yourself where zero sits in pixel units: about 33.33, not 33. Do not round the mean in code.

[DO] Work the multiplication on the whiteboard or a blank slide. [PAUSE 20 seconds] for the pixel question.

[TRANSITION] That is the contract. Let us take ten minutes.

---

**[0:45:00–0:55:00] Slide 19 — Break**

[ON SCREEN] Break card, 10 minutes.

[BREAK — 10 minutes]

[SAY] We are at the break. Stretch, check your board power and cable, and note your PCB revision and variant. When we return we build the runner and run the first inference.

[DO] Stop recording or play break music/card for ten minutes. Do not narrate.

[TRANSITION] Welcome back. The contract is set; now build the code that uses it.

---

**[0:55:00–0:58:00] Slide 20 — Building the runner**

[ON SCREEN] Toolchain flags, link libraries, board-only status box.

[SAY] The documented path is cross-compilation. Sipeed's board README shows exporting the host-tools RISC-V musl compiler into PATH, then compiling with riscv64-unknown-linux-musl-gcc and flags for the C906 core: mcpu c906fdv, march rv64imafdcv0p7xthead, mcmodel medany, mabi lp64d. The MMF guide shows the broader pattern: compile a sample on the host, copy the binary with scp, run it on the board. For cviruntime you also link the TPU SDK's cviruntime, kernel, and math libraries; Seeed's reCamera example links static versions of those libraries. Exact filenames and paths vary by SDK package, so inspect your SDK. Be clear about status: the runner in this module was syntax-checked against Sophgo's published header and exercised with a host mock only. It was not compiled for or executed on a LicheeRV Nano in the build environment. Treat the commands as a documented starting point.

[DO] Show the compiler command; flag the board-only note.

[TRANSITION] If the build works, what should the first run print?

---

**[0:58:00–1:00:30] Slide 21 — First run: success looks like this**

[ON SCREEN] Example MODEL/INPUT/OUTPUT/PRED lines.

[SAY] A successful first run prints a small block of machine-readable lines. The MODEL line names the file and the target; target cv181x confirms the CV18xx NPU path. The INPUT line shows name input, format FP32, count seven hundred eighty-four, bytes 3136, shape one by one by twenty-eight by twenty-eight. The OUTPUT line shows the runtime name logits_Gemm_f32, format FP32, count ten, bytes 40, shape one by ten by one by one; ONNX called this output logits with shape one by ten, and the compiler padded the runtime tensor to four dimensions. The PRED line gives the label, the prediction, correct zero or one when a label was supplied, and the top two logits. These values are a format example; your board supplies the real numbers. Notice that the runner prints raw logits, not softmax. Softmax is a postprocessing choice you make later. If the target or input format is missing or wrong, stop before interpreting accuracy.

[DO] Show the log block; label it “format example”.

[PAUSE 5 seconds]

[TRANSITION] One frame is not verification.

---

**[1:00:30–1:03:30] Slide 22 — Verify predictions against the host**

[ON SCREEN] Week 9 numbers, 200-frame subset, subset script.

[SAY] One correct prediction is an anecdote. The Week 9 simulator reached 97.75 percent on two thousand images against 97.80 percent for FP32, a difference of one image. On the first two hundred images it reached 99.5 percent with normalized inputs. Our host Demo 1, running the FP32 ONNX model on the same two hundred frames, gets 199 out of 200, or 99.50 percent. On the board, run the subset script over the manifest and report correct over total; the script invokes the runner once per frame, so time the subset on your own board rather than guessing. If many frames disagree, work down the list: first the INPUT metadata, then the file transfer and size, then preprocessing parity, then whether the model matches the image set. List the misclassified frames so they can be inspected, and do not tune the model before fixing the contract.

[DO] Show the subset command; highlight correct/total.

[TRANSITION] Correctness first; then speed.

---

**[1:03:30–1:07:30] Slide 23 — Measuring latency honestly**

[ON SCREEN] Protocol bullets, illustrative 12.4 ms example.

[SAY] Latency measurement has a protocol. Warm up at least twenty runs to skip first-call effects and frequency ramp. Time at least three hundred runs at batch one. For inference latency, time only C-V-I-N-N-Forward; time capture, preprocessing, and postprocessing separately if you report pipeline latency. Report mean, P50, P95, and P99, and compute FPS as one thousand divided by latency in milliseconds, saying which latency you used. Record revision, variant, image version, toolchain, model bytes, and whether the demo was disabled. Here is an illustrative calculation, not a measurement: a mean of 12.4 milliseconds is 80.6 frames per second; P50 12.2 gives 82.0; P95 is 13.1 and P99 is 13.8. Against a 30-fps frame period of 33.33 milliseconds, 12.4 milliseconds uses 37.2 percent of the budget and leaves 20.93 milliseconds. P95 is the value at or below which 95 percent of runs fall, not the value 95 percent exceed.

[DO] Show the arithmetic; pause on the P95 definition.

[TRANSITION] Speed is not the only resource.

---

**[1:07:30–1:11:30] Slide 24 — Memory, temperature, and soak**

[ON SCREEN] Model bytes vs weights, RSS, ION, thermal, soak, power.

[SAY] Memory first. The TinyCNN INT8 cvimodel is 111,984 bytes. The model has 105,866 parameters, so INT8 weights are 105,866 bytes; the difference, 6,118 bytes or about 5.8 percent, is graph and runtime metadata plus quantisation bookkeeping. On the board, track process RSS from proc self status, which the runner prints every fifty runs, and remember the ION allocations: Register allocates weights and command buffers, GetInputOutputTensors allocates tensor buffers, and Cleanup frees them. Temperature next. Log a known thermal zone; a missing THERMAL line means the file was unavailable, not that the board is cold. A 30-minute soak at 54.4 frames per second is 97,920 inferences; at 18.5 frames per second it is 33,300. That is enough to expose leaks or throttling. Finally, power: an inadequate USB-C supply causes reboots under load, which look like crashes rather than slow runs.

[DO] Show file sizes and the soak arithmetic.

[TRANSITION] Time to practise.

---

**[1:11:30–1:26:00] Slide 25 — Guided practice: the first-run lab**

[ON SCREEN] Eight-step checklist; no-board fallback.

[SAY] Work through the eight steps. Record revision, variant, image version, and credentials. Disable rc dot local, reboot, and confirm the demo is gone. Run the stock TPU smoke test. Transfer the cvimodel, the sample inputs, and the runner. Run one frame and capture the four log lines. Run the subset over two hundred frames and compute correct over two hundred. Run the benchmark with twenty warm-up and three hundred timed runs and save the log. Then analyze it with Demo 2, replacing its illustrative log with yours. If you do not have a board, run Demo 1 and Demo 2 on the host, and write a board plan with exact commands and the evidence you would capture. Circulate; I will check your INPUT line, your 3,136-byte bins, and your correct over total. Do not present host timings or the illustrative log as board measurements.

[DO] Start the lab timer. Walk between pairs. Check artifacts as described.

[PAUSE — lab activity, 14 minutes]

[TRANSITION] Let us collect the pitfalls you hit.

---

**[1:26:00–1:35:00] Slide 26 — Pitfalls and misconceptions**

[ON SCREEN] Six misconception bullets.

[SAY] Six misconceptions to clear up. One: one TOPS does not mean milliseconds; it is a peak rating, and revision 70405 is 0.5 TOPS. Two: preprocessing is not automatic; for this model you feed normalized float32, and raw pixels dropped the simulator to 94.5 percent on the first two hundred images. Three: host accuracy does not guarantee board accuracy; verify a held-out subset. Four: SSH is not always root and root; the board README says root and cvitek, the wiki example says root and root. Five: the stock image is not benchmark-ready; rc dot local starts the stress-test script. Six: any USB-C cable is not enough; charge-only cables do not enumerate, and weak supplies cause reboots under load. Which of these did you hit in the lab? Every pitfall has a check and a fix in the checklist, so write down the symptom and the check, not just the fix.

[DO] Ask for one or two lab failures; relate each to a pitfall.

[TRANSITION] Let us wrap up.

---

**[1:35:00–1:45:00] Slide 27 — Wrap-up, homework, and Session 2**

[ON SCREEN] Summary chain, homework, preview.

[SAY] Today's chain: confirm the board and revision, flash and boot, get a shell, disable the stock demo, transfer the model and inputs, check metadata and the preprocessing contract, run one frame and compare with the host, measure with warm-up and repeated runs, and log latency, memory, and thermal behaviour. Homework: run Demo 2 on the illustrative log and record mean, P50, P95, P99, and FPS, labelled illustrative. With a board, finish the first-run checklist and bring your PRED and BENCH lines. Without a board, write the one-page board plan with exact commands and evidence. Next session we add a camera, check preprocessing parity end to end, design postprocessing and outputs, and build a latency budget against the frame period. Remember the takeaway: a model is deployed only when the board reproduces the host's predictions under a documented contract, with measured latency, memory, and thermal behaviour. Thank you; see you in Session 2.

[DO] Restate the takeaway. Take questions. End recording.

[PAUSE 5 seconds]
