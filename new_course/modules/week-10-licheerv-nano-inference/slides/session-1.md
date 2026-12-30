---
marp: true
theme: week08
paginate: true
size: 16:9
footer: From Scratch to Edge AI · Week 10 · Session 1
---

<!-- _class: lead -->

# Board bring-up and first NPU inference

## Week 10 · Session 1 — Running Inference on the LicheeRV Nano

105 minutes · LicheeRV Nano needed for the full lab

> **Week 10 takeaway:** a model only counts as deployed when the board reproduces the host's predictions under a documented input contract, and you can show the latency distribution, memory, and thermal behaviour of that exact setup.

<!--
Speaker notes (0:00–0:01:30). Welcome. Week 8 optimized a model on a laptop; Week 9 compiled it to a .cvimodel; today we put it on the LicheeRV Nano and prove it runs correctly and predictably. Say the takeaway aloud: deployment is evidence, not a file copy. No board is attached in the build environment; the lab has a host fallback.
-->

---

## Where we are: the road to the board

| Week | Question | Artifact |
|---|---|---|
| 8 | How do we shrink and measure a model? | `tinycnn_fp32.onnx`, calibration set, ORT metrics |
| 9 | How does the NPU compiler lower it? | `tinycnn_cv181x_int8.cvimodel` (111,984 bytes) |
| **10 (now)** | Does it run correctly and predictably on the board? | bring-up, runner, log, benchmark |
| 11 | How do we train and deploy a custom detector? | dataset, YOLO model, `.cvimodel`, camera app |
| 12 | Can you ship an application? | capstone with demo and report |

- Week 9 simulator target: **97.75%** INT8 vs **97.80%** FP32 on 2,000 MNIST test images (−0.05 pp).
- First 200 images: **99.5%** normalized vs **94.5%** raw 0–255 pixels.
- Those are simulator results. Today we check the real board and measure what the simulator cannot.

<!--
Speaker notes (0:01:30–0:03:30). Trace the pipeline: Week 8 produced ONNX and a calibration set; Week 9 compiled it; Week 10 executes stage 4. Emphasise that the Week 9 numbers are from the TPU simulator, not a board. Ask students to predict what could differ on hardware: preprocessing, runtime tensor format, latency, memory, thermal. Do not claim board latency.
-->

---

## Session 1 at a glance

**By the end of this session you can:**

- **LO1** — Identify the LicheeRV Nano hardware, variants, and revision limits, and bring the board up.
- **LO2** — Explain the `cviruntime` lifecycle and run a C runner that loads a `.cvimodel`.
- **LO3** — Verify the TinyCNN input contract and preprocessing parity.
- **LO4** — Measure latency with warm-up, repeated runs, and mean/P50/P95/P99.
- **LO5** — Record memory and thermal/soak observations.
- **LO7** — Diagnose common bring-up and runtime failures.

**Agenda:** Welcome (5) → Hardware (10) → OS + boot + network (16) → Runtime contract (14) → Break (10) → Runner + verification (8) → Metrics (8) → Lab (15) → Pitfalls (9) → Wrap-up (10) = 105 min

<!--
Speaker notes (0:03:30–0:05:30). Map objectives to activities: hardware and bring-up in the first 25 minutes, runtime and contract before the break, runner and measurement after. Point out the break at 0:45. Tell students the lab has a board track and a host fallback; both produce evidence for the assignment.
-->

---

## Meet the LicheeRV Nano

- **22.86 × 35.56 mm** board built around the **Sophgo SG2002** SoC.
- **1 TOPS INT8 NPU** with BF16 support; **256 MiB DDR3** (vendor label "256 MB").
- **4-lane MIPI CSI** (22-pin) input; **2-lane MIPI DSI** (31-pin) output.
- **USB 2.0 OTG Type-C**; **100M Ethernet** on E; **WiFi 6 + BLE** on W.
- Boots from **TF card or SD NAND**; OS is **Buildroot Linux / Debian**.
- **2 × 14-pin** 2.54 mm headers for UART, SPI, I2C, ADC, GPIO.

> 1 TOPS is a peak rating, not a latency promise. 256 MiB is shared by Linux, weights, activations, and camera buffers.

<!--
Speaker notes (0:05:30–0:07:00). Show the board if you have one. Point out the MIPI CSI connector, USB-C, TF slot, and headers. Stress the two numbers that shape every project: peak INT8 throughput and shared 256 MiB memory. The wiki says 1 TOPS and 2 Gbit (256 MByte) DDR3.
-->

---

<!-- _class: figure-md -->

## Inside the SG2002

![LicheeRV Nano board block diagram](assets/board-blocks.svg)

- Major core: **1 GHz RISC-V C906 or Arm Cortex-A53** (pin-selectable).
- Coprocessor: **700 MHz RISC-V C906**; low-power **8051** (25–300 MHz).
- NPU: **1 TOPS INT8**, BF16 supported; target **cv181x / CV18xx**.

<!--
Speaker notes (0:07:00–0:09:00). Walk the diagram: the big core is selectable between RISC-V C906 and Arm Cortex-A53, so the same board can run different userlands. There is a 700 MHz C906 coprocessor and an 8051 low-power core. The NPU is rated 1 TOPS INT8 and also supports BF16. The 256 MiB DDR3 is integrated. Sources: Sipeed wiki Introduction page.
-->

---

## Variants, kits, and the camera

| Variant | Networking | Notes |
|---|---|---|
| **B** | none | basic system, microphone/speaker, USB-C |
| **E** | 100M RJ45 | wired Ethernet |
| **W** | WiFi 6 + Bluetooth | antenna connector; check BT note |
| **WE** | Ethernet + WiFi 6 + Bluetooth | Ethernet module on standoffs |

- Camera accessory: **model 3754**, 22-pin ribbon to CSI [Sipeed unboxing].
- The stock image includes a sensor test binary named after GC4653; beta camera config uses `sensor_cfg.ini.alpha`.
- Intro table says **BLE 5.4**; unboxing says a **WiFi 6 / BT 5.2** module with Bluetooth disabled until four 0201 resistors are fitted. Do not assume BT out of the box.

<!--
Speaker notes (0:09:00–0:11:00). Ask students which variant they have; E and WE need an Ethernet module soldered to standoffs with a ribbon. The camera accessory is model 3754. Note the documentation discrepancy on Bluetooth: the intro spec table and the unboxing page disagree, and the unboxing page says Bluetooth is disabled by default. This is a good example of why you record your exact hardware.
-->

---

## Revision check: 1 TOPS or 0.5 TOPS?

- **Beta PCB revision 70405** supports NPU operation at **0.5 TOPS only**.
- Sipeed says running 70405 at 1.0 TOPS “does not guarantee the stability of the board”.
- WiFi on 70405 was not fully optimized and is slower.
- Beta camera: `touch /boot/alpha`, then copy `sensor_cfg.ini.alpha` → `sensor_cfg.ini`.
- Record in every report: **revision, variant, image version, OS build**.

> A 1 TOPS revision is expected for production units. Confirm before you benchmark.

<!--
Speaker notes (0:11:00–0:13:00). This is the single most important hardware fact for honest benchmarking. If the board says 70405, it is a 0.5 TOPS beta unit; do not present it as a 1 TOPS result. The same page notes beta WiFi is slower. For the camera, beta boards need /boot/alpha and the sensor_cfg.ini.alpha copy; the official path removes /boot/alpha and copies sensor_cfg.ini.beta. The wiki's naming is confusing, so copy exact commands.
-->

---

## Checkpoint 1 — read the board before you code

A student's board silkscreen says **70405**, but they ran the **1 TOPS profile** and report the result as a 1 TOPS measurement. Is that valid for the report?

- What must be recorded?
- What could explain unstable or slower numbers?
- What does the report say about the revision?

<!--
Speaker notes (0:13:00–0:15:30). Give students 60 seconds. [REVEAL] No: the wiki limits 70405 to 0.5 TOPS and does not guarantee stability at 1.0 TOPS. The report must record the revision and variant, state that it is a beta 0.5 TOPS unit, and not label the run as 1 TOPS. Slower or unstable results are evidence about the revision, not just the model. Ask why this matters for comparing with a classmate's 1 TOPS board: the absolute latency is not comparable.
-->

---

## Choose an OS image

The Sipeed wiki lists three image families:

1. **Official SDK images** — MMF samples, camera scripts, TPU runtime; recommended for this week.
2. **Mainline Buildroot SDK images** — explicitly work in progress.
3. **Debian Sid image** — Debian userland option.

- Images are compressed with **xz**.
- The flashing page's example is release `20240124` (`licheervnano-20230124.img.xz`).
- Always check the releases page for the current image; do not copy an old filename blindly.

<!--
Speaker notes (0:15:30–0:17:30). Recommend the official SDK image for Week 10 because /opt/camera.sh, sample_vio, /opt/tpu-test.sh, and nn_runner_test assume it. The mainline Buildroot images are marked work in progress, and Debian is an alternative userland. The exact image changes over time; the wiki's example is release 20240124. Tell students to note the image name and date in their report.
-->

---

## Flash the image

1. **Download and decompress** the `.xz` image.
2. **Write** it to the microSD card with Rufus, Win32 Disk Imager, or `dd`.
3. **Verify** the card and keep a note of the image version.

```sh
# Linux example from the Sipeed wiki; replace sdX with your card
xzcat licheervnano-20230124.img.xz | dd of=/dev/sdX conv=sync
```

- Check the device node twice: `dd` overwrites without confirmation.
- Use a 16–32 GB Class 10 / A1 card; a card reader is faster than a phone cable.

<!--
Speaker notes (0:17:30–0:20:00). The wiki's flashing page shows an xzcat piped into dd of=/dev/sdX conv=sync and warns to replace sdX with the card's device node. On Windows, 7-Zip extracts and Rufus or Win32 Disk Imager writes. If students have trouble, the first suspect is the card or the reader, not the board. Remind them never to dd to a mounted system disk.
-->

---

## First boot: serial console

- **UART0**: **GND, A16 (TX), A17 (RX)** at **115200** baud.
- UART0 is also on **SBU1/SBU2** of the USB-C connector with an adapter.
- USB-C also provides a **CDC ACM serial gadget** and an **RNDIS network gadget**.
- Board README example: `picocom -b 115200 /dev/ttyACMX`.
- The peripheral wiki's CDC snippet shows **9600**; match your image and try the other rate if you see garbage.
- Login: board README **root / cvitek**; wiki RNDIS example **root / root**. Check the image notes.

<!--
Speaker notes (0:20:00–0:22:30). First boot may take longer while the overlay partition is created. Connect a stable USB-C supply and watch the log. If the console is silent, check the three UART0 wires and the baud rate; the wiki and board README differ on the USB CDC ACM rate, so verify. Credentials are image-dependent: this is a real pitfall, not a trick. A login prompt is the first success signal.
-->

---

## Network paths: RNDIS, Ethernet, WiFi

| Path | How | Check |
|---|---|---|
| **USB RNDIS** | board exposes USB network; PC gets DHCP address | wiki example: PC `10.44.55.66` → board `10.44.55.1`; inspect your interface |
| **Ethernet (E/WE)** | DHCP; mDNS enabled | `avahi-browse -art \| grep lpirvnano`, then `ssh root@lpirvnano-XXXX.local` |
| **WiFi (W/WE)** | fill `/etc/wpa_supplicant.conf`, run `/opt/wifi.sh` | append `/opt/wifi.sh` to `/etc/rc.local` for boot |

```sh
ssh root@<board-address>
uname -a && uptime
```

<!--
Speaker notes (0:22:30–0:25:30). The RNDIS address rule is an example from the wiki, not a universal law: replace the last digit of the PC's address with 1 in the example. On Ethernet, mDNS is enabled; avahi-browse finds the device, and avahi-resolve-host-name gives the IP if ssh by name fails. WiFi uses wpa_supplicant and /opt/wifi.sh; the antenna must be connected. Once SSH works, file transfer is scp.
-->

---

## SSH and the stock boot demo

- The stock `/etc/rc.local` launches `/opt/stress-test/stress-test-all.sh &`.
- That script starts WiFi, network/audio/TPU stress, framebuffer load, camera-to-LCD, touch, and the vendor test.
- **Disable it before any measurement** (wiki and board README):

```sh
> /etc/rc.local        # or: echo '#!/bin/sh' > /etc/rc.local
reboot
```

- Smoke-test the vendor TPU path: `/opt/tpu-test.sh 1`; `cd /opt/nn_runner_test && ./run.sh 1`.
- On reCamera the equivalent is `sudo /etc/init.d/S93sscma-supervisor stop` — different image, different service.

<!--
Speaker notes (0:25:30–0:28:30). The stock image is a demo, not a benchmark platform. The rc.local file runs stress-test-all.sh, which loads the TPU, camera, audio, and network. If you benchmark on top of that, your latency is contaminated and the TPU/camera may already be held. Clear rc.local and reboot. Smoke-test with /opt/tpu-test.sh and nn_runner_test to prove the vendor TPU works before debugging your own model. The reCamera supervisor command is a documented example on another board, not a LicheeRV Nano command.
-->

---

## Transferring the model and inputs

```sh
scp tinycnn_cv181x_int8.cvimodel root@<board>:/root/
scp -r sample_inputs root@<board>:/root/
```

- Model: **111,984 bytes** (INT8); BF16 variant 217,624 bytes.
- 200 raw inputs: `frame_XXX.bin`, **3,136 bytes** each = 784 float32 values.
- `manifest.txt`: one `file label` pair per line.
- `make_inputs.py` builds the `.bin` files on the host from the shipped PNGs.

<!--
Speaker notes (0:28:30–0:31:00). The 3,136-byte size is the quick check: 784 float32 values for [1,1,28,28]. The manifest pairs each file with its ground-truth label so run_subset.sh can print correct=0/1. Remind students that the raw bins are already normalized float32, not raw pixels. If the file size is wrong, do not run it.
-->

---

<!-- _class: figure-sm -->

## What cviruntime executes

![Deployment pipeline from PyTorch to LicheeRV Nano](../../../shared/diagrams/deployment-pipeline.svg)

- Week 8 built stages 1–2; Week 9 compiled stage 3 into `.cvimodel`.
- **Week 10 is stage 4**: load, preprocess, run on the SG2002 NPU, postprocess, output.
- The `.cvimodel` is not a Python model; it is a compiled graph with an NPU schedule and tensor metadata.

<!--
Speaker notes (0:31:00–0:33:30). Point to the fourth box in the shared pipeline diagram. Week 10 is the execution stage. The cvimodel contains the lowered graph, weights, command buffers, and input/output tensor descriptions. The runtime does not know your dataset or your preprocessing; your code is responsible for the input contract and postprocessing.
-->

---

<!-- _class: figure-md -->

## API lifecycle

![cviruntime C API lifecycle](assets/runtime-lifecycle.svg)

- `CVI_RC_SUCCESS` is `0` (`cvitpu_debug.h`).
- `CVI_NN_GetInputOutputTensors` must be called before `Forward`.
- `CVI_NN_CleanupModel` releases the model and its ION memory.

<!--
Speaker notes (0:33:30–0:37:00). Walk the six steps. RegisterModel loads the cvimodel and allocates weights and command buffers in ION memory. GetInputOutputTensors returns descriptors and allocates I/O buffers. We fill inputs[0] with normalized float32, call Forward, read outputs[0] logits, postprocess, and call CleanupModel once at the end. In a loop you register once and forward many times. The header is cviruntime.h in Sophgo's cviruntime repository; Seeed's FastDepth guide shows the same five calls.
-->

---

## CVI_TENSOR: metadata you must check

| Tensor | Runtime name | Format | Count | Runtime shape |
|---|---|---|---:|---|
| input | `input` | FP32 | 784 | `[1, 1, 28, 28]` |
| output | `logits_Gemm_f32` | FP32 | 10 | `[1, 10, 1, 1]` |

- ONNX output is `logits` `[1,10]`; the cvimodel pads it to 4-D `logits_Gemm_f32`.

```c
CVI_TENSOR *inputs = NULL, *outputs = NULL;
int32_t input_num = 0, output_num = 0;
CVI_RC rc = CVI_NN_GetInputOutputTensors(model, &inputs, &input_num,
                                         &outputs, &output_num);
if (rc != CVI_RC_SUCCESS) { /* handle error */ }
```

- `CVI_TENSOR` carries name, shape, fmt, count, memory pointer, qscale/zero_point, pixel format, mean/scale.
- The runner prints `INPUT` / `OUTPUT` lines so the contract is visible in the log.

<!--
Speaker notes (0:37:00–0:40:00). This is the runtime contract from the Week 9 verified package. Input is FP32, 784 values, [1,1,28,28]. ONNX names the output logits with shape [1,10], but the compiled cvimodel exposes logits_Gemm_f32 with the padded 4-D shape [1,10,1,1]; count is still 10 and bytes 40. The runner prints these at startup. If your board prints a different format or shape, stop and fix that before interpreting accuracy or latency. Note the CVI_TENSOR fields: the runtime exposes quantisation scale and pixel format, but our TinyCNN runner uses the FP32 tensor path.
-->

---

## The preprocessing contract

```text
mean  = 0.1307 × 255 = 33.3285
scale = 1 / (0.3081 × 255) = 0.012728233
y = (x - mean) × scale          # TPU-MLIR: scale multiplies
x = (p/255 - 0.1307) / 0.3081   # training: same arithmetic
```

- `p = 0` → **−0.42421**; `p = 255` → **2.82149**.
- Input buffer: `784 × 4 = 3,136` bytes; output buffer: `10 × 4 = 40` bytes.
- Feed **normalized float32**, not raw 0–255 pixels.
- First 200 images (Week 9 simulator): **99.5% normalized vs 94.5% raw**.

<!--
Speaker notes (0:40:00–0:45:00). Derive the mean and scale on the board: 0.1307 times 255 is 33.3285; 0.3081 times 255 is 78.5655, and its reciprocal is 0.012728233. TPU-MLIR multiplies by scale; earlier mistakes used scale as a divisor and produced out-of-range outputs. The training formula is identical: divide by 255, subtract 0.1307, divide by 0.3081. A pixel of 0 maps to about -0.4242 and 255 to 2.8215. Raw pixels dropped the simulator to 94.5% on the first 200 images. [PAUSE] Ask: where does the zero value sit in pixel units? About 33.33, not 33.
-->

---

<!-- _class: lead -->

# Break

## 10 minutes · 0:45–0:55

Stretch, check your board power and cable, and note your PCB revision.

<!--
Speaker notes (0:45:00–0:55:00). Ten-minute break. Ask students to note their board revision, variant, image version, and whether they have a camera. When you return we build and run the runner.
-->

---

## Building the runner

- Sipeed documents **cross-compiling** with the vendor `host-tools` toolchain:

```sh
export PATH=$PWD/host-tools/gcc/riscv64-linux-musl-x86_64/bin:$PATH
riscv64-unknown-linux-musl-gcc \
  -mcpu=c906fdv -march=rv64imafdcv0p7xthead \
  -mcmodel=medany -mabi=lp64d runner.c -o runner
```

- Link the TPU SDK's cviruntime/kernel/math libraries. Seeed's reCamera example links `libcviruntime-static.a`, `libcvikernel-static.a`, `libcvimath-static.a`.
- The MMF guide compiles samples on a host, `scp`s the binary, and runs it on the board.
- **Board-only:** `cviruntime_runner.c` was syntax-checked against the real header and mock-tested here; not run on a board in this build environment.

<!--
Speaker notes (0:55:00–0:58:00). Emphasise that the documented path is cross-compilation: compile on the host, copy the binary, run on the board. The compiler flags come from the LicheeRV-Nano-Build board README. Library filenames and paths come from the TPU SDK matched to your image; Seeed's example gives the pattern on reCamera. Be explicit that we did not compile or run the runner on hardware here. If a student tries on-board compilation, treat it as an experiment, not the documented route.
-->

---

<!-- _class: code-sm -->

## First run: success looks like this

```text
MODEL file=tinycnn_cv181x_int8.cvimodel target=cv181x
INPUT idx=0 name=input fmt=FP32 count=784 bytes=3136 shape=[1,1,28,28]
OUTPUT idx=0 name=logits_Gemm_f32 fmt=FP32 count=10 bytes=40 shape=[1,10,1,1]
PRED sample=0 label=7 pred=7 correct=1 top1_logit=... top2_class=... 
```

- `target=cv181x` confirms the model is for the CV18xx NPU path.
- ONNX calls the output `logits` `[1,10]`; the cvimodel exposes `logits_Gemm_f32` `[1,10,1,1]`.
- `PRED` is raw logits → argmax; softmax is optional postprocessing.
- Example output format; real values come from your board. Never paste illustrative values as measurements.

<!--
Speaker notes (0:58:00–1:00:30). Show the expected log shape. The runner prints MODEL, INPUT, OUTPUT, PRED, then BENCH/RUN lines when benchmarking. The OUTPUT line is the runtime metadata: logits_Gemm_f32, FP32, count 10, bytes 40, shape [1,10,1,1]. That differs from the ONNX output logits [1,10]; TPU-MLIR pads the runtime tensor to 4-D. If the target is missing or the input fmt is not FP32, stop. The PRED line includes correct=1/0 when a label is supplied. Remind students that the example values in the slides are format examples, not board measurements.
-->

---

## Verify predictions against the host

- Week 9 reference: **97.75%** INT8 (1,955/2,000) vs **97.80%** FP32 (1,956/2,000) — −0.05 pp.
- First 200: simulator **99.5%** normalized vs **94.5%** raw.
- Host Demo 1 on the same 200 frames (FP32 ORT): **199/200 = 99.50%**.
- Verify a held-out subset, not one frame:

```sh
./run_subset.sh ./cviruntime_runner tinycnn_cv181x_int8.cvimodel \
    sample_inputs/manifest.txt predictions.log sample_inputs
```

- Many mismatches? Check `INPUT` metadata → transfer → preprocessing → model/image pairing.

<!--
Speaker notes (1:00:30–1:03:30). One correct prediction is not verification. Run the subset and report correct/total. The Week 9 simulator was within 0.05 pp, and the host FP32 model gets 99.5% on the same 200 frames. If the board is far off, the likely causes are: input contract (raw vs normalized or wrong shape/dtype), a truncated transfer, wrong file/extension, or a sensor/capture mismatch. List mismatched frames so they can be inspected.
-->

---

## Measuring latency honestly

- **Warm up ≥ 20 runs**, then time **≥ 300 runs**, batch 1.
- Time only `CVI_NN_Forward` for inference latency; time other stages separately.
- Report **mean, P50, P95, P99**; FPS = `1000 / latency_ms`; say which latency you used.
- Record revision, variant, image version, toolchain, model bytes, and demo state.
- Illustrative: mean 12.4 ms → 80.6 FPS; P50 12.2 → 82.0 FPS; P95 13.1; P99 13.8.
- 30 fps period = 33.33 ms; 12.4 ms uses 37.2% and leaves 20.93 ms headroom.

<!--
Speaker notes (1:03:30–1:07:30). Explain each metric: P95 is the value at or below which 95% of runs fall; P99 captures the worst 1%. Mean is sensitive to outliers. Warm-up removes first-call effects and frequency ramp. Batch 1 matches a camera frame. The worked example is illustrative, not a measurement. State the protocol and conditions with the number, otherwise it is not comparable. The Seeed reCamera example used 20 warm-up and 300 runs; we follow that.
-->

---

## Memory, temperature, and soak

- **Model**: 111,984 B; 105,866 INT8 weight bytes → **6,118 B (5.8%)** metadata/runtime overhead.
- **RSS**: `VmRSS` from `/proc/self/status`; runner prints it every 50 runs.
- **ION**: Register allocates weights/cmdbuf; GetInputOutputTensors allocates tensor buffers; Cleanup frees.
- **Thermal**: log a known thermal zone (`--temp-path`); a missing line means unavailable.
- **Soak**: 30 min = 97,920 inferences at 54.4 FPS, 33,300 at 18.5 FPS.
- **Power**: under-voltage causes reboots under NPU load — check the supply before blaming code.

<!--
Speaker notes (1:07:30–1:11:30). Model file size vs weight bytes: 111,984 vs 105,866, leaving 6,118 bytes, about 5.8 percent. RSS is process resident memory; ION is the shared memory pool. Thermal zone names are image-specific; the runner skips the THERMAL line if it cannot read the file. A 30-minute soak exercises leaks, power, and throttling. Under-voltage looks like a crash, not a slow run. The reCamera guide reports a stable 30-minute combined run on its board; treat that as something to test, not a promise.
-->

---

## Guided practice: the first-run lab

1. Record revision, variant, image version, credentials source.
2. Disable `/etc/rc.local`, reboot, confirm demo gone.
3. Stock TPU smoke test (`/opt/tpu-test.sh 1`, `nn_runner_test`).
4. Transfer cvimodel, `sample_inputs/`, runner.
5. Run one frame; capture the four log lines.
6. `run_subset.sh` over 200 frames; compute `correct/200`.
7. `run_benchmark.sh` 20 warm-up + 300 runs; save log.
8. Analyze with Demo 2 (replace its illustrative log with yours).

**No board:** run Demo 1 + Demo 2, write the board plan with exact commands and expected evidence.

<!--
Speaker notes (1:11:30–1:26:00). Circulate. Board pairs follow the eight steps; host-only students complete Demo 1 and Demo 2 and write the plan. Checkpoints: every pair should show you a MODEL/INPUT/PRED block and a correct/total count; the benchmark log should have 300 timed lines. Common blockers: board not enumerating (cable/port), login credentials, rc.local demo still running, model size wrong, and float32 contract mismatch. Do not let anyone report host timings as board latency.
-->

---

## Pitfalls and misconceptions

- **“1 TOPS means milliseconds.”** It is a peak rating; memory, lowering, overhead, and revision matter (70405 = 0.5 TOPS).
- **“Preprocessing is automatic.”** Feed normalized float32; raw dropped the simulator to 94.5% on 200 images.
- **“Host accuracy guarantees board accuracy.”** Verify a held-out subset on the board.
- **“SSH is root/root.”** Board README says root/cvitek; wiki example says root/root.
- **“The stock image is benchmark-ready.”** `/etc/rc.local` runs stress-test-all.sh.
- **“Any USB-C cable works.”** Charge-only cables do not enumerate; weak supplies reboot under load.

<!--
Speaker notes (1:26:00–1:35:00). Ask students which pitfall they hit in the lab. Discuss the top three: stock demo, credentials, input contract. Reinforce that these are documentation and measurement issues, not mysterious hardware faults. If time allows, ask a student to explain why a 0.5 TOPS beta board cannot be compared directly with a 1 TOPS board. Keep the tone practical: every pitfall has a check and a fix in the checklist.
-->

---

## Wrap-up, homework, and Session 2

- Today: board and revision → flash/boot → shell → disable demo → transfer → contract → first inference → verify → measure → log.
- **Homework:** run Demo 2 on the illustrative log; record mean/P50/P95/P99/FPS; label it illustrative.
- With a board: finish the first-run checklist and bring `PRED` and `BENCH` lines.
- Without a board: write the one-page board plan with exact commands and evidence.
- **Next:** Session 2 adds a camera, preprocessing parity, postprocessing, output actions, and a latency budget.

<!--
Speaker notes (1:35:00–1:45:00). Summarise the chain in one breath. Remind students that Session 2's lab uses Demo 1 for the pipeline and Demo 2 for log analysis; the assignment asks for board evidence or a clearly labelled host-simulator + board-plan track. Preview: capture, colour order, resize, profiling, soak, and pitfalls. End with the takeaway sentence again. Take questions.
-->
