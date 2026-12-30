# Week 10 · Session 1 — Board bring-up and first NPU inference

| Field | Value |
|---|---|
| **Module** | Week 10 — Running Inference on the LicheeRV Nano (From Scratch to Edge AI) |
| **Session** | 1 of 2 |
| **Duration** | 105 minutes (fits a 90–120 minute slot) |
| **Audience** | University students and hobbyists who completed Weeks 1–9 |
| **Prerequisites** | Week 9 completion (TinyCNN `tinycnn_cv181x_int8.cvimodel` and calibration images), basic Linux shell/SSH, Week 8 ONNX/ORT concepts. A LicheeRV Nano and camera are needed for the full lab. |
| **Materials** | LicheeRV Nano kit (B/E/W/WE), microSD card and reader, USB-C data cable and stable power supply, optional USB-to-serial adapter; laptop with SSH and a browser; `demos/board/` runner, inputs, and log template; Session 1 slides. |
| **Learning objectives addressed** | LO1, LO2, LO3, LO4, LO5, LO7 (LO6 previewed in Session 2) |

> **Week 10 takeaway:** a model only counts as deployed when the board reproduces the host's predictions under a documented input contract, and you can show the latency distribution, memory, and thermal behaviour of that exact setup.

## Session plan

| Time | Section | Content |
|---|---|---|
| 0:00–0:05 | 1. Welcome and roadmap | Week 8 → 9 → 10 → 11/12; what “running on the board” means. |
| 0:05–0:15:30 | 2. The LicheeRV Nano hardware | Board tour, SG2002, variants, accessories, revision check; Checkpoint 1. |
| 0:15:30–0:25:30 | 3. OS image, flashing, and first boot | Image choices, writing the card, serial console, network paths. |
| 0:25:30–0:31 | 4. Network, SSH, and the stock boot demo | SSH, credentials, stock demo, smoke tests, transferring assets. |
| 0:31–0:45 | 5. Runtime contract and preprocessing | cviruntime lifecycle, tensor metadata, TinyCNN contract. |
| 0:45–0:55 | Break | — |
| 0:55–1:03:30 | 6. Building and running the runner | Cross-compile path, first run, verifying against the host. |
| 1:03:30–1:11:30 | 7. Latency, memory, and thermal measurement | Protocol, percentiles, memory lifecycle, soak basics. |
| 1:11:30–1:26 | 8. Guided practice | First-run lab with the board; host fallback with the runner template and Demo 2. |
| 1:26–1:35 | 9. Pitfalls and misconceptions | Stock demo, permissions, power, credentials, beta hardware. |
| 1:35–1:45 | 10. Wrap-up and homework | Summary, assignment preview, Session 2 preview. |

## 1. Welcome and roadmap

Week 8 produced an FP32 ONNX model and an honest laptop benchmark; Week 9 compiled it with TPU-MLIR into a symmetric-INT8 `.cvimodel` for the CV18xx (`cv181x`) family. Neither week executed an instruction on the neural processing unit (NPU) that ships on the LicheeRV Nano. This session closes that gap.

| Week | Question | Artifact |
|---|---|---|
| 8 | How do we shrink and measure a model? | `tinycnn_fp32.onnx`, calibration images, ORT metrics |
| 9 | How does the NPU compiler lower it? | `tinycnn_cv181x_int8.cvimodel` (111,984 bytes) |
| **10 (now)** | Does it run correctly and predictably on the board? | Board bring-up, runner, log, benchmark |
| 11 | How do we train a custom detector and deploy it? | Dataset, YOLO model, `.cvimodel`, camera app |
| 12 | Can you ship an application? | Capstone with demo and report |

Week 9 gives us a concrete target. On a 2,000-image MNIST test subset, the TPU simulator reported **97.75%** for the INT8 cvimodel (1,955/2,000) against **97.80%** for PyTorch FP32 (1,956/2,000): one image, or −0.05 percentage points. On the first 200 images it reported **99.5%** with normalized inputs and **94.5%** with raw 0–255 pixels. Those are simulator results, not board measurements; today we check the real board and measure latency, memory, and thermal behaviour.

## 2. The LicheeRV Nano hardware

### 2.1 Board tour

The LicheeRV Nano is a 22.86 × 35.56 mm board built around the Sophgo SG2002 system-on-chip (SoC) [1]. The Sipeed wiki lists the following specifications [1]:

| Subsystem | Specification |
|---|---|
| CPU | SG2002; major core **1 GHz RISC-V C906 or Arm Cortex-A53 (pin-selectable)**; minor core **700 MHz RISC-V C906**; low-power **8051 at 25–300 MHz** |
| NPU | **1 TOPS INT8**, supports **BF16** |
| Memory | integrated **2 Gbit (256 MByte) DDR3** — 256 MiB, vendor label “256 MB” |
| Storage | bootable from **TF card or SD NAND** (SD NAND pads under the TF card slot) |
| Video in | **4-lane MIPI CSI**, 22-pin, supports dual CSI split |
| Video out | **2-lane MIPI DSI**, 31-pin, supports 6-pin capacitive touchscreen |
| USB | 1 × **USB 2.0 OTG Type-C** |
| Wired | 100M RJ45 on the **E** suffix |
| Wireless | 2.4/5.8 GHz **WiFi 6 + BLE** on the **W** suffix |
| IO | 2 × 14-pin 2.54 mm headers (800 mil spacing) |
| OS | **Buildroot Linux / Debian** |

**1 TOPS is a peak INT8 rating**, not a latency promise: real models also pay for memory movement, lowering, and host overhead. The **256 MiB of DDR3 is shared** by Linux, runtime, weights, and activations; camera buffers and ION allocations compete for the same pool [9][11]. “256 MB” means 2 Gbit = 256 MiB = 268,435,456 bytes; the 111,984-byte cvimodel is about 0.042% of it.

### 2.2 Variants, kits, and the camera

The board is sold in four networking variants [1][2]:

| Variant | Networking | Notes |
|---|---|---|
| **B** | none | Basic system, microphone/speaker, USB-C |
| **E** | 100M RJ45 | Wired Ethernet via onboard connector |
| **W** | WiFi 6 + Bluetooth | Antenna connector; check the Bluetooth note below |
| **WE** | Ethernet + WiFi 6 + Bluetooth | Ethernet module mounts on standoffs with a ribbon cable |

Sipeed's unboxing page lists the camera accessory as **model 3754**, with a 22-pin ribbon to the board's CSI connector [2]. The 20240124 stock image also has a sensor test binary named after the GC4653 sensor [22], and the beta camera config uses `sensor_cfg.ini.alpha` [5]. Treat camera SKUs as check-your-kit: confirm the sensor and ribbon orientation; no camera was attached in this build environment, so sensor-specific capture is not claimed as verified here.

The W variant's Bluetooth has a documentation discrepancy: the intro table says BLE 5.4, while the unboxing page describes a WiFi 6 / BT 5.2 module whose Bluetooth is disabled by default until four 0201 resistors are fitted [1][2]. Do not assume Bluetooth works out of the box.

### 2.3 Revision check: 1 TOPS or 0.5 TOPS?

Sipeed's wiki states that **beta hardware revision 70405** only supports NPU operation at **0.5 TOPS**, and that running it at 1.0 TOPS “does not guarantee the stability of the board” [1]. The same page notes that WiFi on 70405 was not fully optimized and has lower speeds. A 1 TOPS revision is expected for production units; confirm the PCB revision on your board before interpreting any benchmark or accuracy result.

Practical consequences:

- Record PCB revision, variant, image version, and OS build in every report.
- Benchmark a 70405 as a **0.5 TOPS** device; do not compare its absolute latency with a 1 TOPS unit.
- On 70405, camera configuration needs the alpha config: `touch /boot/alpha`, then copy `sensor_cfg.ini.alpha` to `sensor_cfg.ini` [5]. The official path removes `/boot/alpha` and copies `sensor_cfg.ini.beta` to `sensor_cfg.ini`; the wiki naming is confusing, so copy the exact commands for your revision.

**Checkpoint 1.** A student's board silkscreen says 70405, but they ran the 1 TOPS profile. Is that a valid measurement for the report?

<details><summary>Show answer</summary>

No. Sipeed limits 70405 to 0.5 TOPS and does not guarantee stability at 1.0 TOPS [1]. The report must identify the beta 0.5 TOPS unit and not present the run as 1 TOPS; instability or slowness is evidence about the revision, not the model alone.

</details>

## 3. OS image, flashing, and first boot

### 3.1 Choosing an image

The wiki's image collection page lists three families [3]:

- **Official SDK images** — MMF samples, camera scripts, and TPU runtime; recommended because the documentation assumes it.
- **Mainline Buildroot SDK images (work in progress)** — marked WIP.
- **Debian Sid image** — Debian userland option.

Images are compressed with `xz` [3][4]. The flashing page gives release `20240124` (`licheervnano-20230124.img.xz`) as an example; check the releases page [22] for the current image.

### 3.2 Writing the card

Write the decompressed image to the microSD card with Rufus, Win32 Disk Imager, or `dd` [3][4]. The wiki's Linux example pipes `xzcat` into `dd of=/dev/sdX conv=sync` and warns you to replace `sdX` with the card's device node [4]. `dd` overwrites without confirmation, so check the node twice.

### 3.3 First boot on a serial console

UART0 uses **GND, A16 (TX), A17 (RX)** at **115200** baud [5]; the same page notes UART0 is also brought out on SBU1/SBU2 of USB-C with an adapter. The USB-C port additionally provides a USB CDC ACM serial gadget and an RNDIS network gadget [5][8]. The board README shows `picocom -b 115200 /dev/ttyACMX`, while the wiki's CDC ACM snippet shows `9600` [5][8]; match your image and try the other rate if you see garbage.

Insert the card, connect stable USB-C power, and watch the boot log. First boot can take longer while the overlay partition initializes [8]. A login prompt is the first success signal. Credentials are image-dependent: the board README lists **root / cvitek**; the wiki RNDIS example shows **root / root** [5][8]. If neither works, check the release notes or the banner over serial.

## 4. Network, SSH, and the stock boot demo

### 4.1 Three network paths

The peripheral page documents three ways to reach the board [5]:

1. **USB RNDIS.** The PC gets an IPv4 address by DHCP; the wiki's example derives the board address from the PC's address (`10.44.55.66` → `10.44.55.1`) [5]. That is an example pattern, not a universal rule; inspect the host RNDIS interface and route table.
2. **Ethernet (E/WE).** DHCP; mDNS is enabled, so `avahi-browse -art | grep lpirvnano` lists devices and `ssh root@lpirvnano-XXXX.local` uses the name [5][8]. If mDNS fails, `avahi-resolve-host-name lpirvnano-XXXX.local` gives the address [8].
3. **WiFi (W/WE).** Fit the antenna, write `/etc/wpa_supplicant.conf`, run `/opt/wifi.sh`, and append `/opt/wifi.sh` to `/etc/rc.local` to run at boot [5][8].

Confirm the path with `ssh root@<address>`, `uname -a`, and `uptime`; file transfer uses `scp`.

### 4.2 The stock boot demo — and why you must disable it

The stock image is not a quiet benchmarking platform. In the 20240124 image its `/etc/rc.local` launches `/opt/stress-test/stress-test-all.sh &`, which starts WiFi, network/audio/TPU stress, the framebuffer script, camera-to-LCD, touch, and the vendor test program [22]. The wiki documents disabling the demo by clearing `/etc/rc.local` and rebooting [5]; the board README uses `> /etc/rc.local` [8].

For a clean benchmark:

```sh
# On the board, as root. Disable the stock demo, then reboot.
> /etc/rc.local        # or: echo '#!/bin/sh' > /etc/rc.local
reboot
```

After reboot, confirm the stress/camera processes are gone. Otherwise latency includes competing camera, audio, network, and TPU work, and the camera and TPU may already be held. This mirrors a documented reCamera issue: Seeed's guide stops its stock AI stack with `sudo /etc/init.d/S93sscma-supervisor stop` [13]. Service names are board/image-specific; check what your image runs at boot.

For a vendor TPU smoke test, the SDK image ships `/opt/tpu-test.sh` (runs `cvi_tpu_demo2`) and `/opt/nn_runner_test/` with a MobileNetV2 INT8 cvimodel and `nn_runner` [8]. The board README shows `/opt/tpu-test.sh 10` and `/opt/nn_runner_test/run.sh 10`; `run.sh` calls `./nn_runner` relative to its directory, so `cd /opt/nn_runner_test && ./run.sh 1` is safest.

## 5. Runtime contract and preprocessing

### 5.1 Transferring the model and inputs

From Week 9 you should have `tinycnn_cv181x_int8.cvimodel` (111,984 bytes; BF16 217,624 bytes). Copy it and the inputs with `scp tinycnn_cv181x_int8.cvimodel root@<board>:/root/` and `scp -r sample_inputs root@<board>:/root/`.
`demos/board/make_inputs.py` converts the 200 shipped 28×28 PNGs into `frame_XXX.bin` files of **3,136 bytes** each (784 float32 values) plus a `manifest.txt` of `file label` pairs. `demos/board/sample_inputs/` already contains them; see `demos/board/README.md`.

### 5.2 The cviruntime lifecycle

`cviruntime` loads a `.cvimodel` and dispatches work to the NPU [9]. Its header defines `CVI_MODEL_HANDLE` (opaque pointer), `CVI_TENSOR` (name, shape, format, count, memory pointer, quantisation scale/zero point, pixel format, mean/scale fields), and a small function set [9]:

```c
CVI_MODEL_HANDLE model = NULL;
CVI_RC ret = CVI_NN_RegisterModel("tinycnn_cv181x_int8.cvimodel", &model);
CVI_TENSOR *inputs = NULL, *outputs = NULL;
int32_t input_num = 0, output_num = 0;
ret = CVI_NN_GetInputOutputTensors(model, &inputs, &input_num,
                                   &outputs, &output_num);
/* fill inputs[0] ... */
ret = CVI_NN_Forward(model, inputs, input_num, outputs, output_num);
/* read outputs[0] ... */
CVI_NN_CleanupModel(model);
```

The official `samples/classifier/classifier.cpp` uses the same sequence and checks `CVI_RC_SUCCESS`, which `cvitpu_debug.h` defines as `0` [21]. Seeed's reCamera FastDepth guide shows the same five calls in a minimal runner [13].

Resource facts from the TPU-MLIR CV18xx deployment FAQ [11]:

- `CVI_NN_RegisterModel` allocates ION memory for weights and command buffers.
- `CVI_NN_GetInputOutputTensors` allocates ION memory for tensor buffers and must precede `Forward`.
- `CVI_NN_CleanupModel` frees model resources once its reference count reaches zero.

Register once, fetch tensors once, and call `Forward` many times; never register or clean up per frame. `CVI_NN_CloneModel` can share weights and command buffers across models [11].

### 5.3 Tensor metadata and the TinyCNN contract

Before running, inspect `inputs[0]` and `outputs[0]`. For the Week 9 TinyCNN cvimodel, the verified **runtime** tensor contract is:

| Tensor | Runtime name | Format | Count | Runtime shape | Meaning |
|---|---|---|---:|---|---|
| input | `input` | FP32 | 784 | `[1, 1, 28, 28]` | preprocessed normalized grayscale |
| output | `logits_Gemm_f32` | FP32 | 10 | `[1, 10, 1, 1]` | raw class logits (no softmax) |

ONNX calls the output `logits` `[1, 10]`; the cvimodel runtime exposes `logits_Gemm_f32` `[1, 10, 1, 1]` (count 10, 40 bytes). The compiler is open-source TPU-MLIR [23]; Week 9's run [17] verified the contract. TPU-MLIR's preprocessing formula is `y = (x - mean) × scale`, where `scale` is a **multiplier**, not a divisor [11]. The conversion used:

```text
mean  = 0.1307 × 255 = 33.3285
scale = 1 / (0.3081 × 255) = 1 / 78.5655 = 0.012728233
```

so that a raw 0–255 grayscale pixel `p` becomes `(p - 33.3285) × 0.012728233 = (p/255 - 0.1307)/0.3081`. Worked values:

- `p = 0` → `(0 - 33.3285) × 0.012728233 = -0.42421`
- `p = 255` → `(255 - 33.3285) × 0.012728233 = 2.82149`
- The input buffer is `784 × 4 = 3,136` bytes; the output buffer is `10 × 4 = 40` bytes.

At runtime, **feed the normalized float32 tensor**, not raw 0–255 pixels: the Week 9 simulator measured 99.5% normalized versus 94.5% raw on the first 200 images [17]. Host Demo 1 shows the same direction on FP32 ORT: 99.50% correct contract, 98.00% raw, 96.00% `/255` only, 74.00% wrong statistics, 10.50% transposed, 40.50% flipped. Magnitudes differ between FP32 and INT8, but the input contract is part of the model.

> **Checkpoint 2.** Compute the normalized value for pixel 33. Is it exactly zero? What does that tell you about `mean` in pixel units?

<details><summary>Show answer</summary>

`33.3285 / 255 = 0.1307`, so zero is at about pixel 33.33, not an integer. Pixel 33 gives about `-0.0042` and pixel 34 about `+0.0085`; do not round the mean to 33 in a preprocessing script.

</details>

> **Checkpoint 3.** Why must `CVI_NN_GetInputOutputTensors` be called before `CVI_NN_Forward`, and why call `CVI_NN_CleanupModel` at the end?

<details><summary>Show answer</summary>

`GetInputOutputTensors` returns the `CVI_TENSOR` descriptors and allocates the input/output buffers that `Forward` uses; without it there is no input buffer to fill. `CleanupModel` releases the model handle and its ION allocations (weights, command buffers, tensors) so a long-running service does not leak.

</details>

## 6. Building and running the runner

### 6.1 Cross-compile or on-board compiler?

Sipeed documents **cross-compiling** with the vendor `host-tools` toolchain and copying the binary to the board [8]. The board README gives this invocation for the RISC-V C906 core [8]:

```sh
# host machine, after extracting host-tools.tar.gz
export PATH=$PWD/host-tools/gcc/riscv64-linux-musl-x86_64/bin:$PATH

riscv64-unknown-linux-musl-gcc \
  -mcpu=c906fdv -march=rv64imafdcv0p7xthead \
  -mcmodel=medany -mabi=lp64d \
  hello.c -o hello
```

A53 images use a different core/toolchain: the README lists `sg2002_licheea53nano_sd` beside `sg2002_licheervnano_sd`, while the MMF guide uses `cv1812cp_licheerv_nano_sd` [7][8]; use the name in your checkout.

The MMF guide is a useful reference for compiling against the SDK: copy the sample, run `make`, `scp` the binary, and execute it on the board [7]. For cviruntime, link the TPU SDK's cviruntime/kernel/math libraries. Seeed documents linking `libcviruntime-static.a`, `libcvikernel-static.a`, and `libcvimath-static.a` [13]; on the LicheeRV Nano the equivalents come from the TPU SDK matched to your image [1]. Filenames and paths vary by SDK package; verify them with `find`/`ls` instead of copying a path from another board.

> **Board-only status.** `demos/board/cviruntime_runner.c` was syntax-checked against Sophgo's `cviruntime.h` and exercised with a host mock only. It was **not** compiled for or run on a LicheeRV Nano here; treat the build commands as a documented starting point, not verified board output.

### 6.2 What the runner does

`cviruntime_runner.c` follows the documented lifecycle [9][13]:

1. `CVI_NN_RegisterModel`; 2. `CVI_NN_GetInputOutputTensors` and print `MODEL`/`INPUT`/`OUTPUT` metadata; 3. read `input.bin` (3,136 bytes) into `CVI_NN_TensorPtr(inputs[0])`; 4. `CVI_NN_Forward`, read 10 FP32 logits, print `PRED`; 5. with `--warmup W --runs N`, time only `CVI_NN_Forward` and print `RUN phase=timed idx=... ms=...`, plus `THERMAL`/`MEMORY` every 50 runs when readable; 6. `CVI_NN_CleanupModel`.

Besides `/proc/self/status` and a default thermal zone, it assumes no system paths; `--temp-path` overrides the zone. Thermal numbering is image-specific, so a missing `THERMAL` line means “unavailable”, not “zero”.

### 6.3 Verifying predictions against the host

A single `PRED` line is not enough. Verify a held-out subset (for example, all 200 `sample_inputs/` frames):

```sh
./run_subset.sh ./cviruntime_runner tinycnn_cv181x_int8.cvimodel \
    sample_inputs/manifest.txt predictions.log sample_inputs
```

Count `correct=1` lines and compare with the host. From Week 9: simulator 97.75% on 2,000 images versus 97.80% FP32, and 99.5% on the first 200 with normalized inputs. Report the exact board `correct/total` and list disagreements. If many frames differ, check the input contract first (`INPUT`: FP32, 784, `[1,1,28,28]`), then the transfer, then the model/image pairing.

## 7. Latency, memory, and thermal measurement

### 7.1 A defensible latency protocol

A single `Forward` is an anecdote. Use the course protocol (Week 8) and the Seeed example [13][17]:

- Warm up at least 20 runs; time at least 300 runs at batch 1.
- Time only `CVI_NN_Forward` for “inference latency”; time other stages separately for pipeline latency.
- Report mean, P50, P95, and P99; compute FPS from mean and P50 and say which you used.
- Record revision, variant, image version, toolchain, model bytes, and whether the stock demo was disabled.

**P95** is the value at or below which 95% of runs fall (not “95% are slower”). At batch 1, `FPS = 1000 / latency_ms`. Worked example (illustrative, not measured): mean 12.4 ms → 80.6 FPS; P50 12.2 ms → 82.0 FPS; P95 13.1 ms; P99 13.8 ms. Against a 30 fps period of 33.33 ms, 12.4 ms uses 37.2% of the budget and leaves 20.93 ms headroom.

Seeed's real reCamera measurements show what a TPU report looks like — a **different board**, cited as an example only [13]:

| Variant (reCamera 2002, 224×224) | Mean | P50 | P95 | FPS |
|---|---:|---:|---:|---:|
| FastDepth INT8 | 18.38 ms | 18.36 ms | 18.46 ms | 54.4 |
| FastDepth BF16 | 19.55 ms | 19.54 ms | 19.58 ms | 51.2 |
| YOLO11n detection INT8 (stock) | 35.51 ms | 35.50 ms | 35.53 ms | 28.2 |
| FastDepth + YOLO11n serial | 53.90 ms | 53.88 ms | 53.99 ms | 18.5 |

Protocol: 20 warm-up, 300 measured runs. Serial sum: `18.38 + 35.51 = 53.89` ms versus 53.90 ms measured. The guide calls the timing deterministic (its wording: P95 − P50 ≤ 0.1 ms); rounded rows give 0.10/0.04/0.03/0.11 ms (0.03–0.11 ms).

### 7.2 Memory

Track:

- **Model file size**: 111,984 bytes for the TinyCNN INT8 cvimodel (0.112 MB; 0.107 MiB).
- **Process RSS** (`VmRSS`): the runner prints it every 50 timed runs.
- **ION allocations**: weights/command buffers at `RegisterModel`, tensor buffers at `GetInputOutputTensors` [11]. The 256 MiB pool also serves camera/display buffers, so a leak or un-cleaned model shows up as pressure elsewhere.
- **Overhead vs weight bytes**: TinyCNN has 105,866 parameters, so INT8 weights are 105,866 bytes; the cvimodel is 111,984 bytes, leaving 6,118 bytes (about 5.8%) for graph/runtime metadata and quantisation bookkeeping. BF16 is 217,624 bytes, 1.94× the INT8 file.

### 7.3 Thermal and soak basics

Thermal throttling is a clock drop or latency increase as the silicon heats. It may be invisible in a 300-run burst and obvious after 30 minutes. Log temperature from a known thermal zone and compare early and late blocks. A 30-minute soak at 54.4 FPS is `54.4 × 1800 = 97,920` inferences; at 18.5 FPS it is `33,300` — enough to expose leaks or throttling [13]. If latency and temperature both rise, report both. Watch under-voltage too: an inadequate USB-C supply causes reboots under load, which look like crashes rather than slow runs.

> **Checkpoint 4.** A run reports n = 300, mean = 11.2 ms, P50 = 10.9 ms, P95 = 12.8 ms, P99 = 14.1 ms. Compute FPS from mean and P50, and decide whether the mean fits a 60 fps frame budget.

<details><summary>Show answer</summary>

`FPS_mean = 1000 / 11.2 = 89.3`; `FPS_P50 = 1000 / 10.9 = 91.7`. A 60 fps period is `1000 / 60 = 16.67` ms. The mean 11.2 ms fits with 5.47 ms left for other stages; P99 14.1 ms also fits, leaving little margin unless stages overlap. State the period and headroom, not just “it fits”.

</details>

## 8. Guided practice — the first-run lab

With a board, work in pairs through the checklist in `demos/board/README.md`:

1. Record revision, variant, image version, credentials source. 2. Disable `/etc/rc.local`, reboot, confirm the demo is gone. 3. Run the stock TPU smoke test. 4. Transfer the cvimodel, `sample_inputs/`, and the runner. 5. Run one frame; capture `MODEL`/`INPUT`/`OUTPUT`/`PRED`. 6. Run `run_subset.sh` over 200 frames; compute `correct/200`. 7. Run `run_benchmark.sh` with 20 warm-up + 300 timed runs; save the log. 8. Analyze with Demo 2 (replace its illustrative log with yours).

**Without a board** (as in this build environment): run Demo 1 to confirm the preprocessing contract and host accuracy (199/200 = 99.50%), run Demo 2 on the illustrative log, and write your board plan with exact commands and expected log lines. Do not present host timings or the illustrative log as board measurements.

## 9. Common pitfalls and misconceptions

1. **“1 TOPS means the model takes milliseconds.”** TOPS is a peak rating; latency depends on structure, lowering, memory, overhead, and revision (70405 is 0.5 TOPS) [1].
2. **“Preprocessing is automatic.”** This runtime receives normalized float32 values; raw pixels dropped the Week 9 simulator to 94.5% on the first 200 images [17].
3. **“Host accuracy guarantees board accuracy.”** Verify a held-out subset; the simulator was within 0.05 pp, but board/runtime differences must be measured.
4. **“SSH is always root/root.”** The board README says root/cvitek; the wiki RNDIS example says root/root [5][8].
5. **“The stock image is benchmark-ready.”** `/etc/rc.local` starts stress-test-all.sh [22]. Disable it.
6. **“Beta 70405 WiFi is fine.”** Sipeed says beta WiFi is not fully optimized and is slower [1].
7. **“Any USB-C cable will do.”** Charge-only cables do not enumerate data; weak supplies cause reboots under load [5][8].
8. **“Short runs reveal thermal issues.”** They can hide throttling; a soak and temperature trace are the evidence [13].

## 10. Summary, homework, and preview

Today's chain: confirm board and revision → flash and boot → get a shell → disable the stock demo → transfer model and inputs → check metadata and preprocessing → run one frame and compare with the host → measure with warm-up and repeated runs → log latency, memory, and thermal behaviour.

**Homework before Session 2**

- Read `demos/board/README.md` and run Demo 2 on `demos/board/sample_board_log.txt`; record mean/P50/P95/P99/FPS, labelled illustrative.
- With a board: complete the first-run checklist and bring your `PRED` and `BENCH` lines.
- Without a board: write a one-page board plan with exact commands and evidence.
- Preview: Session 2 connects a camera to this runner and asks where the milliseconds go.
