# Week 10 References — Running Inference on the LicheeRV Nano

This list supports the Week 10 module and the Week 11–12 bridge. Section (a) holds the
Sipeed LicheeRV Nano documentation and SDK; section (b) the Sophgo runtime, compiler,
and silicon references; section (c) adjacent board examples and Linux/OpenCV tooling;
section (d) benchmarking context and the companion Week 9 module. Every URL below was
opened and checked on **2026-12-30** with `curl` (or WebFetch where noted); where a page
was unreachable or empty, that is stated in the annotation rather than hidden. Vendor
docs change; when a live page and the pinned source disagree, the pinned header/source
file or the installed package is authoritative.

## (a) Sipeed LicheeRV Nano documentation and SDK

**1. Sipeed Wiki.** *LicheeRV Nano — Introduction* (2026). https://wiki.sipeed.com/hardware/en/lichee/RV_Nano/1_intro.html. Accessed 2026-12-30.
Annotation: Primary hardware source: SG2002 major core 1 GHz C906/A53 selectable, 700 MHz C906 coprocessor, 8051, 1 TOPS INT8 NPU with BF16, 2 Gbit (256 MiB) DDR3, TF/SD NAND boot, 4-lane MIPI CSI 22-pin, 2-lane MIPI DSI 31-pin, USB 2.0 OTG Type-C, E/W networking, 22.86 × 35.56 mm, Buildroot/Debian, beta 70405 limit of 0.5 TOPS, and links to datasheets/schematics/SDK resources.

**2. Sipeed Wiki.** *LicheeRV Nano — Unboxing Experience* (2026). https://wiki.sipeed.com/hardware/en/lichee/RV_Nano/2_unbox.html. Accessed 2026-12-30.
Annotation: Variants (B/E/W/WE), camera accessory model 3754, ribbon/standoff installation, and the Bluetooth note (module described as WiFi 6 / BT 5.2 with Bluetooth disabled by default until four 0201 resistors are fitted; compare the intro page's BLE 5.4 claim).

**3. Sipeed Wiki.** *LicheeRV Nano — Image Collection* (2026). https://wiki.sipeed.com/hardware/en/lichee/RV_Nano/3_images.html. Accessed 2026-12-30.
Annotation: Official-SDK images, mainline Buildroot SDK images (work in progress), and a Debian Sid image; images are xz-compressed and written with Rufus/Win32 Disk Imager/dd.

**4. Sipeed Wiki.** *LicheeRV Nano — Flashing the Image* (2026). https://wiki.sipeed.com/hardware/en/lichee/RV_Nano/4_burn_image.html. Accessed 2026-12-30.
Annotation: Flashing examples for Linux (`xzcat ... | dd of=/dev/sdX conv=sync`, with the replace-`sdX` warning) and Windows (7-Zip, Rufus, Win32 Disk Imager). Example release 20240124 / `licheervnano-20230124.img.xz`.

**5. Sipeed Wiki.** *LicheeRV Nano — Peripheral* (2026). https://wiki.sipeed.com/hardware/en/lichee/RV_Nano/5_peripheral.html. Accessed 2026-12-30.
Annotation: UART0 pins/baud (GND, A16 TX, A17 RX, 115200), USB CDC ACM and RNDIS notes, Ethernet/mDNS, WiFi setup, camera commands (`sample_vio 6`, `sensor_test`), beta 70405 camera config (`/boot/alpha`, `sensor_cfg.ini.alpha`), button/audio/I2C/ADC/LCD/GPIO notes, and disabling the boot demo. Source for the credential discrepancy (RNDIS example root/root vs board README root/cvitek).

**6. Sipeed Wiki.** *LicheeRV Nano — System Development* (2026). https://wiki.sipeed.com/hardware/en/lichee/RV_Nano/6_develop_mainline.html. Accessed 2026-12-30.
Annotation: Wiki landing page for system development. On the access date it returned HTTP 200 but its body contained only navigation (no development prose); the practical build steps come from the MMF guide (#7) and the LicheeRV-Nano-Build README (#8). Cited as a navigation entry, not as command evidence.

**7. Sipeed Wiki.** *LicheeRV Nano — MMF Development Guide* (2024, v0.1). https://wiki.sipeed.com/hardware/en/lichee/RV_Nano/8_mmf_development_guide.html. Accessed 2026-12-30.
Annotation: MMF (Multimedia Framework) overview and build steps: clone `sipeed/LicheeRV-Nano-Build`, fetch `host-tools.tar.gz`, checkout `v4.1.0-licheervnano`, `source build/cvisetup.sh`, `defconfig cv1812cp_licheerv_nano_sd`, `build_middleware`, build `sample_vio` in `middleware/v2/sample/vio`, `scp` it (root/cvitek shown), `/opt/fb_load.sh`, run on board. Warns that MMF accesses hardware directly and wrong usage can crash the system.

**8. Sipeed GitHub.** *LicheeRV-Nano-Build* (2026). https://github.com/sipeed/LicheeRV-Nano-Build and board README at https://github.com/sipeed/LicheeRV-Nano-Build/blob/v4.1.0/build/boards/cv181x/cv1812cp_licheerv_nano_sd/readme.md. Accessed 2026-12-30.
Annotation: SDK build (`defconfig sg2002_licheervnano_sd` for C906, `sg2002_licheea53nano_sd` for A53; `build_all`), vendor toolchain path and flags (`riscv64-unknown-linux-musl-gcc -mcpu=c906fdv -march=rv64imafdcv0p7xthead -mcmodel=medany -mabi=lp64d`), default SSH credentials root/cvitek, mDNS, `/etc/rc.local` clearing, `/opt/tpu-test.sh`, `/opt/nn_runner_test/run.sh`, `/opt/camera.sh`, `/opt/camera2lcd.sh`. The repo's stock overlay also contains `overlay_init`, which mounts the overlay partition on first boot. The board README does **not** name the stress-test script; that detail is verified from the release image in #22.

**20. Sipeed download share.** *LicheeRV Nano datasheet folder* (2026). http://cn.dl.sipeed.com/shareURL/LICHEE/LicheeRV_Nano/07_Datasheet. Accessed 2026-12-30.
Annotation: Sipeed download share linked from the intro page; reachable (HTTP 200) on the access date. Use for the latest board datasheet/schematic; the SG2002 TRM release (#10) is the silicon-level reference.

**22. Sipeed GitHub.** *LicheeRV-Nano-Build releases and release 20240124 stock image* (2026). https://github.com/sipeed/LicheeRV-Nano-Build/releases and https://github.com/sipeed/LicheeRV-Nano-Build/releases/download/20240124/licheervnano-20230124.img.xz. Accessed 2026-12-30.
Annotation: Release page for SD images; the 20240124 image (`licheervnano-20230124.img.xz`, 423,128,504 bytes; HTTP 200 via redirect) was inspected to verify stock-image contents: `/etc/rc.local` runs `/opt/stress-test/stress-test-all.sh &`; that script starts `/opt/wifi.sh`, `net-stress-test.sh`, `audio-stress-test.sh`, `tpu-tress-test.sh`, `/opt/fb_load.sh`, `camera2lcd.sh`, `touch.sh`, and `vendortest`; `/opt/camera.sh`, `/opt/camera2lcd.sh`, `/opt/tpu-test.sh`, `/opt/nn_runner_test/run.sh`, and `/opt/sensor_test_gc4653` are present. Use this image inspection for stock-demo/GC4653 claims; check the releases page for current images.

## (b) Sophgo runtime, compiler, and silicon

**9. Sophgo GitHub.** *cviruntime* (2026). https://github.com/sophgo/cviruntime. Accessed 2026-12-30.
Annotation: Runtime library and headers. `include/cviruntime.h` defines `CVI_MODEL_HANDLE`, `CVI_TENSOR` (name, shape, fmt, count, mem_size, sys_mem, paddr, mem_type, qscale, zero_point, pixel_format, mean, scale), `CVI_SHAPE`, `CVI_FMT`, `CVI_NN_PIXEL_FORMAT_E`, `CVI_NN_RegisterModel`, `CVI_NN_GetInputOutputTensors`, `CVI_NN_Forward`, `CVI_NN_CleanupModel`, `CVI_NN_GetModelTarget`, and the tensor helpers. `include/cvitpu_debug.h` defines `CVI_RC_SUCCESS` as 0.

**10. Sophgo GitHub.** *SG2002 TRM v1.02* (2025). https://github.com/sophgo/sophgo-doc/releases/tag/sg2002-trm-v1.02. Accessed 2026-12-30.
Annotation: Technical reference manual release with `sg2002_trm_en_v1.02.pdf` (7,865,221 bytes) and Chinese edition. Use for memory map, clock/reset, and NPU/SoC details beyond the wiki summary.

**11. Sophgo GitHub.** *TPU-MLIR — Appendix.02: CV18xx Guidance* (2026). https://github.com/sophgo/tpu-mlir/blob/master/docs/quick_start/source_en/Appx.02_cv18xx_guide.rst. Accessed 2026-12-30.
Annotation: The CV18xx compilation and runtime guide. States CV18xx supports ONNX/Caffe, BF16 and symmetric INT8, `y = (x - mean) × scale`, calibration on ~100–1000 images, `--processor cv183x` examples, `run_calibration`, `model_deploy`, runtime sample compilation, ION memory FAQ (Register allocates weights/cmdbuf; GetInputOutputTensors allocates tensors), and the `fuse_preprocess` option. `tpumlir.org` was unreachable from the build environment, so the pinned GitHub source is cited.

**12. Sophgo GitHub.** *TPU-MLIR — ONNX chapter* (2026). https://github.com/sophgo/tpu-mlir/blob/master/docs/quick_start/source_en/03_onnx.rst. Accessed 2026-12-30.
Annotation: `model_deploy` parameter table confirming `--processor` includes `cv181x` and that CV183X/CV182X/CV181X/CV180X support BF16/INT8 quantization. Source for the supported-processor and quantization-type claims.

**21. Sophgo GitHub.** *cviruntime — `samples/classifier/classifier.cpp`* (2026). https://github.com/sophgo/cviruntime/blob/master/samples/classifier/classifier.cpp. Accessed 2026-12-30.
Annotation: Official sample using Register → GetInputOutputTensors → GetTensorByName → CVI_NN_TensorPtr/QuantScale → Forward → top-k → Cleanup, checking `CVI_RC_SUCCESS`. Confirms the buffer-fill pattern and error-code check used by `demos/board/cviruntime_runner.c`.

**23. Sophgo GitHub.** *TPU-MLIR repository* (2026). https://github.com/sophgo/tpu-mlir. Accessed 2026-12-30.
Annotation: Repository root with compiler tools, docs, and installation notes. The current README emphasizes newer chips; use the CV18xx appendix (#11) and ONNX chapter (#12) for the SG2002 path rather than the top-level quick-start examples.

## (c) Adjacent board examples and host tooling

**13. Seeed Studio Wiki.** *Deploy Monocular Depth Estimation on reCamera (FastDepth, INT8)* (2026). https://wiki.seeedstudio.com/recamera_deploy_monocular_depth/. Accessed 2026-12-30.
Annotation: Worked example on a **different board** (reCamera 2002 series, SG2002/CV181x TPU). Provides the minimal cviruntime C runner pattern, cross-compile/static-link pointers (`libcviruntime-static.a`, `libcvikernel-static.a`, `libcvimath-static.a`), and real measurements: FastDepth INT8 18.38 ms mean / 18.36 P50 / 18.46 P95 / 54.4 fps; BF16 19.55 / 51.2; YOLO11n INT8 35.51 / 28.2; serial 53.90 / 18.5; 20 warm-up, 300 runs, 224×224; 30-minute soak no crashes/no drift/memory stable. Also documents the reCamera supervisor stop `sudo /etc/init.d/S93sscma-supervisor stop` and the uppercase `.JPG` toolchain pitfall. Cite only as a cross-board example, never as LicheeRV Nano data.

**14. Seeed GitHub.** *sscma-example-sg200x* (2026). https://github.com/Seeed-Studio/sscma-example-sg200x. Accessed 2026-12-30.
Annotation: Example framework for reCamera/SG200X, including the cross toolchain (`cmake/toolchain-riscv64-linux-musl-x86_64.cmake`), ReCamera-OS SDK dependency, and build/packaging flow. A second reference for build patterns; it targets reCamera, not the LicheeRV Nano image, so do not copy paths blindly.

**15. Linux Kernel Documentation.** *Linux Media Subsystem Documentation — V4L2* (2026). https://docs.kernel.org/userspace-api/media/index.html and capture example https://docs.kernel.org/userspace-api/media/v4l/capture.c.html. Accessed 2026-12-30.
Annotation: Reference for V4L2 device nodes, pixel formats, buffer queues, and the canonical capture example. Used for general capture concepts; the Sipeed pages do not document a V4L2 path on the stock LicheeRV Nano image, so V4L2 capture remains unverified there.

**16. OpenCV.** *`modules/imgcodecs/include/opencv2/imgcodecs.hpp` (4.x)* (2026). https://github.com/opencv/opencv/blob/4.x/modules/imgcodecs/include/opencv2/imgcodecs.hpp. Accessed 2026-12-30.
Annotation: Source header for `imread`/`imwrite` and the `IMREAD_*` flags, including `IMREAD_GRAYSCALE` and `IMREAD_COLOR` (BGR output convention). `docs.opencv.org` returned HTTP 403 to the build environment's fetcher, so the GitHub source header is cited; the installed OpenCV 4.6.0 in the course environment was used for the executed demos.

## (d) Benchmarking context and companion module

**17. Week 9 companion module.** *TPU-MLIR Compilation* (2026). Local path: `modules/week-09-tpu-mlir-compilation/` (course module; accessed 2026-12-30).
Annotation: The prior week's module and verified reference package supply the TinyCNN `.cvimodel` and numbers cited here: INT8 cvimodel 111,984 bytes, BF16 217,624 bytes, FP32 ONNX 425,503 bytes; TPU simulator 97.75% INT8 vs 97.80% FP32 on 2,000 MNIST test images; first 200 images 99.5% normalized vs 94.5% raw; TPU-MLIR mean 33.3285 and scale 0.012728233. The Week 9 module is now present, and its materials match the verified package as cross-checked on 2026-12-30. These are compiler/simulator results, not board measurements.

**18. Reddi, V. J., et al.** *MLPerf Inference Benchmark* (2020). arXiv:1911.02549. https://arxiv.org/abs/1911.02549. Accessed 2026-12-30.
Annotation: Describes MLPerf inference methodology: scenarios, latency/throughput metrics, and defined workloads. Supports the module's insistence on protocol, warm-up, repeated runs, and tail percentiles; not a source for any LicheeRV Nano number.

**19. MLCommons.** *MLPerf Inference: Datacenter* (2026). https://mlcommons.org/benchmarks/inference-datacenter/. Accessed 2026-12-30.
Annotation: Current benchmark landing page and rules/metrics overview. Use for general benchmarking vocabulary; the course's TinyCNN benchmark is a small educational protocol, not a compliant MLPerf submission.

---

## Note on sources not used as measurements

- No on-device LicheeRV Nano latency, accuracy, memory, or thermal measurement is
  claimed in this module: no board was attached during production.
- `sample_board_log.txt` in `demos/board/` is a synthetic teaching template and is
  labelled as such in the file and in every lesson/slide/script reference.
- All Seeed reCamera numbers are cross-board examples and are labelled “different board”.
