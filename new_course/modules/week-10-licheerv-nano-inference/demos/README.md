# Week 10 demos

Two host-executed notebooks and a board-side runner package for **Week 10 — Running
Inference on the LicheeRV Nano**.

> **Status:** both notebooks were executed top-to-bottom with the course environment
> (Python 3.12, NumPy 1.26.4, OpenCV 4.6.0, ONNX Runtime 1.20.1, Matplotlib 3.10.9).
> The files in `board/` are **board-only**; no LicheeRV Nano was attached in this build
> environment. Their host-side helper pieces and syntax were checked as described in
> `board/README.md`, but no on-device latency or accuracy is claimed here.

## Files

| Path | What it is |
|---|---|
| `week10_demo_1_camera_to_npu_pipeline.ipynb` | **Executed host demo.** Simulated camera capture → crop/colour/resize/normalize → ONNX Runtime inference → top-k → JSONL output; parity and failure variants; host stage timing. |
| `week10_demo_2_benchmark_log_analysis.ipynb` | **Executed host demo.** Parses the illustrative board log; computes mean/P50/P95/P99/FPS; 30/60 fps budget; plots distribution and thermal drift; reproduces the cited reCamera table. |
| `week10_support.py` | Shared host helpers: frame loading, preprocessing, camera simulation, softmax/top-k, log parsing, statistics. |
| `artifacts/tinycnn_fp32.onnx` | Week 8 FP32 ONNX export (425,503 bytes, opset 17, input `input` `[1,1,28,28]`, output `logits` `[1,10]`). |
| `artifacts/tinycnn_cv181x_int8.cvimodel` | Week 9 verified INT8 cvimodel (111,984 bytes) for the board lab. |
| `artifacts/tinycnn_cv181x_int8_tensor_info.txt` | Week 9 tensor_info dump for reference (internal layer table; runtime contract: input `input` FP32 `[1,1,28,28]`, output `logits_Gemm_f32` FP32 `[1,10,1,1]`; ONNX output is `logits` `[1,10]`). |
| `artifacts/sample_frames/` | 200 MNIST test PNGs (indices 0–199) and `labels.csv` (`frame,label,mnist_test_index`). |
| `artifacts/demo1_*.png`, `demo1_*.json*` | Demo 1 figures, per-frame JSONL log, and results JSON. |
| `artifacts/demo2_*.png`, `demo2_results.json` | Demo 2 figures and results JSON. |
| `board/` | Board-only C runner, input converter, shell harnesses, 200 raw inputs, illustrative log. See `board/README.md`. |

## How to run

```bash
cd modules/week-10-licheerv-nano-inference
python -m pip install -r requirements.txt
jupyter lab demos/week10_demo_1_camera_to_npu_pipeline.ipynb
```

Run notebooks from `demos/` (or the module root); both locate `week10_support.py` and
`artifacts/` relative to the notebook. No downloads are required. Runtime: about
10–20 s for Demo 1 and about 5 s for Demo 2 on a laptop CPU.

## Verified host results (reference run)

**Demo 1** (`artifacts/demo1_results.json`), 200 MNIST test frames, FP32 ONNX Runtime on
the build laptop:

| Check | Result |
|---|---|
| Camera-path parity vs direct 28×28 normalization | max abs diff **0.0** (all 200 frames) |
| Correct contract accuracy | **199/200 = 99.50%** |
| Raw 0–255 | 196/200 = 98.00% |
| Divide by 255 only | 192/200 = 96.00% |
| Wrong stats (0.5, 0.5) | 148/200 = 74.00% |
| Transpose H and W | 21/200 = 10.50% |
| Horizontal flip | 81/200 = 40.50% |
| Host stage timing (simulator) | total ≈ 0.095 ms P50 (mean 0.195 ms with spikes; laptop CPU; **NOT** board latency) |

The host timings are machine-dependent and are not a LicheeRV Nano measurement. The
accuracy and parity results are reproducible from the shipped 200 frames and ONNX model
on any machine with the tested stack.

**Demo 2** (`artifacts/demo2_results.json`), parsing the **illustrative template**
`board/sample_board_log.txt` (synthetic, not board data):

| Metric | Value |
|---|---:|
| Protocol | 20 warm-up + 300 timed runs, batch 1 |
| Mean / P50 / P95 / P99 | 2.801 / 2.782 / 2.963 / 3.435 ms |
| FPS from mean / P50 | 357.0 / 359.4 |
| 30 fps budget | 33.33 ms; mean uses 8.4%; P95 fits |
| Block means (100 each) | 2.748 → 2.784 → 2.872 ms (+4.51%) |
| Temperature | 41.6 → 57.4 °C (+15.8 °C); drift flag true |
| RSS | 18,252 → 18,312 kB (+60 kB) |
| Predictions (illustrative) | 9/10 |

The notebook also reproduces the **cited Seeed reCamera FastDepth** table (different
board: reCamera 2002, SG2002/CV181x): INT8 18.38 ms mean / 18.46 ms P95 / 54.4 fps;
BF16 19.55 ms / 51.2 fps; YOLO11n 35.51 ms / 28.2 fps; serial 53.90 ms / 18.5 fps;
30-minute soak with no drift per the guide. Those are not LicheeRV Nano results.

## Host simulator vs board

| Question | Host Demo 1 / 2 | Board (`board/`) |
|---|---|---|
| Preprocessing contract and parity | Yes | Must be checked on board |
| Prediction correctness | FP32 ONNX | INT8 cvimodel on NPU |
| Latency / FPS | Laptop simulator only | Measured by `cviruntime_runner` |
| Memory / ION / thermal / soak | No | Yes |
| Camera driver / sensor behaviour | Simulated | Vendor MMF or verified path |

## Cleanup

Remove `__pycache__` and `.ipynb_checkpoints` before archiving. Do not commit the
`shared/` tree or other modules from this folder.
