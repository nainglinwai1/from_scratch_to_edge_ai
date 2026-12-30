# Host Simulator Starter (laptop only)

`host_sim.py` rehearses the capstone pipeline on a laptop:

```text
capture (read PNG) -> preprocess -> parity check -> load ONNX model
  -> warm-up + timed inference -> postprocess (softmax, top-3)
  -> output/action -> latency CSV log
```

> **Evidence type: HOST SIMULATION.** It runs ONNX Runtime on an FP32 ONNX
> classifier. There is no `.cvimodel`, no `cviruntime`, no camera hardware, and
> no SG2002 NPU. Do not report its timings or outputs as board measurements.

## Run

```bash
cd capstone/starter-code/host-simulator
python -m pip install -r requirements.txt
python host_sim.py
```

Optional arguments:

```bash
python host_sim.py --runs 100 --warmup 20 \
  --image samples/sample_frame_7.png \
  --model models/tinycnn_fp32.onnx \
  --out runs/host_sim_log.csv \
  --mean 0.1307 --std 0.3081 --threshold 0.90 \
  --labels 0,1,2,3,4,5,6,7,8,9
```

The script creates `runs/` on first use and writes `runs/host_sim_log.csv` with
columns `run_id, phase, latency_ms, evidence_label`; every row carries the
label `HOST-SIMULATED`.

## What it prints

| Line | Meaning |
|---|---|
| Host-simulation banner | Reminder that no board is involved |
| `sample`, `model`, `contract` | File names and the input/output tensor contract |
| `load` | Session initialisation time on the laptop (not a model-load time on the board) |
| `parity` | `max |pipeline - reference|` for preprocessing; PASS at ≤ 1e-5 |
| `timed`, `latency`, `fps` | mean/P50/P95/P99 over the timed runs and FPS = 1000 / mean latency |
| `top-3`, `action`, `OUTPUT ...` | Postprocessing result and the application decision line |

For reference, on the build machine with the shipped TinyCNN ONNX model the
script reports parity `2.384e-07`, predicted label 7 with confidence about
0.972 on the synthetic frame, and host latency around 0.02–0.03 ms per call
(about 43,000 FPS). These are **laptop** numbers from a tiny model; your
machine will differ, and they say nothing about the SG2002 NPU.

## Adapting it to your capstone

Search for `TODO(capstone)` and update:

1. **Model and labels** — point `--model` at your ONNX classifier and
   `--labels` at your class names.
2. **Input contract** — the script reads the channel count and H×W from the
   ONNX input shape. Grayscale uses `IMREAD_GRAYSCALE`; three-channel models
   convert BGR→RGB. Match your training preprocessing exactly (resize
   interpolation, crop, normalization).
3. **Confidence rule / action** — replace the `ACCEPT_LABEL` /
   `ROUTE_TO_REVIEW` rule with your application's output (label, alert, or
   actuation command).
4. **Parity** — if you change preprocessing, keep a second independent
   implementation and compare tensors numerically. A matching label is not
   proof of parity.

## Files

| File | Purpose |
|---|---|
| `host_sim.py` | The runnable starter |
| `requirements.txt` | `numpy`, `opencv-python-headless`, `onnxruntime` |
| `models/tinycnn_fp32.onnx` | Week 8 TinyCNN FP32 ONNX reference classifier (425,503 B) |
| `models/README.md` | Model provenance and contract |
| `samples/sample_frame_7.png` | Synthetic 64×64 frame (not a camera capture) |
| `samples/README.md` | Sample provenance |
