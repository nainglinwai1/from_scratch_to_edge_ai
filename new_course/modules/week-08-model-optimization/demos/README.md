# Week 8 Demos — Export, Quantize, Benchmark

These demos build the Week 8 reference pipeline for `TinyCNN` on MNIST:

```
PyTorch FP32 baseline -> ONNX export (opset 17) -> validate with onnx.checker + ONNX Runtime
  -> dynamic INT8 and static INT8 (QDQ) PTQ -> full 10k test accuracy -> latency benchmark
```

Everything runs on CPU; a GPU is optional. All artifacts are shipped already generated, so the
notebooks can be opened and read without waiting for training.

## Files

| File | What it does |
|---|---|
| `week08_support.py` | Shared helper module: `TinyCNN` (105,866 parameters), deterministic seeding, MNIST data resolution, training/checkpoint helpers, ONNX export, ONNX Runtime session/accuracy/latency helpers, and `MnistCalibrationDataReader` |
| `train_baseline.py` | Trains TinyCNN (3 epochs, Adam lr=1e-3, batch 256, seed 42), evaluates on all 10,000 test images, and saves the checkpoint with metadata |
| `week08_demo_1_export_onnx.ipynb` | Counts parameters, prints theoretical FP32/FP16/INT8 sizes, measures PyTorch accuracy, exports `tinycnn_fp32.onnx`, validates it with `onnx.checker` and ONNX Runtime, inspects operators/shapes, and compares file size with weight bytes |
| `week08_demo_2_quantization_benchmark.ipynb` | Dynamic and static (QDQ) INT8 quantization, 300-image calibration set, full 10k accuracy, latency benchmark, comparison table, JSON results and chart |
| `artifacts/` | Trained checkpoint, ONNX models, benchmark JSON and chart (see [Artifacts](#artifacts)) |

## Setup

```bash
cd modules/week-08-model-optimization
python -m pip install -r requirements.txt
```

Tested stack: Python 3.12, PyTorch 2.13.0, torchvision 0.28.0, ONNX 1.17.0, ONNX Runtime 1.20.1,
NumPy 1.26.4, Matplotlib 3.6.3 (scripts use Matplotlib's object API, which works on 3.7+ too).
No GPU is required. Install the requirements into the same Python environment as the Jupyter
kernel you open the notebooks with. If you use a dedicated environment, register it once:

```bash
python -m ipykernel install --user --name w08venv --display-name "W08 venv"
```

## Data handling

MNIST is loaded through `torchvision.datasets.MNIST` with the standard transforms
`ToTensor()` followed by `Normalize((0.1307,), (0.3081,))`. The helper resolves the data root
in this order:

1. **`W08_MNIST_ROOT`** environment variable, if set (a torchvision root that contains `MNIST/raw/`);
2. a **sibling `week5/data`** folder in the repository (searched upward from `demos/`), if it
   already contains `MNIST/raw/` — the Week 5 course data is reused without downloading;
3. **`demos/data/`**, downloaded on first use.

To point at an existing copy explicitly:

```bash
export W08_MNIST_ROOT=/path/to/week5/data
```

No absolute paths are hard-coded; if no local copy exists, only the normal torchvision MNIST
download runs (~12 MB). The test split is never used for calibration or training.

## How to run

Recommended: open Jupyter Lab from the module root and run the notebooks top to bottom.

```bash
cd modules/week-08-model-optimization
jupyter lab demos/week08_demo_1_export_onnx.ipynb
```

Run order:

1. `demos/train_baseline.py` — optional: the checkpoint is shipped. Run it to regenerate the
   checkpoint from scratch:
   ```bash
   python demos/train_baseline.py
   ```
2. `demos/week08_demo_1_export_onnx.ipynb` — loads the checkpoint (or trains it if missing),
   exports `artifacts/tinycnn_fp32.onnx`.
3. `demos/week08_demo_2_quantization_benchmark.ipynb` — exports the FP32 ONNX file itself if it
   is missing, then creates the quantized models, JSON and chart.

Headless execution (optional; uses the default `python3` kernel — pass
`--ExecutePreprocessor.kernel_name=...` if you registered a different one):

```bash
jupyter nbconvert --to notebook --execute demos/week08_demo_1_export_onnx.ipynb --inplace
jupyter nbconvert --to notebook --execute demos/week08_demo_2_quantization_benchmark.ipynb --inplace
```

The notebooks also work when opened from the module root: each one finds `demos/week08_support.py`
from the current directory or its parents.

## Expected runtime

Measured on the reference machine (Intel Core Ultra 7 255HX, 20 logical CPUs, Python 3.12, CPU
inference):

| Step | Runtime |
|---|---|
| `demos/train_baseline.py` (only if you regenerate the checkpoint) | about 1 min 20 s on CPU; slower on low-core laptops (3–5 min) |
| Demo 1 (shipped checkpoint + local MNIST) | about 10 s |
| Demo 2 | about 10–30 s (reference run: ~7–9 s) |
| Demo 1 if the checkpoint must be trained first | add ~2–3 min |

Demo 2's time is dominated by 3 × 10,000 batch-1 inferences, 3 × 1,100 latency runs, and the
calibration/quantization pass.

## Expected outputs

Verified reference run (`demos/artifacts/benchmark_results.json`), full 10,000-image MNIST test
set, ONNX Runtime 1.20.1 `CPUExecutionProvider`, batch 1, 100 warm-up + 1,000 timed runs:

| Model | File bytes | Size vs FP32 | Test accuracy | Median latency (ms) | p95 latency (ms) |
|---|---:|---:|---:|---:|---:|
| ONNX FP32 | 425,503 | 1.00× | 98.49% | 0.0394 | 0.0429 |
| ONNX dynamic INT8 | 113,843 | 3.74× smaller | 98.48% | 0.0592 | 0.0631 |
| ONNX static INT8 (QDQ) | 116,881 | 3.64× smaller | 98.44% | 0.0236 | 0.0248 |

Demo 1 also prints:

- TinyCNN parameter count **105,866**; theoretical weights: FP32 423,464 B (0.423 MB), FP16
  211,732 B, INT8 105,866 B;
- `onnx.checker.check_model: PASS`; 10 nodes, 5 operator types (`Conv` ×2, `Flatten` ×1,
  `Gemm` ×2, `MaxPool` ×2, `Relu` ×3); input `'input'` shape `[1, 1, 28, 28]`, output `'logits'`
  shape `[1, 10]`;
- max absolute logit difference PyTorch vs ONNX Runtime on one test image: **1.37 × 10⁻⁶**;
- ONNX FP32 file 425,503 B vs theoretical weights 423,464 B → +2,039 B (+0.48%) of graph/metadata.

Demo 2 also prints/writes:

- calibration: 300 training images sampled with `random.Random(42).sample(range(len(train_ds)), 300)`
  (first indices `[41905, 7296, 1639, 48598, 18024, ...]`), each shaped `(1, 1, 28, 28)` float32,
  all 10 digit classes represented (18–45 images per class);
- quantized operator lists: dynamic uses `DynamicQuantizeLinear`, `ConvInteger`, `MatMulInteger`
  plus float glue; static QDQ uses `QuantizeLinear`/`DequantizeLinear` around `Conv`/`Gemm`;
- `artifacts/benchmark_results.json` and `artifacts/benchmark_chart.png`.

**Latency is machine-dependent** — absolute milliseconds will differ on your CPU. File sizes and
accuracies are reproducible up to small differences (see the note below). The qualitative result is
the teaching point: on a desktop CPU, dynamic INT8 is slower than FP32 for this tiny model, static
INT8 is faster, and neither CPU timing predicts the LicheeRV Nano NPU.

### Note on the reference numbers

The table above is the canonical reference run and matches `instructor-guide.md`, the lessons, and
the module README. Accuracy and file sizes reproduce from the shipped checkpoint and calibration
seed; exact latency values depend on the CPU, thread settings, and load. Treat
`artifacts/benchmark_results.json` as the machine-readable record of the shipped run.

## Artifacts

| File | Size (bytes) | Description |
|---|---:|---|
| `artifacts/tinycnn_mnist_fp32.pt` | 427,943 | Trained checkpoint: `state_dict`, `arch`, `params`, `seed`, recipe, `test_accuracy`, library versions, timestamp, `dataset` (no machine-specific paths) |
| `artifacts/tinycnn_fp32.onnx` | 425,503 | FP32 export, opset 17, input `input` `(1,1,28,28)`, output `logits` `(1,10)` |
| `artifacts/tinycnn_dynamic_int8.onnx` | 113,843 | Dynamic quantization, `weight_type=QUInt8` |
| `artifacts/tinycnn_static_int8.onnx` | 116,881 | Static PTQ (QDQ), 300 train calibration images, `QUInt8` activations, `QInt8` per-channel weights |
| `artifacts/benchmark_results.json` | 2,995 | Parameters, seed, library versions, calibration metadata, latency protocol, per-model metrics, UTC timestamp |
| `artifacts/benchmark_chart.png` | 129,665 | Three-panel chart: file size, accuracy, latency (colorblind-safe palette) |

The checkpoint file stores the state dict plus metadata, so it is slightly larger than the
423,464 bytes of raw FP32 weights. All artifacts are regenerated by running `train_baseline.py` and
the two demos; re-running Demo 2 updates the timestamp and latency values in the JSON and chart.

## Notes and troubleshooting

- The `WARNING:root:Please consider to run pre-processing before quantization` lines from ONNX
  Runtime are informational; inputs are already normalized float32 `(1,1,28,28)`.
- `Invalid rank for input: input Got: 3 Expected: 4` means a calibration sample lost its batch
  dimension. `week08_support.MnistCalibrationDataReader` always yields `(1, 1, 28, 28)`.
- The exported model has a fixed batch size of 1 (intentional); passing a larger batch to ONNX
  Runtime raises `INVALID_ARGUMENT`. For this course, export and benchmark at batch 1.
- If `ModuleNotFoundError: onnxruntime` appears in Jupyter, the notebook kernel is not the
  environment where `requirements.txt` was installed. Install/register the kernel in that environment.
- The legacy `dynamo=False` exporter emits a deprecation warning on PyTorch 2.13 in the Demo 1
  export cell; the notebook silences that specific message because `dynamo=False` is the course
  convention (style guide §5).
- Session settings for the latency benchmark are ONNX Runtime defaults
  (`intra_op_num_threads=0`, sequential execution, `ORT_ENABLE_ALL`), identical for all three
  models; they are recorded in `benchmark_results.json`.

## Related

- `lessons/session-1.md`, `lessons/session-2.md` — theory and lab walkthrough
- `instructor-guide.md` §6 — demo specification, reference results, calibration design
- `exercises/` — three practice exercises with fully executed solutions
- `assignment/` — Optimization Readiness Package (the Week 9 input)
