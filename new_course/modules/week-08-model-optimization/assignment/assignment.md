# Week 8 Assignment — Optimization Readiness Package

**Course:** From Scratch to Edge AI (12 weeks)
**Week:** 8 of 12
**Points:** 20
**Work mode:** Individual
**Estimated time:** 2–3 hours
**Due:** Before Week 9, Session 1
**Submission:** One zip containing the `export/` folder

---

## 1. Purpose

The purpose of this assignment is to produce a small, reproducible package that
prepares your image classifier for the Week 9 INT8 (8-bit integer) NPU (neural
processing unit) pipeline, and that gives you evidence to defend its accuracy, size,
and latency
trade-offs. You will export a trained PyTorch classifier to ONNX (Open Neural Network
Exchange), validate it, build a calibration set from the training split, create
dynamic and static INT8 versions, and benchmark all three formats fairly.

This is the same workflow you practiced in the Week 8 lab, applied to your own
checkpoint. The package is not a one-off exercise: in Week 9, TPU-MLIR will take the
ONNX graph and calibration data and compile them to a `.cvimodel` for the SG2002 NPU
on the LicheeRV Nano. A clean package this week saves debugging time next week.

## 2. Scenario

You are preparing the vision model for the LicheeRV Nano final project. The board has
an SG2002 system on chip (SoC) with a 1 TOPS (one trillion operations per second)
INT8 NPU and 256 MiB of memory (vendor label "256 MB") shared with Linux. The deployment path is:

```text
PyTorch → ONNX → (TPU-MLIR lowering) → INT8 calibration → .cvimodel → cviruntime
```

Your Week 8 job is to create the inputs and the evidence for the first half of that
path:

- a 32-bit floating-point (FP32) ONNX graph that is numerically equivalent to your
  PyTorch model;
- a representative calibration set sampled from the training split;
- dynamic and static INT8 quantization results, measured against FP32;
- a fair benchmark of accuracy, file size, and latency;
- a short report that interprets the trade-offs and states how ready the model is
  for INT8 NPU compilation.

**Choose one model and use it throughout the package:**

- **Preferred:** your Week 6 CIFAR-10 convolutional neural network (CNN)
  (`CIFAR10CNN`, 666,538 parameters, 32×32 RGB input, 10 classes). Use the checkpoint
  you trained in Week 6 (`cifar10_cnn.pth`).
- **Fallback:** if you no longer have a Week 6 checkpoint, use the Week 8 TinyCNN
  baseline (105,866 parameters, 28×28 grayscale MNIST input, 10 classes). Use
  `demos/artifacts/tinycnn_mnist_fp32.pt`; if it is missing, run
  `python demos/train_baseline.py` (3 epochs, Adam, seed 42) to recreate it. The
  `TinyCNN` class and loaders live in `demos/week08_support.py`; follow Demo 1 for the
  checkpoint format.

State which model you used in `model_card.md`, `metrics.json`, and the report. Do
not switch models halfway through. Grading does not favor one model over the other;
consistency and honest measurement matter. Your checkpoint's accuracy may differ from
any figure in the Week 6 or Week 8 materials; report what you measure.

## 3. Learning objectives assessed

| LO | How this assignment assesses it |
|---|---|
| **LO1** | Report `params`; compare theoretical weight bytes (`params × bytes/param`) with measured ONNX file sizes and explain the overhead. |
| **LO2** | Use a defensible latency protocol (warm-up, repeated runs, batch 1, median and p95) and interpret what the numbers do and do not show. |
| **LO3** | Discuss the size–accuracy–latency trade-off and relate quantization to one other Week 8 lever (pruning, knowledge distillation, or input-resolution reduction). |
| **LO4** | Build a representative 200-image calibration set from the training split and explain its design. |
| **LO5** | Apply dynamic and static INT8 quantization and justify the method choice for an INT8 NPU. |
| **LO6** | Export a PyTorch classifier to ONNX, verify numerical equivalence, and document the graph interface. |
| **LO7** | Measure accuracy, file size, and latency for FP32, dynamic INT8, and static INT8 under the same conditions. |
| **LO8** | Deliver a reproducible `export/` folder that can feed the Week 9 TPU-MLIR pipeline. |

## 4. What you will submit

Create the following folder and files. Names matter: the grader will look for these
paths.

```text
export/
├── model.onnx                     # FP32 export, opset 17, batch 1
├── model_dynamic_int8.onnx        # output of quantize_dynamic
├── model_static_int8.onnx         # output of quantize_static
├── baseline.pt                    # checkpoint used (or a documented reference)
├── model_card.md                  # model description and interface
├── calibration/
│   ├── images/                    # 200 raw training images (PNG) for Week 9 TPU-MLIR
│   ├── calibration.npz            # the same 200 images preprocessed, for ORT calibration
│   ├── calibration_indices.json   # seed, split, count, indices
│   └── README.md                  # short note on representativeness
├── benchmark.py                   # or benchmark.ipynb
├── metrics.json                   # all measured numbers
└── report.md                      # 400–600 word analysis (includes Tools used)
```

If `benchmark.py` or `benchmark.ipynb` imports your model class from another file
(for example, the Week 6 `CIFAR10CNN` definition), copy that file into `export/`
(e.g., `export/model.py`) or paste the class definition into the script/notebook so
the package is self-contained.

### Required content by file

| File | Required content |
|---|---|
| `model.onnx` | FP32 export of the chosen model; opset 17; batch 1; input shape `(1, C, H, W)`; input/output names (use `input` and `logits`, or document your names). |
| `model_dynamic_int8.onnx` | Output of `quantize_dynamic` on `model.onnx`. |
| `model_static_int8.onnx` | Output of `quantize_static` on `model.onnx` with QDQ (QuantizeLinear → DequantizeLinear), `activation_type=QuantType.QUInt8`, `weight_type=QuantType.QInt8`, `per_channel=True`. |
| `baseline.pt` | Copy of the PyTorch checkpoint you used. A copy is preferred so the package is self-contained; if you must reference an external path instead, explain where the checkpoint is and why in `model_card.md`. |
| `model_card.md` | Architecture (layers or summary), parameter count, input shape and layout (NCHW: batch, channels, height, width), preprocessing (color order, resize, scaling, normalization mean/std), test accuracy, class list, ONNX input/output names, opset, and model source/checkpoint keys. |
| `calibration/` | 200 training-split images in **two matching forms**: (1) `calibration/images/` with 200 individual raw (unnormalized) PNG files, e.g. `0000.png`–`0199.png`, for the Week 9 TPU-MLIR image-folder calibration; and (2) `calibration/calibration.npz` with the same 200 images preprocessed exactly as inference (`images` array of shape `(200, C, H, W)` float32, plus `indices`), for the ONNX Runtime reader in Step 4. Row `k` of the `.npz` corresponds to `images/{k:04d}.png`. |
| `calibration_indices.json` | `seed`, `split` (`"train"`), `count` (200), and the 200 indices used. |
| `calibration/README.md` | A short note (4–6 sentences) explaining why these images are representative, why the test split is not used, and how preprocessing matches inference. |
| `benchmark.py` or `benchmark.ipynb` | Reproduces the measurements (or at least the evaluation and benchmark steps) from documented commands; uses a fixed seed for any sampling; evaluates the full test split; benchmarks with the stated protocol. If a notebook, run it top to bottom and leave the outputs in the file. |
| `metrics.json` | Valid JSON containing the fields shown in Section 6, Step 7: params, ONNX FP32/dynamic INT8/static INT8 file sizes, test accuracy for each, latency protocol (warm-up, runs, batch, device, threads), and median and p95 latency for each. |
| `report.md` | 400–600 words (excluding the results table, headings, and code), with the five analysis sections listed in Section 6, Step 8, plus the short "Tools used" disclosure. |

### There is no single "correct" benchmark number

> **Measure on your own machine.** Your accuracy depends on your checkpoint, your
> calibration sample, and the quantization settings. Your latency depends on your
> central processing unit (CPU), thread settings, software versions, and background
> load. Do not copy the reference
> TinyCNN numbers from the demos or from the instructor guide into your package. You
> are graded on a fair, documented method, internal consistency, and interpretation of
> your own measurements.

## 5. Before you start

- **Environment.** Use the Week 8 environment: Python 3.12, PyTorch 2.x, ONNX 1.17,
  ONNX Runtime 1.20, NumPy 1.26 (the module's verified stack). A CPU is sufficient.
- **Terminology.** INT8 = 8-bit integer; uint8 = unsigned 8-bit integer; FP32 =
  32-bit floating point; NPU = neural processing unit; ONNX = Open Neural Network
  Exchange; QDQ = QuantizeLinear → DequantizeLinear; NCHW = batch, channels, height,
  width.
- **Working directory.** Run commands from your project folder so the relative paths
  below work. Do not hard-code absolute paths in the submitted code.
- **Directory setup.** Create `export/calibration/` before writing files:

  ```bash
  mkdir -p export/calibration
  ```

- **Dataset path.** The examples use `root="data"`. Point `root` at the CIFAR-10 folder
  you already have (Week 6 used `data/`), or let torchvision download it once.
- **Time plan.** The steps below take about 2 hours 45 minutes in total, including
  writing the report. Read through the whole brief before starting.

## 6. Step-by-step task list

Suggested timing is shown in the table.

| Step | Task | Time |
|---|---|---:|
| 1 | Set up and confirm the baseline | 10 min |
| 2 | Export to ONNX and validate equivalence | 30 min |
| 3 | Build the 200-image calibration set | 15 min |
| 4 | Quantize: dynamic and static INT8 | 20 min |
| 5 | Evaluate accuracy on the held-out test split | 25 min |
| 6 | Benchmark latency | 20 min |
| 7 | Write `metrics.json` and `model_card.md` | 15 min |
| 8 | Write `report.md` | 20 min |
| 9 | Self-check and package | 10 min |

### Step 1 — Set up and confirm the baseline (10 min)

Check the environment and create the deliverable folders.

```bash
python -c "import torch, onnx, onnxruntime, numpy; print('torch', torch.__version__, '| onnx', onnx.__version__, '| onnxruntime', onnxruntime.__version__, '| numpy', numpy.__version__)"
mkdir -p export/calibration
```

Copy your checkpoint to `export/baseline.pt`:

```bash
cp path/to/cifar10_cnn.pth export/baseline.pt
```

The Week 6 checkpoint is a dictionary with keys such as `model_state_dict`,
`class_names`, `test_accuracy`, `epochs`, and `normalization`. Inspect it:

```python
import torch

ckpt = torch.load("export/baseline.pt", map_location="cpu", weights_only=True)
print(ckpt.keys())
print("stored test accuracy:", ckpt.get("test_accuracy"))
```

If you use the TinyCNN fallback, follow Demo 1 or `week08_support.py` for the
checkpoint format; copy the same way. Confirm the parameter count (666,538 for
CIFAR10CNN; 105,866 for TinyCNN) and record it for `metrics.json`.

### Step 2 — Export to ONNX and validate equivalence (30 min)

Load the model in evaluation mode and export with opset 17, batch 1, and explicit
names. This follows the Week 8 demo API.

```python
import torch

# CIFAR10CNN path (Week 6). For the TinyCNN fallback, replace these three lines
# with: model, ckpt = load_checkpoint("export/baseline.pt")
# (load_checkpoint is in week08_support.py; Demo 1 shows the import.)
model = CIFAR10CNN(num_classes=10)
ckpt = torch.load("export/baseline.pt", map_location="cpu", weights_only=True)
model.load_state_dict(ckpt["model_state_dict"])
model = model.to("cpu").eval()

dummy = torch.randn(1, 3, 32, 32)  # TinyCNN: torch.randn(1, 1, 28, 28)
with torch.no_grad():
    torch.onnx.export(
        model,
        dummy,
        "export/model.onnx",
        opset_version=17,
        dynamo=False,
        input_names=["input"],
        output_names=["logits"],
    )
```

Why these settings: `.eval()` turns off dropout and uses inference behavior; batch 1
matches the deployment and benchmark convention; `opset_version=17` is the course
target; explicit names make the graph easy to inspect and feed to ONNX Runtime.

Validate the file and inspect its interface:

```python
import onnx
import onnxruntime as ort
import numpy as np

onnx_model = onnx.load("export/model.onnx")
onnx.checker.check_model(onnx_model)
print("opset:", [(o.domain, o.version) for o in onnx_model.opset_import])

sess = ort.InferenceSession("export/model.onnx", providers=["CPUExecutionProvider"])
print("input:", sess.get_inputs()[0].name, sess.get_inputs()[0].shape)
print("output:", sess.get_outputs()[0].name, sess.get_outputs()[0].shape)
print("operators:", sorted({n.op_type for n in onnx_model.graph.node}))
```

Compare PyTorch and ONNX outputs on the same batch-1 input:

```python
x = torch.randn(1, 3, 32, 32)  # or one fixed test image, preprocessed as at inference
with torch.no_grad():
    pt_logits = model(x).cpu().numpy()
onnx_logits = sess.run(["logits"], {"input": x.cpu().numpy()})[0]
print("max abs diff:", float(np.max(np.abs(pt_logits - onnx_logits))))
```

The reference TinyCNN demo reports a maximum absolute difference of about
`1.4e-6`. Your CIFAR-10 value will differ, but it should be small (FP32 numerical
reordering alone produces a small difference). A large difference (for example,
greater than `1e-4`) usually means the model was in train mode, the preprocessing
differed, the input name or dtype was wrong, or the weights did not load correctly.
Record the value and the input you used in `model_card.md` and the report.

### Step 3 — Build the 200-image calibration set (15 min)

Sample 200 images from the **training split**, 20 per class, with a fixed seed. Use
the evaluation preprocessing (no random crop or horizontal flip), because calibration
must see the same input distribution as inference.

```python
import json
import numpy as np
import torch
from torchvision import datasets, transforms

CIFAR_MEAN = (0.4914, 0.4822, 0.4465)
CIFAR_STD = (0.2470, 0.2435, 0.2616)
eval_tf = transforms.Compose([
    transforms.Resize((32, 32)),
    transforms.ToTensor(),
    transforms.Normalize(mean=CIFAR_MEAN, std=CIFAR_STD),
])

train_set = datasets.CIFAR10(root="data", train=True, download=True, transform=eval_tf)
rng = np.random.default_rng(42)
targets = np.asarray(train_set.targets)
indices = []
for c in range(10):
    class_indices = np.where(targets == c)[0]
    indices.extend(rng.choice(class_indices, size=20, replace=False).tolist())
indices = sorted(int(i) for i in indices)

images = np.stack([train_set[i][0].numpy() for i in indices]).astype(np.float32)
np.savez_compressed("export/calibration/calibration.npz", images=images, indices=np.asarray(indices))

# Save the same 200 images as RAW (unnormalized) PNG files for Week 9 TPU-MLIR
# calibration. train_set.data holds the original uint8 HWC RGB arrays.
from pathlib import Path
from PIL import Image

image_dir = Path("export/calibration/images")
image_dir.mkdir(parents=True, exist_ok=True)
raw_images = train_set.data[indices]          # (200, 32, 32, 3) uint8
for k, arr in enumerate(raw_images):
    Image.fromarray(arr).save(image_dir / f"{k:04d}.png")

with open("export/calibration/calibration_indices.json", "w") as f:
    json.dump({"seed": 42, "split": "train", "count": 200, "indices": indices}, f, indent=2)
print(images.shape, images.dtype)  # expected (200, 3, 32, 32) float32
print(len(list(image_dir.glob("*.png"))), "raw PNG files")  # expected 200
```

`export/calibration/calibration.npz` holds the **preprocessed** tensors used by the
ONNX Runtime reader in Step 4. `export/calibration/images/` holds the **same 200
images, raw and unnormalized**, as individual PNG files; row `k` of the `.npz`
matches `images/{k:04d}.png`. Week 9's TPU-MLIR calibration takes an image folder
and applies the model's preprocessing itself, so both forms are required.

The CIFAR-10 training split has 50,000 images; the test split has 10,000 and stays
held out. The Week 6 validation subset is part of the original training split and may
be used, but the 10,000-image test split must never be used for calibration.

**TinyCNN fallback:** use the MNIST training split and the preprocessing from
`week08_support.py`; sample 20 images per digit (200 total) and expect `.npz` shape
`(200, 1, 28, 28)`. Also save the same 200 raw 28×28 grayscale images as PNG files in
`calibration/images/` (for example, `Image.fromarray(raw_uint8, mode="L")` where `raw_uint8` is the `(28, 28)` uint8 array; if your array is stored as `(1, 28, 28)`, use `raw_uint8[0]` first).

Write `calibration/README.md` in 4–6 sentences. Explain why these images represent
the deployment distribution, why the test split is excluded, why the preprocessing
matches inference, and how the recorded seed/indices make the sample reproducible.
The assignment specifies 200 images (the demo uses 300 for TinyCNN); both are within
the 100–500 range recommended in the guide.

### Step 4 — Quantize: dynamic and static INT8 (20 min)

Implement a calibration reader and call the ONNX Runtime quantizers. Use the same
settings as the demo: dynamic weights with `QuantType.QUInt8`; static QDQ
(QuantizeLinear → DequantizeLinear) with uint8 activations, int8 weights, and
per-channel weights.

```python
import numpy as np
from onnxruntime.quantization import (
    CalibrationDataReader,
    QuantFormat,
    QuantType,
    quantize_dynamic,
    quantize_static,
)

class ArrayCalibrationReader(CalibrationDataReader):
    def __init__(self, images, input_name="input"):
        self._images = images
        self._input_name = input_name
        self._iter = iter(images)

    def get_next(self):
        x = next(self._iter, None)
        if x is None:
            return None
        x = np.asarray(x)
        if x.ndim == 3:          # stored (C, H, W) -> model expects (1, C, H, W)
            x = x[None, ...]
        return {self._input_name: x}

    def rewind(self):
        self._iter = iter(self._images)

quantize_dynamic(
    model_input="export/model.onnx",
    model_output="export/model_dynamic_int8.onnx",
    weight_type=QuantType.QUInt8,
)

images = np.load("export/calibration/calibration.npz")["images"]
reader = ArrayCalibrationReader(images, input_name="input")
quantize_static(
    model_input="export/model.onnx",
    model_output="export/model_static_int8.onnx",
    calibration_data_reader=reader,
    quant_format=QuantFormat.QDQ,
    activation_type=QuantType.QUInt8,
    weight_type=QuantType.QInt8,
    per_channel=True,
)
```

The stored `.npz` rows have shape `(C, H, W)`; `get_next()` adds the batch axis so each
calibration item has shape `(1, C, H, W)`, which the batch-1 exported model expects.
If you see an "Invalid rank for input" error, a batch dimension is missing.
The base class requires only `get_next()`; `rewind()` is an optional convenience if you reuse the reader.

**TinyCNN fallback:** `week08_support.py` provides `sample_calibration_indices`,
`make_calibration_tensors`, and `MnistCalibrationDataReader` for the 28×28
single-channel model; the reader yields `(1, 1, 28, 28)`. `sample_calibration_indices`
samples uniformly, so check class coverage or build a 20-per-digit selection yourself.
You may reuse the helpers or adapt the `ArrayCalibrationReader` above. The assignment
still requires 200 images from the training split.

Record the three file sizes in bytes:

```python
from pathlib import Path
for name in ["model.onnx", "model_dynamic_int8.onnx", "model_static_int8.onnx"]:
    print(name, Path("export", name).stat().st_size, "bytes")
```

Measured ONNX file sizes include graph metadata and some non-quantized tensors, so
they are larger than the theoretical weight bytes and do not shrink by exactly 4×.
That is expected; comment on it in the report.

### Step 5 — Evaluate accuracy on the held-out test split (25 min)

Evaluate all three ONNX models on the full test split with batch 1, using the same
evaluation preprocessing as the calibration set.

```python
from torchvision import datasets, transforms

test_tf = transforms.Compose([
    transforms.Resize((32, 32)),
    transforms.ToTensor(),
    transforms.Normalize(mean=CIFAR_MEAN, std=CIFAR_STD),
])
test_set = datasets.CIFAR10(root="data", train=False, download=True, transform=test_tf)

def onnx_accuracy(model_path, input_name, output_name, dataset):
    sess = ort.InferenceSession(model_path, providers=["CPUExecutionProvider"])
    correct = 0
    for i in range(len(dataset)):
        x, y = dataset[i]
        batch = x.unsqueeze(0).numpy().astype(np.float32)
        logits = sess.run([output_name], {input_name: batch})[0]
        correct += int(int(np.argmax(logits, axis=1)[0]) == int(y))
    return correct / len(dataset)

for path in ["export/model.onnx", "export/model_dynamic_int8.onnx", "export/model_static_int8.onnx"]:
    print(path, onnx_accuracy(path, "input", "logits", test_set))
```

This is 10,000 images per model at batch 1, so it can take a few minutes; print
progress if you like, but keep the protocol. As a sanity check, evaluate the PyTorch
FP32 model on the same test set (a DataLoader with batch 256 is fine); its accuracy
should match ONNX FP32 within rounding. A mismatch suggests a preprocessing or export
problem.

**TinyCNN fallback:** use `get_mnist_datasets()` from `week08_support.py`; its test
split is the 10,000-image MNIST test set. The module's `evaluate_onnx_accuracy`
helper implements the same batch-1 evaluation and returns a fraction in `[0, 1]`.

Record accuracy as a fraction in `metrics.json` and as a percentage with two decimals
in the report. Compute the accuracy delta against the FP32 baseline in **percentage
points**: `delta_pp = (accuracy_model - accuracy_baseline) × 100` when accuracies are
fractions. For example, 80.00% → 79.25% is `-0.75 pp`, not `-0.75%`. State whether
the baseline is ONNX FP32 or PyTorch FP32; the two should agree.

### Step 6 — Benchmark latency (20 min)

Use one fixed batch-1 input for all three models, the same machine, and the same
thread settings. Warm up at least 20 runs and time at least 200 runs; the reference
demo uses 100 warm-up and 1,000 timed runs. Report the median and p95.

```python
import time
import numpy as np
import onnxruntime as ort

def make_session(path, threads=1):
    opts = ort.SessionOptions()
    opts.intra_op_num_threads = threads
    opts.inter_op_num_threads = threads
    return ort.InferenceSession(path, sess_options=opts, providers=["CPUExecutionProvider"])

def benchmark(session, input_name, output_name, sample, warmup=100, runs=1000):
    for _ in range(warmup):
        session.run([output_name], {input_name: sample})
    times = np.empty(runs, dtype=np.float64)
    for i in range(runs):
        t0 = time.perf_counter()
        session.run([output_name], {input_name: sample})
        times[i] = (time.perf_counter() - t0) * 1000.0
    return {
        "warmup_runs": warmup,
        "timed_runs": runs,
        "median_ms": float(np.median(times)),
        "p95_ms": float(np.percentile(times, 95)),
    }

x, _ = test_set[0]
sample = x.unsqueeze(0).numpy().astype(np.float32)  # one fixed test image, batch 1
for path in ["export/model.onnx", "export/model_dynamic_int8.onnx", "export/model_static_int8.onnx"]:
    sess = make_session(path, threads=1)
    print(path, benchmark(sess, "input", "logits", sample))
```

Record `device` (e.g., "CPU"), provider ("CPUExecutionProvider"), CPU model/OS, and
the intra-op/inter-op thread counts. Use the same thread setting for every model. The
timer wraps the model call only; image loading and preprocessing are excluded, so say
so in the report. If dynamic INT8 turns out slower than FP32 on your CPU, that is a
valid result: report it and explain it rather than changing the protocol to get a
preferred ranking. The course reference run shows exactly this behavior for a small
model on a desktop CPU.

**TinyCNN fallback:** `week08_support.py` provides `make_ort_session`,
`evaluate_onnx_accuracy`, and `benchmark_latency`, which implement the same protocol
for the 28×28 single-channel model; reuse or adapt them and record the settings you
used.

### Step 7 — Write `metrics.json` and `model_card.md` (15 min)

`metrics.json` must be valid JSON and contain every required field with a measured
value. The skeleton below shows the schema; replace every `null` with a number. For
the TinyCNN fallback, change `name`, `params`, `input_shape`, and the test-set
metadata.

```json
{
  "model": {
    "name": "CIFAR10CNN",
    "params": 666538,
    "input_shape": [1, 3, 32, 32],
    "input_name": "input",
    "output_name": "logits",
    "num_classes": 10,
    "source_checkpoint": "baseline.pt"
  },
  "test_set": {
    "name": "CIFAR-10 test",
    "num_images": 10000
  },
  "models": {
    "onnx_fp32": {
      "file": "model.onnx",
      "size_bytes": null,
      "test_accuracy": null,
      "latency_ms": {"median": null, "p95": null}
    },
    "dynamic_int8": {
      "file": "model_dynamic_int8.onnx",
      "size_bytes": null,
      "test_accuracy": null,
      "latency_ms": {"median": null, "p95": null}
    },
    "static_int8": {
      "file": "model_static_int8.onnx",
      "size_bytes": null,
      "test_accuracy": null,
      "latency_ms": {"median": null, "p95": null}
    }
  },
  "latency_protocol": {
    "warmup_runs": null,
    "timed_runs": null,
    "batch_size": 1,
    "device": null,
    "provider": "CPUExecutionProvider",
    "intra_op_threads": null,
    "inter_op_threads": null,
    "machine": null
  },
  "calibration": {"seed": 42, "num_images": 200, "split": "train"}
}
```

Notes on the schema:

- `test_accuracy` is a fraction between 0 and 1 (for example, `0.7766` for 77.66%).
- `size_bytes` is an integer, from `Path(...).stat().st_size`.
- `latency_ms` values are milliseconds.
- `machine` should identify the CPU and operating system (for example, from `lscpu`
  or your system information).
- The final file must contain numbers, not `null` placeholders.
- The three ONNX filenames must match the files in `export/`.

`model_card.md` should be short but complete. A template:

```markdown
# Model card — CIFAR10CNN

- **Source:** Week 6 CIFAR-10 CNN checkpoint (`cifar10_cnn.pth`, keys: ...)
- **Parameters:** 666,538
- **Architecture:** five 3×3 convolutions (3→32→32→64→64→128), ReLU, three 2×2 max
  pools, classifier 2,048→256→10, dropout p=0.4 (inactive at inference)
- **Input:** `input`, shape `(1, 3, 32, 32)`, float32, NCHW
- **Output:** `logits`, shape `(1, 10)`, float32
- **Preprocessing:** RGB; resize to 32×32; ToTensor (scale to [0, 1], HWC→CHW);
  Normalize mean `(0.4914, 0.4822, 0.4465)`, std `(0.2470, 0.2435, 0.2616)`
- **Test accuracy (PyTorch FP32):** xx.xx% on the 10,000-image CIFAR-10 test split
- **ONNX:** opset 17, batch 1, exported after `.eval()` with `dynamo=False`
- **Classes:** airplane, automobile, bird, cat, deer, dog, frog, horse, ship, truck
```

For TinyCNN, replace the architecture, input shape (`(1, 1, 28, 28)`), preprocessing
(from the demo/loader), accuracy, and class list (digits 0–9) accordingly. Explain
any checkpoint structure the reader needs to know.

### Step 8 — Write `report.md` (20 min)

Write 400–600 words, excluding the results table, headings, and code. Use these five
analysis sections plus the short "Tools used" disclosure:

1. **Method.** Model and checkpoint, dataset and split, export and validation
   (opset, batch, max absolute difference), calibration set (size, sampling, seed),
   quantization settings, and benchmark protocol.
2. **Results.** Include a table like this and state the accuracy delta in percentage
   points against FP32:

   | Model | File size (bytes) | Size vs FP32 | Test accuracy (%) | Median latency (ms) | p95 latency (ms) |
   |---|---:|---:|---:|---:|---:|
   | ONNX FP32 |  | 1.00× |  |  |  |
   | Dynamic INT8 |  |  |  |  |  |
   | Static INT8 (QDQ) |  |  |  |  |  |

3. **Interpretation of trade-offs.** Explain what happened to size, accuracy, and
   latency. Compare measured file sizes with theoretical weight bytes
   (`params × bytes/param`) and explain the gap (graph metadata, non-quantized
   tensors, scales/zero points). State the accuracy delta in pp. Note that CPU
   latency does not predict NPU latency, and that lower precision is not automatically
   faster on every runtime. Relate quantization to one other Week 8 lever (pruning,
   knowledge distillation, or input-resolution reduction) in a sentence or two.
4. **Threats to validity.** Give 2–3 specific threats, for example: the 200-image
   calibration sample may not cover deployment conditions; latency is from one
   machine and one thread setting; the test split is a single point estimate, or was
   reused for method selection; preprocessing at deployment may differ; the model was
   trained once; CPU measurements do not represent the NPU.
5. **NPU readiness (TPU-MLIR / SG2002).** List the operator types from your actual ONNX
   graph (do not guess; extract `op_type` from `model.onnx`). Identify any risky
   operators or constructs (for example, dropout in train mode, unsupported or
   non-4D ops, dynamic shapes, custom layers) and say whether you expect TPU-MLIR to
   handle the graph. State what is ready (FP32 ONNX, fixed batch 1, calibration set of
   200 training images, INT8 variants) and what remains before compiling and running
   on the board. Do not claim an NPU speedup from CPU measurements.
6. **Tools used (required disclosure).** In one to three sentences, disclose any AI
   assistants, code-generation tools, or external resources you used and how you used
   them (for example: "Used an AI assistant to explain ONNX Runtime's
   `CalibrationDataReader`; all code written and verified by me."). This disclosure is
   required by the course assessment policy; using tools as tutors is allowed, but
   submitted code, measurements, and prose must be your own.

The report should be written in your own words and should cite your own numbers from
`metrics.json`. If your results differ from the demos or the instructor guide, that is
fine — explain the likely reason (model, data, hardware, settings).

### Step 9 — Self-check and package (10 min)

Use the checklists in Sections 7 and 10. Then create the submission zip as described
in Section 9.

## 7. Evaluation checklist

Your package is worth 20 points. The rubric in `assignment/rubric.md` gives the full
descriptors; this table summarizes what the grader checks.

| Criterion | Points | What the grader checks | Where to find it |
|---|---:|---|---|
| Completeness & reproducibility | 4 | All required files present; `metrics.json` valid and complete; report 400–600 words; package can be rerun from documented commands/seed. | `export/`, `metrics.json`, `benchmark.py` |
| ONNX export & validation | 4 | Opset 17, batch 1, shapes and names documented; `onnx.checker` passes; numerical equivalence to PyTorch with a small max absolute difference; preprocessing consistent. | `model.onnx`, `model_card.md`, `benchmark.py` |
| Calibration set quality | 3 | 200 images from the training split, covering all classes, evaluation preprocessing, indices/seed saved; raw PNGs in `calibration/images/` plus matching preprocessed `calibration.npz`; note explains representativeness and test-set exclusion. | `calibration/` |
| Benchmark methodology & results | 5 | File sizes, full-test accuracy, and latency for all three formats under the same conditions; warm-up ≥ 20, timed runs ≥ 200, batch 1, same machine/threads; median and p95; protocol recorded; numbers internally consistent. | `metrics.json`, `benchmark.py`, report table |
| Analysis & NPU readiness | 4 | Method, results, trade-offs, accuracy delta in pp, 2–3 threats; operator list from the graph; risky ops identified; reasoned readiness statement for TPU-MLIR/SG2002. | `report.md` |
| **Total** | **20** |  |  |

## 8. Academic integrity

- This is an **individual** assignment. You may discuss concepts, APIs, and
  troubleshooting with classmates, and you may consult official documentation (PyTorch,
  ONNX, ONNX Runtime) and the course materials.
- You must write your own `benchmark.py`/notebook, produce your own measurements, and
  write your own report. Do not copy another student's code, numbers, or prose, and do
  not share your package.
- Cite any external code snippets you reuse (for example, in a comment or in the
  report). The Week 6 and Week 8 course code may be reused and adapted; say so in
  `model_card.md`.
- Do not fabricate, hand-edit, or round your measurements to match a target. Report
  every model you actually ran and every result you obtained, including results that
  look surprising (such as dynamic INT8 being slower than FP32 on your CPU).
- State which model you used (Week 6 CIFAR-10 CNN or TinyCNN fallback). If you trained
  on Colab or another machine, say so; benchmark on the machine you report.
- Disclose AI-assistant and external-helper use in the "Tools used" section of
  `report.md` (course policy: `docs/assessment-plan.md` §5). Assistants may be used as
  tutors, but submitted code, measurements, and prose must be your own, and you must
  be able to explain every part of your submission.
- Suspected violations are handled under the course academic integrity policy.

## 9. Submission instructions

1. Run the self-check in Section 10.
2. Create one zip containing the `export/` folder. Suggested name:
   `week08_<lastname>_<firstname>_readiness.zip` (follow your course platform's naming
   convention if it differs).
3. Include `baseline.pt` (or the documented reference) and all three ONNX files. Do
   **not** include the CIFAR-10 or MNIST datasets, virtual environments, notebook
   checkpoints, or large temporary caches; the package should be small (a few MB plus
   the checkpoint).
4. Verify the zip opens, `metrics.json` parses, and `benchmark.py`/notebook contains the
   commands you used.
5. Submit before **Week 9, Session 1**. Late submissions follow the course policy.

If your platform limits file size, remove caches and unrelated files; do not remove
required deliverables. A copy of the checkpoint is preferred; if it is missing, a
documented reference in `model_card.md` is accepted.

## 10. Self-check before submitting

Tick every box. If you cannot tick a box, fix it before you submit.

- [ ] `export/` contains `model.onnx`, `model_dynamic_int8.onnx`,
      `model_static_int8.onnx`, `baseline.pt` (or a documented checkpoint reference),
      `model_card.md`, `calibration/`, `benchmark.py` (or `.ipynb`), `metrics.json`,
      and `report.md`.
- [ ] `model.onnx` passes `onnx.checker.check_model`, uses opset 17, has batch-1 input
      shape `(1, C, H, W)`, and its input/output names match `model_card.md`.
- [ ] I exported after calling `.eval()`, and the max absolute difference between
      PyTorch and ONNX FP32 is reported and small.
- [ ] `calibration/` has 200 images from the training split (20 per class), uses
      evaluation preprocessing (no random crop/flip), and includes
      `calibration_indices.json` with seed and indices.
- [ ] `calibration/images/` contains 200 raw PNG files (one per sample), and
      `calibration/calibration.npz` contains the same 200 images preprocessed exactly
      as inference (row `k` matches `images/{k:04d}.png`).
- [ ] No test-split images were used for calibration.
- [ ] Static quantization uses QDQ, `QuantType.QUInt8` activations, `QuantType.QInt8`
      weights, and `per_channel=True`.
- [ ] `metrics.json` parses, has no `null` values, and contains params, file sizes,
      test accuracies, latency protocol, and median/p95 latency for all three models.
- [ ] Accuracy was measured on the same full test split for all three models; the
      accuracy delta is reported in percentage points against FP32.
- [ ] Latency used at least 20 warm-up runs and at least 200 timed runs, batch 1, one
      fixed input, the same machine, and the same thread settings for all models.
- [ ] `report.md` is 400–600 words (excluding table, headings, code), and contains
      method, results table, interpretation, accuracy delta in pp, threats to
      validity, operator list, risky ops, NPU readiness, and a "Tools used" disclosure.
- [ ] The numbers in `report.md` match `metrics.json`.
- [ ] `benchmark.py`/notebook can be rerun from the documented commands and seed.
- [ ] The report and code are my own work; any reused external code is cited; I have
      not copied another student's numbers or prose.
- [ ] The zip opens, contains the `export/` folder, and excludes datasets and caches.

**End of assignment.**
