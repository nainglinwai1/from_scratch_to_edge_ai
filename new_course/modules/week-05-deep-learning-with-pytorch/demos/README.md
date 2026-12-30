# Week 5 Demos — Tensors, Autograd, and the MNIST Training Loop

These demos build the Week 5 reference pipeline in two notebooks:

```text
Demo 1: tensors -> devices -> indexing/reshape/broadcasting
        -> autograd (scalar, chain rule, linear regression, accumulation)
        -> nn.Module / nn.Linear / nn.Sequential -> MNISTMLP (109,386 params)

Demo 2: MNIST -> transforms -> DataLoader -> MNISTMLP
        -> CrossEntropyLoss + Adam -> five-step loop (3 epochs)
        -> eval() + no_grad() -> accuracy + confusion matrix
        -> state_dict checkpoint -> reload -> single-image inference
```

Everything runs on CPU or a CUDA GPU. All artifacts are shipped already
generated, so the notebooks can be opened and read without waiting for training.

## Files

| File | What it does |
|---|---|
| `week05_support.py` | Shared helper: `MNISTMLP` (109,386 parameters), seeding, device selection, MNIST root resolution, transforms/loaders, train/eval helpers, confusion-matrix utilities, checkpoint save/load, single-image prediction, version info |
| `week05_demo_1_tensors_autograd.ipynb` | 19 executed code cells: tensor creation, attributes/dtypes, CPU vs GPU, indexing, reshape/view/transpose, broadcasting, math/reductions, NumPy bridge, autograd, linear-regression gradient check, `nn.Module`, parameter counts, assertion checks |
| `week05_demo_2_mnist_training_loop.ipynb` | 17 executed code cells: transforms, loaders, batch inspection, `MNISTMLP`, loss/optimizer, training loop, evaluation loop, confusion matrix, plots, checkpoint save/load, single-image inference, `metrics.json` |
| `artifacts/` | Checkpoint, metrics JSON, and five figures (see [Artifacts](#artifacts)) |

## Setup

```bash
cd modules/week-05-deep-learning-with-pytorch
python -m pip install -r requirements.txt
```

Tested stack: Python 3.12.3, PyTorch 2.13.0, torchvision 0.28.0, NumPy 1.26.4,
Matplotlib 3.10.9. A CUDA GPU is optional. Install the requirements into the same
Python environment as the Jupyter kernel you open the notebooks with. If you use
a dedicated environment, register it once:

```bash
python -m ipykernel install --user --name w05venv --display-name "W05 venv"
```

## Data handling

MNIST is loaded through `torchvision.datasets.MNIST` with the course transforms
`ToTensor()` followed by `Normalize((0.1307,), (0.3081,))`. The helper resolves
the data root in this order:

1. **`W05_MNIST_ROOT`** environment variable, if it points at a torchvision root
   that contains `MNIST/raw/`;
2. a **sibling `week5/data`** folder in the repository (searched upward from
   `demos/` and from the current directory), if it contains `MNIST/raw/` — the
   Week 5 course data is reused without downloading;
3. **`demos/data/`**, downloaded on first use (~12 MB).

To point at an existing copy explicitly:

```bash
export W05_MNIST_ROOT=/path/to/week5/data
```

No absolute paths are hard-coded and no dataset is copied into the module. The
helper prints only a safe source label (`env W05_MNIST_ROOT`, `repo sibling
week5/data`, or `demos/data (downloads on first use)`). The verification run set
`W05_MNIST_ROOT` to the repository's `week5/data`. The test split is never used
for training or calibration.

## How to run

Open Jupyter Notebook from the module root and run the notebooks top to bottom:

```bash
cd modules/week-05-deep-learning-with-pytorch
jupyter notebook demos/week05_demo_1_tensors_autograd.ipynb
jupyter notebook demos/week05_demo_2_mnist_training_loop.ipynb
```

Run order:

1. `demos/week05_demo_1_tensors_autograd.ipynb` — no dataset, no training; ends
   with "All demo checks passed."
2. `demos/week05_demo_2_mnist_training_loop.ipynb` — trains for 3 epochs and
   writes `artifacts/mnist_mlp.pt`, `artifacts/metrics.json`, and the figures.
   Re-running overwrites the artifacts deterministically (same metrics on the
   same device).

Headless execution (uses the `coursevenv` kernel):

```bash
W05_MNIST_ROOT=/path/to/week5/data jupyter nbconvert --to notebook --execute demos/week05_demo_1_tensors_autograd.ipynb --inplace --ExecutePreprocessor.kernel_name=coursevenv
W05_MNIST_ROOT=/path/to/week5/data jupyter nbconvert --to notebook --execute demos/week05_demo_2_mnist_training_loop.ipynb --inplace --ExecutePreprocessor.kernel_name=coursevenv
```

The notebooks find `demos/week05_support.py` whether they are opened from
`demos/` or from the module root.

## Expected runtime

Measured on the reference machine (NVIDIA GeForce RTX 5070 Ti Laptop GPU for the
GPU run; CPU-only run via `CUDA_VISIBLE_DEVICES=""` in a temporary copy):

| Step | Runtime |
|---|---|
| Demo 1 (no data, no training) | about 3 s including kernel startup |
| Demo 2, CUDA GPU reference run | about 14 s |
| Demo 2, CPU run (same recipe) | about 21 s on the reference machine; allow up to 1–2 minutes on low-core laptops |
| First run without local MNIST | add the one-time MNIST download (~12 MB) |

## Expected outputs and canonical numbers

Reference run (`demos/artifacts/metrics.json`): seed 42, batch size 64, Adam
learning rate 0.001, `CrossEntropyLoss`, 3 epochs, MNIST 60,000 train / 10,000
test images. Executed on a CUDA GPU; the same code on CPU reaches 97.08%
(9,708/10,000).

| Epoch | Train loss | Train accuracy |
|---:|---:|---:|
| 1 | 0.2692 | 92.06% |
| 2 | 0.1112 | 96.62% |
| 3 | 0.0802 | 97.56% |

| Quantity | Value |
|---|---:|
| Parameters | 109,386 (100,480 + 8,256 + 650) |
| Test loss | 0.0933 |
| Test accuracy | **97.07%** (9,707/10,000) |
| Errors | 293 |
| Per-class accuracy | 98.16, 99.12, 96.12, 97.43, 97.76, 97.31, 97.39, 97.47, 94.66, 95.04 (%) |
| Weakest classes | digit 8 (94.66%), digit 9 (95.04%) |
| Largest confusions | `8 → 3` (20), `9 → 4` (20), `9 → 7` (15), `2 → 3` (11), `2 → 7` (11), `4 → 9` (10) |
| Checkpoint | 441,005 bytes (0.441 MB); raw weights 437,544 bytes; overhead 3,461 bytes |
| Reload check | max absolute logit difference 0.0; predictions agree |
| Single image (index 0) | true 7, predicted 7, confidence 99.99%; top-3: 7 (99.99%), 3 (0.01%), 1 (0.00%) |

Demo 1 key results:

- `torch.tensor([[1, 2], [3, 4]])`: shape `(2, 2)`, dtype `torch.int64`.
- `(4, 1, 3) + (2, 3)` broadcasts to `(4, 2, 3)`.
- Autograd: `y = x² + 5x` at `x = 2` gives `y = 14.0`, `x.grad = 9.0`;
  `(3x + 1)²` gives `49.0` and `42.0`; vector `v = [1,2,3]` gives gradient
  `[2,4,6]`; accumulation gives `4.0 → 8.0 → 4.0`.
- Linear regression (`x = [1,2,3]`, `y = [3,4,5]`, `w = 1`, `b = 0`): loss `4.0`,
  gradients `−8.0` and `−4.0`; one step at `lr = 0.1` gives `w = 1.8`, `b = 0.4`,
  loss `0.4267`.
- `TinyNet`: 19 parameters; `MNISTMLP`: 109,386 parameters; forward `(8, 1, 28, 28)`
  → `(8, 10)`.

### CPU run cross-check

In a temporary copy with `CUDA_VISIBLE_DEVICES=""`, both notebooks executed without
errors. Demo 2 produced device `cpu`, test loss `0.0918`, test accuracy **97.08%**
(9,708/10,000), 292 errors; confusion-matrix cells differed by up to 16 images (for
example, diagonal `[966, 1125, 992, 991, 954, 871, 937, 999, 930, 943]`), and the
weakest digit was 9 (93.46%). Single image index 0 was still predicted as 7 with
99.94% confidence. These differences come from floating-point ordering on the two
devices; they are not a different recipe. The shipped artifacts and every canonical
number in the module are from the CUDA GPU reference run.

### Note on the reference numbers

The table above is the canonical reference run and matches `instructor-guide.md`,
the lessons, slides, scripts, and `assignment/`. Accuracy and file sizes reproduce
from the shipped seed and code up to device-level floating-point differences.
Exact random tensors in Demo 1 are reproducible on CPU with seed 42. There is no
latency claim in Week 5.

## Artifacts

| File | Size (bytes) | Description |
|---|---:|---|
| `artifacts/mnist_mlp.pt` | 441,005 | Checkpoint: `arch`, `state_dict` (CPU tensors), `parameters`, `seed`, `epoch`, `history`, `extra` (dataset, batch, lr, epochs, test loss/accuracy/correct/total), `versions`; loads with `weights_only=True` |
| `artifacts/metrics.json` | 3,767 | Machine-readable record: model, dataset, training history, evaluation (loss, accuracy, counts, 10×10 matrix, per-class, most confused pairs), checkpoint, single-image inference, device, versions |
| `artifacts/training_curves.png` | 84,502 | Two panels: training loss and training accuracy over 3 epochs |
| `artifacts/confusion_matrix.png` | 65,450 | 10×10 test confusion matrix with annotated counts, labeled axes, accuracy title |
| `artifacts/sample_digits.png` | 34,918 | First 16 MNIST test images with labels, for batch inspection |
| `artifacts/single_prediction.png` | 7,786 | Test index 0 image with predicted digit and confidence |
| `artifacts/misclassified.png` | 42,700 | Eight misclassified test images with true and predicted labels |

All artifacts are regenerated by running Demo 2. The checkpoint stores the state
dict plus metadata, so it is slightly larger than the 437,544 bytes of raw FP32
weights.

## Notes and troubleshooting

- **Data source label.** `Data source: env W05_MNIST_ROOT` is expected in the
  verification run. On a machine with a sibling `week5/data` and no environment
  variable, it prints `repo sibling week5/data`; otherwise it downloads to
  `demos/data/`.
- **CPU vs GPU.** Demo 2 chooses CUDA automatically. To force CPU, set
  `CUDA_VISIBLE_DEVICES=""` before launching Jupyter or run in a CPU-only
  environment. Expect about 97.08% instead of 97.07%.
- **Matplotlib warning.** A harmless `Unable to import Axes3D` warning can appear
  when a second Matplotlib installation exists; Demo 2 filters it before importing
  `pyplot` so the saved outputs contain no absolute path.
- **`RuntimeError: mat1 and mat2 shapes cannot be multiplied`.** The model needs
  `Flatten` before `Linear(784, 128)`, or the input shape is wrong.
- **Loss does not decrease.** Check `optimizer.zero_grad()` is before
  `loss.backward()` and `optimizer.step()` is after; check labels are `int64` and
  the loss receives logits (no softmax in `forward`).
- **`weights_only=True` load fails.** Checkpoints must contain only tensors and
  simple Python types (strings, ints, floats, lists, dicts). Our `environment_info`
  converts `TorchVersion` objects to strings for this reason.
- **`ModuleNotFoundError` in Jupyter.** The kernel is not the environment where
  `requirements.txt` was installed. Install and register the kernel in the same
  environment.
- **Download blocked.** Point `W05_MNIST_ROOT` at a torchvision root containing
  `MNIST/raw/`, or copy the four MNIST files into `demos/data/MNIST/raw/`.

## Related

- `lessons/session-1.md`, `lessons/session-2.md` — full written lessons
- `instructor-guide.md` §6 — demo specification, reference results, troubleshooting
- `exercises/` — three practice exercises reusing `week05_support.py`
- `assignment/` — the 20-point classifier assignment
