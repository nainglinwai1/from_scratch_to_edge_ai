"""Shared helpers for Week 8 — Model Optimization in Practice.

Original course helper module used by the demo notebooks, ``train_baseline.py``,
and Exercise 3. Everything here is deterministic (``SEED = 42``) and runs on CPU;
a GPU is optional.

Conventions
-----------
* Model input: NCHW float32, batch 1 for export and latency benchmarks.
* MNIST preprocessing: ``ToTensor()`` then ``Normalize((0.1307,), (0.3081,))``.
* ONNX export: ``opset_version=17``, ``dynamo=False``, input ``"input"``,
  output ``"logits"``, fixed ``(1, 1, 28, 28)`` input shape.
* Latency protocol: warm up 100 runs, time 1,000 runs, report median and p95.
"""

from __future__ import annotations

import os
import random
import sys
import time
from pathlib import Path
from typing import Iterable, Sequence

import numpy as np
import torch
import torch.nn as nn
import torchvision
from torch.utils.data import DataLoader, Dataset
from torchvision import datasets, transforms

try:  # ONNX Runtime is a runtime dependency; keep the module importable without it.
    from onnxruntime.quantization import CalibrationDataReader as _CalibrationDataReader
except ImportError:  # pragma: no cover
    _CalibrationDataReader = object

SEED = 42

DEMO_DIR = Path(__file__).resolve().parent
MODULE_DIR = DEMO_DIR.parent
ARTIFACTS_DIR = DEMO_DIR / "artifacts"
DEFAULT_CHECKPOINT = ARTIFACTS_DIR / "tinycnn_mnist_fp32.pt"
DEFAULT_ONNX_PATH = ARTIFACTS_DIR / "tinycnn_fp32.onnx"
DEFAULT_DYNAMIC_ONNX_PATH = ARTIFACTS_DIR / "tinycnn_dynamic_int8.onnx"
DEFAULT_STATIC_ONNX_PATH = ARTIFACTS_DIR / "tinycnn_static_int8.onnx"

MNIST_MEAN = 0.1307
MNIST_STD = 0.3081

#: Default calibration-set size (images drawn from the training split).
CALIBRATION_COUNT = 300
#: Default latency benchmark protocol.
WARMUP_RUNS = 100
TIMED_RUNS = 1000


class TinyCNN(nn.Module):
    """Small MNIST classifier: 2 conv layers + 2 fully connected layers.

    Architecture (exactly as used in the Week 8 lessons and instructor guide)::

        Conv2d(1, 16, 3, padding=1) -> ReLU -> MaxPool2d(2)
        Conv2d(16, 32, 3, padding=1) -> ReLU -> MaxPool2d(2)
        Flatten (32 * 7 * 7 = 1568) -> Linear(1568, 64) -> ReLU -> Linear(64, 10)

    Parameter count: 105,866.
    """

    def __init__(self) -> None:
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(1, 16, kernel_size=3, padding=1),   # 1 -> 16,  28x28 -> 28x28
            nn.ReLU(),
            nn.MaxPool2d(2),                               # 28x28 -> 14x14
            nn.Conv2d(16, 32, kernel_size=3, padding=1),  # 16 -> 32, 14x14 -> 14x14
            nn.ReLU(),
            nn.MaxPool2d(2),                               # 14x14 -> 7x7
        )
        self.flatten = nn.Flatten()
        self.classifier = nn.Sequential(
            nn.Linear(32 * 7 * 7, 64),                     # 1568 -> 64
            nn.ReLU(),
            nn.Linear(64, 10),                             # 64 -> 10 classes
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.features(x)
        x = self.flatten(x)
        return self.classifier(x)


# ---------------------------------------------------------------------------
# Reproducibility and small utilities
# ---------------------------------------------------------------------------

def set_seed(seed: int = SEED) -> None:
    """Seed Python, NumPy, and PyTorch (CPU and CUDA) for reproducible runs."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    if hasattr(torch.backends, "cudnn"):
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False


def count_parameters(model: nn.Module) -> int:
    """Return the number of learnable parameters in ``model``."""
    return sum(p.numel() for p in model.parameters())


def library_versions() -> dict[str, str]:
    """Versions of the libraries recorded in artifacts and JSON results."""
    import onnx
    import onnxruntime

    return {
        "python": str(sys.version.split()[0]),
        "torch": str(torch.__version__),
        "torchvision": str(torchvision.__version__),
        "onnx": str(onnx.__version__),
        "onnxruntime": str(onnxruntime.__version__),
        "numpy": str(np.__version__),
    }


# ---------------------------------------------------------------------------
# MNIST data resolution
# ---------------------------------------------------------------------------

def _has_mnist(root: Path) -> bool:
    """True if ``root`` holds the torchvision MNIST layout (MNIST/raw files)."""
    raw = root / "MNIST" / "raw"
    return (
        raw.is_dir()
        and (raw / "train-images-idx3-ubyte").exists()
        and (raw / "t10k-images-idx3-ubyte").exists()
    )


def resolve_mnist_root() -> tuple[Path, bool]:
    """Find the torchvision ``root`` directory for MNIST.

    Resolution order:

    1. ``W08_MNIST_ROOT`` environment variable, if set (a torchvision root that
       contains ``MNIST/raw/``).
    2. A sibling ``week5/data`` folder (or ``data/week5``) next to this course
       tree, searched upward from this file, if it already contains
       ``MNIST/raw/`` — the Week 5 course data, reused without downloading.
    3. ``demos/data`` (downloaded on first use).

    Returns ``(root, needs_download)``.
    """
    env = os.environ.get("W08_MNIST_ROOT")
    if env:
        root = Path(env).expanduser().resolve()
        return root, not _has_mnist(root)

    here = Path(__file__).resolve()
    for parent in here.parents:
        for candidate in (parent / "week5" / "data", parent / "data" / "week5"):
            if _has_mnist(candidate):
                return candidate, False

    root = DEMO_DIR / "data"
    return root, not _has_mnist(root)


def get_mnist_root() -> Path:
    """Return the resolved MNIST torchvision root directory."""
    root, _ = resolve_mnist_root()
    return root


def get_mnist_datasets(root: str | Path | None = None) -> tuple[Dataset, Dataset]:
    """Return ``(train_ds, test_ds)`` for MNIST with the course transforms.

    Uses ``ToTensor()`` followed by ``Normalize((0.1307,), (0.3081,))`` — the
    same preprocessing for training, calibration, and evaluation.

    If ``root`` is ``None``, :func:`resolve_mnist_root` decides where to read
    from and whether a download is needed.
    """
    if root is None:
        root_path, needs_download = resolve_mnist_root()
    else:
        root_path = Path(root).expanduser().resolve()
        needs_download = not _has_mnist(root_path)

    transform = transforms.Compose(
        [
            transforms.ToTensor(),
            transforms.Normalize((MNIST_MEAN,), (MNIST_STD,)),
        ]
    )
    train_ds = datasets.MNIST(
        root=str(root_path), train=True, download=needs_download, transform=transform
    )
    test_ds = datasets.MNIST(
        root=str(root_path), train=False, download=needs_download, transform=transform
    )
    return train_ds, test_ds


# ---------------------------------------------------------------------------
# Training, checkpointing, evaluation
# ---------------------------------------------------------------------------

def train_model(
    train_ds: Dataset | None = None,
    epochs: int = 3,
    lr: float = 1e-3,
    batch_size: int = 256,
    seed: int = SEED,
    device: str = "cpu",
    verbose: bool = True,
) -> TinyCNN:
    """Train :class:`TinyCNN` on MNIST (3 epochs Adam lr=1e-3 batch 256)."""
    set_seed(seed)
    if train_ds is None:
        train_ds, _ = get_mnist_datasets()

    model = TinyCNN().to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    criterion = nn.CrossEntropyLoss()
    loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True)

    start = time.perf_counter()
    model.train()
    for epoch in range(1, epochs + 1):
        running_loss = 0.0
        correct = 0
        seen = 0
        for images, labels in loader:
            images = images.to(device)
            labels = labels.to(device)
            optimizer.zero_grad()
            logits = model(images)
            loss = criterion(logits, labels)
            loss.backward()
            optimizer.step()

            running_loss += loss.item() * images.size(0)
            correct += int((logits.argmax(dim=1) == labels).sum().item())
            seen += images.size(0)
        if verbose:
            print(
                f"epoch {epoch}/{epochs}: "
                f"loss={running_loss / seen:.4f} "
                f"train_acc={100.0 * correct / seen:.2f}% "
                f"elapsed={time.perf_counter() - start:.1f}s"
            )
    return model


def save_checkpoint(
    model: nn.Module,
    path: str | Path = DEFAULT_CHECKPOINT,
    **metadata,
) -> Path:
    """Save ``model`` state dict plus metadata to ``path`` with ``torch.save``."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "state_dict": model.state_dict(),
        "arch": type(model).__name__,
        "params": count_parameters(model),
    }
    payload.update(metadata)
    torch.save(payload, path)
    return path


def load_checkpoint(
    path: str | Path = DEFAULT_CHECKPOINT, device: str = "cpu"
) -> tuple[TinyCNN, dict]:
    """Load a :class:`TinyCNN` checkpoint saved by :func:`save_checkpoint`.

    Returns ``(model, payload)`` where ``payload`` includes the metadata and
    ``state_dict``. The model is in ``eval()`` mode.
    """
    path = Path(path)
    payload = torch.load(path, map_location=device, weights_only=True)
    model = TinyCNN()
    model.load_state_dict(payload["state_dict"])
    model.to(device)
    model.eval()
    return model, payload


def load_or_train_model(
    path: str | Path = DEFAULT_CHECKPOINT,
    device: str = "cpu",
    epochs: int = 3,
    lr: float = 1e-3,
    batch_size: int = 256,
    seed: int = SEED,
) -> TinyCNN:
    """Load ``artifacts/tinycnn_mnist_fp32.pt``; train it if the file is missing.

    Training uses the course recipe: 3 epochs, Adam lr=1e-3, batch 256, seed 42.
    The freshly trained model is evaluated on the full test set and saved back
    to ``path`` so later runs load it instantly.
    """
    path = Path(path)
    if path.exists():
        model, _ = load_checkpoint(path, device=device)
        return model

    print(f"Checkpoint not found at {path} — training TinyCNN from scratch ...")
    train_ds, test_ds = get_mnist_datasets()
    model = train_model(
        train_ds, epochs=epochs, lr=lr, batch_size=batch_size, seed=seed, device=device
    )
    test_acc = evaluate_torch_accuracy(model, test_ds, device=device)
    save_checkpoint(
        model,
        path,
        seed=seed,
        epochs=epochs,
        optimizer="Adam",
        lr=lr,
        batch_size=batch_size,
        test_accuracy=float(test_acc),
        versions=library_versions(),
    )
    print(
        f"Trained TinyCNN: test accuracy {100.0 * test_acc:.2f}% "
        f"-> saved {path}"
    )
    return model


@torch.no_grad()
def evaluate_torch_accuracy(
    model: nn.Module,
    dataset: Dataset,
    batch_size: int = 256,
    device: str = "cpu",
) -> float:
    """Return top-1 accuracy in ``[0, 1]`` for a PyTorch model on ``dataset``."""
    model.eval()
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=False)
    correct = 0
    total = 0
    for images, labels in loader:
        images = images.to(device)
        logits = model(images)
        preds = logits.argmax(dim=1).cpu()
        correct += int((preds == labels).sum().item())
        total += int(labels.numel())
    return correct / max(total, 1)


# ---------------------------------------------------------------------------
# ONNX export, ONNX Runtime sessions, accuracy, latency
# ---------------------------------------------------------------------------

def export_onnx(
    model: nn.Module,
    onnx_path: str | Path = DEFAULT_ONNX_PATH,
    opset: int = 17,
    device: str = "cpu",
) -> Path:
    """Export ``model`` to ONNX (opset 17, fixed batch 1, names input/logits)."""
    onnx_path = Path(onnx_path)
    onnx_path.parent.mkdir(parents=True, exist_ok=True)
    model = model.to(device).eval()
    dummy_input = torch.randn(1, 1, 28, 28, device=device)
    with torch.no_grad():
        torch.onnx.export(
            model,
            dummy_input,
            str(onnx_path),
            export_params=True,
            opset_version=opset,
            do_constant_folding=True,
            input_names=["input"],
            output_names=["logits"],
            dynamo=False,
        )
    return onnx_path


def make_ort_session(
    onnx_path: str | Path = DEFAULT_ONNX_PATH,
    num_threads: int | None = None,
) -> "onnxruntime.InferenceSession":
    """Create a CPU ONNX Runtime session with identical settings for every model.

    Uses ``CPUExecutionProvider``, sequential execution, all graph optimizations
    enabled, and — unless ``num_threads`` is passed — ONNX Runtime's default
    thread settings (``intra_op_num_threads = 0``, chosen by the runtime).
    Benchmarks create each model's session with the same arguments so thread
    settings never differ between models.
    """
    import onnxruntime as ort

    onnx_path = Path(onnx_path)
    options = ort.SessionOptions()
    if num_threads is not None:
        options.intra_op_num_threads = int(num_threads)
        options.inter_op_num_threads = 1
    options.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
    options.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    return ort.InferenceSession(
        str(onnx_path), sess_options=options, providers=["CPUExecutionProvider"]
    )


def session_io_names(session: "onnxruntime.InferenceSession") -> tuple[str, str]:
    """Return ``(input_name, output_name)`` read from the ONNX Runtime session."""
    return session.get_inputs()[0].name, session.get_outputs()[0].name


def evaluate_onnx_accuracy(
    session: "onnxruntime.InferenceSession",
    dataset: Dataset,
    batch_size: int = 1,
) -> float:
    """Return top-1 accuracy in ``[0, 1]`` for an ONNX Runtime session.

    Uses batch size 1 by default (the export and benchmark convention).
    """
    input_name, output_name = session_io_names(session)
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=False)
    correct = 0
    total = 0
    for images, labels in loader:
        batch = images.numpy().astype(np.float32)
        logits = session.run([output_name], {input_name: batch})[0]
        preds = logits.argmax(axis=1)
        correct += int((preds == labels.numpy()).sum())
        total += int(labels.numel())
    return correct / max(total, 1)


def benchmark_latency(
    session: "onnxruntime.InferenceSession",
    input_tensor: torch.Tensor | np.ndarray,
    warmup: int = WARMUP_RUNS,
    runs: int = TIMED_RUNS,
) -> dict:
    """Time ``runs`` single-sample inferences and return latency statistics in ms.

    Warm-up runs are executed first and not timed. Returns median, p95, mean,
    and min latency in milliseconds along with the protocol used.
    ``input_tensor`` must have shape ``(1, 1, 28, 28)``.
    """
    input_name, output_name = session_io_names(session)
    if isinstance(input_tensor, torch.Tensor):
        x = input_tensor.detach().cpu().numpy().astype(np.float32)
    else:
        x = np.asarray(input_tensor, dtype=np.float32)
    if x.shape != (1, 1, 28, 28):
        raise ValueError(f"expected input shape (1, 1, 28, 28), got {x.shape}")
    x = np.ascontiguousarray(x)

    for _ in range(warmup):
        session.run([output_name], {input_name: x})

    times = np.empty(runs, dtype=np.float64)
    for i in range(runs):
        t0 = time.perf_counter()
        session.run([output_name], {input_name: x})
        times[i] = (time.perf_counter() - t0) * 1000.0

    return {
        "warmup_runs": int(warmup),
        "timed_runs": int(runs),
        "median_ms": float(np.median(times)),
        "p95_ms": float(np.percentile(times, 95)),
        "mean_ms": float(times.mean()),
        "min_ms": float(times.min()),
    }


# ---------------------------------------------------------------------------
# Calibration data reader for static (PTQ) quantization
# ---------------------------------------------------------------------------

def sample_calibration_indices(
    dataset: Dataset,
    count: int = CALIBRATION_COUNT,
    seed: int = SEED,
) -> list[int]:
    """Deterministically sample ``count`` training-set indices with ``seed``.

    Equivalent to ``random.Random(seed).sample(range(len(dataset)), count)``.
    """
    rng = random.Random(seed)
    return rng.sample(range(len(dataset)), count)


def make_calibration_tensors(
    dataset: Dataset,
    indices: Sequence[int],
) -> list[np.ndarray]:
    """Build ``(1, 1, 28, 28)`` float32 arrays for the given dataset indices."""
    tensors: list[np.ndarray] = []
    for idx in indices:
        image, _label = dataset[idx]
        if isinstance(image, torch.Tensor):
            arr = image.detach().cpu().numpy()
        else:
            arr = np.asarray(image)
        tensors.append(arr.astype(np.float32).reshape(1, 1, 28, 28))
    return tensors


class MnistCalibrationDataReader(_CalibrationDataReader):
    """ONNX Runtime ``CalibrationDataReader`` for 28x28 single-channel images.

    Yields ``{input_name: array}`` where ``input_name`` is read from the ONNX
    Runtime session (``"input"`` for our exported model) and each array has
    shape ``(1, 1, 28, 28)``. ``get_next()`` returns ``None`` when exhausted and
    ``get_next()`` is the only method required by ONNX Runtime's
    ``CalibrationDataReader`` base class; ``rewind()`` is an extra course helper
    that resets the iterator so the same reader can be reused.
    """

    def __init__(
        self,
        session_or_input_name,
        tensors: Iterable[torch.Tensor | np.ndarray],
    ) -> None:
        if isinstance(session_or_input_name, str):
            self.input_name = session_or_input_name
        else:
            self.input_name = session_or_input_name.get_inputs()[0].name

        prepared: list[np.ndarray] = []
        for tensor in tensors:
            if isinstance(tensor, torch.Tensor):
                arr = tensor.detach().cpu().numpy()
            else:
                arr = np.asarray(tensor)
            prepared.append(
                np.ascontiguousarray(arr.astype(np.float32).reshape(1, 1, 28, 28))
            )
        self._tensors = prepared
        self._iterator = iter(self._tensors)
        self.count = len(self._tensors)

    def get_next(self) -> dict[str, np.ndarray] | None:
        try:
            sample = next(self._iterator)
        except StopIteration:
            return None
        return {self.input_name: sample}

    def rewind(self) -> None:
        self._iterator = iter(self._tensors)
