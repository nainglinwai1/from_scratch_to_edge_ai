"""Shared helpers for the Week 5 demos and exercises.

The module uses MNIST through ``torchvision.datasets.MNIST`` with the course
preprocessing ``ToTensor()`` followed by ``Normalize((0.1307,), (0.3081,))``.
Data resolution order (no absolute paths are hard-coded):

1. the ``W05_MNIST_ROOT`` environment variable, if it points at a torchvision
   root that already contains ``MNIST/raw/``;
2. a sibling ``week5/data`` folder in the repository (searched upward from this
   file and from the current working directory), if it contains ``MNIST/raw/``;
3. ``demos/data/``, downloaded on first use.

Reference run (see ``demos/README.md``): seed 42, batch size 64, Adam with
learning rate 0.001, 3 epochs, 60,000-image training split and 10,000-image test
split. The canonical outcomes are recorded in ``demos/artifacts/metrics.json``.
"""

from __future__ import annotations

import os
import random
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from torchvision import datasets, transforms

SEED = 42
MNIST_MEAN = 0.1307
MNIST_STD = 0.3081
CLASS_NAMES = [str(digit) for digit in range(10)]

DEMO_DIR = Path(__file__).resolve().parent
ARTIFACT_DIR = DEMO_DIR / "artifacts"


# ---------------------------------------------------------------------------
# Reproducibility and device selection
# ---------------------------------------------------------------------------


def set_seed(seed: int = SEED) -> None:
    """Seed Python, NumPy, and PyTorch (CPU and, if present, CUDA)."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def get_device() -> torch.device:
    """Return CUDA when available, otherwise CPU."""
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def environment_info() -> dict:
    """Return library versions (no machine-specific paths or names)."""
    import platform

    import torchvision

    return {
        "python": str(platform.python_version()),
        "torch": str(torch.__version__),
        "torchvision": str(torchvision.__version__),
        "numpy": str(np.__version__),
    }


def artifact_path(name: str) -> Path:
    """Return a path inside ``demos/artifacts/``, creating the folder if needed."""
    ARTIFACT_DIR.mkdir(parents=True, exist_ok=True)
    return ARTIFACT_DIR / name


# ---------------------------------------------------------------------------
# MNIST data resolution
# ---------------------------------------------------------------------------


def _has_mnist(root: Path) -> bool:
    raw = root / "MNIST" / "raw"
    return (raw / "train-images-idx3-ubyte.gz").exists() or (
        raw / "train-images-idx3-ubyte"
    ).exists()


def resolve_mnist_root() -> tuple[Path, str]:
    """Resolve the torchvision MNIST root and return ``(path, source_label)``.

    The label is safe to print: it never contains an absolute path.
    """
    env_value = os.environ.get("W05_MNIST_ROOT")
    if env_value:
        candidate = Path(env_value).expanduser()
        if _has_mnist(candidate):
            return candidate, "env W05_MNIST_ROOT"

    candidates: list[Path] = []
    bases = [Path(__file__).resolve().parent, Path.cwd().resolve()]
    for base in bases:
        for parent in [base, *base.parents]:
            candidates.append(parent / "week5" / "data")

    seen: set[Path] = set()
    for candidate in candidates:
        if candidate in seen:
            continue
        seen.add(candidate)
        if _has_mnist(candidate):
            return candidate, "repo sibling week5/data"

    return DEMO_DIR / "data", "demos/data (downloads on first use)"


def build_transforms():
    """Return the course MNIST preprocessing pipeline."""
    return transforms.Compose(
        [
            transforms.ToTensor(),
            transforms.Normalize((MNIST_MEAN,), (MNIST_STD,)),
        ]
    )


def get_mnist_datasets(
    root: str | Path | None = None,
    transform=None,
    download: bool | None = None,
):
    """Return ``(train_dataset, test_dataset)`` with the course transform."""
    if root is None:
        root, _ = resolve_mnist_root()
    root = Path(root)
    if download is None:
        download = not _has_mnist(root)
    if transform is None:
        transform = build_transforms()
    train_ds = datasets.MNIST(
        root=str(root), train=True, download=download, transform=transform
    )
    test_ds = datasets.MNIST(
        root=str(root), train=False, download=download, transform=transform
    )
    return train_ds, test_ds


def get_mnist_loaders(
    batch_size: int = 64,
    seed: int = SEED,
    root: str | Path | None = None,
    transform=None,
):
    """Return ``(train_loader, test_loader, train_ds, test_ds)``.

    The training loader shuffles with a private seeded generator, so results do
    not depend on how much global randomness was consumed before it was created.
    """
    train_ds, test_ds = get_mnist_datasets(root=root, transform=transform)
    generator = torch.Generator()
    generator.manual_seed(seed)
    train_loader = DataLoader(
        train_ds, batch_size=batch_size, shuffle=True, generator=generator
    )
    # Give the test loader its own generator too: even with shuffle=False,
    # creating an iterator draws a worker base seed from the loader's generator,
    # which would otherwise advance the global RNG.
    test_generator = torch.Generator()
    test_generator.manual_seed(seed)
    test_loader = DataLoader(
        test_ds,
        batch_size=batch_size,
        shuffle=False,
        generator=test_generator,
    )
    return train_loader, test_loader, train_ds, test_ds


# ---------------------------------------------------------------------------
# Model
# ---------------------------------------------------------------------------


class MNISTMLP(nn.Module):
    """The reference MNIST classifier: 784 -> 128 -> 64 -> 10 with ReLU."""

    def __init__(self, hidden1: int = 128, hidden2: int = 64, num_classes: int = 10):
        super().__init__()
        self.flatten = nn.Flatten()
        self.fc1 = nn.Linear(28 * 28, hidden1)
        self.relu = nn.ReLU()
        self.fc2 = nn.Linear(hidden1, hidden2)
        self.fc3 = nn.Linear(hidden2, num_classes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.flatten(x)
        x = self.relu(self.fc1(x))
        x = self.relu(self.fc2(x))
        return self.fc3(x)


def count_parameters(model: nn.Module) -> int:
    """Return the total number of trainable parameters."""
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


def parameter_breakdown(model: nn.Module) -> list[tuple[str, tuple[int, ...], int]]:
    """Return ``(name, shape, count)`` for every parameter tensor."""
    return [
        (name, tuple(p.shape), p.numel()) for name, p in model.named_parameters()
    ]


# ---------------------------------------------------------------------------
# Training, evaluation, and metrics
# ---------------------------------------------------------------------------


def train_one_epoch(model, loader, optimizer, criterion, device):
    """Run one training epoch and return ``(mean_loss, accuracy)``.

    The five steps are: zero gradients, forward pass, compute loss, backward
    pass, optimizer step.
    """
    model.train()
    total_loss = 0.0
    correct = 0
    total = 0
    for images, labels in loader:
        images, labels = images.to(device), labels.to(device)
        optimizer.zero_grad()
        logits = model(images)
        loss = criterion(logits, labels)
        loss.backward()
        optimizer.step()

        batch_size = labels.size(0)
        total_loss += loss.item() * batch_size
        correct += (logits.argmax(dim=1) == labels).sum().item()
        total += batch_size
    return total_loss / total, correct / total


def evaluate(model, loader, criterion, device):
    """Evaluate in ``eval()`` mode with gradients disabled.

    Returns ``(mean_loss, accuracy)`` and leaves the model in evaluation mode.
    """
    model.eval()
    total_loss = 0.0
    correct = 0
    total = 0
    with torch.no_grad():
        for images, labels in loader:
            images, labels = images.to(device), labels.to(device)
            logits = model(images)
            loss = criterion(logits, labels)
            total_loss += loss.item() * labels.size(0)
            correct += (logits.argmax(dim=1) == labels).sum().item()
            total += labels.size(0)
    return total_loss / total, correct / total


def collect_predictions(model, loader, device):
    """Return ``(predicted_labels, true_labels, probabilities)`` as NumPy arrays."""
    model.eval()
    all_preds: list[torch.Tensor] = []
    all_labels: list[torch.Tensor] = []
    all_probs: list[torch.Tensor] = []
    with torch.no_grad():
        for images, labels in loader:
            images = images.to(device)
            probs = torch.softmax(model(images), dim=1)
            all_preds.append(probs.argmax(dim=1).cpu())
            all_labels.append(labels.cpu())
            all_probs.append(probs.cpu())
    return (
        torch.cat(all_preds).numpy(),
        torch.cat(all_labels).numpy(),
        torch.cat(all_probs).numpy(),
    )


def confusion_matrix(preds: np.ndarray, labels: np.ndarray, num_classes: int = 10):
    """Return a ``num_classes x num_classes`` matrix; rows are true, columns predicted."""
    cm = np.zeros((num_classes, num_classes), dtype=int)
    for true_label, predicted in zip(labels, preds):
        cm[int(true_label), int(predicted)] += 1
    return cm


def per_class_accuracy(cm: np.ndarray) -> np.ndarray:
    """Return per-row accuracy (diagonal divided by the true-class total)."""
    totals = cm.sum(axis=1)
    return np.divide(
        np.diag(cm), totals, out=np.zeros_like(totals, dtype=float), where=totals > 0
    )


def accuracy_from_confusion(cm: np.ndarray) -> float:
    """Return overall accuracy (trace divided by total counts)."""
    return float(np.trace(cm) / cm.sum())


def most_confused_pairs(cm: np.ndarray, top: int = 5) -> list[dict]:
    """Return the largest off-diagonal cells as ``{true, predicted, count}`` dicts."""
    pairs = []
    n = cm.shape[0]
    for true_label in range(n):
        for predicted in range(n):
            if true_label != predicted and cm[true_label, predicted] > 0:
                pairs.append(
                    {
                        "true": true_label,
                        "predicted": predicted,
                        "count": int(cm[true_label, predicted]),
                    }
                )
    pairs.sort(key=lambda item: (-item["count"], item["true"], item["predicted"]))
    return pairs[:top]


# ---------------------------------------------------------------------------
# Checkpoints and single-image inference
# ---------------------------------------------------------------------------


def save_checkpoint(
    path,
    model: nn.Module,
    *,
    epoch: int | None = None,
    history: list | None = None,
    extra: dict | None = None,
) -> Path:
    """Save a ``state_dict`` checkpoint plus JSON-serializable metadata.

    Tensors are moved to CPU so the file loads on any device. The checkpoint is
    designed to load with ``torch.load(..., weights_only=True)``.
    """
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    checkpoint = {
        "arch": "MNISTMLP",
        "state_dict": {
            key: value.detach().cpu() for key, value in model.state_dict().items()
        },
        "parameters": count_parameters(model),
        "seed": SEED,
        "epoch": epoch,
        "history": history or [],
        "extra": extra or {},
        "versions": environment_info(),
    }
    torch.save(checkpoint, path)
    return path


def load_checkpoint(path, model: nn.Module, device="cpu", *, strict: bool = True):
    """Load a checkpoint produced by :func:`save_checkpoint` into ``model``.

    Returns the checkpoint dictionary so callers can inspect metadata.
    """
    checkpoint = torch.load(
        Path(path), map_location="cpu", weights_only=True
    )
    model.load_state_dict(checkpoint["state_dict"], strict=strict)
    model.to(device)
    return checkpoint


def predict_single(model: nn.Module, image: torch.Tensor, device="cpu"):
    """Classify one image tensor (``(C, H, W)`` or ``(1, C, H, W)``).

    Returns ``(predicted_class, confidence, probabilities)``. The model's
    training/evaluation mode is restored afterwards.
    """
    was_training = model.training
    model.eval()
    if image.ndim == 3:
        image = image.unsqueeze(0)
    image = image.to(device)
    with torch.no_grad():
        logits = model(image)
        probs = torch.softmax(logits, dim=1).squeeze(0)
        confidence, predicted = torch.max(probs, dim=0)
    if was_training:
        model.train()
    return int(predicted.item()), float(confidence.item()), probs.cpu().numpy()
