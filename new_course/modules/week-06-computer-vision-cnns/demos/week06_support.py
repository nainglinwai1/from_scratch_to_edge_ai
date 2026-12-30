"""Shared helpers for Week 6 — Computer Vision and CNNs.

Original course helper module used by the demo notebooks and the exercise
notebooks. Everything is deterministic (``SEED = 42``) and runs on CPU or CUDA.

Conventions
-----------
* Model input: NCHW float32, 32x32 RGB, normalized with the CIFAR-10 training
  channel statistics below.
* Dataset resolution order: ``W06_DATA_ROOT`` environment variable -> a
  repo-local cached copy (``demos/data``, module ``data/``, or the sibling
  ``week6/data`` of the original course material) -> download to
  ``demos/data`` through ``torchvision.datasets.CIFAR10(download=True)``.
* Split: 45,000 train / 5,000 validation / 10,000 test. The validation indices
  come from ``torch.randperm(50_000, generator=torch.Generator().manual_seed(42))``
  so the split is reproducible without touching the test split.
* The checkpoint stores the model ``state_dict`` plus the metadata Week 8 needs
  to export the model (fixed input shape, class names, normalization, opset
  recipe is not needed here; Week 8 creates the ONNX file).
"""

from __future__ import annotations

import os
import random
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torchvision
from PIL import Image
from torch.utils.data import DataLoader, Subset
from torchvision import datasets, transforms

SEED = 42

DEMO_DIR = Path(__file__).resolve().parent
MODULE_DIR = DEMO_DIR.parent
ARTIFACTS_DIR = DEMO_DIR / "artifacts"
ASSETS_DIR = DEMO_DIR / "assets"
DEFAULT_CHECKPOINT = ARTIFACTS_DIR / "cifar10_cnn.pth"
DEFAULT_SAMPLE_IMAGE = ASSETS_DIR / "sample_image.jpg"

CIFAR_MEAN = (0.4914, 0.4822, 0.4465)
CIFAR_STD = (0.2470, 0.2435, 0.2616)

CLASS_NAMES = [
    "airplane",
    "automobile",
    "bird",
    "cat",
    "deer",
    "dog",
    "frog",
    "horse",
    "ship",
    "truck",
]

TRAIN_SIZE = 45_000
VAL_SIZE = 5_000
TEST_SIZE = 10_000
BATCH_SIZE = 64
NUM_EPOCHS = 8
LEARNING_RATE = 0.001

#: Parameter count of the CIFAR10CNN defined below.
PARAM_COUNT = 666_538


def get_device() -> torch.device:
    """Return CUDA when available, otherwise CPU."""
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def set_seed(seed: int = SEED) -> None:
    """Seed Python, NumPy, and PyTorch for a reproducible run."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def _has_cifar(root: Path) -> bool:
    """True when *root* already contains the extracted CIFAR-10 batches."""
    return (root / "cifar-10-batches-py" / "test_batch").is_file()


def _repo_week6_data() -> Path | None:
    """Return the sibling ``week6/data`` folder if the repository layout exists."""
    try:
        return MODULE_DIR.parents[2] / "week6" / "data"
    except IndexError:  # module copied outside the course repository
        return None


def resolve_cifar_root() -> tuple[Path, str, bool]:
    """Choose the CIFAR-10 root directory.

    Returns ``(root, label, download)`` where *label* is a short, relative or
    environment-based description safe to print in notebooks and *download*
    tells torchvision whether it may fetch the dataset into *root*.
    """
    env_root = os.environ.get("W06_DATA_ROOT")
    if env_root:
        path = Path(env_root)
        return path, "W06_DATA_ROOT", not _has_cifar(path)

    candidates: list[tuple[Path, str]] = [
        (DEMO_DIR / "data", "demos/data"),
        (MODULE_DIR / "data", "module data/"),
    ]
    week6_data = _repo_week6_data()
    if week6_data is not None:
        candidates.append((week6_data, "week6/data"))

    for path, label in candidates:
        if _has_cifar(path):
            return path, label, False

    return DEMO_DIR / "data", "demos/data", True


def build_transforms() -> tuple[transforms.Compose, transforms.Compose]:
    """Return the training (augmented) and evaluation transforms."""
    train_transform = transforms.Compose(
        [
            transforms.RandomCrop(32, padding=4),
            transforms.RandomHorizontalFlip(p=0.5),
            transforms.ToTensor(),
            transforms.Normalize(mean=CIFAR_MEAN, std=CIFAR_STD),
        ]
    )
    eval_transform = transforms.Compose(
        [
            transforms.ToTensor(),
            transforms.Normalize(mean=CIFAR_MEAN, std=CIFAR_STD),
        ]
    )
    return train_transform, eval_transform


def make_inference_transform() -> transforms.Compose:
    """Transform a single image for inference (resize, tensor, normalize)."""
    return transforms.Compose(
        [
            transforms.Resize((32, 32)),
            transforms.ToTensor(),
            transforms.Normalize(mean=CIFAR_MEAN, std=CIFAR_STD),
        ]
    )


def load_datasets(
    seed: int = SEED,
    val_size: int = VAL_SIZE,
) -> dict[str, object]:
    """Build the train/validation/test datasets and record the split.

    Two views over the same 50,000 training images are created so the
    validation split is evaluated with the clean transform while the training
    split uses augmentation. Only index lists are split, never the images.
    """
    root, label, download = resolve_cifar_root()
    train_transform, eval_transform = build_transforms()

    train_augmented = datasets.CIFAR10(
        root=root, train=True, download=download, transform=train_transform
    )
    train_clean = datasets.CIFAR10(
        root=root, train=True, download=False, transform=eval_transform
    )
    test_set = datasets.CIFAR10(
        root=root, train=False, download=download, transform=eval_transform
    )

    split_generator = torch.Generator().manual_seed(seed)
    permuted = torch.randperm(len(train_augmented), generator=split_generator).tolist()
    val_indices = permuted[:val_size]
    train_indices = permuted[val_size:]

    return {
        "root_label": label,
        "train_set": Subset(train_augmented, train_indices),
        "val_set": Subset(train_clean, val_indices),
        "test_set": test_set,
        "train_indices": train_indices,
        "val_indices": val_indices,
        "class_names": list(train_augmented.classes),
        "train_transform": train_transform,
        "eval_transform": eval_transform,
    }


def seed_worker(worker_id: int) -> None:
    """Give Python and NumPy inside each DataLoader worker a deterministic seed."""
    worker_seed = torch.initial_seed() % 2**32
    np.random.seed(worker_seed)
    random.seed(worker_seed)


def make_loaders(
    train_set,
    val_set,
    test_set,
    *,
    batch_size: int = BATCH_SIZE,
    eval_batch_size: int = 128,
    device: torch.device | None = None,
    num_workers: int | None = None,
    seed: int = SEED,
) -> tuple[DataLoader, DataLoader, DataLoader]:
    """Create the training, validation, and test DataLoaders."""
    if device is None:
        device = get_device()
    if num_workers is None:
        num_workers = 2 if os.name != "nt" else 0
    pin_memory = device.type == "cuda"
    loader_generator = torch.Generator().manual_seed(seed)

    train_loader = DataLoader(
        train_set,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
        pin_memory=pin_memory,
        worker_init_fn=seed_worker,
        generator=loader_generator,
    )
    val_loader = DataLoader(
        val_set,
        batch_size=eval_batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=pin_memory,
        worker_init_fn=seed_worker,
    )
    test_loader = DataLoader(
        test_set,
        batch_size=eval_batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=pin_memory,
        worker_init_fn=seed_worker,
    )
    return train_loader, val_loader, test_loader


class CIFAR10CNN(nn.Module):
    """Compact VGG-style CNN for 32x32 colour images (666,538 parameters)."""

    def __init__(self, num_classes: int = 10) -> None:
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(3, 32, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.Conv2d(32, 32, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(kernel_size=2, stride=2),
            nn.Conv2d(32, 64, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.Conv2d(64, 64, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(kernel_size=2, stride=2),
            nn.Conv2d(64, 128, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(kernel_size=2, stride=2),
        )
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Linear(128 * 4 * 4, 256),
            nn.ReLU(),
            nn.Dropout(p=0.4),
            nn.Linear(256, num_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        features = self.features(x)
        logits = self.classifier(features)
        return logits


def count_parameters(model: nn.Module) -> int:
    """Count trainable parameters."""
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


@torch.no_grad()
def evaluate(model: nn.Module, loader: DataLoader, criterion: nn.Module, device: torch.device):
    """Return average loss (weighted by batch size) and accuracy for one pass."""
    model.eval()
    total_loss = 0.0
    correct = 0
    total = 0
    for images, labels in loader:
        images = images.to(device, non_blocking=True)
        labels = labels.to(device, non_blocking=True)
        logits = model(images)
        loss = criterion(logits, labels)
        total_loss += loss.item() * images.size(0)
        correct += (logits.argmax(dim=1) == labels).sum().item()
        total += images.size(0)
    return total_loss / total, correct / total


@torch.no_grad()
def collect_predictions(model: nn.Module, loader: DataLoader, device: torch.device):
    """Return true labels, predicted labels, and softmax probabilities."""
    model.eval()
    all_true: list[torch.Tensor] = []
    all_pred: list[torch.Tensor] = []
    all_probs: list[torch.Tensor] = []
    for images, labels in loader:
        images = images.to(device, non_blocking=True)
        logits = model(images)
        probabilities = torch.softmax(logits, dim=1)
        all_true.append(labels.cpu())
        all_pred.append(probabilities.argmax(dim=1).cpu())
        all_probs.append(probabilities.cpu())
    return (
        torch.cat(all_true).numpy(),
        torch.cat(all_pred).numpy(),
        torch.cat(all_probs).numpy(),
    )


def denormalize(
    tensor: torch.Tensor,
    mean: tuple[float, float, float] = CIFAR_MEAN,
    std: tuple[float, float, float] = CIFAR_STD,
) -> np.ndarray:
    """Convert a normalized CHW tensor to an HWC float image in [0, 1]."""
    mean_t = torch.tensor(mean, dtype=tensor.dtype).view(3, 1, 1)
    std_t = torch.tensor(std, dtype=tensor.dtype).view(3, 1, 1)
    image = (tensor.detach().cpu() * std_t + mean_t).clamp(0.0, 1.0)
    return image.permute(1, 2, 0).numpy()


def save_checkpoint(
    path: Path | str,
    model: nn.Module,
    *,
    test_accuracy: float,
    epochs: int,
    class_names: list[str] | None = None,
    config: dict | None = None,
) -> dict:
    """Save the state dict plus metadata needed for reload and Week 8 export."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    class_names = list(class_names or CLASS_NAMES)
    checkpoint = {
        "format_version": "week06-v1",
        "model_name": "CIFAR10CNN",
        "model_state_dict": model.state_dict(),
        "class_names": class_names,
        "num_classes": len(class_names),
        "input_shape": [1, 3, 32, 32],
        "normalization": {"mean": list(CIFAR_MEAN), "std": list(CIFAR_STD)},
        "preprocessing": [
            "PIL RGB",
            "resize 32x32 at inference",
            "ToTensor: HWC uint8 -> CHW float32 in [0, 1]",
            "Normalize(mean=(0.4914, 0.4822, 0.4465), std=(0.2470, 0.2435, 0.2616))",
        ],
        "dataset": "CIFAR-10",
        "params": count_parameters(model),
        "test_accuracy": float(test_accuracy),
        "epochs": int(epochs),
        "seed": SEED,
        "library_versions": {
            "torch": str(torch.__version__),
            "torchvision": str(torchvision.__version__),
        },
        "export_ready": True,
    }
    if config:
        checkpoint["training_config"] = config
    torch.save(checkpoint, path)
    return checkpoint


def load_checkpoint(
    path: Path | str = DEFAULT_CHECKPOINT,
    device: torch.device | None = None,
) -> tuple[CIFAR10CNN, dict]:
    """Load CIFAR10CNN and its metadata from a trusted checkpoint."""
    if device is None:
        device = get_device()
    checkpoint = torch.load(path, map_location=device, weights_only=True)
    model = CIFAR10CNN(num_classes=len(checkpoint["class_names"])).to(device)
    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()
    return model, checkpoint


def predict_image(
    image_path: Path | str,
    model: nn.Module,
    class_names: list[str] | None = None,
    device: torch.device | None = None,
    top_k: int = 3,
):
    """Return the displayable RGB image and top-k (class, probability) pairs."""
    if device is None:
        device = get_device()
    class_names = list(class_names or CLASS_NAMES)
    display_image = Image.open(image_path).convert("RGB")
    transform = make_inference_transform()
    input_tensor = transform(display_image).unsqueeze(0).to(device)

    model.eval()
    with torch.no_grad():
        logits = model(input_tensor)
        probabilities = torch.softmax(logits, dim=1)[0]

    values, indices = torch.topk(probabilities, k=top_k)
    results = [
        (class_names[int(index)], float(value))
        for value, index in zip(values.cpu(), indices.cpu())
    ]
    return display_image, results
