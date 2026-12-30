"""Week 4 shared helpers: deterministic two-moons data and plotting utilities.

The notebook demonstrations and the instructor's live-coding session use this
module for two things only: generating the synthetic two-moons dataset and
drawing the decision boundary. All network mathematics (forward pass, loss,
backpropagation, gradient descent) is written out explicitly in the demo
notebooks so students can read every line.

No network access, no absolute paths, and no hidden state: every function takes
an explicit seed where randomness is involved.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np

SEED = 42

PACKAGE_DIR = Path(__file__).resolve().parent
ARTIFACTS_DIR = PACKAGE_DIR / "artifacts"
ASSETS_DIR = PACKAGE_DIR / "assets"

# Colourblind-safe categorical palette (validated order: blue, orange, aqua,
# yellow, magenta). Used consistently across figures and slides.
BLUE = "#2a78d6"
ORANGE = "#eb6834"
AQUA = "#1baf7a"
YELLOW = "#eda100"
MAGENTA = "#e87ba4"
SERIES = [BLUE, ORANGE, AQUA, YELLOW, MAGENTA]


def make_two_moons(n_samples: int = 500, noise: float = 0.18, seed: int = SEED):
    """Return a deterministic two-moons binary classification dataset.

    Class 0 lies on the upper half-circle ``(cos t, sin t)`` and class 1 on the
    lower half-circle ``(1 - cos t, 0.5 - sin t)``, both for ``t`` in [0, pi].
    Gaussian noise is added to every coordinate, then the rows are shuffled.

    Parameters
    ----------
    n_samples : int
        Total number of points (split as evenly as possible between classes).
    noise : float
        Standard deviation of the Gaussian coordinate noise.
    seed : int
        Seed for ``numpy.random.default_rng``.

    Returns
    -------
    X : ndarray of shape (n_samples, 2)
    y : ndarray of shape (n_samples,) with values 0 or 1
    """
    if n_samples < 2:
        raise ValueError("n_samples must be at least 2")
    rng = np.random.default_rng(seed)
    n0 = n_samples // 2
    n1 = n_samples - n0

    t0 = rng.uniform(0.0, np.pi, n0)
    t1 = rng.uniform(0.0, np.pi, n1)
    x0 = np.stack([np.cos(t0), np.sin(t0)], axis=1)
    x1 = np.stack([1.0 - np.cos(t1), 0.5 - np.sin(t1)], axis=1)

    X = np.vstack([x0, x1])
    y = np.concatenate([np.zeros(n0, dtype=int), np.ones(n1, dtype=int)])
    X = X + rng.normal(0.0, noise, size=X.shape)
    order = rng.permutation(n_samples)
    return X[order], y[order]


def stratified_split_indices(
    y,
    fractions: dict[str, float] | None = None,
    seed: int = SEED,
) -> dict[str, np.ndarray]:
    """Return shuffled, class-stratified row indices for a train/val/test split.

    Fractions are applied per class, so every subset keeps the class balance of
    the full dataset. The last fraction in the mapping receives the remainder,
    which guarantees that every row is assigned exactly once.

    Parameters
    ----------
    y : array-like
        Class labels.
    fractions : dict, optional
        Mapping of split name to fraction, for example
        ``{"train": 0.6, "val": 0.2, "test": 0.2}``. Defaults to 60/20/20.
    seed : int
        Seed for the per-class permutations.

    Returns
    -------
    dict[str, ndarray]
        Mapping of split name to sorted integer indices.
    """
    if fractions is None:
        fractions = {"train": 0.6, "val": 0.2, "test": 0.2}
    names = list(fractions)
    total = float(sum(fractions.values()))
    if not np.isclose(total, 1.0):
        raise ValueError(f"split fractions must sum to 1, got {total}")

    y = np.asarray(y).ravel()
    rng = np.random.default_rng(seed)
    parts: dict[str, list[np.ndarray]] = {name: [] for name in names}
    for cls in np.unique(y):
        idx = rng.permutation(np.where(y == cls)[0])
        start = 0
        for i, name in enumerate(names):
            if i == len(names) - 1:
                count = len(idx) - start
            else:
                count = int(round(len(idx) * fractions[name]))
            parts[name].append(idx[start : start + count])
            start += count
    return {name: np.sort(np.concatenate(chunks)) for name, chunks in parts.items()}


def fit_standardizer(X_train):
    """Return per-feature mean and standard deviation computed on the train set."""
    X_train = np.asarray(X_train, dtype=float)
    mean = X_train.mean(axis=0)
    std = X_train.std(axis=0)
    if np.any(std == 0):
        raise ValueError("a feature has zero standard deviation in the training set")
    return mean, std


def apply_standardizer(X, mean, std):
    """Standardize ``X`` with statistics fitted on the training set only."""
    return (np.asarray(X, dtype=float) - mean) / std


def plot_decision_boundary(
    ax,
    X,
    y,
    predict_proba,
    title: str = "Decision boundary",
    grid_size: int = 160,
    pad: float = 0.4,
    show_legend: bool = True,
):
    """Draw a filled probability field and the 0.5 contour for a 2D classifier.

    ``predict_proba`` receives an array of shape (n, 2) and returns a 1D array
    of probabilities for class 1. Class 0 is blue with circle markers; class 1
    is orange with triangle markers, so identity never relies on colour alone.
    """
    import matplotlib.pyplot as plt
    from matplotlib.colors import LinearSegmentedColormap

    X = np.asarray(X, dtype=float)
    y = np.asarray(y).ravel()

    x_min, x_max = X[:, 0].min() - pad, X[:, 0].max() + pad
    y_min, y_max = X[:, 1].min() - pad, X[:, 1].max() + pad
    xx, yy = np.meshgrid(
        np.linspace(x_min, x_max, grid_size),
        np.linspace(y_min, y_max, grid_size),
    )
    grid = np.column_stack([xx.ravel(), yy.ravel()])
    probs = np.asarray(predict_proba(grid), dtype=float).reshape(xx.shape)

    cmap = LinearSegmentedColormap.from_list("w4_boundary", [BLUE, "#f1f5f9", ORANGE])
    ax.contourf(xx, yy, probs, levels=np.linspace(0.0, 1.0, 11), cmap=cmap, alpha=0.55)
    ax.contour(xx, yy, probs, levels=[0.5], colors="#0f172a", linewidths=1.4)

    for cls, colour, marker, label in [
        (0, BLUE, "o", "Class 0"),
        (1, ORANGE, "^", "Class 1"),
    ]:
        mask = y == cls
        ax.scatter(
            X[mask, 0],
            X[mask, 1],
            s=30,
            c=colour,
            marker=marker,
            edgecolors="white",
            linewidths=0.7,
            label=label,
            zorder=3,
        )

    ax.set_xlim(x_min, x_max)
    ax.set_ylim(y_min, y_max)
    ax.set_xlabel("Feature 1 (standardized)")
    ax.set_ylabel("Feature 2 (standardized)")
    ax.set_title(title)
    ax.grid(alpha=0.18, linewidth=0.6)
    if show_legend:
        ax.legend(loc="upper right", fontsize=9, frameon=True)
    return ax
