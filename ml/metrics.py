"""Evaluation maths. NumPy only, so every number can be checked in a unit test."""

from __future__ import annotations

import numpy as np


def softmax(logits: np.ndarray, temperature: float = 1.0) -> np.ndarray:
    z = logits / temperature
    z = z - z.max(1, keepdims=True)
    e = np.exp(z)
    return e / e.sum(1, keepdims=True)


def confusion(y: np.ndarray, pred: np.ndarray, k: int) -> np.ndarray:
    return np.bincount(y * k + pred, minlength=k * k).reshape(k, k)


def per_class(cm: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    tp = np.diag(cm).astype(float)
    precision = tp / np.maximum(cm.sum(0), 1)
    recall = tp / np.maximum(cm.sum(1), 1)
    f1 = 2 * tp / np.maximum(cm.sum(0) + cm.sum(1), 1)
    return precision, recall, f1


def accuracy(y: np.ndarray, pred: np.ndarray) -> float:
    return float((y == pred).mean())


def macro_f1(y: np.ndarray, pred: np.ndarray, k: int) -> float:
    cm = confusion(y, pred, k)
    present = cm.sum(1) > 0
    return float(per_class(cm)[2][present].mean())


def bootstrap_ci(y, pred, metric, rounds: int = 2000, seed: int = 0) -> list[float]:
    """95% percentile interval: how much the score could move with a different test set."""
    rng = np.random.default_rng(seed)
    scores = [metric(y[i], pred[i]) for i in rng.integers(0, len(y), (rounds, len(y)))]
    return [float(v) for v in np.percentile(scores, [2.5, 97.5])]


def ece(probs: np.ndarray, y: np.ndarray, bins: int = 10) -> float:
    """Expected calibration error: average gap between confidence and accuracy."""
    conf, hit = probs.max(1), probs.argmax(1) == y
    which = np.minimum((conf * bins).astype(int), bins - 1)
    return float(sum(abs(hit[which == b].mean() - conf[which == b].mean()) * (which == b).mean()
                     for b in np.unique(which)))


def fit_temperature(logits: np.ndarray, y: np.ndarray) -> float:
    """One-parameter calibration by grid search on validation log loss."""
    grid = np.exp(np.linspace(np.log(0.25), np.log(8), 400))
    nll = [-np.log(softmax(logits, t)[np.arange(len(y)), y] + 1e-12).mean() for t in grid]
    return float(grid[int(np.argmin(nll))])


def pick_threshold(probs: np.ndarray, y: np.ndarray, target: float = 0.95, min_coverage: float = 0.5) -> float:
    """Lowest confidence at which auto-accepted predictions reach the target accuracy.

    Falls back to the most accurate threshold that still covers `min_coverage` of images.
    """
    conf, hit = probs.max(1), probs.argmax(1) == y
    best = (-1.0, 0.5)
    for t in np.arange(0.30, 0.991, 0.01):
        take = conf >= t
        if take.mean() < min_coverage:
            break
        acc = float(hit[take].mean())
        if acc >= target:
            return round(float(t), 2)
        best = max(best, (acc, float(t)))
    return round(best[1], 2)
