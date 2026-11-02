"""Linear probe on frozen features (feature-quality metric).

A multinomial logistic-regression probe trained on frozen FM features; accuracy on a
held-out split reflects how linearly-separable the terrain/hazard/thermal-inertia structure
is in the representation. Pure numpy (gradient-descent softmax) so it runs on the laptop.
"""

from __future__ import annotations

import numpy as np


def _softmax(z: np.ndarray) -> np.ndarray:
    z = z - z.max(axis=1, keepdims=True)
    e = np.exp(z)
    return e / e.sum(axis=1, keepdims=True)


def linear_probe_accuracy(
    feat_train: np.ndarray,
    y_train: np.ndarray,
    feat_val: np.ndarray,
    y_val: np.ndarray,
    *,
    epochs: int = 300,
    lr: float = 0.1,
    l2: float = 1e-4,
    seed: int = 0,
) -> float:
    rng = np.random.default_rng(seed)
    n_classes = int(max(y_train.max(), y_val.max())) + 1
    d = feat_train.shape[1]
    # standardize features with train stats
    mu, sd = feat_train.mean(0), feat_train.std(0) + 1e-8
    xt = (feat_train - mu) / sd
    xv = (feat_val - mu) / sd
    w = rng.normal(scale=0.01, size=(d, n_classes))
    b = np.zeros(n_classes)
    yt = np.eye(n_classes)[y_train]
    n = xt.shape[0]
    for _ in range(epochs):
        p = _softmax(xt @ w + b)
        grad_w = xt.T @ (p - yt) / n + l2 * w
        grad_b = (p - yt).mean(0)
        w -= lr * grad_w
        b -= lr * grad_b
    pred = np.argmax(xv @ w + b, axis=1)
    return float((pred == y_val).mean())
