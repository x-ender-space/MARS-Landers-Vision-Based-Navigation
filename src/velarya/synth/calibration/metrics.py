"""Gap metrics between synthetic and real descent crops (companion spec §9).

Avoid eye-tuning: the renderer is fit by *metric*. FID/KID use torch-fidelity when available
(Spark); the always-available numpy metrics here (histogram, power-spectral-density, edge
density, and a 1-NN domain-classifier AUC) drive the laptop-testable calibration and the
acceptance gate (AUC -> 0.5 means indistinguishable).
"""

from __future__ import annotations

import numpy as np


def histogram_distance(a: np.ndarray, b: np.ndarray, bins: int = 64) -> float:
    """L1 distance between normalized intensity histograms."""
    rng = (min(a.min(), b.min()), max(a.max(), b.max()))
    ha, _ = np.histogram(a, bins=bins, range=rng, density=True)
    hb, _ = np.histogram(b, bins=bins, range=rng, density=True)
    return float(np.abs(ha - hb).sum() / bins)


def _radial_psd(img: np.ndarray) -> np.ndarray:
    f = np.fft.fftshift(np.abs(np.fft.fft2(img - img.mean())) ** 2)
    h, w = f.shape
    yy, xx = np.mgrid[0:h, 0:w]
    r = np.hypot(xx - w / 2, yy - h / 2).astype(int)
    nbin = min(h, w) // 2
    prof = np.array([f[r == i].mean() if np.any(r == i) else 0.0 for i in range(nbin)])
    return prof / (prof.sum() + 1e-12)


def psd_distance(a: np.ndarray, b: np.ndarray) -> float:
    """L1 distance between normalized radial power-spectral-density profiles."""
    pa, pb = _radial_psd(a), _radial_psd(b)
    n = min(len(pa), len(pb))
    return float(np.abs(pa[:n] - pb[:n]).sum())


def edge_density(img: np.ndarray) -> float:
    """Fraction of gradient magnitude above a robust threshold (texture proxy)."""
    gx = np.diff(img, axis=1)
    gy = np.diff(img, axis=0)
    g = np.hypot(gx[:-1, :], gy[:, :-1])
    thr = np.median(g) + np.std(g)
    return float((g > thr).mean())


def domain_classifier_auc(real: list[np.ndarray], synth: list[np.ndarray]) -> float:
    """1-NN leave-one-out AUC-proxy: accuracy of telling real from synth by feature distance.

    ~0.5 means indistinguishable (calibration target); ~1.0 means trivially separable.
    Features: [mean, std, edge_density, psd low/high ratio].
    """
    def feats(im):
        p = _radial_psd(im)
        lo = p[: len(p) // 4].sum()
        hi = p[len(p) // 2 :].sum()
        return np.array([im.mean(), im.std(), edge_density(im), hi / (lo + 1e-9)])

    X = np.array([feats(i) for i in real] + [feats(i) for i in synth])
    y = np.array([0] * len(real) + [1] * len(synth))
    X = (X - X.mean(0)) / (X.std(0) + 1e-9)
    correct = 0
    for i in range(len(X)):
        d = np.linalg.norm(X - X[i], axis=1)
        d[i] = np.inf
        correct += int(y[int(np.argmin(d))] == y[i])
    return float(correct / len(X))  # 0.5 = indistinguishable


def gap_metric(real: np.ndarray, synth: np.ndarray) -> float:
    """Composite scalar gap (lower is better) for the calibration optimizer."""
    return (
        histogram_distance(real, synth)
        + psd_distance(real, synth)
        + abs(edge_density(real) - edge_density(synth))
    )
