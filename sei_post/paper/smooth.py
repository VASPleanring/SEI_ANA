"""Smoothing helpers: NaN-aware Gaussian along a grid (clock.py) and along z (zones.py, tables.py)."""
from __future__ import annotations

import numpy as np


def nan_gauss(y, sigma_pts):
    """Kernel-weighted mean of the finite neighbours (sigma in grid points); NaN where no neighbour exists."""
    y = np.asarray(y, float)
    if sigma_pts <= 0 or y.size < 3:
        return y.copy()
    ok = np.isfinite(y)
    if not ok.any():
        return y.copy()
    h = int(np.ceil(4 * sigma_pts))
    k = np.exp(-0.5 * (np.arange(-h, h + 1) / sigma_pts) ** 2)
    n = y.size
    num = np.convolve(np.where(ok, y, 0.0), k)[h:h + n]
    den = np.convolve(ok.astype(float), k)[h:h + n]
    return np.where(den > 0.3, num / np.maximum(den, 1e-300), np.nan)


def gauss_z(y, dz, sigma_A):
    if sigma_A <= 0:
        return np.asarray(y, float)
    y = np.asarray(y, float)
    s = float(sigma_A) / float(dz)
    h = int(np.ceil(4 * s))
    k = np.exp(-0.5 * (np.arange(-h, h + 1) / s) ** 2)
    k /= k.sum()
    return np.convolve(np.nan_to_num(y), k)[h:h + y.size]
