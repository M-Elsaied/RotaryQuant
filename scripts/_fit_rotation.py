"""Fit block rotations and scalar codebooks to recorded KV vectors (MLX).

A fitted rotation is ``R = B H``: the Walsh-Hadamard transform followed by a
block-diagonal ``B`` with one n x n rotation per n coordinates and KV head.
``n = 4`` gives SO(4) blocks (every SO(4) matrix is a pair of unit quaternions),
``n = d`` a full rotation. ``B`` starts at the identity, so the starting point
is the plain Hadamard transform, and minimizes the squared rounding error of the
unit-norm vectors by gradient descent on the rotation group. The step with the
lowest error on the fitting data is kept.
"""

from __future__ import annotations

import mlx.core as mx
import numpy as np

import _rotations as rot


def unit(x):
    return x / mx.maximum(mx.linalg.norm(x, axis=-1, keepdims=True), 1e-8)


def quantize(z, centroids, boundaries):
    idx = mx.zeros(z.shape, dtype=mx.uint8)
    for b in boundaries.tolist():
        idx = idx + (z > b).astype(mx.uint8)
    return centroids[idx]


def _orthogonalize(r, steps=3):
    """Nearest rotation to an almost orthogonal matrix (Newton iteration)."""
    eye = mx.eye(r.shape[-1])
    for _ in range(steps):
        r = 0.5 * r @ (3 * eye - mx.swapaxes(r, -1, -2) @ r)
    return r


def fit_blocks(x, n, codebook, steps=200, lr=0.5, momentum=0.9):
    """Fit ``B`` on unit vectors ``x`` of shape (heads, N, d).

    Returns the rotations ``B H`` (heads, d, d) as float32 NumPy, and the
    relative error on ``x`` before and after fitting.
    """
    h, count, d = x.shape
    cb, bd = mx.array(codebook[0]), mx.array(codebook[1])
    y = (x @ mx.array(rot.hadamard(d))).reshape(h, count, d // n, n).transpose(0, 2, 1, 3)
    r = mx.broadcast_to(mx.eye(n), (h, d // n, n, n))
    vel, best, best_r, first = mx.zeros(r.shape), None, r, None
    for i in range(steps + 1):
        z = y @ mx.swapaxes(r, -1, -2)
        e = z - quantize(z, cb, bd)
        err = mx.sum(e * e, axis=(1, 2, 3)) / count  # per head
        g = mx.swapaxes(e, -1, -2) @ z * (d / count)
        first = err if first is None else first
        if best is None:
            best = err
        else:
            better = err < best
            best = mx.where(better, err, best)
            best_r = mx.where(better[:, None, None, None], r, best_r)
        vel = momentum * vel + (g - mx.swapaxes(g, -1, -2)) / 2
        a = lr * (1 - i / steps) * vel
        # Bounded steps keep the iterate where _orthogonalize converges.
        a = a * mx.minimum(1.0, 0.5 / mx.maximum(mx.linalg.norm(a, axis=(-2, -1), keepdims=True), 1e-12))
        r = _orthogonalize(r - a @ r)
        mx.eval(r, vel, best, best_r)
    b = np.array(_orthogonalize(best_r))
    out = np.zeros((h, d, d), dtype=np.float32)
    for k in range(d // n):
        out[:, n * k : n * k + n, n * k : n * k + n] = b[:, k]
    return out @ rot.hadamard(d), float(first.mean()), float(best.mean())


def fit_codebook(x, codebook, steps=100, r=None):
    """Lloyd iterations for one codebook per layer after rotation ``r`` (heads, d, d),
    by default the Hadamard transform."""
    r = mx.array(rot.hadamard(x.shape[-1]) if r is None else r)
    z = np.sort(np.array(x @ mx.swapaxes(r, -1, -2)).ravel().astype(np.float64))
    total, c = np.concatenate([[0.0], np.cumsum(z)]), np.array(codebook[0], dtype=np.float64)
    for _ in range(steps):
        i = np.concatenate([[0], np.searchsorted(z, (c[1:] + c[:-1]) / 2), [len(z)]])
        size = np.diff(i)
        c = np.where(size > 0, np.diff(total[i]) / np.maximum(size, 1), c)
    return c.astype(np.float32), ((c[1:] + c[:-1]) / 2).astype(np.float32)


def error(x, r, codebook):
    """Mean relative squared error of rounding ``x`` after rotation ``r``."""
    z = x @ mx.swapaxes(mx.array(r), -1, -2)
    e = z - quantize(z, mx.array(codebook[0]), mx.array(codebook[1]))
    return float(mx.mean(mx.sum(e * e, axis=-1)))
