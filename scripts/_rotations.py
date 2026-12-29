"""Rotation variants for the KV rotation ablation (NumPy only).

Every variant is an orthogonal matrix ``R`` per KV head, used in the cache's
row-vector convention: codes are taken from ``x @ R.T`` and decoded with
``@ R``. Seeding follows the library: one generator per layer,
``default_rng(seed + layer * 1000)``, consumed head by head, so ``wht_so4``
reproduces the matrices of ``IsoQuantKVCache`` and ``dense`` those of
``TurboQuantKVCache``.

=========  ==============================================================
none       identity
wht        fixed Walsh-Hadamard transform H
rwht       H S, with S a random +/-1 diagonal (randomized Hadamard)
so4        B, block diagonal with a random SO(4) block per 4 coordinates
conj       as so4 with one quaternion per block, v -> q v conj(q)
wht_so4    B H, the IsoQuantKVCache default
rwht_so4   B H S
dense      Q from the QR factorization of a Gaussian matrix
=========  ==============================================================
"""

from __future__ import annotations

import math

import numpy as np

VARIANTS = ("none", "wht", "rwht", "so4", "conj", "wht_so4", "rwht_so4", "dense")
UNSEEDED = ("none", "wht")


def hadamard(d: int) -> np.ndarray:
    if d < 1 or d & (d - 1):
        raise ValueError(f"Hadamard size must be a power of 2, got {d}")
    h = np.array([[1.0]], dtype=np.float32)
    while h.shape[0] < d:
        h = np.block([[h, h], [h, -h]]) / np.sqrt(2.0)
    return h.astype(np.float32)


def _left(q: np.ndarray) -> np.ndarray:
    """Matrices L with L @ v = q v (Hamilton product), for q of shape (n, 4)."""
    w, x, y, z = q.T
    return np.array([[w, -x, -y, -z], [x, w, -z, y], [y, z, w, -x], [z, -y, x, w]]).transpose(2, 0, 1)


def _right_conj(q: np.ndarray) -> np.ndarray:
    """Matrices M with M @ v = v conj(q)."""
    w, x, y, z = q.T
    return np.array([[w, x, y, z], [-x, w, -z, y], [-y, z, w, -x], [-z, -y, x, w]]).transpose(2, 0, 1)


def _blocks(d: int, rng: np.random.Generator, single: bool) -> np.ndarray:
    if d % 4:
        raise ValueError(f"block rotations need a dimension divisible by 4, got {d}")
    n = d // 4
    q = rng.normal(size=(n, 1 if single else 2, 4)).astype(np.float32)
    q /= np.linalg.norm(q, axis=-1, keepdims=True) + 1e-8
    m = _left(q[:, 0]) @ _right_conj(q[:, -1])
    out = np.zeros((d, d), dtype=np.float32)
    for b in range(n):
        out[4 * b : 4 * b + 4, 4 * b : 4 * b + 4] = m[b]
    return out


def build(variant: str, num_heads: int, d: int, seed: int = 42, layer: int = 0) -> np.ndarray:
    """Rotation matrices ``R`` of shape (num_heads, d, d)."""
    if variant not in VARIANTS:
        raise ValueError(f"unknown rotation {variant!r}; expected one of {VARIANTS}")
    rng = np.random.default_rng(seed + layer * 1000)
    out = []
    for _ in range(num_heads):
        if variant == "dense":
            r = np.linalg.qr(rng.normal(size=(d, d)).astype(np.float32))[0]
        else:
            r = np.eye(d, dtype=np.float32)
            if variant in ("so4", "conj", "wht_so4", "rwht_so4"):
                r = _blocks(d, rng, single=variant == "conj")
            if "wht" in variant:
                r = r @ hadamard(d)
            if variant.startswith("rwht"):
                r = r * rng.choice(np.array([-1.0, 1.0], dtype=np.float32), size=d)
        out.append(r.astype(np.float32))
    return np.stack(out)


def gaussian_codebook(d: int, bits: int) -> tuple[np.ndarray, np.ndarray]:
    """Lloyd-Max centroids and boundaries for N(0, 1/d), the large-d marginal of
    a uniformly random unit vector."""
    n = 2**bits
    c = np.linspace(-1.5, 1.5, n)

    def pdf(x):
        return np.exp(-0.5 * x * x) / math.sqrt(2 * math.pi)

    def cdf(x):
        return np.array([0.5 * (1 + math.erf(v / math.sqrt(2))) for v in x])

    for _ in range(5000):
        b = np.concatenate([[-40.0], (c[1:] + c[:-1]) / 2, [40.0]])
        new = (pdf(b[:-1]) - pdf(b[1:])) / (cdf(b[1:]) - cdf(b[:-1]))
        done = np.abs(new - c).max() < 1e-10
        c = new
        if done:
            break
    s = 1 / math.sqrt(d)
    return (c * s).astype(np.float32), ((c[1:] + c[:-1]) / 2 * s).astype(np.float32)


def configurations(seeds: int = 5, minor_seeds: int = 2) -> list[dict]:
    """The ablation grid. ``bits_per_value`` is the packed rate at dimension d
    (codes plus a 16-bit norm, or group scale and bias), filled by ``rate``."""
    out = [dict(kind="affine", bits=b) for b in (3, 4)]
    out += [dict(kind=k, bits=3) for k in UNSEEDED]
    for k in ("rwht", "wht_so4", "rwht_so4", "dense"):
        out += [dict(kind=k, bits=3, seed=42 + i) for i in range(seeds)]
    for k in ("so4", "conj"):
        out += [dict(kind=k, bits=3, seed=42 + i) for i in range(minor_seeds)]
    out += [dict(kind="wht", bits=4), dict(kind="wht_so4", bits=4, seed=42), dict(kind="dense", bits=4, seed=42)]
    out += [
        dict(kind="wht", bits=3, codebook="gauss"),
        dict(kind="wht_so4", bits=3, seed=42, codebook="gauss"),
        dict(kind="dense", bits=3, seed=42, codebook="gauss"),
    ]
    return out


def label(c: dict) -> str:
    s = f"{c['kind']}:{c['bits']}"
    if c.get("codebook"):
        s += f":{c['codebook']}"
    return s + (f"#{c['seed']}" if "seed" in c else "")


def rate(c: dict, d: int, group: int = 64) -> float:
    return c["bits"] + (32 / group if c["kind"] == "affine" else 16 / d)
