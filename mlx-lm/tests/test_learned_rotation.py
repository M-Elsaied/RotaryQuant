"""Fitting block rotations (scripts/_fit_rotation.py) and the scoring run on top of it."""

import json
import os
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import mlx.core as mx
import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT / "scripts"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import _fit_rotation as fit  # noqa: E402
import _rotations as rot  # noqa: E402
import learned_rotation  # noqa: E402
import rotation_ablation  # noqa: E402
from mlx_lm.models.mlx_turboquant import get_default_codebook_dir, load_codebook  # noqa: E402
from test_kv_scoring import ENV, _tiny_model  # noqa: E402

CB = [np.array(a) for a in load_codebook(64, 3, get_default_codebook_dir())]


def small_rotations(rng, blocks, n, size):
    a = rng.normal(0, size, (blocks, n, n))
    a -= a.transpose(0, 2, 1)
    eye = np.eye(n)
    return np.linalg.solve(eye + a, eye - a)


class FitTest(unittest.TestCase):
    def test_recovers_a_planted_block_rotation(self):
        """Codebook points turned by small SO(4) blocks: fitting must undo most of the error."""
        rng = np.random.default_rng(0)
        z = CB[0][rng.integers(0, 8, (1, 4000, 64))]
        b = small_rotations(rng, 16, 4, 0.05)
        y = np.einsum("hnbi,bij->hnbj", z.reshape(1, 4000, 16, 4), b).reshape(1, 4000, 64)
        x = mx.array((y @ rot.hadamard(64)).astype(np.float32))
        r, before, after = fit.fit_blocks(x, 4, CB, steps=100)
        self.assertLess(after, 0.2 * before)
        self.assertAlmostEqual(fit.error(x, r, CB), after, places=4)
        planted = r[0] @ rot.hadamard(64).T
        np.testing.assert_allclose(np.stack([planted[4 * i : 4 * i + 4, 4 * i : 4 * i + 4] for i in range(16)]), b, atol=0.05)

    def test_result_is_a_block_rotation_after_hadamard(self):
        x = fit.unit(mx.random.normal((2, 500, 64)))
        for n in (2, 4, 8, 64):
            r, before, after = fit.fit_blocks(x, n, CB, steps=20)
            np.testing.assert_allclose(r @ r.transpose(0, 2, 1), np.stack([np.eye(64)] * 2), atol=1e-5)
            np.testing.assert_allclose(np.linalg.det(r) * np.linalg.det(rot.hadamard(64)), 1, atol=1e-4)
            b = r @ rot.hadamard(64).T
            outside = np.kron(np.eye(64 // n), np.ones((n, n))) == 0
            self.assertLess(np.abs(b[:, outside]).max(initial=0), 1e-5)
            self.assertLessEqual(after, before)

    def test_full_rotation_is_stable_on_uneven_vectors(self):
        """Large gradients: unbounded steps left the rotation group or stopped fitting."""
        rng = np.random.default_rng(0)
        shared_mean = rng.normal(size=(1, 300, 64)) * 0.3 + rng.normal(size=64)
        uneven = np.random.default_rng(0).normal(size=(1, 60, 64)) * np.linspace(0.01, 3, 64) ** 3 + 1
        for x, lr in ((shared_mean, 0.5), (uneven, 5.0)):
            r, before, after = fit.fit_blocks(fit.unit(mx.array(x.astype(np.float32))), 64, CB, steps=60, lr=lr)
            np.testing.assert_allclose(r[0] @ r[0].T, np.eye(64), atol=1e-4)
            self.assertLess(after, 0.9 * before)

    def test_fitted_codebook_lowers_the_error(self):
        x = fit.unit(mx.random.normal((2, 2000, 64)) ** 3)
        h = np.stack([rot.hadamard(64)] * 2)
        self.assertLess(fit.error(x, h, fit.fit_codebook(x, CB)), fit.error(x, h, CB))


class RunTest(unittest.TestCase):
    def setUp(self):
        self._env = mock.patch.dict(os.environ, ENV)
        self._env.start()
        self.addCleanup(self._env.stop)

    def test_injected_matrices_reproduce_the_named_variants(self):
        import types

        model, args = _tiny_model(), types.SimpleNamespace(score_tokens=16)
        ids = [int(t) for t in np.random.default_rng(1).integers(0, 256, 40)]
        layers = learned_rotation.compressed_layers(model)
        cfg = dict(kind="wht_so4", bits=3, seed=43)
        given = [rot.build("wht_so4", h, d, 43, layer) for _, layer, h, d in layers]
        a = rotation_ablation.score(model, ids, args, cfg, "fp16")
        self.assertEqual(a, rotation_ablation.score(model, ids, args, {**cfg, "rotations": given}, "fp16"))
        self.assertEqual(a, rotation_ablation.score(model, ids, args, {**cfg, "codebooks": [CB] * len(layers)}, "fp16"))
        given[0] = given[0][:, ::-1].copy()
        self.assertNotEqual(a, rotation_ablation.score(model, ids, args, {**cfg, "rotations": given}, "fp16"))

    def test_cache_round_trip_has_the_reported_error(self):
        """The error reported by the fit is the one the cache makes on the same vectors."""
        model = _tiny_model()
        n = len(learned_rotation.compressed_layers(model))
        for bits in (3, 2):
            cb = [np.array(a) for a in load_codebook(64, bits, get_default_codebook_dir())]
            x = fit.unit(mx.random.normal((2, 64, 64)))
            r, _, _ = fit.fit_blocks(x, 4, cb, steps=10)
            cache = rotation_ablation.make_cache(model, dict(kind="fit4", bits=bits, rotations=[r] * n))
            c = next(c for c in cache if hasattr(c, "finalize_deferred_prefill"))
            c.update_and_fetch(x[None], x[None])
            c.finalize_deferred_prefill()
            for back in (c.reconstruct_keys(), c.get_values()):
                err = float(mx.mean(mx.sum((back.reshape(x.shape) - x) ** 2, axis=-1)))
                self.assertAlmostEqual(err, fit.error(x, r, cb), delta=2e-3 * err)

    def test_end_to_end(self):
        class Tok:
            def encode(self, s, add_special_tokens=False):
                return [ord(c) % 256 for c in s]

        with tempfile.TemporaryDirectory() as tmp:
            data, out = Path(tmp) / "t.txt", Path(tmp) / "o.json"
            data.write_text("some text to score " * 60, encoding="utf-8")
            argv = ["x", "--model", "tiny", "--data", str(data), "--context", "48", "--score-tokens", "16", "--windows", "2",
                    "--fit-windows", "2", "--fit-steps", "5", "--output-json", str(out)]
            with mock.patch("mlx_lm.load", return_value=(_tiny_model(), Tok())), mock.patch.object(sys, "argv", argv), \
                    mock.patch.object(learned_rotation, "collect_provenance", return_value={}), \
                    mock.patch.object(learned_rotation, "attach_provenance"):
                learned_rotation.main()
            r = json.loads(out.read_text())
        self.assertEqual(len(r["fp"]), 2)
        self.assertEqual(len(r["nll"]), 24)
        self.assertTrue(all(len(v) == 2 and np.isfinite(v).all() for v in r["nll"].values()))
        for b in (3, 2):
            self.assertLessEqual(r["rel_error"][f"fit4:{b}#0"][0], r["rel_error"][f"wht:{b}"][0])


if __name__ == "__main__":
    unittest.main()
