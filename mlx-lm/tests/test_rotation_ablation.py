"""Rotation variants and the MLX ablation path (scripts/_rotations.py, rotation_ablation.py)."""

import os
import sys
import types
import unittest
from pathlib import Path
from unittest import mock

import mlx.core as mx
import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT / "scripts"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import _rotations as rot  # noqa: E402
import rotation_ablation  # noqa: E402
from mlx_lm.models import mlx_isoquant  # noqa: E402
from mlx_lm.models.mlx_turboquant import (  # noqa: E402
    TurboQuantKVCache,
    get_default_codebook_dir,
)
from test_kv_scoring import ENV, _tiny_model  # noqa: E402


class RotationsTest(unittest.TestCase):
    def test_all_variants_are_orthogonal(self):
        for d in (64, 128):
            for v in rot.VARIANTS:
                r = rot.build(v, 2, d, 42, 3)
                np.testing.assert_allclose(r @ r.transpose(0, 2, 1), np.stack([np.eye(d)] * 2), atol=1e-5)

    def test_variants_match_the_library(self):
        for d in (64, 128):
            for name, mix in (("wht_so4", True), ("so4", False)):
                lib = mlx_isoquant.build_isoquant_rotation_matrices(3, d, 43, 5, apply_global_mix=mix)
                np.testing.assert_allclose(rot.build(name, 3, d, 43, 5), np.array(lib), atol=1e-6)
            tq = TurboQuantKVCache(3, d, 3, layer_idx=5, codebook_dir=get_default_codebook_dir(), seed=43)
            np.testing.assert_allclose(rot.build("dense", 3, d, 43, 5), np.array(tq.rotation_matrices), atol=1e-6)

    def test_conjugation_fixes_the_scalar_part(self):
        r = rot.build("conj", 1, 64, 1)[0]
        np.testing.assert_allclose(r[::4, ::4], np.eye(16), atol=1e-6)

    def test_gaussian_codebook_matches_the_shipped_one(self):
        for bits in (3, 4):
            z = np.load(Path(get_default_codebook_dir()) / f"dim_64_{bits}bit.npz")
            c, b = rot.gaussian_codebook(64, bits)
            np.testing.assert_allclose(c, z["centroids"], atol=2e-4)
            np.testing.assert_allclose(b, z["boundaries"], atol=2e-4)


class AblationPathTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.model = _tiny_model()
        cls.ids = [int(t) for t in np.random.default_rng(1).integers(0, 256, 40)]
        cls.args = types.SimpleNamespace(score_tokens=16)

    def setUp(self):
        self._env = mock.patch.dict(os.environ, ENV)
        self._env.start()

    def tearDown(self):
        self._env.stop()

    def score(self, cfg, policy, chunk=None):
        return rotation_ablation.score(self.model, self.ids, self.args, cfg, policy, chunk)

    def test_current_default_matches_the_unmodified_cache(self):
        """Injecting wht_so4 with seed 42 reproduces the stock IsoQuant cache."""
        import _kv_scoring

        cfg = dict(kind="wht_so4", bits=3, seed=42)
        for policy in ("fp16", "quantized"):
            stock = _kv_scoring.score_tokens(self.model, self.ids, "isoquant", score_tokens=16, prefix_kv=policy)
            self.assertAlmostEqual(self.score(cfg, policy, chunk=1), stock["nll"], places=3)

    def test_every_configuration_is_verified_and_chunk_independent(self):
        for cfg in rot.configurations(seeds=1, minor_seeds=1):
            one_call, by_token = self.score(cfg, "fp16"), self.score(cfg, "fp16", chunk=1)
            # Rounding can move a value across a code boundary, so not bit-identical.
            self.assertLess(abs(one_call - by_token), 1e-2, rot.label(cfg))

    def test_affine_cache_stores_the_round_trip(self):
        c = rotation_ablation.AffineKVCache(4)
        x = mx.random.normal((1, 2, 8, 64))
        k, _ = c.update_and_fetch(x, x)
        ref = mx.dequantize(*mx.quantize(x, group_size=64, bits=4), group_size=64, bits=4)
        np.testing.assert_array_equal(np.array(k), np.array(ref))


if __name__ == "__main__":
    unittest.main()
