"""scripts/fitted_codebook.py on a tiny random model."""

import json
import os
import sys
import tempfile
import types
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
import fitted_codebook as fc  # noqa: E402
import fitted_codebook_report as report  # noqa: E402
import rotation_ablation  # noqa: E402
from mlx_lm.models.mlx_turboquant import get_default_codebook_dir, load_codebook  # noqa: E402
from test_kv_scoring import ENV, _tiny_model  # noqa: E402

CB = [np.array(a) for a in load_codebook(64, 3, get_default_codebook_dir())]


class Tok:
    def encode(self, s, add_special_tokens=False):
        return [ord(c) % 256 for c in s[:60000]]


class FitTest(unittest.TestCase):
    def test_recovers_planted_levels_after_the_given_rotation(self):
        rng = np.random.default_rng(0)
        levels = np.array([-0.31, -0.2, -0.12, -0.03, 0.05, 0.11, 0.19, 0.33], dtype=np.float32)
        z = levels[rng.integers(0, 8, (2, 3000, 64))] + rng.normal(0, 1e-3, (2, 3000, 64)).astype(np.float32)
        r = rot.build("rwht", 2, 64, 43, 5)
        c, b = fit.fit_codebook(mx.array(z @ r), CB, r=r)
        np.testing.assert_allclose(c, levels, atol=1e-3)
        np.testing.assert_allclose(b, (levels[1:] + levels[:-1]) / 2, atol=1e-3)

    def test_default_rotation_is_the_hadamard_transform(self):
        x = fit.unit(mx.random.normal((2, 500, 64)) ** 3)
        np.testing.assert_array_equal(fit.fit_codebook(x, CB)[0], fit.fit_codebook(x, CB, r=rot.build("wht", 2, 64))[0])

    def test_is_a_fixed_point_no_worse_than_gaussian(self):
        x = fit.unit(mx.random.normal((2, 3000, 64)) * mx.linspace(0.2, 3, 64))
        r = rot.build("rwht", 2, 64, 42)
        book = fit.fit_codebook(x, CB, r=r)
        np.testing.assert_allclose(fit.fit_codebook(x, book, steps=1, r=r)[0], book[0], atol=1e-3)
        self.assertLessEqual(fit.error(x, r, book), fit.error(x, r, rot.gaussian_codebook(64, 3)) * (1 + 1e-4))


class RunTest(unittest.TestCase):
    def setUp(self):
        self._env = mock.patch.dict(os.environ, ENV)
        self._env.start()
        self.addCleanup(self._env.stop)

    def test_every_rotation_has_every_codebook(self):
        labels = [rot.label(c) for c in fc.configurations()]
        self.assertEqual(len(labels), len(set(labels)))
        self.assertEqual(len(labels), 20)
        for draw in ("wht:3{}", *(f"rwht:3{{}}#{s}" for s in fc.SIGN_SEEDS), "wht:4{}"):
            for c in ("", ":gauss", ":fit"):
                self.assertIn(draw.format(c), labels)

    def test_cache_uses_the_rotation_and_codebook_of_the_fit(self):
        """The cache makes the error the fit reports, for each layer's own codebook."""
        model = _tiny_model()
        layers = fc.compressed_layers(model)
        x = fit.unit(mx.random.normal((2, 64, 64)) ** 3)
        books = [(c * CB[0], c * CB[1]) for c in (0.8, 1.0, 1.2, 1.4)]
        cache = rotation_ablation.make_cache(model, dict(kind="rwht", bits=3, seed=44, codebook="fit", codebooks=books))
        for (i, layer, h, d), book in zip(layers, books):
            cache[i].update_and_fetch(x[None], x[None])
            cache[i].finalize_deferred_prefill()
            want = fit.error(x, rot.build("rwht", h, d, 44, layer), book)
            for back in (cache[i].reconstruct_keys(), cache[i].get_values()):
                err = float(mx.mean(mx.sum((back.reshape(x.shape) - x) ** 2, axis=-1)))
                self.assertAlmostEqual(err, want, delta=2e-3 * want)

    def test_fused_reads_use_the_fitted_codebook(self):
        model, few = _tiny_model(), types.SimpleNamespace(score_tokens=12)
        ids = [int(t) for t in np.random.default_rng(1).integers(0, 256, 40)]
        cfg = dict(kind="rwht", bits=3, seed=42, codebook="fit", codebooks=[(1.3 * CB[0], 1.3 * CB[1])] * 4)
        one, steps = (rotation_ablation.score(model, ids, few, cfg, chunk=c) for c in (12, 1))
        self.assertAlmostEqual(one, steps, delta=1e-2)
        self.assertNotAlmostEqual(one, rotation_ablation.score(model, ids, few, dict(kind="rwht", bits=3, seed=42)), places=4)

    def run_main(self, out, *extra, model=None):
        data = Path(out).with_name("t.txt")
        data.write_text("".join(chr(33 + i * i % 90) for i in range(4000)), encoding="utf-8")
        argv = ["x", "--model", "tiny", "--data", str(data), "--context", "48", "--score-tokens", "16", "--windows", "3",
                "--code-windows", "2", "--fused-windows", "1", "--fit-windows", "2", "--output-json", str(out), *extra]
        with mock.patch("mlx_lm.load", return_value=(model or _tiny_model(), Tok())), mock.patch.object(sys, "argv", argv), \
                mock.patch.object(fc, "collect_provenance", return_value={}), mock.patch.object(fc, "attach_provenance"):
            fc.main()

    def test_end_to_end_and_continue(self):
        with tempfile.TemporaryDirectory() as tmp:
            whole, parts = Path(tmp) / "a.json", Path(tmp) / "b.json"
            self.run_main(whole)
            real, calls = fc.score, []

            def interrupted(*a, **k):
                calls.append(1)
                if len(calls) > 55:  # checks, first window, part of the second
                    raise KeyboardInterrupt
                return real(*a, **k)

            with mock.patch.object(fc, "score", interrupted), self.assertRaises(KeyboardInterrupt):
                self.run_main(parts)
            done = len(json.loads(parts.read_text())["scores"]["wikitext"]["fp"])
            self.assertTrue(0 < done < 3)
            with mock.patch.object(fc, "fit_grid", side_effect=AssertionError):  # continues without fitting
                self.run_main(parts)
            a, b = (json.loads(p.read_text()) for p in (whole, parts))
            self.assertEqual(a["scores"], b["scores"])
            self.assertEqual({t: len(s["fp"]) for t, s in a["scores"].items()}, {"wikitext": 3, "code": 2})
            self.assertEqual((len(a["scores"]["wikitext"]["nll"]), len(a["scores"]["code"]["nll"])), (20, 16))
            for draw in ("wht:3{}", "rwht:3{}#42", "rwht:3{}#45", "wht:4{}"):
                e = [a["rel_error"][draw.format(c)][0] for c in (":fit", "", ":gauss")]
                self.assertLessEqual(e[0], min(e[1:]) + 1e-6)
            self.assertEqual(report.load(whole)[1]["wikitext"]["3:fit"].shape, (5, 3))
            with self.assertRaisesRegex(SystemExit, "another run"):
                self.run_main(parts, "--offset", "1")
            other = _tiny_model()
            other.update({"model": {"embed_tokens": {"weight": -2 * other.model.embed_tokens.weight}}})
            with self.assertRaisesRegex(SystemExit, "model weights"):
                self.run_main(parts, model=other)

    def test_stops_before_fitting_when_text_is_short(self):
        with tempfile.TemporaryDirectory() as tmp, mock.patch.object(fc, "fit_grid", side_effect=AssertionError):
            with self.assertRaisesRegex(SystemExit, "needed"):
                self.run_main(Path(tmp) / "a.json", "--windows", "500")

    def test_stops_before_fitting_when_the_cache_is_not_read(self):
        with tempfile.TemporaryDirectory() as tmp, mock.patch.object(fc, "fit_grid", side_effect=AssertionError), \
                mock.patch("mlx_lm.models.qwen2.IsoQuantKVCache", type("Other", (), {})), \
                mock.patch("mlx_lm.models.qwen2.TurboQuantKVCache", type("Other", (), {})):
            with self.assertRaises((SystemExit, ValueError)):
                self.run_main(Path(tmp) / "a.json")


if __name__ == "__main__":
    unittest.main()
