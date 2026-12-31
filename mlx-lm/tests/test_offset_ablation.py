"""scripts/offset_ablation.py on tiny random models."""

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
from mlx.utils import tree_map

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT / "scripts"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import _rotations as rot  # noqa: E402
import offset_ablation as oa  # noqa: E402
import offset_ablation_report as report  # noqa: E402
import rotation_ablation  # noqa: E402
from mlx_lm.models.cache import KVCache  # noqa: E402
from mlx_lm.models.rope_utils import Llama3RoPE, SuScaledRoPE  # noqa: E402
from mlx_lm.models.smollm3 import NoPE  # noqa: E402
from test_kv_scoring import ENV, _tiny_model  # noqa: E402

LLAMA3 = {"factor": 8.0, "low_freq_factor": 1.0, "high_freq_factor": 4.0, "original_max_position_embeddings": 8192, "rope_type": "llama3"}


def tiny(family):
    from mlx_lm.models import llama, qwen3, smollm3

    common = dict(hidden_size=256, num_hidden_layers=4, intermediate_size=512, num_attention_heads=4, num_key_value_heads=2,
                  rms_norm_eps=1e-5, vocab_size=256, head_dim=64)
    mod, args = {
        "llama": (llama, dict(rope_scaling=LLAMA3, max_position_embeddings=131072)),
        "smollm3": (smollm3, {}),
        "qwen3": (qwen3, dict(max_position_embeddings=4096, rope_theta=1e6, tie_word_embeddings=True)),
    }[family]
    mx.random.seed(0)
    model = mod.Model(mod.ModelArgs(model_type=family, **common, **args))
    model.update(tree_map(lambda p: p.astype(mx.float32), model.parameters()))
    mx.eval(model.parameters())
    return model


def scorer(model, n=40, prefix=24, seed=1):
    layers = oa.compressed_layers(model)
    s = oa.Scorer(model, layers, [oa.Rope(model.layers[i].self_attn.rope, 64, 64) for i, *_ in layers])
    s.prefix([int(t) for t in np.random.default_rng(seed).integers(0, 256, n)], prefix)
    return s


class Tok:
    def encode(self, s, add_special_tokens=False):
        return [ord(c) % 256 for c in s]


class PartsTest(unittest.TestCase):
    def test_rope_is_undone_for_every_kind(self):
        import mlx.nn as nn

        for m in (nn.RoPE(64, base=1e6), nn.RoPE(64, scale=0.25), Llama3RoPE(64, scaling_config=LLAMA3), NoPE(),
                  SuScaledRoPE(64, short_factor=[1.0] * 32, long_factor=[1.5] * 32)):
            r, x = oa.Rope(m, 64, 128), mx.random.normal((1, 2, 40, 64))
            np.testing.assert_allclose(r(x, 9), m(x + 0, offset=9), atol=1e-4)
            np.testing.assert_allclose(r.undo(m(x + 0, offset=9), 9), x, atol=1e-4)

    def test_other_rope_layouts_are_refused(self):
        import mlx.nn as nn

        for m in (nn.RoPE(64, traditional=True), nn.RoPE(32)):
            with self.assertRaisesRegex(SystemExit, "unsupported rotary"):
                oa.Rope(m, 64, 32)

    def test_so4_differs_from_hadamard_only_by_blocks(self):
        for draw in (0, 3):
            h, both = (oa.matrices(k, 2, 64, draw, 5) for k in ("wht", "wht_so4"))
            b = both @ h.transpose(0, 2, 1)
            mask = np.kron(np.eye(16), np.ones((4, 4)))
            self.assertLess(np.abs(b * (1 - mask)).max(), 1e-5)
            self.assertGreater(np.abs(b - np.eye(64)).max(), 0.1)
            np.testing.assert_allclose(b @ b.transpose(0, 2, 1), np.stack([np.eye(64)] * 2), atol=1e-5)
        self.assertFalse(np.allclose(oa.matrices("wht", 2, 64, 1, 5), oa.matrices("wht", 2, 64, 2, 5)))

    def test_configurations(self):
        for long, n in ((False, 44), (True, 6)):
            names = [oa.label(c) for c in oa.configurations(long)]
            self.assertEqual((len(names), len(set(names))), (n, n))

    def test_exact_quantizer_gives_back_the_keys(self):
        rope = oa.Rope(Llama3RoPE(64, scaling_config=LLAMA3), 64, 64)
        k, v = mx.random.normal((1, 2, 30, 64)) + 2, mx.random.normal((1, 2, 30, 64))
        c = oa.RoundedKVCache(lambda x: x, rope)
        c.update_and_fetch(k[:, :, :20], v[:, :, :20])
        back = c.update_and_fetch(k[:, :, 20:], v[:, :, 20:])
        np.testing.assert_allclose(back[0], k, atol=1e-4)
        np.testing.assert_array_equal(back[1], v)

    def test_what_is_rounded_has_no_offset_and_the_mean_stays_fixed(self):
        import mlx.nn as nn

        m, seen = nn.RoPE(64), []
        rope = oa.Rope(m, 64, 64)
        pre = mx.random.normal((1, 2, 30, 64)) + 3 * mx.random.normal((1, 2, 1, 64))
        k = m(pre, offset=0)
        c = oa.RoundedKVCache(lambda x: seen.append(x) or x, rope)
        for a, b in ((0, 20), (20, 21), (21, 30)):
            c.update_and_fetch(k[:, :, a:b], k[:, :, a:b])
        got = mx.concatenate([rope.undo(x, a) for x, a in zip(seen[::2], (0, 20, 21))], axis=2)
        np.testing.assert_allclose(got, pre - pre[:, :, :20].mean(axis=2, keepdims=True), atol=1e-4)
        np.testing.assert_array_equal(seen[1], k[:, :, :20])  # values are untouched

    def test_removal_lowers_the_error_only_when_there_is_an_offset(self):
        rope = oa.Rope(NoPE(), 64, 64)
        q = oa.scalar_quantizer(oa.matrices("wht", 2, 64, 1, 0), rot.gaussian_codebook(64, 3))
        noise = mx.random.normal((1, 2, 64, 64))
        for size, low, high in ((3.0, 0.0, 0.25), (0.0, 0.9, 1.1)):
            k, e = noise + size * mx.random.normal((1, 2, 1, 64)), []
            for r in (None, rope):
                e.append(float(((oa.RoundedKVCache(q, r).update_and_fetch(k, k)[0] - k) ** 2).sum()))
            self.assertTrue(low < e[1] / e[0] < high, e)


class RunTest(unittest.TestCase):
    def setUp(self):
        self._env = mock.patch.dict(os.environ, ENV)
        self._env.start()
        self.addCleanup(self._env.stop)

    def test_kept_offset_matches_the_library_cache(self):
        model = _tiny_model()
        s = scorer(model)
        for cfg, lib in ((dict(kind="wht", bits=3, book="shipped"), dict(kind="wht", bits=3)),
                         (dict(kind="wht", bits=4), dict(kind="wht", bits=4, codebook="gauss")),
                         (dict(kind="dense", bits=3, draw=2), dict(kind="dense", bits=3, seed=44, codebook="gauss")),
                         (dict(kind="affine", bits=3), dict(kind="affine", bits=3))):
            mine = s.caches({**cfg, "off": False})
            for c, m, (k, v) in zip(rotation_ablation.make_cache(model, lib), mine, s.kv):
                c.update_and_fetch(k, v)
                if lib["kind"] == "affine":
                    back = c.state
                else:
                    c.finalize_deferred_prefill()
                    back = c.reconstruct_keys(), c.get_values()
                for a, b, raw in zip(back, m.state, (k, v)):
                    np.testing.assert_allclose(a.reshape(raw.shape), b, atol=2e-5 * float(mx.abs(raw).max()) + 1e-6)
            few = types.SimpleNamespace(score_tokens=15)
            self.assertAlmostEqual(s.nll({**cfg, "off": False}), rotation_ablation.score(model, s.x[0].tolist(), few, lib), delta=2e-3)
        self.assertAlmostEqual(s.nll(), rotation_ablation.score(model, s.x[0].tolist(), few), delta=1e-4)

    def test_token_by_token_and_repeat(self):
        for family in ("qwen3", "llama", "smollm3"):
            s = scorer(tiny(family))
            for cfg in (None, dict(kind="wht", bits=3, off=False), dict(kind="wht", bits=3, off=True), dict(kind="affine", bits=3, off=True)):
                one = s.nll(cfg)
                self.assertEqual(one, s.nll(cfg))  # scoring leaves the stored prefix alone
                self.assertAlmostEqual(one, s.nll(cfg, chunk=1), delta=1e-2)

    def run_main(self, out, *extra, model=None):
        data = Path(out).with_name("t.txt")
        data.write_text("".join(chr(33 + i * i % 90) for i in range(4000)), encoding="utf-8")
        argv = ["x", "--model", "tiny", "--data", str(data), "--context", "48", "--long-context", "96", "--score-tokens", "16",
                "--windows", "3", "--long-windows", "2", "--output-json", str(out), *extra]
        with mock.patch("mlx_lm.load", return_value=(model or tiny("smollm3"), Tok())), mock.patch.object(sys, "argv", argv), \
                mock.patch.object(oa, "collect_provenance", return_value={}), mock.patch.object(oa, "attach_provenance"):
            oa.main()

    def test_end_to_end_and_continue(self):
        # A random model has no key offset, which the check before the run would report.
        real_stats = oa.Scorer.key_stats

        def stats(self, cfgs):
            share, err = real_stats(self, cfgs)
            return share, {**err, "wht:3:removed#0": 0.5 * err["wht:3:kept#0"]}

        with tempfile.TemporaryDirectory() as tmp, mock.patch.object(oa.Scorer, "key_stats", stats):
            whole, parts = Path(tmp) / "a.json", Path(tmp) / "b.json"
            self.run_main(whole)
            real, calls = oa.Scorer.nll, []

            def interrupted(*a, **k):
                calls.append(1)
                if len(calls) > 90:  # checks, first window, part of the second
                    raise KeyboardInterrupt
                return real(*a, **k)

            with mock.patch.object(oa.Scorer, "nll", interrupted), self.assertRaises(KeyboardInterrupt):
                self.run_main(parts)
            done = json.loads(parts.read_text())
            self.assertTrue(0 < len(done["scores"]["short"]["fp"]) < 3)
            self.run_main(parts)
            a, b = (json.loads(p.read_text()) for p in (whole, parts))
            self.assertEqual((a["scores"], a["key_error"]), (b["scores"], b["key_error"]))
            self.assertEqual({t: len(s["fp"]) for t, s in a["scores"].items()}, {"short": 3, "long": 2})
            self.assertEqual(report.load(whole)[1]["short"]["wht_so4:3:removed"].shape, (5, 3))
            with mock.patch.object(sys, "argv", ["x", str(whole)]):
                report.main()
            with self.assertRaisesRegex(SystemExit, "another run"):
                self.run_main(parts, "--offset", "2")

    def test_stops_early(self):
        with tempfile.TemporaryDirectory() as tmp:
            with self.assertRaisesRegex(SystemExit, "needed"):
                self.run_main(Path(tmp) / "a.json", "--windows", "500")
            with mock.patch.object(oa.Scorer, "key_stats", return_value=(0.0, {"wht:3:removed#0": 1.0, "wht:3:kept#0": 1.0})), \
                    self.assertRaisesRegex(SystemExit, "did not lower"):
                self.run_main(Path(tmp) / "a.json")
            self.assertFalse((Path(tmp) / "a.json").exists())
        self.assertIs(type(_tiny_model().make_cache()[0]) if hasattr(_tiny_model(), "make_cache") else KVCache, KVCache)


if __name__ == "__main__":
    unittest.main()
