"""KV rotation ablation in MLX, through the repository's KV caches.

Same grid, rotations, windows and JSON layout as ``rotation_ablation_torch.py``.
Every rotated configuration is an ``IsoQuantKVCache`` whose rotation (and, where
stated, codebook) is replaced, so all of them share one code path. The affine
baselines store ``mx.quantize`` round trips. Scoring uses ``_kv_scoring.py``:
prefix, bulk compression, then the scored tokens in one call that attends over
the dequantized cache. The first ``--fused-windows`` windows are scored again
token by token through the fused kernels as a check.

    python scripts/rotation_ablation.py --model mlx-community/Qwen3-30B-A3B-4bit \\
        --data wikitext103_test.txt --context 512 --windows 32 --output-json out.json

Results are written after every window. ``--minutes`` stops the run early.
"""

import argparse
import json
import time
from pathlib import Path

import mlx.core as mx
from _provenance import attach as attach_provenance
from _provenance import collect as collect_provenance

import _kv_scoring
import _rotations as rot


class AffineKVCache:
    """Stores the ``mx.quantize`` round trip of every update (no deferred mode)."""

    def __init__(self, bits, group_size=64):
        from mlx_lm.models.cache import KVCache

        self._bits, self._group = bits, group_size
        self._store = KVCache()
        self._seq_len = self.offset = 0
        self.compressed_keys = {}

    def _roundtrip(self, x):
        q = mx.quantize(x, group_size=self._group, bits=self._bits)
        return mx.dequantize(*q, group_size=self._group, bits=self._bits).astype(x.dtype)

    def update_and_fetch(self, keys, values):
        out = self._store.update_and_fetch(self._roundtrip(keys), self._roundtrip(values))
        self._seq_len = self.offset = self._store.offset
        self.compressed_keys = {"roundtrip": True}
        return out

    @property
    def state(self):
        return self._store.state

    def make_mask(self, *args, **kwargs):
        return self._store.make_mask(*args, **kwargs)


def make_cache(model, cfg):
    """Prompt cache with ``cfg`` in every layer that IsoQuant would compress.

    ``cfg["rotations"]`` and ``cfg["codebooks"]`` (lists over the compressed
    layers) replace the generated rotation and the shipped codebook.
    """
    from mlx_lm.models.mlx_isoquant import IsoQuantKVCache
    from mlx_lm.models.mlx_turboquant import get_default_codebook_dir

    out, n = [], 0
    for c in _kv_scoring.make_prompt_cache_for_scoring(model, "isoquant"):
        if type(c) is not IsoQuantKVCache:
            if getattr(c, "caches", None):
                raise SystemExit("nested caches are not supported by this script")
            out.append(c)
            continue
        n += 1
        if cfg["kind"] == "affine":
            out.append(AffineKVCache(cfg["bits"]))
            continue
        new = IsoQuantKVCache(
            num_heads=c.num_heads, head_dim=c.head_dim, bit_width=cfg["bits"],
            layer_idx=c.layer_idx, codebook_dir=get_default_codebook_dir(), seed=42,
        )
        if new._fallback_cache is not None:
            raise SystemExit(f"no codebook for head_dim={c.head_dim}, {cfg['bits']} bits")
        if "rotations" in cfg:
            r = cfg["rotations"][n - 1]
        else:
            r = rot.build(cfg["kind"], c.num_heads, c.head_dim, cfg.get("seed", 0), c.layer_idx or 0)
        new.rotation_matrices = mx.array(r)
        new.block_matrices = new.block_matrices_t = None
        new._use_hadamard = False
        new._resolve_fused_encode_gate()
        if cfg.get("codebook") == "gauss":
            cb, bd = rot.gaussian_codebook(c.head_dim, cfg["bits"])
            new.compressor.centroids, new.compressor.boundaries = mx.array(cb), mx.array(bd)
        if "codebooks" in cfg:
            cb, bd = cfg["codebooks"][n - 1]
            new.compressor.centroids, new.compressor.boundaries = mx.array(cb), mx.array(bd)
        out.append(new)
    if not n:
        raise SystemExit("no compressible attention caches in this model")
    return out


def score(model, ids, args, cfg=None, policy="fp16", chunk=None):
    kind = "default" if cfg is None else "turboquant" if cfg["kind"] == "affine" else "isoquant"
    r = _kv_scoring.score_tokens(
        model, ids, kind, score_tokens=args.score_tokens, chunk=chunk or args.score_tokens,
        prefix_kv=policy, cache=None if cfg is None else make_cache(model, cfg),
    )
    if not r["compressed_path"]["ok"]:
        raise SystemExit(f"{rot.label(cfg)}: compressed cache not read: {r['compressed_path']['reasons']}")
    return r["nll"]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", required=True)
    ap.add_argument("--data", required=True, help="WikiText-103 raw test split as text (scripts/get_wikitext.py)")
    ap.add_argument("--context", type=int, default=512)
    ap.add_argument("--score-tokens", type=int, default=256)
    ap.add_argument("--windows", type=int, default=32)
    ap.add_argument("--first-window", type=int, default=0)
    ap.add_argument("--stride", type=int, default=1, help="use every STRIDE-th window of the text")
    ap.add_argument("--seeds", type=int, default=5)
    ap.add_argument("--policies", default="fp16,quantized")
    ap.add_argument("--fused-windows", type=int, default=2)
    ap.add_argument("--minutes", type=float, default=1e9)
    ap.add_argument("--output-json", required=True)
    args = ap.parse_args()

    from mlx_lm import load

    model, tok = load(args.model)  # downloads the model on first use
    provenance = collect_provenance(args.model, args)
    ids = tok.encode(Path(args.data).read_text(encoding="utf-8"), add_special_tokens=False)
    probe = [c for c in _kv_scoring.make_prompt_cache_for_scoring(model, "isoquant") if hasattr(c, "head_dim")]
    if not probe:
        raise SystemExit("no compressible attention caches in this model")
    d = probe[0].head_dim
    grid = rot.configurations(args.seeds)
    res = {
        "schema": "rotation_ablation/1", "engine": f"mlx {mx.__version__}", "model": args.model,
        "dataset": "wikitext-103-raw-v1 test", "context": args.context,
        "prefix_tokens": args.context - args.score_tokens - 1, "scored_tokens": args.score_tokens,
        "compressed_layers": len(probe), "head_dim": d, "kv_heads": probe[0].num_heads,
        "first_window": args.first_window, "stride": args.stride, "fp": [], "nll": {},
        "configs": {rot.label(g): {**g, "bits_per_value": rot.rate(g, d)} for g in grid},
        "fused_check": [],
    }
    attach_provenance(res, provenance)
    Path(args.output_json).parent.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    for i, w in enumerate(range(args.first_window, args.first_window + args.windows)):
        start = w * args.stride * args.context
        x = ids[start : start + args.context]
        if len(x) < args.context:
            print("dataset exhausted")
            break
        fp, row = score(model, x, args), {}
        for policy in args.policies.split(","):
            for g in grid:
                row[f"{policy}/{rot.label(g)}"] = score(model, x, args, g, policy)
        if i < args.fused_windows:
            g = next(g for g in grid if rot.label(g) == "wht_so4:3#42")
            policy = args.policies.split(",")[0]
            res["fused_check"].append(
                {"window": w, "policy": policy, "one_call": row[f"{policy}/wht_so4:3#42"],
                 "token_by_token": score(model, x, args, g, policy, chunk=1),
                 "fp_token_by_token": score(model, x, args, chunk=1), "fp_one_call": fp}
            )
            print("fused check", res["fused_check"][-1], flush=True)
        res["fp"].append(fp)
        for k, v in row.items():
            res["nll"].setdefault(k, []).append(v)
        res["seconds"] = round(time.time() - t0)
        Path(args.output_json).write_text(json.dumps(res, indent=1))
        print(w, res["seconds"], "s", round(fp, 3), {k: round(v - fp, 3) for k, v in row.items() if k.endswith((":3", "#42"))}, flush=True)
        if time.time() - t0 > args.minutes * 60:
            break


if __name__ == "__main__":
    main()
