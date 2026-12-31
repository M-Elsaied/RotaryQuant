"""Which rotation does a 3-bit KV cache need once the shared key offset is removed? (MLX)

The keys of a head share an offset: their mean before the rotary embedding. A
rotation spreads it over the coordinates but does not shrink it. Every rotation is
scored with the offset kept and removed. When it is removed, the mean of the prefix
keys is taken once, turned to the position of each key, subtracted before rounding
and added back after. Setup and decision rule: ``docs/OFFSET_ABLATION.md``.

    python scripts/offset_ablation.py --model MODEL --data wikitext103_test.txt \\
        --output-json out.json

All configurations share one cache class that stores keys and values after rounding.
The unquantized prefix is computed once per window. Checks run first. Results are
written after every window; the same command continues an interrupted run.
"""

import argparse
import hashlib
import json
import time
from pathlib import Path

import mlx.core as mx
import numpy as np
from _provenance import attach as attach_provenance
from _provenance import collect as collect_provenance

import _kv_scoring
import _rotations as rot
from fitted_codebook import windows, write
from learned_rotation import compressed_layers
from mlx_lm.models.cache import KVCache

DRAWS = 5
KINDS = ("wht", "wht_so4", "dense")


def label(c):
    return f"{c['kind']}:{c['bits']}{c.get('book', '')}:{'removed' if c['off'] else 'kept'}#{c.get('draw', 0)}"


def configurations(long=False):
    """Offset kept and removed for each rotation, draw and bit width."""
    if long:
        base = [dict(kind=k, bits=3) for k in ("wht", "wht_so4", "affine")]
    else:
        base = [dict(kind=k, bits=3, draw=i) for k in KINDS for i in range(DRAWS)]
        base += [dict(kind="none", bits=3), dict(kind="affine", bits=3), dict(kind="wht", bits=3, book="shipped")]
        base += [dict(kind=k, bits=b) for b in (2, 4) for k in ("wht", "affine")]
    return [{**c, "off": off} for c in base for off in (False, True)]


def matrices(kind, heads, d, draw, layer):
    """Rotation of every head. Draw 0 has no random signs. ``wht_so4`` is the matrix of
    ``wht`` in the same draw followed by random SO(4) blocks, so the two differ only in these."""
    seed = 42 + draw
    if kind in ("none", "dense"):
        return rot.build(kind, heads, d, seed, layer)
    h = rot.build("rwht" if draw else "wht", heads, d, seed, layer)
    return rot.build("so4", heads, d, seed + 500, layer) @ h if kind == "wht_so4" else h


class Rope:
    """The rotary embedding of one layer as explicit angles, so that it can be undone."""

    def __init__(self, module, d, length):
        half = mx.concatenate([mx.ones((1, 1, length, d // 2)), mx.zeros((1, 1, length, d // 2))], axis=-1)
        self.cos, self.sin = mx.split(module(half, offset=0).astype(mx.float32), 2, axis=-1)
        self.scale = mx.tile(self.cos**2 + self.sin**2, (1, 1, 1, 2))
        x = mx.random.normal((1, 1, length, d), key=mx.random.key(0))
        gap = max(float(mx.abs(self(x) - module(x + 0, offset=0)).max()), float(mx.abs(self.undo(self(x)) - x).max()),
                  float(mx.abs(self(x[:, :, 7:], 7) - module(x[:, :, 7:] + 0, offset=7)).max()))
        if not gap < 0.02:
            raise SystemExit(f"unsupported rotary embedding {type(module).__name__}: gap {gap}")

    def _turn(self, x, start, sign):
        a, b = mx.split(x, 2, axis=-1)
        s = slice(start, start + x.shape[2])
        c, n = self.cos[:, :, s], sign * self.sin[:, :, s]
        return mx.concatenate([a * c - b * n, a * n + b * c], axis=-1)

    def __call__(self, x, start=0):
        return self._turn(x, start, 1)

    def undo(self, x, start=0):
        return self._turn(x, start, -1) / self.scale[:, :, start : start + x.shape[2]]


class RoundedKVCache(KVCache):
    """Keeps keys and values after the round trip through ``quantize``.

    With ``rope`` the shared key offset is removed around the round trip. The offset is
    the mean key of the first update, before the rotary embedding, and stays fixed.
    """

    def __init__(self, quantize, rope=None):
        super().__init__()
        self._quantize, self._rope, self._mean = quantize, rope, None

    def update_and_fetch(self, keys, values):
        k = keys.astype(mx.float32)
        if self._rope is None:
            k = self._quantize(k)
        else:
            if self._mean is None:
                self._mean = self._rope.undo(k, self.offset).mean(axis=2, keepdims=True)
            shift = self._rope(mx.broadcast_to(self._mean, k.shape), self.offset)
            k = self._quantize(k - shift) + shift
        return super().update_and_fetch(k.astype(keys.dtype), self._quantize(values.astype(mx.float32)).astype(values.dtype))


def scalar_quantizer(r, book):
    """Unit norm, rotation, nearest codebook value and back, as in ``IsoQuantKVCache``."""
    r = mx.array(r)
    levels, edges = (mx.array(np.asarray(a, dtype=np.float32)) for a in book)

    def quantize(x):
        norm = mx.linalg.norm(x, axis=-1, keepdims=True)
        y = (x / mx.maximum(norm, 1e-8)) @ r.swapaxes(-1, -2)
        code = mx.zeros(y.shape, dtype=mx.uint8)
        for e in range(edges.size):
            code = code + (y > edges[e])
        return (levels[code] @ r) * norm.astype(mx.float16).astype(mx.float32)

    return quantize


def affine_quantizer(bits, group=64):
    return lambda x: mx.dequantize(*mx.quantize(x, group_size=group, bits=bits), group_size=group, bits=bits)


def quantizers(cfg, layers):
    """One quantizer per compressed layer."""
    from mlx_lm.models.mlx_turboquant import get_default_codebook_dir, load_codebook

    if cfg["kind"] == "affine":
        return [affine_quantizer(cfg["bits"])] * len(layers)
    d = layers[0][3]
    book = load_codebook(d, cfg["bits"], get_default_codebook_dir()) if cfg.get("book") else rot.gaussian_codebook(d, cfg["bits"])
    return [scalar_quantizer(matrices(cfg["kind"], h, d, cfg.get("draw", 0), layer), book) for _, layer, h, _ in layers]


class Scorer:
    def __init__(self, model, layers, ropes):
        self.model, self.layers, self.ropes, self.q = model, layers, ropes, {}

    def prefix(self, ids, length):
        """Keys and values of the first ``length`` tokens, computed without quantization."""
        self.x, self.length = mx.array(ids)[None], length
        cache = _kv_scoring.make_prompt_cache_for_scoring(self.model, "default")
        mx.eval(self.model(self.x[:, :length], cache=cache))
        self.kv = [c.state for c in cache]
        mx.eval(self.kv)

    def caches(self, cfg=None):
        out = [KVCache() for _ in self.kv]
        if cfg is not None:
            name = label({**cfg, "off": False})
            if name not in self.q:
                self.q[name] = quantizers(cfg, self.layers)
            for (i, *_), q, rope in zip(self.layers, self.q[name], self.ropes):
                out[i] = RoundedKVCache(q, rope if cfg["off"] else None)
        for c, (k, v) in zip(out, self.kv):
            c.update_and_fetch(k, v)
        return out

    def nll(self, cfg=None, chunk=None):
        """Mean NLL of the tokens after the prefix."""
        cache, n, lps = self.caches(cfg), self.x.shape[1], []
        step = chunk or n
        for s in range(self.length, n - 1, step):
            e = min(s + step, n - 1)
            lps.append(_kv_scoring._token_log_probs(self.model(self.x[:, s:e], cache=cache), self.x[:, s + 1 : e + 1]))
        return float(-np.concatenate(lps).mean())

    def key_stats(self, cfgs):
        """Share of the key energy in the offset, and relative key error per configuration.
        The first token is left out: its keys are much larger in some models."""
        share = []
        for (i, *_), rope in zip(self.layers, self.ropes):
            k = rope.undo(self.kv[i][0].astype(mx.float32))
            share.append((k.mean(axis=2) ** 2).sum(-1).mean() / (k**2).sum(-1).mean())
        err = {}
        for c in cfgs:
            cache, e = self.caches(c), []
            for i, *_ in self.layers:
                k, back = (a.astype(mx.float32)[:, :, 1:] for a in (self.kv[i][0], cache[i].state[0]))
                e.append((((back - k) ** 2).sum(-1) / (k**2).sum(-1)).mean())
            err[label(c)] = round(float(mx.stack(e).mean()), 6)
        return round(float(mx.stack(share).mean()), 6), err


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", required=True)
    ap.add_argument("--data", required=True, help="WikiText-103 raw test split as text (scripts/get_wikitext.py)")
    ap.add_argument("--context", type=int, default=512)
    ap.add_argument("--long-context", type=int, default=4096)
    ap.add_argument("--score-tokens", type=int, default=256)
    ap.add_argument("--windows", type=int, default=128)
    ap.add_argument("--long-windows", type=int, default=16)
    ap.add_argument("--stride", type=int, default=4, help="use every STRIDE-th window of the text")
    ap.add_argument("--offset", type=int, default=1, help="first window; 0 and 2 repeat windows of earlier experiments")
    ap.add_argument("--float32", action="store_true", help="cast the model to float32 (CPU)")
    ap.add_argument("--output-json", required=True)
    args = ap.parse_args()

    from mlx_lm import load

    model, tok = load(args.model)
    if args.float32:
        model.set_dtype(mx.float32)
    provenance = collect_provenance(args.model, args)

    layers = compressed_layers(model)
    plain = _kv_scoring.make_prompt_cache_for_scoring(model, "default")
    if not layers or len(plain) != len(model.layers) or any(type(c) is not KVCache for c in plain):
        raise SystemExit("every layer needs an ordinary KV cache, and at least one must be compressible")
    if len({(h, d) for _, _, h, d in layers}) != 1:
        raise SystemExit("layers differ in KV heads or head_dim")
    d, longest = layers[0][3], max(args.context, args.long_context if args.long_windows else 0)
    seen, ropes = {}, []
    for i, *_ in layers:
        m = model.layers[i].self_attn.rope
        fields = {k: v.tolist() if isinstance(v, mx.array) else v for k, v in {**vars(m), **m}.items()}
        key = type(m).__name__ + repr(sorted(fields.items()))
        if key not in seen:
            seen[key] = Rope(m, d, longest)
        ropes.append(seen[key])

    text = Path(args.data).read_text(encoding="utf-8")
    ids = tok.encode(text, add_special_tokens=False)
    todo = {
        "short": windows(ids, args.windows, args.stride, args.offset, args.context, "data"),
        "long": windows(ids, args.long_windows, max(1, len(ids) // args.long_context // max(1, args.long_windows)), 0, args.long_context, "data"),
    }
    grids = {"short": configurations(), "long": configurations(long=True)}

    # Everything that can fail is tried once before the long part.
    s = Scorer(model, layers, ropes)
    s.prefix(todo["short"][0], args.context - args.score_tokens - 1)
    first, again = s.nll(), s.nll()
    probe = {label(c): s.nll(c) for c in grids["short"] if not c.get("draw")}
    if abs(first - again) > 0.01:
        raise SystemExit(f"check failed: the unquantized score is not repeatable, {first} and {again}")
    distinct = {first} | {v for k, v in probe.items() if "shipped" not in k}  # equals the Gaussian codebook at some head_dim
    if not np.isfinite([first, *probe.values()]).all() or len(distinct) != sum("shipped" not in k for k in probe) + 1:
        raise SystemExit(f"check failed: {first} {probe}")
    share, err = s.key_stats([c for c in grids["short"] if not c.get("draw")])
    if not err["wht:3:removed#0"] < err["wht:3:kept#0"]:
        raise SystemExit(f"check failed: removing the offset did not lower the key error, {err}")
    print("checks passed. offset share of key energy", share, "key error", err, flush=True)

    settings = {
        "schema": "offset_ablation/1", "engine": f"mlx {mx.__version__}", "model": args.model,
        "context": args.context, "long_context": args.long_context, "scored_tokens": args.score_tokens,
        "windows": args.windows, "long_windows": args.long_windows, "stride": args.stride, "offset": args.offset,
        "compressed_layers": len(layers), "head_dim": d, "kv_heads": layers[0][2],
        "rope": sorted({type(model.layers[i].self_attn.rope).__name__ for i, *_ in layers}),
        "sha256": hashlib.sha256(text.encode()).hexdigest(), "first_window": first,
    }
    out = Path(args.output_json)
    out.parent.mkdir(parents=True, exist_ok=True)
    if out.exists():
        res = json.loads(out.read_text(encoding="utf-8"))
        changed = [k for k in settings if k != "first_window" and res.get(k) != settings[k]]
        if abs(res.get("first_window", 0) - first) > 0.01:
            changed.append("model weights")
        if changed:
            raise SystemExit(f"{out} is from another run ({', '.join(changed)}); choose another file name")
        print("continuing after", {t: len(r["fp"]) for t, r in res["scores"].items()}, "windows", flush=True)
    else:
        res = {**settings, "offset_share": [], "key_error": [], "seconds": 0,
               "scores": {t: {"fp": [], "nll": {label(c): [] for c in g}} for t, g in grids.items()}}
        attach_provenance(res, provenance)
    before, t0 = res["seconds"], time.time()
    for name, rows in todo.items():
        r = res["scores"][name]
        for w in range(len(r["fp"]), len(rows)):
            s.prefix(rows[w], len(rows[w]) - args.score_tokens - 1)
            fp = s.nll()
            row = {label(c): s.nll(c) for c in grids[name]}
            if not np.isfinite([fp, *row.values()]).all():
                raise SystemExit(f"{name} window {w}: non-finite score {fp} {row}")
            if name == "short" and w < 4:
                share, err = s.key_stats([c for c in grids[name] if not c.get("draw")])
                res["offset_share"].append(share)
                res["key_error"].append(err)
            r["fp"].append(round(fp, 6))
            for k, v in row.items():
                r["nll"][k].append(round(v, 6))
            res["seconds"] = before + round(time.time() - t0)
            write(out, res)
            shown = {k: round(v - fp, 3) for k, v in row.items() if k.startswith(("wht:3:", "wht_so4:3", "affine:3")) and k.endswith("#0")}
            print(name, f"{w + 1}/{len(rows)}", res["seconds"], "s", round(fp, 3), shown, flush=True)
    print("complete", out, flush=True)


if __name__ == "__main__":
    main()
