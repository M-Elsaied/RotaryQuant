"""Does fitting the SO(4) blocks help? Fit on one text, score on another (MLX).

Every rotation is fitted per layer and KV head on keys and values recorded from
``scripts/data/wikitext103_validation_part.txt`` with the unquantized model.
Scoring is that of ``rotation_ablation.py``: WikiText-103 test windows, prefix
on unquantized KV, bulk compression, then the scored tokens in one call. The
comparison and the decision rule are in ``docs/LEARNED_ROTATION.md``.

    python scripts/learned_rotation.py --model MODEL --data wikitext103_test.txt \\
        --output-json out.json

Results are written after every window. ``--minutes`` stops the run early.
"""

import argparse
import json
import time
from pathlib import Path

import mlx.core as mx
import numpy as np
from _provenance import attach as attach_provenance
from _provenance import collect as collect_provenance

import _fit_rotation as fit
import _kv_scoring
import _rotations as rot
from rotation_ablation import score

FIT_TEXT = Path(__file__).parent / "data" / "wikitext103_validation_part.txt"
FIT_SETS = 3


def compressed_layers(model):
    """(index in the prompt cache, library layer index, KV heads, head_dim) of compressed layers."""
    from mlx_lm.models.mlx_isoquant import IsoQuantKVCache

    caches = _kv_scoring.make_prompt_cache_for_scoring(model, "isoquant")
    return [(i, c.layer_idx or 0, c.num_heads, c.head_dim) for i, c in enumerate(caches) if type(c) is IsoQuantKVCache]


def record(model, ids, layers, context, windows):
    """Unit-norm keys and values per layer, (heads, 2 * windows * context, d), float16."""
    parts = [[] for _ in layers]
    for w in range(windows):
        cache = _kv_scoring.make_prompt_cache_for_scoring(model, "default")
        mx.eval(model(mx.array(ids[w * context : (w + 1) * context])[None], cache=cache))
        for out, (i, *_) in zip(parts, layers):
            k, v = cache[i].state
            out.append(fit.unit(mx.concatenate([k[0], v[0]], axis=1).astype(mx.float32)).astype(mx.float16))
        mx.eval([p[-1] for p in parts])
    return [mx.concatenate(p, axis=1) for p in parts]


def build_grid(model, ids, args):
    """Configurations with their matrices, and relative errors on fitting and held-out vectors."""
    from mlx_lm.models.mlx_turboquant import get_default_codebook_dir, load_codebook

    layers = compressed_layers(model)
    if not layers:
        raise SystemExit("no compressible attention caches in this model")
    d = layers[0][3]
    need = FIT_SETS * args.fit_windows * args.context
    if len(ids) < need:
        raise SystemExit(f"fitting text has {len(ids)} tokens, {need} needed")
    size = args.fit_windows * args.context
    sets = [record(model, ids[s * size :], layers, args.context, args.fit_windows) for s in range(FIT_SETS)]
    grid, errors = [], {}
    for bits in args.bits:
        cb = [np.array(a) for a in load_codebook(d, bits, get_default_codebook_dir())]
        plain = [np.stack([rot.hadamard(d)] * h) for _, _, h, _ in layers]
        cfgs = [
            dict(kind="affine", bits=bits),
            dict(kind="wht", bits=bits),
            dict(kind="wht", bits=bits, codebook="fit", rotations=plain, codebooks=[]),
        ]
        cfgs += [dict(kind="wht_so4", bits=bits, seed=42 + s) for s in range(FIT_SETS)]
        cfgs += [dict(kind="fit4", bits=bits, seed=s, n=4, rotations=[]) for s in range(FIT_SETS)]
        cfgs += [dict(kind=f"fit{n}", bits=bits, n=n, rotations=[]) for n in (2, 8, d)]
        cfgs[-1]["kind"] = "fit_full"
        for c in cfgs[1:]:
            s, rows = c["seed"] if "n" in c and "seed" in c else 0, []
            for j, (_, layer, h, _) in enumerate(layers):
                train, held = (sets[t][j].astype(mx.float32) for t in (s, (s + 1) % FIT_SETS))
                book = cb
                if "n" in c:
                    r, _, _ = fit.fit_blocks(train, c["n"], cb, steps=args.fit_steps)
                    off = np.abs(r @ r.transpose(0, 2, 1) - np.eye(d)).max()
                    if not off < 1e-4:
                        raise SystemExit(f"{rot.label(c)} layer {layer}: fitted matrix is not orthogonal ({off})")
                    c["rotations"].append(r)
                else:
                    r = rot.build(c["kind"], h, d, c.get("seed", 0), layer)
                    if c.get("codebook") == "fit":
                        book = fit.fit_codebook(train, cb)
                        c["codebooks"].append(book)
                rows.append([fit.error(train, r, book), fit.error(held, r, book)])
            errors[rot.label(c)] = [round(float(e), 6) for e in np.mean(rows, axis=0)]
            print("fit", rot.label(c), "error on fitting / held-out vectors", errors[rot.label(c)], flush=True)
        grid += cfgs
    return grid, errors, layers


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", required=True)
    ap.add_argument("--data", required=True, help="WikiText-103 raw test split as text (scripts/get_wikitext.py)")
    ap.add_argument("--context", type=int, default=512)
    ap.add_argument("--score-tokens", type=int, default=256)
    ap.add_argument("--windows", type=int, default=128)
    ap.add_argument("--first-window", type=int, default=0)
    ap.add_argument("--stride", type=int, default=4, help="use every STRIDE-th window of the text")
    ap.add_argument("--bits", type=int, nargs="+", default=[3, 2])
    ap.add_argument("--fit-windows", type=int, default=16, help="windows per fitting set (three disjoint sets)")
    ap.add_argument("--fit-steps", type=int, default=200)
    ap.add_argument("--float32", action="store_true", help="cast the model to float32 (CPU)")
    ap.add_argument("--minutes", type=float, default=1e9)
    ap.add_argument("--output-json", required=True)
    args = ap.parse_args()

    from mlx_lm import load

    model, tok = load(args.model)
    if args.float32:
        model.set_dtype(mx.float32)
    provenance = collect_provenance(args.model, args)
    encode = lambda p: tok.encode(Path(p).read_text(encoding="utf-8"), add_special_tokens=False)  # noqa: E731
    ids, t0 = encode(args.data), time.time()
    grid, errors, layers = build_grid(model, encode(FIT_TEXT), args)
    d = layers[0][3]
    fit_seconds = round(time.time() - t0)
    print("fitting took", fit_seconds, "s", flush=True)
    res = {
        "schema": "learned_rotation/1", "engine": f"mlx {mx.__version__}", "model": args.model,
        "dataset": "wikitext-103-raw-v1 test", "context": args.context,
        "prefix_tokens": args.context - args.score_tokens - 1, "scored_tokens": args.score_tokens,
        "compressed_layers": len(layers), "head_dim": d, "kv_heads": layers[0][2],
        "first_window": args.first_window, "stride": args.stride,
        "fit": {"windows": args.fit_windows, "sets": FIT_SETS, "steps": args.fit_steps, "seconds": fit_seconds},
        "rel_error": errors, "fp": [], "nll": {rot.label(c): [] for c in grid},
    }
    attach_provenance(res, provenance)
    Path(args.output_json).parent.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    for w in range(args.first_window, args.first_window + args.windows):
        start = w * args.stride * args.context
        x = ids[start : start + args.context]
        if len(x) < args.context:
            print("dataset exhausted")
            break
        fp = score(model, x, args)
        row = {rot.label(c): score(model, x, args, c, "fp16") for c in grid}
        if not np.isfinite([fp, *row.values()]).all():
            raise SystemExit(f"window {w}: non-finite score {fp} {row}")
        res["fp"].append(fp)
        for k, v in row.items():
            res["nll"][k].append(v)
        res["seconds"] = round(time.time() - t0)
        Path(args.output_json).write_text(json.dumps(res, indent=1))
        shown = {k: round(v - fp, 3) for k, v in row.items() if k.startswith(("wht:", "fit4:"))}
        print(w, res["seconds"], "s", round(fp, 3), shown, flush=True)
        if time.time() - t0 > args.minutes * 60:
            break


if __name__ == "__main__":
    main()
