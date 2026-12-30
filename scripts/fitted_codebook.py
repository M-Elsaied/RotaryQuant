"""Does a rounding codebook fitted to the model lower the loss of a 3-bit KV cache? (MLX)

Three codebooks are compared under the same rotations: the one shipped with the
library, the Lloyd-Max codebook of a Gaussian, and one fitted per layer to keys
and values recorded from ``scripts/data/wikitext103_validation_part.txt``. Each is
scored with five Hadamard rotations, the fixed one and four with random signs, so
that the result does not rest on one rotation. The comparison and the decision
rule are in ``docs/FITTED_CODEBOOK.md``.

    python scripts/fitted_codebook.py --model MODEL --data wikitext103_test.txt \\
        --output-json out.json

Checks run before the fitting starts. Results are written after every window; the
same command continues an interrupted run. The fitted codebooks are written next to
the results.
"""

import argparse
import hashlib
import json
import os
import time
from pathlib import Path
from types import SimpleNamespace

import mlx.core as mx
import numpy as np
from _provenance import attach as attach_provenance
from _provenance import collect as collect_provenance

import _fit_rotation as fit
import _rotations as rot
from learned_rotation import FIT_SETS, FIT_TEXT, compressed_layers, record
from rotation_ablation import score

REPO = Path(__file__).resolve().parents[1]
SIGN_SEEDS = (42, 43, 44, 45)
CODEBOOKS = (None, "gauss", "fit")


def grid_for(bits, seeds):
    """Every codebook under the fixed Hadamard transform and one randomized one per seed."""
    draws = [dict(kind="wht", bits=bits)] + [dict(kind="rwht", bits=bits, seed=s) for s in seeds]
    return [{**d, **({"codebook": c} if c else {})} for d in draws for c in CODEBOOKS]


def configurations():
    """3 bits: five rotations. 4 bits: the fixed one only."""
    out = [dict(kind="affine", bits=3), *grid_for(3, SIGN_SEEDS)]
    return out + [dict(kind="affine", bits=4), *grid_for(4, ())]


def fit_grid(model, ids, layers, args, grid):
    """Fit a codebook per layer for every ``fit`` configuration. Rotation i uses fitting
    text i modulo ``FIT_SETS``. Adds ``codebooks`` to these configurations and returns the
    relative errors on the fitting text and on the next one."""
    from mlx_lm.models.mlx_turboquant import get_default_codebook_dir, load_codebook

    size, d = args.fit_windows * args.context, layers[0][3]
    sets = [record(model, ids[s * size :], layers, args.context, args.fit_windows) for s in range(FIT_SETS)]
    errors = {}
    for c in grid:
        if c["kind"] == "affine":
            continue
        shipped = [np.array(a) for a in load_codebook(d, c["bits"], get_default_codebook_dir())]
        s = (c["seed"] - SIGN_SEEDS[0] + 1 if "seed" in c else 0) % FIT_SETS
        books, rows = [], []
        for j, (_, layer, heads, _) in enumerate(layers):
            train, held = (sets[t][j].astype(mx.float32) for t in (s, (s + 1) % FIT_SETS))
            r = rot.build(c["kind"], heads, d, c.get("seed", 0), layer)
            book = rot.gaussian_codebook(d, c["bits"]) if c.get("codebook") == "gauss" else shipped
            if c.get("codebook") == "fit":
                book = fit.fit_codebook(train, shipped, r=r)
                if not (np.isfinite(book[0]).all() and (np.diff(book[0]) > 0).all()):
                    raise SystemExit(f"{rot.label(c)} layer {layer}: invalid codebook {book[0]}")
            books.append(book)
            rows.append([fit.error(train, r, book), fit.error(held, r, book)])
        if c.get("codebook") == "fit":
            c["codebooks"] = books
        errors[rot.label(c)] = [round(float(e), 6) for e in np.mean(rows, axis=0)]
        print("fit", rot.label(c), "error on fitting / held-out vectors", errors[rot.label(c)], flush=True)
    return errors


def windows(ids, count, stride, offset, context, name):
    starts = [(offset + stride * i) * context for i in range(count)]
    if starts and starts[-1] + context > len(ids):
        raise SystemExit(f"{name}: {len(ids)} tokens, {starts[-1] + context} needed")
    return [ids[s : s + context] for s in starts]


def code_text():
    """Python source of this repository, as text of another kind than the fitting text."""
    return "\n".join(p.read_text(encoding="utf-8") for p in sorted((REPO / "mlx-lm/mlx_lm/models").glob("*.py")))


def write(path, data):
    """Replace the file in one step, so that an interruption cannot leave half of it."""
    tmp = Path(f"{path}.tmp")
    tmp.write_text(json.dumps(data, separators=(",", ":")), encoding="utf-8")
    os.replace(tmp, path)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", required=True)
    ap.add_argument("--data", required=True, help="WikiText-103 raw test split as text (scripts/get_wikitext.py)")
    ap.add_argument("--context", type=int, default=512)
    ap.add_argument("--score-tokens", type=int, default=256)
    ap.add_argument("--windows", type=int, default=128)
    ap.add_argument("--stride", type=int, default=4, help="use every STRIDE-th window of the text")
    ap.add_argument("--offset", type=int, default=2, help="first window; 0 repeats windows of learned_rotation.py")
    ap.add_argument("--code-windows", type=int, default=32, help="windows of source code, 3-bit configurations only")
    ap.add_argument("--fused-windows", type=int, default=2, help="windows scored again token by token")
    ap.add_argument("--fit-windows", type=int, default=16, help="windows per fitting set (three disjoint sets)")
    ap.add_argument("--float32", action="store_true", help="cast the model to float32 (CPU)")
    ap.add_argument("--output-json", required=True)
    args = ap.parse_args()

    from mlx_lm import load

    model, tok = load(args.model)
    if args.float32:
        model.set_dtype(mx.float32)
    provenance = collect_provenance(args.model, args)
    texts = {"wikitext": Path(args.data).read_text(encoding="utf-8"), "code": code_text()}
    encode = lambda s: tok.encode(s, add_special_tokens=False)  # noqa: E731

    # Everything that can fail is tried before the fitting and scoring.
    layers = compressed_layers(model)
    if not layers:
        raise SystemExit("no compressible attention caches in this model")
    if len({(h, d) for _, _, h, d in layers}) != 1:
        raise SystemExit("layers differ in KV heads or head_dim")
    fit_ids, need = encode(FIT_TEXT.read_text(encoding="utf-8")), FIT_SETS * args.fit_windows * args.context
    if len(fit_ids) < need:
        raise SystemExit(f"fitting text has {len(fit_ids)} tokens, {need} needed")
    todo = {"wikitext": windows(encode(texts["wikitext"]), args.windows, args.stride, args.offset, args.context, "data")}
    code = encode(texts["code"])
    spread = max(1, len(code) // args.context // max(1, args.code_windows))
    todo["code"] = windows(code, args.code_windows, spread, 0, args.context, "code")
    plain, cb = dict(kind="wht", bits=3), rot.gaussian_codebook(layers[0][3], 3)
    first = todo["wikitext"][0]
    probe = [score(model, first, args), score(model, first, args, plain), score(model, first, args, {**plain, "codebook": "gauss"}),
             score(model, first, args, {**plain, "codebooks": [cb] * len(layers)}), score(model, first, args, dict(kind="affine", bits=3))]
    if not np.isfinite(probe).all() or probe[2] != probe[3] or probe[1] == probe[0]:
        raise SystemExit(f"check failed: {probe}")
    few = SimpleNamespace(score_tokens=8)
    one, steps = (score(model, first[:40], few, {**plain, "codebooks": [cb] * len(layers)}, chunk=c) for c in (8, 1))
    # No limit on the gap: float rounding flips codes, which moves so short a score by tenths.
    if not np.isfinite([one, steps]).all():
        raise SystemExit(f"check failed: one call {one}, token by token {steps}")
    print("checks passed", [round(p, 4) for p in probe], "one call / token by token", round(one, 4), round(steps, 4), flush=True)

    grid = configurations()
    grids = {"wikitext": grid, "code": [c for c in grid if c["bits"] == 3]}
    settings = {
        "schema": "fitted_codebook/1", "engine": f"mlx {mx.__version__}", "model": args.model,
        "context": args.context, "prefix_tokens": args.context - args.score_tokens - 1, "scored_tokens": args.score_tokens,
        "compressed_layers": len(layers), "head_dim": layers[0][3], "kv_heads": layers[0][2],
        "stride": args.stride, "offset": args.offset, "code_stride": spread,
        "fit": {"windows": args.fit_windows, "sets": FIT_SETS},
        "sha256": {k: hashlib.sha256(v.encode()).hexdigest() for k, v in texts.items()},
        # Unquantized scores of the first window tell two models of the same name apart.
        "first_window": probe[0],
    }
    out = Path(args.output_json)
    book_file = out.with_name(out.stem + "_codebooks.json")
    out.parent.mkdir(parents=True, exist_ok=True)
    if out.exists():
        res = json.loads(out.read_text(encoding="utf-8"))
        changed = [k for k in settings if k != "first_window" and res.get(k) != settings[k]]
        if abs(res.get("first_window", 0) - probe[0]) > 0.01:
            changed.append("model weights")
        if changed:
            raise SystemExit(f"{out} is from another run ({', '.join(changed)}); choose another file name")
        print("continuing after", {t: len(s["fp"]) for t, s in res["scores"].items()}, "windows", flush=True)
    else:
        t0 = time.time()
        errors = fit_grid(model, fit_ids, layers, args, grid)
        res = {
            **settings, "rel_error": errors, "fused_check": [], "seconds": 0, "fit_seconds": round(time.time() - t0),
            "scores": {t: {"fp": [], "nll": {rot.label(c): [] for c in g}} for t, g in grids.items()},
        }
        attach_provenance(res, provenance)
        write(book_file, {rot.label(c): [[float(v) for v in b[0]] for b in c["codebooks"]] for c in grid if "codebooks" in c})
        write(out, res)
        print("fitting took", res["fit_seconds"], "s", flush=True)
    # Always from the file, so that a continued run uses the same codebooks.
    books = json.loads(book_file.read_text(encoding="utf-8"))
    for c in grid:
        if c.get("codebook") == "fit":
            levels = [np.array(b, dtype=np.float32) for b in books[rot.label(c)]]
            if len(levels) != len(layers):
                raise SystemExit(f"{book_file}: {len(levels)} codebooks for {len(layers)} layers")
            c["codebooks"] = [(b, (b[1:] + b[:-1]) / 2) for b in levels]
    before, t0 = res["seconds"], time.time()
    checked = next(c for c in grid if rot.label(c) == "wht:3:fit")
    for text, rows in todo.items():
        s = res["scores"][text]
        for w in range(len(s["fp"]), len(rows)):
            x = rows[w]
            fp = score(model, x, args)
            row = {rot.label(c): score(model, x, args, c) for c in grids[text]}
            if text == "wikitext" and w < args.fused_windows:
                res["fused_check"].append([round(v, 6) for v in (
                    row["wht:3:fit"] - fp, score(model, x, args, checked, chunk=1) - score(model, x, args, chunk=1))])
                print("one call / token by token", res["fused_check"][-1], flush=True)
            if not np.isfinite([fp, *row.values()]).all():
                raise SystemExit(f"{text} window {w}: non-finite score {fp} {row}")
            s["fp"].append(round(fp, 6))
            for k, v in row.items():
                s["nll"][k].append(round(v, 6))
            res["seconds"] = before + round(time.time() - t0)
            write(out, res)
            shown = {k: round(v - fp, 3) for k, v in row.items() if k.startswith("wht:3")}
            print(text, f"{w + 1}/{len(rows)}", res["seconds"], "s", round(fp, 3), shown, flush=True)
    print("complete", out, flush=True)


if __name__ == "__main__":
    main()
