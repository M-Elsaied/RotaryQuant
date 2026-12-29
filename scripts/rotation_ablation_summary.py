"""Summarize rotation ablation JSON files (either engine) as Markdown.

    python scripts/rotation_ablation_summary.py results/rotation_ablation/*.json

Reports the NLL increase over the unquantized cache per configuration and paired
contrasts. Seeded configurations are averaged over seeds; intervals are 95 %
bootstrap percentiles that resample windows and, for each configuration, seeds.
"""

import json
import sys
from collections import defaultdict

import numpy as np

B = 10000
CONTRASTS = [
    ("wht:3", "none:3"), ("wht_so4:3", "wht:3"), ("rwht:3", "wht:3"), ("rwht_so4:3", "rwht:3"),
    ("dense:3", "wht:3"), ("dense:3", "wht_so4:3"), ("wht:3", "affine:3"), ("wht:4", "affine:4"),
    ("wht:3:gauss", "wht:3"), ("wht_so4:4", "wht:4"), ("dense:4", "wht_so4:4"),
]


SAME = (
    "schema", "engine", "dtype", "dataset", "stride", "prefix_tokens", "scored_tokens", "skip_layers",
    "compressed_layers", "head_dim", "kv_heads", "layers", "configs",
)


def check_same(name, runs):
    """Files are pooled only if they come from one experiment."""
    first = runs[0]
    for r in runs[1:]:
        bad = [k for k in SAME if r.get(k) != first.get(k)]
        if set(r["nll"]) != set(first["nll"]):
            bad.append("prefix policies or configurations")
        if bad:
            raise SystemExit(f"{name}: files differ in {', '.join(bad)}; summarize them separately")


def load(paths):
    """Group files of one model and context; windows are concatenated."""
    runs = defaultdict(list)
    for p in paths:
        r = json.load(open(p, encoding="utf-8"))
        runs[r["model"], r["context"]].append(r)
    for (model, ctx), rs in runs.items():
        rs.sort(key=lambda r: r["first_window"])
        check_same(f"{model} {ctx}", rs)
        seen = [w for r in rs for w in range(r["first_window"], r["first_window"] + len(r["fp"]))]
        if len(seen) != len(set(seen)):
            raise SystemExit(f"{model} {ctx}: overlapping windows")
        fp = np.concatenate([r["fp"] for r in rs])
        d = {}
        for k in rs[0]["nll"]:
            name = k.split("#")[0]
            d.setdefault(name, []).append(np.concatenate([r["nll"][k] for r in rs]) - fp)
        yield model, ctx, rs[0], fp, {k: np.stack(v) for k, v in d.items()}


def boot(arrays, rng, combine):
    """Bootstrap ``combine(means)`` over shared windows and per-array seeds."""
    n = arrays[0].shape[1]
    w = rng.integers(0, n, (B, n))
    means = []
    for a in arrays:
        s = rng.integers(0, len(a), (B, len(a)))
        counts = np.stack([(s == i).sum(1) for i in range(len(a))], 1) / len(a)
        per_seed = np.stack([row[w].mean(1) for row in a], 1)
        means.append((counts * per_seed).sum(1))
    lo, hi = np.percentile(combine(*means), [2.5, 97.5])
    return combine(*[a.mean() for a in arrays]), lo, hi


def main():
    for model, ctx, meta, fp, d in load(sys.argv[1:]):
        rng = np.random.default_rng(0)
        print(f"\n### {model}, context {ctx}\n")
        print(f"{len(fp)} windows, last {meta['scored_tokens']} tokens scored, head_dim {meta['head_dim']}, "
              f"{meta['kv_heads']} KV heads, unquantized NLL {fp.mean():.3f}, {meta['engine']}\n")
        pol = sorted({k.split("/")[0] for k in d})
        rates = {k.split("#")[0]: v["bits_per_value"] for k, v in meta["configs"].items()}
        print("| configuration | bits/value | seeds | " + " | ".join(f"{p} prefix" for p in pol) + " |")
        print("|---|---|---|" + "---|" * len(pol))
        for name in sorted(rates, key=lambda n: (rates[n] > 4, d[f"{pol[0]}/{n}"].mean())):
            cells = [boot([d[f"{p}/{name}"]], rng, lambda a: a) for p in pol]
            print(f"| {name} | {rates[name]:.3g} | {len(d[f'{pol[0]}/{name}'])} | "
                  + " | ".join(f"{m:+.3f} [{lo:+.3f}, {hi:+.3f}]" for m, lo, hi in cells) + " |")
        print("\n| contrast | " + " | ".join(f"{p} prefix" for p in pol) + " |\n|---|" + "---|" * len(pol))
        for a, b in CONTRASTS:
            cells = [boot([d[f"{p}/{a}"], d[f"{p}/{b}"]], rng, lambda x, y: x - y) for p in pol]
            print(f"| {a} minus {b} | " + " | ".join(f"{m:+.3f} [{lo:+.3f}, {hi:+.3f}]" for m, lo, hi in cells) + " |")


if __name__ == "__main__":
    main()
