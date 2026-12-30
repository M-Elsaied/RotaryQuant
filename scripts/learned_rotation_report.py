"""Tables and the pre-set decision for learned_rotation.py results, as Markdown.

    python scripts/learned_rotation_report.py results/learned_rotation/*.json

The rule is fixed in docs/LEARNED_ROTATION.md. Intervals are 95 % bootstrap
percentiles that resample windows and, for each configuration, seeds.
"""

import json
import sys

import numpy as np
from rotation_ablation_summary import boot

MARGIN = 0.10  # fitted SO(4) must remove at least this share of the loss of plain Hadamard
MIN_WINDOWS = 128
CONTROLS = ("wht:{b}:fit", "fit2:{b}")


def verdict(gain, target):
    """``gain`` and ``target`` are (estimate, low, high): the loss removed, and
    the loss removed beyond the margin."""
    if gain[1] > 0 and target[0] >= 0:
        return "PASS"
    if target[2] < 0:
        return "FAIL"
    return "INCONCLUSIVE"


def load(path):
    r = json.load(open(path, encoding="utf-8"))
    if r.get("schema") != "learned_rotation/1":
        raise SystemExit(f"{path}: not a learned_rotation.py result")
    d = {}
    for k, v in r["nll"].items():
        d.setdefault(k.split("#")[0], []).append(np.array(v) - np.array(r["fp"]))
    return r, {k: np.stack(v) for k, v in d.items()}


def decide(d, b, rng):
    """Verdict against plain Hadamard, and whether fitted SO(4) beats each control."""
    base, so4 = d[f"wht:{b}"], d[f"fit4:{b}"]
    gain = boot([base, so4], rng, lambda x, y: x - y)
    target = boot([base, so4], rng, lambda x, y: (1 - MARGIN) * x - y)
    controls = {c.format(b=b): boot([d[c.format(b=b)], so4], rng, lambda x, y: x - y) for c in CONTROLS}
    return gain, target, controls, verdict(gain, target)


def main():
    fmt = lambda t: f"{t[0]:+.4f} [{t[1]:+.4f}, {t[2]:+.4f}]"  # noqa: E731
    outcomes = {}
    for path in sys.argv[1:]:
        r, d = load(path)
        rng, n = np.random.default_rng(0), len(r["fp"])
        print(f"\n## {r['model']}\n")
        print(f"{n} windows of {r['context']} tokens, last {r['scored_tokens']} scored, {r['compressed_layers']} "
              f"compressed layers, head_dim {r['head_dim']}, unquantized NLL {np.mean(r['fp']):.3f}, {r['engine']}, "
              f"fitting {r['fit']['seconds']} s, scoring {r['seconds']} s\n")
        if n < MIN_WINDOWS:
            print(f"**Only {n} windows. {MIN_WINDOWS} are needed for a decision; the verdicts below do not count.**\n")
        print("| configuration | seeds | NLL increase | rounding error, fitting data | rounding error, held-out |")
        print("|---|---|---|---|---|")
        for k in sorted(d, key=lambda k: (-int(k.split(":")[1]), d[k].mean())):
            e = [v for q, v in r["rel_error"].items() if q.split("#")[0] == k]
            e = " | ".join(f"{x:.4f}" for x in np.mean(e, axis=0)) if e else "- | -"
            print(f"| {k} | {len(d[k])} | {fmt(boot([d[k]], rng, lambda a: a))} | {e} |")
        for b in sorted({int(k.split(":")[1]) for k in d}, reverse=True):
            gain, target, controls, v = decide(d, b, rng)
            share = gain[0] / d[f"wht:{b}"].mean()
            print(f"\n**{b} bits: {v}.** Loss removed by fitting SO(4) after Hadamard: {fmt(gain)}, "
                  f"{share:.0%} of the Hadamard loss (needed: {MARGIN:.0%}).\n")
            for c, t in controls.items():
                print(f"- {c} minus fit4:{b}: {fmt(t)}, {'fit4 better' if t[1] > 0 else 'fit4 not reliably better'}")
            if n >= MIN_WINDOWS:
                outcomes.setdefault(b, []).append((r["model"], v, all(t[1] > 0 for t in controls.values())))
    print("\n## Decision inputs\n\n| bits | model | against Hadamard | beats both cheaper controls |\n|---|---|---|---|")
    for b, rows in outcomes.items():
        for model, v, c in rows:
            print(f"| {b} | {model} | {v} | {'yes' if c else 'no'} |")
    if not outcomes:
        print("| - | no model has enough windows yet | - | - |")


if __name__ == "__main__":
    main()
