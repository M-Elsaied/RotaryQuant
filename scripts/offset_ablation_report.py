"""Tables and the pre-set decisions for offset_ablation.py results, as Markdown.

    python scripts/offset_ablation_report.py results/offset_ablation/*.json

The rule is fixed in docs/OFFSET_ABLATION.md. Contrasts are formed per rotation draw
and window first. Intervals are 95 % bootstrap percentiles that resample both.
"""

import json
import sys

import numpy as np
from fitted_codebook_report import compare

MIN_WINDOWS = 128
NAMES = {"wht": "Hadamard", "wht_so4": "Hadamard + SO(4)", "dense": "dense random", "none": "no rotation",
         "affine": "MLX affine", "whtshipped": "Hadamard, shipped codebook"}
# question: (reference, candidate) at 3 bits, as (kind, offset)
QUESTIONS = {
    "offset": (("wht", "kept"), ("wht", "removed")),
    "so4": (("wht", "removed"), ("wht_so4", "removed")),
    "dense": (("wht", "removed"), ("dense", "removed")),
    "rotation": (("affine", "removed"), ("wht", "removed")),
}
TEXT = {"offset": "remove the offset", "so4": "add SO(4) blocks after removal", "dense": "dense instead of Hadamard after removal",
        "rotation": "Hadamard instead of MLX affine, both after removal"}


def load(path):
    r = json.load(open(path, encoding="utf-8"))
    if r.get("schema") != "offset_ablation/1":
        raise SystemExit(f"{path}: not an offset_ablation.py result")
    out = {}
    for name, s in r["scores"].items():
        fp, d = np.array(s["fp"]), {}
        for k, v in s["nll"].items():
            if len(v) != len(fp):
                raise SystemExit(f"{path}: {name} {k} has {len(v)} windows, not {len(fp)}")
            d.setdefault(k.split("#")[0], []).append(np.array(v) - fp)
        out[name] = {k: np.stack(v) for k, v in d.items()}
    return r, out


def judge(d, rng, bits=3):
    """{question: (verdict, loss removed with interval, share, reliably worse)} of one model."""
    out = {}
    for q, ((a, x), (b, y)) in QUESTIONS.items():
        ref, new = d[f"{a}:{bits}:{x}"], d[f"{b}:{bits}:{y}"]
        ref, new = np.broadcast_arrays(ref, new)
        v, gain, share = compare(ref, new, rng)
        out[q] = (v, gain, share, bool(gain[2] < 0))
    return out


def adopted(models, q):
    """The 30B model and at least two others pass, and no model is reliably worse."""
    large = [m for m in models if "30b" in m.lower()]
    if len(large) != 1 or len(models) < 4:
        return None
    others = [m for m in models if m not in large and models[m][q][0] == "PASS"]
    return models[large[0]][q][0] == "PASS" and len(others) >= 2 and not any(r[q][3] for r in models.values())


def decide(models):
    a = {q: adopted(models, q) for q in QUESTIONS}
    if a["offset"] is None:
        return ["no decision yet: Qwen3-30B-A3B and three other models are needed"]
    if not a["offset"]:
        return ["keep the offset and the plain Hadamard cache; the other questions do not count"]
    return ["remove the offset",
            "add SO(4) blocks" if a["so4"] else "no SO(4) blocks",
            "use a dense rotation" if a["dense"] else "no dense rotation",
            "keep the Hadamard transform" if a["rotation"] else "not shown that the Hadamard transform beats MLX affine once the offset is removed"]


def main():
    fmt = lambda t: f"{t[0]:+.4f} [{t[1]:+.4f}, {t[2]:+.4f}]"  # noqa: E731
    results = {}
    for path in sys.argv[1:]:
        r, data = load(path)
        rng, d = np.random.default_rng(0), data["short"]
        n = d["wht:3:kept"].shape[1]
        print(f"\n## {r['model']}\n")
        print(f"{n} windows of {r['context']} tokens and {data['long']['wht:3:kept'].shape[1]} of {r['long_context']}, last {r['scored_tokens']} "
              f"scored, {r['compressed_layers']} compressed layers, head_dim {r['head_dim']}, {', '.join(r['rope'])}, unquantized NLL "
              f"{np.mean(r['scores']['short']['fp']):.3f}, offset share of key energy {np.mean(r['offset_share']):.0%}, {r['engine']}, {r['seconds']} s\n")
        if n < MIN_WINDOWS:
            print(f"**Only {n} windows. {MIN_WINDOWS} are needed for a decision; the verdicts below do not count.**\n")
        print("| context | bits | cache | NLL increase, offset kept | offset removed | key error kept | removed |\n|---|---|---|---|---|---|---|")
        for name, t in data.items():
            for k in t:
                if not k.endswith(":kept") or not t[k].shape[1]:
                    continue
                stem = k[: -len(":kept")]
                kind, bits = stem.split(":")
                e = [np.mean([x[f"{stem}:{o}#0"] for x in r["key_error"]]) for o in ("kept", "removed")] if name == "short" else None
                print(f"| {r['context'] if name == 'short' else r['long_context']} | {bits[0]} | {NAMES[kind + bits[1:]]} | {t[k].mean():+.4f} | "
                      f"{t[stem + ':removed'].mean():+.4f} | " + (f"{e[0]:.4f} | {e[1]:.4f} |" if e else "- | - |"))
        j = judge(d, rng)
        print("\n| question, 3 bits | loss removed | share | verdict |\n|---|---|---|---|")
        for q, (v, gain, share, _) in j.items():
            print(f"| {TEXT[q]} | {fmt(gain)} | {share:.0%} | {v} |")
        print("\nSecondary, not part of the rule:\n")
        extra = [("long context, 3 bits", data["long"], "wht:3"), ("shipped codebook, 3 bits", d, "wht:3shipped"),
                 ("2 bits", d, "wht:2"), ("4 bits", d, "wht:4"), ("MLX affine, 3 bits", d, "affine:3")]
        for text, t, k in extra:
            if t[f"{k}:kept"].shape[1]:
                _, gain, share = compare(t[f"{k}:kept"], t[f"{k}:removed"], rng)
                print(f"- {text}, remove the offset: {fmt(gain)}, {share:.0%}")
        if n >= MIN_WINDOWS:
            results[r["model"]] = j
    print("\n## Decision\n\n| model | " + " | ".join(TEXT.values()) + " |\n|" + "---|" * (len(TEXT) + 1))
    for m, j in results.items():
        print(f"| {m} | " + " | ".join(j[q][0] for q in TEXT) + " |")
    print()
    for line in decide(results):
        print(f"- **{line}**")


if __name__ == "__main__":
    main()
