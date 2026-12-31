"""Tables and the pre-set decision for fitted_codebook.py results, as Markdown.

    python scripts/fitted_codebook_report.py results/fitted_codebook/*.json

The rule is fixed in docs/FITTED_CODEBOOK.md. A contrast is formed per rotation and
window first. Intervals are 95 % bootstrap percentiles that resample both.
"""

import json
import sys

import numpy as np
from rotation_ablation_summary import boot

MARGIN = 0.10
MIN_WINDOWS = 128
NAMES = {"": "shipped", ":gauss": "Gaussian", ":fit": "fitted"}


def load(path):
    r = json.load(open(path, encoding="utf-8"))
    if r.get("schema") != "fitted_codebook/1":
        raise SystemExit(f"{path}: not a fitted_codebook.py result")
    out = {}
    for text, s in r["scores"].items():
        fp, d = np.array(s["fp"]), {}
        for k in s["nll"]:
            if len(s["nll"][k]) != len(fp):
                raise SystemExit(f"{path}: {text} {k} has {len(s['nll'][k])} windows, not {len(fp)}")
        for b in sorted({k.split("#")[0].split(":")[1] for k in s["nll"]}):
            seeds = sorted(k.split("#")[1] for k in s["nll"] if k.startswith(f"rwht:{b}#"))
            for c in NAMES:  # row 0 is the fixed transform; rows match between codebooks
                keys = [f"wht:{b}{c}"] + [f"rwht:{b}{c}#{q}" for q in seeds]
                d[b + c] = np.stack([np.array(s["nll"][k]) - fp for k in keys])
            d[b + ":affine"] = np.array(s["nll"][f"affine:{b}"])[None] - fp
        out[text] = d
    return r, out


def compare(base, new, rng):
    """(verdict, loss removed with interval, share of the loss of ``base``)."""
    gain = boot([base - new], rng, lambda a: a)
    target = boot([(1 - MARGIN) * base - new], rng, lambda a: a)
    if gain[1] > 0 and target[0] >= 0:
        v = "PASS"
    elif target[2] < 0:
        v = "FAIL"
    else:
        v = "INCONCLUSIVE"
    return v, gain, gain[0] / base.mean()


def both(a, b):
    return "FAIL" if "FAIL" in (a, b) else "PASS" if a == b == "PASS" else "INCONCLUSIVE"


def judge(d, rng):
    """Outcome of one model at 3 bits."""
    fs, fg, gs = (compare(d[a], d[b], rng) for a, b in (("3", "3:fit"), ("3:gauss", "3:fit"), ("3", "3:gauss")))
    return {"contrasts": {"fitted instead of shipped": fs, "fitted instead of Gaussian": fg, "Gaussian instead of shipped": gs},
            "fitted": both(fs[0], fg[0]), "gauss": gs[0], "fitted_worse": fs[1][2] < 0, "gauss_worse": gs[1][2] < 0}


def decide(models):
    """``models`` maps a model name to its ``judge`` result."""
    large = [m for m in models if "30b" in m.lower()]
    if len(large) != 1 or len(models) < 3:
        return "no decision yet: Qwen3-30B-A3B and both other models are needed"
    for key, text in (("fitted", "use a codebook fitted per model"), ("gauss", "use the Gaussian codebook")):
        others = [m for m in models if m not in large and models[m][key] == "PASS"]
        if models[large[0]][key] == "PASS" and others and not any(r[key + "_worse"] for r in models.values()):
            return text
    return "keep the shipped codebook"


def main():
    fmt = lambda t: f"{t[0]:+.4f} [{t[1]:+.4f}, {t[2]:+.4f}]"  # noqa: E731
    results = {}
    for path in sys.argv[1:]:
        if path.endswith("_codebooks.json"):
            continue
        r, data = load(path)
        rng, d = np.random.default_rng(0), data["wikitext"]
        n = d["3"].shape[1]
        print(f"\n## {r['model']}\n")
        print(f"{n} windows of {r['context']} tokens, last {r['scored_tokens']} scored, {r['compressed_layers']} compressed "
              f"layers, head_dim {r['head_dim']}, unquantized NLL {np.mean(r['scores']['wikitext']['fp']):.3f}, {r['engine']}, "
              f"fitting {r['fit_seconds']} s, scoring {r['seconds']} s\n")
        if n < MIN_WINDOWS:
            print(f"**Only {n} windows. {MIN_WINDOWS} are needed for a decision; the verdicts below do not count.**\n")
        print("NLL increase. The mean is over the fixed and the randomized transforms.\n")
        print("| text | bits | codebook | mean | fixed | randomized | held-out rounding error |\n|---|---|---|---|---|---|---|")
        for text, t in data.items():
            if not t["3"].shape[1]:
                continue
            for k, v in t.items():
                b, _, c = k.partition(":")
                if c == "affine":
                    print(f"| {text} | {b} | MLX affine | {v.mean():+.4f} | - | - | - |")
                    continue
                c = f":{c}" if c else ""
                e = [q[1] for name, q in r["rel_error"].items() if name.split("#")[0] in (f"wht:{b}{c}", f"rwht:{b}{c}")]
                print(f"| {text} | {b} | {NAMES[c]} | {v.mean():+.4f} | {v[0].mean():+.4f} | "
                      f"{', '.join(f'{x.mean():+.4f}' for x in v[1:]) or '-'} | {np.mean(e):.4f} |")
        j = judge(d, rng)
        print("\n| 3 bits | loss removed | share | verdict |\n|---|---|---|---|")
        for name, (v, gain, share) in j["contrasts"].items():
            print(f"| {name} | {fmt(gain)} | {share:.0%} | {v} |")
        print(f"\n**Fitted codebook: {j['fitted']}. Gaussian codebook: {j['gauss']}.**\n")
        print("Secondary, not part of the rule:\n")
        for label, t, b in (("4 bits, fixed transform", d, "4"), ("source code, 3 bits", data["code"], "3")):
            if b in t and t[b].shape[1]:
                for base in ("", ":gauss"):
                    _, gain, share = compare(t[b + base], t[b + ":fit"], rng)
                    print(f"- {label}, fitted instead of {NAMES[base]}: {fmt(gain)}, {share:.0%}")
        print(f"- NLL increase in one call / token by token, first windows: {r['fused_check']}")
        if n >= MIN_WINDOWS:
            results[r["model"]] = j
    print("\n## Decision\n\n| model | fitted | Gaussian |\n|---|---|---|")
    for m, j in results.items():
        print(f"| {m} | {j['fitted']} | {j['gauss']} |")
    print(f"\n**{decide(results)}**")


if __name__ == "__main__":
    main()
