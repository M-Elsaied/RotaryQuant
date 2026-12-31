import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import offset_ablation_report as rep  # noqa: E402

BIG, SMALL = "x/Qwen3-30B-A3B-g64", ("Qwen3-4B", "SmolLM3-3B", "Llama-3.1-8B")


def data(kept=0.10, removed=0.03, so4=0.03, dense=0.03, affine=0.05, noise=0.002, n=128):
    rng = np.random.default_rng(3)
    shared = rng.normal(0, 0.02, n)
    make = lambda m, k=5: m + shared + rng.normal(0, noise, (k, n))  # noqa: E731
    return {"wht:3:kept": make(kept), "wht:3:removed": make(removed), "wht_so4:3:removed": make(so4), "dense:3:removed": make(dense),
            "affine:3:removed": make(affine, 1)}


@pytest.mark.parametrize("kw,want", [
    ({}, dict(offset="PASS", so4="FAIL", dense="FAIL", rotation="PASS")),
    (dict(removed=0.098), dict(offset="FAIL")),
    (dict(so4=0.02), dict(so4="PASS")),
    (dict(affine=0.03), dict(rotation="FAIL")),
    (dict(removed=0.08, noise=0.4), dict(offset="INCONCLUSIVE")),
])
def test_verdicts(kw, want):
    j = rep.judge(data(**kw), np.random.default_rng(0))
    assert {q: j[q][0] for q in want} == want


def model(worse=(), **v):
    base = dict(offset="PASS", so4="FAIL", dense="FAIL", rotation="PASS")
    return {q: (x, None, None, q in worse) for q, x in {**base, **v}.items()}


def test_decision():
    d = lambda big, *small: rep.decide(dict(zip((BIG, *SMALL), (big, *small))))  # noqa: E731
    ok, no = model(), model(offset="FAIL")
    assert d(ok, ok, ok, no) == ["remove the offset", "no SO(4) blocks", "no dense rotation", "keep the Hadamard transform"]
    assert d(ok, ok, no, no)[0].startswith("keep the offset")
    assert d(no, ok, ok, ok)[0].startswith("keep the offset")
    assert d(ok, ok, ok, model(worse=("offset",)))[0].startswith("keep the offset")
    so4 = model(so4="PASS")
    assert "add SO(4) blocks" in d(so4, so4, so4, ok)
    assert "no SO(4) blocks" in d(ok, so4, so4, so4)
    assert d(*[model(rotation="INCONCLUSIVE")] * 4)[-1].startswith("not shown")
    assert d(ok, ok, ok)[0].startswith("no decision yet")
