import json
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import fitted_codebook_report as rep  # noqa: E402


def data(fitted, gauss=0.1, noise=0.002, draw=0.01, n=128):
    rng = np.random.default_rng(3)
    shared = rng.normal(0, draw, (5, 1)) + rng.normal(0, 0.02, n)  # rotation and window effects cancel in pairs
    make = lambda m: m + shared + rng.normal(0, noise, (5, n))  # noqa: E731
    return {"3": make(0.1), "3:gauss": make(gauss), "3:fit": make(fitted)}


@pytest.mark.parametrize("d,fitted,gauss", [
    (data(0.080), "PASS", "FAIL"),
    (data(0.097), "FAIL", "FAIL"),
    (data(0.110), "FAIL", "FAIL"),
    (data(0.080, gauss=0.080), "FAIL", "PASS"),
    (data(0.085, noise=0.2), "INCONCLUSIVE", "INCONCLUSIVE"),
])
def test_verdicts(d, fitted, gauss):
    j = rep.judge(d, np.random.default_rng(0))
    assert (j["fitted"], j["gauss"]) == (fitted, gauss)


def test_gain_from_one_rotation_only_does_not_pass():
    d = data(0.1)
    d["3:fit"][0] -= 0.09
    assert rep.judge(d, np.random.default_rng(0))["fitted"] != "PASS"


def model(fitted="FAIL", gauss="FAIL", worse=False):
    return {"fitted": fitted, "gauss": gauss, "fitted_worse": worse, "gauss_worse": False}


def test_decision():
    big, a, b = "x/Qwen3-30B-A3B-g64", "Qwen3-4B", "SmolLM3-3B"
    ok, no = model("PASS"), model()
    assert rep.decide({big: ok, a: ok, b: no}) == "use a codebook fitted per model"
    assert rep.decide({big: no, a: ok, b: ok}) == "keep the shipped codebook"
    assert rep.decide({big: ok, a: no, b: model("INCONCLUSIVE")}) == "keep the shipped codebook"
    assert rep.decide({big: ok, a: ok, b: model(worse=True)}) == "keep the shipped codebook"
    assert rep.decide({big: model(gauss="PASS"), a: model(gauss="PASS"), b: no}) == "use the Gaussian codebook"
    assert rep.decide({big: ok, a: ok}).startswith("no decision")


def test_report_from_file(tmp_path, monkeypatch, capsys):
    n, rng = 6, np.random.default_rng(0)
    draws = ["wht:3{}"] + [f"rwht:3{{}}#{s}" for s in (42, 43, 44, 45)]
    nll = {q.format(c): list(2.1 + i * 0.01 + rng.normal(0, 0.01, n)) for i, q in enumerate(draws) for c in ("", ":gauss", ":fit")}
    nll["affine:3"] = [2.3] * n
    s = {"fp": [2.0] * n, "nll": nll}
    res = {"schema": "fitted_codebook/1", "model": "m", "context": 512, "scored_tokens": 256, "compressed_layers": 2, "head_dim": 128,
           "engine": "e", "fit_seconds": 1, "seconds": 1, "rel_error": {k: [0.1, 0.1] for k in nll}, "fused_check": [],
           "scores": {"wikitext": s, "code": s}}
    f = tmp_path / "m.json"
    f.write_text(json.dumps(res))
    d = rep.load(f)[1]["wikitext"]
    np.testing.assert_allclose(d["3:fit"][2], np.array(nll["rwht:3:fit#43"]) - 2.0)
    monkeypatch.setattr(sys, "argv", ["x", str(f), str(tmp_path / "m_codebooks.json")])
    rep.main()
    out = capsys.readouterr().out
    assert "Only 6 windows" in out and "no decision yet" in out
