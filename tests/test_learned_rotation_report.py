import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import learned_rotation_report as rep  # noqa: E402


def data(fit4, noise=0.002, n=128, fit=0.099, fit2=0.099):
    rng = np.random.default_rng(3)
    win = rng.normal(0, 0.02, n)  # shared between configurations, so it cancels
    make = lambda m, s: m + win + rng.normal(0, noise, (s, n))  # noqa: E731
    return {"wht:3": make(0.1, 1), "fit4:3": make(fit4, 3), "wht:3:fit": make(fit, 1), "fit2:3": make(fit2, 1)}


@pytest.mark.parametrize("fit4,noise,expected", [
    (0.080, 0.002, "PASS"), (0.097, 0.002, "FAIL"), (0.110, 0.002, "FAIL"), (0.095, 0.2, "INCONCLUSIVE"),
])
def test_verdicts(fit4, noise, expected):
    assert rep.decide(data(fit4, noise), 3, np.random.default_rng(0))[3] == expected


def test_controls_are_compared_with_fitted_so4():
    c = rep.decide(data(0.08, fit=0.07), 3, np.random.default_rng(0))[2]
    assert c["wht:3:fit"][1] < 0 < c["fit2:3"][1]
