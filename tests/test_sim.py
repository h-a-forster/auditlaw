import math

import numpy as np
import pytest
from scipy import stats

from auditlaw.exact import rate_law
from auditlaw.sim import simulate

DRAWS = 200_000
DISTS = {
    "normal": stats.norm(),
    "lognormal": stats.lognorm(s=1.0),
    "uniform": stats.uniform(),
}


@pytest.mark.parametrize("n,budget", [(100, 1), (50, 5)])
@pytest.mark.parametrize("name", DISTS)
def test_distribution_freeness(name, n, budget):
    out = simulate(DISTS[name], n, budget, DRAWS, seed=20261121)

    for rule in ("higher", "conformal"):
        rates, counts = out[rule]
        law = rate_law(rule, n, budget)
        se = rates.std(ddof=1) / math.sqrt(DRAWS)
        assert abs(rates.mean() - float(law.mean)) <= 4 * se
        r0 = law.ppf(0.9)
        assert abs((rates <= r0).mean() - 0.9) <= 4 * math.sqrt(0.9 * 0.1 / DRAWS)
        assert (counts == law.in_sample_count).all()

    rates, counts = out["numpy_linear"]
    law = rate_law("numpy_linear", n, budget)
    se = rates.std(ddof=1) / math.sqrt(DRAWS)
    assert float(law.mean_lower) - 4 * se <= rates.mean() <= float(law.mean_upper) + 4 * se
    assert (counts == law.in_sample_count).all()
    if name == "uniform":
        assert abs(rates.mean() - float(law.mean)) <= 4 * se
        for p in (0.05, 0.5, 0.95):
            assert abs((rates <= law.ppf(p)).mean() - p) <= 4 * math.sqrt(p * (1 - p) / DRAWS)
