import itertools
import math
from collections import defaultdict
from fractions import Fraction

import pytest

from auditlaw.discrete import discrete_law
from auditlaw.sim import simulate_discrete

SUPPORT = (0, 1, 3)
PMF = (Fraction(1, 2), Fraction(3, 10), Fraction(1, 5))


def brute_force(rule, n, budget_pct):
    """Joint law of (threshold, in-sample count) by listing all 3^n samples."""
    b = Fraction(budget_pct) / 100
    joint = defaultdict(Fraction)
    for idx in itertools.product(range(len(SUPPORT)), repeat=n):
        prob = math.prod(PMF[i] for i in idx)
        x = sorted(Fraction(SUPPORT[i]) for i in idx)
        if rule == "numpy_linear":
            h = (n - 1) * (1 - b)
            lo = math.floor(h)
            t = x[lo] if h == lo else x[lo] + (h - lo) * (x[lo + 1] - x[lo])
        elif rule == "higher":
            t = x[math.ceil((n - 1) * (1 - b))]
        else:
            k = math.ceil((n + 1) * (1 - b))
            t = x[k - 1] if k <= n else math.inf
        joint[(t, sum(v > t for v in x))] += prob
    return dict(joint)


@pytest.mark.parametrize("rule", ["numpy_linear", "higher", "conformal"])
@pytest.mark.parametrize("n", [2, 3, 4, 5, 6])
@pytest.mark.parametrize("budget", [5, 20, 25, 40, 50, 75])
def test_discrete_law_equals_brute_force(rule, n, budget):
    law = discrete_law(rule, n, budget, SUPPORT, PMF)
    assert law.joint == brute_force(rule, n, budget)
    assert sum(law.joint.values()) == 1


def test_marginals_and_deployed_rate():
    law = discrete_law("numpy_linear", 4, 25, SUPPORT, PMF)  # h = 9/4: j = 3, g = 1/4
    assert law.deployed_rate(Fraction(1, 2)) == Fraction(1, 2)
    assert law.deployed_rate(1) == Fraction(1, 5)
    assert law.deployed_rate(math.inf) == 0
    assert sum(law.rate_law().values()) == 1
    assert law.mean_rate == sum(law.deployed_rate(t) * p for (t, _), p in law.joint.items())
    assert law.prob_rate_above(Fraction(1, 5)) == sum(p for (t, _), p in law.joint.items() if t < 1)


def test_pmf_must_sum_to_one():
    with pytest.raises(ValueError):
        discrete_law("higher", 5, 20, SUPPORT, (Fraction(1, 2), Fraction(1, 4), Fraction(1, 5)))


def test_duplicate_support_points_rejected_even_with_zero_mass():
    with pytest.raises(ValueError):
        discrete_law("higher", 5, 20, (0, 0, 1), (0, Fraction(1, 2), Fraction(1, 2)))


def test_top_tie_law_float_p_top_uses_decimal_repr():
    from auditlaw.discrete import top_tie_law

    assert top_tie_law("numpy_linear", 50, 1, 0.01) == top_tie_law(
        "numpy_linear", 50, 1, Fraction(1, 100)
    )
    with pytest.raises(ValueError):
        top_tie_law("numpy_linear", 50, 1, True)


def test_np_percentile_simulation_agrees_with_exact_law():
    """np.percentile on integer scores reproduces the exact in-sample and rate laws."""
    support = tuple(range(11))
    pmf = [Fraction(w, 1000) for w in (500, 200, 120, 70, 40, 30, 20, 10, 5, 3, 2)]
    draws = 100_000
    for rule in ("numpy_linear", "higher", "conformal"):
        law = discrete_law(rule, 100, 1, support, pmf)
        freq = simulate_discrete(rule, support, pmf, 100, 1, draws, seed=11)
        sim_count, sim_rate = defaultdict(float), defaultdict(float)
        for (t, count), f in freq.items():
            sim_count[count] += f
            sim_rate[law.deployed_rate(Fraction(t))] += f
        for exact, sim in ((law.in_sample_law(), sim_count), (law.rate_law(), sim_rate)):
            assert set(sim) <= set(exact)
            for key, p in exact.items():
                p = float(p)
                assert abs(sim.get(key, 0.0) - p) <= 4 * math.sqrt(p * (1 - p) / draws) + 1e-12


@pytest.mark.parametrize("rule", ["numpy_linear", "higher", "conformal"])
@pytest.mark.parametrize(
    "n,budget,p_top",
    [
        (40, 2, Fraction(1, 30)),
        (60, 5, Fraction(1, 10)),
        (25, 10, Fraction(1, 7)),
        (50, "0.5", Fraction(1, 80)),
    ],
)
def test_top_tie_law_equals_enumeration(rule, n, budget, p_top):
    from auditlaw.discrete import top_tie_law

    law = discrete_law(rule, n, budget, (0, 1), (1 - p_top, p_top))
    expected = {r: p for r, p in top_tie_law(rule, n, budget, p_top).items() if p > 0}
    assert law.rate_law() == expected
