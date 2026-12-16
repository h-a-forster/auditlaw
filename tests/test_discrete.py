import itertools
import math
import time
from collections import defaultdict
from fractions import Fraction

import pytest

from auditlaw.discrete import discrete_law, empirical_pmf, fast_discrete_law, top_tie_law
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
    law = discrete_law(rule, n, budget, (0, 1), (1 - p_top, p_top))
    expected = {r: p for r, p in top_tie_law(rule, n, budget, p_top).items() if p > 0}
    assert law.rate_law() == expected


@pytest.mark.parametrize("rule", ["numpy_linear", "higher", "conformal"])
@pytest.mark.parametrize("n", [2, 4, 6])
@pytest.mark.parametrize("budget", [5, 25, 50, 75])
def test_fast_discrete_law_matches_exact_small_n(rule, n, budget):
    ex = discrete_law(rule, n, budget, SUPPORT, PMF)
    fa = fast_discrete_law(rule, n, budget, SUPPORT, PMF)
    keys = set(ex.joint) | set(fa.joint)
    for k in keys:
        assert fa.joint.get(k, 0.0) == pytest.approx(float(ex.joint.get(k, 0)), abs=1e-13)
    assert sum(fa.joint.values()) == pytest.approx(1.0, abs=1e-12)


@pytest.mark.parametrize("rule", ["numpy_linear", "higher", "conformal"])
@pytest.mark.parametrize("n,budget", [(100, "1"), (500, "5"), (1000, "1"), (1000, "5")])
def test_fast_discrete_law_matches_exact_large_n(rule, n, budget):
    from auditlaw.report import DISCRETE_HONEST, DISCRETE_SUPPORT
    from auditlaw.rules import budget_fraction

    ex = discrete_law(rule, n, budget, DISCRETE_SUPPORT, DISCRETE_HONEST)
    fa = fast_discrete_law(rule, n, budget, DISCRETE_SUPPORT, DISCRETE_HONEST)
    keys = set(ex.joint) | set(fa.joint)
    max_err = max(abs(float(ex.joint.get(k, 0)) - fa.joint.get(k, 0.0)) for k in keys)
    assert max_err < 1e-12
    assert fa.mean_rate == pytest.approx(float(ex.mean_rate), abs=1e-13)
    assert fa.mean_in_sample_fraction == pytest.approx(float(ex.mean_in_sample_fraction), abs=1e-13)
    two_b = 2 * budget_fraction(budget)
    assert fa.prob_rate_above(two_b) == pytest.approx(float(ex.prob_rate_above(two_b)), abs=1e-12)
    assert sum(fa.joint.values()) == pytest.approx(1.0, abs=1e-11)


def test_fast_discrete_law_n_ge_1000_speed_and_top_tie():
    from auditlaw.report import DISCRETE_HONEST, DISCRETE_SUPPORT

    # Exact discrete_law at n=1000, b=1% is now fast too (< 2s vs ~70s before).
    t0 = time.perf_counter()
    ex = discrete_law("numpy_linear", 1000, "1", DISCRETE_SUPPORT, DISCRETE_HONEST)
    assert time.perf_counter() - t0 < 2.0
    assert sum(ex.joint.values()) == 1

    # fast_discrete_law handles published large-n settings in milliseconds.
    for n, budget in ((1000, "1"), (9894, "0.08"), (40_000, "0.3")):
        t0 = time.perf_counter()
        fa = fast_discrete_law("numpy_linear", n, budget, DISCRETE_SUPPORT, DISCRETE_HONEST)
        assert time.perf_counter() - t0 < 1.0
        assert sum(fa.joint.values()) == pytest.approx(1.0, abs=1e-10)

    # BashArena Sonnet top-tie case (n=9894, b=0.08%, 9/9894 at top score).
    p_top = Fraction(9, 9894)
    tt = top_tie_law("numpy_linear", 9894, "0.08", p_top)
    fa_tt = fast_discrete_law("numpy_linear", 9894, "0.08", (0, 1), (1 - p_top, p_top))
    for r, p in tt.items():
        assert fa_tt.rate_law().get(r, 0.0) == pytest.approx(float(p), abs=1e-10)


def test_empirical_pmf_and_validation():
    support, pmf = empirical_pmf([3, 1, 0, 1, 0.5])
    assert support == (Fraction(0), Fraction(1, 2), Fraction(1), Fraction(3))
    assert pmf == (Fraction(1, 5), Fraction(1, 5), Fraction(2, 5), Fraction(1, 5))
    assert sum(pmf) == 1
    law = fast_discrete_law("numpy_linear", 50, "5", support, pmf)
    assert sum(law.joint.values()) == pytest.approx(1.0, abs=1e-12)

    for bad in ([], [math.nan], [math.inf], [True]):
        with pytest.raises(ValueError):
            empirical_pmf(bad)
