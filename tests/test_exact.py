import math
from fractions import Fraction

import pytest
from scipy import integrate, stats

from auditlaw.exact import (
    LinearQuadratureLaw,
    LinearUniformLaw,
    OrderStatLaw,
    order_stat_cdf_binomial,
    rate_law,
)
from auditlaw.rules import budget_fraction

GRID_N = (50, 100, 200, 500, 1000, 5000)
GRID_B = ("0.1", "0.5", "1", "2", "5")
GRID = [(n, b) for n in GRID_N for b in GRID_B]


@pytest.mark.parametrize("n,budget", GRID)
def test_linear_uniform_mean_formula(n, budget):
    h = (n - 1) * (1 - budget_fraction(budget))
    assert rate_law("numpy_linear", n, budget).mean == 1 - (h + 1) / (n + 1)


def test_headline_mean_is_199_over_10100():
    assert rate_law("numpy_linear", 100, 1).mean == Fraction(199, 10100)


@pytest.mark.parametrize("n,budget", [(50, "1"), (100, "1"), (200, "0.5"), (500, "5"), (1000, "2")])
def test_linear_mean_agrees_with_its_own_cdf(n, budget):
    """The mean (product of two Beta means) and the CDF (conditioning on W) are
    separate derivations; integrating the survival function must give the mean."""
    law = rate_law("numpy_linear", n, budget)
    hi = law.upper.ppf(1 - 1e-13)
    integral, _ = integrate.quad(law.sf, 0, hi, limit=200, epsabs=1e-13, epsrel=1e-11)
    assert integral == pytest.approx(float(law.mean), rel=1e-8)


@pytest.mark.parametrize("n,budget", [(50, "1"), (50, "5"), (100, "1"), (200, "2")])
def test_linear_cdf_matches_high_precision_route(n, budget):
    law = rate_law("numpy_linear", n, budget)
    assert isinstance(law, LinearUniformLaw)
    for p in (0.01, 0.2, 0.5, 0.8, 0.99):
        r = law.upper.ppf(p)
        assert law.cdf(r) == pytest.approx(float(law.cdf_mp(r)), abs=1e-11)


@pytest.mark.parametrize("n,budget", GRID)
def test_linear_law_sits_inside_its_bracket_and_inverts(n, budget):
    law = rate_law("numpy_linear", n, budget)
    assert law.mean_lower < law.mean < law.mean_upper
    for p in (0.05, 0.5, 0.95):
        r = law.ppf(p)
        assert law.cdf(r) == pytest.approx(p, abs=1e-10)
        assert law.upper.cdf(r) <= law.cdf(r) <= law.lower.cdf(r)


def test_integer_index_collapses_to_one_order_statistic():
    law = rate_law("numpy_linear", 101, 1)
    assert law == OrderStatLaw(101, 100)
    assert law.mean == Fraction(2, 102)


@pytest.mark.parametrize("rule", ["higher", "conformal"])
@pytest.mark.parametrize("n,budget", GRID)
def test_order_statistic_cdf_matches_scipy_beta(rule, n, budget):
    law = rate_law(rule, n, budget)
    if law.degenerate:
        assert (law.cdf(0.0), law.sf(0.0), law.ppf(0.5), law.mean) == (1.0, 0.0, 0.0, 0)
        return
    beta = stats.beta(n + 1 - law.k, law.k)
    assert float(law.mean) == pytest.approx(beta.mean(), rel=1e-13)
    b = float(budget_fraction(budget))
    for r in (b / 4, b / 2, b, 2 * b, 4 * b):
        assert law.cdf(r) == pytest.approx(beta.cdf(r), abs=1e-12)
        if n <= 200:  # first-principles binomial tail, no Beta function involved
            assert float(order_stat_cdf_binomial(n, law.k, r)) == pytest.approx(
                beta.cdf(r), abs=1e-12
            )


@pytest.mark.parametrize("n,budget", GRID)
def test_conformal_never_exceeds_budget_in_expectation(n, budget):
    b = budget_fraction(budget)
    assert rate_law("conformal", n, budget).mean <= b
    assert rate_law("higher", n, budget).mean <= rate_law("numpy_linear", n, budget).mean


def test_higher_is_the_lower_bracket_of_linear():
    for n, budget in GRID:
        assert rate_law("higher", n, budget) == rate_law("numpy_linear", n, budget).lower


@pytest.mark.parametrize("n,budget", [(5000, "2"), (5000, "5"), (500, "5"), (100, "1")])
def test_linear_sf_stays_inside_bracket_in_far_upper_tail(n, budget):
    """sf(r) must avoid 1 - cdf(r) cancellation so it stays inside [lower.sf, upper.sf]."""
    law = rate_law("numpy_linear", n, budget)
    assert isinstance(law, LinearUniformLaw)
    r = float(2 * budget_fraction(budget))
    sf = law.sf(r)
    assert law.lower.sf(r) < sf < law.upper.sf(r)
    assert sf > 0.0


def test_linear_sf_matches_high_precision_in_far_tail():
    law = rate_law("numpy_linear", 50, "1")
    assert isinstance(law, LinearUniformLaw)
    for r in (0.1, 0.5, 0.7):
        sf = law.sf(r)
        # 1 - cdf_mp at 60 dps avoids cancellation even at 1e-26
        ref = float(1 - law.cdf_mp(r, dps=60))
        assert sf == pytest.approx(ref, rel=1e-11)


@pytest.mark.parametrize("bad_p", [-0.1, 1.1, math.nan])
def test_ppf_rejects_out_of_range_probability(bad_p):
    for rule in ("numpy_linear", "higher", "conformal"):
        law = rate_law(rule, 50, "1")
        with pytest.raises(ValueError):
            law.ppf(bad_p)


def test_ppf_endpoints_and_extreme_g():
    law = rate_law("numpy_linear", 100, "1")
    assert law.ppf(0.0) == 0.0
    assert law.ppf(1.0) == 1.0
    for budget in ("0.999999999", "1.000000001"):
        extreme = rate_law("numpy_linear", 100, budget)
        for p in (1e-10, 0.5, 1.0 - 1e-10):
            r = extreme.ppf(p)
            assert extreme.lower.ppf(p) <= r <= extreme.upper.ppf(p)


@pytest.mark.parametrize(
    "n,budget", [(50, "1"), (100, "1"), (219, "0.5"), (1000, "2"), (5000, "0.1")]
)
def test_quadrature_matches_uniform_exact(n, budget):
    u_ref = rate_law("numpy_linear", n, budget)
    u_q = rate_law("numpy_linear", n, budget, dist=stats.uniform())
    assert isinstance(u_q, LinearQuadratureLaw)
    assert u_q.mean == pytest.approx(float(u_ref.mean), rel=1e-12, abs=1e-14)
    for p in (0.05, 0.5, 0.95):
        r = u_ref.ppf(p)
        assert u_q.cdf(r) == pytest.approx(u_ref.cdf(r), abs=1e-12)
        assert u_q.sf(r) == pytest.approx(u_ref.sf(r), abs=1e-12)
        assert u_q.ppf(p) == pytest.approx(r, rel=1e-12, abs=1e-14)
    assert rate_law("numpy_linear", 101, "1", dist=stats.norm()) == OrderStatLaw(101, 100)


@pytest.mark.parametrize(
    "dist",
    [stats.norm(), stats.lognorm(s=1.0), stats.expon(), stats.beta(2, 5)],
)
def test_quadrature_non_uniform_consistency_and_brackets(dist):
    law = rate_law("numpy_linear", 100, "1", dist=dist)
    assert isinstance(law, LinearQuadratureLaw)
    assert float(law.mean_lower) < law.mean < float(law.mean_upper)
    hi = law.upper.ppf(1 - 1e-13)
    integral, _ = integrate.quad(law.sf, 0, hi, limit=200, epsabs=1e-13, epsrel=1e-11)
    assert law.mean == pytest.approx(integral, rel=1e-7)
    for p in (0.05, 0.5, 0.95):
        r = law.ppf(p)
        assert law.lower.ppf(p) <= r <= law.upper.ppf(p)
        assert law.cdf(r) == pytest.approx(p, abs=1e-10)
        assert law.cdf(r) + law.sf(r) == pytest.approx(1.0, abs=1e-12)
    assert law.ppf(0.0) == 0.0 and law.ppf(1.0) == 1.0
    assert law.cdf(0.0) == 0.0 and law.cdf(1.0) == 1.0
    assert law.sf(0.0) == 1.0 and law.sf(1.0) == 0.0


def test_quadrature_matches_safety_normal_and_mc_simulation():
    from auditlaw.safety import expected_at_fitted_normal
    from auditlaw.sim import simulate

    # Exponential has a closed-form mean: E[W] * E[V^g] = ((m+1)/(n+1)) * (m/(m+g)).
    law_exp = rate_law("numpy_linear", 100, "1", dist=stats.expon())
    assert law_exp.mean == pytest.approx(200 / 10201, rel=1e-14, abs=1e-15)

    law_norm = rate_law("numpy_linear", 100, "1", dist=stats.norm())
    ref_mean = expected_at_fitted_normal("numpy_linear", 100, "1", stats.norm.sf)
    assert law_norm.mean == pytest.approx(ref_mean, rel=1e-7)

    # Far upper tail stays strictly inside the distribution-free bracket.
    far = rate_law("numpy_linear", 500, "5", dist=stats.norm())
    r = float(2 * budget_fraction("5"))
    assert far.lower.sf(r) < far.sf(r) < far.upper.sf(r)

    # Independent check against np.percentile simulation on a skewed distribution.
    dist = stats.lognorm(s=1.0)
    n, budget, draws = 50, 5, 100_000
    rates, _ = simulate(dist, n, budget, draws, seed=42)["numpy_linear"]
    law = rate_law("numpy_linear", n, budget, dist=dist)
    se = rates.std(ddof=1) / math.sqrt(draws)
    assert abs(rates.mean() - law.mean) <= 4 * se
    for p in (0.05, 0.5, 0.95):
        assert abs((rates <= law.ppf(p)).mean() - p) <= 4 * math.sqrt(p * (1 - p) / draws)


def test_quadrature_validation():
    with pytest.raises(ValueError):
        rate_law("numpy_linear", 100, "1", dist=stats.norm(), nodes=4)
    with pytest.raises(ValueError):
        rate_law("numpy_linear", 100, "1", dist=stats.norm(), nodes=True)
    with pytest.raises(ValueError):
        rate_law("numpy_linear", 100, "1", dist=object())
