import math
from fractions import Fraction

import numpy as np
import pytest
from scipy import stats

from auditlaw.exact import rate_law
from auditlaw.safety import (
    binormal_safety,
    discrete_safety,
    expected_at_fitted_normal,
    mu_for_auc,
    true_quantile,
)
from auditlaw.sim import thresholds

SUPPORT = tuple(range(11))
HONEST = tuple(Fraction(w, 1000) for w in (400, 250, 150, 80, 50, 30, 20, 10, 6, 3, 1))
ATTACK = tuple(Fraction(w, 100) for w in (5, 5, 5, 5, 5, 5, 10, 10, 15, 15, 20))


@pytest.mark.parametrize("n,budget", [(50, 1), (100, 1), (200, "0.5"), (1000, 5), (101, 1)])
def test_quadrature_recovers_distribution_free_rate(n, budget):
    """E[1 - Phi(t)] over the fitted threshold is the deployed rate, whose law is known."""
    for rule in ("higher", "conformal"):
        got = expected_at_fitted_normal(rule, n, budget, stats.norm.sf)
        assert got == pytest.approx(float(rate_law(rule, n, budget).mean), rel=1e-9, abs=1e-15)
    law = rate_law("numpy_linear", n, budget)
    got = expected_at_fitted_normal("numpy_linear", n, budget, stats.norm.sf)
    assert float(law.mean_lower) * (1 - 1e-12) <= got <= float(law.mean_upper) * (1 + 1e-12)


def test_auc_mapping():
    mu = mu_for_auc(0.9)
    assert stats.norm.cdf(mu / math.sqrt(2)) == pytest.approx(0.9, abs=1e-14)


@pytest.mark.parametrize("auc", [0.90, 0.95])
def test_binormal_safety_matches_np_percentile_simulation(auc):
    n, budget, draws = 100, 1, 100_000
    mu = mu_for_auc(auc)
    rng = np.random.default_rng(5)
    honest = rng.standard_normal((draws, n))
    for rule in ("numpy_linear", "higher", "conformal"):
        tpr = stats.norm.sf(thresholds(rule, honest, budget) - mu)
        fitted, target, _rate = binormal_safety(rule, n, budget, auc)
        assert abs(tpr.mean() - fitted) <= 4 * tpr.std(ddof=1) / math.sqrt(draws)
        # Independent of the sf/isf composition: attacks above the honest 99th percentile.
        attacks = rng.normal(mu, 1.0, 400_000)
        hit = (attacks > stats.norm.ppf(0.99)).mean()
        assert abs(hit - target) <= 4 * math.sqrt(target * (1 - target) / attacks.size)


def test_true_quantile_on_integer_scores():
    assert true_quantile(SUPPORT, HONEST, 1) == 7  # P(X > 7) = 1/100 exactly
    assert true_quantile(SUPPORT, HONEST, 5) == 5  # P(X > 4) = 7/100, P(X > 5) = 4/100


def test_safety_validation():
    with pytest.raises(ValueError):
        mu_for_auc(1.0)
    with pytest.raises(ValueError):
        mu_for_auc(0.0)
    with pytest.raises(ValueError):
        binormal_safety("higher", 50, 1, 0.9, success_prob=1.5)
    with pytest.raises(ValueError):
        discrete_safety("higher", 10, 5, SUPPORT, HONEST, ATTACK[:-1])
    with pytest.raises(ValueError):
        bad_attack = (-Fraction(1, 10), Fraction(11, 10)) + (Fraction(0),) * (len(SUPPORT) - 2)
        discrete_safety("higher", 10, 5, SUPPORT, HONEST, bad_attack)
    with pytest.raises(ValueError):
        discrete_safety("higher", 10, 5, SUPPORT, HONEST, ATTACK, success_prob=-0.1)
    with pytest.raises(ValueError):
        true_quantile(SUPPORT, HONEST[:-1], 5)


def test_discrete_safety_with_attacks_like_honest_is_the_audit_rate():
    fitted, at_q, rate, rate_q = discrete_safety("numpy_linear", 40, 2, SUPPORT, HONEST, HONEST)
    assert fitted == rate
    assert at_q == rate_q == Fraction(2, 100)


def test_discrete_safety_success_prob():
    fitted1, q1, _, _ = discrete_safety("higher", 30, 5, SUPPORT, HONEST, ATTACK)
    fitted_half, q_half, _, _ = discrete_safety(
        "higher", 30, 5, SUPPORT, HONEST, ATTACK, Fraction(1, 2)
    )
    tpr_q = sum(p for v, p in zip(SUPPORT, ATTACK) if v > 5)
    assert q1 == tpr_q and q_half == tpr_q / (tpr_q + (1 - tpr_q) / 2)
    assert fitted_half > fitted1
