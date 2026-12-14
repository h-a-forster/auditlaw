import math
from fractions import Fraction

import numpy as np
import pytest

from auditlaw import rules
from auditlaw.exact import rate_law

GRID_N = (50, 100, 200, 500, 1000, 5000)
GRID_B = ("0.1", "0.5", "1", "2", "5")


def random_arrays(count, seed):
    rng = np.random.default_rng(seed)
    for i in range(count):
        n = int(rng.integers(2, 400))
        budget = float(rng.choice([0.1, 0.5, 1, 2, 5, 10, 25, 50, rng.uniform(0.01, 99.9)]))
        kind = i % 4
        if kind == 0:
            x = rng.normal(size=n)
        elif kind == 1:
            x = rng.integers(0, 11, size=n).astype(float)  # heavy ties
        elif kind == 2:
            x = np.round(rng.lognormal(size=n), 1)  # some ties
        else:
            x = rng.uniform(size=n) * 10.0 ** rng.integers(-8, 8)
        yield x, budget


def test_numpy_linear_is_np_percentile_bit_for_bit():
    for x, budget in random_arrays(1000, seed=20261121):
        assert rules.numpy_linear(x, budget) == float(np.percentile(x, 100 - budget))


def test_higher_is_np_percentile_higher():
    for x, budget in random_arrays(1000, seed=7):
        assert rules.higher(x, budget) == float(np.percentile(x, 100 - budget, method="higher"))


def test_conformal_picks_the_kth_order_statistic():
    x = np.arange(1.0, 100.0)[::-1]  # 99 scores, 1..99
    assert rules.conformal(x, 5) == 95.0  # k = ceil(100 * 0.95) = 95
    assert rules.conformal(x, 1) == 99.0  # k = 99
    assert rules.conformal(x, "0.5") == math.inf  # k = ceil(99.5) = 100 > n


def test_audited_is_strict():
    assert rules.audited([1.0, 2.0, 2.0, 3.0], 2.0).tolist() == [False, False, False, True]


def test_exact_indices():
    assert rules.linear_index(100, 1) == (99, Fraction(1, 100))
    assert rules.linear_index(101, 1) == (100, 0)
    assert rules.higher_index(100, 1) == 100
    assert rules.higher_index(101, 1) == 100
    assert rules.conformal_index(100, 1) == 100
    assert rules.conformal_index(50, 1) == 51


@pytest.mark.parametrize("bad", [0, 100, -1, 150, True, False, math.nan, math.inf])
def test_budget_outside_open_interval_is_refused(bad):
    with pytest.raises(ValueError):
        rules.budget_fraction(bad)
    x = np.array([1.0, 2.0, 3.0, 4.0, 5.0])
    for rule in rules.RULES:
        with pytest.raises(ValueError):
            rules.threshold(rule, x, bad)
    with pytest.raises(ValueError):
        rules.float_index(5, bad)


@pytest.mark.parametrize("bad_n", [0, 1, -5, True, 2.5])
def test_invalid_n_is_refused(bad_n):
    for fn in (rules.linear_index, rules.higher_index, rules.conformal_index, rules.float_index):
        with pytest.raises(ValueError):
            fn(bad_n, 1)


def test_numpy_scalar_budgets_accepted():
    assert rules.budget_fraction(np.int64(1)) == Fraction(1, 100)
    assert rules.budget_fraction(np.float64(0.5)) == Fraction(1, 200)
    assert rules.budget_fraction(np.float32(0.5)) == Fraction(1, 200)


def test_nan_scores_propagate_like_np_percentile():
    x = np.array([1.0, 2.0, 3.0, np.nan])
    assert math.isnan(rules.numpy_linear(x, 50))
    assert math.isnan(rules.higher(x, 50))
    assert math.isnan(rules.conformal(x, 1))
    assert math.isnan(float(np.percentile(x, 50)))


@pytest.mark.parametrize("n", (*GRID_N, 51, 73))
@pytest.mark.parametrize("budget", GRID_B)
def test_in_sample_count_closed_form(n, budget):
    """Continuous scores: numpy_linear audits ceil((n - 1) b) of its own n honest scores."""
    b = Fraction(budget) / 100
    closed_form = math.ceil((n - 1) * b)
    assert rate_law("numpy_linear", n, budget).in_sample_count == closed_form
    rng = np.random.default_rng(n)
    for _ in range(20):
        x = rng.normal(size=n)
        for rule in rules.RULES:
            t = rules.threshold(rule, x, float(budget))
            assert rules.audited(x, t).sum() == rate_law(rule, n, budget).in_sample_count


def test_in_sample_fraction_exceeds_budget_at_n50_b1():
    law = rate_law("numpy_linear", 50, 1)
    assert law.in_sample_count == 1
    assert Fraction(law.in_sample_count, 50) == Fraction(2, 100) > Fraction(1, 100)
