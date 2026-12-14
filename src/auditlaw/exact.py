"""Exact law of the deployed audit rate for continuous honest scores.

The deployed (realised) audit rate of a fitted threshold t is R = 1 - F(t):
the chance that a fresh honest score is audited.

Order-statistic rules (t = X_(k)): F(X_(k)) ~ Beta(k, n + 1 - k) for every
continuous F, so R ~ Beta(n + 1 - k, k) with mean (n + 1 - k)/(n + 1).

numpy_linear (t = (1 - g) X_(j) + g X_(j+1), 0 < g < 1): the law of R depends
on F, but X_(j) <= t <= X_(j+1) always, so R is bracketed pathwise by the two
order-statistic laws k = j + 1 (lower) and k = j (upper). Under uniform F,
R = W (1 - g B) with W ~ Beta(n + 1 - j, j) and B ~ Beta(1, n - j)
independent, which gives the mean (n + 1 - j - g)/(n + 1) and the CDF below.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from fractions import Fraction
from functools import cache

import mpmath
import numpy as np
from scipy import optimize, special, stats

from .rules import RULES, _check_n, conformal_index, higher_index, linear_index


def _check_prob(p: float) -> float:
    p = float(p)
    if math.isnan(p) or not 0.0 <= p <= 1.0:
        raise ValueError(f"probability must be in [0, 1], got {p}")
    return p


@dataclass(frozen=True)
class OrderStatLaw:
    """Law of R when the threshold is X_(k); k == n + 1 means t = +inf, R = 0."""

    n: int
    k: int

    def __post_init__(self):
        _check_n(self.n)
        if isinstance(self.k, bool) or not isinstance(self.k, int):
            raise ValueError(f"order-statistic index must be an int, got {self.k!r}")
        if not 1 <= self.k <= self.n + 1:
            raise ValueError(f"order-statistic index {self.k} outside 1..{self.n + 1}")

    @property
    def degenerate(self) -> bool:
        return self.k == self.n + 1

    @property
    def mean(self) -> Fraction:
        return Fraction(self.n + 1 - self.k, self.n + 1)

    mean_lower = mean_upper = mean

    @property
    def lower(self) -> OrderStatLaw:
        return self

    upper = lower

    @property
    def in_sample_count(self) -> int:
        """Honest scores strictly above the threshold, when there are no ties."""
        return self.n - self.k if not self.degenerate else 0

    @property
    def _beta(self):
        return stats.beta(self.n + 1 - self.k, self.k)

    def cdf(self, r: float) -> float:
        if self.degenerate:
            return 1.0 if r >= 0 else 0.0
        return float(self._beta.cdf(r))

    def sf(self, r: float) -> float:
        if self.degenerate:
            return 0.0 if r >= 0 else 1.0
        return float(self._beta.sf(r))

    def ppf(self, p: float) -> float:
        p = _check_prob(p)
        return 0.0 if self.degenerate else float(self._beta.ppf(p))


def order_stat_cdf_binomial(n: int, k: int, r, dps: int = 50) -> mpmath.mpf:
    """P(R <= r) for t = X_(k), from first principles (no Beta function).

    R <= r iff F(X_(k)) >= 1 - r iff fewer than k of the n scores fall below
    the (1 - r)-quantile: a Binomial(n, 1 - r) lower tail.
    """
    with mpmath.workdps(dps):
        r = mpmath.mpf(r)
        return mpmath.fsum(mpmath.binomial(n, i) * (1 - r) ** i * r ** (n - i) for i in range(k))


@cache
def _legendre(nodes: int):
    return special.roots_legendre(nodes)


@dataclass(frozen=True)
class LinearUniformLaw:
    """Law of R for numpy_linear with 0 < g < 1, exact under uniform F."""

    n: int
    j: int
    g: Fraction

    def __post_init__(self):
        _check_n(self.n)
        if not (1 <= self.j <= self.n - 1 and 0 < self.g < 1):
            raise ValueError(f"need 1 <= j <= n - 1 and 0 < g < 1, got j={self.j}, g={self.g}")

    @property
    def lower(self) -> OrderStatLaw:
        return OrderStatLaw(self.n, self.j + 1)

    @property
    def upper(self) -> OrderStatLaw:
        return OrderStatLaw(self.n, self.j)

    @property
    def mean(self) -> Fraction:
        return (self.n + 1 - self.j - self.g) / (self.n + 1)

    @property
    def mean_lower(self) -> Fraction:
        return self.lower.mean

    @property
    def mean_upper(self) -> Fraction:
        return self.upper.mean

    @property
    def in_sample_count(self) -> int:
        return self.n - self.j

    def cdf(self, r: float) -> float:
        """P(R <= r) = F_W(r) + C g^-m * integral over w in [r, min(1, r/(1-g))]
        of (1 - w)^(j-1) (r - (1-g) w)^m, with m = n - j and C = 1/B(m+1, j).

        The integrand is a non-negative polynomial of degree n - 1, so
        Gauss-Legendre with more than n/2 nodes integrates it exactly.
        """
        if r <= 0:
            return 0.0
        if r >= 1:
            return 1.0
        n, j, g = self.n, self.j, float(self.g)
        m = n - j
        hi = min(1.0, r / (1.0 - g))
        x, wts = _legendre(n // 2 + 1)
        w = 0.5 * (hi - r) * x + 0.5 * (hi + r)
        with np.errstate(divide="ignore"):
            log_f = (
                -special.betaln(m + 1, j)
                - m * np.log(g)
                + (j - 1) * np.log1p(-w)
                + m * np.log(np.maximum(r - (1.0 - g) * w, 0.0))
            )
        tail = 0.5 * (hi - r) * float(np.dot(wts, np.exp(log_f)))
        return min(1.0, self.upper.cdf(r) + tail)

    def sf(self, r: float) -> float:
        """P(R > r) = S_W(hi) + integral over w in [r, hi] of
        f_W(w) * (1 - ((r - (1 - g) w) / (g w))^m), with hi = min(1, r / (1 - g)).

        Both terms are non-negative (avoiding 1 - cdf(r) cancellation in the upper
        tail), and the integrand is a polynomial of degree n - 1, so Gauss-Legendre
        with n // 2 + 1 nodes integrates it exactly.
        """
        if r <= 0:
            return 1.0
        if r >= 1:
            return 0.0
        n, j, g = self.n, self.j, float(self.g)
        m = n - j
        hi = min(1.0, r / (1.0 - g))
        x, wts = _legendre(n // 2 + 1)
        w = 0.5 * (hi - r) * x + 0.5 * (hi + r)
        with np.errstate(divide="ignore"):
            log_fw = -special.betaln(m + 1, j) + m * np.log(w) + (j - 1) * np.log1p(-w)
            ratio = np.clip((w - r) / (g * w), 0.0, 1.0)
            prob_b = -np.expm1(m * np.log1p(-ratio))
        mid = 0.5 * (hi - r) * float(np.dot(wts, np.exp(log_fw) * prob_b))
        head = 0.0 if hi >= 1.0 else self.upper.sf(hi)
        return min(1.0, head + mid)

    def ppf(self, p: float) -> float:
        p = _check_prob(p)
        if p == 0.0:
            return 0.0
        if p == 1.0:
            return 1.0
        lo, hi = self.lower.ppf(p), self.upper.ppf(p)
        if p > 0.5:
            q = 1.0 - p
            f = lambda r: q - self.sf(r)  # noqa: E731
        else:
            f = lambda r: self.cdf(r) - p  # noqa: E731
        if f(lo) >= 0.0:
            return lo
        if f(hi) <= 0.0:
            return hi
        return float(optimize.brentq(f, lo, hi, xtol=1e-15, rtol=1e-13))

    def cdf_mp(self, r, dps: int = 30) -> mpmath.mpf:
        """Independent high-precision route: E over B of F_W(r / (1 - g B))."""
        m = self.n - self.j
        with mpmath.workdps(dps):
            r, g = mpmath.mpf(r), mpmath.mpf(self.g.numerator) / self.g.denominator

            def integrand(v):  # v = (1 - B)^m is uniform on (0, 1)
                x = min(mpmath.mpf(1), r / (1 - g * (1 - v ** (mpmath.mpf(1) / m))))
                return mpmath.betainc(m + 1, self.j, 0, x, regularized=True)

            # F_W(r / (1 - g B)) reaches 1 where B >= (1 - r) / g: split there.
            knots = [0, 1]
            if r > 1 - g:
                knots = [0, (1 - (1 - r) / g) ** m, 1]
            return mpmath.quad(integrand, knots)


def rate_law(rule: str, n: int, budget_pct) -> OrderStatLaw | LinearUniformLaw:
    """Law of the deployed audit rate for a rule fitted on n continuous scores."""
    if rule == "numpy_linear":
        j, g = linear_index(n, budget_pct)
        return OrderStatLaw(n, j) if g == 0 else LinearUniformLaw(n, j, g)
    if rule == "higher":
        return OrderStatLaw(n, higher_index(n, budget_pct))
    if rule == "conformal":
        return OrderStatLaw(n, conformal_index(n, budget_pct))
    raise ValueError(f"unknown rule {rule!r}; expected one of {RULES}")
