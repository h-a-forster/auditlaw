"""Exact law of the fitted threshold when scores sit on a finite support.

With ties the continuous-score results no longer hold: the threshold, the
in-sample audited count and the deployed audit rate P(X > t) are all random
and lumpy. This module enumerates them exactly in rational arithmetic.

Enumeration is over order statistics, not samples. For t = X_(k) = s_a the
event is {#(< s_a) <= k - 1, #(<= s_a) >= k}; splitting the sample into
(below, at, above) s_a gives a trinomial sum, and the "above" count is the
in-sample audited count. numpy_linear needs the pair (X_(j), X_(j+1)): either
both equal s_a (same trinomial sum, one fewer "above" allowed) or they are
distinct support points s_a < s_b with exactly j scores <= s_a.
"""

from __future__ import annotations

import math
from collections import defaultdict
from dataclasses import dataclass
from fractions import Fraction
from math import comb

from .rules import RULES, conformal_index, higher_index, linear_index


def _normalise(support, pmf) -> tuple[list[Fraction], list[int], int]:
    """Sorted support with positive mass, integer weights, common denominator."""
    if len(support) != len(pmf):
        raise ValueError("support and pmf differ in length")
    all_values = [Fraction(s) for s in support]
    if len(set(all_values)) != len(all_values):
        raise ValueError("support points must be distinct")
    probs = [Fraction(p) for p in pmf]
    if any(p < 0 for p in probs) or sum(probs) != 1:
        raise ValueError("pmf must be non-negative rationals summing to exactly 1")
    pairs = sorted((s, p) for s, p in zip(all_values, probs) if p > 0)
    values = [s for s, _ in pairs]
    denom = math.lcm(*(p.denominator for _, p in pairs))
    weights = [int(p * denom) for _, p in pairs]
    return values, weights, denom


@dataclass(frozen=True)
class DiscreteLaw:
    """Joint law of (threshold, in-sample audited count) plus the score pmf."""

    n: int
    support: tuple[Fraction, ...]
    pmf: tuple[Fraction, ...]
    joint: dict  # (threshold, in-sample count) -> probability; threshold may be math.inf

    def deployed_rate(self, t) -> Fraction:
        """P(fresh honest score > t)."""
        return sum((p for s, p in zip(self.support, self.pmf) if s > t), Fraction(0))

    def _marginal(self, key) -> dict:
        out = defaultdict(Fraction)
        for (t, count), p in self.joint.items():
            out[key(t, count)] += p
        return dict(sorted(out.items()))

    def threshold_law(self) -> dict:
        return self._marginal(lambda t, c: t)

    def in_sample_law(self) -> dict:
        return self._marginal(lambda t, c: c)

    def rate_law(self) -> dict:
        return self._marginal(lambda t, c: self.deployed_rate(t))

    @property
    def mean_rate(self) -> Fraction:
        return sum((r * p for r, p in self.rate_law().items()), Fraction(0))

    @property
    def mean_in_sample_fraction(self) -> Fraction:
        return sum((c * p for c, p in self.in_sample_law().items()), Fraction(0)) / self.n

    def prob_rate_above(self, r) -> Fraction:
        return sum((p for rate, p in self.rate_law().items() if rate > r), Fraction(0))


def _tied_terms(n: int, k: int, max_above: int, below: int, at: int, above: int):
    """Numerators of P(X_(k) = s_a, #above = c) for c = 0..max_above.

    below/at/above are the integer weights of {< s_a}, {s_a}, {> s_a}.
    """
    for c in range(max_above + 1):
        rest = n - c
        inner = sum(comb(rest, lo) * below**lo * at ** (rest - lo) for lo in range(k))
        yield c, comb(n, c) * above**c * inner


def discrete_law(rule: str, n: int, budget_pct, support, pmf) -> DiscreteLaw:
    """Exact law for a rule fitted on n iid scores from a finite-support pmf."""
    values, w, denom = _normalise(support, pmf)
    total = denom**n
    size = len(values)
    cum = [0]
    for wi in w:
        cum.append(cum[-1] + wi)  # cum[a] = weight of {< s_a}; cum[a + 1] = {<= s_a}
    joint: dict = defaultdict(Fraction)

    if rule == "numpy_linear":
        k, g = linear_index(n, budget_pct)
    elif rule == "higher":
        k, g = higher_index(n, budget_pct), Fraction(0)
    elif rule == "conformal":
        k, g = conformal_index(n, budget_pct), Fraction(0)
    else:
        raise ValueError(f"unknown rule {rule!r}; expected one of {RULES}")

    if k == n + 1:  # conformal with too few scores: threshold +inf
        joint[(math.inf, 0)] = Fraction(1)
    elif g == 0:
        for a in range(size):
            for c, num in _tied_terms(n, k, n - k, cum[a], w[a], denom - cum[a + 1]):
                joint[(values[a], c)] += Fraction(num, total)
    else:
        j = k
        for a in range(size):
            # X_(j) = X_(j+1) = s_a: at most n - j - 1 scores above.
            for c, num in _tied_terms(n, j, n - j - 1, cum[a], w[a], denom - cum[a + 1]):
                joint[(values[a], c)] += Fraction(num, total)
            # X_(j) = s_a < X_(j+1) = s_b: exactly j scores <= s_a, n - j above.
            left = comb(n, j) * (cum[a + 1] ** j - cum[a] ** j)
            for b in range(a + 1, size):
                right = (denom - cum[b]) ** (n - j) - (denom - cum[b + 1]) ** (n - j)
                t = (1 - g) * values[a] + g * values[b]
                joint[(t, n - j)] += Fraction(left * right, total)

    joint = {key: p for key, p in joint.items() if p > 0}
    probs = tuple(Fraction(wi, denom) for wi in w)
    return DiscreteLaw(n=n, support=tuple(values), pmf=probs, joint=joint)


def top_tie_law(rule: str, n: int, budget_pct, p_top) -> dict:
    """Law of the deployed rate when a mass p_top of honest scores ties at the
    maximum score and the rest lie strictly below it (any distribution there).

    The threshold lands on the top score iff the lower order statistic that
    defines it, X_(k), is at the top, i.e. at least n - k + 1 scores tie there;
    then strict `>` audits nothing (rate 0) and attacks at the top score are
    never caught. Otherwise the threshold is below the top and the rate is at
    least p_top; exactly p_top when the threshold also sits above every
    lower score, which holds when the lower scores are one point (the case
    checked against discrete_law). Returns {0: P(top), p_top: 1 - P(top)}.
    """
    if isinstance(p_top, bool):
        raise ValueError("p_top must be strictly between 0 and 1")
    if isinstance(p_top, float):
        p_top = repr(p_top)
    p = Fraction(p_top)
    if not 0 < p < 1:
        raise ValueError("p_top must be strictly between 0 and 1")
    if rule == "numpy_linear":
        k, _ = linear_index(n, budget_pct)
    elif rule == "higher":
        k = higher_index(n, budget_pct)
    elif rule == "conformal":
        k = conformal_index(n, budget_pct)
    else:
        raise ValueError(f"unknown rule {rule!r}; expected one of {RULES}")
    if k == n + 1:
        return {Fraction(0): Fraction(1)}
    m = n - k + 1
    num, den = p.numerator, p.denominator
    comp = den - num
    below_num = sum(comb(n, c) * num**c * comp ** (n - c) for c in range(m))
    below = Fraction(below_num, den**n)
    return {Fraction(0): 1 - below, p: below}
