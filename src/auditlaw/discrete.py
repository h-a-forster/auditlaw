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
from collections import Counter, defaultdict
from dataclasses import dataclass
from fractions import Fraction
from math import comb

import numpy as np
from scipy import special, stats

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
    if at == 0 or max_above < 0:
        return
    c_end = 0 if above == 0 else max_above
    above_pows = [1] * (c_end + 1)
    for c in range(1, c_end + 1):
        above_pows[c] = above_pows[c - 1] * above

    if below == 0:
        at_pow = at ** (n - c_end)
        for c in range(c_end, -1, -1):
            yield c, comb(n, c) * above_pows[c] * at_pow
            at_pow *= at
        return

    if 2 * k > n + 1:
        # Complement sum over lo = k..rest (at most n - k + 1 terms).
        max_m = n - k
        below_k = below**k
        below_pows = [1] * (max_m + 1)
        at_pows = [1] * (max_m + 1)
        for d in range(1, max_m + 1):
            below_pows[d] = below_pows[d - 1] * below
            at_pows[d] = at_pows[d - 1] * at
        below_at = below + at
        below_at_pow = below_at ** (n - c_end)
        for c in range(c_end, -1, -1):
            rest = n - c
            m = rest - k
            comb_val = comb(rest, k)
            upper = 0
            for d in range(m + 1):
                upper += comb_val * below_pows[d] * at_pows[m - d]
                if d < m:
                    comb_val = comb_val * (m - d) // (k + d + 1)
            inner = below_at_pow - below_k * upper
            if inner:
                yield c, comb(n, c) * above_pows[c] * inner
            below_at_pow *= below_at
    else:
        # Direct sum over lo = 0..k - 1.
        below_pows = [1] * k
        at_pows = [1] * k
        for d in range(1, k):
            below_pows[d] = below_pows[d - 1] * below
            at_pows[d] = at_pows[d - 1] * at
        at_base = at ** (n - c_end - k + 1)
        for c in range(c_end, -1, -1):
            rest = n - c
            comb_val = 1
            total_inner = 0
            for lo in range(k):
                total_inner += comb_val * below_pows[lo] * at_pows[k - 1 - lo]
                if lo + 1 < k:
                    comb_val = comb_val * (rest - lo) // (lo + 1)
            inner = at_base * total_inner
            if inner:
                yield c, comb(n, c) * above_pows[c] * inner
            at_base *= at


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


@dataclass(frozen=True)
class FastDiscreteLaw:
    """Float64 joint law of (threshold, in-sample audited count) for large n.

    Same API as DiscreteLaw, with float probabilities computed via vectorized
    binomial PMFs / regularized incomplete beta functions and log-space order
    statistic differences instead of big-integer rational arithmetic.
    """

    n: int
    support: tuple[Fraction, ...]
    pmf: tuple[Fraction, ...]
    joint: dict  # (threshold, in-sample count) -> float probability; threshold may be math.inf

    def deployed_rate(self, t) -> Fraction:
        """P(fresh honest score > t)."""
        return sum((p for s, p in zip(self.support, self.pmf) if s > t), Fraction(0))

    def _marginal(self, key) -> dict:
        out: dict = defaultdict(float)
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
    def mean_rate(self) -> float:
        return float(sum(float(r) * p for r, p in self.rate_law().items()))

    @property
    def mean_in_sample_fraction(self) -> float:
        return float(sum(c * p for c, p in self.in_sample_law().items())) / self.n

    def prob_rate_above(self, r) -> float:
        return float(sum(p for rate, p in self.rate_law().items() if rate > r))


def _fast_tied_terms(
    n: int, k: int, max_above: int, below: int, at: int, above: int, denom: int
):
    """Vectorized float64 P(X_(k) = s_a, #above = c) for c = 0..max_above."""
    if at == 0 or max_above < 0:
        return
    if above == 0:
        c_arr = np.array([0], dtype=np.int64)
        pmf_c = np.array([1.0], dtype=np.float64)
    else:
        c_arr = np.arange(max_above + 1, dtype=np.int64)
        pmf_c = stats.binom.pmf(c_arr, n, above / denom)

    if below == 0:
        probs = pmf_c
    else:
        # P(Bin(n - c, below / (below + at)) <= k - 1) = I_{at / (below + at)}(n - c - k + 1, k).
        p_at_cond = at / (below + at)
        rest = n - c_arr
        cond_cdf = special.betainc(rest - k + 1, k, p_at_cond)
        probs = pmf_c * cond_cdf

    nz = np.flatnonzero(probs > 0.0)
    for idx in nz:
        yield int(c_arr[idx]), float(probs[idx])


def fast_discrete_law(rule: str, n: int, budget_pct, support, pmf) -> FastDiscreteLaw:
    """Fast float64 law for a rule fitted on n iid scores from a finite-support pmf.

    Designed for n >= 1000 (and works for any n >= 2), avoiding big-integer
    arithmetic while matching exact discrete_law to ~1e-13.
    """
    values, w, denom = _normalise(support, pmf)
    size = len(values)
    cum = [0]
    for wi in w:
        cum.append(cum[-1] + wi)
    joint: dict = defaultdict(float)

    if rule == "numpy_linear":
        k, g = linear_index(n, budget_pct)
    elif rule == "higher":
        k, g = higher_index(n, budget_pct), Fraction(0)
    elif rule == "conformal":
        k, g = conformal_index(n, budget_pct), Fraction(0)
    else:
        raise ValueError(f"unknown rule {rule!r}; expected one of {RULES}")

    if k == n + 1:
        joint[(math.inf, 0)] = 1.0
    elif g == 0:
        for a in range(size):
            for c, p in _fast_tied_terms(n, k, n - k, cum[a], w[a], denom - cum[a + 1], denom):
                joint[(values[a], c)] += p
    else:
        j = k
        m = n - j
        for a in range(size):
            for c, p in _fast_tied_terms(n, j, m - 1, cum[a], w[a], denom - cum[a + 1], denom):
                joint[(values[a], c)] += p

        log_comb_nj = float(
            special.gammaln(n + 1) - special.gammaln(j + 1) - special.gammaln(m + 1)
        )
        log_left = [0.0] * size
        for a in range(size):
            f_a = cum[a + 1] / denom
            if cum[a] == 0:
                log_left[a] = j * math.log(f_a)
            else:
                val = -math.expm1(j * math.log1p(-w[a] / cum[a + 1]))
                log_left[a] = j * math.log(f_a) + math.log(val) if val > 0.0 else -math.inf

        log_right = [0.0] * size
        for b in range(size):
            s_bm = (denom - cum[b]) / denom
            if cum[b + 1] == denom:
                log_right[b] = m * math.log(s_bm)
            else:
                val = -math.expm1(m * math.log1p(-w[b] / (denom - cum[b])))
                log_right[b] = m * math.log(s_bm) + math.log(val) if val > 0.0 else -math.inf

        for a in range(size):
            la = log_comb_nj + log_left[a]
            for b in range(a + 1, size):
                lp = la + log_right[b]
                if lp > -745.0:
                    p = math.exp(lp)
                    if p > 0.0:
                        t = (1 - g) * values[a] + g * values[b]
                        joint[(t, m)] += p

    joint = {key: p for key, p in joint.items() if p > 0.0}
    probs = tuple(Fraction(wi, denom) for wi in w)
    return FastDiscreteLaw(n=n, support=tuple(values), pmf=probs, joint=joint)


def empirical_pmf(scores) -> tuple[tuple[Fraction, ...], tuple[Fraction, ...]]:
    """Empirical (support, pmf) as exact Fractions from observed numeric scores."""
    counts: Counter[Fraction] = Counter()
    total = 0
    for s in scores:
        if isinstance(s, bool):
            raise ValueError(f"score must be numeric, got {s!r}")
        if isinstance(s, (float, np.floating)):
            fv = float(s)
            if not math.isfinite(fv):
                raise ValueError(f"score must be finite, got {s!r}")
            val = Fraction(repr(fv))
        elif isinstance(s, np.integer):
            val = Fraction(int(s))
        else:
            val = Fraction(s)
        counts[val] += 1
        total += 1
    if total == 0:
        raise ValueError("scores must be non-empty")
    items = sorted(counts.items())
    support = tuple(v for v, _ in items)
    pmf = tuple(Fraction(c, total) for _, c in items)
    return support, pmf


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
