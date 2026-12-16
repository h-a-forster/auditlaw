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

import itertools
import math
from dataclasses import dataclass
from fractions import Fraction
from functools import cache, cached_property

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


_LOG_CUTOFF = -45.0  # exp(-45) ~= 2.86e-20, below float64 machine epsilon
QUADRATURE_NODES = 200


def _log_sf(dist, x):
    if hasattr(dist, "logsf"):
        return dist.logsf(x)
    with np.errstate(divide="ignore"):
        return np.log(dist.sf(x))


def _beta_nodes(a: float, b: float, nodes: int, eps: float = 1e-18):
    """Gauss-Legendre nodes/weights for E[phi(U)], U ~ Beta(a, b)."""
    dist = stats.beta(a, b)
    lo, hi = dist.ppf(eps), dist.isf(eps)
    x, w = _legendre(nodes)
    u = 0.5 * (hi - lo) * x + 0.5 * (hi + lo)
    log_p = dist.logpdf(u)
    w = w * np.exp(log_p - log_p.max())
    return u, w / w.sum()


def _find_bracket_root(fn, lo: float, hi: float, steps: int = 36) -> float:
    """Monotone bisection for fn(w) == 0 on [lo, hi] where fn(lo) >= 0 > fn(hi)."""
    a, b = lo, hi
    for _ in range(steps):
        mid = 0.5 * (a + b)
        if mid == a or mid == b:
            break
        if fn(mid) >= 0.0:
            a = mid
        else:
            b = mid
    return b


@dataclass(frozen=True)
class LinearQuadratureLaw:
    """Law of R for numpy_linear with 0 < g < 1 under an arbitrary continuous distribution.

    Conditioning on W = S(X_(j)) ~ Beta(m + 1, j) (m = n - j), the next order
    statistic satisfies S(X_(j+1)) = W * V with V ~ Beta(m, 1) independent of W.
    For any r in (0, 1) with t_r = S^-1(r) and w > r:
      R <= r  iff  X_(j+1) >= y*(w) := t_r + ((1 - g) / g) * (t_r - S^-1(w))
              iff  V <= S(y*(w)) / w,
    giving exact 1D integrals for cdf(r) and sf(r) evaluated by Gauss-Legendre
    quadrature over the active support of the integrand.
    """

    n: int
    j: int
    g: Fraction
    dist: object
    nodes: int = QUADRATURE_NODES

    def __post_init__(self):
        _check_n(self.n)
        if not (1 <= self.j <= self.n - 1 and 0 < self.g < 1):
            raise ValueError(f"need 1 <= j <= n - 1 and 0 < g < 1, got j={self.j}, g={self.g}")
        if isinstance(self.nodes, bool) or not isinstance(self.nodes, int) or self.nodes < 8:
            raise ValueError(f"nodes must be an integer >= 8, got {self.nodes!r}")
        for attr in ("sf", "isf"):
            if not callable(getattr(self.dist, attr, None)):
                raise ValueError(f"dist must provide callable {attr}()")

    @property
    def lower(self) -> OrderStatLaw:
        return OrderStatLaw(self.n, self.j + 1)

    @property
    def upper(self) -> OrderStatLaw:
        return OrderStatLaw(self.n, self.j)

    @property
    def mean_lower(self) -> Fraction:
        return self.lower.mean

    @property
    def mean_upper(self) -> Fraction:
        return self.upper.mean

    @property
    def in_sample_count(self) -> int:
        return self.n - self.j

    @cached_property
    def mean(self) -> float:
        m = self.n - self.j
        s_x, w_x = _beta_nodes(m + 1, self.j, self.nodes)
        # V ~ Beta(m, 1) <=> Z = -m log V ~ Exp(1). Integrating in Z over [0, 45]
        # removes the v -> 0 cusp while keeping v >= exp(-45/m) away from subnormals.
        xl, wl = _legendre(self.nodes)
        z_max = -_LOG_CUTOFF
        z = 0.5 * z_max * (xl + 1.0)
        w_z = wl * np.exp(-z)
        w_z = w_z / w_z.sum()
        v = np.exp(-z / m)
        x = self.dist.isf(s_x)
        y = self.dist.isf(s_x[:, None] * v[None, :])
        t = x[:, None] + float(self.g) * (y - x[:, None])
        return float(w_x @ self.dist.sf(t) @ w_z)

    def _upper_support_cut(self, r: float, t_r: float) -> float:
        """Largest w in [r, 1] where y*(w) <= upper support endpoint of dist."""
        ppf = getattr(self.dist, "ppf", None)
        if ppf is None:
            return 1.0
        u_sup = float(ppf(1.0))
        if not math.isfinite(u_sup):
            return 1.0
        g = float(self.g)
        x_cut = (t_r - g * u_sup) / (1.0 - g)
        w_cut = float(self.dist.sf(x_cut))
        return min(1.0, max(r, w_cut))

    def _log_v_power(self, w, t_r: float) -> np.ndarray | float:
        """m * (log S(y*(w)) - log w), non-positive on (r, 1]."""
        m = self.n - self.j
        g = float(self.g)
        x_w = self.dist.isf(w)
        y_star = t_r + ((1.0 - g) / g) * (t_r - x_w)
        with np.errstate(divide="ignore", invalid="ignore"):
            return m * np.minimum(_log_sf(self.dist, y_star) - np.log(w), 0.0)

    def _active_window(self, r: float, hi: float) -> tuple[float, float]:
        """Sub-interval of [r, hi] where Beta(m+1, j) log-density is within 45 of its max."""
        if hi <= r:
            return r, r
        m, j = self.n - self.j, self.j
        log_c = -special.betaln(m + 1, j)

        def log_fw(w: float) -> float:
            if w <= 0.0 or w >= 1.0:
                return -math.inf
            return float(log_c + m * math.log(w) + (j - 1) * math.log1p(-w))

        mode = m / (self.n - 1)
        w_star = min(hi, max(r, mode))
        peak = log_fw(w_star)
        if not math.isfinite(peak):
            return r, hi
        thresh = peak + _LOG_CUTOFF

        a = r
        if w_star > r and log_fw(r) < thresh:
            # Increasing on [r, w_star]: bisect for log_fw(w) - thresh == 0.
            lo_b, hi_b = r, w_star
            for _ in range(52):
                mid = 0.5 * (lo_b + hi_b)
                if mid == lo_b or mid == hi_b:
                    break
                if log_fw(mid) < thresh:
                    lo_b = mid
                else:
                    hi_b = mid
            a = lo_b

        b = hi
        if hi > w_star and log_fw(hi) < thresh:
            b = _find_bracket_root(lambda w: log_fw(w) - thresh, w_star, hi)
        return a, b

    def _transition_cut(self, r: float, t_r: float, w_cut: float) -> float:
        """Largest w in [r, w_cut] where (S(y*(w)) / w)^m >= exp(-45)."""
        if w_cut <= r:
            return r
        if float(self._log_v_power(w_cut, t_r)) >= _LOG_CUTOFF:
            return w_cut
        return _find_bracket_root(
            lambda w: float(self._log_v_power(w, t_r)) - _LOG_CUTOFF, r, w_cut
        )

    def _split_panels(self, a: float, b: float, t_r: float) -> list[tuple[float, float]]:
        """Split [a, b] at decay milestones of log_v_power to resolve steep boundary layers."""
        if b <= a:
            return []
        knots = [a]
        lo = a
        lv_lo = float(self._log_v_power(lo, t_r))
        lv_b = float(self._log_v_power(b, t_r))
        for level in (-1.0, -5.0, -15.0):
            if lv_lo > level > lv_b:
                wk = _find_bracket_root(
                    lambda w, lvl=level: float(self._log_v_power(w, t_r)) - lvl, lo, b
                )
                if lo < wk < b:
                    knots.append(wk)
                    lo = wk
                    lv_lo = level
        knots.append(b)
        return list(itertools.pairwise(knots))

    def cdf(self, r: float) -> float:
        if r <= 0:
            return 0.0
        if r >= 1:
            return 1.0
        t_r = float(self.dist.isf(r))
        w_cut = self._upper_support_cut(r, t_r)
        w_mid = self._transition_cut(r, t_r, w_cut)
        a, b = self._active_window(r, w_mid)
        panels = self._split_panels(a, b, t_r)
        if not panels:
            return self.upper.cdf(r)
        m, j = self.n - self.j, self.j
        x, wts = _legendre(max(16, self.nodes // len(panels)))
        log_c = -special.betaln(m + 1, j)
        tail = 0.0
        for lo, hi in panels:
            w = 0.5 * (hi - lo) * x + 0.5 * (hi + lo)
            log_vp = self._log_v_power(w, t_r)
            with np.errstate(divide="ignore", invalid="ignore"):
                log_fw = log_c + m * np.log(w) + (j - 1) * np.log1p(-w)
                integrand = np.exp(log_fw + log_vp)
            tail += 0.5 * (hi - lo) * float(np.dot(wts, integrand))
        return min(1.0, self.upper.cdf(r) + tail)

    def sf(self, r: float) -> float:
        if r <= 0:
            return 1.0
        if r >= 1:
            return 0.0
        t_r = float(self.dist.isf(r))
        w_cut = self._upper_support_cut(r, t_r)
        w_mid = self._transition_cut(r, t_r, w_cut)
        a, b = self._active_window(r, w_mid)
        head = 0.0 if w_mid >= 1.0 else self.upper.sf(w_mid)
        panels = self._split_panels(a, b, t_r)
        if not panels:
            return head
        m, j = self.n - self.j, self.j
        x, wts = _legendre(max(16, self.nodes // len(panels)))
        log_c = -special.betaln(m + 1, j)
        mid = 0.0
        for lo, hi in panels:
            w = 0.5 * (hi - lo) * x + 0.5 * (hi + lo)
            log_vp = self._log_v_power(w, t_r)
            with np.errstate(divide="ignore", invalid="ignore"):
                log_fw = log_c + m * np.log(w) + (j - 1) * np.log1p(-w)
                prob_b = -np.expm1(log_vp)
                integrand = np.exp(log_fw) * prob_b
            mid += 0.5 * (hi - lo) * float(np.dot(wts, integrand))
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


def rate_law(
    rule: str, n: int, budget_pct, *, dist=None, nodes: int = QUADRATURE_NODES
) -> OrderStatLaw | LinearUniformLaw | LinearQuadratureLaw:
    """Law of the deployed audit rate for a rule fitted on n continuous scores.

    When rule == "numpy_linear" and dist is None, returns the uniform-exact
    LinearUniformLaw (whose bracket is distribution-free). Pass a continuous
    scipy.stats-like distribution as dist to compute the exact-to-quadrature
    law for that score distribution via LinearQuadratureLaw.
    """
    if rule == "numpy_linear":
        j, g = linear_index(n, budget_pct)
        if g == 0:
            return OrderStatLaw(n, j)
        if dist is None:
            return LinearUniformLaw(n, j, g)
        return LinearQuadratureLaw(n, j, g, dist, nodes=nodes)
    if rule == "higher":
        return OrderStatLaw(n, higher_index(n, budget_pct))
    if rule == "conformal":
        return OrderStatLaw(n, conformal_index(n, budget_pct))
    raise ValueError(f"unknown rule {rule!r}; expected one of {RULES}")
