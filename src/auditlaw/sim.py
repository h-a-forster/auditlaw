"""Monte Carlo cross-check. Thresholds come from np.percentile itself, not from
the re-implementation in rules.py, so a simulation that agrees with exact.py
checks the derivation against the real ControlArena rule."""

from __future__ import annotations

import math
from collections import Counter
from fractions import Fraction

import numpy as np

from .rules import RULES, conformal_index


def thresholds(rule: str, samples: np.ndarray, budget_pct: float) -> np.ndarray:
    """Fitted threshold for each row of samples."""
    if rule == "numpy_linear":
        return np.percentile(samples, 100 - budget_pct, axis=1)
    if rule == "higher":
        return np.percentile(samples, 100 - budget_pct, axis=1, method="higher")
    if rule == "conformal":
        n = samples.shape[1]
        k = conformal_index(n, budget_pct)
        if k > n:
            return np.full(samples.shape[0], math.inf)
        return np.partition(samples, k - 1, axis=1)[:, k - 1]
    raise ValueError(f"unknown rule {rule!r}; expected one of {RULES}")


def simulate(dist, n: int, budget_pct: float, draws: int, seed: int, chunk: int = 20_000):
    """Deployed rates and in-sample counts for all three rules on shared samples.

    dist is a frozen scipy.stats continuous distribution. Returns
    {rule: (rates, in_sample_counts)}, arrays of length draws.
    """
    rng = np.random.default_rng(seed)
    rates = {rule: np.empty(draws) for rule in RULES}
    counts = {rule: np.empty(draws, dtype=np.int64) for rule in RULES}
    for start in range(0, draws, chunk):
        size = min(chunk, draws - start)
        samples = dist.rvs(size=(size, n), random_state=rng)
        for rule in RULES:
            t = thresholds(rule, samples, budget_pct)
            rates[rule][start : start + size] = dist.sf(t)
            counts[rule][start : start + size] = (samples > t[:, None]).sum(axis=1)
    return {rule: (rates[rule], counts[rule]) for rule in RULES}


def simulate_discrete(rule: str, support, pmf, n: int, budget_pct: float, draws: int, seed: int):
    """Empirical joint frequencies of (threshold, in-sample count) on a finite support.

    Thresholds are floats here; compare them to the exact Fractions by value.
    """
    rng = np.random.default_rng(seed)
    values = np.array([float(Fraction(s)) for s in support])
    probs = np.array([float(Fraction(p)) for p in pmf])
    samples = rng.choice(values, size=(draws, n), p=probs)
    t = thresholds(rule, samples, budget_pct)
    count = (samples > t[:, None]).sum(axis=1)
    freq = Counter(zip(t.tolist(), count.tolist()))
    return {key: c / draws for key, c in freq.items()}
