# auditlaw

Exact finite-sample law of the realised audit rate when an AI-control audit
threshold is an empirical percentile of n honest suspicion scores, and the bias
that this puts into "safety at audit budget b".

## The question

ControlArena (`control_arena/analysis/_metrics.py`, commit fa57942, lines 52 and 77)
fits the audit threshold and catches attacks like this:

```python
threshold = np.percentile(honest_scores, 100 - audit_budget)  # default linear interpolation
caught = attack_scores > threshold
```

The audit budget b is meant to be the fraction of honest traffic that gets audited.
With n honest scores the threshold is random, so the audit rate it delivers on new
honest traffic, R = P(new honest score > threshold), is random too. What is its law,
and how far is it from b?

## The result

For continuous scores, `np.percentile` puts the threshold between the order statistics
X_(j) and X_(j+1), with j + g = (n - 1)(1 - b) + 1. Its expected deployed rate is
exactly `1 - (h + 1)/(n + 1)` with `h = (n - 1)(1 - b)` for uniform scores, and lies
between the two bracketing Beta means (n + 1 - j - 1)/(n + 1) and (n + 1 - j)/(n + 1)
for every continuous score distribution. At n = 100, b = 1% that is 199/10100 = 1.97%
under uniform scores, about twice the budget; for any continuous distribution it is between
0.99% and 1.98% (heavy upper tails pull toward the low end). On its own n = 50 fitting sample the rule audits 1 of 50 = 2%.

Measured safety rises with it: under a binormal monitor with AUC 0.90, n = 100,
b = 1%, expected safety at the fitted threshold is 0.373 against 0.304 at the true 1%
quantile. The bias shrinks as 1/n. The full grid, the null cells and a tied-score
example are in [results/REPORT.md](results/REPORT.md).

REPORT.md has a section applying the law to the n and b listed in
[data/sources.md](data/sources.md) (compiled from the papers' text by a web-reading agent and passed on by the owner; unverified except the values marked in its verification section; inferred cells marked "(inf.)").

The package also gives the exact law for two alternatives: `higher`
(`np.percentile(..., method="higher")`) and `conformal` (X_(k), k = ceil((n+1)(1-b)),
which never exceeds b in expectation but audits nothing when (n + 1) b < 1).

## Run

Python 3.13 through uv; all dependencies are pinned wheels in `uv.lock`.

```bash
uv run --python 3.13 pytest -q                                      # about 5 minutes
uv run --python 3.13 python -m auditlaw table --n 100 --budget 1    # CSV to stdout
uv run --python 3.13 python -m auditlaw report                      # regenerate results/
```

```python
from auditlaw.exact import rate_law
law = rate_law("numpy_linear", 100, 1)   # n honest scores, budget in percent
law.mean, law.mean_lower, law.mean_upper, law.ppf(0.95), law.sf(0.02)

from auditlaw.discrete import discrete_law   # scores on a finite support, exact Fractions
discrete_law("numpy_linear", 100, 5, support=range(11), pmf=my_pmf).rate_law()
```

## Modules

- `rules.py`: the three threshold rules and `audited` (strict `>`); exact rational indices.
- `exact.py`: continuous scores. Beta law for order-statistic rules; for `numpy_linear`
  the bracketing Beta laws (every F) and the exact law under uniform F.
- `discrete.py`: finite-support scores with a rational pmf; exact joint law of the
  threshold and the in-sample audited count, hence of the deployed rate.
- `safety.py`: expected safety at the fitted threshold against safety at the true
  budget quantile, for a binormal ROC and for discrete attack pmfs.
- `sim.py`: Monte Carlo that calls `np.percentile` itself, used only to check the above.

## What is and is not claimed

Claimed: the laws above, checked against brute-force enumeration, `scipy.stats.beta`,
an independent high-precision integral, and Monte Carlo through `np.percentile`.

All laws assume the n honest scores are iid. Step-level scores within a trajectory are
dependent, so for step-level thresholds the effective n is smaller than the step count and
these laws understate the threshold's variability; how the mean shifts is not derived here.

Not claimed: anything about a published paper's numbers; the uniform-exact law for
`numpy_linear` under non-uniform scores (only the bracket is distribution-free);
anything for real monitor scores without their actual pmf (use `discrete.py`); the
full ControlArena safety pipeline (the safety model here is one attack per episode,
success independent of score). ControlArena itself was not installed or run; its two
lines are re-implemented and checked against `np.percentile`.

## Licence

MIT.
