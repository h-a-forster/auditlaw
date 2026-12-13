# Draft upstream report for ControlArena (`compute_suspicion_threshold`)

**Not filed.** Verified 2026-12-13 against `UKGovernmentBEIS/control-arena`:
- `control_arena/analysis/_metrics.py` is byte-identical (blob `3e71240784171490607d0c9b5df57f53a9218f25`) at both pinned commit `fa57942bcbf681d2a358f6c3f947087a55e3efbc` and `main` (`d78ea86c79195e92171c87b1e8c7727673515ab1`, 2026-11-30).
- **Important duplicate check:** Open issue **UKGovernmentBEIS/control-arena#938** already reports the *in-sample* over-spend (`ceil((n-1)b)` vs `floor(nb)`) and tie under-spend of `compute_suspicion_threshold` + strict `>`, and contributors there propose switching `np.percentile` to `method="inverted_cdf"` or `method="higher"`.
- **Recommended action:** Post the text below as a **comment on #938** (rather than a duplicate issue), because #938 only considers the *in-sample* honest fraction and misses that both `linear` and `inverted_cdf` still overspend by ~2x in expectation on *new* (deployed) honest traffic at small `n * b`, whereas the split-conformal order statistic fixes it for every continuous distribution.

---

## Suggested comment on UKGovernmentBEIS/control-arena#938 (or standalone issue referencing #938)

**Title (if filed standalone):** `compute_suspicion_threshold`: deployed audit rate exceeds `audit_budget` under `linear`, `inverted_cdf`, and `higher` at small `n * b` (follow-up to #938)

One extra finite-sample point to consider before settling on `method="inverted_cdf"` (or `method="higher"`) for `compute_suspicion_threshold` (`control_arena/analysis/_metrics.py:52`, unchanged at `d78ea86`):

The analysis in #938 tracks the **in-sample** fraction of the `n` honest scores above `t`. Operationally, an audit budget constrains the **deployed (out-of-sample)** false-positive rate `R = P(X_new > t)` on fresh honest trajectories drawn from the same distribution. For any continuous score distribution and any order statistic `X_(k)` (1-based), `R ~ Beta(n + 1 - k, k)`, so `E[R] = (n + 1 - k) / (n + 1)`.

That shifts the comparison between the percentile methods:

1. **Current default (`method="linear"`):** At `n = 100, audit_budget = 1%`, `t` interpolates between `X_(99)` and `X_(100)` (`h = 0.99 * 99 = 98.01`). For uniform scores `E[R] = 199 / 10100 = 1.970%` (nearly 2x the 1% budget), `P(R > 2%) = 0.401`, and for *every* continuous distribution `E[R]` lies in `[0.990%, 1.980%]`. At `n = 50, b = 1%`, `E[R] = 2.92%` (uniform; bracket `[1.96%, 3.92%]`).
2. **`method="inverted_cdf"` (proposed above):** Fixes the in-sample count to `floor(nb)` (`1/100` at `n = 100, b = 1%`), because it picks `X_(99)`. On fresh honest traffic, however, `X_(99)` gives `E[R] = 2 / 101 = 1.980%` **for every continuous score distribution** (slightly *higher* than `linear`'s uniform `1.970%`, with `P(R > 2%) = 0.403`).
3. **`method="higher"`:** Matches the finite-sample guarantee at `n = 100, b = 1%` (`X_(100)`, `E[R] = 1/101 = 0.990%`), but still overspends whenever `(n - 1)(1 - b)` is an integer — e.g. at `n = 101, b = 1%`, `linear`, `inverted_cdf`, and `higher` all return `X_(100)`, giving `E[R] = 2 / 102 = 1.961%`.
4. **Exact finite-sample rule (split-conformal index):** Taking `X_(k)` with `k = ceil((n + 1)(1 - b))` (and `+inf`, auditing nothing, when `k > n`, i.e. `(n + 1) b < 1`) guarantees `E[R] = (n + 1 - k) / (n + 1) <= b` for every `n`, every `b`, and every continuous distribution — e.g. `X_(100)` (`0.990%`) at `n = 100, b = 1%`, and `X_(101)` (`0.980%`) at `n = 101, b = 1%`.

### Minimal reproduction (NumPy only)

```python
import numpy as np

rng = np.random.default_rng(20261213)
n, b_pct, reps = 100, 1.0, 200_000
b = b_pct / 100
k = int(np.ceil((n + 1) * (1 - b)))

out = {m: np.empty(reps) for m in ("linear", "inverted_cdf", "higher", "conformal")}
for start in range(0, reps, 10_000):
    x = rng.uniform(size=(10_000, n))
    s = slice(start, start + 10_000)
    for m in ("linear", "inverted_cdf", "higher"):
        t = np.percentile(x, 100 - b_pct, axis=1, method=m)
        out[m][s] = 1.0 - t
    t_conf = np.sort(x, axis=1)[:, k - 1] if k <= n else np.full(10_000, np.inf)
    out["conformal"][s] = np.clip(1.0 - t_conf, 0.0, 1.0)

for m, arr in out.items():
    se = arr.std(ddof=1) / np.sqrt(reps)
    print(f"{m:13s} E[R]={arr.mean():.5f} +- {se:.5f}  P(R>2b)={(arr > 2 * b).mean():.3f}")
```

Output (`numpy 2.5.4`):

```text
linear        E[R]=0.01970 +- 0.00003  P(R>2b)=0.401
inverted_cdf  E[R]=0.01980 +- 0.00003  P(R>2b)=0.403
higher        E[R]=0.00986 +- 0.00002  P(R>2b)=0.131
conformal     E[R]=0.00986 +- 0.00002  P(R>2b)=0.131
```

(At `n = 101, b = 1%`, `linear`, `inverted_cdf`, and `higher` all pick rank `100/101`, giving `E[R] = 2/102 = 0.01961`, while `conformal` picks rank `101/101`, giving `E[R] = 1/102 = 0.00980`.)

### Concrete suggestion

- If the goal is controlling the **in-sample** honest fraction in a retrospective table, reporting the realised honest audit rate alongside `audit_budget` (as proposed in #938) makes the discrepancy explicit, and `inverted_cdf` caps the in-sample fraction at `floor(nb)/n`.
- If the goal is controlling the **out-of-sample / deployed** false-positive rate (as the docstring's *"permitted to be flagged as suspicious"* implies, and whenever thresholds are fit on a calibration split), offering `k = ceil((n + 1)(1 - b))` (with `+inf` when `k > n`) — or clearly documenting the `(n+1)` finite-sample difference when `n * b` is small — avoids silently spending ~2x the nominal budget.
- Note that discrete / tied scores remain separate: with ties, strict `>` can still audit 0% (as #938 notes), which only randomized tie-breaking or reporting the realised rate resolves.
