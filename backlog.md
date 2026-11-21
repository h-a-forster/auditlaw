# backlog

## In progress


## Waiting on me

## Decided

- 2026-11-21: the hand-derived mean 1 - (h+1)/(n+1), h = (n-1)(1-b), is correct under
  uniform F (exact Fraction test over the grid; 199/10100 at n=100, b=1%). Not distribution-free:
  for other continuous F only the bracket [(n-j)/(n+1), (n+1-j)/(n+1)] holds.
- 2026-11-21: "safety" = population caught / (caught + uncaught successful), attack success
  independent of score; reported with success probability 1 (safety = TPR).
- 2026-11-21: discrete "true budget quantile" = smallest support point with P(X > q) <= b,
  no randomisation at ties.
- 2026-11-21: "negligible" cell = expected rate within 10% of b on both bracket ends and
  P(rate > 2b) < 1% under the upper bracket.
- 2026-11-21: backlog.md is committed (local-only repo, not public).
- 2026-11-21: data/sources.md was compiled by a web-reading agent; rows 5, 6, 8, 12 checked against
  the papers (and Attack Selection's code) and marked; other rows unverified. The applied section
  assumes NumPy's linear percentile with strict `>` unless verified otherwise.
- 2026-11-21: review R6 'Fix now' items 1-7 all applied; none skipped. Item 2 (README pointer only)
  kept even though rows 5/6/8/12 are now verified, since the other 13 rows are not.
- 2026-11-21: Attack Selection catches with `>=` (control_games.py:194 at 1a0b4c6); same law for
  continuous scores, ties not modelled because the monitor's granularity is unconfirmed.

## Proposed

- Milestone 2a: verify the remaining 13 rows of data/sources.md against each paper and its code (n honest, b, threshold
  rule, `>` vs `>=`, in-sample vs held-out, bootstrap re-fit); replace "(inf.)" entries; add
  page/line citations.
- Milestone 2b: re-analyse public control-eval logs with `discrete.py` on their empirical
  score pmfs (expected deployed rate and safety bias at their n and b); first BashArena
  step scores (top-score ties) and Attack Selection's 219-problem splits.
- Milestone 2c: draft a ControlArena issue: `compute_suspicion_threshold` delivers about
  ((n-1)b + 1)/(n+1) expected audit rate (about 2b at n=100, b=1%); offer the conformal
  index or reporting the realised rate; owner rewrites and posts.
- Exact `numpy_linear` law for non-uniform F (normal, discrete-plus-continuous) by
  quadrature over adjacent order statistics, as `safety.expected_at_fitted_normal` does for means.
- Faster discrete enumeration for n >= 1000 (log-space or float with error bound), so real
  tied pmfs at n ~ 10,000 can go through `discrete_law` instead of the two-point `top_tie_law`.
- Safety with attack success correlated with score, and with multi-step trajectories.
- Clustered (non-iid) honest scores: effective n for step-level thresholds (trajectory bootstrap).
- Read the applied rows from data/sources.md instead of hard-coding them in report.py.
- Review R6 minor: tests/test_exact.py:16 and tests/test_safety.py:49 restate the implementation;
  replace with independent checks.
- Apply the verified sources (proj_ideas/research/auditlaw-m2-sources-verified.md, 2026-11-21) before relying on REPORT's 'Applied to published settings': Attack Selection uses a held-out train half and >= on a 1/12 grid (still exposed); BashArena's headline uses ~31.5k honest actions, not 200, so the tie case applies only to its Sonnet side run; LinuxArena's 96 honest runs are the blog's, not the paper's; Retrying vs Resampling is not exposed
