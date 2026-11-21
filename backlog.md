# backlog

## In progress

- Copy the 17-row sources table to data/sources.md and add an exact-law results section for the most exposed rows (Attack Selection n=219 at b=0.5%; tie cases) (this session, by 03:50 UTC).

## Waiting on me

- Rewrite and post the ControlArena issue drafted below (owner posts; agents do not).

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

## Proposed

- Milestone 2a: sourced table of n honest, audit budget and score granularity from 10-15
  AI-control papers and public logs (each row with a citation and page/line).
- Milestone 2b: re-analyse public control-eval logs with `discrete.py` on their empirical
  score pmfs (expected deployed rate and safety bias at their n and b).
- Milestone 2c: draft a ControlArena issue: `compute_suspicion_threshold` delivers about
  ((n-1)b + 1)/(n+1) expected audit rate (about 2b at n=100, b=1%); offer the conformal
  index or reporting the realised rate; owner rewrites and posts.
- Exact `numpy_linear` law for non-uniform F (normal, discrete-plus-continuous) by
  quadrature over adjacent order statistics, as `safety.expected_at_fitted_normal` does for means.
- Faster discrete enumeration for n >= 1000 (log-space or float with error bound).
- Safety with attack success correlated with score, and with multi-step trajectories.
