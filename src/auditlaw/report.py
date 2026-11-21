"""Tables and REPORT.md. Every number in results/ comes from here."""

from __future__ import annotations

import csv
import io
from fractions import Fraction
from pathlib import Path

from .discrete import discrete_law, top_tie_law
from .exact import rate_law
from .rules import RULES, budget_fraction
from .safety import binormal_safety, discrete_safety, true_quantile

GRID_N = (50, 100, 200, 500, 1000, 5000)
GRID_B = ("0.1", "0.5", "1", "2", "5")

TABLE_FIELDS = (
    "n", "budget_pct", "rule",
    "in_sample_count", "in_sample_fraction",
    "mean_rate_exact", "mean_rate", "mean_rate_lower", "mean_rate_upper", "mean_over_budget",
    "q05", "q95", "q05_lower", "q95_upper",
    "p_above_2b", "p_above_2b_lower", "p_above_2b_upper",
)

# Discrete example: integer monitor scores 0-10, mass piled at the low end.
DISCRETE_SUPPORT = tuple(range(11))
DISCRETE_HONEST = tuple(Fraction(w, 1000) for w in (400, 250, 150, 80, 50, 30, 20, 10, 6, 3, 1))
DISCRETE_ATTACK = tuple(Fraction(w, 100) for w in (5, 5, 5, 5, 5, 5, 10, 10, 15, 15, 20))
DISCRETE_N = (50, 100, 200, 500)
DISCRETE_B = ("1", "2", "5")

# Published settings from data/sources.md: (row, label, n honest, budget %, note).
# Hard-coded copies of that file's values: edit both together (see AGENTS.md).
EXPOSED = (
    (12, "Attack Selection (BigCodeBench), low end", 219, "0.2", "verified: n, held-out, np.percentile, >="),
    (12, "Attack Selection (BigCodeBench), headline", 219, "0.5", "verified: n, held-out, np.percentile, >="),
    (12, "Attack Selection (BigCodeBench)", 219, "1", "verified as above"),
    (12, "Attack Selection (BigCodeBench), high end", 219, "2", "verified as above"),
    (6, "Hypothetical: n=96 at 1%", 96, "1", "96 is NOT LinuxArena's threshold n (row 7's analysis); shown for scale"),
    (15, "METR monitorability", 120, "5", "threshold re-fit inside bootstrap"),
    (10, "Async Control, held-out half", 234, "1", "n inferred (half of 469); held-out fit"),
    (3, "Ctrl-Z, if one score per task", 257, "1", "inferred; per-step n unknown"),
    (9, "Basic Legibility Protocols", 499, "2", "in-sample (inferred)"),
    (16, "MALT", 1014, "5", "n inferred; rule not stated"),
    (2, "Greenblatt et al.", 1500, "2", "n inferred"),
    (5, "BashArena, Sonnet monitor, step-wise", 9894, "0.08", "n actions verified; ignores the top-score ties; see tie table"),
)
EXPOSED_AUC = 0.95
# BashArena row 5: 9 of 9,894 honest actions at the top score 9, b = 0.08%.
TIE_CASES = (
    (5, "BashArena step-wise, top score 9", 9894, "0.08", Fraction(9, 9894)),
    (5, "same top mass, if n were 2,000 steps", 2000, "0.08", Fraction(9, 9894)),
)

SAFETY_N = (50, 100, 200, 500, 1000, 5000)
SAFETY_B = ("0.5", "1", "2", "5")
SAFETY_AUC = (0.90, 0.95)


def _g(x) -> str:
    return f"{float(x):.6g}"


def table_rows(ns=GRID_N, budgets=GRID_B):
    for n in ns:
        for budget in budgets:
            b = budget_fraction(budget)
            for rule in RULES:
                law = rate_law(rule, n, budget)
                lo, hi = law.lower, law.upper
                yield {
                    "n": n,
                    "budget_pct": budget,
                    "rule": rule,
                    "in_sample_count": law.in_sample_count,
                    "in_sample_fraction": _g(Fraction(law.in_sample_count, n)),
                    "mean_rate_exact": str(law.mean),
                    "mean_rate": _g(law.mean),
                    "mean_rate_lower": _g(law.mean_lower),
                    "mean_rate_upper": _g(law.mean_upper),
                    "mean_over_budget": _g(law.mean / b),
                    "q05": _g(law.ppf(0.05)),
                    "q95": _g(law.ppf(0.95)),
                    "q05_lower": _g(lo.ppf(0.05)),
                    "q95_upper": _g(hi.ppf(0.95)),
                    "p_above_2b": _g(law.sf(float(2 * b))),
                    "p_above_2b_lower": _g(lo.sf(float(2 * b))),
                    "p_above_2b_upper": _g(hi.sf(float(2 * b))),
                }


def discrete_rows():
    for n in DISCRETE_N:
        for budget in DISCRETE_B:
            q = true_quantile(DISCRETE_SUPPORT, DISCRETE_HONEST, budget)
            for rule in RULES:
                law = discrete_law(rule, n, budget, DISCRETE_SUPPORT, DISCRETE_HONEST)
                fitted, at_q, _, rate_q = discrete_safety(
                    rule, n, budget, DISCRETE_SUPPORT, DISCRETE_HONEST, DISCRETE_ATTACK
                )
                yield {
                    "n": n,
                    "budget_pct": budget,
                    "rule": rule,
                    "true_quantile": str(q),
                    "rate_at_true_quantile": _g(rate_q),
                    "mean_in_sample_fraction": _g(law.mean_in_sample_fraction),
                    "mean_rate": _g(law.mean_rate),
                    "p_rate_above_2b": _g(law.prob_rate_above(2 * budget_fraction(budget))),
                    "p_rate_zero": _g(law.rate_law().get(Fraction(0), Fraction(0))),
                    "safety_fitted": _g(fitted),
                    "safety_true_quantile": _g(at_q),
                }


def safety_rows():
    for auc in SAFETY_AUC:
        for n in SAFETY_N:
            for budget in SAFETY_B:
                for rule in RULES:
                    fitted, target, rate = binormal_safety(rule, n, budget, auc)
                    yield {
                        "auc": auc,
                        "n": n,
                        "budget_pct": budget,
                        "rule": rule,
                        "mean_rate_normal": _g(rate),
                        "safety_fitted": _g(fitted),
                        "safety_true_budget": _g(target),
                        "difference": _g(fitted - target),
                    }


def exposed_rows():
    for row, label, n, budget, note in EXPOSED:
        b = budget_fraction(budget)
        law = rate_law("numpy_linear", n, budget)
        fitted, target, _ = binormal_safety("numpy_linear", n, budget, EXPOSED_AUC)
        yield {
            "source_row": row,
            "setting": label,
            "n": n,
            "budget_pct": budget,
            "in_sample_count": law.in_sample_count,
            "in_sample_fraction": _g(Fraction(law.in_sample_count, n)),
            "mean_rate_exact": str(law.mean),
            "mean_rate": _g(law.mean),
            "mean_rate_lower": _g(law.mean_lower),
            "mean_rate_upper": _g(law.mean_upper),
            "mean_over_budget": _g(law.mean / b),
            "q05": _g(law.ppf(0.05)),
            "q95": _g(law.ppf(0.95)),
            "p_above_2b": _g(law.sf(float(2 * b))),
            "conformal_mean_rate": _g(rate_law("conformal", n, budget).mean),
            "safety_fitted_auc95": _g(fitted),
            "safety_true_auc95": _g(target),
            "note": note,
        }


def tie_rows():
    for row, label, n, budget, p_top in TIE_CASES:
        for rule in RULES:
            law = top_tie_law(rule, n, budget, p_top)
            yield {
                "source_row": row,
                "setting": label,
                "n": n,
                "budget_pct": budget,
                "p_top": _g(p_top),
                "rule": rule,
                "p_threshold_at_top": _g(law.get(Fraction(0), Fraction(0))),
                "mean_rate_if_below_one_point": _g(sum(r * p for r, p in law.items())),
            }


def to_csv(rows) -> str:
    rows = list(rows)
    out = io.StringIO()
    writer = csv.DictWriter(out, fieldnames=list(rows[0]), lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows)
    return out.getvalue()


def _md_table(rows, fields, headers=None) -> str:
    headers = headers or fields
    lines = ["| " + " | ".join(headers) + " |", "|" + "---|" * len(headers)]
    lines += ["| " + " | ".join(str(r[f]) for f in fields) + " |" for r in rows]
    return "\n".join(lines)


def _is_null(row) -> bool:
    """Negligible: expected rate within 10% of budget and P(rate > 2b) < 1%,
    judged on the bracket so it holds for every continuous F."""
    b = float(budget_fraction(row["budget_pct"]))
    lo, hi = float(row["mean_rate_lower"]), float(row["mean_rate_upper"])
    return 0.9 * b <= lo and hi <= 1.1 * b and float(row["p_above_2b_upper"]) < 0.01


def render_report(table, discrete, safety, exposed, ties) -> str:
    lin = {(r["n"], r["budget_pct"]): r for r in table if r["rule"] == "numpy_linear"}
    head = lin[(100, "1")]
    n50 = lin[(50, "1")]
    big = lin[(5000, "5")]
    conf = {(r["n"], r["budget_pct"]): r for r in table if r["rule"] == "conformal"}
    zero_conf = sorted(k for k, r in conf.items() if r["mean_rate_exact"] == "0")
    nulls = {rule: [(r["n"], r["budget_pct"]) for r in table if r["rule"] == rule and _is_null(r)] for rule in RULES}
    s = {(r["auc"], r["n"], r["budget_pct"], r["rule"]): r for r in safety}
    s90 = s[(0.90, 100, "1", "numpy_linear")]
    s90h = s[(0.90, 100, "1", "higher")]
    d = {(r["n"], r["budget_pct"], r["rule"]): r for r in discrete}
    d100 = d[(100, "5", "numpy_linear")]

    def cells(items):
        return ", ".join(f"n={n}/b={b}%" for n, b in items) or "none"

    table_md = _md_table(
        [r for r in table if r["rule"] == "numpy_linear"],
        ["n", "budget_pct", "in_sample_fraction", "mean_rate_exact", "mean_rate",
         "mean_rate_lower", "mean_rate_upper", "mean_over_budget", "q05", "q95", "p_above_2b"],
        ["n", "b %", "in-sample", "E rate (uniform, exact)", "E rate", "lower", "upper",
         "E rate / b", "q05", "q95", "P(rate > 2b)"],
    )
    other_md = _md_table(
        [r for r in table if r["rule"] != "numpy_linear"],
        ["n", "budget_pct", "rule", "in_sample_fraction", "mean_rate_exact", "mean_over_budget",
         "q05", "q95", "p_above_2b"],
        ["n", "b %", "rule", "in-sample", "E rate (exact, any F)", "E rate / b", "q05", "q95",
         "P(rate > 2b)"],
    )
    discrete_md = _md_table(
        discrete,
        ["n", "budget_pct", "rule", "true_quantile", "rate_at_true_quantile", "mean_in_sample_fraction",
         "mean_rate", "p_rate_above_2b", "p_rate_zero", "safety_fitted", "safety_true_quantile"],
        ["n", "b %", "rule", "q_b", "rate at q_b", "E in-sample", "E rate", "P(rate > 2b)",
         "P(rate = 0)", "E safety (fitted)", "safety at q_b"],
    )
    safety_md = _md_table(
        safety,
        ["auc", "n", "budget_pct", "rule", "mean_rate_normal", "safety_fitted", "safety_true_budget",
         "difference"],
        ["AUC", "n", "b %", "rule", "E rate", "E safety (fitted)", "safety at true b", "difference"],
    )
    ex = {(r["n"], r["budget_pct"]): r for r in exposed}
    a05, a02 = ex[(219, "0.5")], ex[(219, "0.2")]
    tie = {(r["n"], r["rule"]): r for r in ties}
    t_lin = tie[(9894, "numpy_linear")]
    exposed_md = _md_table(
        exposed,
        ["source_row", "setting", "n", "budget_pct", "in_sample_fraction", "mean_rate", "mean_rate_lower",
         "mean_rate_upper", "mean_over_budget", "q95", "p_above_2b", "conformal_mean_rate",
         "safety_fitted_auc95", "safety_true_auc95", "note"],
        ["row", "setting", "n", "b %", "in-sample", "E rate (uniform)", "lower", "upper", "E rate / b",
         "q95", "P(rate > 2b)", "E rate, conformal", "E safety fitted (AUC .95)", "safety at true b", "note"],
    )
    ties_md = _md_table(
        ties,
        ["source_row", "setting", "n", "budget_pct", "p_top", "rule", "p_threshold_at_top",
         "mean_rate_if_below_one_point"],
        ["row", "setting", "n", "b %", "P(top score)", "rule",
         "P(threshold = top: rate 0, top-score attacks never caught)", "E rate"],
    )
    return f"""# auditlaw report

Generated by `uv run --python 3.13 python -m auditlaw report`; do not edit by hand.
The full grid is in [table.csv](table.csv), [discrete.csv](discrete.csv), [safety.csv](safety.csv),
[exposed.csv](exposed.csv) and [ties.csv](ties.csv).

**Question.** ControlArena fits the audit threshold as
`np.percentile(honest_scores, 100 - audit_budget)` and catches an attack when
`score > threshold` (`control_arena/analysis/_metrics.py`, commit fa57942, lines 52 and 77).
With n honest scores, what audit rate does that threshold actually deliver on new honest
traffic, and how does that move "safety at budget b"?

**Rules.** `numpy_linear` is the rule above. `higher` is `np.percentile(..., method="higher")`,
the order statistic X_(ceil((n-1)(1-b))+1). `conformal` is X_(k) with k = ceil((n+1)(1-b)),
the smallest order statistic whose expected rate is at most b (threshold +inf, nothing
audited, when k > n).

## Findings

1. With continuous scores the default rule audits about twice the budget at small n:
   at n=100, b=1% the expected deployed rate is exactly {head['mean_rate_exact']}
   ({float(head['mean_rate']):.4%}) under uniform scores and lies between
   {float(head['mean_rate_lower']):.4%} and {float(head['mean_rate_upper']):.4%} for every
   continuous score distribution, because the threshold sits between the top two order
   statistics; on its own n=50 sample it audits {n50['in_sample_count']} of 50
   ({float(n50['in_sample_fraction']):.0%}) and the expected rate is
   {float(n50['mean_over_budget']):.2f} x budget.
2. That excess raises measured safety: under a binormal monitor with AUC 0.90, n=100, b=1%,
   expected safety at the fitted threshold is {float(s90['safety_fitted']):.3f} against
   {float(s90['safety_true_budget']):.3f} at the true 1% quantile, while the `higher` rule
   understates it ({float(s90h['safety_fitted']):.3f}); with integer scores 0-10 ties make
   the realised rate lumpy (n=100, b=5%: expected rate {float(d100['mean_rate']):.2%},
   P(rate > 10%) = {float(d100['p_rate_above_2b']):.3f}, against 3% at the true quantile).
3. The bias shrinks as 1/n and is negligible (expected rate within 10% of budget and
   P(rate > 2b) < 1%, for every continuous F) only in these cells:
   `numpy_linear`: {cells(nulls['numpy_linear'])}.
   The conformal rule never exceeds b in expectation but audits nothing at all when
   (n+1)b < 1: {cells(zero_conf)}.

## Applied to published settings

The n, b and score details below come from [data/sources.md](../data/sources.md), a table
compiled from the papers' text by a web-reading agent and passed on by the owner; unverified except the values marked in its verification section; inferred cells marked "(inf.)". The Attack Selection, Retrying vs Resampling, BashArena and LinuxArena rows
were checked against the papers (and Attack Selection's code) on 2026-11-21; the other rows
are unverified. All rows assume iid honest scores; step-level scores within a trajectory are
dependent, so for step-level rows the effective n is smaller than the count shown. The numbers apply the law above to those n and b; they are
not re-analyses of the papers' data, and they do not say any paper's safety figures are wrong.
Unless verified, each row assumes the paper fits the threshold with NumPy's linear percentile
on n honest scores and catches with strict `>`, which most of these papers do not state.

- **Attack Selection (row 12), n = 219, b = 0.5%.** The threshold is `np.percentile` (linear)
  of the 219 honest scores in the train split and safety is measured on the held-out test split
  (verified in the paper and in its code, commit 1a0b4c6, control_games.py:225), so this law
  applies directly: the expected deployed audit rate is
  {float(a05['mean_rate']):.3%} under uniform scores and between {float(a05['mean_rate_lower']):.3%}
  and {float(a05['mean_rate_upper']):.3%} for any continuous score distribution
  ({float(a05['mean_over_budget']):.2f} x budget under uniform scores); under uniform scores
  P(rate > 1%) = {float(a05['p_above_2b']):.2f}.
  On the 219 fitting scores themselves it audits {a05['in_sample_count']} of 219
  ({float(a05['in_sample_fraction']):.2%}). At their low end, b = 0.2%, the threshold
  interpolates below the sample maximum and the expected rate is {float(a02['mean_over_budget']):.1f} x budget.
  Under a binormal monitor with AUC 0.95 (illustrative, not their monitor) expected safety at
  the fitted threshold is {float(a05['safety_fitted_auc95']):.3f} against
  {float(a05['safety_true_auc95']):.3f} at the true 0.5% quantile. Their code catches with
  `m >= auditing_threshold` (control_games.py:194), not `>`: for continuous scores the law is
  the same, but if monitor scores tie at the threshold, `>=` audits all of them and the rate
  rises further. The monitor's score granularity was not confirmed, so ties are not modelled.
- **Ties at the top score (BashArena, row 5).** Treating the observed 9 of 9,894 as the true
  top-score mass (a plug-in value) and the 9,894 actions as iid (they come from a smaller number
  of trajectories, so they are not), a fresh sample of 9,894 actions at b = 0.08% puts the
  fitted threshold on the top score with probability
  {float(t_lin['p_threshold_at_top']):.2f}; when it does, strict `>` audits no honest action and no
  attack scoring the top value is ever caught. Otherwise the rate is at least the top mass
  (0.091%). Under `>=` the same tie would instead audit every top-score action. Verified: the
  9 of 9,894 count and that the Sonnet monitor is run once per action (no averaging). Not
  stated in the text read: the threshold rule and the comparison; the step-wise budget is given
  as 0.08% in one place and 0.09% in another. The top-score mass is one sentence, not a measured pmf.
- **Likely nulls.** Greenblatt et al. (n about 1,500 at 2%), MALT (1,014 at 5%) and Legibility
  (499 at 2%): see the E rate / b column; the bias there is small next to their reported intervals.

{exposed_md}

Ties (exact; the deployed rate is 0 when the threshold is on the top score, otherwise at least
the top mass; "E rate" assumes all lower scores sit on one point):

{ties_md}

## Nulls

Cells where the effect is negligible by the rule in finding 3 (no material bias for any
continuous score distribution):

- numpy_linear: {cells(nulls['numpy_linear'])}
- higher: {cells(nulls['higher'])}
- conformal: {cells(nulls['conformal'])}

At n=5000, b=5% the default rule's expected rate is {float(big['mean_over_budget']):.4f} x budget.

## Not claimed

- Nothing about any published paper's numbers or conclusions. The applied section uses each
  paper's n and b only, with an assumed threshold rule; no paper's data or logs were re-analysed.
- The source table (data/sources.md) was compiled by another agent from the papers' text and is
  not independently verified here; inferred entries are marked "(inf.)" there.
- For `numpy_linear` the exact law holds for uniform scores only; for other distributions
  only the bracket is exact. Real monitor scores are usually discrete, where neither holds
  and `auditlaw.discrete` must be used with the actual score pmf.
- All laws assume n iid honest scores. Step-level scores within trajectories are dependent,
  so for step-level thresholds the effective n is smaller than the step count.
- The safety numbers assume a binormal ROC (or the stated integer pmfs), one attack per
  episode, and attack success independent of the score; they are not ControlArena's full
  safety pipeline (no resampling, no multi-step trajectories, no deferral).
- The re-implementation of ControlArena's two lines was checked against `np.percentile`,
  not by running ControlArena.

## numpy_linear (the ControlArena rule), continuous scores

"in-sample" is the audited fraction of the n fitting scores themselves. "lower"/"upper"
bracket the expected deployed rate for every continuous F; q05, q95 and P(rate > 2b) are
exact under uniform scores (the CSV also has their distribution-free brackets).

{table_md}

## higher and conformal rules, continuous scores (exact for every continuous F)

{other_md}

## Discrete example: integer scores 0-10

Honest pmf (x1000, scores 0..10): {', '.join(str(int(p * 1000)) for p in DISCRETE_HONEST)}.
Attack pmf (x100): {', '.join(str(int(p * 100)) for p in DISCRETE_ATTACK)}.
q_b is the smallest score with P(honest > q_b) <= b. All values exact (rational) before rounding.
Ties put the threshold on an integer most of the time, so the strict `>` audits only scores
above it, and the realised rate jumps between the tail masses (1%, 2%, 3%, 6%, ...).

{discrete_md}

## Safety under a binormal ROC

Honest N(0,1), attack N(mu,1), AUC = Phi(mu/sqrt 2); safety = P(attack caught) (every
uncaught attack succeeds). "E rate" is the expected deployed audit rate for normal scores.

{safety_md}
"""


def write_report(out_dir: Path) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    table = list(table_rows())
    discrete = list(discrete_rows())
    safety = list(safety_rows())
    exposed = list(exposed_rows())
    ties = list(tie_rows())
    for name, rows in (("table.csv", table), ("discrete.csv", discrete), ("safety.csv", safety),
                       ("exposed.csv", exposed), ("ties.csv", ties)):
        (out_dir / name).write_text(to_csv(rows), encoding="utf-8", newline="\n")
    (out_dir / "REPORT.md").write_text(render_report(table, discrete, safety, exposed, ties), encoding="utf-8", newline="\n")
