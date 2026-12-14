from fractions import Fraction

from auditlaw import report
from auditlaw.rules import budget_fraction, linear_index


def test_inferred_sample_sizes_match_source_table():
    # data/sources.md rows 5, 7, 8:
    # ~31.5k actions (n*b ~ 25), ~40k steps (n*b ~ 120), ~40k steps (n*b ~ 4).
    assert report.BASHARENA_HEADLINE_N == 31_500
    assert report.RETRY_RESAMPLE_N == 40_000
    exposed = {(n, b) for _, _, n, b, _ in report.EXPOSED}
    for n, budget, nb in ((31_500, "0.08", 25), (40_000, "0.3", 120), (40_000, "0.01", 4)):
        assert (n, budget) in exposed
        assert round(n * budget_fraction(budget)) == nb


def test_attack_selection_threshold_position():
    # n = 219: at 0.5% the threshold is 91% of the way from the 3rd- to the 2nd-largest score;
    # at 0.2% it lies between the 2nd-largest and the maximum.
    assert linear_index(219, "0.5") == (217, Fraction(91, 100))
    j, g = linear_index(219, "0.2")
    assert j == 218 and 0 < g < 1


def test_ordinal():
    assert [report._ordinal(k) for k in (1, 2, 3, 4, 11, 12, 13, 21, 22)] == [
        "1st",
        "2nd",
        "3rd",
        "4th",
        "11th",
        "12th",
        "13th",
        "21st",
        "22nd",
    ]


def test_discrete_prose_matches_true_quantile_rate():
    from auditlaw.safety import true_quantile

    q5 = true_quantile(report.DISCRETE_SUPPORT, report.DISCRETE_HONEST, "5")
    rate_q5 = sum(p for s, p in zip(report.DISCRETE_SUPPORT, report.DISCRETE_HONEST) if s > q5)
    assert rate_q5 == Fraction(4, 100)


def test_to_csv_rejects_empty():
    import pytest

    with pytest.raises(ValueError):
        report.to_csv([])


def test_figures_module_imports_without_matplotlib():
    from pathlib import Path

    from auditlaw import figures

    fig_dir = Path(__file__).resolve().parents[1] / "results" / "figures"
    for name in figures.FIGURES:
        assert (fig_dir / name).is_file(), f"missing figure {name}"
