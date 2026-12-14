import csv
import io
from fractions import Fraction

from auditlaw.__main__ import main


def test_table_cli_reports_exact_headline(capsys):
    assert main(["table", "--n", "100", "--budget", "1"]) == 0
    rows = {r["rule"]: r for r in csv.DictReader(io.StringIO(capsys.readouterr().out))}
    assert Fraction(rows["numpy_linear"]["mean_rate_exact"]) == Fraction(199, 10100)
    assert Fraction(rows["conformal"]["mean_rate_exact"]) == Fraction(1, 101)
    assert float(rows["numpy_linear"]["mean_rate_lower"]) < float(rows["numpy_linear"]["mean_rate"])


def test_committed_table_is_current():
    from pathlib import Path

    from auditlaw.report import table_rows

    path = Path(__file__).resolve().parents[1] / "results" / "table.csv"
    committed = [
        r for r in csv.DictReader(io.StringIO(path.read_text(encoding="utf-8"))) if r["n"] == "100"
    ]
    fresh = [{k: str(v) for k, v in r.items()} for r in table_rows(ns=(100,))]
    assert committed == fresh, "results/ is stale: run python -m auditlaw report"
