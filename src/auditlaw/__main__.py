"""python -m auditlaw table [--n N ...] [--budget PCT ...]   CSV to stdout
python -m auditlaw report [--out DIR]                     regenerate results/
python -m auditlaw figures [--out DIR]                    regenerate results/figures/"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from .report import GRID_B, GRID_N, table_rows, to_csv, write_report


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(prog="python -m auditlaw")
    sub = parser.add_subparsers(dest="command", required=True)
    table = sub.add_parser("table", help="law of the deployed audit rate, as CSV")
    table.add_argument("--n", type=int, nargs="+", default=list(GRID_N))
    table.add_argument("--budget", nargs="+", default=list(GRID_B), help="audit budget in percent")
    report = sub.add_parser(
        "report", help="write table.csv, discrete.csv, safety.csv, exposed.csv, ties.csv, REPORT.md"
    )
    report.add_argument("--out", type=Path, default=Path("results"))
    figs = sub.add_parser(
        "figures", help="write publication figures to results/figures/ (requires matplotlib)"
    )
    figs.add_argument("--out", type=Path, default=Path("results/figures"))
    args = parser.parse_args(argv)

    if args.command == "table":
        sys.stdout.write(to_csv(table_rows(args.n, args.budget)))
    elif args.command == "report":
        write_report(args.out)
    else:
        from .figures import write_figures

        write_figures(args.out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
