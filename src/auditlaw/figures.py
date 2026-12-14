"""Reproducible publication-grade figures for auditlaw.

Requires matplotlib (optional dependency):
    uv run --python 3.13 --with matplotlib python -m auditlaw figures
"""

from __future__ import annotations

from fractions import Fraction
from pathlib import Path

import numpy as np

from .discrete import discrete_law
from .exact import rate_law
from .report import (
    DISCRETE_HONEST,
    DISCRETE_SUPPORT,
    EXPOSED,
    SAFETY_N,
)
from .rules import budget_fraction
from .safety import binormal_safety, true_quantile

# Okabe-Ito colorblind-safe palette
PALETTE = {
    "blue": "#0072B2",
    "vermilion": "#D55E00",
    "green": "#009E73",
    "purple": "#CC79A7",
    "amber": "#E69F00",
    "sky": "#56B4E9",
    "ink": "#222222",
    "muted": "#555555",
    "grid": "#D8D8D8",
}

FIGURES = (
    "fig1_rate_law.png",
    "fig2_safety_and_ties.png",
    "fig3_published_settings.png",
)


def _import_matplotlib():
    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        from matplotlib.lines import Line2D
        from matplotlib.patches import Patch
    except ModuleNotFoundError as exc:
        raise RuntimeError(
            "matplotlib is required to generate figures; run with "
            "`uv run --python 3.13 --with matplotlib python -m auditlaw figures`"
        ) from exc
    return plt, Line2D, Patch


def _configure_style(plt) -> None:
    plt.rcParams.update(
        {
            "font.family": "sans-serif",
            "font.sans-serif": ["DejaVu Sans", "Arial", "Helvetica"],
            "font.size": 9.5,
            "axes.titlesize": 10.5,
            "axes.titleweight": "bold",
            "axes.labelsize": 9.5,
            "axes.edgecolor": "#444444",
            "axes.linewidth": 0.8,
            "xtick.labelsize": 8.8,
            "ytick.labelsize": 8.8,
            "legend.fontsize": 8.5,
            "figure.facecolor": "white",
            "axes.facecolor": "white",
            "savefig.facecolor": "white",
            "savefig.dpi": 300,
        }
    )


def _clean_axes(ax) -> None:
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.grid(True, color=PALETTE["grid"], linestyle="--", linewidth=0.6, alpha=0.75)
    ax.set_axisbelow(True)


def make_fig1_rate_law(out_path: Path) -> Path:
    """Figure 1: Expected rate inflation across (n, b) and full survival law at n=100, b=1%."""
    plt, _, _ = _import_matplotlib()
    _configure_style(plt)

    fig, (ax_a, ax_b) = plt.subplots(
        1, 2, figsize=(11.4, 4.5), gridspec_kw={"width_ratios": [1.1, 1.0]}
    )
    fig.subplots_adjust(wspace=0.28, top=0.84, bottom=0.14, left=0.07, right=0.97)

    # --- Panel A: E[R]/b vs n across budgets for numpy_linear ---
    ns = np.arange(50, 5001)
    budget_specs = [
        ("0.1", "b = 0.1%", PALETTE["purple"]),
        ("0.5", "b = 0.5%", PALETTE["vermilion"]),
        ("1", "b = 1%", PALETTE["blue"]),
        ("2", "b = 2%", PALETTE["amber"]),
        ("5", "b = 5%", PALETTE["green"]),
    ]

    ax_a.axhline(1.0, color=PALETTE["ink"], linestyle=":", linewidth=1.1, zorder=1)
    ax_a.text(
        52,
        0.93,
        "Nominal budget (1.0x)",
        fontsize=8.2,
        color=PALETTE["muted"],
        va="top",
        ha="left",
    )

    for b_str, label, color in budget_specs:
        b_val = float(budget_fraction(b_str))
        ratios = np.array([float(rate_law("numpy_linear", int(n), b_str).mean) / b_val for n in ns])
        ax_a.plot(ns, ratios, color=color, linewidth=2.0, label=label, zorder=3)
        if b_str == "1":
            lo = np.array(
                [float(rate_law("numpy_linear", int(n), b_str).mean_lower) / b_val for n in ns]
            )
            hi = np.array(
                [float(rate_law("numpy_linear", int(n), b_str).mean_upper) / b_val for n in ns]
            )
            ax_a.fill_between(
                ns,
                lo,
                hi,
                color=color,
                alpha=0.16,
                zorder=2,
                label="b = 1% bracket (all cont. F)",
            )

    # Highlight headline point n=100, b=1%
    head_ratio = float(rate_law("numpy_linear", 100, "1").mean) / 0.01
    ax_a.scatter([100], [head_ratio], color=PALETTE["blue"], s=48, zorder=5, edgecolor="white")
    ax_a.annotate(
        f"n = 100, b = 1%\n199/10100 ({head_ratio:.2f}x)",
        xy=(100, head_ratio),
        xytext=(240, 2.35),
        fontsize=8.2,
        color=PALETTE["ink"],
        bbox={"boxstyle": "round,pad=0.28", "fc": "white", "ec": PALETTE["blue"], "lw": 0.9},
        arrowprops={"arrowstyle": "->", "color": PALETTE["blue"], "lw": 1.1},
    )

    ax_a.set_xscale("log")
    ax_a.set_yscale("log")
    ax_a.set_xlim(45, 5600)
    ax_a.set_ylim(0.82, 26.0)
    ax_a.set_xticks([50, 100, 200, 500, 1000, 5000])
    ax_a.get_xaxis().set_major_formatter(plt.ScalarFormatter())
    ax_a.set_yticks([1, 1.5, 2, 3, 5, 10, 20])
    ax_a.set_yticklabels(["1x", "1.5x", "2x", "3x", "5x", "10x", "20x"])
    ax_a.minorticks_off()
    ax_a.set_xlabel("Honest calibration sample size n")
    ax_a.set_ylabel("Expected deployed audit rate / budget (E[R] / b)")
    ax_a.set_title("A. Expected overspend under np.percentile (linear)", loc="left", pad=8)
    ax_a.legend(
        loc="upper right",
        frameon=True,
        facecolor="white",
        edgecolor="#CCCCCC",
        framealpha=0.95,
    )
    _clean_axes(ax_a)

    # --- Panel B: Survival curve P(R > r) at n=100, b=1% ---
    law_lin = rate_law("numpy_linear", 100, "1")
    law_conf = rate_law("conformal", 100, "1")
    r_grid = np.linspace(0.0, 0.055, 220)
    sf_lin = np.array([law_lin.sf(float(r)) for r in r_grid])
    sf_lo = np.array([law_lin.lower.sf(float(r)) for r in r_grid])
    sf_hi = np.array([law_lin.upper.sf(float(r)) for r in r_grid])
    sf_conf = np.array([law_conf.sf(float(r)) for r in r_grid])

    r_pct = r_grid * 100.0
    ax_b.fill_between(
        r_pct,
        sf_lo,
        sf_hi,
        color=PALETTE["blue"],
        alpha=0.16,
        label="numpy_linear bracket (all cont. F)",
        zorder=2,
    )
    ax_b.plot(
        r_pct,
        sf_lin,
        color=PALETTE["blue"],
        linewidth=2.2,
        label=f"numpy_linear, uniform (E[R] = {float(law_lin.mean):.2%})",
        zorder=4,
    )
    ax_b.plot(
        r_pct,
        sf_conf,
        color=PALETTE["green"],
        linewidth=2.2,
        linestyle="--",
        label=f"conformal / higher (E[R] = {float(law_conf.mean):.2%}, any F)",
        zorder=4,
    )

    ax_b.axvline(1.0, color=PALETTE["muted"], linestyle=":", linewidth=1.1, zorder=1)
    ax_b.axvline(2.0, color=PALETTE["vermilion"], linestyle=":", linewidth=1.2, zorder=1)
    ax_b.text(1.06, 0.96, "b = 1%", fontsize=8.2, color=PALETTE["muted"], va="top")
    ax_b.text(2.06, 0.96, "2b = 2%", fontsize=8.2, color=PALETTE["vermilion"], va="top")

    p2b_lin = law_lin.sf(0.02)
    p2b_conf = law_conf.sf(0.02)
    ax_b.scatter(
        [2.0, 2.0],
        [p2b_lin, p2b_conf],
        color=[PALETTE["blue"], PALETTE["green"]],
        s=42,
        zorder=5,
        edgecolor="white",
    )
    ax_b.annotate(
        f"P(R > 2%) = {p2b_lin:.1%}",
        xy=(2.0, p2b_lin),
        xytext=(2.65, 0.48),
        fontsize=8.4,
        color=PALETTE["blue"],
        fontweight="bold",
        arrowprops={"arrowstyle": "->", "color": PALETTE["blue"], "lw": 1.0},
    )
    ax_b.annotate(
        f"P(R > 2%) = {p2b_conf:.1%}",
        xy=(2.0, p2b_conf),
        xytext=(0.18, 0.08),
        fontsize=8.3,
        color=PALETTE["green"],
        fontweight="bold",
        bbox={"boxstyle": "round,pad=0.22", "fc": "white", "ec": PALETTE["green"], "lw": 0.8},
        arrowprops={"arrowstyle": "->", "color": PALETTE["green"], "lw": 1.0},
    )

    ax_b.set_xlim(0.0, 5.5)
    ax_b.set_ylim(0.0, 1.03)
    ax_b.set_xlabel("Realised deployed audit rate r (%)")
    ax_b.set_ylabel("Tail probability P(R > r)")
    ax_b.set_title("B. Realised rate distribution at n = 100, b = 1%", loc="left", pad=8)
    ax_b.legend(
        loc="upper right",
        bbox_to_anchor=(1.0, 0.88),
        frameon=True,
        facecolor="white",
        edgecolor="#CCCCCC",
        framealpha=0.95,
    )
    _clean_axes(ax_b)

    fig.suptitle(
        "Exact Finite-Sample Law of the Deployed Audit Rate (Continuous Honest Scores)",
        fontsize=12.0,
        fontweight="bold",
        color=PALETTE["ink"],
        y=0.97,
    )
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, bbox_inches="tight", pad_inches=0.16)
    plt.close(fig)
    return out_path


def make_fig2_safety_and_ties(out_path: Path) -> Path:
    """Figure 2: Binormal safety bias vs n (AUC 0.90, b=1%) and discrete tie lumpiness."""
    plt, _, _ = _import_matplotlib()
    _configure_style(plt)

    fig, (ax_a, ax_b) = plt.subplots(
        1, 2, figsize=(11.4, 4.5), gridspec_kw={"width_ratios": [1.05, 1.0]}
    )
    fig.subplots_adjust(wspace=0.28, top=0.84, bottom=0.14, left=0.07, right=0.97)

    # --- Panel A: Expected safety vs n under binormal ROC (AUC=0.90, b=1%) ---
    ns_all = list(SAFETY_N)
    saf_lin = []
    saf_hi = []
    saf_conf = []
    target_val = None
    for n in ns_all:
        f_l, targ, _ = binormal_safety("numpy_linear", n, "1", 0.90)
        f_h, _, _ = binormal_safety("higher", n, "1", 0.90)
        f_c, _, _ = binormal_safety("conformal", n, "1", 0.90)
        saf_lin.append(f_l)
        saf_hi.append(f_h)
        saf_conf.append(f_c)
        target_val = targ

    ax_a.axhline(
        target_val,
        color=PALETTE["ink"],
        linestyle=":",
        linewidth=1.2,
        label=f"True 1% quantile safety ({target_val:.3f})",
        zorder=2,
    )
    ax_a.plot(
        ns_all,
        saf_lin,
        color=PALETTE["vermilion"],
        linewidth=2.2,
        marker="o",
        markersize=5.5,
        markeredgecolor="white",
        label="numpy_linear (ControlArena default)",
        zorder=4,
    )
    ax_a.plot(
        ns_all,
        saf_hi,
        color=PALETTE["blue"],
        linewidth=2.0,
        linestyle="--",
        marker="s",
        markersize=5.2,
        markeredgecolor="white",
        label="higher (method='higher')",
        zorder=3,
    )
    # Conformal audits nothing when (n+1)b < 1 (n=50); matches higher at n >= 100
    ax_a.scatter(
        [50],
        [saf_conf[0]],
        color=PALETTE["green"],
        marker="^",
        s=58,
        edgecolor="white",
        zorder=5,
        label="conformal (0 when (n+1)b < 1)",
    )
    ax_a.plot(
        ns_all[1:],
        saf_conf[1:],
        color=PALETTE["green"],
        linewidth=1.8,
        linestyle="-.",
        marker="^",
        markersize=5.0,
        markeredgecolor="white",
        zorder=4,
    )
    ax_a.annotate(
        "conformal = 0\n((n+1)b < 1)",
        xy=(50, 0.0),
        xytext=(58, 0.08),
        fontsize=7.9,
        color=PALETTE["green"],
        fontweight="bold",
        arrowprops={"arrowstyle": "->", "color": PALETTE["green"], "lw": 0.9},
    )

    # Annotate n=100 bias
    s_lin_100 = saf_lin[ns_all.index(100)]
    s_hi_100 = saf_hi[ns_all.index(100)]
    ax_a.annotate(
        f"n = 100: {s_lin_100:.3f}\n(+{s_lin_100 - target_val:.3f} bias)",
        xy=(100, s_lin_100),
        xytext=(195, 0.39),
        fontsize=8.3,
        color=PALETTE["vermilion"],
        fontweight="bold",
        bbox={"boxstyle": "round,pad=0.25", "fc": "white", "ec": PALETTE["vermilion"], "lw": 0.9},
        arrowprops={"arrowstyle": "->", "color": PALETTE["vermilion"], "lw": 1.0},
    )
    ax_a.annotate(
        f"higher / conformal\n{s_hi_100:.3f} ({s_hi_100 - target_val:+.3f})",
        xy=(100, s_hi_100),
        xytext=(215, 0.17),
        fontsize=8.2,
        color=PALETTE["blue"],
        bbox={"boxstyle": "round,pad=0.25", "fc": "white", "ec": PALETTE["blue"], "lw": 0.9},
        arrowprops={"arrowstyle": "->", "color": PALETTE["blue"], "lw": 1.0},
    )

    ax_a.set_xscale("log")
    ax_a.set_xlim(45, 5600)
    ax_a.set_ylim(-0.02, 0.455)
    ax_a.set_xticks([50, 100, 200, 500, 1000, 5000])
    ax_a.get_xaxis().set_major_formatter(plt.ScalarFormatter())
    ax_a.minorticks_off()
    ax_a.set_xlabel("Honest calibration sample size n")
    ax_a.set_ylabel("Expected measured safety")
    ax_a.set_title("A. Safety bias (binormal monitor, AUC = 0.90, b = 1%)", loc="left", pad=8)
    ax_a.legend(
        loc="lower right",
        frameon=True,
        facecolor="white",
        edgecolor="#CCCCCC",
        framealpha=0.95,
    )
    _clean_axes(ax_a)

    # --- Panel B: Discrete integer scores 0-10 at n=100, b=5% ---
    law_d_lin = discrete_law("numpy_linear", 100, "5", DISCRETE_SUPPORT, DISCRETE_HONEST)
    law_d_conf = discrete_law("conformal", 100, "5", DISCRETE_SUPPORT, DISCRETE_HONEST)
    q_true = true_quantile(DISCRETE_SUPPORT, DISCRETE_HONEST, "5")
    rate_q = law_d_lin.deployed_rate(q_true)

    rl_lin = law_d_lin.rate_law()
    rl_conf = law_d_conf.rate_law()
    rates = sorted(
        r
        for r in set(rl_lin) | set(rl_conf)
        if float(rl_lin.get(r, Fraction(0))) >= 0.0005
        or float(rl_conf.get(r, Fraction(0))) >= 0.0005
    )
    x_pos = np.arange(len(rates))
    width = 0.37
    p_lin = [float(rl_lin.get(r, Fraction(0))) for r in rates]
    p_conf = [float(rl_conf.get(r, Fraction(0))) for r in rates]

    bars_lin = ax_b.bar(
        x_pos - width / 2,
        p_lin,
        width=width,
        color=PALETTE["blue"],
        edgecolor="white",
        linewidth=0.6,
        label=f"numpy_linear (E[R] = {float(law_d_lin.mean_rate):.2%})",
        zorder=3,
    )
    bars_conf = ax_b.bar(
        x_pos + width / 2,
        p_conf,
        width=width,
        color=PALETTE["green"],
        edgecolor="white",
        linewidth=0.6,
        label=f"conformal (E[R] = {float(law_d_conf.mean_rate):.2%})",
        zorder=3,
    )

    for bar, val in (*zip(bars_lin, p_lin), *zip(bars_conf, p_conf)):
        if val >= 0.03:
            ax_b.text(
                bar.get_x() + bar.get_width() / 2,
                val + 0.012,
                f"{val:.0%}",
                ha="center",
                va="bottom",
                fontsize=7.6,
                color=PALETTE["ink"],
            )

    # Mark true-quantile rate (4%) and >2b region (>10%)
    idx_q = rates.index(rate_q)
    ax_b.axvline(idx_q + 0.5, color=PALETTE["vermilion"], linestyle=":", linewidth=1.2, zorder=2)
    ax_b.text(
        idx_q + 0.58,
        0.58,
        "Nominal\nb = 5%",
        fontsize=8.0,
        color=PALETTE["vermilion"],
        va="top",
        ha="left",
    )

    # Shaded >2b region (rates > 10%)
    gt_2b = [i for i, r in enumerate(rates) if r > Fraction(1, 10)]
    if gt_2b:
        ax_b.axvspan(
            gt_2b[0] - 0.48,
            gt_2b[-1] + 0.48,
            color=PALETTE["vermilion"],
            alpha=0.10,
            zorder=1,
        )
        p_over = float(law_d_lin.prob_rate_above(Fraction(1, 10)))
        ax_b.annotate(
            f"R > 2b\n({p_over:.1%})",
            xy=(gt_2b[0] - width / 2, p_lin[gt_2b[0]] + 0.008),
            xytext=(gt_2b[0], 0.13),
            ha="center",
            va="bottom",
            fontsize=8.0,
            color=PALETTE["vermilion"],
            fontweight="bold",
            arrowprops={"arrowstyle": "->", "color": PALETTE["vermilion"], "lw": 0.9},
        )

    def _fmt_rate(r: Fraction) -> str:
        pct = float(r) * 100.0
        return f"{pct:.0f}%" if abs(pct - round(pct)) < 1e-9 else f"{pct:.1f}%"

    ax_b.set_xticks(x_pos)
    ax_b.set_xticklabels([_fmt_rate(r) for r in rates])
    ax_b.set_ylim(0.0, 0.66)
    ax_b.set_xlabel("Realised deployed audit rate R (discrete tail masses)")
    ax_b.set_ylabel("Probability P(R = r)")
    ax_b.set_title(
        r"B. Discrete 0-10 score ties (n = 100, b = 5%; $q_b$ gives 4%)", loc="left", pad=8
    )
    ax_b.legend(
        loc="upper left",
        frameon=True,
        facecolor="white",
        edgecolor="#CCCCCC",
        framealpha=0.95,
    )
    _clean_axes(ax_b)

    fig.suptitle(
        "Operational Consequences: Measured Safety Bias and Discrete Score Lumpiness",
        fontsize=12.0,
        fontweight="bold",
        color=PALETTE["ink"],
        y=0.97,
    )
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, bbox_inches="tight", pad_inches=0.16)
    plt.close(fig)
    return out_path


def make_fig3_published_settings(out_path: Path) -> Path:
    """Figure 3: Continuous-score finite-sample law applied to published (n, b) settings."""
    plt, Line2D, Patch = _import_matplotlib()
    _configure_style(plt)

    # Compute exact closed-form means and brackets directly from EXPOSED (O(1), instant).
    rows = []
    for source_row, setting, n, budget, note in EXPOSED:
        b = budget_fraction(budget)
        law = rate_law("numpy_linear", n, budget)
        rows.append(
            {
                "source_row": source_row,
                "setting": setting,
                "n": n,
                "budget_pct": budget,
                "mean_over_budget": float(law.mean / b),
                "lower_over_budget": float(law.mean_lower / b),
                "upper_over_budget": float(law.mean_upper / b),
                "note": note,
            }
        )
    # Sort descending by uniform expected rate / budget
    rows.sort(key=lambda r: r["mean_over_budget"], reverse=True)

    # Short clean labels for y-axis (preserving exact setting identity)
    short_labels = {
        "Attack Selection (BigCodeBench), low end": "Attack Selection (0.2% low end)",
        "Attack Selection (BigCodeBench), headline": "Attack Selection (0.5% headline)",
        "Attack Selection (BigCodeBench)": "Attack Selection (1% budget)",
        "Attack Selection (BigCodeBench), high end": "Attack Selection (2% high end)",
        "Async Control, held-out half": "Async Control (held-out half, inf.)",
        "Ctrl-Z, if one score per task": "Ctrl-Z (if per-task, inf.)",
        "Logit ROCs, BashArena steps, FPR 1e-4": "Logit ROCs (BashArena, 1e-4)",
        "METR monitorability": "METR monitorability",
        "BashArena, Sonnet monitor (side analysis), step-wise": "BashArena (Sonnet side analysis)",
        "Basic Legibility Protocols": "Basic Legibility Protocols",
        "BashArena headline, GPT-4.1 mini monitor, step-wise": (
            "BashArena headline (GPT-4.1m, inf.)"
        ),
        "Greenblatt et al.": "Greenblatt et al. (inf.)",
        "MALT": "METR MALT (inf.)",
        "Retrying vs Resampling, step-wise": "Retrying vs Resampling (inf.)",
    }

    def _tier(row) -> tuple[str, str]:
        if row["source_row"] == 12:
            return PALETTE["vermilion"], "D"  # code + rule verified
        if "inferred" in row["note"]:
            return PALETTE["green"], "s"  # n inferred
        return PALETTE["blue"], "o"  # n & b verified in paper

    fig, ax = plt.subplots(figsize=(10.8, 6.2))
    fig.subplots_adjust(left=0.30, right=0.78, top=0.84, bottom=0.14)

    # Shaded +/-10% negligible band
    ax.axvspan(0.90, 1.10, color=PALETTE["sky"], alpha=0.16, zorder=1)
    ax.axvline(1.0, color=PALETTE["ink"], linestyle=":", linewidth=1.2, zorder=2)

    y_pos = np.arange(len(rows))[::-1]
    for y, row in zip(y_pos, rows):
        mean_r = row["mean_over_budget"]
        lo_r = row["lower_over_budget"]
        hi_r = row["upper_over_budget"]
        color, marker = _tier(row)

        # Distribution-free bracket across all continuous F
        ax.plot([lo_r, hi_r], [y, y], color=color, linewidth=2.6, alpha=0.55, zorder=3)
        ax.plot(
            [lo_r, lo_r], [y - 0.16, y + 0.16], color=color, linewidth=1.4, alpha=0.75, zorder=3
        )
        ax.plot(
            [hi_r, hi_r], [y - 0.16, y + 0.16], color=color, linewidth=1.4, alpha=0.75, zorder=3
        )
        ax.scatter(
            [mean_r],
            [y],
            color=color,
            marker=marker,
            s=52,
            edgecolor="white",
            linewidth=0.7,
            zorder=5,
        )

        # Right-side annotation column in axes coordinates
        n_str = f"{row['n']:,}"
        b_str = f"{row['budget_pct']}%"
        ax.text(
            1.02,
            y,
            f"n={n_str:>6s}, b={b_str:>5s}  {mean_r:5.2f}x",
            transform=ax.get_yaxis_transform(),
            va="center",
            ha="left",
            fontsize=8.3,
            family="monospace",
            color=PALETTE["ink"],
        )

    ax.set_xscale("log")
    ax.set_xlim(0.84, 5.1)
    ax.set_xticks([1.0, 1.25, 1.5, 2.0, 3.0, 4.5])
    ax.set_xticklabels(["1.0x", "1.25x", "1.5x", "2.0x", "3.0x", "4.5x"])
    ax.minorticks_off()
    ax.set_yticks(y_pos)
    ax.set_yticklabels([short_labels[r["setting"]] for r in rows])
    ax.set_ylim(-0.7, len(rows) - 0.3)
    ax.set_xlabel("Expected deployed audit rate / nominal budget (E[R] / b, log scale)")
    _clean_axes(ax)
    ax.grid(True, axis="x", color=PALETTE["grid"], linestyle="--", linewidth=0.6, alpha=0.8)
    ax.grid(False, axis="y")

    # Right column header aligned column-for-column with monospace rows
    ax.text(
        1.02,
        len(rows) - 0.15,
        f"{'Setting (n, b)':<17s}  {'E[R]/b':>6s}",
        transform=ax.get_yaxis_transform(),
        va="bottom",
        ha="left",
        fontsize=8.3,
        fontweight="bold",
        family="monospace",
        color=PALETTE["muted"],
    )

    legend_handles = [
        Line2D(
            [0],
            [0],
            color=PALETTE["vermilion"],
            marker="D",
            lw=2.2,
            markersize=6.5,
            markeredgecolor="white",
            label="Code & np.percentile rule verified",
        ),
        Line2D(
            [0],
            [0],
            color=PALETTE["blue"],
            marker="o",
            lw=2.2,
            markersize=6.5,
            markeredgecolor="white",
            label="n and b verified in paper",
        ),
        Line2D(
            [0],
            [0],
            color=PALETTE["green"],
            marker="s",
            lw=2.2,
            markersize=6.5,
            markeredgecolor="white",
            label="n inferred (inf.) from paper text",
        ),
        Patch(
            facecolor=PALETTE["sky"],
            alpha=0.22,
            edgecolor="none",
            label="Within ±10% of nominal budget",
        ),
    ]
    ax.legend(
        handles=legend_handles,
        loc="lower right",
        frameon=True,
        facecolor="white",
        edgecolor="#CCCCCC",
        framealpha=0.96,
        fontsize=8.2,
    )

    fig.suptitle(
        "Finite-Sample Audit-Rate Inflation Across Published Control Settings",
        fontsize=12.0,
        fontweight="bold",
        color=PALETTE["ink"],
        y=0.95,
    )
    fig.text(
        0.5,
        0.895,
        "Markers: uniform-exact E[R]/b under np.percentile (linear). "
        "Horizontal bars: exact distribution-free bracket across all continuous F.",
        ha="center",
        fontsize=8.8,
        color=PALETTE["muted"],
    )
    fig.text(
        0.5,
        0.025,
        "Assumes iid continuous honest scores and np.percentile (linear) with strict >. "
        "Applies the law to each paper's (n, b) only; does not re-analyse any paper's data.",
        ha="center",
        fontsize=8.0,
        style="italic",
        color=PALETTE["muted"],
    )

    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, bbox_inches="tight", pad_inches=0.16)
    plt.close(fig)
    return out_path


def write_figures(out_dir: Path) -> list[Path]:
    """Generate all publication figures into out_dir."""
    out_dir.mkdir(parents=True, exist_ok=True)
    return [
        make_fig1_rate_law(out_dir / "fig1_rate_law.png"),
        make_fig2_safety_and_ties(out_dir / "fig2_safety_and_ties.png"),
        make_fig3_published_settings(out_dir / "fig3_published_settings.png"),
    ]
