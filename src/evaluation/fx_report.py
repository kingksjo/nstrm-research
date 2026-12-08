"""Write the Stage 3 development report and standard equity plots."""

from pathlib import Path

import pandas as pd


def _format(value, spec):
    return "—" if value is None else format(value, spec)


def _metrics_row(name, value):
    return (
        "| "
        + " | ".join(
            (
                name,
                _format(value["total_return"], ".2%"),
                _format(value["annualized_return"], ".2%"),
                _format(value["annualized_vol"], ".2%"),
                _format(value["sharpe"], ".3f"),
                _format(value["max_observed_drawdown"], ".2%"),
                _format(value["calmar"], ".2f"),
                _format(value["avg_daily_turnover"], ".2%"),
                _format(value["avg_closed_holding_sessions"], ".1f"),
                str(value["observed_daily_returns"]),
            )
        )
        + " |"
    )


def write_fx_report(output: Path, manifest: dict) -> None:
    cases = manifest["scenarios"]
    baseline = cases["baseline"]
    markets = manifest["config"]["universe"]["markets"]
    title = "Stage 3 FX trend baseline" if len(markets) == 2 else "Six-pair FX trend baseline"
    lines = [
        f"# {title}",
        "",
        f"Development window: {manifest['start']} through {manifest['end']}. "
        f"Holdout begins {manifest['locked_test_start']}.",
        f"Run `{manifest['run_id']}` · code `{manifest['git_commit']}` · "
        f"configuration `{manifest['config_hash']}` · data `{manifest['data_version']}`.",
        f"Completed scenarios: {len(cases)}. The pre-specified headline is the 1× baseline.",
        "",
        "## Execution, financing and timing checks",
        "",
        "| Scenario | Total return | Annualized return | Annualized vol. | Sharpe | "
        "Max observed drawdown | Calmar | Daily turnover | Holding sessions | Daily returns |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    lines.extend(_metrics_row(name, case["metrics"]["portfolio"]) for name, case in cases.items())
    lines += [
        "",
        "## Baseline by year and pair",
        "",
        "| Segment | Total return | Annualized return | Annualized vol. | Sharpe | "
        "Max observed drawdown | Calmar | Daily turnover | Holding sessions | Daily returns |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for group in ("by_year", "by_pair"):
        lines.extend(
            _metrics_row(name, metric) for name, metric in baseline["metrics"][group].items()
        )
    lines += [
        "",
        "Pair returns measure contributions on the full portfolio's starting USD capital.",
        "",
        "## Baseline accounting in USD",
        "",
        "| Segment | Price P&L | Spread cost | Commission | Slippage | Estimated financing |",
        "| --- | ---: | ---: | ---: | ---: | ---: |",
    ]
    for segment, amounts in baseline["cashflows"].items():
        values = (
            f"{amounts[key]:,.2f}"
            for key in (
                "price_pnl_usd",
                "spread_usd",
                "commission_usd",
                "slippage_usd",
                "financing_usd",
            )
        )
        lines.append("| " + " | ".join((segment, *values)) + " |")
    lines += [
        "",
        f"First fill: {baseline['first_fill_utc']}. Fills: {baseline['fills']}. "
        f"Missing portfolio marks: {baseline['metrics']['portfolio']['missing_marks']}.",
        "",
        "Daily metrics use adjacent observed equity values. Total return uses observed endpoints. "
        "The calendar includes warm-up. Remaining open exposure is valued at the last midpoint.",
        "Financing is estimated. See the manifest and per-scenario ledgers for settings, "
        "data fingerprints, missing quote counts and terminal exposures.",
        "",
        "Stage 4 adds benchmark comparisons. Stage 5 adds uncertainty estimates."
        if len(markets) == 2
        else "This development run records the six-pair baseline for the ML comparison.",
        "",
        "![Equity and drawdown](equity_drawdown.png)",
        "",
    ]
    (output / "report.md").write_text("\n".join(lines), encoding="utf-8")


def plot_fx_equity(path: Path, equity: pd.Series, initial_equity: float) -> None:
    import matplotlib

    matplotlib.use("Agg")
    from matplotlib import pyplot as plt
    from matplotlib.ticker import PercentFormatter, StrMethodFormatter

    drawdown = equity.div(equity.cummax().clip(lower=initial_equity)).sub(1)
    figure, (top, bottom) = plt.subplots(2, 1, sharex=True, figsize=(9, 6), layout="constrained")
    top.plot(equity.index, equity, color="#176673", linewidth=1.35)
    top.set_title("FX trend baseline · development window", loc="left")
    top.set_ylabel("Account value (USD)")
    top.yaxis.set_major_formatter(StrMethodFormatter("${x:,.0f}"))
    bottom.fill_between(drawdown.index, drawdown, 0, color="#9e4c27", alpha=0.22)
    bottom.plot(drawdown.index, drawdown, color="#9e4c27", linewidth=1.2)
    bottom.set_ylabel("Drawdown")
    bottom.yaxis.set_major_formatter(PercentFormatter(xmax=1))
    for axis in (top, bottom):
        axis.grid(axis="y", alpha=0.25)
    figure.savefig(path, dpi=150)
    plt.close(figure)
