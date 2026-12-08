"""Report matched-date FX benchmark performance and the random reference range."""

from pathlib import Path

LABELS = {
    "baseline": "20-session trend",
    "cash": "Cash",
    "eurusd_long": "Long EUR/USD",
    "usdjpy_long": "Long USD/JPY",
    "equal_weight": "Equal-weight basket",
}
COLORS = {
    "baseline": "#16626b",
    "cash": "#575a5d",
    "eurusd_long": "#9a4b31",
    "usdjpy_long": "#3566a9",
    "equal_weight": "#805195",
}


def write_benchmark_report(output: Path, manifest: dict, curves, paths, scores) -> None:
    """Write the report and standalone charts for a scored development run."""
    cases = manifest["benchmarks"]
    trials = manifest["completed_random_trials"]
    at_least = manifest["random_at_least_baseline"]
    start = manifest["config"]["first_benchmark_signal"]
    matched = manifest["matched_returns"]
    lines = [
        "# Stage 4 FX benchmarks",
        "",
        f"Benchmark orders start on {start}. Sharpe and correlation use {matched} "
        "matched daily returns from the development window.",
        f"Run `{manifest['run_id']}` · code `{manifest['git_commit']}` · "
        f"configuration `{manifest['config_hash']}` · data `{manifest['data_version']}`.",
        "",
        "| Strategy | Total net return | Annualized vol.* | Sharpe* | Observed drawdown | "
        "Execution costs | Estimated financing | Return correlation with trend* |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for name, row in cases.items():
        sharpe = row["matched_sharpe"]
        correlation = manifest["correlations"][name]
        score_text = "—" if sharpe is None else f"{sharpe:.3f}"
        correlation_text = "—" if correlation is None else f"{correlation:.2f}"
        lines.append(
            f"| {LABELS[name]} | {row['total_return']:.2%} | {row['matched_annualized_vol']:.2%} | "
            f"{score_text} | {row['observed_drawdown']:.2%} | "
            f"${row['execution_cost_usd']:,.2f} | ${row['financing_usd']:,.2f} | "
            f"{correlation_text} |"
        )
    basket = cases["equal_weight"]["entry_currency_units"]
    lines += [
        "",
        "*Measured on the same consecutive observed sessions. Total net return includes the "
        "gain or loss across quote gaps once a valid mark returns. Passive controls use one "
        "times initial capital and fixed units. Trend and random signals use volatility sizing.",
        "",
        "The equal-weight basket's first positioned close had net entry exposure of "
        f"{basket['EUR_units']:,.0f} EUR, {basket['USD_units']:,.0f} USD and "
        f"{basket['JPY_units']:,.0f} JPY in currency units.",
        "",
        "## Seeded random strategies",
        "",
        f"**{at_least} of {trials} paths ({at_least / trials:.1%})** matched or exceeded "
        "the frozen rule's matched-date Sharpe in this development window.",
        "",
        "| Random path percentile | Sharpe | Total net return |",
        "| --- | ---: | ---: |",
    ]
    for percentile, row in manifest["random_quantiles"].items():
        lines.append(
            f"| {float(percentile):.0%} | {row['sharpe']:.3f} | {row['total_return']:.2%} |"
        )
    lines += [
        "",
        "The random reference uses the same cost model and sizing rules as the trend strategy. "
        "Its ranking is a development diagnostic. Stage 5 adds statistical uncertainty estimates.",
        "",
        "![Equity and drawdown comparisons](benchmark_equity.png)",
        "",
        "![Random strategy Sharpe distribution](random_sharpe.png)",
        "",
    ]
    (output / "report.md").write_text("\n".join(lines), encoding="utf-8")
    _plots(
        output,
        curves,
        paths,
        scores,
        cases["baseline"]["matched_sharpe"],
        manifest["settings"]["initial_equity"],
    )


def _plots(output, curves, paths, scores, baseline_score, initial_equity):
    import matplotlib

    matplotlib.use("Agg")
    from matplotlib import pyplot as plt
    from matplotlib.ticker import PercentFormatter, StrMethodFormatter

    fig, (top, bottom) = plt.subplots(2, 1, sharex=True, figsize=(10, 7), layout="constrained")
    quantiles = paths.quantile([0.05, 0.50, 0.95], axis=1).T
    top.fill_between(
        quantiles.index,
        quantiles[0.05],
        quantiles[0.95],
        color="#8898a6",
        alpha=0.22,
        label="Random runs, 5th–95th percentile",
    )
    top.plot(paths.index, quantiles[0.50], color="#647586", linestyle="--", label="Random median")
    # Compute drawdown per path first so the band describes individual strategies.
    drawdowns = paths.div(paths.cummax().clip(lower=initial_equity)).sub(1)
    band = drawdowns.quantile([0.05, 0.95], axis=1).T
    bottom.fill_between(band.index, band[0.05], band[0.95], color="#8898a6", alpha=0.22)
    for name in curves:
        equity = curves[name]
        max_to_date = equity.cummax().clip(lower=initial_equity)
        width = 2.2 if name == "baseline" else 1.2
        top.plot(equity, label=LABELS[name], color=COLORS[name], linewidth=width)
        bottom.plot(equity.div(max_to_date).sub(1), color=COLORS[name], linewidth=width)
    top.set_title("FX development benchmarks", loc="left")
    top.set_ylabel("Account value (USD)")
    top.yaxis.set_major_formatter(StrMethodFormatter("${x:,.0f}"))
    top.legend(ncols=2, fontsize=8, loc="best")
    bottom.set_ylabel("Drawdown")
    bottom.yaxis.set_major_formatter(PercentFormatter(xmax=1))
    for axis in (top, bottom):
        axis.grid(axis="y", alpha=0.22)
    fig.savefig(output / "benchmark_equity.png", dpi=150)
    plt.close(fig)

    fig, axis = plt.subplots(figsize=(8, 4.5), layout="constrained")
    axis.hist(scores, bins=25, color="#8d9eac", edgecolor="white")
    axis.axvline(scores.median(), color="#4f5f6e", linestyle="--", label="Random median")
    axis.axvline(baseline_score, color=COLORS["baseline"], linewidth=2.4, label="20-session trend")
    axis.set(title="Random strategy scores", xlabel="Sharpe on matched dates", ylabel="Paths")
    axis.legend()
    fig.savefig(output / "random_sharpe.png", dpi=150)
    plt.close(fig)
