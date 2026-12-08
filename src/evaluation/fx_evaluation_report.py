"""Report the FX evaluation dry run and paired uncertainty."""

LABELS = {
    "baseline": "Trend Sharpe",
    "eurusd_long": "Trend minus long EUR/USD",
    "usdjpy_long": "Trend minus long USD/JPY",
    "equal_weight": "Trend minus equal-weight basket",
}


def _number(value):
    return "—" if value is None else f"{value:.3f}"


def write_fx_evaluation_report(output, result):
    block = result["config"]["bootstrap"]["block_sessions"][0]
    lines = [
        "# Stage 5 FX evaluation dry run",
        "",
        f"Run `{result['run_id']}` · code `{result['git_commit']}` · "
        f"config `{result['config_hash']}` · data `{result['data_version']}`.",
        "",
        "The frozen strategy and passive references are carried through each forward block.",
        "Every bootstrap draw uses the same consecutive weekdays for all strategies.",
        "",
        "| Test dates | Last train label | Purged dates | Matched returns | "
        "Trend Sharpe | Long USD/JPY | Equal-weight basket |",
        "| --- | --- | ---: | ---: | ---: | ---: | ---: |",
    ]
    for row in result["folds"].values():
        score = row["sharpe"]
        lines.append(
            f"| {row['test_start']} to {row['test_end']} | {row['last_training_label']} | "
            f"{row['purged']} | {row['matched_returns']} | {_number(score['baseline'])} | "
            f"{_number(score['usdjpy_long'])} | {_number(score['equal_weight'])} |"
        )
    lines += [
        "",
        f"## Sharpe uncertainty with {block}-weekday blocks",
        "",
        "| Sample | Measure | Daily returns | Estimate | 95% interval |",
        "| --- | --- | ---: | ---: | ---: |",
    ]
    for row in result["intervals"]:
        if row["block"] == block:
            lines.append(
                f"| {row['sample']} | {LABELS[row['comparison']]} | {row['matched_returns']} | "
                f"{row['point']:.3f} | [{row['lower']:.3f}, {row['upper']:.3f}] |"
            )
    lines += [
        "",
        "The CSV includes the longer-block checks and a lower bound using the planned "
        "candidate-selection adjustment.",
        "",
        "## Development diagnostics",
        "",
    ]
    data = result["diagnostics"]
    for year, row in data["annual"].items():
        lines.append(f"- Trend Sharpe in {year} was {_number(row['baseline'])}.")
    for pair, row in data["markets"].items():
        score = row["sharpe"]
        passive = score["eurusd_long" if pair == "EURUSD" else "usdjpy_long"]
        lines.append(
            f"- {pair} trend contribution Sharpe was {_number(score['trend_contribution'])} "
            f"versus {_number(passive)} for holding the pair on {row['dates']} matched dates."
        )
    low, high = data["regimes"]["lower_vol"], data["regimes"]["higher_vol"]
    lines += [
        f"- Forward trend Sharpe was {_number(low['sharpe']['baseline'])} on "
        f"{low['dates']} lower-volatility dates and {_number(high['sharpe']['baseline'])} on "
        f"{high['dates']} higher-volatility dates.",
        f"- Matched-date trend Sharpe was {_number(data['costs']['execution_0x'])} at zero "
        f"execution costs, {_number(data['costs']['baseline'])} at 1×, "
        f"{_number(data['costs']['execution_2x'])} at 2× and "
        f"{_number(data['costs']['execution_3x'])} at 3×.",
        "",
        "The dry run scored zero ML candidates. The 2025 evaluation remains locked.",
        "",
        "![Paired Sharpe differences and confidence intervals](sharpe_uncertainty.png)",
        "",
    ]
    (output / "report.md").write_text("\n".join(lines), encoding="utf-8")
    _plot(output, result["intervals"], block)


def _plot(output, intervals, primary):
    import matplotlib

    matplotlib.use("Agg")
    from matplotlib import pyplot as plt

    order = ["eurusd_long", "usdjpy_long", "equal_weight"]
    fig, axis = plt.subplots(figsize=(8, 4.4), layout="constrained")
    for sample, offset, color in (("development", 0.13, "#16626b"), ("forward", -0.13, "#9a4b31")):
        chosen = {
            row["comparison"]: row
            for row in intervals
            if row["block"] == primary and row["sample"] == sample
        }
        for i, name in enumerate(order):
            row = chosen[name]
            axis.hlines(i + offset, row["lower"], row["upper"], color=color, linewidth=2)
            axis.scatter(
                row["point"],
                i + offset,
                color=color,
                label=sample.title() if i == 0 else None,
                zorder=3,
            )
    axis.axvline(0, color="#686868", linestyle="--", linewidth=1)
    axis.set_yticks(range(len(order)), [LABELS[name] for name in order])
    axis.set_xlabel("Net Sharpe difference and 95% bootstrap interval")
    axis.set_title(f"Paired uncertainty using {primary}-weekday blocks", loc="left")
    axis.grid(axis="x", alpha=0.2)
    axis.legend(loc="best")
    fig.savefig(output / "sharpe_uncertainty.png", dpi=150)
    plt.close(fig)
