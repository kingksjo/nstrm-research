"""Small human-readable scorecard and chart for the first FX ML trial."""

import matplotlib

matplotlib.use("Agg")
from matplotlib import pyplot as plt  # noqa: E402

GATE_LABELS = {
    "minimum_lift": "Net Sharpe lift of at least +0.10",
    "positive_adjusted_lower_bound": "Positive adjusted uncertainty lower bound",
    "positive_blocks": "Positive in at least two of three forward blocks",
    "positive_pairs": "Positive for at least four of six pair contributions",
    "positive_after_each_pair_removed": "Positive with any one pair removed",
    "positive_double_cost_lift": "Positive with doubled execution costs",
}


def _chart(path, daily):
    fig, ax = plt.subplots(figsize=(9, 4.4), layout="constrained")
    for name, label, color in (
        ("trend", "20-session trend", "#1d5480"),
        ("logistic", "Logistic regression", "#ad5324"),
    ):
        cumulative = daily[name].dropna().add(1).cumprod().sub(1).mul(100)
        ax.plot(cumulative.index, cumulative, label=label, color=color, linewidth=2)
    ax.axhline(0, color="#5c6268", linewidth=0.8)
    ax.set(
        title="Six-pair FX forward comparison",
        ylabel="Compounded net return (%)",
        xlabel="2024 forward test dates",
    )
    ax.grid(axis="y", alpha=0.25)
    ax.legend(frameon=False)
    fig.savefig(path, dpi=150)
    plt.close(fig)


def _number(value):
    return f"{value:+.3f}" if value is not None else "NA"


def write_logistic_report(out, manifest, daily):
    summary = manifest["comparison"]
    run = manifest["run_id"]
    verdict = (
        "The candidate cleared the forward checks."
        if summary["cleared_forward_gate"]
        else "The candidate did not clear the forward checks."
    )
    lines = [
        "# Stage 6 FX logistic trial",
        "",
        verdict + " The 2025 data remains locked.",
        "",
        f"Run `{run}`. One candidate and three prespecified diagnostics. The three 2024 "
        "forward blocks use the same six pairs, execution timing and costs. The trend rule "
        "carries its existing positions into the forward period. The model starts flat at "
        "the first forward cutoff. Matched scoring starts with its first eligible London "
        "execution date. Returns below compound the matched daily returns.",
        "",
        "![Net return comparison](forward_equity.png)",
        "",
        "| Strategy | Dates | Net return | Net Sharpe | Max drawdown | Daily turnover |",
        "| --- | ---: | ---: | ---: | ---: | ---: |",
    ]
    for name, stats in summary["scores"].items():
        lines.append(
            f"| {name} | {stats['matched_dates']} | {stats['net_return']:.2%} | "
            f"{_number(stats['sharpe'])} | {abs(stats['drawdown']):.2%} | "
            f"{stats['mean_daily_turnover']:.2%} |"
        )
    lines += [
        "",
        "## Adoption checks",
        "",
        f"Net Sharpe lift {_number(summary['sharpe_lift'])}. "
        f"At double execution cost {_number(summary['double_cost_lift'])}.",
        "",
        "| Forward check | Result |",
        "| --- | --- |",
    ]
    for name, passed in summary["gates"].items():
        lines.append(f"| {GATE_LABELS[name]} | {'Pass' if passed else 'Fail'} |")
    lines += [
        "",
        "| Bootstrap block length | 95% interval | Adjusted lower bound |",
        "| ---: | ---: | ---: |",
    ]
    for block, item in summary["bootstrap"].items():
        lo, hi = item["ci_95"]
        lines.append(f"| {block} | [{lo:+.3f}, {hi:+.3f}] | {item['adjusted_lower']:+.3f} |")
    lines += ["", "| Forward block | Matched dates | Sharpe lift |", "| --- | ---: | ---: |"]
    for item in summary["folds"].values():
        lines.append(
            f"| {item['first']} to {item['last']} | {item['dates']} | "
            f"{_number(item['sharpe_lift'])} |"
        )
    lines += [
        "",
        "| Pair | Contribution lift | Portfolio lift without pair |",
        "| --- | ---: | ---: |",
    ]
    for pair, value in summary["pair_contribution_lifts"].items():
        lines.append(f"| {pair} | {_number(value)} | {_number(summary['drop_one_lifts'][pair])} |")
    lines += [
        "",
        "## Prediction diagnostics",
        "",
        "The constant prediction uses each fold's training up-rate. All prediction "
        "scores use eligible five-session outcomes within each test block.",
        "",
        "| Fit | Labels | Accuracy | AUC | Log loss | Constant log loss | Sharpe lift |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for name, fit in manifest["fit_trials"].items():
        score = fit["prediction_scores"]
        lift = manifest["diagnostics"].get(name, summary)["sharpe_lift"]
        auc = f"{score['roc_auc']:.3f}" if score["roc_auc"] is not None else "NA"
        lines.append(
            f"| {name} | {score['labels']} | {score['accuracy']:.1%} | {auc} | "
            f"{score['log_loss']:.3f} | {score['constant_log_loss']:.3f} | "
            f"{_number(lift)} |"
        )
    fits = manifest["fit_trials"]["logistic"]["fold_fits"]
    lines += [
        "",
        "| Feature | " + " | ".join(fits) + " |",
        "| --- | " + " | ".join(["---:"] * len(fits)) + " |",
    ]
    for feature in next(iter(fits.values()))["features"]:
        values = " | ".join(
            f"{fit['features'][feature]['coefficient']:+.3f}" for fit in fits.values()
        )
        lines.append(f"| {feature} | {values} |")
    lines += [
        "",
        "[Run manifest](manifest.json) · [Forecast ledger](logistic/predictions.parquet) "
        "· [Fold membership](fold_rows.parquet)",
        "",
    ]
    _chart(out / "forward_equity.png", daily)
    (out / "report.md").write_text("\n".join(lines), encoding="utf-8")
