"""Verify the six-pair development inputs before scoring the expanded baseline."""

import argparse
import json
from pathlib import Path

import pandas as pd
import yaml

from src.data.fx_backtest import ALL_PAIRS, load_fx_development
from src.data.histdata_fx import reference_check
from src.engine.fx import signal_midpoints
from src.repro import hash_dataframe


def audit_six_pairs(quote_dir, funding_dir, reference, config_path, output):
    config = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    sessions = load_fx_development(
        quote_dir, funding_dir, config["start"], config["end"], pairs=ALL_PAIRS
    )
    midpoints = signal_midpoints(sessions)
    observed = midpoints.notna()
    london = pd.DataFrame(
        {pair: frame["london_quote_utc"].notna() for pair, frame in sessions.items()}
    )
    eligible = observed & london
    both = eligible.all(axis=1)
    n = len(both)
    fingerprints = {pair: hash_dataframe(frame) for pair, frame in sessions.items()}
    lines = [
        "# Six-pair FX development data validation",
        "",
        f"Development dates run from {config['start']} through {config['end']}.",
        f"All six pairs have both scheduled quotes on **{both.sum()} of {n} weekdays**.",
        "Holidays and missing quotes stay on the calendar. The loader masks any execution "
        "quote beyond the development boundary.",
        "",
        "| Pair | Signal quote | Next London quote | Both | Financing inputs |",
        "| --- | ---: | ---: | ---: | ---: |",
    ]
    for pair in ALL_PAIRS:
        lines.append(
            f"| {pair} | {observed[pair].sum()}/{n} | {london[pair].sum()}/{n} | "
            f"{eligible[pair].sum()}/{n} | {len(sessions[pair])}/{n} |"
        )
    lines += ["", "| Month | All six eligible | Weekdays |", "| --- | ---: | ---: |"]
    for month, observed_month in both.groupby(both.index.to_period("M")):
        lines.append(f"| {month} | {observed_month.sum()} | {len(observed_month)} |")
    lines += reference_check({pair: midpoints[pair].copy() for pair in ALL_PAIRS}, reference)
    lines += [
        "",
        "## Reproducibility",
        "",
        f"- HistData snapshot `{quote_dir.name}`",
        f"- Quote and financing fingerprints `{json.dumps(fingerprints, sort_keys=True)}`",
        "- [Financing audit](fx_six_pair_financing.md)",
        "",
    ]
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text("\n".join(lines), encoding="utf-8")
    print(f"Verified {both.sum()}/{n} jointly eligible sessions. Report: {output}")
    print(json.dumps(fingerprints, sort_keys=True))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--quotes", type=Path, required=True)
    parser.add_argument("--financing", type=Path, required=True)
    parser.add_argument("--reference", type=Path, required=True)
    parser.add_argument(
        "--config", type=Path, default=Path("config/histdata_fx_six_pair_development.yaml")
    )
    parser.add_argument("--report", type=Path, default=Path("reports/fx_six_pair_data.md"))
    args = parser.parse_args()
    audit_six_pairs(args.quotes, args.financing, args.reference, args.config, args.report)


if __name__ == "__main__":
    main()
