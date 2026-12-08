"""Import monthly HistData bid and ask archives into the daily FX pilot."""

import argparse
import json
from datetime import timedelta, timezone
from hashlib import file_digest
from pathlib import Path
from uuid import uuid4
from zipfile import BadZipFile, ZipFile

import numpy as np
import pandas as pd
import yaml

from src.data.dukascopy_fx import (
    daily_quotes,
    session_times,
    snapshot_version,
    summarize,
    window_bounds,
    window_hours,
)

SOURCE_TIMEZONE = timezone(timedelta(hours=-5))
PRICE_DIVISOR = 1_000_000
REFERENCE_SERIES = {
    "EURUSD": "DEXUSEU",
    "USDJPY": "DEXJPUS",
    "GBPUSD": "DEXUSUK",
    "AUDUSD": "DEXUSAL",
    "USDCAD": "DEXCAUS",
    "USDCHF": "DEXSZUS",
}


def quote_windows(sessions: dict, width: timedelta) -> tuple[set, set]:
    minutes = set()
    hours = set()
    for targets in sessions.values():
        for name, target in targets.items():
            if target is not None:
                start, end = window_bounds(target, width, name == "signal")
                hours.update(window_hours(start, end))
                minutes.update(
                    instant.astimezone(SOURCE_TIMEZONE).strftime("%Y%m%d %H%M")
                    for instant in pd.date_range(
                        start.replace(second=0, microsecond=0), end, freq="min"
                    )
                )
    return minutes, hours


def load_archives(archives: list[Path], minutes: set, hours: set) -> tuple[dict, int]:
    ticks = {hour: [] for hour in hours}
    invalid = 0
    for path in archives:
        pair, month = path.stem.rsplit("_", 1)
        csv_member = f"DAT_ASCII_{pair}_T_{month.replace('-', '')}.csv"
        with ZipFile(path) as archive, archive.open(csv_member) as member:
            chunks = pd.read_csv(
                member,
                names=["stamp", "bid", "ask", "volume"],
                usecols=["stamp", "bid", "ask"],
                dtype={"stamp": "string", "bid": "float64", "ask": "float64"},
                chunksize=200_000,
            )
            for chunk in chunks:
                sampled = chunk.loc[chunk["stamp"].str[:13].isin(minutes)]
                stamps = pd.to_datetime(sampled["stamp"], format="%Y%m%d %H%M%S%f", errors="coerce")
                valid = (
                    stamps.notna()
                    & np.isfinite(sampled["ask"])
                    & (sampled["ask"] >= sampled["bid"])
                    & (sampled["bid"] > 0)
                )
                invalid += int((~valid).sum())
                utc = stamps[valid].dt.tz_localize(SOURCE_TIMEZONE).dt.tz_convert("UTC")
                prices = (
                    sampled.loc[valid, ["bid", "ask"]].mul(PRICE_DIVISOR).round().astype("int64")
                )
                for stamp, (bid, ask) in zip(
                    utc, prices.itertuples(index=False, name=None), strict=True
                ):
                    hour = stamp.floor("h")
                    if hour in ticks:
                        ticks[hour].append((stamp, bid, ask))
    for quotes in ticks.values():
        quotes.sort(key=lambda quote: quote[0])
    return ticks, invalid


def reference_check(midpoints: dict, path: Path) -> list[str]:
    reference = pd.read_csv(path, index_col="observation_date", parse_dates=True)
    lines = [
        "",
        "## Federal Reserve H.10 cross-check",
        "",
        "Compare 5 p.m. HistData midpoints with Federal Reserve noon reference rates. "
        "Differences include intraday exchange-rate changes.",
        "",
        "| Pair | Shared dates | Median absolute difference (bp) | 95th percentile (bp) |",
        "| --- | ---: | ---: | ---: |",
    ]
    for pair, prices in midpoints.items():
        source = reference[REFERENCE_SERIES[pair]]
        prices.index = pd.to_datetime(prices.index)
        difference = (prices.div(source).sub(1).abs().mul(10_000)).dropna()
        lines.append(
            f"| {pair} | {len(difference)} | {difference.median():.1f} | "
            f"{difference.quantile(0.95):.1f} |"
        )
    return lines


def run(
    config: dict, raw: Path, output: Path, report_path: Path, reference: Path | None = None
) -> tuple[Path, bool]:
    config = {**config, "start": str(config["start"]), "end": str(config["end"])}
    sessions = session_times(config)
    if not sessions:
        raise ValueError("The configured date range contains no weekday sessions.")
    width = timedelta(minutes=config["window_minutes"])
    minutes, hours = quote_windows(sessions, width)
    months = sorted({f"{stamp[:4]}-{stamp[4:6]}" for stamp in minutes})
    paths = {pair: [raw / f"{pair}_{month}.zip" for month in months] for pair in config["pairs"]}
    missing = [path.name for group in paths.values() for path in group if not path.is_file()]
    if missing:
        raise ValueError(f"Missing monthly HistData archives in {raw}: {', '.join(missing)}.")

    files = {}
    for group in paths.values():
        for path in group:
            with path.open("rb") as archive:
                files[path.name] = file_digest(archive, "sha256").hexdigest()
    manifest = {"source": "HistData Generic ASCII Tick Data", "config": config, "sha256": files}
    version = snapshot_version(manifest)
    lines = [
        "# HistData FX pilot coverage check",
        "",
        f"Dataset: `{version}`.",
        f"Signal dates: {config['start']} through {config['end']} (New York weekdays).",
        "HistData timestamps use fixed UTC-05:00. London and New York quote "
        "windows follow local clocks and are evaluated in UTC.",
        "The report covers prices and spreads. Overnight financing is tracked separately.",
    ]
    coverage = {}
    midpoints = {}
    output.mkdir(parents=True, exist_ok=True)
    destination = output / version
    usable = True
    # A sibling directory inherits the output permissions, which Windows
    # retains when the staged dataset is renamed into place.
    stage = output / f".staging-{uuid4().hex}"
    stage.mkdir()
    try:
        for pair, archives in paths.items():
            print(f"Checking {len(archives)} HistData archives for {pair}.", flush=True)
            ticks, invalid = load_archives(archives, minutes, hours)
            metadata = {**config["pairs"][pair], "price_divisor": PRICE_DIVISOR}
            daily = daily_quotes(sessions, ticks, width, metadata)
            daily.to_parquet(stage / f"{pair}.parquet", index=False)
            usable &= bool(daily["eligible_fill"].any())
            coverage[pair] = daily.set_index("session_date")["eligible_fill"]
            if reference is not None:
                midpoints[pair] = daily.set_index("session_date")["signal_midpoint"]
            lines += [
                "",
                f"## {pair}",
                "",
                f"Invalid or crossed quotes in sampled minutes: {invalid}.",
                "",
                *summarize(daily),
            ]
        (stage / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
        if not destination.exists():
            try:
                stage.rename(destination)
            except OSError:
                if not destination.is_dir():
                    raise
    finally:
        if stage.is_dir():
            for pair in paths:
                (stage / f"{pair}.parquet").unlink(missing_ok=True)
            (stage / "manifest.json").unlink(missing_ok=True)
            stage.rmdir()
    by_pair = pd.DataFrame(coverage)
    by_pair["Both pairs"] = by_pair.all(axis=1)
    years = [day.year for day in by_pair.index]
    lines += [
        "",
        "## Eligible sessions by year",
        "",
        f"| Year | Weekdays | {' | '.join(by_pair.columns)} |",
        f"| --- | ---: | {' | '.join(['---:'] * len(by_pair.columns))} |",
    ]
    for year, group in by_pair.groupby(years):
        counts = " | ".join(f"{count} ({count / len(group):.1%})" for count in group.sum())
        lines.append(f"| {year} | {len(group)} | {counts} |")
    if reference is not None:
        lines += reference_check(midpoints, reference)
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return destination, usable


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=Path("config/dukascopy_fx_pilot.yaml"))
    parser.add_argument("--raw", type=Path, default=Path("data/raw/histdata_fx"))
    parser.add_argument("--output", type=Path, default=Path("data/processed/histdata_fx"))
    parser.add_argument("--report", type=Path, default=Path("reports/histdata_fx_coverage.md"))
    parser.add_argument("--reference", type=Path, help="Optional FRED H.10 CSV for the price check")
    args = parser.parse_args()
    config = yaml.safe_load(args.config.read_text(encoding="utf-8"))
    try:
        destination, usable = run(config, args.raw, args.output, args.report, args.reference)
    except (ValueError, KeyError, BadZipFile) as error:
        raise SystemExit(str(error)) from error
    print(f"Parquet and archive checksums: {destination}\nCoverage report: {args.report}")
    if not usable:
        raise SystemExit("At least one pair has no sessions with both required quotes.")


if __name__ == "__main__":
    main()
