"""Build a daily pilot from hourly Dukascopy bid and ask ticks."""

import argparse
import json
import lzma
from collections import Counter
from datetime import UTC, datetime, time, timedelta
from email.utils import parsedate_to_datetime
from hashlib import sha256
from pathlib import Path
from struct import Struct
from tempfile import NamedTemporaryFile, TemporaryDirectory
from time import sleep
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen
from zoneinfo import ZoneInfo

import pandas as pd
import yaml

BASE_URL = "https://datafeed.dukascopy.com/datafeed/"
TICK = Struct(">IIIff")
HOUR = timedelta(hours=1)
WINDOWS = ("signal", "london", "ny_comparison")


def session_times(config: dict) -> dict:
    ny = ZoneInfo(config["signal_timezone"])
    london = ZoneInfo(config["execution_timezone"])
    signal_time = time.fromisoformat(config["signal_time"])
    execution_time = time.fromisoformat(config["execution_time"])
    comparison_time = time.fromisoformat(config["comparison_time"])
    sessions = {}
    for value in pd.bdate_range(config["start"], config["end"]):
        day = value.date()
        friday = day.weekday() == 4
        next_day = day + timedelta(days=3 if friday else 1)
        sessions[day] = {
            "signal": datetime.combine(day, signal_time, ny).astimezone(UTC),
            "london": datetime.combine(next_day, execution_time, london).astimezone(UTC),
            "ny_comparison": (
                None if friday else datetime.combine(day, comparison_time, ny).astimezone(UTC)
            ),
        }
    return sessions


def window_bounds(target: datetime, width: timedelta, signal: bool) -> tuple:
    return (target - width, target) if signal else (target, target + width)


def window_hours(start: datetime, end: datetime) -> list:
    first = start.replace(minute=0, second=0, microsecond=0)
    last = end.replace(minute=0, second=0, microsecond=0)
    return [first + index * HOUR for index in range((last - first) // HOUR + 1)]


def tick_path(pair: str, hour: datetime) -> str:
    return f"{pair}/{hour.year}/{hour.month - 1:02d}/{hour.day:02d}/{hour.hour:02d}h_ticks.bi5"


def scan_ticks(payload: bytes, hour: datetime, counts: Counter) -> list:
    quotes = []
    previous = None
    latest_ms = -1
    if not payload:
        return quotes
    for tick in TICK.iter_unpack(lzma.decompress(payload)):
        ms, ask, bid, *_ = tick
        if ms < latest_ms:
            counts["out_of_order"] += 1
        latest_ms = ms
        repeated = tick == previous
        previous = tick
        if repeated:
            counts["consecutive_duplicates"] += 1
        elif ms >= 3_600_000 or not (0 < bid <= ask):
            counts["invalid_ticks"] += 1
        else:
            quotes.append((hour + timedelta(milliseconds=ms), bid, ask))
    return sorted(quotes, key=lambda quote: quote[0])


def fetch(path: str) -> bytes | None:
    url = BASE_URL + path
    request = Request(url, headers={"User-Agent": "nstrm-research/0.1"})
    for attempt in range(3):
        try:
            with urlopen(request, timeout=20) as response:
                return response.read()
        except HTTPError as error:
            if error.code == 404:
                return None
            if error.code not in {500, 502, 503, 504} or attempt == 2:
                raise
            retry_after = error.headers.get("Retry-After")
            if retry_after:
                delay = (
                    int(retry_after)
                    if retry_after.isdigit()
                    else (parsedate_to_datetime(retry_after) - datetime.now(UTC)).total_seconds()
                )
                if delay > 30:
                    raise
                sleep(max(2, delay))
                continue
        except (URLError, TimeoutError):
            if attempt == 2:
                raise
        sleep(2 ** (attempt + 1))


def snapshot_version(files: dict) -> str:
    return sha256(json.dumps(files, sort_keys=True).encode()).hexdigest()


def download_snapshot(root: Path, paths: list) -> Path:
    if not paths:
        raise ValueError("The configured pilot has no quote windows")
    payloads = {}
    for path in paths:
        cached = root / "_download_cache" / path
        if cached.is_file():
            payloads[path] = cached.read_bytes()
            continue
        payload = fetch(path)
        if payload is not None:
            cached.parent.mkdir(parents=True, exist_ok=True)
            with NamedTemporaryFile(dir=cached.parent, delete=False) as temporary:
                temporary.write(payload)
            Path(temporary.name).replace(cached)
        payloads[path] = payload
        sleep(0.25)
    files = {
        path: {
            "url": BASE_URL + path,
            "bytes": None if payload is None else len(payload),
            "sha256": None if payload is None else sha256(payload).hexdigest(),
        }
        for path, payload in payloads.items()
    }
    version = snapshot_version(files)
    root.mkdir(parents=True, exist_ok=True)
    destination = root / version
    if not destination.exists():
        with TemporaryDirectory(dir=root) as staging:
            snapshot = Path(staging) / "snapshot"
            snapshot.mkdir()
            for path, payload in payloads.items():
                if payload is not None:
                    source = snapshot / path
                    source.parent.mkdir(parents=True, exist_ok=True)
                    source.write_bytes(payload)
            manifest = {"as_of_utc": datetime.now(UTC).isoformat(), "files": files}
            (snapshot / "manifest.json").write_text(
                json.dumps(manifest, indent=2), encoding="utf-8"
            )
            try:
                snapshot.rename(destination)
            except OSError:
                if not destination.is_dir():
                    raise
    return destination


def load_ticks(snapshot: Path, pair: str, hours: list, files: dict) -> tuple:
    counts = Counter()
    ticks = {}
    for hour in hours:
        path = tick_path(pair, hour)
        entry = files[path]
        if entry["sha256"] is None:
            counts["not_found_hours"] += 1
            ticks[hour] = []
            continue
        payload = (snapshot / path).read_bytes()
        if sha256(payload).hexdigest() != entry["sha256"]:
            raise ValueError(f"Tick file checksum mismatch for {path}")
        if not payload:
            counts["empty_hours"] += 1
        ticks[hour] = scan_ticks(payload, hour, counts)
    return ticks, counts


def daily_quotes(sessions: dict, ticks: dict, width: timedelta, pair: dict) -> pd.DataFrame:
    rows = []
    for day, targets in sessions.items():
        row = {"session_date": day}
        for name, target in targets.items():
            stamp, bid, ask = None, None, None
            if target is not None:
                signal = name == "signal"
                start, end = window_bounds(target, width, signal)
                hours = window_hours(start, end)
                candidates = (
                    quote
                    for hour in (reversed(hours) if signal else hours)
                    for quote in (reversed(ticks[hour]) if signal else ticks[hour])
                    if start <= quote[0] <= end
                )
                stamp, bid, ask = next(candidates, (None, None, None))
            row[f"{name}_target_utc"] = target
            row[f"{name}_quote_utc"] = stamp
            row[f"{name}_bid"] = None if bid is None else bid / pair["price_divisor"]
            row[f"{name}_ask"] = None if ask is None else ask / pair["price_divisor"]
            row[f"{name}_spread_pips"] = (
                None if bid is None else (ask - bid) / pair["price_divisor"] / pair["pip_size"]
            )
        rows.append(row)
    daily = pd.DataFrame(rows)
    for name in WINDOWS:
        for field in ("target", "quote"):
            column = f"{name}_{field}_utc"
            daily[column] = pd.to_datetime(daily[column], utc=True)
    daily["signal_midpoint"] = (daily["signal_bid"] + daily["signal_ask"]) / 2
    daily["eligible_fill"] = daily["signal_quote_utc"].notna() & daily["london_quote_utc"].notna()
    return daily


def summarize(daily: pd.DataFrame) -> list:
    lines = [
        f"Eligible signal and London quote on {daily['eligible_fill'].sum()}/{len(daily)} dates.",
        "",
        "| Window | Present / expected | Missing signal dates |",
        "| --- | ---: | --- |",
    ]
    spreads = [f"{name}_spread_pips" for name in WINDOWS]
    for name in WINDOWS:
        expected = daily[f"{name}_target_utc"].notna()
        present = daily[f"{name}_quote_utc"].notna()
        missing = daily.loc[expected & ~present, "session_date"]
        lines.append(
            f"| {name} | {present.sum()} / {expected.sum()} | "
            f"{', '.join(map(str, missing)) or 'None'} |"
        )
    lines += [
        "",
        "| Matched sample | Sessions | Window | Median pips | 95th percentile pips |",
        "| --- | ---: | --- | ---: | ---: |",
    ]
    for columns, label in ((spreads[:2], "Signal and London"), (spreads, "All three windows")):
        matched = daily[columns].dropna()
        for column in columns:
            lines.append(
                f"| {label} | {len(matched)} | {column.removesuffix('_spread_pips')} | "
                f"{matched[column].median():.2f} | {matched[column].quantile(0.95):.2f} |"
            )
    moves = daily["signal_midpoint"].pct_change(fill_method=None).abs().dropna().nlargest(3)
    if not moves.empty:
        lines += ["", "Largest absolute midpoint moves between adjacent observed sessions:"]
        lines += [
            f"- {daily.at[index, 'session_date']}: {move:.2%}" for index, move in moves.items()
        ]
    return lines


def run(config: dict, snapshot: Path | None) -> bool:
    sessions = session_times(config)
    width = timedelta(minutes=config["window_minutes"])
    hours = sorted(
        {
            hour
            for targets in sessions.values()
            for name, target in targets.items()
            if target is not None
            for hour in window_hours(*window_bounds(target, width, name == "signal"))
        }
    )
    paths = [tick_path(pair, hour) for pair in config["pairs"] for hour in hours]
    if snapshot is None:
        snapshot = download_snapshot(Path("data/raw/dukascopy_fx"), paths)
    files = json.loads((snapshot / "manifest.json").read_text(encoding="utf-8"))["files"]
    if set(files) != set(paths) or snapshot.name != snapshot_version(files):
        raise ValueError("Snapshot does not match the configured windows or its manifest")

    processed = Path("data/processed/dukascopy_fx") / snapshot.name
    processed.mkdir(parents=True, exist_ok=True)
    report = [
        "# Dukascopy FX quote pilot",
        "",
        f"Snapshot: `{snapshot.name}`.",
        "",
        f"Signal dates: {config['start']} through {config['end']} (New York weekdays).",
        "",
        "Overnight financing is tracked separately from quote coverage.",
    ]
    usable = True
    for pair, metadata in config["pairs"].items():
        ticks, counts = load_ticks(snapshot, pair, hours, files)
        daily = daily_quotes(sessions, ticks, width, metadata)
        daily.to_parquet(processed / f"{pair}.parquet", index=False)
        usable &= bool(daily["eligible_fill"].any())
        report += [
            "",
            f"## {pair}",
            "",
            f"Hourly files: {len(hours)} requested, {counts['empty_hours']} empty, "
            f"{counts['not_found_hours']} not found.",
            "",
            f"Tick checks: {counts['invalid_ticks']} invalid, "
            f"{counts['out_of_order']} out of order, "
            f"{counts['consecutive_duplicates']} consecutive duplicates.",
            "",
            *summarize(daily),
        ]
    report_path = Path("reports/dukascopy_fx.md")
    report_path.parent.mkdir(exist_ok=True)
    report_path.write_text("\n".join(report) + "\n", encoding="utf-8")
    print(f"Snapshot: {snapshot}\nParquet: {processed}\nReport: {report_path}")
    return usable


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=Path("config/dukascopy_fx_pilot.yaml"))
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--download", action="store_true")
    source.add_argument("--snapshot", type=Path)
    args = parser.parse_args()
    config = yaml.safe_load(args.config.read_text(encoding="utf-8"))
    try:
        usable = run(config, args.snapshot)
    except HTTPError as error:
        raise SystemExit(f"Quote download stopped at {error.url}. {error}") from error
    if not usable:
        raise SystemExit("No eligible fills for at least one pair. Review the quote report.")


if __name__ == "__main__":
    main()
