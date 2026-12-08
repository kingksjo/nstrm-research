"""Build and audit overnight financing estimates for supported USD pairs."""

import argparse
import csv
import json
from copy import copy
from datetime import date, timedelta
from hashlib import file_digest
from pathlib import Path
from xml.etree import ElementTree

import pandas as pd
import yaml
from dateutil.relativedelta import MO
from pandas.tseries.holiday import (
    AbstractHolidayCalendar,
    EasterMonday,
    GoodFriday,
    Holiday,
    USFederalHolidayCalendar,
    nearest_workday,
    next_monday,
    next_monday_or_tuesday,
    sunday_to_monday,
)
from pandas.tseries.offsets import DateOffset, Easter
from pandas.tseries.offsets import Day as DayOffset

PAIRS = {"EURUSD": ("XM", "US"), "USDJPY": ("US", "JP")}
ALL_RATES = {
    **PAIRS,
    "GBPUSD": ("GB", "US"),
    "AUDUSD": ("AU", "US"),
    "USDCAD": ("US", "CA"),
    "USDCHF": ("US", "CH"),
}
DAY = timedelta(days=1)


def settlement_holidays(start: date, end: date, japan_path: Path) -> dict:
    # Fedwire observes Sunday holidays on Monday and keeps the prior Friday
    # open for a Saturday holiday.
    fedwire = [copy(rule) for rule in USFederalHolidayCalendar.rules]
    for rule in fedwire:
        if rule.observance is nearest_workday:
            rule.observance = sunday_to_monday
    target = [
        Holiday("New Year's Day", month=1, day=1),
        GoodFriday,
        EasterMonday,
        Holiday("Labour Day", month=5, day=1),
        Holiday("Christmas Day", month=12, day=25),
        Holiday("December 26", month=12, day=26),
    ]
    holidays = {
        area: set(AbstractHolidayCalendar(rules=rules).holidays(start, end).date)
        for area, rules in (("US", fedwire), ("XM", target))
    }
    new_year = Holiday("New Year", month=1, day=1, observance=next_monday)
    christmas = Holiday("Christmas Day", month=12, day=25, observance=next_monday)
    boxing_day = Holiday("Boxing Day", month=12, day=26, observance=next_monday_or_tuesday)
    calendars = {
        "GB": [
            new_year,
            GoodFriday,
            EasterMonday,
            christmas,
            boxing_day,
            Holiday("Early May", month=5, day=1, offset=DateOffset(weekday=MO(1))),
            Holiday("Spring bank holiday", month=5, day=31, offset=DateOffset(weekday=MO(-1))),
            Holiday("Summer bank holiday", month=8, day=31, offset=DateOffset(weekday=MO(-1))),
        ],
        "AU": [
            new_year,
            GoodFriday,
            EasterMonday,
            christmas,
            boxing_day,
            Holiday("Australia Day", month=1, day=26, observance=next_monday),
            Holiday("Anzac Day", month=4, day=25),
            Holiday("King's Birthday", month=6, day=1, offset=DateOffset(weekday=MO(2))),
            Holiday("Sydney August bank holiday", month=8, day=1, offset=DateOffset(weekday=MO(1))),
            Holiday("NSW Labour Day", month=10, day=1, offset=DateOffset(weekday=MO(1))),
        ],
        "CA": [
            new_year,
            GoodFriday,
            christmas,
            boxing_day,
            Holiday("Victoria Day", month=5, day=24, offset=DateOffset(weekday=MO(-1))),
            Holiday("Canada Day", month=7, day=1, observance=next_monday),
            Holiday("CAD FX Civic Holiday", month=8, day=1, offset=DateOffset(weekday=MO(1))),
            Holiday("Labour Day", month=9, day=1, offset=DateOffset(weekday=MO(1))),
            Holiday("Truth and Reconciliation", month=9, day=30, observance=next_monday),
            Holiday("Thanksgiving", month=10, day=1, offset=DateOffset(weekday=MO(2))),
            Holiday("Remembrance Day", month=11, day=11, observance=next_monday),
        ],
        "CH": [
            Holiday("New Year", month=1, day=1),
            Holiday("Berchtoldstag", month=1, day=2),
            GoodFriday,
            EasterMonday,
            Holiday("Labour Day", month=5, day=1),
            Holiday("Ascension", month=1, day=1, offset=[Easter(), DayOffset(39)]),
            Holiday("Whit Monday", month=1, day=1, offset=[Easter(), DayOffset(50)]),
            Holiday("Swiss National Day", month=8, day=1),
            Holiday("Christmas Day", month=12, day=25),
            Holiday("December 26", month=12, day=26),
        ],
    }
    for area, rules in calendars.items():
        holidays[area] = set(AbstractHolidayCalendar(rules=rules).holidays(start, end).date)
    holidays["GB"].add(date(2023, 5, 8))
    with japan_path.open(encoding="cp932", newline="") as source:
        rows = csv.reader(source)
        next(rows)
        public_holidays = {
            date(*(int(part) for part in row[0].split("/"))) for row in rows if row and row[0]
        }
    if not public_holidays or max(public_holidays).year < end.year:
        raise ValueError(f"Japan public holidays do not cover {end.year}: {japan_path}")
    holidays["JP"] = public_holidays | {
        date(year, month, day)
        for year in range(start.year, end.year + 1)
        for month, day in ((1, 1), (1, 2), (1, 3), (12, 31))
    }
    return holidays


def spot_date(trade: date, foreign_holidays: set, usd_holidays: set, remaining: int = 2) -> date:
    while remaining:
        trade += DAY
        if trade.weekday() < 5 and trade not in foreign_holidays:
            remaining -= 1
    # An intervening USD holiday counts, but the settlement day must be open
    # for both currencies. See the EBS spot value-date rules.
    while trade.weekday() >= 5 or trade in usd_holidays or trade in foreign_holidays:
        trade += DAY
    return trade


def charge_days(day: date, pair: str, holidays: dict) -> int:
    if day.weekday() >= 5:
        return 0
    base, quote = ALL_RATES[pair]
    foreign = quote if base == "US" else base
    lag = 1 if pair == "USDCAD" else 2
    next_session = day + (3 * DAY if day.weekday() == 4 else DAY)
    spot = spot_date(day, holidays[foreign], holidays["US"], lag)
    next_spot = spot_date(next_session, holidays[foreign], holidays["US"], lag)
    return (next_spot - spot).days


def bis_rates(
    bis_path: Path, sessions: pd.DatetimeIndex, required=("US", "XM", "JP")
) -> pd.DataFrame:
    root = ElementTree.parse(bis_path).getroot()
    series = {}
    for group in root.iter("Series"):
        area = group.attrib["REF_AREA"]
        obs = {
            pd.Timestamp(row.attrib["TIME_PERIOD"]): float(row.attrib["OBS_VALUE"]) / 100
            for row in group.iter("Obs")
            if row.attrib["OBS_STATUS"] == "A"
        }
        if obs:
            series[area] = pd.Series(obs).sort_index()
    dates = pd.DataFrame(series).sort_index()
    if not set(required).issubset(dates.columns):
        raise ValueError(
            f"BIS snapshot is missing required daily rates: {set(required) - set(dates)}"
        )
    dates = dates[list(required)]
    # Delay a rate by one date and use the latest earlier observation. This
    # gives us a conservative timestamp assumption for the daily proxy.
    available = dates.set_axis(dates.index + pd.Timedelta(days=1))
    daily = available.reindex(available.index.union(sessions)).sort_index().ffill().loc[sessions]
    return daily


def audit(oanda_path: Path, holidays: dict, estimates: dict) -> list[str]:
    broker = json.loads(oanda_path.read_text(encoding="utf-8"))["days"]
    rows = []
    rate_errors = []
    pair_errors = {pair: [] for pair in estimates}
    for stamp, entry in broker.items():
        day = date.fromisoformat(stamp)
        for quote in entry.get("quotes", []):
            pair = quote["instrument"].replace("/", "")
            if pair not in estimates:
                continue
            expected = charge_days(day, pair, holidays)
            rows.append((stamp, pair, quote["days"], expected))
            if pd.Timestamp(day) in estimates[pair].index and quote["days"]:
                row = estimates[pair].loc[pd.Timestamp(day)]
                for side in ("long", "short"):
                    error = abs(float(quote[f"{side}Rate"]) - row[f"{side}_annual_rate"])
                    rate_errors.append(error * 100)
                    pair_errors[pair].append(error * 100)
    discrepancies = [row for row in rows if row[2] != row[3]]
    lines = [
        "## OANDA US comparison",
        "",
        f"Settlement-calendar charge days matched {len(rows) - len(discrepancies)} of "
        f"{len(rows)} broker observations. Dates span {min(broker)} to {max(broker)} "
        "and cover ordinary weekends, Christmas/New Year, Easter, Japan's September "
        "holidays and US Thanksgiving.",
    ]
    if rate_errors:
        lines.append(
            f"On {len(rate_errors)} overlapping nonzero-charge side observations, "
            f"the annual rate proxy had a median absolute error of "
            f"{pd.Series(rate_errors).median():.2f} percentage points and a maximum of "
            f"{max(rate_errors):.2f} percentage points."
        )
    if len(estimates) > 2:
        lines.extend(
            [
                "",
                "| Pair | Charge-day matches | Median rate error (pp) | Max error (pp) |",
                "| --- | ---: | ---: | ---: |",
            ]
        )
        for pair in estimates:
            matches = [actual == model for _, observed, actual, model in rows if observed == pair]
            errors = pd.Series(pair_errors[pair], dtype=float)
            rate = f"{errors.median():.2f} | {errors.max():.2f}" if len(errors) else "— | —"
            lines.append(f"| {pair} | {sum(matches)}/{len(matches)} | {rate} |")
    if discrepancies:
        lines += [
            "",
            "| New York date | Pair | OANDA days | Estimated days |",
            "| --- | --- | ---: | ---: |",
        ]
        lines += [
            f"| {day} | {pair} | {actual} | {model} |" for day, pair, actual, model in discrepancies
        ]
    return lines


def broker_sample(raw: Path, output: Path, pairs) -> None:
    """Extract supported instruments from saved public broker responses."""
    days = {}
    for path in sorted(raw.glob("20??-??-??.json")):
        with path.open("rb") as handle:
            digest = file_digest(handle, "sha256").hexdigest()
        rows = json.loads(path.read_text(encoding="utf-8"))["financingRates"]
        quotes = [row for row in rows if row["instrument"].replace("/", "") in pairs]
        if len(quotes) != len(pairs):
            raise ValueError(f"Broker response is incomplete: {path}")
        days[path.stem] = {"quotes": quotes, "source_sha256": digest}
    if not days:
        raise ValueError(f"No saved broker responses under {raw}")
    output.write_text(json.dumps({"days": days}, indent=2), encoding="utf-8")


def run(config: dict, bis: Path, japan: Path, oanda: Path, output: Path, report: Path) -> None:
    sessions = pd.bdate_range(config["start"], config["end"])
    if sessions.empty:
        raise ValueError("The configured date range contains no weekday sessions.")
    start, end = sessions[0].date(), sessions[-1].date()
    broker_dates = json.loads(oanda.read_text(encoding="utf-8"))["days"]
    holiday_end = max(end, date.fromisoformat(max(broker_dates))) + timedelta(days=14)
    holidays = settlement_holidays(start, holiday_end, japan)
    pairs = {pair: ALL_RATES[pair] for pair in config.get("pairs", PAIRS)}
    areas = sorted({area for currencies in pairs.values() for area in currencies})
    rate_sessions = sessions
    if len(pairs) > len(PAIRS):
        broker_sessions = pd.DatetimeIndex(pd.to_datetime(list(broker_dates)))
        rate_sessions = sessions.union(broker_sessions[broker_sessions.day_of_week < 5])
    rates = bis_rates(bis, rate_sessions, areas)
    if rates.isna().any().any():
        raise ValueError("BIS history must include an observation for each currency before start.")
    estimates = {}
    markup = config.get("annual_financing_markup", 0.01)
    for pair, (base, quote) in pairs.items():
        difference = rates[base] - rates[quote]
        days = [charge_days(day, pair, holidays) for day in rate_sessions.date]
        data = pd.DataFrame(
            {
                "charge_days": days,
                "base_annual_rate": rates[base],
                "quote_annual_rate": rates[quote],
                "long_annual_rate": difference - markup,
                "short_annual_rate": -difference - markup,
            },
            index=rate_sessions.rename("session_date"),
        )
        estimates[pair] = data
    output.mkdir(parents=True, exist_ok=True)
    fingerprints = {}
    for path in (bis, japan, oanda):
        with path.open("rb") as source:
            fingerprints[path.name] = file_digest(source, "sha256").hexdigest()
    manifest = {
        "source_sha256": fingerprints,
        "annual_markup": markup,
        "rate_availability_lag_days": 1,
        "start": str(start),
        "end": str(end),
    }
    (output / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    lines = [
        "# Overnight FX financing validation",
        "",
        f"Estimates cover {start} through {end} using a {markup:.2%} annual markup.",
        "Apply only to positions held through 5 p.m. New York, including missing quote days "
        "when a position is still open. Multiply the position notional by the signed annual "
        "rate and by charge days / 365.",
        "The estimates use the latest BIS rate observed on an earlier date. "
        "OANDA annual rates are historical references on the overlap.",
        "",
    ]
    for pair, data in estimates.items():
        data = data.loc[sessions]
        data.reset_index().to_parquet(output / f"{pair}.parquet", index=False)
        values = data["charge_days"].value_counts().sort_index()
        breakdown = ", ".join(f"{count} with {days}" for days, count in values.items())
        lines.append(f"- {pair} sessions by charge days: {breakdown}.")
    lines += ["", *audit(oanda, holidays, estimates)]
    report.parent.mkdir(parents=True, exist_ok=True)
    report.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"Financing inputs: {output}\nValidation: {report}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=Path("config/histdata_fx_history.yaml"))
    parser.add_argument(
        "--bis", type=Path, default=Path("data/raw/bis_fx/2023-2025-policy-rates.xml")
    )
    parser.add_argument(
        "--japan", type=Path, default=Path("data/raw/bis_fx/japan-public-holidays.csv")
    )
    parser.add_argument(
        "--oanda", type=Path, default=Path("data/raw/oanda_fx/charge_day_validation.json")
    )
    parser.add_argument(
        "--broker-directory", type=Path, help="Extract the specified pairs into the --oanda file"
    )
    parser.add_argument(
        "--output", type=Path, default=Path("data/processed/fx_financing/2023-2025")
    )
    parser.add_argument("--report", type=Path, default=Path("reports/fx_financing_validation.md"))
    args = parser.parse_args()
    config = yaml.safe_load(args.config.read_text(encoding="utf-8"))
    if args.broker_directory:
        broker_sample(args.broker_directory, args.oanda, config.get("pairs", PAIRS))
    run(config, args.bis, args.japan, args.oanda, args.output, args.report)


if __name__ == "__main__":
    main()
