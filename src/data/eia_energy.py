"""Build the Stage 1 energy pilot from public EIA daily futures history."""

import argparse
import re
from bisect import bisect_left
from datetime import date, timedelta
from html.parser import HTMLParser
from pathlib import Path

import pandas as pd
import yaml

from src.config import hash_config
from src.data.eia_snapshot import RANKS, download_snapshot, verify_snapshot

WEEK_LABEL = re.compile(r"(\d{4}) ([A-Z][a-z]{2})-\s*(\d{1,2}) to [A-Z][a-z]{2}-\s*\d{1,2}")
MONTHS = "Jan Feb Mar Apr May Jun Jul Aug Sep Oct Nov Dec".split()


class HistoryTable(HTMLParser):
    """Read EIA's weekly rows, which contain one cell per weekday."""

    def __init__(self, start: date, end: date):
        super().__init__()
        self.start = start
        self.end = end
        self.prices: dict[date, float] = {}
        self.row: list[str] = []
        self.cell: list[str] | None = None

    def handle_starttag(self, tag, attrs):
        if tag == "tr":
            self.row = []
        elif tag == "td":
            self.cell = []

    def handle_data(self, data):
        if self.cell is not None:
            self.cell.append(data)

    def handle_endtag(self, tag):
        if tag == "td" and self.cell is not None:
            self.row.append(" ".join("".join(self.cell).split()))
            self.cell = None
        elif tag == "tr" and self.row:
            self._read_week()

    def _read_week(self):
        label = WEEK_LABEL.fullmatch(self.row[0])
        if label is None:
            return
        year, month, day = label.groups()
        monday = date(int(year), MONTHS.index(month) + 1, int(day))
        if len(self.row) != 6 or monday.weekday() != 0:
            raise ValueError(f"Unexpected EIA week layout on {monday}")
        for offset, cell in enumerate(self.row[1:]):
            session = monday + timedelta(days=offset)
            if not self.start <= session <= self.end or cell in {"", "NA", "--", "-", "W"}:
                continue
            if session in self.prices:
                raise ValueError(f"Duplicate EIA observation for {session}")
            self.prices[session] = float(cell.replace(",", ""))


def load_prices(snapshot: Path, symbol: str, start: date, end: date) -> pd.DataFrame:
    ranks = {}
    for rank in RANKS:
        parser = HistoryTable(start, end)
        parser.feed((snapshot / f"{symbol}_{rank}.html").read_text(encoding="latin-1"))
        parser.close()
        if not parser.prices:
            raise ValueError(f"No EIA observations for {symbol} rank {rank}")
        ranks[rank] = pd.Series(parser.prices)
    return pd.DataFrame(ranks).sort_index()


def add_months(month: date, count: int) -> date:
    year, offset = divmod(month.year * 12 + month.month - 1 + count, 12)
    return date(year, offset + 1, 1)


def expiry_index(rule: str, month: date, sessions: list[date]) -> int:
    """Infer the expiry of next month's contract using observed settlement sessions."""
    if rule == "wti":
        anchor = month.replace(day=25)
        index = bisect_left(sessions, anchor)
        if index == len(sessions) or sessions[index] != anchor:
            index -= 1
        return index - 3
    sessions_before_delivery = {
        "third_session_before_delivery": 3,
        "last_session_before_delivery": 1,
    }
    return bisect_left(sessions, add_months(month, 1)) - sessions_before_delivery[rule]


def build_daily(quotes: pd.DataFrame, market: dict, roll_lead: int) -> pd.DataFrame:
    """Select at the close and mark the prior selection with matching contract prices."""
    sessions = list(quotes.index)
    expiry_by_month = {}
    rows = []
    prior_quotes = {}
    prior_selection = None
    price_floor = market["percentage_price_floor"]
    for session, quotes_row in quotes.iterrows():
        trade_month = session.replace(day=1)
        if trade_month not in expiry_by_month:
            expiry = expiry_index(market["expiry_rule"], trade_month, sessions)
            if expiry < roll_lead or sessions[expiry].month != trade_month.month:
                raise ValueError(f"Cannot infer expiry for {trade_month:%Y-%m}")
            expiry_by_month[trade_month] = expiry
        expiry = expiry_by_month[trade_month]
        front = add_months(trade_month, 1 + (session > sessions[expiry]))
        selection = add_months(trade_month, 1 + (session >= sessions[expiry - roll_lead]))
        following = add_months(selection, 1)
        delivery_prices = {
            add_months(front, rank - 1): quotes_row[rank] for rank in RANKS
        }
        previous = prior_quotes.get(prior_selection)
        current = delivery_prices.get(prior_selection)
        change = current - previous if pd.notna(previous) and pd.notna(current) else None
        percentage = None
        if change is not None and min(previous, current) > price_floor:
            percentage = change / previous
        rows.append({
            "date": session,
            "eia_front_month": front,
            "eia_front_price": quotes_row[1],
            "eia_second_price": quotes_row[2],
            "eia_third_price": quotes_row[3],
            "eia_fourth_price": quotes_row[4],
            "front_expiry": sessions[expiry] if front == add_months(trade_month, 1) else None,
            "selected_month": selection,
            "selected_price": delivery_prices[selection],
            "next_month": following,
            "next_price": delivery_prices[following],
            "held_month": prior_selection,
            "held_prior_price": previous,
            "held_price": current,
            "price_change": change,
            "return": percentage,
            "roll_at_close": prior_selection is not None and prior_selection != selection,
        })
        prior_quotes = delivery_prices
        prior_selection = selection
    return pd.DataFrame(rows).set_index("date")


def _dates(index) -> str:
    return ", ".join(value.isoformat() for value in index) or "None"


def add_market_checks(report: list[str], symbol: str, daily: pd.DataFrame, config: dict) -> bool:
    rolls = daily[daily["roll_at_close"]]
    missing = daily[["selected_price", "next_price"]].isna().any(axis=1)
    missing_changes = daily["price_change"].iloc[1:].isna()
    no_change = daily["price_change"].eq(0)
    stale = no_change.rolling(config["stale_sessions"]).sum().eq(config["stale_sessions"])
    returns = daily["return"].dropna()
    deviation = (returns - returns.mean()).abs()
    outliers = returns[deviation > config["outlier_standard_deviations"] * returns.std()]
    withheld = daily["return"].isna() & daily["price_change"].notna()
    counts = pd.Series(rolls.index).map(lambda day: day.replace(day=1)).value_counts()
    months = {day.replace(day=1) for day in daily.index}
    irregular_rolls = sorted(month for month in months if counts.get(month, 0) != 1)
    report.extend([
        f"## {symbol}",
        "",
        f"- {len(daily):,} sessions, {len(rolls)} rolls, {len(returns):,} daily returns.",
        f"- Sessions missing selected or next prices: {missing.sum()}.",
        f"- Missing same-contract changes after the first session: {missing_changes.sum()}.",
        f"- Months with an unexpected roll count: {_dates(irregular_rolls)}.",
        f"- Sessions with at least {config['stale_sessions']} consecutive zero changes: "
        f"{_dates(daily.index[stale])}.",
        "- Percentage returns withheld at nonpositive or near-zero prices: "
        f"{_dates(daily.index[withheld])}.",
        f"- Return outliers beyond {config['outlier_standard_deviations']} standard deviations: "
        + (", ".join(f"{day} ({value:.1%})" for day, value in outliers.items()) or "None") + ".",
        "",
        "<details><summary>Dates with missing prices or changes</summary>",
        "",
        f"- Missing selected or next price: {_dates(daily.index[missing])}.",
        f"- Missing same-contract change: {_dates(missing_changes[missing_changes].index)}.",
        "",
        "</details>",
        "",
        "| Roll date | Held | Prior price | Held at close | Selected at close | Next eligible |",
        "|---|---|---:|---:|---|---|",
    ])
    samples = rolls.loc[[day for day in rolls.index if day.year in (2000, 2020)
                         and day.month in (1, 4)]]
    for day, row in samples.iterrows():
        report.append(
            f"| {day} | {row.held_month:%Y-%m} | {row.held_prior_price:.4f} | "
            f"{row.held_price:.4f} | {row.selected_month:%Y-%m} | {row.next_month:%Y-%m} |"
        )
    report.append("")
    return not (missing.any() or missing_changes.any() or irregular_rolls or stale.any())


def check_reference_prices(report: list[str], outputs: dict, checks: list[dict]) -> bool:
    report.extend(["## Published price checks", ""])
    passed = True
    for check in checks:
        day = date.fromisoformat(check["date"])
        daily = outputs[check["market"]]
        row = daily.loc[day]
        match = (
            row.eia_front_month.strftime("%Y-%m") == check["delivery_month"]
            and abs(row.eia_front_price - check["price"]) <= check.get("tolerance", 1e-8)
        )
        passed &= match
        report.append(
            f"- **{'Pass' if match else 'Fail'}** — {check['market']} {day}, EIA nearest "
            f"{row.eia_front_month:%Y-%m} at {row.eia_front_price:.4f}. "
            f"Reference {check['delivery_month']} at {check['price']:.4f}. "
            f"[Source]({check['source']})"
        )
    return passed


def run(snapshot: Path, config: dict, processed: Path, report_path: Path) -> bool:
    markets = config["markets"]
    version = verify_snapshot(snapshot, markets)
    config_version = hash_config(config)
    start, end, locked = (
        date.fromisoformat(config["dates"][name]) for name in ("start", "end", "locked_test_start")
    )
    if start != date(start.year, 1, 1) or end != date(end.year, 12, 31) or not start < end < locked:
        raise ValueError("Use complete development calendar years before locked_test_start")
    lead = config["roll_sessions_before_expiry"]
    if not isinstance(lead, int) or lead < 1:
        raise ValueError("Roll lead must be at least one settlement session")
    ranks = {symbol: load_prices(snapshot, symbol, start, end) for symbol in markets}
    sessions = sorted(set().union(*(set(frame.index) for frame in ranks.values())))
    if (sessions[0] - start).days > 4 or (end - sessions[-1]).days > 4:
        raise ValueError("EIA snapshot does not cover the requested development period")
    absent = [day.date() for day in pd.bdate_range(start, end) if day.date() not in sessions]
    report = [
        "# EIA energy pilot data quality",
        "",
        f"Development window {start} to {end}. Snapshot `{version}`. Config `{config_version}`.",
        "",
        f"The pilot rolls at the close {lead} observed settlement session(s) before expiry. "
        "Daily changes mark the contract selected at the previous close. "
        "Returns divide the same-contract change by the prior price "
        "when both prices clear the configured floor.",
        "",
        f"The shared EIA calendar has {len(sessions):,} observed sessions. "
        f"{len(absent)} weekdays have no prices in any of the 12 series. "
        "This calendar uses publication dates as a proxy for the exchange calendar. "
        "Weekdays missing from all feeds are listed below for review against exchange closures.",
        "",
        "<details><summary>Weekdays with no EIA observations</summary>",
        "",
        _dates(absent) + ".",
        "",
        "</details>",
        "",
        "EIA rank data is a pilot input. Delivery labels are inferred from expiry rules. "
        "There is no contract volume, open interest, or trading cost data in these files.",
        "",
    ]
    outputs = {}
    passed = True
    for symbol, market in markets.items():
        daily = build_daily(ranks[symbol].reindex(sessions), market, lead)
        daily["data_version"] = version
        outputs[symbol] = daily
        passed &= add_market_checks(report, symbol, daily, config)
    checks = [
        check for check in config["reference_prices"]
        if start <= date.fromisoformat(check["date"]) <= end
    ]
    passed &= check_reference_prices(report, outputs, checks)
    status = "pass" if passed else "review required"
    report.extend(["", f"**Automated pilot checks: {status}.**", ""])

    report_path.parent.mkdir(parents=True, exist_ok=True)
    processed.mkdir(parents=True, exist_ok=True)
    for symbol, daily in outputs.items():
        daily["config_hash"] = config_version
        daily["pilot_quality"] = status
        daily.to_parquet(processed / f"{symbol}.parquet")
    report_path.write_text("\n".join(report), encoding="utf-8")
    return passed


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=Path("config/eia_energy.yaml"))
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--download", action="store_true", help="Fetch a new EIA snapshot first")
    source.add_argument("--snapshot", type=Path, help="Reuse an existing checksummed snapshot")
    parser.add_argument("--processed", type=Path, default=Path("data/processed/eia_energy"))
    parser.add_argument("--report", type=Path, default=Path("reports/eia_energy.md"))
    args = parser.parse_args()
    config = yaml.safe_load(args.config.read_text(encoding="utf-8"))
    snapshot = args.snapshot
    if args.download:
        snapshot = download_snapshot(config["markets"], Path("data/raw/eia"))
    passed = run(snapshot, config, args.processed, args.report)
    print(f"EIA snapshot: {snapshot}\nPilot datasets: {args.processed}\nReport: {args.report}")
    if not passed:
        parser.exit(1, "Pilot checks require review. Inspect the report.\n")


if __name__ == "__main__":
    main()
