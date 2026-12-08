"""Load audited FX quotes and financing for the development backtest."""

from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

from src.data.dukascopy_fx import session_times

PAIRS = ("EURUSD", "USDJPY")
ALL_PAIRS = (*PAIRS, "GBPUSD", "AUDUSD", "USDCAD", "USDCHF")
DEVELOPMENT_START = pd.Timestamp("2023-08-01")
HOLDOUT_START = pd.Timestamp("2025-01-01")
SIGNAL_TIMEZONE = "America/New_York"
TIMING = {
    "signal_timezone": SIGNAL_TIMEZONE,
    "signal_time": "17:00",
    "execution_timezone": "Europe/London",
    "execution_time": "08:00",
    "comparison_time": "17:30",
}
SIGNAL_COLUMNS = ("signal_target_utc", "signal_quote_utc", "signal_bid", "signal_ask")
LONDON_COLUMNS = ("london_quote_utc", "london_bid", "london_ask")
FUNDING_COLUMNS = ("charge_days", "base_annual_rate", "quote_annual_rate")
QUOTE_COLUMNS = (*SIGNAL_COLUMNS, "london_target_utc", *LONDON_COLUMNS)


def _parquet_slice(path, columns, start, end, *conditions):
    """Match date32 (quotes) and timestamp (financing) Parquet filter types."""
    date_type = pq.read_schema(path).field("session_date").type
    bounds = (start, end)
    if pa.types.is_date(date_type):
        bounds = (start.date(), end.date())
    frame = pq.read_table(
        path,
        columns=["session_date", *columns],
        filters=[("session_date", ">=", bounds[0]), ("session_date", "<=", bounds[1]), *conditions],
    ).to_pandas()
    frame["session_date"] = pd.to_datetime(frame["session_date"])
    return frame.set_index("session_date").sort_index()


def load_fx_development(
    quotes_path: Path, financing_path: Path, start: str, end: str, *, pairs=PAIRS
) -> dict[str, pd.DataFrame]:
    """Return only development sessions and quotes available inside the requested window."""
    start, end = pd.Timestamp(start), pd.Timestamp(end)
    if not DEVELOPMENT_START <= start <= end < HOLDOUT_START:
        raise ValueError("FX development dates must be within 2023-08-01 through 2024-12-31.")
    end_utc = (end + pd.Timedelta(days=1)).tz_localize(SIGNAL_TIMEZONE).tz_convert("UTC")
    dates = pd.bdate_range(start, end, name="session_date")
    if not pairs or len(pairs) != len(set(pairs)) or set(pairs) - set(ALL_PAIRS):
        raise ValueError("Choose distinct supported FX pairs.")
    frames = {}
    for pair in pairs:
        quote_file = quotes_path / f"{pair}.parquet"
        quotes = _parquet_slice(quote_file, (*SIGNAL_COLUMNS, "london_target_utc"), start, end)
        fills = _parquet_slice(
            quote_file, LONDON_COLUMNS, start, end, ("london_quote_utc", "<", end_utc)
        )
        funding = _parquet_slice(financing_path / f"{pair}.parquet", FUNDING_COLUMNS, start, end)
        if not quotes.index.equals(dates) or not funding.index.equals(dates):
            raise ValueError(f"{pair} quote and financing inputs must cover each weekday.")
        quotes["london_target_utc"] = quotes["london_target_utc"].where(
            quotes["london_target_utc"] < end_utc
        )
        frames[pair] = quotes.join(fills, validate="one_to_one").join(funding)
    validate_fx_sessions(frames)
    return frames


def validate_fx_sessions(frames: dict[str, pd.DataFrame]) -> None:
    """Check event ordering, supported currency pairs, quote integrity and financing."""
    if not frames or set(frames) - set(ALL_PAIRS):
        raise ValueError("FX backtest inputs must contain supported USD crosses.")
    dates = next(iter(frames.values())).index
    if not isinstance(dates, pd.DatetimeIndex) or dates.empty or dates.tz is not None:
        raise ValueError("FX session dates must be a nonempty, timezone-naive DatetimeIndex.")
    if not dates.equals(pd.bdate_range(dates[0].normalize(), dates[-1].normalize())):
        raise ValueError("FX inputs need one row for each weekday in chronological order.")
    targets = session_times({**TIMING, "start": str(dates[0].date()), "end": str(dates[-1].date())})
    expected_signal = pd.DatetimeIndex([target["signal"] for target in targets.values()])
    expected_fill = pd.DatetimeIndex([target["london"] for target in targets.values()])
    window = pd.Timedelta(minutes=5)

    for pair, frame in frames.items():
        if not frame.index.equals(dates):
            raise ValueError(f"{pair} dates do not match the FX session calendar.")
        for name, expected in (("signal", expected_signal), ("london", expected_fill)):
            scheduled = frame[f"{name}_target_utc"]
            quote = frame[f"{name}_quote_utc"]
            bid, ask = frame[f"{name}_bid"], frame[f"{name}_ask"]
            if not isinstance(scheduled.dtype, pd.DatetimeTZDtype) or not isinstance(
                quote.dtype, pd.DatetimeTZDtype
            ):
                raise ValueError(f"{pair} {name} timestamps must be timezone-aware.")
            scheduled = scheduled.dt.tz_convert("UTC")
            quote = quote.dt.tz_convert("UTC")
            if ((scheduled != expected) & scheduled.notna()).any():
                raise ValueError(f"{pair} {name} targets do not follow the session calendar.")
            if name == "signal" and scheduled.isna().any():
                raise ValueError(f"{pair} signal cutoff is missing.")
            earliest = scheduled - window if name == "signal" else scheduled
            latest = scheduled if name == "signal" else scheduled + window
            valid = quote.between(earliest, latest) & np.isfinite(bid) & np.isfinite(ask)
            valid &= (bid > 0) & (ask >= bid)
            absent = quote.isna() & bid.isna() & ask.isna()
            if not (valid | absent).all():
                raise ValueError(f"{pair} has an invalid {name} quote or quote timestamp.")
        charge_days = frame["charge_days"]
        if (
            not np.isfinite(frame[list(FUNDING_COLUMNS)]).all().all()
            or (charge_days < 0).any()
            or (charge_days % 1 != 0).any()
        ):
            raise ValueError(f"{pair} has invalid financing inputs.")
