from collections import Counter
from datetime import UTC, date, datetime, timedelta
from pathlib import Path
from urllib.error import HTTPError

import pandas as pd
import pytest
import yaml

from src.data import dukascopy_fx
from src.data.dukascopy_fx import TICK, daily_quotes, scan_ticks, session_times, tick_path


def test_signal_and_london_windows_across_clock_change_and_weekend():
    config = yaml.safe_load(Path("config/dukascopy_fx_pilot.yaml").read_text(encoding="utf-8"))
    config.update(start="2024-10-24", end="2024-10-25")
    sessions = session_times(config)
    thursday, friday = sessions.values()
    assert thursday["signal"] == datetime(2024, 10, 24, 21, tzinfo=UTC)
    assert thursday["london"] == datetime(2024, 10, 25, 7, tzinfo=UTC)
    assert friday["london"] == datetime(2024, 10, 28, 8, tzinfo=UTC)
    assert friday["ny_comparison"] is None
    assert tick_path("EURUSD", friday["london"]) == "EURUSD/2024/09/28/08h_ticks.bi5"


def test_tick_decoder_reports_invalid_and_out_of_order_records():
    from lzma import compress

    hour = datetime(2024, 10, 25, 7, tzinfo=UTC)
    record = TICK.pack(200, 108310, 108300, 1.0, 1.0)
    payload = compress(
        record
        + record
        + TICK.pack(100, 108300, 108310, 1.0, 1.0)
        + TICK.pack(0, 108315, 108305, 1.0, 1.0)
    )
    counts = Counter()
    quotes = scan_ticks(payload, hour, counts)
    assert quotes == [(hour, 108305, 108315), (hour + timedelta(milliseconds=200), 108300, 108310)]
    assert counts == {"consecutive_duplicates": 1, "invalid_ticks": 1, "out_of_order": 2}


def test_daily_keeps_final_signal_quote_and_leaves_unavailable_fill_missing():
    day = date(2024, 10, 25)
    signal = datetime(2024, 10, 25, 21, tzinfo=UTC)
    fill = datetime(2024, 10, 28, 8, tzinfo=UTC)
    sessions = {day: {"signal": signal, "london": fill, "ny_comparison": None}}
    ticks = {
        signal - timedelta(hours=1): [(signal - timedelta(minutes=1), 108300, 108310)],
        signal: [
            (signal, 108301, 108311),
            (signal, 108302, 108312),
            (signal + timedelta(seconds=1), 108305, 108315),
        ],
        fill: [(fill + timedelta(minutes=6), 108300, 108310)],
    }
    row = daily_quotes(
        sessions, ticks, timedelta(minutes=5), {"price_divisor": 100000, "pip_size": 0.0001}
    ).iloc[0]
    assert row["signal_bid"] == 1.08302
    assert row["signal_spread_pips"] == 1
    assert pd.isna(row["london_quote_utc"])
    assert not row["eligible_fill"]


def test_interrupted_download_resumes_from_cached_hours(tmp_path, monkeypatch):
    paths = ["EURUSD/20h_ticks.bi5", "EURUSD/21h_ticks.bi5"]
    requests = []

    def fetch(path):
        requests.append(path)
        if requests == paths and path == paths[-1]:
            raise HTTPError(path, 429, "Too Many Requests", None, None)
        return path.encode()

    monkeypatch.setattr(dukascopy_fx, "fetch", fetch)
    monkeypatch.setattr(dukascopy_fx, "sleep", lambda _: None)
    with pytest.raises(HTTPError, match="429"):
        dukascopy_fx.download_snapshot(tmp_path, paths)

    snapshot = dukascopy_fx.download_snapshot(tmp_path, paths)
    assert requests == [*paths, paths[-1]]
    assert (snapshot / paths[0]).read_bytes() == paths[0].encode()
    assert (snapshot / paths[-1]).read_bytes() == paths[-1].encode()
