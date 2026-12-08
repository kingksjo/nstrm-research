import json
import sqlite3
from contextlib import closing

import numpy as np
import pandas as pd
import pytest

from src.engine.fx import FxSettings
from src.evaluation.trial_log import log_fx_trial
from src.fx_baseline import _scenarios
from src.signals.fx_trend import fx_trend


def test_trend_uses_fixed_past_endpoints_and_preserves_missing_quotes():
    dates = pd.bdate_range("2024-03-04", periods=25)
    prices = pd.DataFrame({"EURUSD": np.arange(25, dtype=float) + 10}, index=dates)
    prices.iloc[1, 0] = np.nan
    prices.iloc[22, 0] = np.nan
    prices.iloc[23, 0] = prices.iloc[3, 0]
    prices.iloc[24, 0] = prices.iloc[4, 0] - 1
    direction = fx_trend(prices, 20)["EURUSD"]
    assert direction.iloc[:20].isna().all()
    assert direction.iloc[20] == 1
    assert direction.iloc[21:23].isna().all()
    assert direction.iloc[23:].tolist() == [0, -1]


def test_trend_prefix_is_invariant_to_future_prices():
    prices = pd.DataFrame({"USDJPY": np.arange(1, 35, dtype=float)})
    original = fx_trend(prices, 20)
    prices.iloc[25:] /= 100
    pd.testing.assert_frame_equal(original.iloc[:25], fx_trend(prices, 20).iloc[:25])
    with pytest.raises(ValueError, match="positive"):
        fx_trend(prices, -1)


def test_extra_delay_cannot_move_future_signals_back():
    with pytest.raises(ValueError, match="forward in time"):
        _scenarios(FxSettings(), {"extra_signal_delay_sessions": -1})


def test_trial_log_preserves_separate_scenarios_and_attempts(tmp_path):
    log = tmp_path / "fx_trials.sqlite3"
    log_fx_trial(log, "first", "baseline", "started", {"commit": "123"})
    log_fx_trial(log, "first", "baseline", "completed", {"sharpe": 0.2})
    log_fx_trial(log, "first", "execution_2x", "started", {"commit": "123"})
    log_fx_trial(log, "second", "baseline", "started", {"commit": "123"})
    log_fx_trial(log, "second", "baseline", "failed", {"error": "test"})
    with closing(sqlite3.connect(log)) as database:
        events = database.execute(
            "SELECT run_id, scenario, event, details_json FROM trial_events ORDER BY rowid"
        ).fetchall()
    assert len(events) == 5
    assert tuple(events[1][:3]) == ("first", "baseline", "completed")
    assert json.loads(events[1][3]) == {"sharpe": 0.2}
    assert tuple(events[-1][:3]) == ("second", "baseline", "failed")
