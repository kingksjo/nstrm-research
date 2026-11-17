"""End-to-end tests for the Stage 0 toy run and execution timing convention."""

from __future__ import annotations

import csv
from pathlib import Path

import pandas as pd

from src.engine.toy import run_toy_backtest
from src.toy_run import run_toy_pipeline


def test_toy_pipeline_is_deterministic_and_logs_trials(tmp_path: Path) -> None:
    log_path = tmp_path / "trial_log.csv"
    cfg_path = Path("config/toy.yaml")

    first = run_toy_pipeline(cfg_path, trial_log_override=log_path)
    second = run_toy_pipeline(cfg_path, trial_log_override=log_path)

    assert first.config_hash == second.config_hash
    assert first.data_version == second.data_version
    assert first.sharpe == second.sharpe
    assert first.annualized_return == second.annualized_return
    assert first.annualized_vol == second.annualized_vol
    assert first.n_days > 1000

    with log_path.open("r", encoding="utf-8", newline="") as handle:
        rows = list(csv.DictReader(handle))
    assert len(rows) == 2


def test_toy_engine_enforces_one_bar_delay() -> None:
    dates = pd.bdate_range("2020-01-01", periods=5)
    returns = pd.DataFrame({"M1": [0.01, 0.02, -0.01, 0.03, 0.05]}, index=dates)
    forecasts = pd.DataFrame({"M1": [0.0, 0.0, 0.0, 0.0, 1.0]}, index=dates)

    metrics = run_toy_backtest(
        returns=returns,
        forecasts=forecasts,
        vol_span=2,
        target_vol=0.10,
        one_way_bps=0.0,
        cost_multiplier=1.0,
    )
    assert metrics["annualized_return"] == 0.0
    assert metrics["avg_daily_turnover"] == 0.0
