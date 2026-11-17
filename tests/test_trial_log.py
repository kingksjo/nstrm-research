"""Tests for the append-only CSV trial log."""

from __future__ import annotations

import csv
from pathlib import Path

from src.evaluation.trial_log import TRIAL_LOG_FIELDS, TrialRecord, append_trial_log


def _sample_record(name: str) -> TrialRecord:
    return TrialRecord(
        experiment_name=name,
        config_hash="abc123def456",
        git_commit="1234567890ab",
        git_dirty=False,
        data_version="synthetic-deadbeef",
        seed=42,
        cost_multiplier=1.0,
        n_days=100,
        annualized_return=0.05,
        annualized_vol=0.10,
        sharpe=0.50,
        max_drawdown=-0.04,
        avg_daily_turnover=0.12,
        notes="test row",
    )


def test_append_trial_log_writes_header_once_and_appends(tmp_path: Path) -> None:
    log_path = tmp_path / "logs" / "trial_log.csv"
    append_trial_log(log_path, _sample_record("run_1"))
    append_trial_log(log_path, _sample_record("run_2"))

    with log_path.open("r", encoding="utf-8", newline="") as handle:
        rows = list(csv.DictReader(handle))

    assert len(rows) == 2
    assert tuple(rows[0].keys()) == TRIAL_LOG_FIELDS
    assert rows[0]["experiment_name"] == "run_1"
    assert rows[1]["experiment_name"] == "run_2"
    assert rows[0]["timestamp_utc"]
