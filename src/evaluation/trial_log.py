"""Append-only CSV trial log to track every experimental run."""

from __future__ import annotations

import csv
import datetime as dt
import json
import sqlite3
from contextlib import closing
from dataclasses import asdict, dataclass
from pathlib import Path

TRIAL_LOG_FIELDS = (
    "timestamp_utc",
    "experiment_name",
    "config_hash",
    "git_commit",
    "git_dirty",
    "data_version",
    "seed",
    "cost_multiplier",
    "n_days",
    "annualized_return",
    "annualized_vol",
    "sharpe",
    "max_drawdown",
    "avg_daily_turnover",
    "notes",
)


@dataclass(frozen=True)
class TrialRecord:
    """Single row in the experiment trial log."""

    experiment_name: str
    config_hash: str
    git_commit: str
    git_dirty: bool
    data_version: str
    seed: int
    cost_multiplier: float
    n_days: int
    annualized_return: float
    annualized_vol: float
    sharpe: float
    max_drawdown: float
    avg_daily_turnover: float
    notes: str = ""
    timestamp_utc: str = ""

    def with_timestamp(self) -> TrialRecord:
        """Return a copy populated with the current UTC ISO timestamp if empty."""
        if self.timestamp_utc:
            return self
        now_utc = dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds")
        return TrialRecord(**{**asdict(self), "timestamp_utc": now_utc})


def append_trial_log(log_path: str | Path, record: TrialRecord) -> Path:
    """Append a TrialRecord to a CSV log file, writing the header if new."""
    path = Path(log_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    write_header = not path.exists() or path.stat().st_size == 0

    stamped = record.with_timestamp()
    row = asdict(stamped)
    with path.open("a", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=TRIAL_LOG_FIELDS)
        if write_header:
            writer.writeheader()
        writer.writerow(row)
    return path


def log_fx_trial(path: Path, run_id: str, scenario: str, event: str, details: dict) -> None:
    """Append an FX trial event transactionally, including incomplete attempts."""
    log_fx_trials(path, run_id, [(scenario, event, details)])


def log_fx_trials(path: Path, run_id: str, events: list[tuple[str, str, dict]]) -> None:
    """Append a batch of FX trial events in one transaction."""
    path.parent.mkdir(parents=True, exist_ok=True)
    timestamp = dt.datetime.now(dt.timezone.utc).isoformat()
    with closing(sqlite3.connect(path, timeout=30)) as database, database:
        database.execute(
            """
            CREATE TABLE IF NOT EXISTS trial_events (
                run_id TEXT NOT NULL,
                scenario TEXT NOT NULL,
                event TEXT NOT NULL,
                timestamp_utc TEXT NOT NULL,
                details_json TEXT NOT NULL,
                PRIMARY KEY (run_id, scenario, event)
            )
            """
        )
        database.executemany(
            "INSERT INTO trial_events VALUES (?, ?, ?, ?, ?)",
            (
                (run_id, scenario, event, timestamp, json.dumps(details, allow_nan=False))
                for scenario, event, details in events
            ),
        )
