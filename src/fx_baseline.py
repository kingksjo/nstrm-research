"""Score and log the frozen Stage 3 FX trend baseline on development data."""

import argparse
import json
import math
import platform
from dataclasses import asdict, replace
from datetime import UTC, datetime
from importlib.metadata import version
from pathlib import Path
from uuid import uuid4

import numpy as np
import pandas as pd

from src.config import hash_config, load_config
from src.data.fx_backtest import (
    ALL_PAIRS,
    HOLDOUT_START,
    PAIRS,
    SIGNAL_TIMEZONE,
    load_fx_development,
)
from src.engine.fx import FxResult, FxSettings, run_fx_backtest, signal_midpoints
from src.evaluation.fx_metrics import summarize_fx
from src.evaluation.fx_report import plot_fx_equity, write_fx_report
from src.evaluation.trial_log import log_fx_trial
from src.repro import get_git_info, hash_dataframe
from src.signals.fx_trend import fx_trend

CASHFLOW_COLUMNS = [
    "price_pnl_usd",
    "spread_usd",
    "commission_usd",
    "slippage_usd",
    "financing_usd",
]


def _scenarios(settings: FxSettings, checks: dict) -> dict[str, tuple[FxSettings, int]]:
    delay = checks["extra_signal_delay_sessions"]
    if type(delay) is not int or delay < 1:
        raise ValueError("The delayed-signal diagnostic must move signals forward in time.")
    cases = {"baseline": (settings, 0)}
    for cost in checks["execution_cost_multipliers"]:
        cases[f"execution_{cost:g}x"] = (replace(settings, execution_cost_multiplier=cost), 0)
    for markup in checks["financing_markups"]:
        cases[f"funding_markup_{markup:.2%}"] = (
            replace(settings, annual_financing_markup=markup),
            0,
        )
    cases[f"signal_delay_{delay}d"] = (settings, delay)
    return cases


def _signal_audit(sessions, midpoints, forecasts, lookback, delay):
    parts = {}
    for pair, frame in sessions.items():
        parts[pair] = pd.DataFrame(
            {
                "forecast": forecasts[pair],
                "decision_cutoff_utc": frame["signal_target_utc"],
                "decision_quote_utc": frame["signal_quote_utc"],
                "forecast_quote_utc": frame["signal_quote_utc"].shift(delay),
                "comparison_quote_utc": frame["signal_quote_utc"].shift(delay + lookback),
                "forecast_midpoint": midpoints[pair].shift(delay),
                "comparison_midpoint": midpoints[pair].shift(delay + lookback),
            }
        )
        active = parts[pair].loc[forecasts[pair].notna()]
        causal = (
            (active["comparison_quote_utc"] < active["forecast_quote_utc"])
            & (active["forecast_quote_utc"] <= active["decision_quote_utc"])
            & (active["decision_quote_utc"] <= active["decision_cutoff_utc"])
        )
        if not causal.all():
            raise RuntimeError(f"{pair} forecast used a quote outside its available history.")
    return pd.concat(parts, names=["pair", "session_date"]).swaplevel().sort_index()


def _verify_fills(result: FxResult, sessions: dict, settings: FxSettings, end: str) -> None:
    end_utc = (pd.Timestamp(end) + pd.Timedelta(days=1)).tz_localize(SIGNAL_TIMEZONE)
    if result.fills.empty:
        return
    for pair, fills in result.fills.groupby("pair"):
        quotes = sessions[pair].loc[fills["signal_date"]].reset_index(drop=True)
        fills = fills.reset_index(drop=True)
        valid = (
            (fills["signal_quote_utc"] == quotes["signal_quote_utc"])
            & (quotes["signal_target_utc"] < fills["fill_utc"])
            & (fills["fill_utc"] == quotes["london_quote_utc"])
            & (fills["fill_utc"] < end_utc)
        )
        midpoint = (quotes["london_bid"] + quotes["london_ask"]) / 2
        half_spread = (quotes["london_ask"] - quotes["london_bid"]) / 2
        expected = midpoint + np.sign(fills["units"]) * half_spread * (
            settings.execution_cost_multiplier
        )
        if not valid.all() or not np.allclose(fills["fill_price"], expected, rtol=0, atol=1e-12):
            raise RuntimeError(f"{pair} fill failed the quote, price or development-window audit.")


def _outcome(result, signals):
    def serialized(stats):
        return {
            name: (value.item() if isinstance(value, np.generic) else value)
            if math.isfinite(value)
            else None
            for name, value in stats.items()
        }

    summary = summarize_fx(result)
    metrics = {
        group: {key: serialized(stats) for key, stats in sections.items()}
        for group, sections in summary.items()
        if group != "portfolio"
    }
    portfolio = result.portfolio
    metrics["portfolio"] = serialized(summary["portfolio"])
    cashflows = result.by_pair.groupby(level="pair")[CASHFLOW_COLUMNS].sum().to_dict("index")
    cashflows["portfolio"] = portfolio[CASHFLOW_COLUMNS].sum().to_dict()
    first_fill = result.fills["fill_utc"].min()
    return {
        "metrics": metrics,
        "cashflows": cashflows,
        "fills": len(result.fills),
        "first_fill_utc": first_fill.isoformat() if pd.notna(first_fill) else None,
        "signal_counts": signals["forecast"].groupby(level="pair").count().to_dict(),
        "execution_status_counts": result.by_pair["execution_status"].value_counts().to_dict(),
        "open_units_at_end": result.by_pair.groupby(level="pair")["units"].last().to_dict(),
        "currency_exposure_at_end": portfolio.filter(regex=r"^[A-Z]{3}_units$").iloc[-1].to_dict(),
        "fingerprints": {
            "signals": hash_dataframe(signals),
            "fills": hash_dataframe(result.fills),
            "pair_ledger": hash_dataframe(result.by_pair),
            "portfolio_ledger": hash_dataframe(portfolio),
        },
    }


def _write_manifest(path: Path, manifest: dict) -> None:
    staging = path.with_suffix(".tmp")
    staging.write_text(json.dumps(manifest, indent=2, allow_nan=False), encoding="utf-8")
    staging.replace(path)


def run_fx_baseline(
    config_path: Path, output_root: Path, log_path: Path, *, purpose: str = "score"
) -> Path:
    """Write immutable per-attempt ledgers and an append-only scenario log."""
    config = load_config(config_path)
    pairs = tuple(config["universe"]["markets"])
    if pairs not in (PAIRS, ALL_PAIRS):
        raise ValueError("Use the frozen two-pair pilot or six-pair FX universe.")
    dates = config["dates"]
    if pd.Timestamp(dates["locked_test_start"]) != HOLDOUT_START:
        raise ValueError("The Stage 3 holdout boundary is fixed at 2025-01-01.")
    windows = config["windows"].copy()
    lookback = windows.pop("lookback_sessions")
    settings = FxSettings(**config["portfolio"], **windows, **config["costs"])
    cases = _scenarios(settings, config["checks"])
    data = config["data"]
    sessions = load_fx_development(
        Path(data["quotes"]), Path(data["financing"]), dates["start"], dates["end"], pairs=pairs
    )
    fingerprints = {pair: hash_dataframe(frame) for pair, frame in sessions.items()}
    if fingerprints != data["expected_development_hashes"]:
        raise ValueError("The development inputs differ from the frozen data fingerprints.")
    midpoints = signal_midpoints(sessions)
    raw_forecasts = fx_trend(midpoints, lookback)

    run_id = f"{datetime.now(UTC):%Y%m%dT%H%M%S}-{uuid4().hex[:8]}"
    output = output_root / run_id
    output.mkdir(parents=True)
    manifest_path = output / "manifest.json"
    git = get_git_info()
    metadata = {
        "run_id": run_id,
        "experiment": config["experiment"]["name"],
        "purpose": purpose,
        "seed": config["experiment"]["seed"],
        "git_commit": git.commit,
        "git_dirty": git.dirty,
        "config_hash": hash_config(config),
        "data_version": hash_config(fingerprints),
        "development_fingerprints": fingerprints,
        "config": config,
        "start": dates["start"],
        "end": dates["end"],
        "locked_test_start": dates["locked_test_start"],
        "environment": {
            "python": platform.python_version(),
            **{
                package: version(package)
                for package in ("numpy", "pandas", "pyarrow", "matplotlib")
            },
        },
    }
    manifest = {**metadata, "state": "running", "planned_scenarios": list(cases), "scenarios": {}}
    _write_manifest(manifest_path, manifest)
    current = "report"
    completed_baseline = None
    try:
        for current, (case_settings, delay) in cases.items():
            specification = {"settings": asdict(case_settings), "signal_delay": delay}
            details = {
                **metadata,
                **specification,
                "scenario_hash": hash_config({"config": config, **specification}),
                "output": str(output / current),
            }
            log_fx_trial(log_path, run_id, current, "started", details)
            forecasts = raw_forecasts.shift(delay).mask(midpoints.isna())
            signals = _signal_audit(sessions, midpoints, forecasts, lookback, delay)
            result = run_fx_backtest(sessions, forecasts=forecasts, settings=case_settings)
            _verify_fills(result, sessions, case_settings, dates["end"])
            artifacts = output / current
            artifacts.mkdir()
            signals.to_parquet(artifacts / "signals.parquet")
            result.fills.to_parquet(artifacts / "fills.parquet", index=False)
            result.by_pair.to_parquet(artifacts / "pair_ledger.parquet")
            result.portfolio.to_parquet(artifacts / "portfolio_ledger.parquet")
            outcome = _outcome(result, signals)
            log_fx_trial(log_path, run_id, current, "completed", {**details, **outcome})
            manifest["scenarios"][current] = {**specification, **outcome}
            _write_manifest(manifest_path, manifest)
            if current == "baseline":
                completed_baseline = result.portfolio["equity_usd"]
        current = "report"
        plot_fx_equity(output / "equity_drawdown.png", completed_baseline, settings.initial_equity)
        write_fx_report(output, manifest)
    except Exception as exc:
        manifest.update(state="failed", failed_at=current, error=str(exc))
        _write_manifest(manifest_path, manifest)
        log_fx_trial(log_path, run_id, current, "failed", {**metadata, "error": str(exc)})
        raise
    manifest["state"] = "completed"
    _write_manifest(manifest_path, manifest)
    return output


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=Path("config/fx_stage3.yaml"))
    parser.add_argument("--output", type=Path, default=Path("reports/fx_stage3"))
    parser.add_argument("--log", type=Path, default=Path("experiments/fx_trials.sqlite3"))
    parser.add_argument("--purpose", choices=("score", "replay"), default="score")
    args = parser.parse_args()
    output = run_fx_baseline(args.config, args.output, args.log, purpose=args.purpose)
    print(f"Stage 3 development report: {output / 'report.md'}")


if __name__ == "__main__":
    main()
