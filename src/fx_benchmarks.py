"""Compare the frozen FX trend rule with passive and seeded random strategies."""

import argparse
import json
from dataclasses import asdict
from datetime import UTC, datetime
from importlib.metadata import version
from pathlib import Path
from uuid import uuid4

import numpy as np
import pandas as pd
import yaml

from src.config import hash_config, load_config
from src.data.fx_backtest import load_fx_development
from src.engine.fx import TRADING_DAYS, FxSettings, run_fx_backtest, signal_midpoints
from src.evaluation.fx_benchmark_report import write_benchmark_report
from src.evaluation.trial_log import log_fx_trial, log_fx_trials
from src.repro import get_git_info, hash_dataframe
from src.signals.fx_trend import fx_trend

COST_COLUMNS = ["spread_usd", "commission_usd", "slippage_usd"]


def common_return_dates(midpoints: pd.DataFrame, first_signal: pd.Timestamp) -> pd.Series:
    """Require both pairs to have a cutoff mark at both endpoints of a daily return."""
    observed = midpoints.notna().all(axis=1)
    return observed & observed.shift(fill_value=False) & (midpoints.index > first_signal)


def passive_targets(midpoints, first_signal, usd_notional, weights):
    """Fix base units using only prices observable at the first decision."""
    decision = midpoints.loc[first_signal]
    if decision.isna().any():
        raise ValueError("The first benchmark cutoff needs quotes for both pairs.")
    usd_per_base = pd.Series({"EURUSD": decision["EURUSD"], "USDJPY": 1.0})
    units = pd.Series(weights, dtype=float).reindex(midpoints.columns, fill_value=0)
    units = usd_notional * units / usd_per_base
    targets = pd.DataFrame(index=midpoints.index, columns=midpoints.columns, dtype=float)
    targets.loc[first_signal:] = units.reindex(midpoints.columns).to_numpy()
    return targets


def persistent_forecasts(midpoints, first_signal, seed, trial, direction_sessions):
    """Draw symmetric, independent pair directions with a fixed switching probability."""
    rng = np.random.Generator(np.random.PCG64(np.random.SeedSequence([seed, trial])))
    index = midpoints.loc[first_signal:].index
    shape = (len(index), len(midpoints.columns))
    flips = np.where(rng.random(shape) < 1 / direction_sessions, -1, 1)
    flips[0] = rng.choice([-1, 1], size=shape[1])
    forecasts = pd.DataFrame(np.cumprod(flips, axis=0), index=index, columns=midpoints.columns)
    return forecasts.reindex(midpoints.index).where(midpoints.notna())


def _comparison(result, common):
    portfolio = result.portfolio
    equity = portfolio["equity_usd"]
    daily = equity.pct_change(fill_method=None).loc[common]
    if len(daily) < 2 or not np.isfinite(daily).all() or equity.isna().iloc[-1]:
        raise RuntimeError("The benchmark does not have a complete matched sample or end mark.")
    vol = daily.std(ddof=1)
    peak = equity.cummax().clip(lower=result.initial_equity)
    measures = {
        "total_return": float(equity.iloc[-1] / result.initial_equity - 1),
        "matched_annualized_vol": float(vol * np.sqrt(TRADING_DAYS)),
        "matched_sharpe": float(daily.mean() / vol * np.sqrt(TRADING_DAYS)) if vol > 0 else None,
        "observed_drawdown": float(equity.div(peak).sub(1).min()),
        "execution_cost_usd": float(portfolio[COST_COLUMNS].sum().sum()),
        "financing_usd": float(portfolio["financing_usd"].sum()),
        "turnover_usd": float(portfolio["turnover_usd"].sum()),
        "fills": len(result.fills),
        "portfolio_hash": hash_dataframe(portfolio),
    }
    return measures, daily


def _write_manifest(path, manifest):
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(manifest, indent=2, allow_nan=False), encoding="utf-8")
    temporary.replace(path)


def run_fx_benchmarks(config_path: Path, output_root: Path, log_path: Path) -> Path:
    config = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    baseline = load_config(config["baseline_config"])
    if hash_config(baseline) != config["baseline_config_hash"]:
        raise ValueError("Stage 4 requires the exact frozen Stage 3 configuration.")
    dates = baseline["dates"]
    source = baseline["data"]
    sessions = load_fx_development(
        Path(source["quotes"]), Path(source["financing"]), dates["start"], dates["end"]
    )
    fingerprints = {pair: hash_dataframe(frame) for pair, frame in sessions.items()}
    if fingerprints != source["expected_development_hashes"]:
        raise ValueError("Stage 4 requires the exact frozen development inputs.")
    midpoints = signal_midpoints(sessions)
    windows = baseline["windows"].copy()
    lookback = windows.pop("lookback_sessions")
    settings = FxSettings(**baseline["portfolio"], **windows, **baseline["costs"])
    first_signal = pd.Timestamp(config["first_benchmark_signal"])
    if first_signal not in midpoints.index[:-1]:
        raise ValueError("The first benchmark signal must be inside the development window.")
    common = common_return_dates(midpoints, first_signal)
    controls = {
        "cash": {},
        "eurusd_long": {"EURUSD": 1.0},
        "usdjpy_long": {"USDJPY": 1.0},
        "equal_weight": {"EURUSD": 0.5, "USDJPY": 0.5},
    }
    random_config = config["random_reference"]
    trials = random_config["trials"]
    seed = random_config["seed"]
    duration = random_config["expected_direction_sessions"]
    if any(type(value) is not int for value in (trials, seed, duration)):
        raise ValueError("Random trial count, seed and direction duration must be integers.")
    if trials < 1 or seed < 0 or duration < 1:
        raise ValueError("Invalid random benchmark count, seed or direction duration.")
    gross = config["passive_gross_notional"]
    if not 0 < gross <= settings.max_leverage:
        raise ValueError("Passive exposure must be positive and within the leverage cap.")

    run_id = f"{datetime.now(UTC):%Y%m%dT%H%M%S}-{uuid4().hex[:8]}"
    output = output_root / run_id
    output.mkdir(parents=True)
    git = get_git_info()
    metadata = {
        "run_id": run_id,
        "experiment": config["experiment"],
        "config": config,
        "config_hash": hash_config(config),
        "data_version": hash_config(fingerprints),
        "development_fingerprints": fingerprints,
        "git_commit": git.commit,
        "git_dirty": git.dirty,
        "dates": dates,
        "settings": asdict(settings),
        "software": {name: version(name) for name in ("numpy", "pandas", "pyarrow", "matplotlib")},
        "matched_returns": int(common.sum()),
    }
    named, random_rows, random_equity = {}, [], {}
    named_equity, named_returns = {}, {}
    manifest = {**metadata, "state": "running", "completed_random_trials": 0}
    manifest_path = output / "manifest.json"
    _write_manifest(manifest_path, manifest)
    active = "benchmark_protocol"
    events = []
    try:
        log_fx_trial(log_path, run_id, active, "started", metadata)
        for name in ("baseline", *controls):
            active = name
            log_fx_trial(log_path, run_id, name, "started", {"weights": controls.get(name)})
            if name == "baseline":
                result = run_fx_backtest(
                    sessions, forecasts=fx_trend(midpoints, lookback), settings=settings
                )
                if hash_dataframe(result.portfolio) != config["baseline_portfolio_hash"]:
                    raise RuntimeError("The replay did not match the frozen Stage 3 baseline.")
                actual_first = result.fills["signal_date"].min()
                if actual_first != first_signal:
                    raise RuntimeError(
                        "Benchmarks must start at the frozen baseline's first order."
                    )
            else:
                targets = passive_targets(
                    midpoints, first_signal, settings.initial_equity * gross, controls[name]
                )
                result = run_fx_backtest(sessions, target_units=targets, settings=settings)
            named[name], named_returns[name] = _comparison(result, common)
            currency = result.portfolio[["EUR_units", "USD_units", "JPY_units"]]
            positioned = currency.loc[result.portfolio["gross_notional_usd"] > 0]
            named[name]["entry_currency_units"] = (
                positioned.iloc[0].to_dict() if len(positioned) else None
            )
            named[name]["ending_currency_units"] = currency.iloc[-1].to_dict()
            named_equity[name] = result.portfolio["equity_usd"]
            result.fills.to_parquet(output / f"{name}_fills.parquet", index=False)
            result.portfolio.to_parquet(output / f"{name}_portfolio.parquet")
            log_fx_trial(log_path, run_id, name, "completed", named[name])

        identities = [f"random_{trial:04d}" for trial in range(trials)]
        log_fx_trials(
            log_path,
            run_id,
            [
                (name, "queued", {"seed": seed, "trial": trial, "bit_generator": "PCG64"})
                for trial, name in enumerate(identities)
            ],
        )
        for trial, name in enumerate(identities):
            active = name
            forecasts = persistent_forecasts(midpoints, first_signal, seed, trial, duration)
            result = run_fx_backtest(sessions, forecasts=forecasts, settings=settings)
            metrics, _ = _comparison(result, common)
            row = {"scenario": name, "seed": seed, "trial": trial, **metrics}
            random_rows.append(row)
            random_equity[name] = result.portfolio["equity_usd"]
            events.append((name, "completed", row))
            if len(events) == 25:
                log_fx_trials(log_path, run_id, events)
                events.clear()
                manifest["completed_random_trials"] = len(random_rows)
                _write_manifest(manifest_path, manifest)
            if (trial + 1) % 100 == 0:
                print(f"Scored {trial + 1}/{trials} random paths.", flush=True)
        if events:
            log_fx_trials(log_path, run_id, events)
            events.clear()

        active = "benchmark_report"
        random = pd.DataFrame(random_rows).set_index("scenario")
        named_returns = pd.DataFrame(named_returns)
        curves = pd.DataFrame(named_equity)
        paths = pd.DataFrame(random_equity)
        random.to_csv(output / "random_trials.csv")
        named_returns.to_parquet(output / "matched_daily_returns.parquet")
        paths.to_parquet(output / "random_equity.parquet")
        correlations = named_returns.corr()["baseline"]
        scores = random["matched_sharpe"].dropna()
        if len(scores) != trials:
            raise RuntimeError("Every random path must produce a finite matched Sharpe.")
        baseline_score = named["baseline"]["matched_sharpe"]
        at_least = int(scores.ge(baseline_score).sum())
        manifest.update(
            completed_random_trials=len(scores),
            benchmarks=named,
            correlations={
                name: float(value) if pd.notna(value) else None
                for name, value in correlations.items()
            },
            random_at_least_baseline=at_least,
            random_quantiles={
                str(q): {
                    "sharpe": float(scores.quantile(q)),
                    "total_return": float(random["total_return"].quantile(q)),
                }
                for q in (0.05, 0.50, 0.95)
            },
            fingerprints={
                "random_trials": hash_dataframe(random),
                "random_equity": hash_dataframe(paths),
                "matched_returns": hash_dataframe(named_returns),
            },
        )
        observed_marks = midpoints.notna().all(axis=1)
        write_benchmark_report(
            output,
            manifest,
            curves.loc[first_signal:].where(observed_marks),
            paths.loc[first_signal:].where(observed_marks),
            scores,
        )
        log_fx_trial(
            log_path, run_id, "benchmark_protocol", "completed", {**manifest, "state": "completed"}
        )
    except Exception as exc:
        if events:
            log_fx_trials(log_path, run_id, events)
        manifest.update(
            state="failed",
            failed_at=active,
            error=str(exc),
            completed_random_trials=len(random_rows),
        )
        _write_manifest(manifest_path, manifest)
        log_fx_trial(log_path, run_id, active, "failed", {"error": str(exc)})
        raise
    manifest["state"] = "completed"
    _write_manifest(manifest_path, manifest)
    return output


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=Path("config/fx_stage4.yaml"))
    parser.add_argument("--output", type=Path, default=Path("reports/fx_stage4"))
    parser.add_argument("--log", type=Path, default=Path("experiments/fx_trials.sqlite3"))
    args = parser.parse_args()
    output = run_fx_benchmarks(args.config, args.output, args.log)
    print(f"Stage 4 benchmark report: {output / 'report.md'}")


if __name__ == "__main__":
    main()
