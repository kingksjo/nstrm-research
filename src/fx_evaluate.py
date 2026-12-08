"""Dry-run the frozen FX evaluation protocol without loading the holdout."""

import argparse
import json
from datetime import UTC, datetime
from hashlib import file_digest
from pathlib import Path
from uuid import uuid4

import numpy as np
import pandas as pd
import yaml

from src.config import hash_config, load_config
from src.data.fx_backtest import HOLDOUT_START, load_fx_development
from src.engine.fx import signal_midpoints
from src.evaluation.fx_evaluation_report import write_fx_evaluation_report
from src.evaluation.fx_protocol import annualized_sharpe, forward_folds, paired_sharpe_draws
from src.evaluation.trial_log import log_fx_trial
from src.repro import get_git_info, hash_dataframe


def _verified(path, digest):
    with path.open("rb") as handle:
        actual = file_digest(handle, "sha256").hexdigest()
    if actual != digest:
        raise ValueError(f"Frozen input fingerprint differs: {path}")
    return path


def _points(frame):
    return {
        name: float(value) if pd.notna(value) else None
        for name, value in annualized_sharpe(frame).items()
    }


def _read_inputs(config):
    baseline = load_config(config["baseline_config"])
    if hash_config(baseline) != config["baseline_config_hash"]:
        raise ValueError("The stage requires the frozen Stage 3 baseline configuration.")
    dates, source = baseline["dates"], baseline["data"]
    sessions = load_fx_development(
        Path(source["quotes"]), Path(source["financing"]), dates["start"], dates["end"]
    )
    fingerprints = {pair: hash_dataframe(frame) for pair, frame in sessions.items()}
    if fingerprints != source["expected_development_hashes"]:
        raise ValueError("The evaluation requires the frozen development inputs.")
    stage3, stage4 = Path(config["stage3_run"]), Path(config["stage4_run"])
    run3 = json.loads(
        _verified(stage3 / "manifest.json", config["stage3_manifest_sha256"]).read_text(
            encoding="utf-8"
        )
    )
    run4 = json.loads(
        _verified(stage4 / "manifest.json", config["stage4_manifest_sha256"]).read_text(
            encoding="utf-8"
        )
    )
    returns = pd.read_parquet(
        _verified(stage4 / "matched_daily_returns.parquet", config["matched_returns_sha256"])
    )
    midpoints = signal_midpoints(sessions)
    returns.index = returns.index.as_unit(midpoints.index.unit)
    expected = midpoints.notna().all(axis=1)
    expected = (
        expected
        & expected.shift(fill_value=False)
        & (midpoints.index > pd.Timestamp(run4["config"]["first_benchmark_signal"]))
    )
    if (
        not returns.index.equals(midpoints.index[expected])
        or not np.isfinite(returns).all().all()
        or returns.index[-1] >= HOLDOUT_START
    ):
        raise ValueError("Stage 4 returns must match the eligible development dates.")
    return midpoints, returns.drop(columns="cash"), run3, run4


def _fold_review(midpoints, returns, config):
    horizon = config["label_horizon_sessions"]
    folds = forward_folds(midpoints.index, config["test_blocks"], horizon)
    future = midpoints.shift(-horizon)
    eligible = midpoints.notna() & future.notna() & midpoints.ne(future)
    summaries = {}
    for fold, frame in folds.groupby(level="fold"):
        frame = frame.droplevel("fold")
        test = frame.index[frame["role"].eq("test")]
        train = frame.index[frame["role"].eq("train")]
        recorded = returns.reindex(test).dropna()
        usable = eligible.reindex(frame.index).mul(frame["label_eligible"], axis=0)
        for pair in eligible:
            folds.loc[fold, f"{pair}_label_eligible"] = usable[pair].to_numpy()
        summaries[fold] = {
            "train_start": str(train[0].date()),
            "train_end": str(train[-1].date()),
            "last_training_label": str(frame.loc[train, "label_end"].max().date()),
            "test_start": str(test[0].date()),
            "test_end": str(test[-1].date()),
            "purged": int(frame["role"].eq("embargo").sum()),
            "train_labels": usable.loc[train].sum().to_dict(),
            "test_labels": usable.loc[test].sum().to_dict(),
            "matched_returns": len(recorded),
            "sharpe": _points(recorded),
        }
    return folds, summaries


def _bootstrap(returns, samples, config):
    bootstrap = config["bootstrap"]
    alpha = 1 - bootstrap["confidence"]
    budget = config["adoption"]["max_candidate_trials"]
    intervals, archive = [], []
    for sample_idx, (sample, calendar) in enumerate(samples.items()):
        daily = returns.reindex(calendar)
        points = _points(daily)
        for block in bootstrap["block_sessions"]:
            seed = np.random.SeedSequence([bootstrap["seed"], sample_idx, block])
            draw = paired_sharpe_draws(daily, draws=bootstrap["draws"], block=block, seed=seed)
            for name in returns:
                delta = draw["baseline"] if name == "baseline" else draw["baseline"] - draw[name]
                point = (
                    points["baseline"] if name == "baseline" else points["baseline"] - points[name]
                )
                if delta.notna().sum() != bootstrap["draws"]:
                    raise RuntimeError(
                        "Every configured bootstrap draw must yield a finite Sharpe."
                    )
                quantiles = delta.quantile([alpha / 2, 1 - alpha / 2, alpha / budget])
                intervals.append(
                    {
                        "sample": sample,
                        "block": block,
                        "comparison": name,
                        "point": point,
                        "lower": float(quantiles.iloc[0]),
                        "upper": float(quantiles.iloc[1]),
                        "adjusted_lower": float(quantiles.iloc[2]),
                        "matched_returns": int(daily["baseline"].count()),
                    }
                )
            archive.append(draw.assign(sample=sample, block=block, draw=draw.index))
    return intervals, pd.concat(archive, ignore_index=True)


def _diagnostics(config, midpoints, returns, folds, forward_index, initial):
    annual = {str(year): _points(frame) for year, frame in returns.groupby(returns.index.year)}
    vol = midpoints.pct_change(fill_method=None).rolling(20, min_periods=15).std()
    scale = vol.mean(axis=1, skipna=False).shift()
    first = folds.loc["fold_1"]
    threshold = float(scale.loc[first.index[first["role"].eq("train")]].median())
    if not np.isfinite(threshold):
        raise ValueError("Initial training window needs enough quotes for the volatility split.")
    forward = returns.reindex(forward_index).dropna()
    state = scale.reindex(forward.index)
    regimes = {
        name: {"dates": len(frame), "sharpe": _points(frame)}
        for name, frame in (
            ("lower_vol", forward.loc[state < threshold]),
            ("higher_vol", forward.loc[state >= threshold]),
        )
    }
    stage3 = Path(config["stage3_run"])
    files = {
        name: _verified(stage3 / name, digest) for name, digest in config["stage3_ledgers"].items()
    }
    ledger = pd.read_parquet(files.pop("baseline/pair_ledger.parquet"))
    market = {}
    for pair, reference in (("EURUSD", "eurusd_long"), ("USDJPY", "usdjpy_long")):
        rows = ledger.xs(pair, level="pair")
        equity = (initial + rows["observed_pnl_usd"]).where(rows["mark_complete"])
        daily = equity.pct_change(fill_method=None).reindex(returns.index)
        comparison = returns[[reference]].assign(trend_contribution=daily).dropna()
        market[pair] = {"dates": len(comparison), "sharpe": _points(comparison)}
    costs = {"baseline": _points(returns)["baseline"]}
    for name, file in files.items():
        equity = pd.read_parquet(file, columns=["equity_usd"])["equity_usd"]
        daily = equity.pct_change(fill_method=None).reindex(returns.index)
        if not daily.notna().all():
            raise ValueError("A cost sensitivity has unmatched required daily returns.")
        costs[name.split("/")[0]] = _points(daily.to_frame("return"))["return"]
    return {
        "annual": annual,
        "markets": market,
        "regimes": regimes,
        "costs": costs,
        "regime_threshold": threshold,
        "unclassified_forward_dates": int(state.isna().sum()),
    }


def run_fx_evaluation(config_path: Path, output_root: Path, log_path: Path) -> Path:
    config = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    midpoints, returns, stage3, stage4 = _read_inputs(config)
    run_id = f"{datetime.now(UTC):%Y%m%dT%H%M%S}-{uuid4().hex[:8]}"
    output = output_root / run_id
    output.mkdir(parents=True)
    git = get_git_info()
    meta = {
        "run_id": run_id,
        "config": config,
        "config_hash": hash_config(config),
        "git_commit": git.commit,
        "git_dirty": git.dirty,
        "data_version": stage4["data_version"],
        "stage3_source": stage3["run_id"],
        "stage4_source": stage4["run_id"],
        "historical_trial_counts": {
            "baseline_and_sensitivities": len(stage3["scenarios"]),
            "named_benchmarks_including_baseline": len(stage4["benchmarks"]),
            "random_reference_paths": stage4["completed_random_trials"],
            "ml_candidates_scored": 0,
        },
    }
    log_fx_trial(log_path, run_id, "evaluation_dry_run", "started", meta)
    try:
        folds, summary = _fold_review(midpoints, returns, config)
        forward = folds.index.get_level_values("session_date")[folds["role"].eq("test")]
        samples = {"development": midpoints.loc[returns.index[0] :].index, "forward": forward}
        intervals, draws = _bootstrap(returns, samples, config)
        diagnostics = _diagnostics(
            config, midpoints, returns, folds, forward, stage4["settings"]["initial_equity"]
        )
        folds.to_parquet(output / "fold_calendar.parquet")
        draws.to_parquet(output / "bootstrap_sharpes.parquet", index=False)
        pd.DataFrame(intervals).to_csv(output / "intervals.csv", index=False)
        result = {
            **meta,
            "state": "completed",
            "folds": summary,
            "intervals": intervals,
            "diagnostics": diagnostics,
        }
        write_fx_evaluation_report(output, result)
        (output / "manifest.json").write_text(
            json.dumps(result, indent=2, allow_nan=False), encoding="utf-8"
        )
        log_fx_trial(log_path, run_id, "evaluation_dry_run", "completed", result)
    except Exception as exc:
        failure = {**meta, "state": "failed", "error": str(exc)}
        (output / "failure.json").write_text(json.dumps(failure, indent=2), encoding="utf-8")
        log_fx_trial(log_path, run_id, "evaluation_dry_run", "failed", failure)
        raise
    return output


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=Path("config/fx_stage5.yaml"))
    parser.add_argument("--output", type=Path, default=Path("reports/fx_stage5"))
    parser.add_argument("--log", type=Path, default=Path("experiments/fx_trials.sqlite3"))
    args = parser.parse_args()
    result = run_fx_evaluation(args.config, args.output, args.log)
    print(f"Stage 5 evaluation report: {result / 'report.md'}")


if __name__ == "__main__":
    main()
