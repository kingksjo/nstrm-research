"""End-to-end Stage 0 toy pipeline runner."""

from __future__ import annotations

import argparse
from pathlib import Path

from src.config import hash_config, load_config
from src.data.synthetic import generate_synthetic_returns
from src.engine.toy import run_toy_backtest
from src.evaluation.trial_log import TrialRecord, append_trial_log
from src.repro import get_git_info, hash_dataframe, set_global_seed
from src.signals.stub import ma_crossover_stub


def run_toy_pipeline(
    config_path: str | Path,
    trial_log_override: str | Path | None = None,
) -> TrialRecord:
    """Execute the synthetic Stage 0 smoke run and append its metrics to the trial log."""
    cfg = load_config(config_path)
    seed = int(cfg["experiment"]["seed"])
    set_global_seed(seed)

    synth_cfg = cfg.get("synthetic", {})
    returns = generate_synthetic_returns(
        markets=cfg["universe"]["markets"],
        start=cfg["dates"]["start"],
        end=cfg["dates"]["end"],
        seed=seed,
        annual_drift=float(synth_cfg.get("annual_drift", 0.02)),
        annual_vol=float(synth_cfg.get("annual_vol", 0.15)),
    )

    windows = cfg["windows"]
    forecasts = ma_crossover_stub(
        returns=returns,
        fast_ma=int(windows["fast_ma"]),
        slow_ma=int(windows["slow_ma"]),
        vol_span=int(windows["vol_span"]),
        forecast_cap=float(windows["forecast_cap"]),
    )

    costs = cfg["costs"]
    cost_multiplier = float(costs["multiplier"])
    metrics = run_toy_backtest(
        returns=returns,
        forecasts=forecasts,
        vol_span=int(windows["vol_span"]),
        target_vol=float(windows["target_vol"]),
        one_way_bps=float(costs["one_way_bps"]),
        cost_multiplier=cost_multiplier,
    )

    git_info = get_git_info()
    record = TrialRecord(
        experiment_name=str(cfg["experiment"]["name"]),
        config_hash=hash_config(cfg),
        git_commit=git_info.commit,
        git_dirty=git_info.dirty,
        data_version=f"synthetic-{hash_dataframe(returns)}",
        seed=seed,
        cost_multiplier=cost_multiplier,
        n_days=int(metrics["n_days"]),
        annualized_return=float(metrics["annualized_return"]),
        annualized_vol=float(metrics["annualized_vol"]),
        sharpe=float(metrics["sharpe"]),
        max_drawdown=float(metrics["max_drawdown"]),
        avg_daily_turnover=float(metrics["avg_daily_turnover"]),
        notes=str(cfg["experiment"].get("notes", "")),
    )

    log_path = trial_log_override or cfg["experiment"]["trial_log_path"]
    append_trial_log(log_path, record)
    return record


def main() -> None:
    """CLI entrypoint for the Stage 0 toy run."""
    parser = argparse.ArgumentParser(description="Run the Stage 0 synthetic toy pipeline.")
    parser.add_argument(
        "--config",
        default="config/toy.yaml",
        help="Path to the YAML configuration file.",
    )
    args = parser.parse_args()

    record = run_toy_pipeline(args.config)
    print(
        f"[{record.experiment_name}] config={record.config_hash} "
        f"data={record.data_version} git={record.git_commit} "
        f"seed={record.seed} sharpe={record.sharpe:.4f} "
        f"ann_ret={record.annualized_return:.4f} ann_vol={record.annualized_vol:.4f}"
    )


if __name__ == "__main__":
    main()
