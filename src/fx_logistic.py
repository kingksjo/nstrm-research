"""Run the frozen first Stage 6 FX logistic experiment on development data."""

import argparse
import json
import platform
from dataclasses import replace
from datetime import UTC, datetime
from importlib.metadata import version
from pathlib import Path
from uuid import uuid4

import pandas as pd
import yaml

from src.config import hash_config, load_config
from src.data.fx_backtest import ALL_PAIRS, load_fx_development
from src.engine.fx import FxSettings, run_fx_backtest, signal_midpoints
from src.evaluation.fx_logistic_report import write_logistic_report
from src.evaluation.fx_logistic_score import (
    compare_diagnostic,
    matched_forward_returns,
    score_forward,
)
from src.evaluation.fx_protocol import forward_folds
from src.evaluation.trial_log import log_fx_trial
from src.fx_baseline import _verify_fills, _write_manifest
from src.models.fx_logistic import (
    fold_panel,
    forecasts_from_probabilities,
    logistic_panel,
    prediction_scores,
    walk_forward_logistic,
)
from src.repro import get_git_info, hash_dataframe
from src.signals.fx_trend import fx_trend

CONFIG = Path("config/fx_stage6_logistic.yaml")
PROTOCOL_KEYS = ("test_blocks", "label_horizon_sessions", "bootstrap", "adoption")


def load_frozen_logistic_inputs(config):
    """Verify and load the frozen Stage 6 development inputs and protocol."""
    baseline = load_config(config["baseline_config"])
    stage5 = yaml.safe_load(Path(config["protocol_config"]).read_text(encoding="utf-8"))
    protocol = {name: stage5[name] for name in PROTOCOL_KEYS}
    if hash_config(baseline) != config["baseline_config_hash"] or (
        hash_config(protocol) != config["protocol_hash"]
    ):
        raise ValueError("The Stage 6 baseline config or forward protocol differs from its freeze.")
    if tuple(baseline["universe"]["markets"]) != ALL_PAIRS:
        raise ValueError("Stage 6 requires the frozen six-pair universe.")
    data, dates = baseline["data"], baseline["dates"]
    sessions = load_fx_development(
        Path(data["quotes"]), Path(data["financing"]), dates["start"], dates["end"], pairs=ALL_PAIRS
    )
    fingerprints = {pair: hash_dataframe(frame) for pair, frame in sessions.items()}
    if fingerprints != data["expected_development_hashes"]:
        raise ValueError("The Stage 6 development inputs differ from their frozen fingerprints.")
    windows = baseline["windows"].copy()
    lookback = windows.pop("lookback_sessions")
    settings = FxSettings(**baseline["portfolio"], **windows, **baseline["costs"])
    return sessions, fingerprints, protocol, dates, settings, lookback


def _logged_orders(predictions, midpoints, sessions, model):
    by_date = predictions.reset_index(level="fold")
    probabilities = by_date["probability_up"].unstack("pair").reindex_like(midpoints)
    orders = forecasts_from_probabilities(probabilities, model)
    final_forecast = orders.rename_axis(columns="pair").stack().rename("forecast")
    quotes = pd.concat(
        {
            pair: frame[["signal_target_utc", "signal_quote_utc", "london_quote_utc"]]
            for pair, frame in sessions.items()
        },
        names=["pair", "session_date"],
    ).swaplevel()
    audit = by_date.join(quotes, validate="one_to_one").join(final_forecast, validate="one_to_one")
    eligible = audit.loc[audit["forecast"].notna()]
    if not eligible["signal_quote_utc"].le(eligible["signal_target_utc"]).all():
        raise ValueError("A model forecast is missing a valid decision quote.")
    return orders, audit


def _simulate(sessions, forecasts, settings, dates, out):
    result = run_fx_backtest(sessions, forecasts=forecasts, settings=settings)
    _verify_fills(result, sessions, settings, dates["end"])
    out.mkdir(exist_ok=True)
    tables = {
        "fills": result.fills,
        "pair_ledger": result.by_pair,
        "portfolio_ledger": result.portfolio,
    }
    fingerprints = {}
    for name, frame in tables.items():
        frame.to_parquet(out / f"{name}.parquet")
        fingerprints[name] = hash_dataframe(frame)
    return result, fingerprints


def run_logistic(output_root: Path, log: Path, replay_of: Path | None) -> Path:
    config = yaml.safe_load(CONFIG.read_text(encoding="utf-8"))
    sessions, inputs, protocol, dates, settings, lookback = load_frozen_logistic_inputs(config)
    git = get_git_info()
    identity = {
        "experiment": config["experiment"],
        "config_hash": hash_config(config),
        "data_version": hash_config(inputs),
        "protocol_hash": config["protocol_hash"],
    }
    reference = json.loads(replay_of.read_text(encoding="utf-8")) if replay_of else None
    if reference is not None and (
        reference["state"] != "completed" or any(reference[key] != x for key, x in identity.items())
    ):
        raise ValueError("Replay requires a completed run with identical experiment inputs.")
    run_id = f"{datetime.now(UTC):%Y%m%dT%H%M%S}-{uuid4().hex[:8]}"
    out = output_root / run_id
    out.mkdir(parents=True)
    path = out / "manifest.json"
    meta = {
        **identity,
        "run_id": run_id,
        "git_commit": git.commit,
        "git_dirty": git.dirty,
        "purpose": "replay" if reference else "score",
        "dates": dates,
        "replay_of": reference["run_id"] if reference else None,
        "holdout_scored": False,
        "candidate_variants_in_experiment": 1,
        "config": config,
        "development_fingerprints": inputs,
        "environment": {
            "python": platform.python_version(),
            **{
                name: version(name)
                for name in ("numpy", "pandas", "scipy", "pyarrow", "scikit-learn", "matplotlib")
            },
        },
    }
    manifest = {**meta, "state": "running", "fit_trials": {}, "ledger_fingerprints": {}}
    _write_manifest(path, manifest)
    current = "comparison"
    log_fx_trial(log, run_id, current, "started", meta)
    try:
        midpoints = signal_midpoints(sessions)
        horizon = protocol["label_horizon_sessions"]
        folds = forward_folds(midpoints.index, protocol["test_blocks"], horizon)
        folds.to_parquet(out / "folds.parquet")
        model = config["model"]
        panel = logistic_panel(midpoints, model, horizon)
        rows = fold_panel(panel, folds)
        rows.to_parquet(out / "fold_rows.parquet")
        features = panel.columns.drop("target").tolist()
        specs = {
            "logistic": features,
            "returns_only": [name for name in features if name.startswith("return_")],
            "volatility_only": [name for name in features if name.startswith("volatility")],
            "shuffled_labels": features,
        }
        if set(config["diagnostics"]) != specs.keys() - {"logistic"}:
            raise ValueError("The logistic runner supports only its preregistered diagnostics.")
        results, ledger_hashes = {}, manifest["ledger_fingerprints"]
        trend = fx_trend(midpoints, lookback)
        for name, multiplier in (("trend", 1), ("trend_2x", 2)):
            case = replace(settings, execution_cost_multiplier=multiplier)
            results[name], ledger_hashes[name] = _simulate(sessions, trend, case, dates, out / name)
            expected = config["baseline_portfolio_hashes"][f"{multiplier}x"]
            if ledger_hashes[name]["portfolio_ledger"] != expected:
                raise ValueError(f"{name} portfolio no longer reproduces the frozen baseline.")
        for current, selected in specs.items():
            details = {
                **identity,
                "kind": "candidate" if current == "logistic" else "diagnostic",
                "features": selected,
                "seed": model["seed"],
            }
            log_fx_trial(log, run_id, current, "started", details)
            preds, fit = walk_forward_logistic(
                rows, selected, model, shuffle=current == "shuffled_labels"
            )
            orders, audit = _logged_orders(preds, midpoints, sessions, model)
            results[current], ledger_hashes[current] = _simulate(
                sessions, orders, settings, dates, out / current
            )
            audit.to_parquet(out / current / "predictions.parquet")
            ledger_hashes[current]["predictions"] = hash_dataframe(audit)
            if current == "logistic":
                results["logistic_2x"], ledger_hashes["logistic_2x"] = _simulate(
                    sessions,
                    orders,
                    replace(settings, execution_cost_multiplier=2),
                    dates,
                    out / "logistic_2x",
                )
            outcome = {
                "prediction_scores": prediction_scores(preds),
                "fold_fits": fit,
                "fingerprints": ledger_hashes[current],
            }
            manifest["fit_trials"][current] = outcome
            log_fx_trial(log, run_id, current, "completed", {**details, **outcome})
            _write_manifest(path, manifest)

        current = "comparison"
        forward = folds.query("role == 'test'").index.get_level_values("session_date")
        primary = {name: results[name] for name in ("trend", "logistic", "trend_2x", "logistic_2x")}
        daily = matched_forward_returns(primary, forward)
        daily.to_parquet(out / "matched_daily_returns.parquet")
        manifest["comparison"] = score_forward(daily, primary, folds, protocol)
        manifest["diagnostics"] = {
            name: compare_diagnostic(results[name], daily) for name in config["diagnostics"]
        }
        manifest["audit_fingerprints"] = {
            "folds": hash_dataframe(folds),
            "fold_rows": hash_dataframe(rows),
            "matched_daily_returns": hash_dataframe(daily),
        }
        if reference is not None:
            fields = (
                "fit_trials",
                "ledger_fingerprints",
                "comparison",
                "diagnostics",
                "audit_fingerprints",
            )
            if any(reference[field] != manifest[field] for field in fields):
                raise RuntimeError("Replay does not exactly match the reference run.")
        write_logistic_report(out, manifest, daily)
        log_fx_trial(
            log,
            run_id,
            current,
            "completed",
            {
                **identity,
                "comparison": manifest["comparison"],
                "diagnostics": manifest["diagnostics"],
                "audit": manifest["audit_fingerprints"],
            },
        )
    except Exception as exc:
        manifest.update(state="failed", failed_at=current, error=str(exc))
        _write_manifest(path, manifest)
        log_fx_trial(log, run_id, current, "failed", {**identity, "error": str(exc)})
        raise
    manifest["state"] = "completed"
    _write_manifest(path, manifest)
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path("reports/fx_stage6"))
    parser.add_argument("--log", type=Path, default=Path("experiments/fx_trials.sqlite3"))
    parser.add_argument("--replay-of", type=Path, help="Completed reference manifest to verify")
    args = parser.parse_args()
    print(run_logistic(args.output, args.log, args.replay_of) / "report.md")


if __name__ == "__main__":
    main()
