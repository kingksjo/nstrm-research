"""Matched-calendar trading scores and preregistered Stage 6 decision checks."""

import numpy as np
import pandas as pd

from src.evaluation.fx_protocol import annualized_sharpe, paired_sharpe_draws


def matched_forward_returns(results: dict, forward: pd.DatetimeIndex) -> pd.DataFrame:
    daily = pd.DataFrame({name: _daily(result) for name, result in results.items()})
    # The candidate first trades at London on the second forward session.
    daily = daily.loc[forward[1:]]
    return daily.where(daily.notna().all(axis=1), axis=0)


def _daily(result):
    return result.portfolio["equity_usd"].pct_change(fill_method=None)


def _lift(daily):
    scores = annualized_sharpe(daily)
    value = scores["logistic"] - scores["trend"]
    return float(value) if np.isfinite(value) else None


def _positive(value):
    return value is not None and value > 0


def trading_summary(daily: pd.Series, result) -> dict:
    matched = daily.dropna()
    equity = (matched + 1).cumprod()
    drawdown = equity.div(equity.cummax().clip(lower=1)).sub(1)
    turnover = result.portfolio["turnover_usd"].div(result.portfolio["equity_usd"].shift())
    sharpe = annualized_sharpe(matched.to_frame()).iloc[0]
    return {
        "net_return": float(equity.iloc[-1] - 1),
        "sharpe": float(sharpe) if np.isfinite(sharpe) else None,
        "drawdown": float(drawdown.min()),
        "mean_daily_turnover": float(turnover.loc[matched.index].mean()),
        "matched_dates": len(matched),
    }


def score_forward(daily, results, folds, protocol):
    paired = daily[["trend", "logistic"]]
    dates = paired.dropna().index
    fit_names = folds.index.get_level_values("fold").unique()
    each_fold = {}
    for fold in fit_names:
        block = folds.loc[fold].query("role == 'test'").index
        by_fold = paired.reindex(block)
        each_fold[fold] = {
            "first": str(block[0].date()),
            "last": str(block[-1].date()),
            "dates": int(by_fold["trend"].count()),
            "sharpe_lift": _lift(by_fold),
        }

    pair_pnl, without = {}, {}
    for name in paired.columns:
        result = results[name]
        equity = result.portfolio["equity_usd"]
        pnl = result.by_pair["net_pnl_usd"].unstack("pair")
        cumulative = result.by_pair["observed_pnl_usd"].unstack("pair")
        pair_pnl[name] = pnl.div(equity.shift(), axis=0).loc[dates]
        without[name] = cumulative.rsub(equity, axis=0).pct_change(fill_method=None).loc[dates]

    def pair_lifts(frames):
        if any(frame.isna().any().any() for frame in frames.values()):
            raise ValueError("A pair diagnostic is missing a daily return on the matched calendar.")
        logistic, trend = frames["logistic"], frames["trend"]
        return {
            pair: _lift(pd.DataFrame({"logistic": logistic[pair], "trend": trend[pair]}))
            for pair in trend
        }

    contributions, drop_one = pair_lifts(pair_pnl), pair_lifts(without)
    bootstrap, rule = protocol["bootstrap"], protocol["adoption"]
    bounds = {}
    tails = [(1 - bootstrap["confidence"]) / 2, (1 + bootstrap["confidence"]) / 2]
    for block in bootstrap["block_sessions"]:
        draws = paired_sharpe_draws(
            paired, draws=bootstrap["draws"], block=block, seed=bootstrap["seed"]
        )
        lift = draws["logistic"].sub(draws["trend"]).dropna()
        bounds[str(block)] = {
            "ci_95": [float(lift.quantile(q)) for q in tails],
            "adjusted_lower": float(
                lift.quantile((1 - bootstrap["confidence"]) / rule["max_candidate_trials"])
            ),
            "finite_draws": len(lift),
        }
    main_lift = _lift(paired)
    double_lift = _lift(daily[["trend_2x", "logistic_2x"]].set_axis(paired.columns, axis=1))
    gates = {
        "minimum_lift": main_lift is not None and main_lift >= rule["min_forward_sharpe_lift"],
        "positive_adjusted_lower_bound": bounds["20"]["adjusted_lower"] > 0,
        "positive_blocks": sum(_positive(x["sharpe_lift"]) for x in each_fold.values())
        >= rule["min_positive_forward_blocks"],
        "positive_pairs": sum(map(_positive, contributions.values())) >= rule["min_positive_pairs"],
        "positive_after_each_pair_removed": all(map(_positive, drop_one.values())),
        "positive_double_cost_lift": _positive(double_lift),
    }
    return {
        "scores": {name: trading_summary(series, results[name]) for name, series in daily.items()},
        "sharpe_lift": main_lift,
        "double_cost_lift": double_lift,
        "folds": each_fold,
        "pair_contribution_lifts": contributions,
        "drop_one_lifts": drop_one,
        "bootstrap": bounds,
        "gates": gates,
        "cleared_forward_gate": all(gates.values()),
    }


def compare_diagnostic(result, daily):
    series = _daily(result).reindex(daily.index).where(daily["trend"].notna())
    if not series.notna().equals(daily["trend"].notna()):
        raise ValueError("Diagnostic returns missed a date on the common score calendar.")
    return {
        **trading_summary(series, result),
        "sharpe_lift": _lift(daily[["trend"]].assign(logistic=series)),
    }
