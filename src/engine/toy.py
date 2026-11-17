"""Minimal Stage 0 backtest stub adhering to the t -> t+1 timing convention."""

from __future__ import annotations

import numpy as np
import pandas as pd

TRADING_DAYS_PER_YEAR = 252
MIN_ANNUAL_VOL = 1e-4


def run_toy_backtest(
    returns: pd.DataFrame,
    forecasts: pd.DataFrame,
    vol_span: int,
    target_vol: float,
    one_way_bps: float,
    cost_multiplier: float = 1.0,
) -> dict[str, float | int]:
    """Run a volatility-targeted backtest where day-t forecasts set day-(t+1) positions."""
    annual_vol = (
        returns.ewm(span=vol_span, min_periods=vol_span).std() * np.sqrt(TRADING_DAYS_PER_YEAR)
    ).clip(lower=MIN_ANNUAL_VOL)

    n_markets = returns.shape[1]
    target_weights = forecasts * (target_vol / annual_vol) / n_markets

    # Enforce strict one-bar execution delay: day t forecast sets day t+1 position.
    positions = target_weights.shift(1).fillna(0.0)
    turnover = positions.diff().abs().fillna(positions.abs())

    cost_rate = (one_way_bps * 1e-4) * cost_multiplier
    daily_pnl = (positions * returns - turnover * cost_rate).sum(axis=1)

    return _summarize_pnl(daily_pnl, turnover.sum(axis=1))


def _summarize_pnl(daily_pnl: pd.Series, daily_turnover: pd.Series) -> dict[str, float | int]:
    n_days = int(len(daily_pnl))
    mean_daily = float(daily_pnl.mean())
    std_daily = float(daily_pnl.std(ddof=1)) if n_days > 1 else 0.0

    annualized_return = mean_daily * TRADING_DAYS_PER_YEAR
    annualized_vol = std_daily * np.sqrt(TRADING_DAYS_PER_YEAR)
    sharpe = annualized_return / annualized_vol if annualized_vol > 0.0 else 0.0

    equity = 1.0 + daily_pnl.cumsum()
    running_peak = equity.cummax()
    drawdown = equity - running_peak
    max_drawdown = float(drawdown.min())

    return {
        "n_days": n_days,
        "annualized_return": round(annualized_return, 6),
        "annualized_vol": round(annualized_vol, 6),
        "sharpe": round(sharpe, 6),
        "max_drawdown": round(max_drawdown, 6),
        "avg_daily_turnover": round(float(daily_turnover.mean()), 6),
    }
