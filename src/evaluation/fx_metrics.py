"""Performance summaries from the FX ledger and its observed equity curve."""

import numpy as np
import pandas as pd

from src.engine.fx import TRADING_DAYS, FxResult


def _holding_periods(units: pd.DataFrame) -> pd.Series:
    periods = []
    closed = []
    for pair in units:
        opened, previous = 0, 0
        for i, side in enumerate(np.sign(units[pair])):
            if side != previous:
                if previous:
                    periods.append(i - opened)
                    closed.append(units.index[i])
                opened, previous = i, side
    return pd.Series(periods, index=pd.DatetimeIndex(closed), dtype=float)


def _summary(equity, turnover, holds, starting_equity):
    # An internal valuation gap leaves both the missing return and the return
    # spanning that gap out of the daily distribution. The next observed equity
    # still includes the full price move and accrued financing.
    previous = equity.shift()
    previous.iloc[0] = starting_equity
    returns = equity.div(previous.where(previous > 0)).sub(1).dropna()
    volatility = returns.std(ddof=1)
    last_equity = equity.iloc[-1]
    has_endpoints = pd.notna(starting_equity) and starting_equity > 0 and pd.notna(last_equity)
    total_return = last_equity / starting_equity - 1 if has_endpoints else np.nan
    annual_return = (
        (1 + total_return) ** (TRADING_DAYS / len(equity)) - 1
        if has_endpoints and last_equity >= 0
        else np.nan
    )
    observed = pd.concat([pd.Series([starting_equity]), equity], ignore_index=True).dropna()
    peaks = observed.cummax()
    drawdown = observed.div(peaks.where(peaks > 0)).sub(1).min()
    return {
        "sessions": len(equity),
        "missing_marks": int(equity.isna().sum()),
        "observed_daily_returns": len(returns),
        "total_return": total_return,
        "annualized_return": annual_return,
        "annualized_vol": volatility * np.sqrt(TRADING_DAYS),
        "sharpe": returns.mean() / volatility * np.sqrt(TRADING_DAYS) if volatility > 0 else np.nan,
        "max_observed_drawdown": drawdown,
        "calmar": annual_return / abs(drawdown) if drawdown < 0 else np.nan,
        "avg_daily_turnover": turnover.div(previous.where(previous > 0)).mean(),
        "avg_closed_holding_sessions": holds.mean(),
        "skew": returns.skew(),
        "positive_day_rate": returns.gt(0).mean(),
    }


def summarize_fx(result: FxResult) -> dict[str, dict]:
    """Summarize portfolio, year and pair contributions on the account's USD scale."""
    portfolio = result.portfolio
    equity = portfolio["equity_usd"]
    turnover = portfolio["turnover_usd"]
    units = result.by_pair["units"].unstack("pair")
    holds = _holding_periods(units)
    portfolio_stats = _summary(equity, turnover, holds, result.initial_equity)
    by_year, by_pair = {}, {}
    start = result.initial_equity
    for year, year_equity in equity.groupby(equity.index.year):
        dates = year_equity.index
        stats = _summary(year_equity, turnover.loc[dates], holds[holds.index.year == year], start)
        by_year[str(year)] = stats
        start = year_equity.iloc[-1]
    for pair, ledger in result.by_pair.groupby(level="pair"):
        ledger = ledger.droplevel("pair")
        pair_equity = (result.initial_equity + ledger["observed_pnl_usd"]).where(
            ledger["mark_complete"]
        )
        by_pair[pair] = _summary(
            pair_equity,
            ledger["turnover_usd"],
            _holding_periods(units[[pair]]),
            result.initial_equity,
        )
    return {"portfolio": portfolio_stats, "by_year": by_year, "by_pair": by_pair}
