"""Synthetic daily return generator for Stage 0 smoke tests."""

from __future__ import annotations

import numpy as np
import pandas as pd

TRADING_DAYS_PER_YEAR = 252


def generate_synthetic_returns(
    markets: list[str],
    start: str,
    end: str,
    seed: int,
    annual_drift: float = 0.02,
    annual_vol: float = 0.15,
) -> pd.DataFrame:
    """Generate deterministic Gaussian daily returns on business days for a market list."""
    dates = pd.bdate_range(start=start, end=end, name="date")
    rng = np.random.default_rng(seed)

    daily_mean = annual_drift / TRADING_DAYS_PER_YEAR
    daily_std = annual_vol / np.sqrt(TRADING_DAYS_PER_YEAR)
    draws = rng.normal(loc=daily_mean, scale=daily_std, size=(len(dates), len(markets)))
    return pd.DataFrame(draws, index=dates, columns=markets, dtype=float)
