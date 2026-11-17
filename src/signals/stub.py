"""Minimal stub trend signal used to exercise the Stage 0 toy pipeline."""

from __future__ import annotations

import numpy as np
import pandas as pd


def ma_crossover_stub(
    returns: pd.DataFrame,
    fast_ma: int,
    slow_ma: int,
    vol_span: int,
    forecast_cap: float,
) -> pd.DataFrame:
    """Compute a capped moving-average crossover forecast using data up to day t."""
    price_index = (1.0 + returns).cumprod()
    fast = price_index.ewm(span=fast_ma, min_periods=fast_ma).mean()
    slow = price_index.ewm(span=slow_ma, min_periods=slow_ma).mean()
    daily_vol = returns.ewm(span=vol_span, min_periods=vol_span).std().clip(lower=1e-6)
    vol_scaled_spread = (fast - slow) / (price_index * daily_vol * np.sqrt(slow_ma))
    return vol_scaled_spread.clip(lower=-forecast_cap, upper=forecast_cap).fillna(0.0)
