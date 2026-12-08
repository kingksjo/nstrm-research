"""Causal two-point trend forecast at a New York session cutoff."""

import numpy as np
import pandas as pd


def fx_trend(midpoints: pd.DataFrame, lookback_sessions: int) -> pd.DataFrame:
    """Compare with the midpoint exactly lookback_sessions rows earlier.

    The input retains every scheduled weekday. A missing endpoint stays
    missing, so a gap neither creates a flat forecast nor shifts the window.
    """
    if type(lookback_sessions) is not int or lookback_sessions < 1:
        raise ValueError("Trend lookback must be a positive number of sessions.")
    return np.sign(midpoints - midpoints.shift(lookback_sessions))
