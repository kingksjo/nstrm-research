"""Chronological FX evaluation splits and paired moving-block uncertainty."""

import numpy as np
import pandas as pd

from src.data.fx_backtest import HOLDOUT_START
from src.engine.fx import TRADING_DAYS


def forward_folds(calendar: pd.DatetimeIndex, test_blocks: list, horizon: int) -> pd.DataFrame:
    """Expand the training history while purging labels that reach a test block."""
    if (
        type(horizon) is not int
        or horizon < 1
        or calendar.empty
        or calendar[-1] >= HOLDOUT_START
        or not calendar.equals(pd.bdate_range(calendar[0], calendar[-1]))
    ):
        raise ValueError("Use a continuous development weekday calendar and a positive horizon.")
    label_end = calendar.to_series().shift(-horizon)
    folds = {}
    previous_end = None
    for start, end in test_blocks:
        start, end = pd.Timestamp(start), pd.Timestamp(end)
        if not calendar[0] < start <= end <= calendar[-1] or end >= HOLDOUT_START:
            raise ValueError("Forward blocks must sit strictly within the development calendar.")
        test = calendar[(calendar >= start) & (calendar <= end)]
        if test.empty or (previous_end is not None and previous_end + pd.offsets.BDay() != test[0]):
            raise ValueError("Forward test blocks must be nonempty, contiguous and chronological.")
        history = calendar[calendar < test[0]]
        train = history[label_end.loc[history] < test[0]]
        if train.empty or len(history) - len(train) != horizon:
            raise ValueError("The fold needs usable training data and a full label embargo.")
        frame = label_end.loc[: test[-1]].to_frame("label_end")
        frame["role"] = "embargo"
        frame.loc[train, "role"] = "train"
        frame.loc[test, "role"] = "test"
        frame["label_eligible"] = frame["role"].eq("train") | (
            frame["role"].eq("test") & frame["label_end"].le(test[-1])
        )
        folds[f"fold_{len(folds) + 1}"] = frame
        previous_end = test[-1]
    if not folds:
        raise ValueError("At least one forward test block is required.")
    return pd.concat(folds, names=["fold", "session_date"])


def annualized_sharpe(returns: pd.DataFrame) -> pd.Series:
    daily_vol = returns.std(ddof=1)
    return np.sqrt(TRADING_DAYS) * returns.mean().div(daily_vol.where(daily_vol > 0))


def paired_sharpe_draws(
    returns: pd.DataFrame, *, draws: int, block: int, seed: int
) -> pd.DataFrame:
    """Sample one block index matrix for every strategy, preserving their date pairing."""
    values = returns.to_numpy(dtype=float, na_value=np.nan)
    length, count = values.shape
    present = np.isfinite(values)
    if (
        length < 2
        or not 1 <= block <= length
        or draws < 1
        or np.isinf(values).any()
        or (present.any(axis=1) != present.all(axis=1)).any()
        or present.all(axis=1).sum() < 2
    ):
        raise ValueError("Bootstrap requires paired returns, complete or missing on each date.")
    rng = np.random.default_rng(seed)
    offsets = np.arange(block)
    blocks_per_draw = (length + block - 1) // block
    scores = np.full((draws, count), np.nan)
    for start in range(0, draws, 256):
        stop = min(start + 256, draws)
        blocks = rng.integers(0, length - block + 1, size=(stop - start, blocks_per_draw))
        indices = (blocks[..., None] + offsets).reshape(stop - start, -1)[:, :length]
        samples = values[indices]
        observed = np.isfinite(samples).sum(axis=1)
        means = np.divide(
            np.nansum(samples, axis=1),
            observed,
            out=np.full_like(observed, np.nan, dtype=float),
            where=observed > 0,
        )
        squaring_errors = np.nansum((samples - means[:, None, :]) ** 2, axis=1)
        variance = np.divide(
            squaring_errors,
            observed - 1,
            out=np.full_like(means, np.nan),
            where=observed > 1,
        )
        scores[start:stop] = np.divide(
            np.sqrt(TRADING_DAYS) * means,
            np.sqrt(variance),
            out=np.full_like(means, np.nan),
            where=variance > 0,
        )
    return pd.DataFrame(scores, columns=returns.columns)
