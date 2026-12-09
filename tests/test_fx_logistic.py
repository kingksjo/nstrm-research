"""Regression coverage for label purging and cutoff-time FX model inference."""

import numpy as np
import pandas as pd
import pytest

from src.evaluation.fx_protocol import forward_folds

pytest.importorskip("sklearn", reason="Stage 6 requires requirements/ml.txt")

from src.models.fx_logistic import (  # noqa: E402
    fold_panel,
    forecasts_from_probabilities,
    logistic_panel,
    walk_forward_logistic,
)

SETTINGS = {
    "return_windows": [1, 5, 20],
    "vol_windows": [5, 20],
    "vol_min_observations": [4, 15],
    "seed": 2,
    "C": 1.0,
    "full_size_probability_distance": 0.20,
    "forecast_alpha": 0.50,
}


def test_predictions_and_scalers_ignore_quotes_later_than_the_cutoff():
    dates = pd.bdate_range("2024-01-01", periods=100, name="session_date")
    rng = np.random.default_rng(14)
    mid = pd.DataFrame(
        100 + rng.normal(size=(100, 2)).cumsum(axis=0), index=dates, columns=["EURUSD", "USDJPY"]
    )
    cutoff = dates[73]
    blocks = [(dates[70], dates[-1])]
    folds = forward_folds(dates, blocks, 5)

    def fit(prices):
        panel = logistic_panel(prices, SETTINGS, 5)
        rows = fold_panel(panel, folds)
        fits = walk_forward_logistic(rows, panel.columns.drop("target").tolist(), SETTINGS)
        return rows, fits

    rows, (predicted, stats) = fit(mid)
    changed = mid.copy()
    changed.loc[changed.index > cutoff] *= 2
    _, (perturbed, new_stats) = fit(changed)
    history = predicted.index.get_level_values("session_date") <= cutoff
    pd.testing.assert_series_equal(
        predicted.loc[history, "probability_up"], perturbed.loc[history, "probability_up"]
    )
    assert stats == new_stats
    assert rows.loc[rows["used_for_fit"], "label_end"].max() < dates[70]
    assert rows.loc[rows["role"].eq("embargo"), "target"].isna().all()
    last = predicted.loc[("fold_1", dates[-1], "EURUSD")]
    assert pd.isna(last["target"])
    assert pd.notna(last["probability_up"])


def test_forecast_smoother_leaves_gaps_as_no_instruction():
    probabilities = pd.DataFrame({"EURUSD": [0.50, 0.90, np.nan, 0.10, 0.50]})
    forecast = forecasts_from_probabilities(probabilities, SETTINGS)
    np.testing.assert_allclose(forecast["EURUSD"], [0.0, 0.5, np.nan, -0.25, -0.125])
