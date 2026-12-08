import numpy as np
import pandas as pd
import pytest

from src.evaluation.fx_protocol import forward_folds, paired_sharpe_draws
from src.fx_evaluate import _fold_review


def test_forward_folds_purge_training_labels_and_the_test_boundary():
    dates = pd.bdate_range("2024-01-02", "2024-05-31", name="session_date")
    blocks = [["2024-04-01", "2024-04-30"], ["2024-05-01", "2024-05-31"]]
    folds = forward_folds(dates, blocks, horizon=5)
    for _, frame in folds.groupby(level="fold"):
        scores = frame.loc[frame["role"].eq("test")]
        train = frame.loc[frame["role"].eq("train")]
        assert len(frame.loc[frame["role"].eq("embargo")]) == 5
        assert train["label_end"].max() < scores.index.get_level_values("session_date").min()
        assert not scores["label_eligible"].iloc[-5:].any()
    assert len(folds.loc["fold_2"].query('role == "train"')) > len(
        folds.loc["fold_1"].query('role == "train"')
    )
    with pytest.raises(ValueError, match="development calendar"):
        forward_folds(dates, [["2024-04-01", "2025-01-02"]], horizon=5)


def test_fold_review_filters_missing_and_tied_label_endpoints():
    dates = pd.bdate_range("2024-01-02", "2024-05-31", name="session_date")
    midpoints = pd.DataFrame({"EURUSD": np.arange(len(dates), dtype=float)}, index=dates)
    midpoints.loc["2024-04-01"] = np.nan
    midpoints.loc["2024-04-02"] = midpoints.loc["2024-04-09"].item()
    returns = midpoints.pct_change().fillna(0)
    folds, summary = _fold_review(
        midpoints,
        returns,
        {"label_horizon_sessions": 5, "test_blocks": [["2024-04-01", "2024-04-30"]]},
    )
    assert summary["fold_1"]["purged"] == 5
    assert not folds.loc[("fold_1", "2024-04-01"), "EURUSD_label_eligible"]
    assert not folds.loc[("fold_1", "2024-04-02"), "EURUSD_label_eligible"]
    assert folds.loc[("fold_1", "2024-04-03"), "EURUSD_label_eligible"]


def test_block_resamples_pair_dates_and_reproduce_exactly():
    rng = np.random.default_rng(82)
    returns = pd.DataFrame({"one": rng.normal(0.001, 0.01, 70)})
    returns["two"] = returns["one"]
    returns.iloc[[3, 18]] = np.nan
    params = {"draws": 300, "block": 8, "seed": 7}
    sample = paired_sharpe_draws(returns, **params)
    pd.testing.assert_frame_equal(sample, paired_sharpe_draws(returns, **params))
    np.testing.assert_array_equal(sample["one"], sample["two"])
    assert sample.notna().all().all() and sample["one"].nunique() > 1
    returns.iloc[20, 1] = np.nan
    with pytest.raises(ValueError, match="paired returns"):
        paired_sharpe_draws(returns, **params)
