from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import yaml

from src.fx_benchmarks import common_return_dates, passive_targets, persistent_forecasts


def midpoints():
    dates = pd.bdate_range("2024-01-02", periods=6)
    return pd.DataFrame(
        {"EURUSD": [1.1, 1.0, 1.2, np.nan, 1.4, 1.3], "USDJPY": [140, 150, 145, 141, 143, 142]},
        index=dates,
    )


def test_default_benchmark_config_loads_random_reference():
    config = yaml.safe_load(Path("config/fx_stage4.yaml").read_text(encoding="utf-8"))
    assert config["random_reference"]["trials"] == 500


def test_passive_basket_uses_fixed_units_from_first_signal():
    mids = midpoints()
    targets = passive_targets(mids, mids.index[1], 100_000, {"EURUSD": 0.5, "USDJPY": 0.5})
    assert targets.iloc[0].isna().all()
    assert targets.iloc[1:].eq(50_000).all().all()
    with pytest.raises(ValueError, match="cutoff needs quotes"):
        passive_targets(mids, mids.index[3], 100_000, {"EURUSD": 0.5, "USDJPY": 0.5})


def test_comparison_excludes_warmup_and_both_sides_of_quote_gaps():
    mids = midpoints()
    observed = common_return_dates(mids, mids.index[1])
    assert observed.tolist() == [False, False, True, False, False, True]


def test_seeded_random_paths_preserve_calendar_and_ignore_price_levels():
    mids = midpoints()
    first = mids.index[1]
    draw = persistent_forecasts(mids, first, seed=422, trial=12, direction_sessions=3)
    replay = persistent_forecasts(mids * 2, first, seed=422, trial=12, direction_sessions=3)
    pd.testing.assert_frame_equal(draw, replay)
    assert draw.index.equals(mids.index)
    assert draw.iloc[0].isna().all()
    assert pd.isna(draw.at[mids.index[3], "EURUSD"])
    assert set(draw.stack().dropna()) <= {-1, 1}
