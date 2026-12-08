from dataclasses import replace

import numpy as np
import pandas as pd
import pytest

from src.data.dukascopy_fx import session_times
from src.data.fx_backtest import TIMING, load_fx_development
from src.engine.fx import FxSettings, run_fx_backtest
from src.evaluation.fx_metrics import summarize_fx


def price_path(marks, london, *, start="2024-03-25", spread=0.0, charge_days=0):
    dates = pd.bdate_range(start, periods=len(marks), name="session_date")
    targets = session_times({**TIMING, "start": str(dates[0].date()), "end": str(dates[-1].date())})
    frame = pd.DataFrame(index=dates)
    for name, mids, offset in (("signal", marks, -1), ("london", london, 1)):
        frame[f"{name}_target_utc"] = pd.to_datetime(
            [row[name] for row in targets.values()], utc=True
        )
        midpoint = pd.Series(mids, index=dates, dtype=float)
        frame[f"{name}_quote_utc"] = (
            frame[f"{name}_target_utc"] + pd.Timedelta(seconds=offset)
        ).where(midpoint.notna())
        frame[f"{name}_bid"] = midpoint - spread / 2
        frame[f"{name}_ask"] = midpoint + spread / 2
    frame["charge_days"] = charge_days
    frame["base_annual_rate"] = 0.02
    frame["quote_annual_rate"] = 0.05
    return frame


def test_eurusd_fills_after_signal_pays_each_side_and_applies_three_day_financing():
    prices = price_path(
        [1.1, 1.22, 1.26, 1.31],
        [1.2, 1.25, 1.3, 1.31],
        spread=0.02,
        charge_days=[0, 1, 3, 0],
    )
    orders = pd.DataFrame({"EURUSD": [1000, np.nan, 0, np.nan]}, index=prices.index)
    settings = FxSettings(commission_bps=2, slippage_bps=1)
    result = run_fx_backtest({"EURUSD": prices}, target_units=orders, settings=settings)
    assert result.fills["units"].tolist() == [1000, -1000]
    assert result.fills["fill_price"].tolist() == pytest.approx([1.21, 1.29])
    assert (result.fills["signal_quote_utc"] < result.fills["fill_utc"]).all()
    assert result.fills["commission_usd"].sum() == pytest.approx(0.50)
    assert result.fills["slippage_usd"].sum() == pytest.approx(0.25)
    pnl = result.portfolio
    financing = -(1220 + 3 * 1260) * 0.04 / 365
    assert pnl["financing_usd"].sum() == pytest.approx(financing)
    assert pnl["price_pnl_usd"].sum() == pytest.approx(100)
    assert pnl["equity_usd"].iloc[-1] == pytest.approx(100_000 + 100 - 20 - 0.75 + financing)
    stress = run_fx_backtest(
        {"EURUSD": prices},
        target_units=orders,
        settings=replace(settings, execution_cost_multiplier=3),
    )
    assert stress.fills["spread_usd"].sum() == pytest.approx(60)
    assert stress.portfolio["financing_usd"].sum() == pytest.approx(financing)


@pytest.mark.parametrize("direction", [1, -1])
def test_usdjpy_constant_units_match_independent_buy_and_hold(direction):
    prices = price_path([98, 110, 120, 130], [100, 110, 120, 130], spread=0.4, charge_days=3)
    orders = pd.DataFrame({"USDJPY": direction * 100}, index=prices.index)
    result = run_fx_backtest(
        {"USDJPY": prices},
        target_units=orders,
        settings=FxSettings(execution_cost_multiplier=0, include_financing=False),
    )
    expected = 100_000 + direction * 100 * (1 - 100 / np.array([100, 110, 120, 130]))
    assert result.portfolio["equity_usd"].to_numpy() == pytest.approx(expected)
    assert result.portfolio["USD_units"].iloc[-1] == direction * 100
    assert result.portfolio["JPY_units"].iloc[-1] == -direction * 10_000


@pytest.mark.parametrize(
    ("pair", "quote", "pnl"),
    [
        ("GBPUSD", "USD", 20.0),
        ("AUDUSD", "USD", 20.0),
        ("USDCAD", "CAD", 100 * (1 - 1.2 / 1.4)),
        ("USDCHF", "CHF", 100 * (1 - 1.2 / 1.4)),
    ],
)
def test_added_pairs_mark_gain_and_exposure_in_the_correct_currency(pair, quote, pnl):
    frame = price_path([1.1, 1.3, 1.4], [1.2, 1.3, 1.4])
    targets = pd.DataFrame({pair: 100.0}, index=frame.index)
    result = run_fx_backtest(
        {pair: frame}, target_units=targets, settings=FxSettings(include_financing=False)
    )
    last = result.portfolio.iloc[-1]
    assert last["observed_pnl_usd"] == pytest.approx(pnl)
    assert last[f"{pair[:3]}_units"] == 100.0
    assert last[f"{quote}_units"] == -120.0


def test_usdjpy_reduction_and_reversal_lock_realized_pnl_in_usd():
    prices = price_path([98, 110, 125, 100], [100, 120, 125, 100])
    orders = pd.DataFrame({"USDJPY": [100, 40, -50, np.nan]}, index=prices.index)
    result = run_fx_backtest(
        {"USDJPY": prices}, target_units=orders, settings=FxSettings(include_financing=False)
    )
    assert result.fills["units"].tolist() == [100, -60, -90]
    realized = 60 * (1 - 100 / 120) + 40 * (1 - 100 / 125)
    short_gain = -50 * (1 - 125 / 100)
    assert result.portfolio["equity_usd"].iloc[-1] == pytest.approx(100_000 + realized + short_gain)


def test_missing_execution_expires_order_and_missing_mark_still_accrues_financing():
    prices = price_path(
        [1.1, 1.22, np.nan, 1.3, 1.31, 1.32],
        [1.2, np.nan, 1.26, 1.3, 1.32, 1.33],
        charge_days=[0, 1, 3, 1, 0, 0],
    )
    orders = pd.DataFrame({"EURUSD": [1000, 0, 0, 0, np.nan, np.nan]}, index=prices.index)
    result = run_fx_backtest({"EURUSD": prices}, target_units=orders)
    ledger = result.by_pair.xs("EURUSD", level="pair")
    assert ledger["units"].tolist() == [0, 1000, 1000, 1000, 0, 0]
    assert ledger["execution_status"].iloc[2] == "missing_quote"
    assert ledger["execution_status"].iloc[3] == "no_order"
    assert ledger["financing_usd"].iloc[2] == pytest.approx(-1220 * 0.04 * 3 / 365)
    assert ledger["stale_financing_notional"].iloc[2]
    assert pd.isna(result.portfolio["equity_usd"].iloc[2])
    assert pd.isna(result.portfolio["net_pnl_usd"].iloc[3])
    assert pd.notna(result.portfolio["equity_usd"].iloc[3])
    assert result.portfolio["equity_usd"].iloc[-1] == pytest.approx(
        100_000 + 100 + ledger["financing_usd"].sum()
    )
    metrics = summarize_fx(result)["portfolio"]
    assert metrics["missing_marks"] == 1
    assert metrics["observed_daily_returns"] == 4
    assert metrics["avg_closed_holding_sessions"] == 3


def test_london_fill_and_signal_cutoffs_follow_dst_and_orders_respect_the_cap():
    eur = price_path([1.0] * 7, [1.0] * 7, spread=0.0002)
    jpy = price_path([100.0] * 7, [100.0] * 7, spread=0.02)
    orders = pd.DataFrame(75_000.0, index=eur.index, columns=["EURUSD", "USDJPY"])
    settings = FxSettings(max_leverage=1.0)
    result = run_fx_backtest({"EURUSD": eur, "USDJPY": jpy}, target_units=orders, settings=settings)
    assert eur["london_target_utc"].iloc[3].hour == 8
    assert eur["london_target_utc"].iloc[4].hour == 7
    assert eur["signal_target_utc"].iloc[4].hour == 21
    assert result.by_pair["execution_status"].eq("partial_fill").any()
    assert result.portfolio["leverage"].max() <= 1.00000001
    eur.loc[eur.index[0], "london_quote_utc"] = eur["signal_quote_utc"].iloc[0]
    with pytest.raises(ValueError, match="invalid london quote"):
        run_fx_backtest({"EURUSD": eur, "USDJPY": jpy}, target_units=orders, settings=settings)


def test_flat_simulation_is_zero_and_deterministic():
    prices = price_path([1.1, 1.2, 1.3, 1.4], [1.1, np.nan, 1.3, 1.4], charge_days=3)
    orders = pd.DataFrame({"EURUSD": 0.0}, index=prices.index)
    result = run_fx_backtest({"EURUSD": prices}, target_units=orders)
    replay = run_fx_backtest({"EURUSD": prices}, target_units=orders)
    assert result.fills.empty
    assert result.portfolio["net_pnl_usd"].eq(0).all()
    pd.testing.assert_frame_equal(result.portfolio, replay.portfolio)
    pd.testing.assert_frame_equal(result.by_pair, replay.by_pair)


def test_development_loader_excludes_future_quotes_embedded_in_pre_holdout_rows(tmp_path):
    quotes, financing = tmp_path / "quotes", tmp_path / "financing"
    quotes.mkdir()
    financing.mkdir()
    prices = price_path([1.1] * 5, [1.2] * 5, start="2024-12-30", charge_days=1)
    for pair in ("EURUSD", "USDJPY"):
        source = prices.copy()
        source.index = pd.Index(prices.index.date, name="session_date", dtype=object)
        source.reset_index().to_parquet(quotes / f"{pair}.parquet", index=False)
        prices.reset_index().to_parquet(financing / f"{pair}.parquet", index=False)
    actual = load_fx_development(quotes, financing, "2024-12-30", "2024-12-31")
    for data in actual.values():
        assert len(data) == 2
        assert data["london_bid"].iloc[0] == 1.2
        assert data[["london_quote_utc", "london_target_utc", "london_bid"]].iloc[1].isna().all()
    with pytest.raises(ValueError, match="development dates"):
        load_fx_development(quotes, financing, "2024-12-30", "2025-01-01")


def test_volatility_target_and_leak_canary_on_synthetic_prices():
    rng = np.random.default_rng(81)
    jumps = rng.normal(0, 0.005, 900)
    mids = np.r_[1.1, 1.1 * np.cumprod(1 + jumps)]
    prices = price_path(mids, mids, start="2018-01-02")
    settings = FxSettings(
        vol_span=25,
        target_vol=0.08,
        include_financing=False,
        execution_cost_multiplier=0,
    )
    always_long = pd.DataFrame({"EURUSD": 1.0}, index=prices.index)
    leaked = pd.DataFrame({"EURUSD": np.r_[np.sign(jumps), np.nan]}, index=prices.index)
    long = run_fx_backtest({"EURUSD": prices}, forecasts=always_long, settings=settings)
    canary = run_fx_backtest({"EURUSD": prices}, forecasts=leaked, settings=settings)
    assert summarize_fx(long)["portfolio"]["annualized_vol"] == pytest.approx(0.08, abs=0.01)
    assert summarize_fx(canary)["portfolio"]["sharpe"] > 10
    assert long.fills["signal_date"].min() == prices.index[settings.vol_span]

    changed = prices.copy()
    changed.loc[prices.index[200] :, ["signal_bid", "signal_ask", "london_bid", "london_ask"]] *= (
        1.3
    )
    replay = run_fx_backtest({"EURUSD": changed}, forecasts=always_long, settings=settings)
    pd.testing.assert_frame_equal(
        long.portfolio.iloc[:200], replay.portfolio.iloc[:200], check_exact=True
    )


def test_random_forecasts_average_near_zero_before_costs_and_negative_after():
    rng = np.random.default_rng(59)
    mids = 1.1 * np.exp(np.cumsum(rng.normal(0, 0.003, 650)))
    prices = price_path(mids, mids, spread=0.0004, start="2018-01-02")
    forecasts = [
        pd.DataFrame({"EURUSD": rng.choice([-1, 1], len(mids))}, index=prices.index)
        for _ in range(10)
    ]
    settings = FxSettings(vol_span=20, include_financing=False)
    averages = []
    for multiplier in (0, 1):
        scores = []
        for forecast in forecasts:
            result = run_fx_backtest(
                {"EURUSD": prices},
                forecasts=forecast,
                settings=replace(settings, execution_cost_multiplier=multiplier),
            )
            scores.append(summarize_fx(result)["portfolio"]["sharpe"])
        averages.append(np.mean(scores))
    assert abs(averages[0]) < 0.4
    assert averages[1] < -0.5
