from datetime import date

import pandas as pd
import pytest

from src.data.fx_financing import bis_rates, charge_days


@pytest.mark.parametrize(
    ("trade", "eurusd_days", "usdjpy_days"),
    [
        ("2025-12-17", 3, 3),  # Ordinary Wednesday
        ("2025-12-20", 0, 0),  # Saturday
        ("2025-12-22", 5, 2),  # USD Christmas and EUR closure on December 26
        ("2025-12-23", 1, 0),
        ("2025-12-26", 1, 6),  # Japan's year-end bank closures
        ("2026-11-23", 2, 2),  # USD Thanksgiving shifts the settlement date
        ("2026-11-24", 0, 0),
    ],
)
def test_charge_days_match_oanda_holiday_examples(trade, eurusd_days, usdjpy_days):
    holidays = {
        "US": {date(2025, 12, 25), date(2026, 1, 1), date(2026, 11, 26)},
        "XM": {date(2025, 12, 25), date(2025, 12, 26), date(2026, 1, 1)},
        "JP": {date(2025, 12, 31), *(date(2026, 1, day) for day in range(1, 4))},
    }
    day = date.fromisoformat(trade)
    assert charge_days(day, "EURUSD", holidays) == eurusd_days
    assert charge_days(day, "USDJPY", holidays) == usdjpy_days


def test_bis_rate_changes_are_not_used_on_the_observation_date(tmp_path):
    def series(area):
        return (
            f'<Series REF_AREA="{area}">'
            '<Obs TIME_PERIOD="2025-09-16" OBS_VALUE="4" OBS_STATUS="A"/>'
            '<Obs TIME_PERIOD="2025-09-17" OBS_VALUE="3.75" OBS_STATUS="A"/>'
            '<Obs TIME_PERIOD="2025-09-18" OBS_VALUE="NaN" OBS_STATUS="M"/>'
            "</Series>"
        )

    source = tmp_path / "bis.xml"
    source.write_text(f"<Data>{series('US')}{series('JP')}{series('XM')}</Data>", encoding="utf-8")
    sessions = pd.bdate_range("2025-09-17", "2025-09-19")
    rates = bis_rates(source, sessions)
    assert rates["US"].tolist() == [0.04, 0.0375, 0.0375]


def test_canadian_dollar_pair_rolls_three_days_on_thursday_and_handles_the_holiday_shift():
    holidays = {"US": {date(2026, 11, 26)}, "CA": set()}
    assert charge_days(date(2025, 12, 17), "USDCAD", holidays) == 1
    assert charge_days(date(2025, 12, 18), "USDCAD", holidays) == 3
    assert charge_days(date(2026, 11, 24), "USDCAD", holidays) == 2
    assert charge_days(date(2026, 11, 25), "USDCAD", holidays) == 0
    civic = {"US": set(), "CA": {date(2026, 8, 3)}}
    assert charge_days(date(2026, 7, 30), "USDCAD", civic) == 4
    assert charge_days(date(2026, 7, 31), "USDCAD", civic) == 0
