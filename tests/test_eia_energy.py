from datetime import date

import pandas as pd
import pytest

from src.data.eia_energy import HistoryTable, build_daily, expiry_index


def test_eia_parser_keeps_development_prices_and_ignores_holdout_cells():
    parser = HistoryTable(date(2022, 12, 30), date(2022, 12, 31))
    parser.feed(
        "<table><tr><td>2022 Dec-26 to Dec-30</td><td>1</td><td>2</td>"
        "<td>3</td><td>4</td><td>-5</td></tr>"
        "<tr><td>2023 Jan- 2 to Jan- 6</td><td>6</td><td>7</td>"
        "<td>8</td><td>9</td><td>10</td></tr></table>"
    )
    assert parser.prices == {date(2022, 12, 30): -5.0}


def test_expiry_rules_use_observed_sessions_and_handle_wti_weekend_anchor():
    sessions = list(pd.bdate_range("2020-04-01", "2020-04-30").date)
    april = date(2020, 4, 1)
    assert sessions[expiry_index("wti", april, sessions)] == date(2020, 4, 21)
    assert sessions[expiry_index("third_session_before_delivery", april, sessions)] == date(
        2020, 4, 28
    )
    assert sessions[expiry_index("last_session_before_delivery", april, sessions)] == date(
        2020, 4, 30
    )


def test_roll_marks_the_held_contract_and_preserves_negative_price_change():
    days = list(pd.bdate_range("2020-04-17", "2020-04-30").date)
    quotes = pd.DataFrame(30.0, index=days, columns=[1, 2, 3, 4])
    quotes.loc[date(2020, 4, 17), 1] = 18.27
    quotes.loc[date(2020, 4, 20), [1, 2]] = [-37.63, 20.43]
    quotes.loc[date(2020, 4, 21), [1, 2]] = [10.01, 11.57]
    quotes.loc[date(2020, 4, 22), 1] = 13.78

    daily = build_daily(quotes, {"expiry_rule": "wti", "percentage_price_floor": 1.0}, 1)
    roll = daily.loc[date(2020, 4, 20)]
    assert roll.roll_at_close
    assert roll.held_month == date(2020, 5, 1)
    assert roll.selected_month == date(2020, 6, 1)
    assert roll.next_month == date(2020, 7, 1)
    assert roll.price_change == pytest.approx(-55.90)
    assert pd.isna(roll["return"])
    assert daily.loc[date(2020, 4, 21), "price_change"] == pytest.approx(11.57 - 20.43)
    assert daily.loc[date(2020, 4, 22), "price_change"] == pytest.approx(13.78 - 11.57)
