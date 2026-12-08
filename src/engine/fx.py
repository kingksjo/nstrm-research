"""Daily FX simulation with a shared forecast interface and auditable fills."""

from dataclasses import dataclass

import numpy as np
import pandas as pd

from src.data.fx_backtest import validate_fx_sessions

TRADING_DAYS = 252
EPSILON = 1e-10
CURRENCY_ORDER = ("EUR", "USD", "JPY", "GBP", "AUD", "CAD", "CHF")
FILL_COLUMNS = (
    "pair",
    "signal_date",
    "signal_quote_utc",
    "fill_utc",
    "units",
    "requested_units",
    "midpoint",
    "fill_price",
    "spread_usd",
    "commission_usd",
    "slippage_usd",
    "turnover_usd",
)


@dataclass(frozen=True)
class FxSettings:
    initial_equity: float = 100_000.0
    max_leverage: float = 2.0
    target_vol: float = 0.10
    vol_span: int = 60
    vol_floor: float = 0.01
    execution_cost_multiplier: float = 1.0
    commission_bps: float = 0.0
    slippage_bps: float = 0.0
    annual_financing_markup: float = 0.01
    include_financing: bool = True

    def __post_init__(self):
        positive = (self.initial_equity, self.max_leverage, self.target_vol, self.vol_floor)
        nonnegative = (
            self.execution_cost_multiplier,
            self.commission_bps,
            self.slippage_bps,
            self.annual_financing_markup,
        )
        if not all(np.isfinite(value) and value > 0 for value in positive):
            raise ValueError("FX equity, leverage, volatility target and floor must be positive.")
        if not all(np.isfinite(value) and value >= 0 for value in nonnegative):
            raise ValueError("FX costs and cost multipliers must be finite and nonnegative.")
        if not isinstance(self.vol_span, int) or self.vol_span < 2:
            raise ValueError("FX volatility span must be an integer of at least two sessions.")


@dataclass(frozen=True)
class FxResult:
    fills: pd.DataFrame
    by_pair: pd.DataFrame
    portfolio: pd.DataFrame
    initial_equity: float


@dataclass
class _Position:
    pair: str
    units: float = 0.0
    entry: float = 0.0
    mid: float = 0.0
    unrealized: float = 0.0
    pnl: float = 0.0

    @property
    def usd_per_base(self) -> float:
        return self.mid if self.pair.endswith("USD") else 1.0

    @property
    def usd_per_quote(self) -> float:
        return 1.0 if self.pair.endswith("USD") else 1.0 / self.mid

    def mark(self, mid: float) -> float:
        previous = self.unrealized
        self.mid = mid
        self.unrealized = self.units * (mid - self.entry) * self.usd_per_quote
        change = self.unrealized - previous
        self.pnl += change
        return change

    def resize(self, target: float) -> None:
        """Update cost basis at midpoint. Fill costs are booked separately in USD."""
        if not self.units or self.units * target <= 0:
            self.entry = self.mid
        elif abs(target) > abs(self.units):
            added = abs(target - self.units)
            self.entry = (abs(self.units) * self.entry + added * self.mid) / abs(target)
        self.units = target
        # The closed portion was already marked immediately before the fill.
        self.unrealized = target * (self.mid - self.entry) * self.usd_per_quote


def signal_midpoints(sessions: dict[str, pd.DataFrame]) -> pd.DataFrame:
    """Inputs for forecast generation indexed by the New York signal session."""
    return pd.DataFrame(
        {pair: (frame["signal_bid"] + frame["signal_ask"]) / 2 for pair, frame in sessions.items()}
    )


def _target_fractions(forecasts, midpoints, settings):
    daily_returns = midpoints.pct_change(fill_method=None)
    volatility = (
        daily_returns.ewm(span=settings.vol_span, min_periods=settings.vol_span).std()
        * np.sqrt(TRADING_DAYS)
    ).clip(lower=settings.vol_floor)
    weights = forecasts.div(volatility) * (settings.target_vol / len(midpoints.columns))
    gross = weights.abs().sum(axis=1)
    return weights.div(gross.div(settings.max_leverage).clip(lower=1), axis=0)


def _cap_target(state, requested, positions, settings, cost_fraction):
    other_notional = sum(
        abs(position.units) * position.usd_per_base
        for pair, position in positions.items()
        if pair != state.pair
    )
    equity = settings.initial_equity + sum(position.pnl for position in positions.values())
    room = (settings.max_leverage * equity - other_notional) / state.usd_per_base
    signed_existing = state.units * np.sign(requested)
    fee_buffer = settings.max_leverage * cost_fraction
    # Increasing to size q costs fees on q minus the existing same-side units.
    # For a reversal, the existing units add to the quantity traded.
    affordable = (room + fee_buffer * signed_existing) / (1 + fee_buffer)
    # Allow reductions when a price move has already pushed exposure above the cap.
    return np.copysign(min(abs(requested), max(affordable, signed_existing, 0)), requested)


def run_fx_backtest(
    sessions: dict[str, pd.DataFrame],
    *,
    forecasts: pd.DataFrame | None = None,
    target_units: pd.DataFrame | None = None,
    settings: FxSettings = FxSettings(),
) -> FxResult:
    """Simulate cutoff forecasts in [-1, 1] or fixed-unit orders for control runs.

    A missing forecast means no instruction. Zero requests an exit. Forecasts must
    be available by their indexed cutoff. Orders expire after their next London window.
    """
    validate_fx_sessions(sessions)
    if (forecasts is None) == (target_units is None):
        raise ValueError("Provide either cutoff forecasts or fixed target units.")
    midpoints = signal_midpoints(sessions)
    orders = forecasts if forecasts is not None else target_units
    if (
        not orders.index.equals(midpoints.index)
        or not orders.columns.is_unique
        or set(orders.columns) != set(midpoints.columns)
        or np.isinf(orders.to_numpy(dtype=float, na_value=np.nan)).any()
    ):
        raise ValueError("Orders must align with the session calendar and pair columns.")
    if forecasts is not None and (forecasts.abs() > 1).any().any():
        raise ValueError("FX forecasts must be between -1 and 1.")
    orders = orders.mask(midpoints.isna())
    if forecasts is not None:
        orders = _target_fractions(orders, midpoints, settings)

    pairs, dates = sorted(sessions), midpoints.index
    active_currencies = {currency for pair in pairs for currency in (pair[:3], pair[3:])}
    # The pilot ledger always included EUR, USD and JPY, even for single-pair controls.
    currencies = [
        currency
        for currency in CURRENCY_ORDER
        if currency in CURRENCY_ORDER[:3] or currency in active_currencies
    ]
    rows = {pair: list(sessions[pair].itertuples()) for pair in pairs}
    positions = {pair: _Position(pair) for pair in pairs}
    pending = {}
    fills, daily = [], []

    for i, day in enumerate(dates):
        cash = {
            pair: dict(
                price_pnl_usd=0.0,
                spread_usd=0.0,
                commission_usd=0.0,
                slippage_usd=0.0,
                financing_usd=0.0,
                turnover_usd=0.0,
                execution_status="missing_quote" if pair in pending else "no_order",
            )
            for pair in pairs
        }
        if i:
            # Execution fields belong to the previous signal row. A valid quote
            # also updates the held position's value when there is no order.
            london = {pair: rows[pair][i - 1] for pair in pairs}
            valid = (pair for pair in pairs if pd.notna(london[pair].london_quote_utc))
            for pair in sorted(valid, key=lambda pair: london[pair].london_quote_utc):
                state, quote = positions[pair], london[pair]
                mid = (quote.london_bid + quote.london_ask) / 2
                cash[pair]["price_pnl_usd"] += state.mark(mid)
                if pair not in pending:
                    continue
                requested = pending[pair]
                half_spread = (quote.london_ask - quote.london_bid) / 2
                cost_fraction = settings.execution_cost_multiplier * (
                    half_spread / mid + (settings.commission_bps + settings.slippage_bps) / 10_000
                )
                target = _cap_target(state, requested, positions, settings, cost_fraction)
                change = target - state.units
                limited = abs(target - requested) > EPSILON
                if abs(change) <= EPSILON:
                    cash[pair]["execution_status"] = "leverage_blocked" if limited else "unchanged"
                    continue
                # 1x uses the displayed bid/ask. At 0x, the fill is at midpoint.
                adjustment = np.copysign(half_spread * settings.execution_cost_multiplier, change)
                if mid + adjustment <= 0:
                    raise ValueError("Cost stress implies a nonpositive fill price.")
                turnover = abs(change) * state.usd_per_base
                spread = abs(change * adjustment) * state.usd_per_quote
                bps_value = turnover * settings.execution_cost_multiplier / 10_000
                commission, slippage = (
                    bps_value * settings.commission_bps,
                    (bps_value * settings.slippage_bps),
                )
                state.resize(target)
                state.pnl -= spread + commission + slippage
                costs = dict(
                    spread_usd=spread,
                    commission_usd=commission,
                    slippage_usd=slippage,
                    turnover_usd=turnover,
                )
                cash[pair].update(costs, execution_status="partial_fill" if limited else "filled")
                fills.append(
                    dict(
                        pair=pair,
                        signal_date=dates[i - 1],
                        signal_quote_utc=quote.signal_quote_utc,
                        fill_utc=quote.london_quote_utc,
                        units=change,
                        requested_units=requested,
                        midpoint=mid,
                        fill_price=mid + adjustment,
                        **costs,
                    )
                )

        for pair in pairs:
            state, row = positions[pair], rows[pair][i]
            mid = midpoints.at[day, pair]
            complete = pd.notna(mid) or state.units == 0
            if pd.notna(mid):
                cash[pair]["price_pnl_usd"] += state.mark(mid)
            financing = 0.0
            if settings.include_financing and state.units and row.charge_days:
                rate = np.sign(state.units) * (row.base_annual_rate - row.quote_annual_rate)
                rate -= settings.annual_financing_markup
                financing = abs(state.units) * state.usd_per_base * rate * row.charge_days / 365
                state.pnl += financing
            pnl = cash[pair]
            pnl["financing_usd"] = financing
            exposure = dict.fromkeys(currencies, 0.0)
            exposure[pair[:3]] = state.units
            exposure[pair[3:]] = -state.units * state.entry
            daily.append(
                dict(
                    session_date=day,
                    pair=pair,
                    **pnl,
                    units=state.units,
                    gross_notional_usd=abs(state.units) * state.usd_per_base,
                    **{f"{currency}_units": units for currency, units in exposure.items()},
                    charge_days=row.charge_days,
                    mark_complete=complete,
                    stale_financing_notional=bool(
                        pair.endswith("USD") and financing and not complete
                    ),
                    observed_pnl_usd=state.pnl,
                )
            )

        equity = settings.initial_equity + sum(state.pnl for state in positions.values())
        pending = {}
        for pair in pairs:
            requested = orders.at[day, pair]
            if pd.notna(requested) and i + 1 < len(dates):
                pending[pair] = (
                    requested
                    if forecasts is None
                    else requested * max(equity, 0.0) / positions[pair].usd_per_base
                )

    by_pair = pd.DataFrame(daily).set_index(["session_date", "pair"])
    # Keep the ledger's catch-up price change, but do not report it as a
    # single-session net P&L when a previous close was unobservable.
    prior_pair_mark = by_pair.groupby(level="pair")["mark_complete"].shift(fill_value=True)
    by_pair["net_pnl_usd"] = (
        by_pair["price_pnl_usd"]
        + by_pair["financing_usd"]
        - by_pair[["spread_usd", "commission_usd", "slippage_usd"]].sum(axis=1)
    ).where(by_pair["mark_complete"] & prior_pair_mark)
    summed = [
        "price_pnl_usd",
        "spread_usd",
        "commission_usd",
        "slippage_usd",
        "financing_usd",
        "turnover_usd",
        "gross_notional_usd",
        *(f"{currency}_units" for currency in currencies),
        "observed_pnl_usd",
    ]
    grouped = by_pair.groupby(level="session_date")
    portfolio = grouped[summed].sum()
    portfolio["mark_complete"] = grouped["mark_complete"].all()
    portfolio["equity_usd"] = (settings.initial_equity + portfolio["observed_pnl_usd"]).where(
        portfolio["mark_complete"]
    )
    portfolio["net_pnl_usd"] = grouped["net_pnl_usd"].sum(min_count=len(pairs))
    portfolio["leverage"] = (portfolio["gross_notional_usd"] / portfolio["equity_usd"]).where(
        portfolio["equity_usd"] > 0
    )
    return FxResult(
        pd.DataFrame(fills, columns=FILL_COLUMNS), by_pair, portfolio, settings.initial_equity
    )
