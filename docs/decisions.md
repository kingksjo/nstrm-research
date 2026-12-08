# Research Decisions

Record choices here **before** looking at results (per [systematic-trading-research-plan.md](../systematic-trading-research-plan.md)).

## FX-first scope

- Run the first baseline and ML comparison on daily FX.
- Start with EUR/USD and USD/JPY and a one-month ingestion sample.
- Add GBP/USD, AUD/USD, USD/CAD and USD/CHF after the two-pair baseline works
  end to end and before Stage 6. Rerun the frozen baseline and cost assumptions
  on the expanded evaluation universe before fitting an ML model. The pairs
  share USD exposure, so evaluate uncertainty by resampling dates across pairs
  together.
- Keep the EIA pilot as engineering test data. Revisit the full commodity
  universe in Stage 7.

## Decisions to record before the FX backtest

| Decision | Current choice | Status |
| --- | --- | --- |
| Quote source and cutoff | Use HistData's monthly tick archives for bid and ask quotes. Use 5 p.m. New York time and retain UTC timestamps. Keep Dukascopy as a spot-check source. | Common coverage checked for 2023–2025. See the dates below. |
| Overnight financing | Use the rate-differential proxy below with pair-specific calendar charge days. Use OANDA US historical rates to check the proxy where available. | Charge days matched all 92 OANDA observations checked. BIS rate estimates cover the candidate 2023–2025 history. |
| Development and locked test dates | Develop on August 2023 through December 2024. Reserve 2025 for the locked test. | The Stage 2 loader enforces the split on session dates and execution quote timestamps. |
| Execution and quote handling | Use the first valid quote within five minutes of 08:00 London time on the next London weekday. Friday's signal targets Monday. Use bid for sales and ask for buys. | Validated in Stage 1. Stage 2 uses USD as the account currency. |
| Baseline and risk | Candidate signal is the direction of the trailing 20-session midpoint move. | Confirm lookback, rebalance schedule, risk target, and leverage cap before scoring. |
| FX cost assumptions | Use observed spreads and signed financing. Commission and slippage are configurable and set to zero in the Stage 2 control. | Freeze the baseline's commission, slippage and risk settings before strategy scoring. |
| ML target and folds | Initial candidate is the sign of the next five sessions' midpoint move. Use chronological training and test blocks. | Confirm label timestamps, horizon, and fold dates before training. |

## Stage 1 quote and funding checks

- Sample October 2024 by New York signal date. This covers the weeks before
  and after London's autumn clock change. Use the last valid signal quote in
  the five minutes through 17:00 New York. Store the signal and fill quote times
  in UTC. If either window is empty, leave that quote missing and report the
  date. A signal with either quote missing is ineligible for a fill.
- Compare the London fill spread with the signal spread and with the first
  quote in the 17:30–17:35 New York window. Compare the New York alternative
  only Monday through Thursday when that evening session is scheduled. Report
  gaps and matched median and 95th-percentile spreads in pips. Use the quotes
  to verify the convention before freezing it, ahead of any return comparisons.
- Check [OANDA US historical financing](https://www.oanda.com/us-en/trading/financing-fees/)
  for date span, long and short rates and the number of charge days. Quotes can
  be validated independently of funding availability.
- If the history check fails, use daily short-term rates for both currencies
  where available. Use the [BIS daily policy-rate series](https://data.bis.org/topics/CBPOL)
  as a common fallback. Use the latest BIS observation from an earlier date.
  This one-date lag is the availability assumption for the proxy.
  For a long pair use base rate minus quote rate, and reverse the differential
  for a short pair. Subtract the same markup on either side. Start with a
  provisional 1 percentage point per year, from OANDA US's published average
  fee for these pairs, and test 0.5 and 2 percentage points. Multiply by
  verified pair-specific charge days divided by 365. Label this as estimated
  financing and compare with broker rates on any verified overlap.
- Compute charge days as the shift between the current and next weekday's
  T+2 settlement dates in calendar days. Use TARGET or Bank of Japan holidays
  for the non-USD leg. An intervening USD holiday can count towards T+2, while
  settlement itself requires both currencies to be open. Handle any position
  held through the New York cutoff independently of whether that day has a
  valid quote. [EBS spot value-date rules](https://www.cmegroup.com/content/dam/cmegroup/documents/ebs_value-date-calendar.pdf) · [OANDA US financing](https://www.oanda.com/us-en/trading/financing-fees/)

## Stage 2 simulator rules

- A forecast ranges from −1 (full short) to +1 (full long). Zero requests an
  exit. A missing forecast or cutoff quote issues no order. A pending order
  expires if the next London quote is missing, leaving the position as held.
- The simulator estimates volatility from past adjacent valid cutoff prices.
  The control configuration sets a 60-session span, 1% annual volatility floor,
  10% annual risk target shared across the pairs, and a 2× gross leverage cap.
  The engine checks the cap again before each fill using the latest available
  marks and execution costs. Market moves can change leverage between fills.
- USD/JPY open gains and losses are marked in USD using the current USD/JPY
  midpoint. Reducing a position realizes that portion in USD at the fill's
  midpoint for attribution. The ledger books the difference from the fill
  price as spread cost. Commissions and slippage are separate.
- An open position with a missing cutoff mark leaves the session's equity
  blank. Financing still accrues. For EUR/USD, it uses the latest observed
  USD value of the position and flags this estimate. The next valid mark
  captures the intervening price move. Daily volatility and Sharpe use pairs
  of adjacent observed equity values. A catch-up move spanning a missing mark
  still affects equity, with single-session net P&L left blank. Total return
  uses observed endpoints and drawdown uses the observed curve.
- An execution-cost multiplier of 1 uses the quoted bid or ask. At 0 it
  uses midpoint and removes commission and slippage. At 2 or 3 it scales
  those costs and the distance from midpoint. Financing has its own settings.

## Stage 5 Pre-Registered ML Decision Rule

*Working rule. Finalize confidence level, block length, consistency thresholds, and the holdout criterion in git before training in Stage 6.*

Adopt an ML variant only if all four conditions hold.

1. The paired block-bootstrap confidence interval for the candidate's net Sharpe minus the baseline's lies entirely above zero.
2. The improvement is positive across most test years and pairs and withstands a check for dependence on a single pair or year.
3. The improvement survives doubled execution costs under the documented financing assumptions.
4. The chosen variant meets the published requirement on the locked test period, evaluated once alongside the frozen baseline.
