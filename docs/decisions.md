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
| Baseline and risk | Compare cutoff midpoints 20 sessions apart with daily rebalancing. Use the Stage 2 volatility sizing and 2× gross cap. | Frozen in the Stage 3 protocol below. |
| FX cost assumptions | Both sides of the observed spread, a 0.2 bp slippage allowance per traded side, zero separate commission, and estimated signed overnight financing. | Frozen in the Stage 3 protocol below. |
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

## Stage 3 development baseline

- The frozen configuration is [fx_stage3.yaml](../config/fx_stage3.yaml).
  Use the sign of the current 5 p.m. New York midpoint minus the midpoint
  exactly 20 scheduled weekday rows earlier. A missing endpoint leaves the
  signal missing. Zero is an explicit flat target. Re-evaluate each weekday
  and let the next eligible London quote execute any resize. Keep all
  weekdays in the ledger, including the initial warm-up.
- Use a USD 100,000 starting account, equal shares of a 10% annual risk
  budget, a 60-observation exponentially weighted volatility estimate with a
  1% floor, and a 2× gross cap. Volatility uses adjacent valid daily
  midpoints available by the cutoff. Keep the plain rule without a position
  buffer for the first score.
- Use observed spreads at 1×, a fixed 0.2 basis point slippage allowance
  per side of traded notional, and zero separate commission as the
  spread-based account convention. The allowance is a research assumption.
  The financing proxy uses the 1 percentage point annual markup.
- Run 0×, 2× and 3× execution-cost checks with financing enabled. At 1×
  execution costs, vary the financing markup to 0.5 and 2 percentage
  points. Run a one-session signal-delay diagnostic at the base settings.
  Retain every result. The primary scenario is fixed independent of the
  sensitivities. Record the full date range including warm-up, scores,
  executions and missing marks. Value any remaining positions at the final
  eligible cutoff midpoint. Exit costs beyond the window are outside this run.
- Use the audited August 2023 through December 2024 data, with the 2025
  holdout enforced for both signal dates and execution quotes. The end-of-day
  model includes estimated financing from the previously available rate
  observation. Daily Sharpe uses adjacent valid equity observations.

## Stage 4 development benchmarks

- Replay the original Stage 3 strategy and verify its recorded portfolio
  fingerprint. Use the same date guard, quotes, financing and 1× execution
  costs. Start benchmark orders on the October 24, 2023 cutoff, the first
  decision that led to fills in the frozen baseline. The passive references
  hold EUR/USD, USD/JPY, or equal initial USD notionals of both. Passive gross
  exposure starts at one times capital. The basket keeps its initial units
  and may drift from equal weight. Cash earns zero in this comparison and
  represents the zero-return or no-position reference.
- Predefine 500 seeded, independent random direction paths across pairs.
  Each path starts with equal odds of a long or short and independently
  switches direction with probability 1/13 per scheduled session. The
  expected direction duration approximately matches the frozen baseline's
  12.9-session average closed holding period. Use the same risk sizing as
  the trend rule. A missing quote follows the normal simulator rules.
- Compare daily volatility, Sharpe and return correlations on matching
  active dates whose current and preceding cutoff quotes are both present
  for both pairs. Show each portfolio's full endpoint return and reconcile
  its recorded costs. Compare the baseline Sharpe with the distribution of
  the predefined random runs. This is a development diagnostic. Formal
  uncertainty estimates belong to Stage 5.
- Record the seed for each path, all trial outcomes and daily equity. Keep
  the 2025 holdout locked. The protocol is in
  [fx_stage4.yaml](../config/fx_stage4.yaml).

## Stage 5 Pre-Registered ML Decision Rule

The exact settings are in [fx_stage5.yaml](../config/fx_stage5.yaml). With
17 months of development history, use expanding training windows and three
forward blocks in April–June, July–September and October–December 2024.
Use chronological validation inside training windows. A training label
must be known before the test block starts. Purge the five preceding
scheduled weekdays from training signals. For label-based fold diagnostics,
keep test labels whose endpoints stay in the test block. Trading scores
use all eligible trades in each block. The Stage 5 dry run scores the
already-frozen trend rule and passive references.

Define the logistic target as whether the cutoff midpoint rises between
session t and t+5 scheduled weekdays. Drop ties and missing endpoints.
Fit transforms only on that fold's permitted training rows. Use the
Stage 2 trade engine and the Stage 3 execution and funding rules for every
candidate and comparator. Freeze probability-to-position mapping and
feature availability before candidate scoring.

Use a paired moving-block bootstrap on the common daily-return calendar.
Draw 10,000 samples of contiguous 20-weekday blocks with replacement and
use the same dates for all compared strategies. Leave missing daily
returns missing. Report 95% percentile intervals and repeat at block
lengths of 40 and 60 weekdays as sensitivity checks.
For the volatility breakdown, use the prior day's two-pair average rolling
volatility over 20 weekdays with at least 15 valid daily moves per pair.
Freeze the dividing point at its median during the first permitted training
window and apply it to the forward dates.

Adopt a candidate only if all four conditions hold.

1. On the pooled forward blocks, the candidate's net Sharpe exceeds the
   frozen trend rule by at least 0.10. The paired 20-session one-sided
   lower bound at the 0.05/8 tail quantile must be positive. Cap the
   family at eight distinct scored ML variants, including feature
   selections, model settings and seed choices used to select a variant.
   Log each variant. Exact replays and pre-specified diagnostics count
   separately from candidate selection.
2. The candidate's lift is positive in at least two of three forward
   blocks and at least four of six pairs. The portfolio lift remains
   positive when each pair's booked P&L is removed in turn, with the
   original allocation of the other pairs retained.
3. Net Sharpe lift stays positive with doubled execution costs and the
   same financing assumptions.
4. After selection and freezing, the chosen candidate exceeds the
   frozen trend rule by at least 0.10 net Sharpe on the single 2025
   evaluation. Use matched dates and confirm six-pair data coverage and
   eligibility before running that evaluation.

## Stage 6 First Logistic Candidate

Freeze [fx_stage6_logistic.yaml](../config/fx_stage6_logistic.yaml) before
scoring. Use one pooled logistic regression with the default L2 penalty,
`C=1`, a fold-local standard scaler, and no hyperparameter search or pair
identifiers. Inputs are 1-, 5- and 20-session midpoint returns, 20-session
daily volatility and the 5-to-20-session daily volatility ratio. Use
scheduled weekdays and no forward fill. Rolling sample standard deviations
require 4 of 5 and 15 of 20 valid adjacent returns. Keep rows with all five
features. Eligible test targets are used only for prediction diagnostics.

Trade `clip((p - 0.50) / 0.20, -1, 1)`, smoothed with a causal EMA of
alpha 0.50 per pair. Carry the smoother across folds, skip gaps in its
updates, and send no instruction on a missing prediction. The model starts
flat on the first forward cutoff. The trend comparator retains its existing
positions and is verified against the frozen full run. Pair the comparisons
from the first eligible London execution date onward. Use dates where the
candidate and baseline both have observed adjacent equity marks at 1x and
2x costs. Apply that shared calendar to all consistency checks. Plot and
report compounding, drawdown and turnover on the matched dates.

Pair contribution Sharpe uses booked daily pair P&L divided by previous
portfolio equity. For each drop-one check, recompute returns from booked
equity less that pair's cumulative P&L, with all other allocations retained.
Use the primary fold-aligned scores for selection. The two feature-group
ablations and one seeded within-pair training-label shuffle are prespecified
diagnostics on the same rows and use the same mapping. Record their trading
and prediction scores, plus standardized coefficients by fold. Diagnostics
cannot replace the one candidate. The single 2025 comparison stays locked
unless a selected and frozen candidate passes the forward decision rule.

## Six-pair development baseline

- Add GBP/USD, AUD/USD, USD/CAD and USD/CHF using the same HistData bid
  and ask windows as the pilot. Compare the New York midpoint with the
  Federal Reserve's noon reference in the same price units. Separate
  quote coverage from strategy scoring. [HistData tick format](https://www.histdata.com/f-a-q/data-files-detailed-specification/) · [Federal Reserve H.10 rates](https://www.federalreserve.gov/releases/h10/hist/)
- Use the prior available BIS policy rates and the same one percentage
  point annual markup. Compare charge days and rate estimates with the
  saved OANDA US samples. Use T+1 settlement for USD/CAD and T+2 for the
  other five pairs. Calendar checks use England and Wales banking holidays,
  Sydney FX settlement, Canadian payment-system closures and the Swiss
  SIC calendar. Treat the first Monday in August as a CAD FX holiday,
  consistent with EBS and the broker's observed funding shift.
  [BIS policy rates](https://data.bis.org/topics/CBPOL) · [OANDA financing](https://www.oanda.com/us-en/trading/financing-fees/) · [EBS settlement conventions](https://www.cmegroup.com/content/dam/cmegroup/documents/ebs_value-date-calendar.pdf) · [UK bank holidays](https://www.gov.uk/bank-holidays) · [RBA FX settlement](https://www.rba.gov.au/payments-and-infrastructure/rits/information-papers/cls-rits-session-times-and-operational-arrangements/introduction.html) · [Payments Canada closures](https://www.payments.ca/system-closure-schedule) · [Swiss SIC holidays](https://www.six-group.com/dam/download/banking-services/interbank-clearing/en/payment_services/sic/banking-holidays.pdf)
- Keep August 2023 through December 2024 and the missing-quote rules
  from the pilot. All six pairs had both required quotes on 354 of 371
  weekdays. Freeze the checked fingerprints in
  [the six-pair baseline config](../config/fx_six_pair_baseline.yaml)
  before scoring. Keep the 20-session rule, the volatility sizing formula,
  portfolio risk budget, trading costs and execution convention. Split
  the budget equally across the six pairs. The final holdout stays locked.
