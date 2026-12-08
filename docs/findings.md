# Research Findings

Stage-by-stage observations and verdicts.

## Stage 0 — Environment & Setup
- **Status:** Complete
- **Summary:** Repo, unpinned dependencies + lockfile, YAML config loader with locked-test guard, append-only trial log, and deterministic synthetic toy run verified (`pytest` passing).

## Stage 1 — FX Data

- **Status:** FX sample pending.
- **Next deliverable:** One month of EUR/USD and USD/JPY quotes aligned to
  5 p.m. New York time, plus a report on quote quality, spreads, and historical
  financing coverage. FX development and locked test dates are open.

### EIA Energy Pilot

- **Status:** EIA energy pilot run. Full data acceptance pending.
- **Development window:** 2000–2022. The pilot used 12 public EIA files covering
  daily NYMEX prices for the first four delivery months of CL, NG and HO. The
  source snapshot is recorded in the generated quality report.
- **Roll convention:** For the pilot, select the incoming contract at the close
  one observed EIA settlement session before inferred expiry. Each day's price
  change uses the prior close's selection. The EIA observation calendar is a
  proxy for the exchange calendar.
- **Coverage:** Each market has 5,785 shared observed sessions. Selected or next
  prices are missing on 131 CL, 133 NG and 730 HO sessions. Missing prices stay
  missing. Read the generated report for exact dates and separate counts of
  unavailable returns.
- **Price checks:** All five published price checks matched. The April 20, 2020
  May WTI price is retained at −$37.63/barrel. Its same-contract dollar move is
  retained and its percentage return is blank.
- **Deferred commodity work:** Obtain individual-expiry files for all 11 markets, verify
  actual exchange calendars and contract metadata, and repeat the data checks
  before freezing the research input.

## Stage 2 — Backtest Harness
- **Status:** Not started
- **Appendix B test & leak-canary verification:** *TBD*

## Stage 3 — Baseline Strategy
- **Status:** Not started
- **Frozen git tag:** *TBD*
- **Takeaways:** *TBD*

## Stage 4 — Benchmarks & Null Models
- **Status:** Not started
- **Takeaways:** *TBD*

## Stage 5 — Evaluation Protocol
- **Status:** Not started
- **Dry-run notes:** *TBD*

## Stage 6 — ML Layer Verdict
- **Status:** Not started
- **Trials run:** *TBD*
- **Verdict:** *TBD*

## Stage 7 — Commodity Futures Extension
- **Status:** Deferred until after the FX study
- **Takeaways:** *TBD*
