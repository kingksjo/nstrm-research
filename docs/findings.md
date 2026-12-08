# Research Findings

Stage-by-stage observations and verdicts.

## Stage 0 — Environment & Setup
- **Status:** Complete
- **Summary:** Repo, unpinned dependencies + lockfile, YAML config loader with locked-test guard, append-only trial log, and deterministic synthetic toy run verified (`pytest` passing).

## Stage 1 — FX Data

- **Status:** October 2024 quote ingestion started. The sampler records the
  final eligible 5 p.m. New York signal quote, the first eligible 8 a.m.
  London execution quote, and a 5:30 p.m. New York comparison. Full-month
  coverage and the spread comparison are pending.
- **First quote check:** For the October 1 EUR/USD signal, the bid–ask spread
  was 0.7 pips at the signal cutoff, 2.7 pips at 5:30 p.m. New York, and
  0.1 pips at the next London open. The 5 p.m. midpoint was 1.106785 USD per
  euro, close to the Fed's noon reference of 1.1067 for that date. This checks
  one session and the price units. [Federal Reserve H.10](https://www.federalreserve.gov/releases/h10/20241007/)
- **Broker financing:** The OANDA US public widget endpoint returned both
  pairs' long and short rates and charge days for December 7, 2026. It rejected
  October 7, 2024 and October 7, 2010 under its one-year lookback. The public
  history can help benchmark the proxy on recent dates. [OANDA financing fees](https://www.oanda.com/us-en/trading/financing-fees/)
- **Fallback inputs:** The BIS returned 23 of 23 October 2024 weekday rates for
  the euro area (3.50%, then 3.25% from October 23) and Japan (0.25%). It returned
  22 of 23 for the US (4.875%). The Fed's policy decision history confirms that
  4.875% was also the target midpoint for the missing October 18 observation.
  The raw local extract is
  `data/raw/bis_fx/2024-10-policy-rates.xml`
  (SHA-256 `63339d23c6040cacd2963900a6a78a36d215f867a8796d8e5de19d5e22dc7af8`).
  Verify effective and publication dates and pair-specific charge days before
  producing financing cash flows. [BIS October 2024 data](https://stats.bis.org/api/v1/data/WS_CBPOL/D.US+XM+JP?startPeriod=2024-10-01&endPeriod=2024-10-31) · [Federal Reserve policy decisions](https://www.federalreserve.gov/monetarypolicy/openmarket.htm)
- **Next deliverable:** Verify daily quote coverage and the spread comparison,
  then check longer overlapping histories before choosing development and
  locked test dates.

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
