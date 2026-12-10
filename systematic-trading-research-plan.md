# FX-First Systematic Trading Research Plan

*Draft v3 · December 8, 2026 · Research and education*

## 1. Purpose, scope and principles

**Goal.** Validate a daily trading algorithm for a forex bot. Build a reproducible FX research pipeline, starting with a simple trend rule on EUR/USD and USD/JPY, then test whether machine learning improves results after trading and overnight financing costs. Commodity futures are a later extension.

**Primary deliverable.** A backtester, a reproducible baseline, and a report on whether ML improved results on later, unseen dates. A baseline is the fixed rule the model has to beat. The first deliverable is a verified one-month FX sample for both pairs and a short coverage report.

**Research-phase non-goals.** Intraday or high-frequency work, live execution, discretionary overlays, and any claim of profitability.

**Principles**

1. Baseline before models. Nothing is judged without a baseline run through the same harness.
2. Fix before you look. Parameters and acceptance criteria are written down before results are seen.
3. One harness for everything. Baselines, benchmarks and ML strategies all go through the same engine.
4. Net of costs, always. Gross results are a debugging tool, not a result.
5. Count your trials. Every configuration you run is logged, because the best of many runs is biased upward.
6. Touch the locked test period once, at the very end.
7. Simple models before complex ones.

**Success criteria**

- The harness passes every known-answer and leakage test in Appendix B.
- The baseline is reproducible from a single command and its results are frozen.
- The ML verdict comes from the pre-registered decision rule in Stage 6, whichever way it goes.

## 2. Stage map and dependencies

| ID | Stage | Depends on | Output | Gate to proceed |
| --- | --- | --- | --- | --- |
| S0 | Environment and repo | none | Repo, pinned environment, config system | One command reproduces a toy run |
| S1 | FX data | S0 | Two-pair sample, then versioned quotes, financing inputs and a coverage report | Sample and full-history coverage checks pass for their intended uses |
| S2 | Backtest harness | S0 (can start before S1 using synthetic data) | Engine, cost model, metrics | Test suite green |
| S3 | Baseline strategy | S1, S2 | Frozen baseline report | Results reproducible and tagged in git |
| S4 | Benchmarks | S1, S2 (compared against S3) | Benchmark and null-distribution report | Baseline placed against benchmarks |
| S5 | Evaluation protocol | S2, S3, S4 | Walk-forward, bootstrap, trial log | Protocol dry-run on baseline works |
| S6 | FX ML comparison | S1, S5 | Out-of-sample comparison against the FX baseline and verdict | Expanded FX coverage and a frozen baseline on the same pairs, followed by the pre-registered decision rule |
| S7 | Commodity futures extension | S2, S5 | Individual-expiry data and a commodity baseline | Commodity data and backtest checks pass |

Start S1 with the two-pair sample and build S2 in parallel on synthetic data. S3 and S4 use the validated FX history and the tested engine. S5 runs the evaluation on the baseline before S6 starts model training.

## 3. Stage 0: Environment and project setup

**Purpose.** Make every later result reproducible and every experiment traceable.

**Stack**

- Python 3.11 or newer; numpy, pandas, pyarrow (parquet), scipy, statsmodels, scikit-learn, lightgbm, matplotlib, pytest, pyyaml.
- One deep learning framework (PyTorch or TensorFlow). Pick one and stay with it; the choice matters far less than consistency.
- Git for code; a simple data hash or DVC for data versions. Pin library versions in a lock file at install time.

**Repository layout**

```
nstrm-research/
  config/            # YAML: universe, costs, windows, dates
  data/
    raw/             # vendor files, never modified
    processed/       # parquet: market observations, metadata
  src/
    data/            # ingest, align, validate
    signals/         # trend, breakout, carry, features
    engine/          # sizing, costs, portfolio, metrics
    evaluation/      # walk-forward, bootstrap, trial log
    models/          # ridge, gbm, sequence-model wrappers
  tests/             # unit tests and leakage canaries
  notebooks/         # exploration only; no logic lives here
  reports/           # generated tables and figures
  experiments/       # trial log, one row per run
```

**Tasks**

1. Create the repo, environment and config loader. All dates, universes, costs and windows live in config, never in code.
2. Implement a trial log: every run appends a row with a config hash, git commit, data version, seed and headline metrics.
3. Set global seeds and record them.
4. Write the toy run (synthetic random walk through a stub strategy) so the pipeline is exercised end to end from day one.

**Gate.** A fresh clone plus one command reproduces the toy run and writes a trial-log row.

## 4. Stage 1: FX data

**First milestone.** Download one historical month of EUR/USD and USD/JPY and produce daily observations and a short coverage report. Use the sample to test ingestion and quote alignment. Select the development and final test dates from the verified coverage before inspecting strategy results.

| Input | Pilot source and use |
| --- | --- |
| Price quotes | Use [HistData Generic ASCII Tick Data](https://www.histdata.com/f-a-q/data-files-detailed-specification/) for timestamped bid and ask quotes. Convert the source's fixed UTC-05:00 timestamps to UTC. Keep [Dukascopy](https://www.dukascopy.com/api/data/get/historical-data-export) for spot checks. The bid is the quoted sell price, the ask is the quoted buy price, and their midpoint is the price used to build features. |
| Trading costs | Use the observed spread, which is the difference between ask and bid. Retain quotes around the execution time as well as the signal cutoff. |
| Overnight financing | Check [OANDA's historical funding rates](https://help.oanda.com/us/en/faqs/financing-costs-us.htm) for the separate long and short rates and applicable days. Use the documented short-term interest-rate differential and broker markup proxy if historical access or coverage is insufficient. Validate price quotes while funding coverage is investigated. |

**Build and validate the sample**

1. Take the last valid quote in the five minutes through **5 p.m. New York time** using `America/New_York` so the cutoff follows daylight saving time. Keep the quote timestamp in UTC and the session date. Leave the signal quote missing if the window is empty.
2. Sample the first valid quote in the five minutes from **8 a.m. London time** on the next London weekday, using `Europe/London`. Report gaps and matched spreads at the cutoff, London open and the **5:30 p.m. New York** comparison window. Check timestamp ordering, duplicate rows, nonpositive prices, crossed quotes and large price moves. Spot-check dates against a second source where available.
3. Align financing by pair, date, and position direction. Verify how many days each charge covers around weekends and holidays. Document any fallback estimates and sensitivity before scoring performance. See [the quote and funding choices](docs/decisions.md#stage-1-quote-and-funding-checks).
4. Keep original downloads with source URLs, retrieval dates, and checksums. Write versioned Parquet by pair with timestamps, quote fields, and pair metadata. Record the data version for each experiment.

**Gate.** The one-month sample demonstrates correct timestamps, spreads, and gap handling. Before freezing the FX baseline, validate a longer common development window and usable financing coverage for both pairs. Record the locked test boundary and enforce it in the data loader.

## 5. Stage 2: Backtest harness

**Purpose.** A small engine with a ledger that traces decisions, fills and financing. Calculate volatility and target weights in pandas, then process timestamped quote events in order to account for fills and open positions.

**Timing convention.** A signal uses quotes available by the cutoff on day t. Execute using the validated next-session rule. The pilot targets the first valid quote from 8:00 to 8:05 a.m. London time on the next London weekday. Store the signal and execution times so a signal cannot trade at the quote that produced it.

**Core loop (per market, then aggregated)**

```
for each market m:
    estimate volatility from midpoint returns known by the signal cutoff
    size and cap the target using the forecast and trailing volatility
    execute changes at the configured later quote using bid or ask
    mark P&L on the position actually held between execution events
    subtract commissions and slippage, then add signed overnight financing
portfolio_pnl = sum in the account currency, with leverage capped before execution
```

IDM is an optional diversification multiplier that scales up the portfolio because markets are not perfectly correlated; if used, estimate it only from past data and cap it.

**Components**

1. **Volatility estimator.** EWMA of daily returns (for example a span near 60 days), floored to avoid exploding positions in quiet periods.
2. **Sizing.** Per-market risk target (for example 10 percent annualized) divided by estimated volatility; equal risk across markets as the default.
3. **Cost model.** Buying at the ask and selling at the bid already includes the spread. Add any commission and slippage, and accrue financing as a signed cash flow for positions held through the cutoff. Report sensitivity at 0x, 1x, 2x and 3x execution costs and show financing assumptions separately.
4. **Portfolio aggregation.** Convert P&L into the chosen account currency using rates available at the mark. Apply a leverage cap before execution. Track exposures by currency as well as by pair, since both pilot pairs involve USD.
5. **Metrics module.** Annualized return, volatility, Sharpe, max drawdown, Calmar, turnover, average holding period, skew, hit rate, by-year and by-market breakdowns.
6. **Interfaces and missing data.** Baselines, benchmarks and ML models use the same forecast and execution interface. A missing eligible quote prevents a fill. A missing mark on an open position flags incomplete P&L for review. The existing energy pilot supplies extra fixtures for missing prices and negative futures prices.

**Deliverables.** Engine package, metrics module, and the test suite from Appendix B.

**Gate.** Constant-long reproduces buy and hold. The leak canary produces an obviously impossible Sharpe. Random signals produce roughly zero gross Sharpe and negative net Sharpe. Realized volatility lands near target. Confirm quote timing, missing data, signed financing and the development boundary. Run the shifted-signal comparison with the Stage 3 baseline and check label and scaler timing once the ML protocol is in place.

## 6. Stage 3: Baseline strategy

**Purpose.** Establish a simple FX trend rule that we can audit trade by trade and use as a comparison for ML.

**Initial candidate.** Use the direction of the previous 20 trading days' midpoint price change. A positive change takes a long position in the pair, a negative change takes a short position, and zero stays flat. Confirm the lookback and rebalance schedule before reviewing performance. Apply the engine's sizing and costs, and walk through representative trades by hand before freezing the results.

**Turnover control.** Add a position buffer (do not trade unless the target differs from the current position by more than a threshold). Test its effect on net results only after the plain version is frozen.

**Development and locked periods.** Choose the FX cutoffs after checking common price and financing coverage and before reviewing strategy performance. Run baseline development and benchmarking on the earlier window. Evaluate the chosen baseline and ML variant on the locked period together once at the end of Stage 6.

**Report contents**

- Headline metrics after costs, with execution-cost sensitivity at 0x to 3x and financing shown separately.
- By-year table and by-market contribution.
- Equity curve and drawdown plot.
- Correlation of baseline returns with each benchmark from Stage 4.

**Expectations.** Modest, uneven results with long flat or negative stretches are normal for trend-following. A weak decade does not mean a bug, but a spectacular result should trigger a leakage hunt before any celebration.

**Gate.** Results reproduce from one command, and the code and results are frozen with a git tag.

## 7. Stage 4: Benchmarks and null models

**Purpose.** Know what luck and passive exposure look like in your own harness before judging anything.

1. **Flat and constant-position references.** Compare with holding cash, holding each pair long, and holding an equal-weight basket. Report the basket's currency-level exposures.
2. **Persistence forecast.** For any model that predicts a series, the naive forecast is that tomorrow equals today. For return forecasts, the naive forecast is zero.
3. **Random-signal null distribution.** Run a large number of random or shuffled-signal strategies through the harness to see the distribution of Sharpe ratios produced by luck. Place the baseline within it.
4. **Simple alternative trend rule.** If included, specify a fixed moving-average crossover in advance and log it as a separate trial.

**Deliverable.** A benchmark report with every comparison drawn on one set of axes.

**Gate.** The baseline has been placed against benchmarks and the null distribution, and conclusions are written down.

## 8. Stage 5: Evaluation protocol

**Purpose.** Fix how any model will be judged before building one.

**Walk-forward specification**

- Use expanding training windows and three forward blocks covering April through December 2024 under the [frozen FX protocol](docs/decisions.md#stage-5-pre-registered-ml-decision-rule). Stage 5 dry-runs the folds with the frozen strategy. Refitting begins with Stage 6.
- **Embargo:** drop training samples whose label horizon overlaps the test block, with a gap at least as long as the label horizon.
- Hyperparameter tuning happens only inside the training window, using time-ordered validation (never shuffled cross-validation).
- The locked test period is excluded from every step above.

**Statistical machinery**

- **Block bootstrap** (stationary or fixed blocks of about 20 to 60 days) on daily returns to get confidence intervals for Sharpe.
- **Paired block bootstrap.** Resample the same date blocks for the candidate and baseline, then recompute their net Sharpe difference in each resample. This gives a confidence interval for improvement while preserving the pairing.
- Use a Bonferroni-adjusted bootstrap lower bound with a fixed budget of eight distinct scored ML variants. Record all variants in the trial log.
- **Regime and subsample slicing:** by year, by market, by volatility regime, and by high and low cost assumptions.

**Pre-registration.** Write the ML decision rule (see Stage 6) into the repo before training any model, and commit it.

**Deliverables.** Walk-forward runner, bootstrap utilities, trial-log reporting, and the committed decision rule.

**Gate.** The full protocol runs end to end on the baseline and produces confidence intervals.

## 9. Stage 6: ML layer

**Evaluation universe.** After the baseline runs end to end on EUR/USD and USD/JPY, validate GBP/USD, AUD/USD, USD/CAD and USD/CHF against the same price, execution and financing checks. Freeze the common evaluation window and rerun the baseline on this universe before training. Bootstrap the same date blocks jointly across pairs to retain shared USD effects.

**Purpose.** Test, under the fixed protocol, whether ML adds value over the baseline.

**6.1 Problem formulation.** Start with a regularized logistic model. Each row represents one pair and signal date. An initial label candidate is whether the midpoint rises over the next five trading sessions. Confirm the horizon, label timestamps, and conversion from predicted probability to a position before training. Score the resulting trades with the same timing, sizing, and cost rules as the baseline.

**6.2 Features (all computed from data up to day t)**

- Multi-horizon volatility-scaled returns (1, 5, 20, 60, 120, 250 days).
- Distance from moving averages, in volatility units.
- Realized volatility and volatility ratios across horizons.
- Interest-rate differentials or forward points as optional features after verifying when each observation was available.
- Cross-sectional momentum ranks if the FX universe expands beyond the pilot pairs.

**6.3 Model ladder (stop climbing when a rung adds nothing)**

1. Regularized linear or logistic model.
2. Gradient-boosted trees (LightGBM).
3. Small feed-forward network.
4. LSTM or GRU on sequences of volatility-scaled returns, kept small, with early stopping on a time-ordered validation set and multiple seeds. The sequence model comes last and only if simpler models show signal.

**6.4 Training procedure.** For each fold, fit on the training window, tune on a time-ordered validation tail, predict the test block, and store the out-of-sample predictions. If comparing pooled and pair-specific models, log each variant as a trial.

**6.5 Predictions to positions.** Map model output to a forecast with a clipped, smooth function, then pass it through the same sizing, costs and leverage cap as the baseline. Smooth the signal to avoid turnover-driven cost destruction.

**6.6 Evaluation and ablations**

- Compare against the baseline and benchmarks through the same harness and protocol.
- Ablate each feature group, and test the model on shuffled labels as a leakage and overfitting check.
- Report feature-importance stability across folds, and per-market and per-year results.

**6.7 Pre-registered decision rule.** Apply the [frozen thresholds](docs/decisions.md#stage-5-pre-registered-ml-decision-rule) for uplift, uncertainty, consistency, doubled costs and the single 2025 comparison.

If not, the conclusion is that no edge from the ML layer was demonstrated, which is a valid and useful finding.

**Gate.** Verdict written up from the decision rule, with the trial count disclosed.

### Forex bot research path

The first ML comparison closed with the trend rule as the research benchmark.
Audit earlier history for the same six FX pairs, including both daily quote
windows and usable overnight financing inputs. Report common coverage and
gaps before expanding the development window. Replay the frozen trend rule
on the verified history and compare it with simple benchmarks after costs.
Keep 2025 reserved for a candidate that passes its predeclared forward checks.

If the broader history supports a new strategy hypothesis, define its rule
and evaluation criteria before scoring. Paper trading is a separate software
milestone. Use live prices and simulated orders to verify signal timing, order
handling, position tracking and risk limits. Commodity futures remain deferred
while the forex bot is the priority.

## 10. Stage 7: Commodity futures extension

**Purpose.** Reuse the engine and evaluation protocol for the original commodity study after the FX work. The existing free EIA pilot covers WTI crude, Henry Hub natural gas, and heating oil. Its data gaps and inferred delivery months are documented in the [findings log](docs/findings.md#eia-energy-pilot). Use its datasets for engineering checks and retain the original findings.

| Sector | Proposed markets |
| --- | --- |
| Energy | Crude oil (CL), natural gas (NG), heating oil (HO) |
| Metals | Gold (GC), silver (SI), copper (HG) |
| Grains | Corn (ZC), soybeans (ZS), Chicago wheat (ZW) |
| Softs | Sugar (SB), coffee (KC) |

1. Source daily settlements keyed by individual expiry for the full universe, targeting January 2000 onward. Check coverage for the next eligible contract, exchange calendars, contract multipliers, tick sizes, first-notice dates, and expiry dates.
2. Configure a reproducible roll rule. Measure P&L using the change in the contract actually held, and charge for closing the old expiry and opening the incoming one. Retain the next eligible contract's settlement for potential features.
3. Review missing and stale prices, check for artificial roll jumps, and verify sample prices and rolls against a second source. Document how the engine handles negative or near-zero prices, including April 2020 WTI.
4. Freeze a commodity trend baseline and compare it with the corresponding benchmarks through the same engine and evaluation protocol. Candidate signals include a fixed moving-average crossover or breakout.

**Gate.** Validate the individual-expiry histories and reproduce the commodity baseline before drawing commodity strategy conclusions.

## 11. Dependency register

| Dependency | Type | Needed by | Risk | Mitigation |
| --- | --- | --- | --- | --- |
| Timestamped FX bid and ask quotes | External data | S1 onward | Stale quotes, coverage gaps, provider-specific spreads | Start with a one-month sample and verify common coverage before backfilling |
| Historical FX financing rates | External data | S1 onward | Incomplete history or broker-specific terms | Verify long and short coverage, applicable dates, and cost assumptions |
| Individual-expiry futures prices and next contract | External data | S7 | Cost, gaps, licence limits | Validate a vendor sample before committing to the full backfill |
| Python scientific stack and DL framework | Software | S0 onward | Version drift | Lock file, pinned environment |
| Compute for walk-forward ML | Hardware | S6 | Many folds times many models | Start with linear and tree models; use a free or low-cost GPU only for sequence models |
| Pre-registered decision rule | Process | S6 | Temptation to adjust after seeing results | Commit before training; tag in git |
| Locked test period | Process | S6 | Accidental peeking | Enforce in code: the data loader refuses to return it unless a flag is set |
| Time availability | Human | All | Stalling mid-project | Treat stage gates as stopping points; each stage is useful alone |

### Tool and package dependencies

Each stage needs a small, separate set of tools, so install them stage by stage and pin exact versions in a lock file as you do. Package names below are from memory; check current versions and platform support before installing.

| Stage | Tools and packages | Used for |
| --- | --- | --- |
| S0 | Python 3.11+, git, a virtual environment tool (venv, conda or uv), pytest, pyyaml, ruff and pre-commit (optional), DVC or MLflow (optional) | Reproducible environment, config, tests, trial log |
| S1 | pandas, numpy, pyarrow, a quote file importer, time-zone data | Ingest, align New York trading dates, validate quotes, and write Parquet |
| S2 | numpy, pandas, scipy, matplotlib, numba (optional), hypothesis (optional) | Vectorized engine, metrics, plots, speed, property-based tests |
| S3 | S2 packages plus statsmodels (optional) and jupyterlab | Baseline signals, volatility estimates, exploratory notebooks |
| S4 | numpy, scipy, joblib | Benchmarks and parallel null-distribution simulations |
| S5 | arch (block and stationary bootstrap), scipy.stats, joblib, SQLite or MLflow | Bootstrap intervals, deflated Sharpe, trial log |
| S6 | scikit-learn, lightgbm, PyTorch or TensorFlow with Keras, optuna, shap (optional) | Model ladder, tuning, feature importance |
| S7 | Futures vendor SDK or file importer, historical exchange calendars | Import individual expiries and validate roll dates |

Implement the deflated Sharpe ratio yourself from the paper's formula; it is a short function on top of scipy.stats.

**Suggested requirements layout**

```
requirements/
  base.txt       # numpy, pandas, pyarrow, scipy, pyyaml
  data.txt       # vendor SDK, calendars, validation
  research.txt   # statsmodels, arch, matplotlib, jupyterlab
  ml.txt         # scikit-learn, lightgbm, torch or tensorflow, optuna
  dev.txt        # pytest, ruff, pre-commit
```

Splitting the files lets you run S0 to S5 without the heavy deep learning stack, which only S6 needs.

**System-level points to check**

- Confirm your Python version is supported by your chosen deep learning framework before installing either; this is the most common setup snag.
- Version conflicts between numpy and older ML packages are common, so install the core stack first, pin it, then add the rest.
- Some data vendor tools run only on certain operating systems or need a desktop updater app running; confirm this during vendor selection.
- A GPU only helps in S6, for sequence models. Linear and tree models run fine on a laptop CPU, and a free or low-cost GPU runtime covers the rest.
- Daily data is small, but keep raw and processed copies separate and backed up.

## 12. Timeline

Assumes roughly 8 to 10 focused hours per week. These are estimates, not commitments; data sourcing is the likeliest source of slippage.

| Stage | Estimate | Notes |
| --- | --- | --- |
| S0 Setup | Complete | Synthetic toy run is available |
| S1 FX data | Estimate after the one-month sample | Financing coverage determines the usable history |
| S2 Harness | 2 weeks | Overlaps S1 using synthetic data |
| S3 Baseline | 1 to 2 weeks | Keep parameters fixed |
| S4 Benchmarks | 1 week | Overlaps S3 |
| S5 Protocol | 2 weeks | Includes bootstrap and trial log |
| S6 ML | 4 to 6 weeks | Model ladder, ablations, write-up |
| S7 Commodity extension | Deferred | Estimate after the FX study and vendor sample |

## 13. Risks and failure modes

- **Silent data errors** from the wrong daily cutoff, stale quotes, or missing marks. Check time zones, audit quote timestamps, and spot-check against a second source.
- **Lookahead leakage** through features, labels or execution. Test signal and fill times, use a leak canary, and fit transforms on training data only.
- **Overfitting by repetition.** Mitigation: trial log, deflated Sharpe, locked test.
- **Cost underestimation.** Use observed spreads, document financing and other charges, and stress-test execution costs.
- **Regime dependence.** Mitigation: year-by-year and regime-sliced reporting; do not average it away.
- **Scope creep.** Mitigation: the stage gates; add features only after the previous gate is cleared.
- **Reading a null result as failure.** A clean demonstration that ML adds nothing over a good baseline is a legitimate outcome.

## 14. Decisions needed before starting

1. Record validated HistData quote coverage and the financing source for EUR/USD and USD/JPY.
2. Record the quote-age tolerance, missing-mark policy, next-session execution rule, and account currency.
3. Fix development and locked test dates based on overlapping FX data coverage.
4. Confirm the baseline lookback, rebalance schedule, risk target, leverage cap, and cost assumptions.
5. Before training, commit the prediction target, fold boundaries, and numerical acceptance criteria in the [decisions log](docs/decisions.md).

## Appendix A: Standard report checklist

- Net Sharpe, annualized return and volatility, max drawdown, Calmar, turnover, average holding period.
- Results at 0x, 1x, 2x and 3x execution costs, with overnight financing shown separately.
- By-year and by-pair results, currency exposures, equity curves, and drawdown plots.
- Bootstrap confidence intervals; paired comparison versus baseline.
- Number of trials run, and the data version and commit hash.

## Appendix B: Harness tests and leak canaries

1. **Constant long.** With fixed position size and costs disabled, output equals independently calculated buy and hold within numerical tolerance.
2. **Zero cost, zero signal.** P&L is exactly zero.
3. **Leak canary.** Feed the strategy a feature equal to the next day’s return. The harness must show an absurdly high Sharpe; if it does not, the timing logic is broken.
4. **Shifted-signal check.** Delaying every signal by an extra day should degrade a trend strategy modestly, not catastrophically; a collapse suggests hidden leakage.
5. **Random signals.** Many random strategies should average near zero gross and negative net Sharpe.
6. **Volatility targeting.** Realized portfolio volatility should land near target over long windows.
7. **Scaler and label audit.** Assert in code that every fitted transform uses only training-window data and that no label overlaps the test block after the embargo.
8. **Determinism.** The same config, data version and seed produce identical results.
9. **FX execution and financing.** On a known price path, verify that the fill follows the signal, buying uses the ask, selling uses the bid, and signed financing matches the applicable number of days.
10. **Missing quotes and session alignment.** Verify that missing quotes block fills and missing marks flag incomplete P&L. Verify that the 5 p.m. New York cutoff maps correctly on both sides of a daylight-saving change.
