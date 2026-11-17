# Systematic Trading Research Plan: Commodities First, FX Second

*Draft v1 · November 17, 2026 · For research and education only, not financial advice*

## 1. Purpose, scope and principles

**Goal.** Build a reusable, leakage-free research pipeline for daily-bar systematic strategies. Start with a trend-following baseline on liquid commodity futures, test whether an ML layer adds value after costs, then extend the same pipeline to FX.

**Primary deliverable.** The framework, plus an honest answer to one question: does an ML layer beat a simple baseline, net of costs, across markets and regimes? A profitable strategy is a possible by-product, not the target.

**Non-goals.** Intraday or high-frequency work, live execution, discretionary overlays, and any claim of profitability.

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
| S1 | Data | S0 | Clean continuous series and contract metadata | All validation checks pass |
| S2 | Backtest harness | S0 (can start before S1 using synthetic data) | Engine, cost model, metrics | Test suite green |
| S3 | Baseline strategy | S1, S2 | Frozen baseline report | Results reproducible and tagged in git |
| S4 | Benchmarks | S1, S2 (compared against S3) | Benchmark and null-distribution report | Baseline placed against benchmarks |
| S5 | Evaluation protocol | S2, S3, S4 | Walk-forward, bootstrap, trial log | Protocol dry-run on baseline works |
| S6 | ML layer | S1 (term-structure data), S5 | Model comparison and verdict | Pre-registered decision rule applied |
| S7 | FX extension | S2, S5, patterns from S1 | FX data, carry signal, currency exposure view | FX baseline passes the same tests |

**Critical path:** S0 → S1 → S3 → S5 → S6. S2 runs in parallel with S1. S4 can overlap with S3 once both have the harness. S7 can start data work early because FX data sourcing has long lead time, but it should not enter the modelling phase until S5 is done.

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
    processed/       # parquet: continuous series, metadata
  src/
    data/            # ingest, roll, adjust, validate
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

## 4. Stage 1: Data

**Purpose.** Produce trustworthy continuous return series. This is the highest-risk stage; errors here silently corrupt everything downstream.

**4.1 Decisions to make first**

- **Futures or ETFs.** Futures give cleaner research and short selling; ETFs are easier to trade but embed their own roll costs. This plan assumes futures. If you choose ETFs, S1 shrinks (no roll logic) but costs and tracking need separate treatment.
- **Vendor.** Free sources (for example Yahoo continuous tickers) are unadjusted and suitable only for throwaway prototypes. For conclusions, use a source that provides per-contract history or properly adjusted series (Norgate, Databento and similar). Verify current coverage and pricing yourself before committing.
- **History length.** Aim for 2000 onward so the sample includes 2008, the 2014-2016 oil collapse, 2020 and 2022.

**4.2 Starting universe (adjust to data availability)**

| Sector | Markets |
| --- | --- |
| Energy | Crude oil (CL), natural gas (NG), heating oil (HO) |
| Metals | Gold (GC), silver (SI), copper (HG) |
| Grains | Corn (ZC), soybeans (ZS), wheat (ZW) |
| Softs | Sugar (SB), coffee (KC) |

**4.3 Continuous series construction**

1. Store raw per-contract daily settlements if the vendor provides them. Do not rely only on a vendor-built continuous series you cannot inspect.
2. Define a roll rule in config (for example, roll a fixed number of days before expiry, or when the next contract overtakes the current one in open interest). Use the same rule for all markets of a sector unless there is a reason not to.
3. Compute returns contract by contract: each day’s return uses the price change of the contract actually held, so roll days show no artificial jump. Chain these returns into a return series. Build a back-adjusted price level from them only for plotting and for level-based signals.
4. Decide and document how to treat negative or near-zero prices (WTI in April 2020 is the famous case). Percentage returns are undefined there, so either exclude the window with a note, or use price changes scaled by a stable reference price for those days.
5. Keep a second data series (the next contract along the curve) for term-structure features needed in Stage 6.

**4.4 Metadata per market**

Contract multiplier, tick size, currency, trading calendar, approximate margin, expiry and roll rules, and a liquidity note. Store this in one metadata table keyed by symbol.

**4.5 Validation checks (automated)**

- No duplicate dates; no unexplained gaps beyond exchange holidays.
- Return outliers (for example beyond 8 standard deviations) listed and manually inspected.
- No jump on roll days in the continuous return series.
- Stale-price detector for long runs of zero returns.
- Spot-check a sample of dates against a second source.

**4.6 Storage**

Raw files are immutable. Processed series go to parquet, one file per symbol, with a data version hash recorded in every trial-log row.

**Deliverables.** Processed return and price parquet files, metadata table, and a data quality report.

**Gate.** All validation checks pass or each exception is documented and justified.

## 5. Stage 2: Backtest harness

**Purpose.** A small, transparent, vectorized engine whose correctness you can fully reason about. Backtrader is deliberately skipped: multi-asset volatility-targeted portfolios are simpler and faster in pandas, and building it yourself exposes every assumption.

**Timing convention (the most important rule).** A signal computed from data up to and including the close of day t sets the position held over day t+1. This single shift prevents most lookahead bugs.

**Core loop (per market, then aggregated)**

```
for each market m:
    ret[m,t]   = continuous return of m on day t
    vol[m,t]   = EWMA std of ret using data up to and including t
    fcst[m,t]  = clip(signal(data up to t) / scale, -cap, +cap)
    pos[m,t+1] = fcst[m,t] * (target_vol / vol[m,t]) / n_markets * IDM
    pnl[m,t+1] = pos[m,t+1] * ret[m,t+1] - cost(abs(pos[m,t+1] - pos[m,t]))
portfolio_pnl = sum over markets, subject to a leverage cap
```

IDM is an optional diversification multiplier that scales up the portfolio because markets are not perfectly correlated; if used, estimate it only from past data and cap it.

**Components**

1. **Volatility estimator.** EWMA of daily returns (for example a span near 60 days), floored to avoid exploding positions in quiet periods.
2. **Sizing.** Per-market risk target (for example 10 percent annualized) divided by estimated volatility; equal risk across markets as the default.
3. **Cost model.** Spread, commission and slippage charged on turnover. Start with a deliberately pessimistic placeholder per market and calibrate later from vendor or broker data. Every report shows results at 0x, 1x, 2x and 3x costs.
4. **Portfolio aggregation.** Sum per-market P&L, apply a leverage cap, and track gross and net exposure by sector.
5. **Metrics module.** Annualized return, volatility, Sharpe, max drawdown, Calmar, turnover, average holding period, skew, hit rate, by-year and by-market breakdowns.
6. **Interfaces.** A strategy is any function mapping history to a forecast matrix. Baselines, benchmarks and ML models all plug into the same interface.

**Deliverables.** Engine package, metrics module, and the test suite from Appendix B.

**Gate.** Constant-long reproduces buy and hold; leak canary produces an obviously impossible Sharpe; random signals produce roughly zero gross Sharpe and negative net Sharpe; realized volatility lands near target.

## 6. Stage 3: Baseline strategy

**Purpose.** An honest, minimally tuned trend-following system that every later idea must beat.

**Signals (parameters fixed in advance, from the trend-following literature, before looking at your data)**

- **MA crossover ensemble:** fast/slow pairs such as 16/64, 32/128 and 64/256, each producing a forecast from the normalized difference of moving averages.
- **Donchian breakout:** position based on where today’s price sits within its trailing N-day high/low range, for a few lookbacks.
- Both are long and short, scaled and capped as in the engine.

**Turnover control.** Add a position buffer (do not trade unless the target differs from the current position by more than a threshold). Test its effect on net results only after the plain version is frozen.

**Development and locked periods.** Reserve the final period (for example 2023 onward) as a locked test that nothing touches until Stage 6 concludes. All design work happens on the earlier data.

**Report contents**

- Headline metrics, net of costs, plus cost sensitivity at 0x to 3x.
- By-year table and by-market contribution.
- Equity curve and drawdown plot.
- Correlation of baseline returns with each benchmark from Stage 4.

**Expectations.** Modest, uneven results with long flat or negative stretches are normal for trend-following. A weak decade does not mean a bug, but a spectacular result should trigger a leakage hunt before any celebration.

**Gate.** Results reproduce from one command, and the code and results are frozen with a git tag.

## 7. Stage 4: Benchmarks and null models

**Purpose.** Know what luck and passive exposure look like in your own harness before judging anything.

1. **Long-only per market** and an equal-weight basket, both raw and volatility-targeted.
2. **Persistence forecast.** For any model that predicts a series, the naive forecast is that tomorrow equals today. For return forecasts, the naive forecast is zero.
3. **Random-signal null distribution.** Run a large number of random or shuffled-signal strategies through the harness to see the distribution of Sharpe ratios produced by luck. Place the baseline within it.
4. **Replication of the source article’s setup.** Run a single-market MA cross, with and without a simple smoothing filter, inside your harness, to see how the original idea fares under honest accounting.

**Deliverable.** A benchmark report with every comparison drawn on one set of axes.

**Gate.** The baseline has been placed against benchmarks and the null distribution, and conclusions are written down.

## 8. Stage 5: Evaluation protocol

**Purpose.** Fix how any model will be judged before building one.

**Walk-forward specification**

- Expanding window: first training window of roughly eight years, then test in one-year blocks, retraining at each step.
- **Embargo:** drop training samples whose label horizon overlaps the test block, with a gap at least as long as the label horizon.
- Hyperparameter tuning happens only inside the training window, using time-ordered validation (never shuffled cross-validation).
- The locked test period is excluded from every step above.

**Statistical machinery**

- **Block bootstrap** (stationary or fixed blocks of about 20 to 60 days) on daily returns to get confidence intervals for Sharpe.
- **Paired bootstrap** on the daily return difference between a candidate and the baseline, to get a confidence interval for the improvement.
- **Deflated Sharpe ratio** (Bailey and López de Prado) or a comparable correction using the number of trials in the trial log.
- **Regime and subsample slicing:** by year, by market, by volatility regime, and by high and low cost assumptions.

**Pre-registration.** Write the ML decision rule (see Stage 6) into the repo before training any model, and commit it.

**Deliverables.** Walk-forward runner, bootstrap utilities, trial-log reporting, and the committed decision rule.

**Gate.** The full protocol runs end to end on the baseline and produces confidence intervals.

## 9. Stage 6: ML layer

**Purpose.** Test, under the fixed protocol, whether ML adds value over the baseline.

**6.1 Problem formulation.** Do not predict the next value of a moving average, which is mostly yesterday’s value. Two candidate formulations:

- **Forecasting:** predict the forward return over h days (for example 5, 10, 20), divided by trailing volatility, as a regression target or its sign as a classification target.
- **Meta-labeling:** keep the baseline’s direction and have the model estimate whether the trade is likely to pay off, then use that to size or skip positions.

**6.2 Features (all computed from data up to day t)**

- Multi-horizon volatility-scaled returns (1, 5, 20, 60, 120, 250 days).
- Distance from moving averages, in volatility units.
- Realized volatility and volatility ratios across horizons.
- Term-structure slope from the second contract (the Stage 1 dependency).
- Seasonality (month and day-of-year encodings), particularly for agriculture and energy.
- Cross-sectional momentum rank within the universe.

**6.3 Model ladder (stop climbing when a rung adds nothing)**

1. Regularized linear or logistic model.
2. Gradient-boosted trees (LightGBM).
3. Small feed-forward network.
4. LSTM or GRU on sequences of volatility-scaled returns, kept small, with early stopping on a time-ordered validation set and multiple seeds. The sequence model comes last and only if simpler models show signal.

**6.4 Training procedure.** Per walk-forward fold: fit on the training window, tune on a time-ordered validation tail, predict the test block, store out-of-sample predictions only. Pool markets in one model or train per sector; compare both.

**6.5 Predictions to positions.** Map model output to a forecast with a clipped, smooth function, then pass it through the same sizing, costs and leverage cap as the baseline. Smooth the signal to avoid turnover-driven cost destruction.

**6.6 Evaluation and ablations**

- Compare against the baseline and benchmarks through the same harness and protocol.
- Ablate each feature group, and test the model on shuffled labels as a leakage and overfitting check.
- Report feature-importance stability across folds, and per-market and per-year results.

**6.7 Pre-registered decision rule.** Adopt an ML variant only if all of the following hold:

1. The paired bootstrap confidence interval for net Sharpe improvement over the baseline excludes zero.
2. The improvement is positive in most test years and most markets, and is not driven by a single market or year.
3. It survives doubled costs.
4. It holds on the locked test period, evaluated once.

If not, the conclusion is that no edge from the ML layer was demonstrated, which is a valid and useful finding.

**Gate.** Verdict written up from the decision rule, with the trial count disclosed.

## 10. Stage 7: FX extension

**Purpose.** Reuse the harness and protocol on currencies, adding what FX specifically needs.

**What changes**

- **Carry replaces roll yield.** Add interest-rate differentials (or forward points) to returns and test carry as a signal alongside trend. Price-only FX backtests misstate returns.
- **Data.** There is no central exchange. Decide the daily cutoff (often 5pm New York), whether to use bid, ask or mid, and model spreads that widen around rollover, news and thin sessions.
- **Exposure view.** Decompose pair positions into currency-level exposures and measure effective diversification, since many pairs are mostly a view on the dollar.
- **Tail events.** Include policy gaps and peg breaks (the 2015 Swiss franc move) in the drawdown analysis; stop-losses do not protect against gaps.
- **Features.** Rate differentials, inflation and growth surprises, risk sentiment and positioning replace commodity inventories and seasonality.

**Out of scope here.** Intraday FX needs tick data and fill modelling and is a separate project.

**Gate.** The FX baseline passes the same Appendix B tests and the same reporting standard before any FX ML work starts.

## 11. Dependency register

| Dependency | Type | Needed by | Risk | Mitigation |
| --- | --- | --- | --- | --- |
| Per-contract futures history | External data | S1 onward | Cost, gaps, licence limits | Start with a short paid trial on a few markets; keep raw files immutable |
| Second-contract (term structure) data | External data | S6 | Not included in cheaper tiers | Check coverage during vendor selection, not later |
| Interest rate or forward-points data | External data | S7 | Hard to source for long history | Begin sourcing during S3 |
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
| S1 | pandas, numpy, pyarrow, a vendor SDK or file importer, exchange calendars (pandas-market-calendars or exchange-calendars), pandera (optional) | Ingest, roll and adjust, parquet storage, calendar and schema checks |
| S2 | numpy, pandas, scipy, matplotlib, numba (optional), hypothesis (optional) | Vectorized engine, metrics, plots, speed, property-based tests |
| S3 | S2 packages plus statsmodels (optional) and jupyterlab | Baseline signals, volatility estimates, exploratory notebooks |
| S4 | numpy, scipy, joblib | Benchmarks and parallel null-distribution simulations |
| S5 | arch (block and stationary bootstrap), scipy.stats, joblib, SQLite or MLflow | Bootstrap intervals, deflated Sharpe, trial log |
| S6 | scikit-learn, lightgbm, PyTorch or TensorFlow with Keras, optuna, shap (optional) | Model ladder, tuning, feature importance |
| S7 | FX vendor or broker client, fredapi or pandas-datareader | FX history, interest rate differentials for carry |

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
| S0 Setup | 1 week | Start immediately |
| S1 Data | 2 to 3 weeks | Vendor choice and roll logic dominate |
| S2 Harness | 2 weeks | Overlaps S1 using synthetic data |
| S3 Baseline | 1 to 2 weeks | Keep parameters fixed |
| S4 Benchmarks | 1 week | Overlaps S3 |
| S5 Protocol | 2 weeks | Includes bootstrap and trial log |
| S6 ML | 4 to 6 weeks | Model ladder, ablations, write-up |
| S7 FX | 3 to 4 weeks | Data sourcing can start earlier |

**Rough total:** 16 to 22 weeks, with a useful stopping point after S3 and another after S5.

## 13. Risks and failure modes

- **Silent data errors** from bad rolls or adjustments. Mitigation: validation checks and a second-source spot check.
- **Lookahead leakage** through scalers, labels or features. Mitigation: the one-bar shift rule, leak canary, and train-only fitting.
- **Overfitting by repetition.** Mitigation: trial log, deflated Sharpe, locked test.
- **Cost underestimation.** Mitigation: pessimistic placeholders and a 0x to 3x sensitivity table.
- **Regime dependence.** Mitigation: year-by-year and regime-sliced reporting; do not average it away.
- **Scope creep.** Mitigation: the stage gates; add features only after the previous gate is cleared.
- **Reading a null result as failure.** A clean demonstration that ML adds nothing over a good baseline is a legitimate outcome.

## 14. Decisions needed before starting

1. Futures or ETFs.
2. Data vendor and budget.
3. Final universe of 8 to 15 markets.
4. Risk target and leverage cap.
5. Placeholder cost assumptions per market.
6. Locked test period dates.
7. Deep learning framework (PyTorch or TensorFlow).

## Appendix A: Standard report checklist

- Net Sharpe, annualized return and volatility, max drawdown, Calmar, turnover, average holding period.
- Results at 0x, 1x, 2x and 3x costs.
- By-year and by-market tables; equity and drawdown plots.
- Bootstrap confidence intervals; paired comparison versus baseline.
- Number of trials run, and the data version and commit hash.

## Appendix B: Harness tests and leak canaries

1. **Constant long.** Output equals buy and hold within numerical tolerance.
2. **Zero cost, zero signal.** P&L is exactly zero.
3. **Leak canary.** Feed the strategy a feature equal to the next day’s return. The harness must show an absurdly high Sharpe; if it does not, the timing logic is broken.
4. **Shifted-signal check.** Delaying every signal by an extra day should degrade a trend strategy modestly, not catastrophically; a collapse suggests hidden leakage.
5. **Random signals.** Many random strategies should average near zero gross and negative net Sharpe.
6. **Volatility targeting.** Realized portfolio volatility should land near target over long windows.
7. **Scaler and label audit.** Assert in code that every fitted transform uses only training-window data and that no label overlaps the test block after the embargo.
8. **Determinism.** The same config, data version and seed produce identical results.
