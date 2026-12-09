# Research runbook

Run the commands from the repository root. [Stage 6 has its own walkthrough](fx_stage6_workflow.md).
The stage commands use audited local inputs. The synthetic smoke test runs
without those inputs.

## Stage 1 FX Quote and Financing Audits

Save the [HistData Generic ASCII Tick Data archives](https://www.histdata.com/download-free-forex-data/)
under `data/raw/histdata_fx/` as `EURUSD_2024-10.zip`, `USDJPY_2024-10.zip`,
`EURUSD_2024-11.zip` and `USDJPY_2024-11.zip`. The November archives contain
the execution window for the October 31 signals. Run from the repo root.

```powershell
python -m src.data.histdata_fx
```

The importer writes daily Parquet and an archive checksum manifest under
`data/processed/histdata_fx/`. It writes the coverage and spread comparison
to `reports/histdata_fx_coverage.md`. Use `--config <path>` for a different
date range. The original Dukascopy sampler is available for quote spot checks.

The historical two-pair coverage audit spans January 2023 through December 2025. With the
monthly archives in place, including January 2026 for the last execution
window, run the coverage audit and build the financing inputs.

```powershell
python -m src.data.histdata_fx --config config/histdata_fx_history.yaml --report reports/histdata_fx_2023-2025.md --reference data/raw/fred_fx/h10_2023-2025.csv
python -m src.data.fx_financing
```

The optional FRED CSV compares the late-day quotes with Federal Reserve noon
reference rates. The financing command consumes the raw BIS, Japan Cabinet
Office and OANDA files recorded in [the research findings](findings.md).

## Stage 2 FX Simulator

With the processed quote and financing files in place, run the fixed-position
control from the repository root.

```powershell
python -m src.fx_run
```

The control writes the fills, daily pair and portfolio ledgers, and input
fingerprints under `reports/fx_stage2/`. It opens and closes small positions
to exercise the simulator on the development data. The loader enforces the
2025 holdout even if the configuration requests a later end date.
See [the accounting rules](decisions.md#stage-2-simulator-rules).

## Stage 3 FX Trend Baseline

With the same processed inputs, install the research plotting dependency and
run the frozen development protocol from the repository root.

```powershell
python -m pip install -r requirements/research.txt
python -m src.fx_baseline
```

Each invocation keeps its report, equity and drawdown chart, config, and
per-scenario forecasts and ledgers in a new folder under
`reports/fx_stage3/`. The run records the code revision, development data
fingerprints, and completed and failed attempts in `experiments/fx_trials.sqlite3`.
Use `--purpose replay` for a reproduction run. See the
[frozen baseline settings](decisions.md#stage-3-development-baseline).

## Stage 4 FX Benchmarks

Run the benchmark protocol on the same processed development inputs.

```powershell
python -m src.fx_benchmarks
```

The command verifies the frozen trend baseline fingerprint, runs the passive
benchmarks and 500 seeded random strategies, and saves the report, charts,
and daily paths under a new `reports/fx_stage4/` run folder. Each path is
logged in `experiments/fx_trials.sqlite3`. The report compares daily scores
on the same dates. See the
[benchmark protocol](decisions.md#stage-4-development-benchmarks).

## Stage 5 FX Evaluation

With the exact recorded Stage 3 and Stage 4 artifacts available, run the
evaluation dry run on the frozen strategy and passive references. The
config pins their paths and manifest hashes. A fresh checkout can read the
[findings](findings.md#stage-5--evaluation-protocol) without the run artifacts.

```powershell
python -m src.fx_evaluate
```

The command records its audited fold calendar, bootstrap samples, report and
uncertainty chart under `reports/fx_stage5/` and logs its outcome in
`experiments/fx_trials.sqlite3`. See the
[evaluation and ML decision rules](decisions.md#stage-5-pre-registered-ml-decision-rule).

## Six-pair FX Development Baseline

The frozen configuration expects the local quote and financing snapshots
listed in [the baseline config](../config/fx_six_pair_baseline.yaml). Reuse
those inputs to replay the original experiment. The commands below describe
how they were prepared. The H.10 CSV is a coverage cross-check. The BIS XML
supplies the level data for the financing estimate. The OANDA samples are a
separate calendar and rate validation check. The sampled broker dates were
saved locally when they were available, so reproducing the exact historical
coverage audit requires that archived snapshot. Raw inputs and generated
artifacts are omitted from Git.

Use [the six-pair quote configuration](../config/histdata_fx_six_pair_development.yaml)
to download and process the development archives. The final January archive
contains the boundary execution window. The development loader excludes
quotes outside the development period.

```powershell
python -m src.data.histdata_download --config config/histdata_fx_six_pair_development.yaml
python -m src.data.histdata_fx --config config/histdata_fx_six_pair_development.yaml --reference data/raw/fred_fx/h10_six_pair_development.csv --report reports/fx_six_pair_quotes.md
python -m src.data.fx_financing --config config/histdata_fx_six_pair_development.yaml --bis data/raw/bis_fx/six_pair_policy_rates.xml --broker-directory data/raw/oanda_fx --oanda data/raw/oanda_fx/six_pair_validation.json --output data/processed/fx_financing/six_pair_development --report reports/fx_six_pair_financing.md
```

The data audit consumes the printed quote snapshot, financing directory and
H.10 CSV. See [the six-pair research decisions](decisions.md#six-pair-development-baseline)
for source and settlement details.

```powershell
python -m src.data.fx_six_pair_audit --quotes data/processed/histdata_fx/fcf980d16aa61903c7cb7a8c8199e1fdc26c4b559dea8205b5cfb347c85ba868 --financing data/processed/fx_financing/six_pair_development --reference data/raw/fred_fx/h10_six_pair_development.csv
python -m src.fx_baseline --config config/fx_six_pair_baseline.yaml --output reports/fx_six_pair_baseline
```

## Synthetic smoke test (Stage 0)

1. Create/activate a Python 3.12 virtual environment and install pinned dependencies:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements/lock.txt
pip install -e . --no-deps
```

2. Run the end-to-end synthetic toy pipeline (one command):

```powershell
python -m src.toy_run --config config/toy.yaml
```

3. Run the test suite:

```powershell
pytest
```

## Existing EIA Energy Pilot

The futures pilot provides real examples for testing missing prices and
contract switches. The full commodity study is a later extension.

Fetch the four nearest daily futures series for WTI crude oil, Henry Hub natural
gas and NY Harbor heating oil, then build the 2000–2022 development datasets:

```powershell
python -m src.data.eia_energy --download
```

Reuse the snapshot path printed by the command with `--snapshot <path>` for an
offline rerun. The raw HTML and checksum manifest are under `data/raw/eia/`.
The command writes three Parquet files under `data/processed/eia_energy/` and
the quality report at `reports/eia_energy.md`.

The report lists data gaps, price checks and example rolls. The command writes
diagnostic datasets and exits with code 1 when the pilot needs review. Check
`pilot_quality` before using the Parquet files for strategy research.
