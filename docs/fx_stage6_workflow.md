# Stage 6 logistic run and notebook

From the repository root, with the project virtual environment active and
the audited development inputs in place, run the frozen first comparison.

```powershell
python -m pip install -r requirements/lock.txt -r requirements/ml.txt
python -m src.fx_logistic
```

The command prints the report path under `reports/fx_stage6`. The run
includes a chart, prediction and trade ledgers, fold membership, the trial
manifest and a log in `experiments/fx_trials.sqlite3`. To verify a run,
pass `--replay-of` with its `manifest.json` path. The replay checks the
scores and audit fingerprints against the supplied run.

Open the [Stage 6 notebook](../notebooks/fx_stage6_review.ipynb) to see the
saved scorecard and chart. Rerunning it with the project Python kernel uses
the [published score snapshot](results/fx_stage6_logistic.json) when the
official local run artifacts are absent. Use a kernel from the project
environment. Install `jupyterlab` in that environment if you need to launch
Jupyter locally.

Set `RUN_ID` in the first code cell to inspect another completed local run.
The prediction preview uses that run's local Parquet file. Commit only the
published scorecard and chart outputs. Keep the per-prediction preview and
vendor data local. The training and backtest live in the CLI.

For compact inspection, read the outline, then read only the relevant cell.

```powershell
python notebooks/inspect_notebook.py notebooks/fx_stage6_review.ipynb
python notebooks/inspect_notebook.py notebooks/fx_stage6_review.ipynb --cell scorecard
```

Both commands skip saved outputs. Use `--offset` and `--limit` to page
through a long notebook or cell. For a run artifact, read Parquet schema
and row count first, then select the columns and a small sample you need.

## Inspect the forecast and London entry timing

From the repository root, with the original run and the six-pair
development data available, run:

```powershell
python -m src.fx_logistic_diagnose
```

The command checks the original manifest, forecast ledger and fold membership
against the published SHA-256 values, then compares the original five-day
target with a target that starts at the London midpoint. It uses the same
ending price for both and keeps the existing forecasts. Use `--run` if the
original run directory lives elsewhere. The [diagnostic report](results/fx_stage6_diagnostics.md)
is available in Git.
