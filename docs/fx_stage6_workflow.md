# Stage 6 logistic run and notebook

From the repository root, with the project virtual environment active and
the audited development inputs in place, run the frozen first comparison.

```powershell
python -m pip install -r requirements/ml.txt
python -m src.fx_logistic
```

The command prints the report path under `reports/fx_stage6`. The run
includes a chart, prediction and trade ledgers, fold membership, the trial
manifest and a log in `experiments/fx_trials.sqlite3`. To verify a run,
pass `--replay-of` with its `manifest.json` path. The replay checks the
scores and audit fingerprints against the supplied run.

Open `notebooks/fx_stage6_review.ipynb` in Jupyter with the project Python
kernel to browse the scorecard and chart. It reads the latest completed
score by default. Set `RUN_ID` in the first code cell to review a specific
run. The training and backtest live in the CLI. Save the notebook with
outputs cleared so they stay in the run directory.

For compact inspection, read the outline, then read only the relevant cell.

```powershell
python notebooks/inspect_notebook.py notebooks/fx_stage6_review.ipynb
python notebooks/inspect_notebook.py notebooks/fx_stage6_review.ipynb --cell scorecard
```

Both commands skip saved outputs. Use `--offset` and `--limit` to page
through a long notebook or cell. For a run artifact, read Parquet schema
and row count first, then select the columns and a small sample you need.
