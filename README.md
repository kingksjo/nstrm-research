# nstrm-research

Daily FX research on whether a machine-learning model improves a simple trend
rule after trading and overnight financing costs. See the [FX-first research plan](systematic-trading-research-plan.md).

## Current milestone

Build a one-month EUR/USD and USD/JPY sample from Dukascopy bid and ask quotes.
Sample daily signals at 5 p.m. New York and test next-session execution quotes
at 8 a.m. London. Check overnight financing coverage and use the documented
rate proxy if needed. The [research decisions](docs/decisions.md) also record
the four additional pairs to validate before the ML stage.

Run the Stage 1 quote pilot from the repo root.

```powershell
python -m src.data.dukascopy_fx --download
```

If the download is interrupted, the same command reuses completed hourly
files. After the download completes, pass the printed `--snapshot <path>`
for an offline rerun. Raw files and their checksums go under
`data/raw/dukascopy_fx/`, daily Parquet files under
`data/processed/dukascopy_fx/`, and the quote coverage report is
`reports/dukascopy_fx.md`.

## Stage 0 Quickstart

1. Create/activate a Python 3.11+ virtual environment and install pinned dependencies:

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

## Documentation & Outputs

- Written decisions and stage findings: [docs/](docs/README.md)
- Generated charts and tables (gitignored): `reports/`
- Experiment run log: `experiments/trial_log.csv`
