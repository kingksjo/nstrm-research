# nstrm-research

Daily-bar systematic trading research pipeline (commodities first, FX second), following [systematic-trading-research-plan.md](systematic-trading-research-plan.md).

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

## Documentation & Outputs

- Written decisions and stage findings: [docs/](docs/README.md)
- Generated charts and tables (gitignored): `reports/`
- Experiment run log: `experiments/trial_log.csv`
