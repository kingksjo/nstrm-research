# nstrm-research

An FX-first study of whether machine learning can improve a simple currency
trend rule after trading and overnight financing costs. The longer-term goal
is to validate an algorithm for a forex trading bot.

## Current result

The first Stage 6 logistic model trailed the six-pair trend rule on the same
179 forward dates in 2024. The model lost **2.17%** after modeled costs and
the trend rule gained **0.69%**. Stage 6 closes with trend as the benchmark.
The 2025 holdout remains locked.

**Next milestone.** Audit earlier FX data for all six pairs, then replay the
frozen trend benchmark across the verified history. See the
[forex bot research path](systematic-trading-research-plan.md#forex-bot-research-path).

| Start here | What it contains |
| --- | --- |
| [Stage 6 notebook](notebooks/fx_stage6_review.ipynb) | Saved scorecard and equity chart, visible without market data |
| [Stage 6 follow-up](docs/results/fx_stage6_diagnostics.md) | Forecast quality by quarter and the effect of entering at London |
| [Stage findings](docs/findings.md) | Results and provenance from data validation through the ML comparison |
| [Research plan](systematic-trading-research-plan.md) | Stage goals, protocol and adoption criteria |
| [Stage 6 workflow](docs/fx_stage6_workflow.md) | Replay, inspect and audit the model run |
| [Research runbook](docs/runbook.md) | Data preparation, baseline, benchmarks and earlier stages |

## Run the code

Use Python 3.12 to match the scored environment. From PowerShell in the repo root:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements/lock.txt -r requirements/ml.txt
python -m src.toy_run --config config/toy.yaml
python -m pytest -q
python -m ruff check .
```

The toy run and tests work without vendor data. For the six-pair historical
runs, use the audited local inputs listed in the runbook.

## Find your way around

| Location | Role |
| --- | --- |
| [config/](config/) | Versioned experiment settings and frozen input fingerprints |
| [src/data/](src/data/) | Quotes, financing and input validation |
| [src/engine/](src/engine/) | Order execution, portfolio accounting and costs |
| [src/signals/](src/signals/) and [src/models/](src/models/) | The trend rule and the logistic model |
| [src/evaluation/](src/evaluation/) | Forward splits, metrics, uncertainty and trial logging |
| [docs/](docs/) | Research decisions, findings and workflows |

Market data, detailed reports and the SQLite experiment log are local files
under `data/`, `reports/` and `experiments/`. The repository includes aggregate
research findings and the notebook preview.
