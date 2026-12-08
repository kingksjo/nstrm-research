"""Exercise the Stage 2 simulator on development inputs with a fixed-position control."""

import argparse
import json
from pathlib import Path

import pandas as pd

from src.config import hash_config, load_config
from src.data.fx_backtest import PAIRS, load_fx_development
from src.engine.fx import FxSettings, run_fx_backtest
from src.repro import get_git_info, hash_dataframe


def run_smoke(config_path: Path, output: Path) -> dict:
    config = load_config(config_path)
    if tuple(config["universe"]["markets"]) != PAIRS:
        raise ValueError("The Stage 2 control uses EURUSD and USDJPY in that order.")
    settings = FxSettings(**config["portfolio"], **config["windows"], **config["costs"])
    dates = config["dates"]
    sessions = load_fx_development(
        Path(config["data"]["quotes"]),
        Path(config["data"]["financing"]),
        dates["start"],
        dates["end"],
    )
    control = pd.DataFrame(1_000.0, index=sessions["EURUSD"].index, columns=list(PAIRS))
    # Open a small position and close it near the end to exercise both sides.
    if len(control) < 3:
        raise ValueError(
            "The FX control needs at least three weekdays to open and close positions."
        )
    control.iloc[max(1, len(control) - 5) :] = 0.0
    result = run_fx_backtest(sessions, target_units=control, settings=settings)
    git = get_git_info()
    summary = {
        "experiment": config["experiment"]["name"],
        "config_hash": hash_config(config),
        "git_commit": git.commit,
        "git_dirty": git.dirty,
        "data_fingerprints": {pair: hash_dataframe(sessions[pair]) for pair in PAIRS},
        "first_session": str(control.index[0].date()),
        "last_session": str(control.index[-1].date()),
        "sessions": len(control),
        "fills": len(result.fills),
        "sessions_with_missing_marks": int((~result.portfolio["mark_complete"]).sum()),
    }
    output.mkdir(parents=True, exist_ok=True)
    result.fills.to_parquet(output / "fills.parquet", index=False)
    result.by_pair.to_parquet(output / "pair_ledger.parquet")
    result.portfolio.to_parquet(output / "portfolio_ledger.parquet")
    (output / "verification.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=Path("config/fx_stage2.yaml"))
    parser.add_argument("--output", type=Path, default=Path("reports/fx_stage2"))
    args = parser.parse_args()
    summary = run_smoke(args.config, args.output)
    print(
        f"Stage 2 control: {summary['sessions']} sessions, {summary['fills']} fills, "
        f"{summary['sessions_with_missing_marks']} sessions with incomplete marks. "
        f"Ledgers: {args.output}"
    )


if __name__ == "__main__":
    main()
