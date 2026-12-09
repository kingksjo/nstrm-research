"""Inspect forecast quality and entry timing using the first Stage 6 run."""

import argparse
import json
from hashlib import file_digest
from pathlib import Path

import numpy as np
import pandas as pd

from src.fx_logistic import load_frozen_logistic_inputs
from src.models.fx_logistic import prediction_scores

SNAPSHOT = Path("docs/results/fx_stage6_logistic.json")


def _verified(path: Path, expected: str) -> Path:
    with path.open("rb") as handle:
        if file_digest(handle, "sha256").hexdigest() != expected:
            raise ValueError(f"Published run artifact differs: {path}")
    return path


def _price_windows(sessions: dict[str, pd.DataFrame], horizon: int) -> pd.DataFrame:
    frames = {}
    for pair, session in sessions.items():
        midpoint = (session["signal_bid"] + session["signal_ask"]) / 2
        frames[pair] = pd.DataFrame(
            {
                "ny": midpoint,
                "london": (session["london_bid"] + session["london_ask"]) / 2,
                "exit_ny": midpoint.shift(-horizon),
                "cutoff_utc": session["signal_target_utc"],
                "entry_utc": session["london_quote_utc"],
                "exit_utc": session["signal_quote_utc"].shift(-horizon),
                "exit_date": session.index.to_series().shift(-horizon),
            }
        )
    return pd.concat(frames, names=["pair", "session_date"]).swaplevel()


def _paired_targets(rows: pd.DataFrame, prices: pd.DataFrame) -> pd.DataFrame:
    paired = rows.join(prices, validate="many_to_one").dropna(
        subset=["target", "ny", "london", "exit_ny", "entry_utc", "exit_utc"]
    )
    timely = (
        paired["label_end"].eq(paired["exit_date"])
        & paired["cutoff_utc"].lt(paired["entry_utc"])
        & paired["entry_utc"].lt(paired["exit_utc"])
    )
    if "london_quote_utc" in paired:
        timely &= paired["london_quote_utc"].eq(paired["entry_utc"])
    original = paired["exit_ny"].gt(paired["ny"])
    if not (timely & paired["target"].eq(original)).all():
        raise ValueError("An entry or endpoint disagrees with the frozen forecast ledger.")
    paired = paired.loc[paired["exit_ny"].ne(paired["london"])].copy()
    paired["london_target"] = paired["exit_ny"].gt(paired["london"]).astype(float)
    paired["overnight_bps"] = 10_000 * np.log(paired["london"] / paired["ny"])
    paired["post_entry_bps"] = 10_000 * np.log(paired["exit_ny"] / paired["london"])
    return paired


def _timing_row(frame, rates):
    positive = frame["probability_up"].ge(0.5)
    correct_ny = positive.eq(frame["target"])
    correct_london = positive.eq(frame["london_target"])
    before = prediction_scores(frame.assign(train_up_rate=frame["fold"].map(rates["target"])))
    after = prediction_scores(
        frame.assign(
            target=frame["london_target"], train_up_rate=frame["fold"].map(rates["london_target"])
        )
    )
    return {
        "rows": len(frame),
        "flips": int(frame["target"].ne(frame["london_target"]).sum()),
        "ny_only": int((correct_ny & ~correct_london).sum()),
        "london_only": int((correct_london & ~correct_ny).sum()),
        "before": before,
        "after": after,
        "overnight_bps": frame["overnight_bps"].abs().median(),
        "post_entry_bps": frame["post_entry_bps"].abs().median(),
    }


def _loss_gap(score):
    return score["log_loss"] - score["constant_log_loss"]


def diagnostic_report(run: Path, snapshot: dict) -> str:
    manifest = json.loads(
        _verified(run / "manifest.json", snapshot["manifest_sha256"]).read_bytes()
    )
    if manifest["state"] != "completed" or manifest["holdout_scored"]:
        raise ValueError("Use the completed development comparison.")
    sessions, _, protocol, _, _, _ = load_frozen_logistic_inputs(manifest["config"])
    saved = {
        name: pd.read_parquet(_verified(run / name, digest))
        for name, digest in snapshot["artifact_sha256"].items()
    }
    audit = saved["logistic/predictions.parquet"]
    membership = saved["fold_rows.parquet"]
    prices = _price_windows(sessions, protocol["label_horizon_sessions"])
    training = _paired_targets(
        membership.loc[membership["used_for_fit"]].reset_index(level="fold"), prices
    )
    test = audit.loc[audit["label_eligible"] & audit["probability_up"].notna()]
    paired = _paired_targets(test, prices)
    rates = training.groupby("fold")[["target", "london_target"]].mean()
    groups = []
    for number, (start, end) in enumerate(protocol["test_blocks"], start=1):
        fold = f"fold_{number}"
        groups.append(
            (
                f"{start} to {end}",
                audit.loc[audit["fold"].eq(fold)],
                paired.loc[paired["fold"].eq(fold)],
            )
        )
    groups.append(("Pooled", audit, paired))
    lines = [
        "# Stage 6 forecast and entry timing checks",
        "",
        f"Source run `{manifest['run_id']}`. The saved probabilities, test dates and audited "
        "quote snapshot are fixed. This diagnostic uses only development data and fits no model.",
        "",
        "## Did the forecasts hold up across quarters?",
        "",
        "AUC gauges how well the model ranks up moves above down moves. AUC of 0.5 corresponds "
        "to chance ranking. Positive loss gaps mean the forecasts scored worse than the "
        "constant up-rate from the corresponding training fold.",
        "",
        "| Test block | Forecasts with labels | AUC | Model log loss | Constant log loss | Gap |",
        "| --- | ---: | ---: | ---: | ---: | ---: |",
    ]
    for label, original, _ in groups:
        score = prediction_scores(original)
        lines.append(
            f"| {label} | {score['labels']} | {score['roc_auc']:.3f} | "
            f"{score['log_loss']:.3f} | {score['constant_log_loss']:.3f} | "
            f"{_loss_gap(score):+.3f} |"
        )
    lines += [
        "",
        "## How much changed by the London entry?",
        "",
        "Both labels end at the same New York cutoff five scheduled weekdays after the "
        "decision. The original label starts at the decision midpoint. The timing label "
        "starts at the next eligible London midpoint. Both columns use the same pair-date "
        "rows, omitting missing quotes and ties. Constant up-rates use matched training rows "
        "for each label. This checks price direction before costs. Five-day windows overlap.",
        "",
        "| Test block | Paired labels | Direction flips | NY AUC | London AUC | "
        "NY loss gap | London loss gap |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for label, _, sample in groups:
        result = _timing_row(sample, rates)
        before, after = result["before"], result["after"]
        lines.append(
            f"| {label} | {result['rows']} | {result['flips']} "
            f"({result['flips'] / result['rows']:.1%}) | {before['roc_auc']:.3f} | "
            f"{after['roc_auc']:.3f} | {_loss_gap(before):+.3f} | "
            f"{_loss_gap(after):+.3f} |"
        )
    total = _timing_row(paired, rates)
    lines += [
        "",
        f"At a 50% cutoff, {total['ny_only']} forecasts were right only from New York "
        f"and {total['london_only']} were right only from London. The median absolute "
        f"move to the London entry was {total['overnight_bps']:.1f} basis points. From "
        f"entry to the label endpoint it was {total['post_entry_bps']:.1f} basis points.",
        "",
        "The preregistered trading verdict remains in the "
        "[Stage 6 findings](../findings.md#stage-6--ml-layer-verdict).",
        "",
    ]
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, help="Path to the original local Stage 6 run")
    parser.add_argument("--output", type=Path, help="Write the aggregate Markdown report here")
    args = parser.parse_args()
    snapshot = json.loads(SNAPSHOT.read_text(encoding="utf-8"))
    run = args.run or Path("reports/fx_stage6") / snapshot["run_id"]
    report = diagnostic_report(run, snapshot)
    if args.output is None:
        print(report)
    else:
        args.output.write_text(report, encoding="utf-8")


if __name__ == "__main__":
    main()
