"""Fold-local FX logistic fitting and auditable, causal forecasts."""

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, log_loss, roc_auc_score
from sklearn.preprocessing import StandardScaler


def logistic_panel(midpoints: pd.DataFrame, settings: dict, horizon: int) -> pd.DataFrame:
    """Use the scheduled weekday grid for both trailing features and future labels."""
    fast, slow = settings["vol_windows"]
    fast_min, slow_min = settings["vol_min_observations"]
    future = midpoints.shift(-horizon)
    labels = (
        future.gt(midpoints)
        .astype(float)
        .where(future.notna() & midpoints.notna() & future.ne(midpoints))
    )
    frames = {}
    for pair, midpoint in midpoints.items():
        daily = midpoint.pct_change(fill_method=None)
        short_vol = daily.rolling(fast, min_periods=fast_min).std()
        long_vol = daily.rolling(slow, min_periods=slow_min).std()
        features = {
            f"return_{window}": midpoint.div(midpoint.shift(window)).sub(1)
            for window in settings["return_windows"]
        }
        frames[pair] = pd.DataFrame(
            {
                **features,
                "volatility": long_vol,
                "volatility_ratio": short_vol.div(long_vol.where(long_vol > 0)),
                "target": labels[pair],
            }
        )
    return pd.concat(frames, names=["pair", "session_date"]).swaplevel().sort_index()


def fold_panel(panel: pd.DataFrame, folds: pd.DataFrame) -> pd.DataFrame:
    """Record exact eligible rows, with ineligible labels withheld from the fitter."""
    frames = {}
    for fold, dates in folds.groupby(level="fold", sort=False):
        rows = panel.join(dates.droplevel("fold"), on="session_date", how="inner")
        rows["target"] = rows["target"].where(rows["label_eligible"])
        rows["features_complete"] = np.isfinite(rows[panel.columns.drop("target")]).all(axis=1)
        rows["used_for_fit"] = (
            rows["role"].eq("train") & rows["features_complete"] & rows["target"].notna()
        )
        frames[fold] = rows
    return pd.concat(frames, names=["fold"])


def walk_forward_logistic(rows, features, settings, *, shuffle=False):
    """Fit and predict one candidate or prespecified diagnostic."""
    rng = np.random.default_rng(settings["seed"])
    predictions, fitting = [], {}
    for fold, frame in rows.groupby(level="fold", sort=False):
        train = frame.loc[frame["used_for_fit"]]
        test = frame.loc[frame["role"].eq("test")].copy()
        test_dates = test.index.get_level_values("session_date")
        if (train["label_end"] >= min(test_dates)).any():
            raise ValueError("A training outcome reaches its forward test block.")
        eligible = test["features_complete"]
        target = train["target"].astype(int)
        if target.nunique() != 2 or not eligible.any():
            raise ValueError(f"{fold} needs both training classes and predictable rows.")
        fitted_target = (
            target.groupby(level="pair").transform(lambda group: rng.permutation(group))
            if shuffle
            else target
        )
        scaler = StandardScaler()
        normalized = scaler.fit_transform(train[features])
        model = LogisticRegression(C=settings["C"], solver="lbfgs", max_iter=1000)
        model.fit(normalized, fitted_target)
        test["probability_up"] = np.nan
        test.loc[eligible, "probability_up"] = model.predict_proba(
            scaler.transform(test.loc[eligible, features])
        )[:, 1]
        test["train_up_rate"] = float(target.mean())
        fitting[fold] = {
            "train_rows": len(train),
            "last_train_signal": str(max(train.index.get_level_values("session_date")).date()),
            "last_train_label": str(train["label_end"].max().date()),
            "test_rows": len(test),
            "predicted_rows": int(eligible.sum()),
            "train_up_rate": float(target.mean()),
            "intercept": float(model.intercept_[0]),
            "features": {
                name: {"mean": float(mean), "scale": float(scale), "coefficient": float(weight)}
                for name, mean, scale, weight in zip(
                    features, scaler.mean_, scaler.scale_, model.coef_[0], strict=True
                )
            },
        }
        predictions.append(test)
    return pd.concat(predictions), fitting


def forecasts_from_probabilities(probabilities: pd.DataFrame, settings: dict) -> pd.DataFrame:
    raw = probabilities.sub(0.5).div(settings["full_size_probability_distance"]).clip(-1, 1)
    return (
        raw.ewm(alpha=settings["forecast_alpha"], adjust=False, ignore_na=True)
        .mean()
        .where(raw.notna())
    )


def prediction_scores(predictions: pd.DataFrame) -> dict:
    valid = predictions.dropna(subset=["target", "probability_up"])
    actual, probabilities = valid["target"], valid["probability_up"]
    return {
        "labels": len(valid),
        "accuracy": float(accuracy_score(actual, probabilities.ge(0.5))),
        "roc_auc": float(roc_auc_score(actual, probabilities)) if actual.nunique() == 2 else None,
        "log_loss": float(log_loss(actual, probabilities, labels=[0, 1])),
        "constant_log_loss": float(log_loss(actual, valid["train_up_rate"], labels=[0, 1])),
    }
