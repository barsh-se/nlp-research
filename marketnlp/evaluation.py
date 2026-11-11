from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from sklearn.metrics import mean_absolute_error, mean_squared_error


def regression_metrics(y_true: np.ndarray, prediction: np.ndarray) -> dict[str, float]:
    """Evaluate magnitude, rank ordering and directional accuracy."""
    correlation = spearmanr(y_true, prediction).statistic
    return {
        "rmse": float(np.sqrt(mean_squared_error(y_true, prediction))),
        "mae": float(mean_absolute_error(y_true, prediction)),
        "rank_ic": float(0.0 if np.isnan(correlation) else correlation),
        "directional_accuracy": float(np.mean(np.sign(y_true) == np.sign(prediction))),
    }


def event_portfolio_metrics(
    frame: pd.DataFrame,
    quantile: float = 0.2,
    round_trip_cost_bps: float = 15.0,
) -> dict[str, float]:
    """Form an equal-count long/short event portfolio from out-of-sample scores."""
    if not 0 < quantile < 0.5:
        raise ValueError("quantile must lie between 0 and 0.5")
    bucket_returns: list[float] = []
    for _, group in frame.groupby("fold"):
        count = max(int(len(group) * quantile), 1)
        ranked = group.sort_values("prediction")
        gross = ranked.tail(count)["target"].mean() - ranked.head(count)["target"].mean()
        bucket_returns.append(float(gross))
    gross_mean = float(np.mean(bucket_returns))
    cost = 2.0 * round_trip_cost_bps / 10_000.0
    net = np.asarray(bucket_returns) - cost
    return {
        "folds": float(len(bucket_returns)),
        "mean_gross_spread": gross_mean,
        "assumed_round_trip_cost": cost,
        "mean_net_spread": float(np.mean(net)),
        "positive_net_fold_share": float(np.mean(net > 0)),
    }


def bootstrap_rank_ic(
    predictions: pd.DataFrame,
    n_bootstrap: int = 500,
    seed: int = 17,
) -> dict[str, float]:
    """Issuer-cluster bootstrap to avoid treating repeat filings as independent."""
    rng = np.random.default_rng(seed)
    issuers = predictions["cik"].unique()
    values = []
    for _ in range(n_bootstrap):
        sampled = rng.choice(issuers, size=len(issuers), replace=True)
        sample = pd.concat([predictions[predictions["cik"] == cik] for cik in sampled])
        value = spearmanr(sample["target"], sample["prediction"]).statistic
        if np.isfinite(value):
            values.append(value)
    low, high = np.quantile(values, [0.025, 0.975])
    return {"rank_ic_ci_low": float(low), "rank_ic_ci_high": float(high)}
