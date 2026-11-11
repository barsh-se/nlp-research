from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from marketnlp.data import ResearchDataset, validate_documents
from marketnlp.evaluation import bootstrap_rank_ic, event_portfolio_metrics, regression_metrics
from marketnlp.features import FeatureBuilder, vocabulary_drift
from marketnlp.labels import event_labels
from marketnlp.model import FilingReturnModel
from marketnlp.split import purged_walk_forward_splits


@dataclass(frozen=True)
class ResearchResult:
    predictions: pd.DataFrame
    fold_metrics: pd.DataFrame
    summary: pd.DataFrame
    coefficients: pd.DataFrame
    drift: pd.DataFrame


def run_walk_forward(
    dataset: ResearchDataset,
    *,
    horizon_days: int = 5,
    embargo_days: int = 5,
    min_train_events: int = 180,
    n_splits: int = 4,
    max_features: int = 2500,
    min_df: int = 3,
    ngram_range: tuple[int, int] = (1, 2),
    alpha: float = 8.0,
    quantile: float = 0.2,
    round_trip_cost_bps: float = 15.0,
) -> ResearchResult:
    """Run point-in-time feature fitting, model fitting and OOS evaluation."""
    documents = validate_documents(dataset.documents)
    target = event_labels(documents, dataset.returns, dataset.market_returns, horizon_days)
    valid = target.notna()
    documents = documents.loc[valid].reset_index(drop=True)
    target = target.loc[valid].reset_index(drop=True)
    folds = purged_walk_forward_splits(
        documents["accepted_at"], n_splits, min_train_events, embargo_days
    )
    prediction_rows: list[pd.DataFrame] = []
    metric_rows: list[dict[str, float]] = []
    coefficient_rows: list[dict[str, object]] = []
    drift_rows: list[dict[str, float]] = []
    for fold in folds:
        train_docs, test_docs = documents.iloc[fold.train], documents.iloc[fold.test]
        builder = FeatureBuilder(max_features, min_df, ngram_range)
        x_train = builder.fit_transform(train_docs)
        x_test = builder.transform(test_docs)
        model = FilingReturnModel(alpha).fit(x_train, target.iloc[fold.train].to_numpy())
        prediction = model.predict(x_test)
        baseline = np.repeat(target.iloc[fold.train].mean(), len(fold.test))
        metrics = regression_metrics(target.iloc[fold.test].to_numpy(), prediction)
        metrics.update(
            {
                "fold": float(fold.fold),
                "n_train": float(len(fold.train)),
                "n_test": float(len(fold.test)),
                "baseline_rmse": float(
                    np.sqrt(np.mean((target.iloc[fold.test].to_numpy() - baseline) ** 2))
                ),
            }
        )
        metric_rows.append(metrics)
        fold_predictions = test_docs[["document_id", "cik", "ticker", "accepted_at"]].copy()
        fold_predictions["fold"] = fold.fold
        fold_predictions["target"] = target.iloc[fold.test].to_numpy()
        fold_predictions["prediction"] = prediction
        prediction_rows.append(fold_predictions)
        largest = model.largest_coefficients(builder.feature_names)
        for rank, (feature, coefficient) in enumerate(largest, 1):
            coefficient_rows.append(
                {
                    "fold": fold.fold,
                    "importance_rank": rank,
                    "feature": feature,
                    "coefficient": coefficient,
                }
            )
        drift_rows.append({"fold": float(fold.fold), **vocabulary_drift(x_train, x_test)})

    predictions = pd.concat(prediction_rows, ignore_index=True)
    metrics = pd.DataFrame(metric_rows)
    overall = regression_metrics(
        predictions["target"].to_numpy(), predictions["prediction"].to_numpy()
    )
    overall.update(event_portfolio_metrics(predictions, quantile, round_trip_cost_bps))
    overall.update(bootstrap_rank_ic(predictions))
    overall["n_oos_events"] = float(len(predictions))
    return ResearchResult(
        predictions=predictions,
        fold_metrics=metrics,
        summary=pd.DataFrame([overall]),
        coefficients=pd.DataFrame(coefficient_rows),
        drift=pd.DataFrame(drift_rows),
    )
