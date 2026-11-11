from __future__ import annotations

from pathlib import Path

import pandas as pd

from marketnlp.config import pipeline_kwargs
from marketnlp.data import synthetic_dataset
from marketnlp.pipeline import ResearchResult, run_walk_forward


def run_demo(config: dict[str, object]) -> ResearchResult:
    dataset = synthetic_dataset(
        n_issuers=int(config.get("n_issuers", 36)),
        n_periods=int(config.get("n_periods", 18)),
        seed=int(config.get("seed", 17)),
    )
    return run_walk_forward(dataset, **pipeline_kwargs(config))


def sensitivity_grid(config: dict[str, object]) -> pd.DataFrame:
    rows = []
    for alpha in (2.0, 8.0, 24.0):
        for max_features in (25, 75, 250):
            varied = {
                **config,
                "model": {"alpha": alpha},
                "tfidf": {
                    **dict(config.get("tfidf", {})),
                    "max_features": max_features,
                },
            }
            result = run_demo(varied)
            row = result.summary.iloc[0].to_dict()
            rows.append({"alpha": alpha, "max_features": max_features, **row})
    return pd.DataFrame(rows)


def save_results(config: dict[str, object], output: str | Path) -> pd.DataFrame:
    destination = Path(output)
    destination.mkdir(parents=True, exist_ok=True)
    result = run_demo(config)
    result.predictions.to_csv(destination / "oos_predictions.csv", index=False)
    result.fold_metrics.to_csv(destination / "walk_forward_metrics.csv", index=False)
    result.summary.to_csv(destination / "summary.csv", index=False)
    result.coefficients.to_csv(destination / "coefficient_audit.csv", index=False)
    result.drift.to_csv(destination / "feature_drift.csv", index=False)
    sensitivity_grid(config).to_csv(destination / "sensitivity_grid.csv", index=False)
    caveats = pd.DataFrame(
        [
            {
                "check": "synthetic_data",
                "status": "demo_only",
                "interpretation": "Software validation, not investment evidence.",
            },
            {
                "check": "point_in_time_text",
                "status": "implemented",
                "interpretation": "Features are fitted inside each historical training fold.",
            },
            {
                "check": "price_and_universe_data",
                "status": "vendor_required",
                "interpretation": (
                    "Use survivorship-free returns and historical identifiers for live research."
                ),
            },
            {
                "check": "multiple_testing",
                "status": "review_required",
                "interpretation": "Treat the grid as diagnostics, not independent discoveries.",
            },
        ]
    )
    caveats.to_csv(destination / "research_caveats.csv", index=False)
    return result.summary
