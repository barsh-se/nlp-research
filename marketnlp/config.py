from __future__ import annotations

from pathlib import Path

import yaml


def load_config(path: str | Path) -> dict[str, object]:
    with Path(path).open(encoding="utf-8") as handle:
        config = yaml.safe_load(handle)
    if not isinstance(config, dict):
        raise ValueError("Configuration root must be a mapping")
    return config


def pipeline_kwargs(config: dict[str, object]) -> dict[str, object]:
    tfidf = dict(config.get("tfidf", {}))
    model = dict(config.get("model", {}))
    portfolio = dict(config.get("portfolio", {}))
    return {
        "horizon_days": int(config.get("label_horizon_days", 5)),
        "embargo_days": int(config.get("embargo_days", 5)),
        "min_train_events": int(config.get("min_train_events", 180)),
        "n_splits": int(config.get("n_splits", 4)),
        "max_features": int(tfidf.get("max_features", 2500)),
        "min_df": int(tfidf.get("min_df", 3)),
        "ngram_range": tuple(tfidf.get("ngram_range", [1, 2])),
        "alpha": float(model.get("alpha", 8.0)),
        "quantile": float(portfolio.get("quantile", 0.2)),
        "round_trip_cost_bps": float(portfolio.get("round_trip_cost_bps", 15.0)),
    }
