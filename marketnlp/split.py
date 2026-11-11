from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd


@dataclass(frozen=True)
class Fold:
    fold: int
    train: np.ndarray
    test: np.ndarray
    train_end: pd.Timestamp
    test_start: pd.Timestamp


def purged_walk_forward_splits(
    accepted_at: pd.Series,
    n_splits: int = 4,
    min_train_events: int = 180,
    embargo_days: int = 5,
) -> list[Fold]:
    """Create expanding-window folds with a calendar embargo before each test set."""
    dates = pd.to_datetime(accepted_at, utc=True).dt.tz_convert(None).reset_index(drop=True)
    order = np.argsort(dates.to_numpy())
    if len(order) <= min_train_events:
        raise ValueError("Not enough events for the requested initial training window")
    test_size = max((len(order) - min_train_events) // n_splits, 1)
    folds: list[Fold] = []
    for fold_number in range(n_splits):
        test_begin = min_train_events + fold_number * test_size
        test_end = len(order) if fold_number == n_splits - 1 else test_begin + test_size
        test = order[test_begin:test_end]
        if len(test) == 0:
            continue
        test_start = dates.iloc[test].min()
        cutoff = test_start - pd.Timedelta(days=embargo_days)
        train = order[(dates.iloc[order] < cutoff).to_numpy()]
        if len(train) == 0:
            continue
        folds.append(Fold(fold_number + 1, train, test, dates.iloc[train].max(), test_start))
    return folds
