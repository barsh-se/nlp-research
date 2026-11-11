import pandas as pd

from marketnlp.data import synthetic_dataset
from marketnlp.labels import event_labels
from marketnlp.split import purged_walk_forward_splits


def test_label_uses_returns_strictly_after_acceptance_date():
    dataset = synthetic_dataset(n_issuers=3, n_periods=6)
    labels = event_labels(dataset.documents, dataset.returns, dataset.market_returns, 5)
    assert labels.notna().all()
    changed = dataset.returns.copy()
    first = dataset.documents.iloc[0]
    event_date = first.accepted_at.tz_convert(None).normalize()
    changed.loc[event_date, first.ticker] = 10.0
    relabeled = event_labels(dataset.documents, changed, dataset.market_returns, 5)
    assert labels.iloc[0] == relabeled.iloc[0]


def test_walk_forward_is_chronological_and_embargoed():
    dates = pd.Series(pd.date_range("2020-01-01", periods=60, freq="D", tz="UTC"))
    folds = purged_walk_forward_splits(dates, n_splits=3, min_train_events=30, embargo_days=4)
    assert len(folds) == 3
    for fold in folds:
        assert fold.train_end < fold.test_start - pd.Timedelta(days=3)
