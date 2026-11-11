import pandas as pd
import pytest

from marketnlp.data import synthetic_dataset, validate_documents


def test_synthetic_dataset_is_deterministic():
    left = synthetic_dataset(n_issuers=5, n_periods=6, seed=4)
    right = synthetic_dataset(n_issuers=5, n_periods=6, seed=4)
    pd.testing.assert_frame_equal(left.documents, right.documents)
    pd.testing.assert_frame_equal(left.returns, right.returns)


def test_document_timestamp_cannot_precede_period_end():
    documents = synthetic_dataset(n_issuers=2, n_periods=3).documents
    documents.loc[0, "accepted_at"] = pd.Timestamp("2000-01-01", tz="UTC")
    with pytest.raises(ValueError, match="accepted_at"):
        validate_documents(documents)


def test_document_ids_are_unique():
    documents = synthetic_dataset(n_issuers=2, n_periods=3).documents
    documents.loc[1, "document_id"] = documents.loc[0, "document_id"]
    with pytest.raises(ValueError, match="unique"):
        validate_documents(documents)
