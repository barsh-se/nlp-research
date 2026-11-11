from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from scipy import sparse
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.preprocessing import StandardScaler

from marketnlp.text import lexical_features, normalize_text


@dataclass
class FeatureBuilder:
    """Fit text vocabulary and numeric scaling on a training sample only."""

    max_features: int = 2500
    min_df: int = 3
    ngram_range: tuple[int, int] = (1, 2)

    def __post_init__(self) -> None:
        self.vectorizer = TfidfVectorizer(
            max_features=self.max_features,
            min_df=self.min_df,
            ngram_range=self.ngram_range,
            sublinear_tf=True,
            strip_accents="unicode",
        )
        self.scaler = StandardScaler()
        self._is_fit = False

    def fit_transform(self, documents: pd.DataFrame) -> sparse.csr_matrix:
        texts = documents["text"].map(normalize_text)
        text_matrix = self.vectorizer.fit_transform(texts)
        numeric = self.scaler.fit_transform(lexical_features(documents))
        self._is_fit = True
        return sparse.hstack([text_matrix, sparse.csr_matrix(numeric)], format="csr")

    def transform(self, documents: pd.DataFrame) -> sparse.csr_matrix:
        if not self._is_fit:
            raise RuntimeError("FeatureBuilder must be fitted before transform")
        texts = documents["text"].map(normalize_text)
        text_matrix = self.vectorizer.transform(texts)
        numeric = self.scaler.transform(lexical_features(documents))
        return sparse.hstack([text_matrix, sparse.csr_matrix(numeric)], format="csr")

    @property
    def feature_names(self) -> list[str]:
        return list(self.vectorizer.get_feature_names_out()) + [
            "log_word_count",
            "uncertainty_share",
            "positive_share",
            "net_tone",
            "numeric_share",
        ]


def vocabulary_drift(
    train_matrix: sparse.csr_matrix,
    test_matrix: sparse.csr_matrix,
) -> dict[str, float]:
    """Report sparse-vector drift diagnostics without inspecting test labels."""
    train_mean = np.asarray(train_matrix.mean(axis=0)).ravel()
    test_mean = np.asarray(test_matrix.mean(axis=0)).ravel()
    cosine = float(
        np.dot(train_mean, test_mean)
        / max(np.linalg.norm(train_mean) * np.linalg.norm(test_mean), 1e-12)
    )
    return {
        "feature_distribution_cosine": cosine,
        "train_nonzero_share": float(train_matrix.getnnz() / np.prod(train_matrix.shape)),
        "test_nonzero_share": float(test_matrix.getnnz() / np.prod(test_matrix.shape)),
    }
