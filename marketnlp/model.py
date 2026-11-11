from __future__ import annotations

import numpy as np
from scipy import sparse
from sklearn.linear_model import Ridge


class FilingReturnModel:
    """Regularized linear model whose coefficients remain inspectable."""

    def __init__(self, alpha: float = 8.0):
        self.alpha = alpha
        self.model = Ridge(alpha=alpha, fit_intercept=True)

    def fit(self, features: sparse.csr_matrix, target: np.ndarray) -> FilingReturnModel:
        self.model.fit(features, target)
        return self

    def predict(self, features: sparse.csr_matrix) -> np.ndarray:
        return self.model.predict(features)

    def largest_coefficients(self, names: list[str], n: int = 15) -> list[tuple[str, float]]:
        coefficients = np.asarray(self.model.coef_).ravel()
        indices = np.argsort(np.abs(coefficients))[::-1][:n]
        return [(names[i], float(coefficients[i])) for i in indices]
