"""Controlled C4.5 surrogate using scikit-learn DecisionTreeClassifier.

Freund & Schapire (1996, Section 3.1) used Quinlan's C4.5 with default pruning turned on
and boosting by resampling. Here we use DecisionTreeClassifier(criterion="entropy") with
cost-complexity pruning (ccp_alpha) and train-only preprocessing (median imputation +
one-hot encoding for categoricals + missing indicators).
"""

from __future__ import annotations

from typing import Sequence

import numpy as np
from sklearn.tree import DecisionTreeClassifier


class TrainOnlyPreprocessor:
    """Fit imputation and one-hot encoding strictly on X_train."""

    def __init__(self, categorical_cols: Sequence[int]) -> None:
        self.categorical_set = set(categorical_cols)
        self.n_features: int = 0
        self.medians: dict[int, float] = {}
        self.categories: dict[int, list[str]] = {}
        self.missing_cols: list[int] = []

    def fit(self, X: Sequence[Sequence[float | str | None]]) -> "TrainOnlyPreprocessor":
        self.n_features = len(X[0]) if X else 0
        self.medians.clear()
        self.categories.clear()
        self.missing_cols.clear()

        for j in range(self.n_features):
            col = [row[j] for row in X]
            has_missing = any(v is None for v in col)
            if has_missing:
                self.missing_cols.append(j)
            if j in self.categorical_set:
                self.categories[j] = sorted({v for v in col if v is not None})
            else:
                valid = [v for v in col if v is not None]
                self.medians[j] = float(np.median(valid)) if valid else 0.0
        return self

    def transform(self, X: Sequence[Sequence[float | str | None]]) -> np.ndarray:
        n = len(X)
        parts: list[np.ndarray] = []
        for j in range(self.n_features):
            col = [row[j] for row in X]
            if j in self.categorical_set:
                cats = self.categories[j]
                cat_to_idx = {c: i for i, c in enumerate(cats)}
                # Include an extra column for missing/unseen category
                mat = np.zeros((n, len(cats) + 1), dtype=np.float32)
                for i, v in enumerate(col):
                    idx = cat_to_idx.get(v, len(cats))
                    mat[i, idx] = 1.0
                parts.append(mat)
            else:
                med = self.medians[j]
                arr = np.array([med if v is None else float(v) for v in col], dtype=np.float32)
                parts.append(arr[:, None])
                if j in self.missing_cols:
                    miss = np.array([1.0 if v is None else 0.0 for v in col], dtype=np.float32)
                    parts.append(miss[:, None])
        return np.hstack(parts) if parts else np.zeros((n, 0), dtype=np.float32)


class PrunedDecisionTree:
    """Wrapper around sklearn DecisionTreeClassifier as a controlled surrogate for C4.5."""

    def __init__(
        self,
        ccp_alpha: float = 0.0005,
        criterion: str = "entropy",
        random_state: int | None = None,
    ) -> None:
        self.ccp_alpha = ccp_alpha
        self.criterion = criterion
        self.random_state = random_state
        self.clf: DecisionTreeClassifier | None = None
        self.classes_: np.ndarray | None = None

    def fit_array(
        self,
        X_num: np.ndarray,
        y_idx: np.ndarray,
        sample_weight: np.ndarray | None = None,
    ) -> "PrunedDecisionTree":
        self.clf = DecisionTreeClassifier(
            criterion=self.criterion,
            ccp_alpha=self.ccp_alpha,
            random_state=self.random_state,
        )
        self.clf.fit(X_num, y_idx, sample_weight=sample_weight)
        self.classes_ = self.clf.classes_
        return self

    def predict_indices_array(self, X_num: np.ndarray) -> np.ndarray:
        assert self.clf is not None
        return self.clf.predict(X_num).astype(np.int32)

