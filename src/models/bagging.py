"""From-scratch implementation of Bagging (Breiman, 1996; Freund & Schapire, 1996 Section 3.2).

Supports both:
- Standard Bagging (ordinary error): bootstrap sample of m examples, unweighted majority vote.
- Pseudo-loss Bagging (Section 3.2, p. 5-6): bootstrap sample of |B| = m(k-1) mislabels
  drawn uniformly with replacement from B, combined by unweighted sum of plausibility vectors.
"""

from __future__ import annotations

from typing import Sequence

import numpy as np

from src.models.decision_tree_wrapper import PrunedDecisionTree, TrainOnlyPreprocessor
from src.models.find_decile import FeatureTable, FindDecile


class BaggingClassifierScratch:
    """Bagging ensemble matching Freund & Schapire (1996, Section 3.2)."""

    def __init__(
        self,
        n_rounds: int = 100,
        base_learner: str = "find_decile",
        use_pseudoloss: bool = False,
        num_quantiles: int | None = 10,
        ccp_alpha: float = 0.0005,
        random_state: int = 24127231,
    ) -> None:
        self.n_rounds = n_rounds
        self.base_learner = base_learner
        self.use_pseudoloss = use_pseudoloss
        self.num_quantiles = num_quantiles
        self.ccp_alpha = ccp_alpha
        self.random_state = random_state

        self.classes_: tuple[str, ...] = ()
        self.n_classes_: int = 0
        self.learners_: list[FindDecile | PrunedDecisionTree] = []
        self.preprocessor_: TrainOnlyPreprocessor | None = None

    def fit(
        self,
        X: Sequence[Sequence[float | str | None]],
        y: Sequence[str],
        categorical_cols: Sequence[int],
        classes: Sequence[str],
    ) -> "BaggingClassifierScratch":
        self.classes_ = tuple(classes)
        self.n_classes_ = len(self.classes_)
        k = self.n_classes_
        class_to_idx = {c: i for i, c in enumerate(self.classes_)}
        y_idx = np.array([class_to_idx[label] for label in y], dtype=np.int32)
        m = len(y_idx)

        rng = np.random.default_rng(self.random_state)
        self.learners_ = []

        if self.base_learner == "find_decile":
            table = FeatureTable(X, y, categorical_cols, self.classes_, num_quantiles=self.num_quantiles)
            if self.use_pseudoloss:
                # Bootstrap |B| = m(k-1) mislabels uniformly with replacement from B.
                # Using integers + bincount is mathematically identical to multinomial(n, uniform)
                # and ~30x faster for large |B| (e.g. letter-recognit: |B| = 400,000).
                n_mislabels = m * (k - 1)
                valid_mask = np.ones((m, k), dtype=bool)
                valid_mask[np.arange(m), y_idx] = False
                valid_flat_idx = np.flatnonzero(valid_mask)
                inv_n = 1.0 / float(n_mislabels)
                for _ in range(self.n_rounds):
                    sampled = rng.integers(0, n_mislabels, size=n_mislabels)
                    counts = np.bincount(sampled, minlength=n_mislabels)
                    D_boot = np.zeros(m * k, dtype=np.float64)
                    D_boot[valid_flat_idx] = counts * inv_n
                    learner = FindDecile(num_quantiles=self.num_quantiles).fit_pseudoloss(
                        table, D_boot.reshape(m, k)
                    )
                    self.learners_.append(learner)
            else:
                for _ in range(self.n_rounds):
                    sample_idx = rng.integers(0, m, size=m)
                    counts = np.bincount(sample_idx, minlength=m).astype(np.float64)
                    learner = FindDecile(num_quantiles=self.num_quantiles).fit_error(table, counts / m)
                    self.learners_.append(learner)
        elif self.base_learner == "decision_tree":
            self.preprocessor_ = TrainOnlyPreprocessor(categorical_cols).fit(X)
            X_num = self.preprocessor_.transform(X)
            for _ in range(self.n_rounds):
                sample_idx = rng.integers(0, m, size=m)
                learner = PrunedDecisionTree(
                    ccp_alpha=self.ccp_alpha,
                    random_state=int(rng.integers(0, 2**31 - 1)),
                ).fit_array(X_num[sample_idx], y_idx[sample_idx])
                self.learners_.append(learner)
        else:
            raise ValueError(f"Unknown base_learner: {self.base_learner}")

        return self

    def predict_indices(self, X: Sequence[Sequence[float | str | None]]) -> np.ndarray:
        n = len(X)
        scores = np.zeros((n, self.n_classes_), dtype=np.float64)
        X_num = self.preprocessor_.transform(X) if self.preprocessor_ is not None else None
        for learner in self.learners_:
            if isinstance(learner, FindDecile):
                if self.use_pseudoloss:
                    scores += learner.predict_plausibility(X)
                else:
                    preds = learner.predict_indices(X)
                    scores[np.arange(n), preds] += 1.0
            else:
                assert X_num is not None
                preds = learner.predict_indices_array(X_num)
                scores[np.arange(n), preds] += 1.0
        return np.argmax(scores, axis=1).astype(np.int32)

    def predict(self, X: Sequence[Sequence[float | str | None]]) -> list[str]:
        preds = self.predict_indices(X)
        return [self.classes_[i] for i in preds]

