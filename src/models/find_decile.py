"""Find-Decile weak learner: decile-threshold variant of FindAttrTest (Freund & Schapire, 1996).

Supports both ordinary weighted classification error (for AdaBoost.M1 and standard Bagging)
and pseudo-loss over mislabel distributions (for AdaBoost.M2 and pseudo-loss Bagging).
Also supports exhaustive midpoint thresholds (num_quantiles=None) for ablation against
the original FindAttrTest specification.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence

import numpy as np


@dataclass
class _FeatureEncoding:
    """Precomputed bin encoding for a single feature on the training set."""

    attr_idx: int
    is_categorical: bool
    # For numeric: sorted candidate thresholds (shape (q,)); for categorical: unique values (list[str])
    values: np.ndarray | list[str]
    # For numeric: bin indices in 0..q (q+1 means missing).
    # For categorical: category index in 0..q-1 (q means missing).
    bin_indices: np.ndarray
    num_bins: int  # number of non-missing bins (q+1 for numeric, q for categorical)


class FeatureTable:
    """Training-set-only preprocessed representation of features for fast weak-learner search.

    All decile thresholds and category vocabularies are fitted strictly on X_train
    to prevent any data leakage from X_test.
    """

    def __init__(
        self,
        X: Sequence[Sequence[float | str | None]],
        y: Sequence[str],
        categorical_cols: Sequence[int],
        classes: Sequence[str],
        num_quantiles: int | None = 10,
    ) -> None:
        """Fit bin encodings on training data.

        Args:
            X: Training feature rows (float for numeric, str for categorical, None for missing).
            y: Training string labels.
            categorical_cols: Zero-based indices of categorical feature columns.
            classes: Canonical ordered tuple of all class labels for the dataset.
            num_quantiles: Number of quantile intervals (default 10 => 9 decile thresholds:
                10%, 20%, ..., 90%). If None, uses all unique midpoints (exhaustive FindAttrTest).
        """
        self.n_samples = len(X)
        self.n_features = len(X[0]) if self.n_samples else 0
        self.categorical_set = set(categorical_cols)
        self.classes = tuple(classes)
        self.n_classes = len(self.classes)
        self.class_to_idx = {c: idx for idx, c in enumerate(self.classes)}
        self.num_quantiles = num_quantiles

        self.y_idx = np.array([self.class_to_idx[label] for label in y], dtype=np.int32)
        self.encodings: list[_FeatureEncoding] = []

        for j in range(self.n_features):
            col = [row[j] for row in X]
            if j in self.categorical_set:
                cats = sorted({val for val in col if val is not None})
                cat_to_id = {c: idx for idx, c in enumerate(cats)}
                miss_id = len(cats)
                bins = np.array(
                    [miss_id if val is None else cat_to_id[val] for val in col],
                    dtype=np.int32,
                )
                self.encodings.append(
                    _FeatureEncoding(
                        attr_idx=j,
                        is_categorical=True,
                        values=cats,
                        bin_indices=bins,
                        num_bins=len(cats),
                    )
                )
            else:
                valid = np.array([val for val in col if val is not None], dtype=np.float64)
                if valid.size == 0:
                    thresholds = np.array([], dtype=np.float64)
                elif num_quantiles is None:
                    uniq = np.unique(valid)
                    thresholds = 0.5 * (uniq[:-1] + uniq[1:]) if uniq.size > 1 else uniq
                else:
                    probs = np.linspace(1.0 / num_quantiles, 1.0 - 1.0 / num_quantiles, num_quantiles - 1)
                    thresholds = np.unique(np.quantile(valid, probs))
                miss_id = len(thresholds) + 1
                bins = np.empty(self.n_samples, dtype=np.int32)
                if thresholds.size == 0:
                    for i, val in enumerate(col):
                        bins[i] = miss_id if val is None else 0
                else:
                    non_miss_mask = np.array([val is not None for val in col], dtype=bool)
                    bins[~non_miss_mask] = miss_id
                    if non_miss_mask.any():
                        vals_arr = np.array([col[i] for i in np.flatnonzero(non_miss_mask)], dtype=np.float64)
                        # side='left': val <= thresholds[t] iff bin_index <= t
                        bins[non_miss_mask] = np.searchsorted(thresholds, vals_arr, side="left")
                self.encodings.append(
                    _FeatureEncoding(
                        attr_idx=j,
                        is_categorical=False,
                        values=thresholds,
                        bin_indices=bins,
                        num_bins=len(thresholds) + 1,
                    )
                )

    def encode_features(self, X: Sequence[Sequence[float | str | None]]) -> list[list[float | str | None]]:
        """Return raw rows (FindDecile evaluates tests directly on raw values at predict time)."""
        return list(X)


class FindDecile:
    """Single-attribute decision stump with decile thresholds (Find-Decile / FindAttrTest).

    Following Freund & Schapire (1996, Section 3.1):
    - If x[a] is missing (None) -> predict p_missing
    - If a is discrete and x[a] == v, OR a is continuous and x[a] <= v -> predict p0
    - Otherwise -> predict p1

    In ordinary-error mode, p0, p1, p_missing are integer class indices in {0, ..., k-1}.
    In pseudo-loss mode, p0, p1, p_missing are plausibility vectors in [0, 1]^k.
    """

    def __init__(self, num_quantiles: int | None = 10) -> None:
        self.num_quantiles = num_quantiles
        self.attr_idx: int = 0
        self.is_categorical: bool = False
        self.value: float | str | None = None
        self.mode: str = "error"  # "error" or "pseudoloss"
        self.n_classes: int = 0
        self.p0: int | np.ndarray = 0
        self.p1: int | np.ndarray = 0
        self.p_missing: int | np.ndarray = 0
        self.train_loss_: float = 0.5

    def fit_error(self, table: FeatureTable, sample_weights: np.ndarray) -> "FindDecile":
        """Find (a, v, p0, p1, p?) minimizing weighted classification error on `table`."""
        self.mode = "error"
        self.n_classes = table.n_classes
        k = table.n_classes
        y = table.y_idx
        w = np.asarray(sample_weights, dtype=np.float64)
        total_w = float(w.sum())

        # Precompute (m, k) weighted one-hot class matrix
        W_cls = np.zeros((table.n_samples, k), dtype=np.float64)
        W_cls[np.arange(table.n_samples), y] = w
        total_cls = W_cls.sum(axis=0)  # (k,)

        best_correct = -1.0
        best_params = None

        for enc in table.encodings:
            bins = enc.bin_indices
            n_total_bins = enc.num_bins + 1  # last bin is missing
            # Aggregate class weights per bin: shape (n_total_bins, k)
            bin_W = np.zeros((n_total_bins, k), dtype=np.float64)
            np.add.at(bin_W, bins, W_cls)

            miss_W = bin_W[-1]
            miss_best_c = int(np.argmax(miss_W))
            miss_correct = float(miss_W[miss_best_c])
            non_miss_total = total_cls - miss_W

            if enc.is_categorical:
                if enc.num_bins == 0:
                    c0 = int(np.argmax(non_miss_total))
                    correct = float(non_miss_total[c0]) + miss_correct
                    if correct > best_correct:
                        best_correct = correct
                        best_params = (enc.attr_idx, True, None, c0, c0, miss_best_c)
                    continue
                # For each category v: branch 0 is bin == v, branch 1 is all other non-missing bins
                S0 = bin_W[:-1]  # (num_cats, k)
                S1 = non_miss_total[None, :] - S0
                c0_arr = np.argmax(S0, axis=1)
                c1_arr = np.argmax(S1, axis=1)
                scores = S0[np.arange(enc.num_bins), c0_arr] + S1[np.arange(enc.num_bins), c1_arr] + miss_correct
                idx = int(np.argmax(scores))
                if float(scores[idx]) > best_correct:
                    best_correct = float(scores[idx])
                    best_params = (
                        enc.attr_idx,
                        True,
                        enc.values[idx],
                        int(c0_arr[idx]),
                        int(c1_arr[idx]),
                        miss_best_c,
                    )
            else:
                thresholds = enc.values
                if len(thresholds) == 0:
                    c0 = int(np.argmax(non_miss_total))
                    correct = float(non_miss_total[c0]) + miss_correct
                    if correct > best_correct:
                        best_correct = correct
                        best_params = (enc.attr_idx, False, float("inf"), c0, c0, miss_best_c)
                    continue
                # Cumulative sums over bins 0 .. len(thresholds)-1 correspond to x <= thresholds[t]
                S0 = np.cumsum(bin_W[:-2], axis=0)  # (q, k)
                S1 = non_miss_total[None, :] - S0
                q = len(thresholds)
                c0_arr = np.argmax(S0, axis=1)
                c1_arr = np.argmax(S1, axis=1)
                scores = S0[np.arange(q), c0_arr] + S1[np.arange(q), c1_arr] + miss_correct
                idx = int(np.argmax(scores))
                if float(scores[idx]) > best_correct:
                    best_correct = float(scores[idx])
                    best_params = (
                        enc.attr_idx,
                        False,
                        float(thresholds[idx]),
                        int(c0_arr[idx]),
                        int(c1_arr[idx]),
                        miss_best_c,
                    )

        assert best_params is not None
        (
            self.attr_idx,
            self.is_categorical,
            self.value,
            self.p0,
            self.p1,
            self.p_missing,
        ) = best_params
        self.train_loss_ = max(0.0, 1.0 - best_correct / total_w) if total_w > 0 else 0.5
        return self

    def fit_pseudoloss(self, table: FeatureTable, mislabel_dist: np.ndarray) -> "FindDecile":
        """Find (a, v, p0, p1, p?) minimizing pseudo-loss wrt mislabel distribution D_t.

        Args:
            table: Precomputed training FeatureTable.
            mislabel_dist: Array of shape (m, k) where D[i, y_i] == 0 and sum(D) == 1.
        """
        self.mode = "pseudoloss"
        self.n_classes = table.n_classes
        k = table.n_classes
        y = table.y_idx
        D = np.asarray(mislabel_dist, dtype=np.float64)

        # Signed advantage matrix R[i, c]:
        #   R[i, y_i] = sum_{y != y_i} D[i, y]  (marginal weight of example i)
        #   R[i, c]   = -D[i, c] for c != y_i
        # For any branch S_b: sum_{i in S_b} R[i, c] = W_right(b, c) - W_wrong(b, c).
        # Optimal p_b[c] = 1 if margin > 0 else (0.5 if margin == 0 else 0).
        # Pseudo-loss = 0.5 * (1 - sum_b sum_c max(0, margin(b, c))).
        w_marginal = D.sum(axis=1)  # (m,)
        R = -D.copy()
        R[np.arange(table.n_samples), y] = w_marginal
        total_R = R.sum(axis=0)  # (k,)

        best_gain = -1.0
        best_params = None

        for enc in table.encodings:
            bins = enc.bin_indices
            n_total_bins = enc.num_bins + 1
            bin_R = np.zeros((n_total_bins, k), dtype=np.float64)
            np.add.at(bin_R, bins, R)

            miss_R = bin_R[-1]
            miss_gain = float(np.maximum(0.0, miss_R).sum())
            non_miss_total = total_R - miss_R

            if enc.is_categorical:
                if enc.num_bins == 0:
                    gain = float(np.maximum(0.0, non_miss_total).sum()) + miss_gain
                    if gain > best_gain:
                        best_gain = gain
                        best_params = (enc.attr_idx, True, None, non_miss_total.copy(), non_miss_total.copy(), miss_R.copy())
                    continue
                S0 = bin_R[:-1]
                S1 = non_miss_total[None, :] - S0
                gains = np.maximum(0.0, S0).sum(axis=1) + np.maximum(0.0, S1).sum(axis=1) + miss_gain
                idx = int(np.argmax(gains))
                if float(gains[idx]) > best_gain:
                    best_gain = float(gains[idx])
                    best_params = (enc.attr_idx, True, enc.values[idx], S0[idx].copy(), S1[idx].copy(), miss_R.copy())
            else:
                thresholds = enc.values
                if len(thresholds) == 0:
                    gain = float(np.maximum(0.0, non_miss_total).sum()) + miss_gain
                    if gain > best_gain:
                        best_gain = gain
                        best_params = (enc.attr_idx, False, float("inf"), non_miss_total.copy(), non_miss_total.copy(), miss_R.copy())
                    continue
                S0 = np.cumsum(bin_R[:-2], axis=0)
                S1 = non_miss_total[None, :] - S0
                gains = np.maximum(0.0, S0).sum(axis=1) + np.maximum(0.0, S1).sum(axis=1) + miss_gain
                idx = int(np.argmax(gains))
                if float(gains[idx]) > best_gain:
                    best_gain = float(gains[idx])
                    best_params = (enc.attr_idx, False, float(thresholds[idx]), S0[idx].copy(), S1[idx].copy(), miss_R.copy())

        assert best_params is not None
        attr_idx, is_cat, val, m0, m1, m_miss = best_params
        self.attr_idx = attr_idx
        self.is_categorical = is_cat
        self.value = val
        self.p0 = self._margin_to_plausibility(m0)
        self.p1 = self._margin_to_plausibility(m1)
        self.p_missing = self._margin_to_plausibility(m_miss)
        self.train_loss_ = max(0.0, 0.5 * (1.0 - best_gain))
        return self

    @staticmethod
    def _margin_to_plausibility(margin: np.ndarray) -> np.ndarray:
        """Convert signed branch margins to optimal plausibility vector in {0.0, 0.5, 1.0}^k."""
        out = np.zeros_like(margin, dtype=np.float64)
        out[margin > 1e-15] = 1.0
        out[np.abs(margin) <= 1e-15] = 0.5
        return out

    def _route(self, X: Sequence[Sequence[float | str | None]]) -> tuple[np.ndarray, np.ndarray]:
        """Return boolean masks (is_missing, is_branch0) for rows in X."""
        j = self.attr_idx
        n = len(X)
        is_miss = np.zeros(n, dtype=bool)
        is_b0 = np.zeros(n, dtype=bool)
        if self.is_categorical:
            v = self.value
            for i, row in enumerate(X):
                val = row[j]
                if val is None:
                    is_miss[i] = True
                elif val == v:
                    is_b0[i] = True
        else:
            v = self.value
            for i, row in enumerate(X):
                val = row[j]
                if val is None:
                    is_miss[i] = True
                elif val <= v:
                    is_b0[i] = True
        return is_miss, is_b0

    def predict_indices(self, X: Sequence[Sequence[float | str | None]]) -> np.ndarray:
        """Predict class indices (for error mode)."""
        is_miss, is_b0 = self._route(X)
        preds = np.full(len(X), int(self.p1), dtype=np.int32)
        preds[is_b0] = int(self.p0)
        preds[is_miss] = int(self.p_missing)
        return preds

    def predict_plausibility(self, X: Sequence[Sequence[float | str | None]]) -> np.ndarray:
        """Predict plausibility matrix of shape (len(X), k) in [0, 1] (for pseudo-loss mode)."""
        is_miss, is_b0 = self._route(X)
        out = np.broadcast_to(self.p1, (len(X), self.n_classes)).copy()
        if is_b0.any():
            out[is_b0] = self.p0
        if is_miss.any():
            out[is_miss] = self.p_missing
        return out

    def predict_table_indices(self, table: FeatureTable) -> np.ndarray:
        """Fast prediction on the training FeatureTable (error mode)."""
        enc = table.encodings[self.attr_idx]
        bins = enc.bin_indices
        miss_id = enc.num_bins
        preds = np.full(table.n_samples, int(self.p1), dtype=np.int32)
        if enc.is_categorical:
            if self.value is not None:
                cat_idx = enc.values.index(self.value)
                preds[bins == cat_idx] = int(self.p0)
            else:
                preds[bins != miss_id] = int(self.p0)
        else:
            if len(enc.values) > 0:
                t_idx = int(np.searchsorted(enc.values, self.value, side="left"))
                preds[bins <= t_idx] = int(self.p0)
            else:
                preds[bins != miss_id] = int(self.p0)
        preds[bins == miss_id] = int(self.p_missing)
        return preds

    def predict_table_plausibility(self, table: FeatureTable) -> np.ndarray:
        """Fast prediction on the training FeatureTable (pseudo-loss mode)."""
        enc = table.encodings[self.attr_idx]
        bins = enc.bin_indices
        miss_id = enc.num_bins
        out = np.broadcast_to(self.p1, (table.n_samples, self.n_classes)).copy()
        if enc.is_categorical:
            if self.value is not None:
                cat_idx = enc.values.index(self.value)
                out[bins == cat_idx] = self.p0
            else:
                out[bins != miss_id] = self.p0
        else:
            if len(enc.values) > 0:
                t_idx = int(np.searchsorted(enc.values, self.value, side="left"))
                out[bins <= t_idx] = self.p0
            else:
                out[bins != miss_id] = self.p0
        out[bins == miss_id] = self.p_missing
        return out

