"""From-scratch implementations of AdaBoost.M1 and AdaBoost.M2 (Freund & Schapire, 1996).

References:
    Yoav Freund and Robert E. Schapire, "Experiments with a New Boosting Algorithm",
    Proceedings of the Thirteenth International Conference on Machine Learning (ICML 1996).
    - Figure 1 (p. 2): AdaBoost.M1
    - Figure 2 (p. 3): AdaBoost.M2
    - Theorem 1 (p. 3) & Theorem 2 (p. 4): Theoretical training error upper bounds
"""

from __future__ import annotations

from typing import Sequence

import numpy as np

from src.models.decision_tree_wrapper import PrunedDecisionTree, TrainOnlyPreprocessor
from src.models.find_decile import FeatureTable, FindDecile


EPS_CLIP = 1e-10


class AdaBoostM1:
    """AdaBoost.M1 (Freund & Schapire 1996, Figure 1).

    Supports:
    - base_learner="find_decile": Find-Decile with boosting by reweighting (default) or resampling.
    - base_learner="decision_tree": Pruned DecisionTreeClassifier (C4.5 surrogate) with
      boosting by resampling (default, matching paper Section 3.1) or reweighting.
    - uniform_vote=True: ablation flag replacing log(1/beta_t) voting weights with uniform 1.0.
    """

    def __init__(
        self,
        n_rounds: int = 100,
        base_learner: str = "find_decile",
        mode: str | None = None,
        num_quantiles: int | None = 10,
        ccp_alpha: float = 0.0005,
        uniform_vote: bool = False,
        random_state: int = 24127231,
    ) -> None:
        self.n_rounds = n_rounds
        self.base_learner = base_learner
        if mode is None:
            self.mode = "reweighting" if base_learner == "find_decile" else "resampling"
        else:
            self.mode = mode
        self.num_quantiles = num_quantiles
        self.ccp_alpha = ccp_alpha
        self.uniform_vote = uniform_vote
        self.random_state = random_state

        self.classes_: tuple[str, ...] = ()
        self.n_classes_: int = 0
        self.learners_: list[FindDecile | PrunedDecisionTree] = []
        self.alphas_: list[float] = []
        self.epsilons_: list[float] = []
        self.betas_: list[float] = []
        self.theory_bounds_: list[float] = []
        self.preprocessor_: TrainOnlyPreprocessor | None = None
        self.abort_reason_: str | None = None

    def fit(
        self,
        X: Sequence[Sequence[float | str | None]],
        y: Sequence[str],
        categorical_cols: Sequence[int],
        classes: Sequence[str],
    ) -> "AdaBoostM1":
        self.classes_ = tuple(classes)
        self.n_classes_ = len(self.classes_)
        class_to_idx = {c: i for i, c in enumerate(self.classes_)}
        y_idx = np.array([class_to_idx[label] for label in y], dtype=np.int32)
        m = len(y_idx)

        rng = np.random.default_rng(self.random_state)
        D = np.full(m, 1.0 / m, dtype=np.float64)

        self.learners_ = []
        self.alphas_ = []
        self.epsilons_ = []
        self.betas_ = []
        self.theory_bounds_ = []
        self.abort_reason_ = None

        table: FeatureTable | None = None
        X_num: np.ndarray | None = None
        if self.base_learner == "find_decile":
            table = FeatureTable(X, y, categorical_cols, self.classes_, num_quantiles=self.num_quantiles)
        elif self.base_learner == "decision_tree":
            self.preprocessor_ = TrainOnlyPreprocessor(categorical_cols).fit(X)
            X_num = self.preprocessor_.transform(X)
        else:
            raise ValueError(f"Unknown base_learner: {self.base_learner}")

        bound_prod = 1.0
        for t in range(self.n_rounds):
            if self.mode == "resampling":
                sample_idx = rng.choice(m, size=m, replace=True, p=D)
                if self.base_learner == "find_decile":
                    counts = np.bincount(sample_idx, minlength=m).astype(np.float64)
                    learner = FindDecile(num_quantiles=self.num_quantiles).fit_error(table, counts / m)
                    preds = learner.predict_table_indices(table)
                else:
                    assert X_num is not None
                    learner = PrunedDecisionTree(
                        ccp_alpha=self.ccp_alpha,
                        random_state=int(rng.integers(0, 2**31 - 1)),
                    ).fit_array(X_num[sample_idx], y_idx[sample_idx])
                    preds = learner.predict_indices_array(X_num)
            elif self.mode == "reweighting":
                if self.base_learner == "find_decile":
                    learner = FindDecile(num_quantiles=self.num_quantiles).fit_error(table, D)
                    preds = learner.predict_table_indices(table)
                else:
                    assert X_num is not None
                    learner = PrunedDecisionTree(
                        ccp_alpha=self.ccp_alpha,
                        random_state=int(rng.integers(0, 2**31 - 1)),
                    ).fit_array(X_num, y_idx, sample_weight=D)
                    preds = learner.predict_indices_array(X_num)
            else:
                raise ValueError(f"Unknown mode: {self.mode}")

            # Step 3: Calculate weighted error epsilon_t on distribution D_t
            incorrect = preds != y_idx
            eps_t = float(D[incorrect].sum())

            # Abort condition (Figure 1: if eps_t > 1/2, abort; also abort if eps_t == 1/2 => no-op)
            if eps_t >= 0.5 - 1e-12:
                if t == 0:
                    # Fallback so the ensemble always has at least one hypothesis
                    self.learners_.append(learner)
                    self.alphas_.append(1.0)
                    self.epsilons_.append(eps_t)
                    self.betas_.append(1.0)
                    self.theory_bounds_.append(1.0)
                self.abort_reason_ = f"eps >= 0.5 at round {t + 1} (eps={eps_t:.4f})"
                break

            # Handle zero-error weak hypothesis (epsilon_t == 0 => beta_t == 0)
            if eps_t <= EPS_CLIP:
                beta_t = EPS_CLIP / (1.0 - EPS_CLIP)
                alpha_t = 1.0 if self.uniform_vote else float(np.log(1.0 / beta_t))
                self.learners_.append(learner)
                self.alphas_.append(alpha_t)
                self.epsilons_.append(eps_t)
                self.betas_.append(beta_t)
                bound_prod *= float(np.sqrt(max(0.0, 1.0 - 4.0 * (0.5 - eps_t) ** 2)))
                self.theory_bounds_.append(bound_prod)
                self.abort_reason_ = f"eps == 0 at round {t + 1}"
                break

            # Step 4: beta_t = eps_t / (1 - eps_t), vote weight = log(1 / beta_t)
            beta_t = eps_t / (1.0 - eps_t)
            alpha_t = 1.0 if self.uniform_vote else float(np.log(1.0 / beta_t))

            self.learners_.append(learner)
            self.alphas_.append(alpha_t)
            self.epsilons_.append(eps_t)
            self.betas_.append(beta_t)

            gamma_t = 0.5 - eps_t
            bound_prod *= float(np.sqrt(max(0.0, 1.0 - 4.0 * gamma_t * gamma_t)))
            self.theory_bounds_.append(bound_prod)

            # Step 5: Update distribution D_{t+1}
            D = np.where(incorrect, D, D * beta_t)
            Z_t = float(D.sum())
            if Z_t <= 0.0:
                self.abort_reason_ = f"Z_t == 0 at round {t + 1}"
                break
            D /= Z_t

        return self

    def staged_predict_indices(
        self,
        X: Sequence[Sequence[float | str | None]],
        checkpoints: Sequence[int] | None = None,
    ) -> dict[int, np.ndarray]:
        """Compute ensemble predictions at specified round checkpoints (1-based)."""
        n = len(X)
        scores = np.zeros((n, self.n_classes_), dtype=np.float64)
        T = len(self.learners_)
        if checkpoints is None:
            cp_set = {T}
        else:
            cp_set = set(checkpoints)

        X_num = self.preprocessor_.transform(X) if self.preprocessor_ is not None else None
        results: dict[int, np.ndarray] = {}

        for t, (learner, alpha) in enumerate(zip(self.learners_, self.alphas_), start=1):
            if isinstance(learner, FindDecile):
                preds = learner.predict_indices(X)
            else:
                assert X_num is not None
                preds = learner.predict_indices_array(X_num)
            scores[np.arange(n), preds] += alpha
            if t in cp_set:
                results[t] = np.argmax(scores, axis=1).astype(np.int32)

        # If boosting aborted early before some requested checkpoints, carry forward final prediction
        final_pred = np.argmax(scores, axis=1).astype(np.int32)
        for cp in cp_set:
            if cp not in results:
                results[cp] = final_pred
        return results

    def predict(self, X: Sequence[Sequence[float | str | None]]) -> list[str]:
        T = len(self.learners_)
        preds = self.staged_predict_indices(X, checkpoints=[T])[T]
        return [self.classes_[i] for i in preds]


class AdaBoostM2:
    """AdaBoost.M2 with pseudo-loss (Freund & Schapire 1996, Figure 2).

    Maintains a mislabel distribution D_t(i, y) over B = {(i, y) : y != y_i}.
    Designed specifically for multi-class problems (k > 2) with weak learners
    that output plausibility vectors h_t : X x Y -> [0, 1].
    """

    def __init__(
        self,
        n_rounds: int = 100,
        num_quantiles: int | None = 10,
        mode: str = "reweighting",
        uniform_vote: bool = False,
        random_state: int = 24127231,
    ) -> None:
        self.n_rounds = n_rounds
        self.num_quantiles = num_quantiles
        self.mode = mode
        self.uniform_vote = uniform_vote
        self.random_state = random_state

        self.classes_: tuple[str, ...] = ()
        self.n_classes_: int = 0
        self.learners_: list[FindDecile] = []
        self.alphas_: list[float] = []
        self.epsilons_: list[float] = []
        self.betas_: list[float] = []
        self.theory_bounds_: list[float] = []
        self.abort_reason_: str | None = None

    def fit(
        self,
        X: Sequence[Sequence[float | str | None]],
        y: Sequence[str],
        categorical_cols: Sequence[int],
        classes: Sequence[str],
    ) -> "AdaBoostM2":
        self.classes_ = tuple(classes)
        self.n_classes_ = len(self.classes_)
        k = self.n_classes_
        table = FeatureTable(X, y, categorical_cols, self.classes_, num_quantiles=self.num_quantiles)
        m = table.n_samples
        y_idx = table.y_idx
        row_ids = np.arange(m)

        rng = np.random.default_rng(self.random_state)

        # Initialize D_1(i, y) = 1 / |B| = 1 / (m * (k - 1)) for y != y_i, and 0 for y == y_i
        n_mislabels = m * (k - 1)
        D = np.full((m, k), 1.0 / n_mislabels, dtype=np.float64)
        D[row_ids, y_idx] = 0.0

        self.learners_ = []
        self.alphas_ = []
        self.epsilons_ = []
        self.betas_ = []
        self.theory_bounds_ = []
        self.abort_reason_ = None

        bound_prod = float(k - 1)
        for t in range(self.n_rounds):
            if self.mode == "reweighting":
                D_fit = D
            elif self.mode == "resampling":
                # Sample |B| mislabels with replacement from D_t (Section 3, p. 4)
                flat_p = D.ravel()
                counts = rng.multinomial(n_mislabels, flat_p)
                D_fit = (counts / float(n_mislabels)).reshape(m, k)
            else:
                raise ValueError(f"Unknown mode: {self.mode}")

            learner = FindDecile(num_quantiles=self.num_quantiles).fit_pseudoloss(table, D_fit)
            H = learner.predict_table_plausibility(table)  # (m, k) in [0, 1]

            # Step 3: Pseudo-loss eps_t = 0.5 * sum_{(i,y) in B} D_t(i, y) * (1 - h_t(x_i, y_i) + h_t(x_i, y))
            h_true = H[row_ids, y_idx][:, None]  # (m, 1)
            loss_mat = 1.0 - h_true + H  # (m, k); D[i, y_i] == 0 so true-label entries vanish
            eps_t = 0.5 * float(np.sum(D * loss_mat))

            if eps_t >= 0.5 - 1e-12:
                if t == 0:
                    self.learners_.append(learner)
                    self.alphas_.append(1.0)
                    self.epsilons_.append(eps_t)
                    self.betas_.append(1.0)
                    self.theory_bounds_.append(float(k - 1))
                self.abort_reason_ = f"pseudo-loss >= 0.5 at round {t + 1} (eps={eps_t:.4f})"
                break

            if eps_t <= EPS_CLIP:
                beta_t = EPS_CLIP / (1.0 - EPS_CLIP)
                alpha_t = 1.0 if self.uniform_vote else float(np.log(1.0 / beta_t))
                self.learners_.append(learner)
                self.alphas_.append(alpha_t)
                self.epsilons_.append(eps_t)
                self.betas_.append(beta_t)
                bound_prod *= float(np.sqrt(max(0.0, 1.0 - 4.0 * (0.5 - eps_t) ** 2)))
                self.theory_bounds_.append(bound_prod)
                self.abort_reason_ = f"pseudo-loss == 0 at round {t + 1}"
                break

            # Step 4: beta_t = eps_t / (1 - eps_t)
            beta_t = eps_t / (1.0 - eps_t)
            alpha_t = 1.0 if self.uniform_vote else float(np.log(1.0 / beta_t))

            self.learners_.append(learner)
            self.alphas_.append(alpha_t)
            self.epsilons_.append(eps_t)
            self.betas_.append(beta_t)

            gamma_t = 0.5 - eps_t
            bound_prod *= float(np.sqrt(max(0.0, 1.0 - 4.0 * gamma_t * gamma_t)))
            self.theory_bounds_.append(bound_prod)

            # Step 5: D_{t+1}(i, y) = D_t(i, y) / Z_t * beta_t^(0.5 * (1 + h_t(x_i, y_i) - h_t(x_i, y)))
            exponent = 0.5 * (1.0 + h_true - H)
            D = D * np.power(beta_t, exponent)
            D[row_ids, y_idx] = 0.0
            Z_t = float(D.sum())
            if Z_t <= 0.0:
                self.abort_reason_ = f"Z_t == 0 at round {t + 1}"
                break
            D /= Z_t

        return self

    def staged_predict_indices(
        self,
        X: Sequence[Sequence[float | str | None]],
        checkpoints: Sequence[int] | None = None,
    ) -> dict[int, np.ndarray]:
        """Compute ensemble predictions at specified round checkpoints (1-based)."""
        n = len(X)
        scores = np.zeros((n, self.n_classes_), dtype=np.float64)
        T = len(self.learners_)
        cp_set = {T} if checkpoints is None else set(checkpoints)

        results: dict[int, np.ndarray] = {}
        for t, (learner, alpha) in enumerate(zip(self.learners_, self.alphas_), start=1):
            scores += alpha * learner.predict_plausibility(X)
            if t in cp_set:
                results[t] = np.argmax(scores, axis=1).astype(np.int32)

        final_pred = np.argmax(scores, axis=1).astype(np.int32)
        for cp in cp_set:
            if cp not in results:
                results[cp] = final_pred
        return results

    def predict(self, X: Sequence[Sequence[float | str | None]]) -> list[str]:
        T = len(self.learners_)
        preds = self.staged_predict_indices(X, checkpoints=[T])[T]
        return [self.classes_[i] for i in preds]

