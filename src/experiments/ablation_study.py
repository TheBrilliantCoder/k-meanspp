"""Ablation & modification analysis for Section 1.2.2 (Phân tích tác động khi chỉnh sửa/loại bỏ thành phần).

Tests four controlled modifications against the baseline AdaBoost configuration:
1. Weighting mechanism: Boosting by Reweighting vs. Boosting by Resampling (Find-Decile).
2. Ensemble voting weights: Weighted vote log(1/beta_t) vs. Uniform vote (1.0).
3. Weak-learner threshold resolution: 5-quantiles vs. 10-deciles (Find-Decile) vs. Exhaustive (FindAttrTest).
4. Decision Tree pruning strength: Unpruned (ccp_alpha=0.0) vs. Mild pruning (0.003) vs. Strong pruning (0.015).
"""

from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
import json
import os
from pathlib import Path
import time

import numpy as np

from src.data.datasets import CACHE, load_dataset
from src.experiments.prepare_data import ROUNDS, evaluation_splits
from src.models.adaboost import AdaBoostM1, AdaBoostM2
from src.utils.metrics import error_rate_percent


# Representative subset spanning binary/multi-class, clean/noisy, numeric/categorical
ABLATION_DATASETS = ("breast-cancer-w", "cleve", "iris", "glass", "pima-indians-di", "splice")


def _run_ablation_trial(args: tuple) -> dict[str, float]:
    name, X, y, categorical, classes, trial, n_rounds = args
    class_to_idx = {c: i for i, c in enumerate(classes)}
    X_train = [X[i] for i in trial["train"]]
    y_train = [y[i] for i in trial["train"]]
    X_test = [X[i] for i in trial["test"]]
    y_test = [y[i] for i in trial["test"]]
    y_test_idx = np.array([class_to_idx[v] for v in y_test], dtype=np.int32)
    seed = trial["seed"] + trial.get("fold", 0) * 1000
    k = len(classes)

    def eval_model(model) -> float:
        preds = model.staged_predict_indices(X_test, checkpoints=[n_rounds])[n_rounds]
        return error_rate_percent(y_test_idx, preds)

    out: dict[str, float] = {}

    # Use AdaBoost.M2 for multi-class, AdaBoost.M1 for binary (consistent with paper Section 3.4)
    if k > 2:
        # Baseline: Reweighting + Weighted vote + 10-deciles
        out["baseline_reweight_weighted_q10"] = eval_model(
            AdaBoostM2(n_rounds=n_rounds, num_quantiles=10, mode="reweighting", uniform_vote=False, random_state=seed)
            .fit(X_train, y_train, categorical, classes)
        )
        # Ablation 1: Resampling instead of reweighting
        out["ablation_resampling"] = eval_model(
            AdaBoostM2(n_rounds=n_rounds, num_quantiles=10, mode="resampling", uniform_vote=False, random_state=seed)
            .fit(X_train, y_train, categorical, classes)
        )
        # Ablation 2: Uniform vote instead of log(1/beta_t)
        out["ablation_uniform_vote"] = eval_model(
            AdaBoostM2(n_rounds=n_rounds, num_quantiles=10, mode="reweighting", uniform_vote=True, random_state=seed)
            .fit(X_train, y_train, categorical, classes)
        )
        # Ablation 3: Threshold resolution (q=5 vs q=10 vs exhaustive)
        out["ablation_q5"] = eval_model(
            AdaBoostM2(n_rounds=n_rounds, num_quantiles=5, mode="reweighting", uniform_vote=False, random_state=seed)
            .fit(X_train, y_train, categorical, classes)
        )
        out["ablation_exhaustive"] = eval_model(
            AdaBoostM2(n_rounds=n_rounds, num_quantiles=None, mode="reweighting", uniform_vote=False, random_state=seed)
            .fit(X_train, y_train, categorical, classes)
        )
    else:
        out["baseline_reweight_weighted_q10"] = eval_model(
            AdaBoostM1(n_rounds=n_rounds, base_learner="find_decile", mode="reweighting", num_quantiles=10, uniform_vote=False, random_state=seed)
            .fit(X_train, y_train, categorical, classes)
        )
        out["ablation_resampling"] = eval_model(
            AdaBoostM1(n_rounds=n_rounds, base_learner="find_decile", mode="resampling", num_quantiles=10, uniform_vote=False, random_state=seed)
            .fit(X_train, y_train, categorical, classes)
        )
        out["ablation_uniform_vote"] = eval_model(
            AdaBoostM1(n_rounds=n_rounds, base_learner="find_decile", mode="reweighting", num_quantiles=10, uniform_vote=True, random_state=seed)
            .fit(X_train, y_train, categorical, classes)
        )
        out["ablation_q5"] = eval_model(
            AdaBoostM1(n_rounds=n_rounds, base_learner="find_decile", mode="reweighting", num_quantiles=5, uniform_vote=False, random_state=seed)
            .fit(X_train, y_train, categorical, classes)
        )
        out["ablation_exhaustive"] = eval_model(
            AdaBoostM1(n_rounds=n_rounds, base_learner="find_decile", mode="reweighting", num_quantiles=None, uniform_vote=False, random_state=seed)
            .fit(X_train, y_train, categorical, classes)
        )

    # Ablation 4: Decision Tree pruning strength (ccp_alpha = 0.0 vs 0.0005 vs 0.015)
    for label, alpha in (("dt_unpruned", 0.0), ("dt_pruned_0005", 0.0005), ("dt_pruned_015", 0.015)):
        out[label] = eval_model(
            AdaBoostM1(n_rounds=n_rounds, base_learner="decision_tree", mode="resampling", ccp_alpha=alpha, random_state=seed)
            .fit(X_train, y_train, categorical, classes)
        )

    return out


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--rounds", type=int, default=ROUNDS)
    parser.add_argument("--trials", type=int, default=30, help="Number of CV splits per dataset (3x10-fold CV).")
    parser.add_argument("--workers", type=int, default=max(1, min(12, os.cpu_count() or 1)))
    parser.add_argument("--cache", type=Path, default=CACHE)
    parser.add_argument("--output", type=Path, default=Path("report/ablation_summary.json"))
    args = parser.parse_args()

    results = {}
    t0 = time.perf_counter()
    for name in ABLATION_DATASETS:
        ds = load_dataset(name, args.cache)
        splits = list(evaluation_splits(name, ds.y))[: args.trials]
        tasks = [(name, ds.X, ds.y, ds.categorical, ds.classes, trial, args.rounds) for trial in splits]
        with ProcessPoolExecutor(max_workers=args.workers) as pool:
            trial_res = list(pool.map(_run_ablation_trial, tasks))

        keys = list(trial_res[0].keys())
        means = {k: round(float(np.mean([r[k] for r in trial_res])), 2) for k in keys}
        stds = {k: round(float(np.std([r[k] for r in trial_res])), 2) for k in keys}
        results[name] = {"classes": len(ds.classes), "trials": len(splits), "means": means, "stds": stds}
        print(
            f"[Ablation {name:16s}] base={means['baseline_reweight_weighted_q10']:5.2f} | "
            f"resamp={means['ablation_resampling']:5.2f} | unif={means['ablation_uniform_vote']:5.2f} | "
            f"q5={means['ablation_q5']:5.2f} | exh={means['ablation_exhaustive']:5.2f} | "
            f"DT(0/0.0005/0.015)={means['dt_unpruned']:5.2f}/{means['dt_pruned_0005']:5.2f}/{means['dt_pruned_015']:5.2f}"
        )

    args.output.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "protocol": {"rounds": args.rounds, "trials_per_dataset": args.trials, "elapsed_sec": round(time.perf_counter() - t0, 2)},
        "datasets": results,
    }
    args.output.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\nSaved ablation results to {args.output} ({payload['protocol']['elapsed_sec']:.1f}s)")


if __name__ == "__main__":
    main()

