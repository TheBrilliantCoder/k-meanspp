"""Run full AdaBoost.M1, AdaBoost.M2, Find-Decile, Bagging, and DecisionTree benchmarks.

Uses the exact datasets, splits, and seeds (24127231..24127250) defined in
src/data/datasets.py and src/experiments/prepare_data.py.
"""

from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
import json
import os
from pathlib import Path
import time

import numpy as np

from src.data.datasets import CACHE, DATASETS, load_dataset
from src.experiments.prepare_data import ROUNDS, evaluation_splits
from src.models.adaboost import AdaBoostM1, AdaBoostM2
from src.models.bagging import BaggingClassifierScratch
from src.models.decision_tree_wrapper import PrunedDecisionTree, TrainOnlyPreprocessor
from src.models.find_decile import FeatureTable, FindDecile
from src.utils.metrics import error_rate_percent, relative_deviation_percent, relative_improvement_percent
from src.utils.paper_results import ALL_DATASETS, PAPER_TABLE_2
from src.utils.wandb_logger import ExperimentLogger


CURVE_CHECKPOINTS = (1, 2, 5, 10, 15, 20, 30, 50, 75, 100)
CURVE_DATASETS = {"breast-cancer-w", "iris", "cleve", "glass", "splice", "letter-recognit", "waveform"}
DEFAULT_CCP_ALPHA = 0.0005


def _run_single_trial(args: tuple) -> dict:
    """Execute all benchmark models on a single train/test split."""
    (
        name,
        X,
        y,
        categorical,
        classes,
        trial,
        n_rounds,
        ccp_alpha,
        record_curves,
    ) = args

    class_to_idx = {c: i for i, c in enumerate(classes)}
    train_idx = trial["train"]
    test_idx = trial["test"]
    seed = trial["seed"] + trial.get("fold", 0) * 1000

    X_train = [X[i] for i in train_idx]
    y_train = [y[i] for i in train_idx]
    X_test = [X[i] for i in test_idx]
    y_test = [y[i] for i in test_idx]

    y_train_idx = np.array([class_to_idx[v] for v in y_train], dtype=np.int32)
    y_test_idx = np.array([class_to_idx[v] for v in y_test], dtype=np.int32)
    k = len(classes)

    res: dict[str, float | dict] = {}

    # 1. Base Find-Decile (single stump, uniform weights)
    table = FeatureTable(X_train, y_train, categorical, classes, num_quantiles=10)
    w_unif = np.full(len(X_train), 1.0 / len(X_train), dtype=np.float64)
    fd_base = FindDecile(num_quantiles=10).fit_error(table, w_unif)
    res["fd_base"] = error_rate_percent(y_test_idx, fd_base.predict_indices(X_test))

    # 2. AdaBoost.M1 + Find-Decile (reweighting)
    m1_fd = AdaBoostM1(
        n_rounds=n_rounds,
        base_learner="find_decile",
        mode="reweighting",
        num_quantiles=10,
        random_state=seed,
    ).fit(X_train, y_train, categorical, classes)
    cp_list = [c for c in CURVE_CHECKPOINTS if c <= n_rounds] if record_curves else [n_rounds]
    if n_rounds not in cp_list:
        cp_list.append(n_rounds)
    m1_preds = m1_fd.staged_predict_indices(X_test, checkpoints=cp_list)
    res["fd_m1"] = error_rate_percent(y_test_idx, m1_preds[n_rounds])
    res["fd_m1_rounds"] = float(len(m1_fd.learners_))

    # 3. Bagging (error) + Find-Decile
    bag_fd_err = BaggingClassifierScratch(
        n_rounds=n_rounds,
        base_learner="find_decile",
        use_pseudoloss=False,
        num_quantiles=10,
        random_state=seed,
    ).fit(X_train, y_train, categorical, classes)
    res["fd_bag_err"] = error_rate_percent(y_test_idx, bag_fd_err.predict_indices(X_test))

    # 4 & 5. Multi-class pseudo-loss: AdaBoost.M2 & Pseudo-loss Bagging
    if k > 2:
        m2_fd = AdaBoostM2(
            n_rounds=n_rounds,
            num_quantiles=10,
            mode="reweighting",
            random_state=seed,
        ).fit(X_train, y_train, categorical, classes)
        m2_preds = m2_fd.staged_predict_indices(X_test, checkpoints=cp_list)
        res["fd_m2"] = error_rate_percent(y_test_idx, m2_preds[n_rounds])
        res["fd_m2_rounds"] = float(len(m2_fd.learners_))

        bag_fd_pl = BaggingClassifierScratch(
            n_rounds=n_rounds,
            base_learner="find_decile",
            use_pseudoloss=True,
            num_quantiles=10,
            random_state=seed,
        ).fit(X_train, y_train, categorical, classes)
        res["fd_bag_pl"] = error_rate_percent(y_test_idx, bag_fd_pl.predict_indices(X_test))
    else:
        m2_fd = None
        m2_preds = None

    # 6. Base Pruned DecisionTree (C4.5 surrogate)
    prep = TrainOnlyPreprocessor(categorical).fit(X_train)
    X_train_num = prep.transform(X_train)
    X_test_num = prep.transform(X_test)
    dt_base = PrunedDecisionTree(ccp_alpha=ccp_alpha, random_state=seed).fit_array(X_train_num, y_train_idx)
    res["dt_base"] = error_rate_percent(y_test_idx, dt_base.predict_indices_array(X_test_num))

    # 7. AdaBoost.M1 + DecisionTree (resampling, per paper Section 3.1)
    m1_dt = AdaBoostM1(
        n_rounds=n_rounds,
        base_learner="decision_tree",
        mode="resampling",
        ccp_alpha=ccp_alpha,
        random_state=seed,
    ).fit(X_train, y_train, categorical, classes)
    dt_preds = m1_dt.staged_predict_indices(X_test, checkpoints=cp_list)
    res["dt_boost"] = error_rate_percent(y_test_idx, dt_preds[n_rounds])
    res["dt_boost_rounds"] = float(len(m1_dt.learners_))

    # 8. Bagging + DecisionTree
    bag_dt = BaggingClassifierScratch(
        n_rounds=n_rounds,
        base_learner="decision_tree",
        ccp_alpha=ccp_alpha,
        random_state=seed,
    ).fit(X_train, y_train, categorical, classes)
    res["dt_bag"] = error_rate_percent(y_test_idx, bag_dt.predict_indices(X_test))

    if record_curves:
        m1_train_preds = m1_fd.staged_predict_indices(X_train, checkpoints=cp_list)
        curves: dict[str, dict[str, float]] = {
            "fd_m1_test": {str(c): error_rate_percent(y_test_idx, m1_preds[c]) for c in cp_list},
            "fd_m1_train": {str(c): error_rate_percent(y_train_idx, m1_train_preds[c]) for c in cp_list},
            "dt_boost_test": {str(c): error_rate_percent(y_test_idx, dt_preds[c]) for c in cp_list},
            "fd_m1_bound": {
                str(c): float(m1_fd.theory_bounds_[min(c, len(m1_fd.theory_bounds_)) - 1] * 100.0)
                if m1_fd.theory_bounds_
                else 100.0
                for c in cp_list
            },
        }
        if m2_fd is not None and m2_preds is not None:
            m2_train_preds = m2_fd.staged_predict_indices(X_train, checkpoints=cp_list)
            curves["fd_m2_test"] = {str(c): error_rate_percent(y_test_idx, m2_preds[c]) for c in cp_list}
            curves["fd_m2_train"] = {str(c): error_rate_percent(y_train_idx, m2_train_preds[c]) for c in cp_list}
            curves["fd_m2_bound"] = {
                str(c): min(
                    100.0,
                    float(m2_fd.theory_bounds_[min(c, len(m2_fd.theory_bounds_)) - 1] * 100.0),
                )
                if m2_fd.theory_bounds_
                else 100.0
                for c in cp_list
            }
        res["curves"] = curves

    return res


def run_dataset(
    name: str,
    cache_dir: Path,
    n_rounds: int,
    ccp_alpha: float,
    workers: int,
    max_trials: int | None = None,
) -> dict:
    t0 = time.perf_counter()
    ds = load_dataset(name, cache_dir)
    splits = list(evaluation_splits(name, ds.y))
    if max_trials is not None:
        splits = splits[:max_trials]

    record_curves = name in CURVE_DATASETS
    tasks = [
        (name, ds.X, ds.y, ds.categorical, ds.classes, trial, n_rounds, ccp_alpha, record_curves)
        for trial in splits
    ]

    if workers > 1 and len(tasks) > 1:
        with ProcessPoolExecutor(max_workers=workers) as pool:
            trial_results = list(pool.map(_run_single_trial, tasks))
    else:
        trial_results = [_run_single_trial(task) for task in tasks]

    metric_keys = [k for k in trial_results[0].keys() if k != "curves"]
    summary_means = {k: round(float(np.mean([r[k] for r in trial_results])), 2) for k in metric_keys}
    summary_stds = {k: round(float(np.std([r[k] for r in trial_results])), 2) for k in metric_keys}

    avg_curves: dict[str, dict[str, float]] = {}
    if record_curves:
        curve_names = list(trial_results[0]["curves"].keys())
        for cname in curve_names:
            cps = list(trial_results[0]["curves"][cname].keys())
            avg_curves[cname] = {
                cp: round(float(np.mean([r["curves"][cname][cp] for r in trial_results])), 2)
                for cp in cps
            }

    paper = PAPER_TABLE_2.get(name)
    comparison = {}
    if paper is not None:
        pairs = [
            ("fd_base", "fat_base"),
            ("fd_m1", "fat_m1"),
            ("fd_bag_err", "fat_bag_err"),
            ("fd_m2", "fat_m2"),
            ("fd_bag_pl", "fat_bag_pl"),
            ("dt_base", "c45_base"),
            ("dt_boost", "c45_boost"),
            ("dt_bag", "c45_bag"),
        ]
        for our_k, paper_k in pairs:
            if our_k in summary_means and paper[paper_k] is not None:
                comparison[our_k] = {
                    "ours": summary_means[our_k],
                    "paper": paper[paper_k],
                    "diff_pp": round(summary_means[our_k] - paper[paper_k], 2),
                    "rel_dev_pct": round(relative_deviation_percent(summary_means[our_k], paper[paper_k]), 2),
                }

        # Improvement over base learner (boosting vs base, bagging vs base)
        best_fd_boost = summary_means["fd_m2"] if len(ds.classes) > 2 else summary_means["fd_m1"]
        paper_best_fd_boost = paper["fat_m2"] if len(ds.classes) > 2 else paper["fat_m1"]
        comparison["improvements"] = {
            "fd_boost_ours_pct": round(relative_improvement_percent(summary_means["fd_base"], best_fd_boost), 2),
            "fd_boost_paper_pct": round(relative_improvement_percent(paper["fat_base"], paper_best_fd_boost), 2),
            "fd_bag_err_ours_pct": round(relative_improvement_percent(summary_means["fd_base"], summary_means["fd_bag_err"]), 2),
            "fd_bag_err_paper_pct": round(relative_improvement_percent(paper["fat_base"], paper["fat_bag_err"]), 2),
            "dt_boost_ours_pct": round(relative_improvement_percent(summary_means["dt_base"], summary_means["dt_boost"]), 2),
            "dt_boost_paper_pct": round(relative_improvement_percent(paper["c45_base"], paper["c45_boost"]), 2),
            "dt_bag_ours_pct": round(relative_improvement_percent(summary_means["dt_base"], summary_means["dt_bag"]), 2),
            "dt_bag_paper_pct": round(relative_improvement_percent(paper["c45_base"], paper["c45_bag"]), 2),
        }

    elapsed = time.perf_counter() - t0
    print(
        f"[{name:16s}] n={len(ds.X):5d} k={len(ds.classes):2d} trials={len(splits):3d} | "
        f"FD: base={summary_means['fd_base']:5.2f} M1={summary_means['fd_m1']:5.2f} "
        + (f"M2={summary_means['fd_m2']:5.2f} " if "fd_m2" in summary_means else "         ")
        + f"Bag={summary_means['fd_bag_err']:5.2f} | "
        f"DT: base={summary_means['dt_base']:5.2f} Boost={summary_means['dt_boost']:5.2f} "
        f"Bag={summary_means['dt_bag']:5.2f} ({elapsed:.1f}s)"
    )

    return {
        "dataset": name,
        "samples": len(ds.X),
        "features": len(ds.X[0]),
        "classes": len(ds.classes),
        "trials": len(splits),
        "rounds": n_rounds,
        "ccp_alpha": ccp_alpha,
        "means": summary_means,
        "stds": summary_stds,
        "comparison": comparison,
        "curves": avg_curves,
        "elapsed_sec": round(elapsed, 2),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("datasets", nargs="*", help="Subset of datasets to run (defaults to all 13).")
    parser.add_argument("--rounds", type=int, default=ROUNDS)
    parser.add_argument("--ccp-alpha", type=float, default=DEFAULT_CCP_ALPHA)
    parser.add_argument("--workers", type=int, default=max(1, min(12, os.cpu_count() or 1)))
    parser.add_argument("--max-trials", type=int, default=None, help="Limit trials for quick smoke testing.")
    parser.add_argument("--cache", type=Path, default=CACHE)
    parser.add_argument("--output", type=Path, default=Path("report/results_summary.json"))
    parser.add_argument("--wandb", action="store_true", help="Enable Weights & Biases logging.")
    args = parser.parse_args()

    selected = list(args.datasets) if args.datasets else list(ALL_DATASETS)
    unknown = set(selected).difference(DATASETS)
    if unknown:
        parser.error(f"Unknown dataset(s): {', '.join(sorted(unknown))}")

    logger = ExperimentLogger(
        enabled=args.wandb,
        run_name="adaboost-icml1996-replication",
        config={"rounds": args.rounds, "ccp_alpha": args.ccp_alpha, "datasets": selected},
    )

    all_results = {}
    t_total = time.perf_counter()
    for name in selected:
        res = run_dataset(name, args.cache, args.rounds, args.ccp_alpha, args.workers, args.max_trials)
        all_results[name] = res
        logger.log({f"{name}/{k}": v for k, v in res["means"].items()})

    args.output.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "protocol": {
            "rounds": args.rounds,
            "ccp_alpha": args.ccp_alpha,
            "total_elapsed_sec": round(time.perf_counter() - t_total, 2),
        },
        "datasets": all_results,
    }
    args.output.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\nSaved benchmark results to {args.output} (total {payload['protocol']['total_elapsed_sec']:.1f}s)")
    logger.finish()


if __name__ == "__main__":
    main()

