"""Publication-quality plotting utilities for Section 1.2.2 and 1.2.3."""

from __future__ import annotations

from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from src.utils.paper_results import PAPER_TABLE_2, REPLICATION_DATASETS


plt.rcParams.update({
    "font.size": 10,
    "axes.titlesize": 11,
    "axes.labelsize": 10,
    "legend.fontsize": 9,
    "figure.dpi": 150,
    "axes.grid": True,
    "grid.alpha": 0.3,
    "grid.linestyle": "--",
})


def plot_pseudoloss_vs_error(results: dict, out_path: Path) -> None:
    """Mirror Paper Figure 3: Pseudo-loss vs Ordinary Error on multi-class datasets."""
    mc_names = [n for n in REPLICATION_DATASETS if results[n]["classes"] > 2]
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.8))

    # Panel 1: Boosting (AdaBoost.M2 vs AdaBoost.M1)
    ax = axes[0]
    x_ours = [results[n]["means"]["fd_m2"] for n in mc_names]
    y_ours = [results[n]["means"]["fd_m1"] for n in mc_names]
    x_paper = [PAPER_TABLE_2[n]["fat_m2"] for n in mc_names]
    y_paper = [PAPER_TABLE_2[n]["fat_m1"] for n in mc_names]

    ax.plot([0, 100], [0, 100], "k--", alpha=0.5, linewidth=1, label="Đường cân bằng (y = x)")
    ax.scatter(x_ours, y_ours, c="#1f77b4", s=70, zorder=4, label="Tái lập (Find-Decile)")
    ax.scatter(x_paper, y_paper, c="#ff7f0e", marker="^", s=65, alpha=0.85, zorder=3, label="Bài báo gốc (FindAttrTest)")
    for n, xo, yo in zip(mc_names, x_ours, y_ours):
        ax.annotate(n, (xo, yo), textcoords="offset points", xytext=(5, 4), fontsize=8)
    ax.set_xlim(0, 100)
    ax.set_ylim(0, 100)
    ax.set_xlabel("Lỗi kiểm thử AdaBoost.M2 (Pseudo-loss, %)")
    ax.set_ylabel("Lỗi kiểm thử AdaBoost.M1 (Ordinary error, %)")
    ax.set_title("Boosting: AdaBoost.M2 vs AdaBoost.M1 (Đa lớp)")
    ax.legend(loc="lower right")

    # Panel 2: Bagging (Pseudo-loss vs Ordinary error)
    ax = axes[1]
    bx_ours = [results[n]["means"]["fd_bag_pl"] for n in mc_names]
    by_ours = [results[n]["means"]["fd_bag_err"] for n in mc_names]
    bx_paper = [PAPER_TABLE_2[n]["fat_bag_pl"] for n in mc_names]
    by_paper = [PAPER_TABLE_2[n]["fat_bag_err"] for n in mc_names]

    ax.plot([0, 100], [0, 100], "k--", alpha=0.5, linewidth=1, label="Đường cân bằng (y = x)")
    ax.scatter(bx_ours, by_ours, c="#2ca02c", s=70, zorder=4, label="Tái lập (Find-Decile)")
    ax.scatter(bx_paper, by_paper, c="#d62728", marker="^", s=65, alpha=0.85, zorder=3, label="Bài báo gốc (FindAttrTest)")
    for n, xo, yo in zip(mc_names, bx_ours, by_ours):
        ax.annotate(n, (xo, yo), textcoords="offset points", xytext=(5, 4), fontsize=8)
    ax.set_xlim(0, 100)
    ax.set_ylim(0, 100)
    ax.set_xlabel("Lỗi kiểm thử Bagging (Pseudo-loss, %)")
    ax.set_ylabel("Lỗi kiểm thử Bagging (Ordinary error, %)")
    ax.set_title("Bagging: Pseudo-loss vs Ordinary error (Đa lớp)")
    ax.legend(loc="lower right")

    fig.suptitle("Hình 1: So sánh Pseudo-loss và Lỗi thường trên các bộ dữ liệu đa lớp (đối chiếu Hình 3 bài báo)", y=1.02)
    fig.tight_layout()
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)


def plot_boosting_vs_bagging(results: dict, out_path: Path) -> None:
    """Mirror Paper Figure 4: Boosting vs Bagging scatter plots for Find-Decile and DecisionTree."""
    names = [n for n in REPLICATION_DATASETS if n in results]
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.8))

    # Panel 1: Find-Decile (M2 for multi-class, M1 for binary vs best Bagging)
    ax = axes[0]
    bx, by = [], []
    px, py = [], []
    for n in names:
        m = results[n]["means"]
        k = results[n]["classes"]
        boost_err = m["fd_m2"] if k > 2 else m["fd_m1"]
        bag_err = min(m["fd_bag_err"], m["fd_bag_pl"]) if k > 2 else m["fd_bag_err"]
        bx.append(boost_err)
        by.append(bag_err)

        p = PAPER_TABLE_2[n]
        p_boost = p["fat_m2"] if k > 2 else p["fat_m1"]
        p_bag = min(p["fat_bag_err"], p["fat_bag_pl"]) if k > 2 else p["fat_bag_err"]
        px.append(p_boost)
        py.append(p_bag)

    lim = max(max(bx + by + px + py) + 5, 60)
    ax.plot([0, lim], [0, lim], "k--", alpha=0.5, linewidth=1)
    ax.scatter(bx, by, c="#1f77b4", s=65, zorder=4, label="Tái lập (Find-Decile)")
    ax.scatter(px, py, c="#ff7f0e", marker="^", s=60, alpha=0.8, zorder=3, label="Bài báo gốc (FindAttrTest)")
    for n, x, y in zip(names, bx, by):
        if y - x > 6 or x > 20:
            ax.annotate(n, (x, y), textcoords="offset points", xytext=(4, 3), fontsize=7.5)
    ax.set_xlim(0, lim)
    ax.set_ylim(0, lim)
    ax.set_xlabel("Lỗi kiểm thử AdaBoost (%)")
    ax.set_ylabel("Lỗi kiểm thử Bagging (%)")
    ax.set_title("Find-Decile / FindAttrTest: Boosting vs Bagging")
    ax.legend(loc="lower right")

    # Panel 2: DecisionTree (C4.5 surrogate)
    ax = axes[1]
    dx = [results[n]["means"]["dt_boost"] for n in names]
    dy = [results[n]["means"]["dt_bag"] for n in names]
    dpx = [PAPER_TABLE_2[n]["c45_boost"] for n in names]
    dpy = [PAPER_TABLE_2[n]["c45_bag"] for n in names]
    lim2 = max(max(dx + dy + dpx + dpy) + 4, 32)
    ax.plot([0, lim2], [0, lim2], "k--", alpha=0.5, linewidth=1)
    ax.scatter(dx, dy, c="#2ca02c", s=65, zorder=4, label="Tái lập (DecisionTree)")
    ax.scatter(dpx, dpy, c="#d62728", marker="^", s=60, alpha=0.8, zorder=3, label="Bài báo gốc (C4.5)")
    for n, x, y in zip(names, dx, dy):
        if abs(y - x) > 1.5 or x > 18:
            ax.annotate(n, (x, y), textcoords="offset points", xytext=(4, 3), fontsize=7.5)
    ax.set_xlim(0, lim2)
    ax.set_ylim(0, lim2)
    ax.set_xlabel("Lỗi kiểm thử AdaBoost (%)")
    ax.set_ylabel("Lỗi kiểm thử Bagging (%)")
    ax.set_title("DecisionTree / C4.5: Boosting vs Bagging")
    ax.legend(loc="lower right")

    fig.suptitle("Hình 2: So sánh AdaBoost và Bagging (điểm phía trên đường chéo = AdaBoost tốt hơn; đối chiếu Hình 4 bài báo)", y=1.02)
    fig.tight_layout()
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)


def plot_replication_vs_paper(results: dict, out_path: Path) -> None:
    """Grouped bar chart comparing replicated AdaBoost error vs Paper Table 2 across all 12 datasets."""
    names = [n for n in REPLICATION_DATASETS if n in results]
    x = np.arange(len(names))
    w = 0.36

    fig, axes = plt.subplots(2, 1, figsize=(12.5, 8.2), sharex=True)

    # Top: Find-Decile AdaBoost (M2 for multiclass, M1 for binary) vs Paper FindAttrTest AdaBoost
    fd_ours = [results[n]["means"]["fd_m2"] if results[n]["classes"] > 2 else results[n]["means"]["fd_m1"] for n in names]
    fd_paper = [PAPER_TABLE_2[n]["fat_m2"] if results[n]["classes"] > 2 else PAPER_TABLE_2[n]["fat_m1"] for n in names]

    ax = axes[0]
    b1 = ax.bar(x - w / 2, fd_ours, w, label="Tái lập: AdaBoost + Find-Decile", color="#1f77b4")
    b2 = ax.bar(x + w / 2, fd_paper, w, label="Bài báo gốc: AdaBoost + FindAttrTest", color="#ff7f0e")
    ax.set_ylabel("Tỷ lệ lỗi kiểm thử (%)")
    ax.set_title("So sánh trực diện: AdaBoost (M1 nhị phân / M2 đa lớp) + Find-Decile vs. FindAttrTest (Bảng 2)")
    ax.legend()
    for bar in list(b1) + list(b2):
        h = bar.get_height()
        ax.annotate(f"{h:.1f}", (bar.get_x() + bar.get_width() / 2, h), ha="center", va="bottom", fontsize=7.5)

    # Bottom: DecisionTree AdaBoost vs Paper C4.5 AdaBoost
    dt_ours = [results[n]["means"]["dt_boost"] for n in names]
    dt_paper = [PAPER_TABLE_2[n]["c45_boost"] for n in names]

    ax = axes[1]
    b3 = ax.bar(x - w / 2, dt_ours, w, label="Tái lập: AdaBoost.M1 + DecisionTree (sklearn)", color="#2ca02c")
    b4 = ax.bar(x + w / 2, dt_paper, w, label="Bài báo gốc: AdaBoost.M1 + C4.5", color="#d62728")
    ax.set_ylabel("Tỷ lệ lỗi kiểm thử (%)")
    ax.set_title("So sánh trực diện: AdaBoost.M1 + DecisionTree (sklearn) vs. C4.5 (Bảng 2)")
    ax.set_xticks(x)
    ax.set_xticklabels(names, rotation=28, ha="right")
    ax.legend()
    for bar in list(b3) + list(b4):
        h = bar.get_height()
        ax.annotate(f"{h:.1f}", (bar.get_x() + bar.get_width() / 2, h), ha="center", va="bottom", fontsize=7.5)

    fig.suptitle("Hình 3: Đối chiếu tỷ lệ lỗi kiểm thử giữa kết quả tái lập và Bảng 2 (Freund & Schapire, 1996)", y=1.01)
    fig.tight_layout()
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)


def plot_rounds_sensitivity(results: dict, out_path: Path) -> None:
    """Plot test error, train error, and theoretical upper bound vs T rounds on representative datasets."""
    chosen = [n for n in ("breast-cancer-w", "cleve", "glass", "splice", "letter-recognit", "waveform") if n in results and results[n].get("curves")]
    ncols = 3
    nrows = (len(chosen) + ncols - 1) // ncols
    fig, axes = plt.subplots(nrows, ncols, figsize=(13.5, 4.0 * nrows))
    axes_flat = np.atleast_1d(axes).ravel()

    for ax, name in zip(axes_flat, chosen):
        curves = results[name]["curves"]
        k = results[name]["classes"]
        prefix = "fd_m2" if (k > 2 and "fd_m2_test" in curves) else "fd_m1"
        algo_label = "AdaBoost.M2" if prefix == "fd_m2" else "AdaBoost.M1"

        ts = sorted(int(c) for c in curves[f"{prefix}_test"].keys())
        test_err = [curves[f"{prefix}_test"][str(t)] for t in ts]
        train_err = [curves[f"{prefix}_train"][str(t)] for t in ts]
        bound = [curves[f"{prefix}_bound"][str(t)] for t in ts]
        dt_test = [curves["dt_boost_test"][str(t)] for t in ts]

        ax.plot(ts, test_err, "o-", color="#1f77b4", label=f"{algo_label} (FD) Test", linewidth=1.8, markersize=4)
        ax.plot(ts, train_err, "s--", color="#17becf", label=f"{algo_label} (FD) Train", linewidth=1.3, markersize=3.5)
        ax.plot(ts, bound, ":", color="#7f7f7f", label="Cận trên lý thuyết (ĐL 1/2)", linewidth=1.4)
        ax.plot(ts, dt_test, "^-", color="#2ca02c", label="AdaBoost.M1 (DT) Test", linewidth=1.6, markersize=4)
        ax.set_title(f"{name} (k={k})")
        ax.set_xlabel("Số vòng lặp T")
        ax.set_ylabel("Tỷ lệ lỗi (%)")
        ax.set_ylim(bottom=0)
        ax.legend(fontsize=7.5, loc="best")

    for ax in axes_flat[len(chosen):]:
        ax.axis("off")

    fig.suptitle("Hình 4: Độ nhạy theo số vòng lặp T — Lỗi train/test và cận trên lý thuyết trên các tập tiêu biểu", y=1.01)
    fig.tight_layout()
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)


def plot_ablation_study(ablation: dict, out_path: Path) -> None:
    """Plot ablation results comparing key design choices in Section 1.2.2."""
    datasets = list(ablation["datasets"].keys())
    x = np.arange(len(datasets))

    fig, axes = plt.subplots(2, 2, figsize=(13, 8.2))

    # (a) Reweighting vs Resampling
    ax = axes[0, 0]
    w = 0.35
    v1 = [ablation["datasets"][d]["means"]["baseline_reweight_weighted_q10"] for d in datasets]
    v2 = [ablation["datasets"][d]["means"]["ablation_resampling"] for d in datasets]
    ax.bar(x - w / 2, v1, w, label="Reweighting (Mặc định)", color="#1f77b4")
    ax.bar(x + w / 2, v2, w, label="Resampling", color="#ff7f0e")
    ax.set_title("(a) Reweighting vs. Resampling (Find-Decile)")
    ax.set_ylabel("Lỗi kiểm thử (%)")
    ax.set_xticks(x)
    ax.set_xticklabels(datasets, rotation=22, ha="right")
    ax.legend()

    # (b) Weighted vote log(1/beta_t) vs Uniform vote
    ax = axes[0, 1]
    v3 = [ablation["datasets"][d]["means"]["ablation_uniform_vote"] for d in datasets]
    ax.bar(x - w / 2, v1, w, label="Trọng số log(1/β_t)", color="#1f77b4")
    ax.bar(x + w / 2, v3, w, label="Bỏ phiếu đồng đều (1.0)", color="#d62728")
    ax.set_title("(b) Bỏ phiếu có trọng số vs. Đồng đều")
    ax.set_ylabel("Lỗi kiểm thử (%)")
    ax.set_xticks(x)
    ax.set_xticklabels(datasets, rotation=22, ha="right")
    ax.legend()

    # (c) Threshold resolution: 5-quantiles vs 10-deciles vs Exhaustive
    ax = axes[1, 0]
    w3 = 0.26
    vq5 = [ablation["datasets"][d]["means"]["ablation_q5"] for d in datasets]
    vexh = [ablation["datasets"][d]["means"]["ablation_exhaustive"] for d in datasets]
    ax.bar(x - w3, vq5, w3, label="5 phân vị (4 ngưỡng)", color="#9467bd")
    ax.bar(x, v1, w3, label="Find-Decile (9 ngưỡng)", color="#1f77b4")
    ax.bar(x + w3, vexh, w3, label="Exhaustive (FindAttrTest)", color="#2ca02c")
    ax.set_title("(c) Độ mịn ngưỡng chia đặc trưng số")
    ax.set_ylabel("Lỗi kiểm thử (%)")
    ax.set_xticks(x)
    ax.set_xticklabels(datasets, rotation=22, ha="right")
    ax.legend()

    # (d) Decision Tree pruning strength
    ax = axes[1, 1]
    dt0 = [ablation["datasets"][d]["means"]["dt_unpruned"] for d in datasets]
    dt1 = [ablation["datasets"][d]["means"]["dt_pruned_0005"] for d in datasets]
    dt2 = [ablation["datasets"][d]["means"]["dt_pruned_015"] for d in datasets]
    ax.bar(x - w3, dt0, w3, label="Không tỉa (ccp_alpha=0)", color="#8c564b")
    ax.bar(x, dt1, w3, label="Tỉa nhẹ (ccp_alpha=0.0005)", color="#2ca02c")
    ax.bar(x + w3, dt2, w3, label="Tỉa mạnh (ccp_alpha=0.015)", color="#e377c2")
    ax.set_title("(d) Ảnh hưởng tỉa cành trên DecisionTree + AdaBoost")
    ax.set_ylabel("Lỗi kiểm thử (%)")
    ax.set_xticks(x)
    ax.set_xticklabels(datasets, rotation=22, ha="right")
    ax.legend()

    fig.suptitle("Hình 5: Kết quả phân tích Ablation & Chỉnh sửa thành phần (Mục 1.2.2)", y=1.01)
    fig.tight_layout()
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)

