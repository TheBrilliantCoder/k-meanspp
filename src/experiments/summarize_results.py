"""Build the comparison tables of Section 1.2.3 from the saved benchmark results.

Run from the repository root:

    python -m src.experiments.summarize_results
    python -m src.experiments.summarize_results --output summary.md

The script prints Markdown and does not edit the report.
"""

from __future__ import annotations

import argparse
from decimal import ROUND_HALF_UP, Decimal
import json
from pathlib import Path
import sys

from src.experiments.prepare_data import DATASETS, ROUNDS
from src.utils.metrics import relative_deviation_percent, win_tie_loss
from src.utils.paper_results import ALL_DATASETS, PAPER_TABLE_2, REPLICATION_DATASETS


def best_boost_keys(classes: int) -> tuple[str, str]:
    """Return (our key, paper key) of the AdaBoost variant compared on Find-Decile."""
    return ("fd_m2", "fat_m2") if classes > 2 else ("fd_m1", "fat_m1")


def pair(results: dict, name: str, ours: str, paper: str) -> str:
    """Format one 'ours / paper' cell."""
    value = results[name]["means"].get(ours)
    if value is None:
        return "—"
    reference = PAPER_TABLE_2.get(name, {}).get(paper)
    return f"{value:.2f} / " + ("—" if reference is None else f"{reference:.1f}")


def deviation(results: dict, name: str, ours: str, paper: str) -> str:
    """Format the relative deviation from the paper."""
    if name not in PAPER_TABLE_2:
        return "—"
    value = relative_deviation_percent(results[name]["means"][ours], PAPER_TABLE_2[name][paper])
    return f"{value:+.2f}%".replace("-", "−")


def table(header: list[str], rows: list[list[str]]) -> list[str]:
    lines = ["| " + " | ".join(header) + " |", "|---|" + "---:|" * (len(header) - 1)]
    lines += ["| " + " | ".join(row) + " |" for row in rows]
    return lines


def find_decile_table(results: dict) -> list[str]:
    header = ["Bộ dữ liệu (k)", "Base", "M1 boost", "M1 bag", "M2 boost", "M2 bag", "Δrel AdaBoost"]
    columns = [
        ("fd_base", "fat_base"),
        ("fd_m1", "fat_m1"),
        ("fd_bag_err", "fat_bag_err"),
        ("fd_m2", "fat_m2"),
        ("fd_bag_pl", "fat_bag_pl"),
    ]
    rows = []
    for name in ALL_DATASETS:
        classes = results[name]["classes"]
        rows.append(
            [f"`{name}` ({classes})"]
            + [pair(results, name, ours, paper) for ours, paper in columns]
            + [deviation(results, name, *best_boost_keys(classes))]
        )
    return table(header, rows)


def tree_table(results: dict) -> list[str]:
    header = ["Bộ dữ liệu (k)", "Base", "boost", "bag", "Δrel boost", "Δrel bag"]
    rows = []
    for name in ALL_DATASETS:
        rows.append([
            f"`{name}` ({results[name]['classes']})",
            pair(results, name, "dt_base", "c45_base"),
            pair(results, name, "dt_boost", "c45_boost"),
            pair(results, name, "dt_bag", "c45_bag"),
            deviation(results, name, "dt_boost", "c45_boost"),
            deviation(results, name, "dt_bag", "c45_bag"),
        ])
    return table(header, rows)


def mean_absolute_errors(results: dict) -> tuple[float, float]:
    """Mean absolute gap to the paper for AdaBoost: (Find-Decile, decision tree)."""
    find_decile, tree = [], []
    for name in REPLICATION_DATASETS:
        means = results[name]["means"]
        ours, paper = best_boost_keys(results[name]["classes"])
        find_decile.append(abs(means[ours] - PAPER_TABLE_2[name][paper]))
        tree.append(abs(means["dt_boost"] - PAPER_TABLE_2[name]["c45_boost"]))
    count = len(REPLICATION_DATASETS)
    return sum(find_decile) / count, sum(tree) / count


def average_improvement(results: dict, key: str) -> Decimal:
    """Average a stored per-dataset improvement, rounding halves up."""
    values = [Decimal(str(results[name]["comparison"]["improvements"][key])) for name in REPLICATION_DATASETS]
    return (sum(values) / len(values)).quantize(Decimal("0.01"), rounding=ROUND_HALF_UP)


def summary_table(results: dict) -> list[str]:
    rows = []
    for label, key in (
        ("Cải thiện TB: AdaBoost + Find-Decile so với Base", "fd_boost"),
        ("Cải thiện TB: Bagging (error) + Find-Decile so với Base", "fd_bag_err"),
        ("Cải thiện TB: AdaBoost + DecisionTree so với Base", "dt_boost"),
        ("Cải thiện TB: Bagging + DecisionTree so với Base", "dt_bag"),
    ):
        rows.append([
            label,
            f"{average_improvement(results, key + '_ours_pct')}%",
            f"{average_improvement(results, key + '_paper_pct')}%",
        ])

    ours = {name: results[name]["means"] for name in REPLICATION_DATASETS}
    boost = {name: best_boost_keys(results[name]["classes"]) for name in REPLICATION_DATASETS}
    our_boost = [ours[name][boost[name][0]] for name in REPLICATION_DATASETS]
    paper_boost = [PAPER_TABLE_2[name][boost[name][1]] for name in REPLICATION_DATASETS]

    def our_column(key):
        return [ours[name][key] for name in REPLICATION_DATASETS]

    def paper_column(key):
        return [PAPER_TABLE_2[name][key] for name in REPLICATION_DATASETS]

    for label, our_pair, paper_pair in (
        (
            "Thắng–Hòa–Thua: Boosting vs. Bagging (Find-Decile)",
            (our_boost, our_column("fd_bag_err")),
            (paper_boost, paper_column("fat_bag_err")),
        ),
        (
            "Thắng–Hòa–Thua: Boosting vs. Bagging (Tree)",
            (our_column("dt_boost"), our_column("dt_bag")),
            (paper_column("c45_boost"), paper_column("c45_bag")),
        ),
        (
            "Thắng–Hòa–Thua: Boosting (Find-Decile) vs. cây đơn",
            (our_boost, our_column("dt_base")),
            (paper_boost, paper_column("c45_base")),
        ),
    ):
        rows.append([
            label,
            " – ".join(map(str, win_tie_loss(*our_pair))),
            " – ".join(map(str, win_tie_loss(*paper_pair))),
        ])

    header = [f"Chỉ số trên {len(REPLICATION_DATASETS)} bộ tái lập", "Tái lập", "Bài báo"]
    return table(header, rows)


def build_summary(results: dict) -> str:
    find_decile_mae, tree_mae = mean_absolute_errors(results)
    lines = ["## Bảng 1a: Find-Decile (tái lập / bài báo)", "", *find_decile_table(results), ""]
    lines += ["## Bảng 1b: DecisionTree và C4.5 (tái lập / bài báo)", "", *tree_table(results), ""]
    lines += [
        "## Sai lệch tuyệt đối trung bình (MAE) của AdaBoost",
        "",
        f"- Find-Decile so với FindAttrTest: {find_decile_mae:.2f} điểm phần trăm",
        f"- DecisionTree so với C4.5: {tree_mae:.2f} điểm phần trăm",
        "",
    ]
    lines += ["## Mức độ cải thiện và Thắng–Hòa–Thua (ngưỡng 2 điểm %)", "", *summary_table(results)]
    return "\n".join(lines) + "\n"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--input", type=Path, default=Path("report/results_summary.json"))
    parser.add_argument("--output", type=Path, help="Write to this file instead of the terminal.")
    args = parser.parse_args()

    results = json.loads(args.input.read_text(encoding="utf-8"))["datasets"]
    missing = [name for name in ALL_DATASETS if name not in results]
    if missing:
        parser.error(f"{args.input} lacks dataset(s): {', '.join(missing)}")
    for name in ALL_DATASETS:
        trials = 20 if DATASETS[name].train_size is not None else 100
        if (results[name]["trials"], results[name]["rounds"]) != (trials, ROUNDS):
            print(f"warning: {name} is not a full run (expected {trials} trials, {ROUNDS} rounds)", file=sys.stderr)

    summary = build_summary(results)
    if args.output:
        args.output.write_text(summary, encoding="utf-8")
    else:
        # Windows consoles may default to an encoding without Vietnamese characters.
        sys.stdout.reconfigure(encoding="utf-8")
        sys.stdout.write(summary)


if __name__ == "__main__":
    main()
