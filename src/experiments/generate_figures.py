"""Generate all figures for Sections 1.2.2 and 1.2.3 from saved JSON summaries."""

from __future__ import annotations

import json
from pathlib import Path

from src.utils.plotting import (
    plot_ablation_study,
    plot_boosting_vs_bagging,
    plot_pseudoloss_vs_error,
    plot_replication_vs_paper,
    plot_rounds_sensitivity,
)


def main() -> None:
    results_path = Path("report/results_summary.json")
    ablation_path = Path("report/ablation_summary.json")
    fig_dir = Path("report/figures")
    fig_dir.mkdir(parents=True, exist_ok=True)

    results_data = json.loads(results_path.read_text(encoding="utf-8"))["datasets"]
    plot_pseudoloss_vs_error(results_data, fig_dir / "fig1_pseudoloss_vs_error.png")
    plot_boosting_vs_bagging(results_data, fig_dir / "fig2_boosting_vs_bagging.png")
    plot_replication_vs_paper(results_data, fig_dir / "fig3_replication_vs_paper.png")
    plot_rounds_sensitivity(results_data, fig_dir / "fig4_rounds_sensitivity.png")

    if ablation_path.exists():
        ablation_data = json.loads(ablation_path.read_text(encoding="utf-8"))
        plot_ablation_study(ablation_data, fig_dir / "fig5_ablation_study.png")

    print(f"Generated figures in {fig_dir.resolve()}")


if __name__ == "__main__":
    main()

