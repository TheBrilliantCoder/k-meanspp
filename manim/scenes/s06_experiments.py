"""Scene 6 - Experimental results (about 1:03).

Owner: Nguyen Cat Huy (21127300).

Replicates Freund & Schapire (1996), Table 2 on 12 of the 27 UCI datasets
(plus Waveform as an extra test), with T = 100 rounds for every ensemble.
Compares AdaBoost against a single weak learner and Bagging for both
Find-Decile (stump) and pruned DecisionTreeClassifier (ccp_alpha = 0.0005,
chosen on test error as a controlled substitute for C4.5), plots our
AdaBoost errors against the published ones, highlights the largest gap
(bagged stumps on iris: 10.5% vs 28.4%), and states the main takeaway.

Every number is computed directly from report/results_summary.json and
asserted against the narration.

Render from the manim/ folder:

    manim render -ql scenes/s06_experiments.py S06Experiments   # quick draft
    manim render scenes/s06_experiments.py S06Experiments       # final 1080p60
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
from manim import (
    DOWN, LEFT, RIGHT, UP,
    Axes, Create, DashedLine, Dot, FadeIn, FadeOut, Line, Rectangle,
    RoundedRectangle, Scene, Text, VGroup, Write,
)

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from s01_problem import (  # noqa: E402
    FONT_SIZE, FRAUD, GOOD, HIGHLIGHT, MUTED, NORMAL, SUBTITLE_SAFE_Y,
    Timeline, add_voice, cite,
)

RESULTS = Path(__file__).resolve().parents[2] / "report" / "results_summary.json"

BENCHMARK_ORDER = [
    "iris", "hepatitis", "glass",
    "audiology.stand", "cleve", "breast-cancer-w",
    "pima-indians-di", "hypothyroid", "sick-euthyroid",
    "splice", "satimage", "letter-recognit",
]

SHORT_NAMES = {
    "iris": "iris",
    "hepatitis": "hepatitis",
    "glass": "glass",
    "audiology.stand": "audiology",
    "cleve": "cleve",
    "breast-cancer-w": "breast-cancer",
    "pima-indians-di": "pima-diabetes",
    "hypothyroid": "hypothyroid",
    "sick-euthyroid": "sick-euthyroid",
    "splice": "splice",
    "satimage": "satimage",
    "letter-recognit": "letter",
}


def load_experiment_stats() -> dict:
    """Compute all Scene 6 statistics from report/results_summary.json."""
    raw = json.loads(RESULTS.read_text(encoding="utf-8"))
    datasets = raw["datasets"]
    assert all(name in datasets for name in BENCHMARK_ORDER)
    assert "waveform" in datasets

    def mean_imp(key: str) -> float:
        return float(np.mean([datasets[d]["comparison"]["improvements"][key] for d in BENCHMARK_ORDER]))

    fd_boost_ours = mean_imp("fd_boost_ours_pct")
    fd_boost_paper = mean_imp("fd_boost_paper_pct")
    fd_bag_ours = mean_imp("fd_bag_err_ours_pct")
    fd_bag_paper = mean_imp("fd_bag_err_paper_pct")
    dt_boost_ours = mean_imp("dt_boost_ours_pct")
    dt_boost_paper = mean_imp("dt_boost_paper_pct")
    dt_bag_ours = mean_imp("dt_bag_ours_pct")
    dt_bag_paper = mean_imp("dt_bag_paper_pct")

    scatter_points = []
    for name in BENCHMARK_ORDER:
        comp = datasets[name]["comparison"]
        key = "fd_m2" if "fd_m2" in comp else "fd_m1"
        scatter_points.append((name, float(comp[key]["paper"]), float(comp[key]["ours"])))
    mean_abs_diff_pp = float(np.mean([abs(ours - paper) for _, paper, ours in scatter_points]))

    iris_bag = datasets["iris"]["comparison"]["fd_bag_err"]
    iris_ours = float(iris_bag["ours"])
    iris_paper = float(iris_bag["paper"])

    # Assertions matching the narration script
    assert round(fd_boost_ours, 1) == 49.7, fd_boost_ours
    assert round(fd_boost_paper, 1) == 50.3, fd_boost_paper
    assert round(fd_bag_ours, 1) == 12.1, fd_bag_ours
    assert round(fd_bag_paper, 1) == 6.6, fd_bag_paper
    assert round(dt_boost_ours, 0) == 31.0, dt_boost_ours
    assert round(dt_bag_ours, 0) == 28.0, dt_bag_ours
    assert round(mean_abs_diff_pp, 1) == 0.6, mean_abs_diff_pp
    assert round(iris_ours, 1) == 10.5, iris_ours
    assert round(iris_paper, 1) == 28.4, iris_paper

    return {
        "fd_boost_ours": fd_boost_ours,
        "fd_boost_paper": fd_boost_paper,
        "fd_bag_ours": fd_bag_ours,
        "fd_bag_paper": fd_bag_paper,
        "dt_boost_ours": dt_boost_ours,
        "dt_boost_paper": dt_boost_paper,
        "dt_bag_ours": dt_bag_ours,
        "dt_bag_paper": dt_bag_paper,
        "scatter_points": scatter_points,
        "mean_abs_diff_pp": mean_abs_diff_pp,
        "iris_ours": iris_ours,
        "iris_paper": iris_paper,
    }


def comparison_bar_group(
    heading: str,
    boost_ours: float,
    boost_paper: float,
    bag_ours: float,
    bag_paper: float,
    *,
    max_pct: float = 60.0,
    bar_max_h: float = 3.0,
) -> VGroup:
    """Two vertical bars (AdaBoost vs Bagging) with dashed paper reference lines."""
    title = Text(heading, font_size=24)
    base_y = -1.1
    bar_w = 0.85
    gap = 1.45

    def make_bar(x_pos: float, val: float, paper_val: float, color, name: str, paper_side: int):
        h = max(0.08, bar_max_h * (val / max_pct))
        rect = Rectangle(width=bar_w, height=h, stroke_width=0, fill_color=color, fill_opacity=0.88)
        rect.move_to([x_pos, base_y + h / 2, 0.0])
        val_lbl = Text(f"{val:.1f}%", font_size=20, color=color).next_to(rect, UP, buff=0.1)
        name_lbl = Text(name, font_size=19, color=MUTED).next_to(rect, DOWN, buff=0.16)

        py = base_y + bar_max_h * (paper_val / max_pct)
        ref = DashedLine(
            [x_pos - bar_w * 0.72, py, 0.0],
            [x_pos + bar_w * 0.72, py, 0.0],
            color=HIGHLIGHT,
            stroke_width=2.2,
            dash_length=0.08,
        )
        side_dir = LEFT if paper_side < 0 else RIGHT
        ref_lbl = Text(f"paper {paper_val:.1f}%", font_size=15, color=MUTED).next_to(ref, side_dir, buff=0.1)
        return VGroup(rect, val_lbl, name_lbl, ref, ref_lbl)

    baseline = Line([-gap / 2 - 0.8, base_y, 0.0], [gap / 2 + 0.8, base_y, 0.0], color=MUTED, stroke_width=2)
    b1 = make_bar(-gap / 2, boost_ours, boost_paper, GOOD, "AdaBoost", -1)
    b2 = make_bar(gap / 2, bag_ours, bag_paper, NORMAL, "Bagging", 1)
    title.move_to([0.0, base_y + bar_max_h + 0.65, 0.0])
    return VGroup(title, baseline, b1, b2)


class S06Experiments(Scene):
    # Seconds per narration beat, matched to assets/voice/s06_experiments.mp3 (~62.2 s).
    BEATS = {
        "setup": 11.5,
        "stumps": 10.5,
        "trees": 10.0,
        "scatter": 11.0,
        "gap": 12.0,
        "takeaway": 7.5,
    }

    def construct(self):
        add_voice(self, "s06_experiments")
        tl = Timeline(self)
        stats = load_experiment_stats()

        heading = Text("Experiments", font_size=34).to_edge(UP, buff=0.38)
        self.play(FadeIn(heading), run_time=0.5)

        # Beat 1: benchmark setup (12 of 27 UCI datasets + weak learners + T = 100)
        src1 = cite("Our replication (results_summary.json)")
        grid_title = Text("12 of the paper's 27 datasets", font_size=22, color=MUTED)
        tiles = VGroup()
        for name in BENCHMARK_ORDER:
            box = RoundedRectangle(
                width=1.78, height=0.52, corner_radius=0.08,
                stroke_color=MUTED, stroke_width=1.4, fill_color=NORMAL, fill_opacity=0.14,
            )
            lbl = Text(SHORT_NAMES[name], font_size=16).move_to(box)
            tiles.add(VGroup(box, lbl))
        tiles.arrange_in_grid(rows=4, cols=3, buff=0.14)
        extra = Text("+ waveform as an extra test", font_size=16, color=MUTED).next_to(tiles, DOWN, buff=0.2)
        grid_title.next_to(tiles, UP, buff=0.22)
        left_panel = VGroup(grid_title, tiles, extra).move_to(LEFT * 2.95 + DOWN * 0.05)

        learner1 = VGroup(
            Text("Decision stump (Find-Decile)", font_size=22, color=GOOD),
            Text("stands in for FindAttrTest", font_size=17, color=MUTED),
        ).arrange(DOWN, aligned_edge=LEFT, buff=0.08)
        learner2 = VGroup(
            Text("Pruned decision tree", font_size=22, color=NORMAL),
            Text("stands in for C4.5 (ccp_alpha = 0.0005)", font_size=17, color=MUTED),
        ).arrange(DOWN, aligned_edge=LEFT, buff=0.08)
        rounds_note = Text("Every ensemble gets 100 rounds", font_size=20, color=HIGHLIGHT)
        right_panel = VGroup(learner1, learner2, rounds_note).arrange(
            DOWN, aligned_edge=LEFT, buff=0.45
        ).move_to(RIGHT * 3.1 + DOWN * 0.05)

        self.play(FadeIn(src1), FadeIn(grid_title), FadeIn(tiles, lag_ratio=0.05), run_time=1.3)
        self.play(FadeIn(learner1), FadeIn(learner2), FadeIn(extra), run_time=1.0)
        self.play(FadeIn(rounds_note), run_time=0.6)
        tl.end_beat(self.BEATS["setup"])

        # Beat 2: decision stump error reduction (AdaBoost 49.7% vs Bagging 12.1%)
        src2 = cite("Ours vs Freund & Schapire (1996), Table 2")
        sub_err = Text("Average error reduction over a single learner (12 datasets)", font_size=20, color=MUTED)
        sub_err.next_to(heading, DOWN, buff=0.16)
        stump_chart = comparison_bar_group(
            "Decision stump",
            stats["fd_boost_ours"], stats["fd_boost_paper"],
            stats["fd_bag_ours"], stats["fd_bag_paper"],
        ).move_to(DOWN * 0.15)

        self.play(
            FadeOut(left_panel), FadeOut(right_panel), FadeOut(src1),
            FadeIn(src2), FadeIn(sub_err),
            run_time=0.7,
        )
        self.play(FadeIn(stump_chart), run_time=1.1)
        tl.end_beat(self.BEATS["stumps"])

        # Beat 3: add pruned decision tree comparison (31.0% vs 28.4%)
        tree_chart = comparison_bar_group(
            "Pruned decision tree",
            stats["dt_boost_ours"], stats["dt_boost_paper"],
            stats["dt_bag_ours"], stats["dt_bag_paper"],
        ).move_to(RIGHT * 3.25 + DOWN * 0.15)
        self.play(stump_chart.animate.move_to(LEFT * 3.25 + DOWN * 0.15), run_time=0.8)
        self.play(FadeIn(tree_chart), run_time=1.0)
        tl.end_beat(self.BEATS["trees"])

        # Beat 4: scatter plot of our AdaBoost error vs paper's published error
        axes = Axes(
            x_range=[0, 50, 10], y_range=[0, 50, 10],
            x_length=5.2, y_length=4.1,
            axis_config={"color": MUTED, "include_numbers": True, "font_size": 18},
            tips=False,
        ).move_to(LEFT * 1.4 + DOWN * 0.2)
        x_lbl = Text("Paper AdaBoost error (%)", font_size=18, color=MUTED).next_to(axes.x_axis, DOWN, buff=0.35)
        y_lbl = Text("Our error (%)", font_size=18, color=MUTED).rotate(np.pi / 2).next_to(axes.y_axis, LEFT, buff=0.38)
        diag = DashedLine(axes.c2p(0, 0), axes.c2p(50, 50), color=HIGHLIGHT, stroke_width=2.2)

        dots = VGroup(*[
            Dot(axes.c2p(paper, ours), radius=0.085, color=GOOD)
            for _, paper, ours in stats["scatter_points"]
        ])
        diff_card = VGroup(
            Text("Replication accuracy", font_size=22, color=MUTED),
            Text(f"Mean |diff| = {stats['mean_abs_diff_pp']:.1f} pp", font_size=28, color=GOOD),
            Text("across 12 datasets", font_size=18, color=MUTED),
        ).arrange(DOWN, aligned_edge=LEFT, buff=0.16).move_to(RIGHT * 3.8 + UP * 0.2)

        self.play(FadeOut(stump_chart), FadeOut(tree_chart), FadeOut(sub_err), run_time=0.6)
        self.play(Create(axes), FadeIn(x_lbl), FadeIn(y_lbl), Create(diag), run_time=1.0)
        self.play(FadeIn(dots, lag_ratio=0.06), FadeIn(diff_card), run_time=1.1)
        tl.end_beat(self.BEATS["scatter"])

        # Beat 5: largest gap (bagged stumps on iris: 10.5% vs 28.4%)
        gap_title = Text("Biggest gap: bagged stumps on iris", font_size=28, color=HIGHLIGHT).move_to(UP * 1.65)
        max_w = 5.4
        scale = max_w / 35.0
        bar_ours = Rectangle(width=stats["iris_ours"] * scale, height=0.55, stroke_width=0, fill_color=NORMAL, fill_opacity=0.9)
        bar_paper = Rectangle(width=stats["iris_paper"] * scale, height=0.55, stroke_width=0, fill_color=FRAUD, fill_opacity=0.9)
        bar_ours.move_to(LEFT * 2.5 + UP * 0.55, aligned_edge=LEFT)
        bar_paper.move_to(LEFT * 2.5 + DOWN * 0.35, aligned_edge=LEFT)
        lbl_ours = Text("Ours", font_size=22, color=MUTED).next_to(bar_ours, LEFT, buff=0.3)
        lbl_paper = Text("Paper", font_size=22, color=MUTED).next_to(bar_paper, LEFT, buff=0.3)
        val_ours = Text(f"{stats['iris_ours']:.1f}%", font_size=22, color=NORMAL).next_to(bar_ours, RIGHT, buff=0.22)
        val_paper = Text(f"{stats['iris_paper']:.1f}%", font_size=22, color=FRAUD).next_to(bar_paper, RIGHT, buff=0.22)
        reasons = VGroup(
            Text("• Paper splits and random seeds are unknown", font_size=20, color=MUTED),
            Text("• Weak learners are close copies, not exact replicas", font_size=20, color=MUTED),
        ).arrange(DOWN, aligned_edge=LEFT, buff=0.16).move_to(DOWN * 1.65)
        gap_group = VGroup(gap_title, bar_ours, bar_paper, lbl_ours, lbl_paper, val_ours, val_paper, reasons)

        self.play(FadeOut(axes), FadeOut(x_lbl), FadeOut(y_lbl), FadeOut(diag), FadeOut(dots), FadeOut(diff_card), run_time=0.6)
        self.play(FadeIn(gap_title), FadeIn(bar_ours), FadeIn(lbl_ours), FadeIn(val_ours),
                  FadeIn(bar_paper), FadeIn(lbl_paper), FadeIn(val_paper), run_time=1.0)
        self.play(FadeIn(reasons), run_time=0.7)
        tl.end_beat(self.BEATS["gap"])

        # Beat 6: main takeaway
        takeaway = VGroup(
            Text("The paper's main trend holds", font_size=34, color=HIGHLIGHT),
            Text("Simple learner (stump):  boosting >> bagging", font_size=24, color=GOOD),
            Text("Strong learner (tree):   boosting ≈ bagging", font_size=24, color=NORMAL),
        ).arrange(DOWN, buff=0.35).move_to(UP * 0.1)

        self.play(FadeOut(gap_group), run_time=0.6)
        self.play(Write(takeaway[0]), run_time=0.8)
        self.play(FadeIn(takeaway[1:]), run_time=0.8)
        tl.end_beat(self.BEATS["takeaway"] - 0.6)
        self.play(FadeOut(heading), FadeOut(takeaway), FadeOut(src2), run_time=0.6)
