"""Scene 3 follows the approved AdaBoost.M1 storyboard (2:30)."""

from fractions import Fraction
from pathlib import Path

import numpy as np
from manim import (
    DOWN, LEFT, RIGHT, UP, Axes, Circle, Create, FadeIn, FadeOut, Line,
    MathTex, Polygon, ReplacementTransform, Scene, Square, Text, Transform, VGroup,
)

from common.m1_demo import DecisionStump, ensemble_scores, make_demo_data, run_demo
from common.style import (
    BACKGROUND, BODY_SIZE, FONT, FOREGROUND, HIGHLIGHT, LABEL_SIZE, MUTED,
    NEGATIVE, POSITIVE, TITLE_SIZE, apply_theme,
)
from common.visuals import source_label, stump_line, vote_bar, weighted_points

apply_theme()


CLASS_COLOR = {1: POSITIVE, -1: NEGATIVE}
VOICE = Path(__file__).resolve().parents[1] / "assets" / "voice" / "s03_adaboost_m1.mp3"


def caption(text, *, color=FOREGROUND, size=BODY_SIZE):
    return Text(text, font=FONT, font_size=size, color=color)


def math_label(latex):
    return MathTex(latex, font_size=36, color=FOREGROUND)


def fraction_latex(value):
    ratio = Fraction(float(value)).limit_denominator()
    if ratio.denominator == 1:
        return str(ratio.numerator)
    return rf"\frac{{{ratio.numerator}}}{{{ratio.denominator}}}"


def ensemble_regions(axes, rounds):
    """Partition at stump thresholds and outline edges between opposite votes."""
    bounds = (axes.x_range, axes.y_range)
    cuts = [
        sorted({
            low, high,
            *(step.stump.threshold for step in rounds
              if step.stump.axis == axis and low < step.stump.threshold < high),
        })
        for axis, (low, high, _) in enumerate(bounds)
    ]
    xs, ys = cuts
    centers = np.array([
        ((x0 + x1) / 2, (y0 + y1) / 2)
        for x0, x1 in zip(xs, xs[1:])
        for y0, y1 in zip(ys, ys[1:])
    ])
    # Break a tied score in favor of +1, the first class in this demo's vote.
    winners = np.where(ensemble_scores(centers, rounds) >= 0, 1, -1)
    winners = winners.reshape(len(xs) - 1, len(ys) - 1)
    cells = VGroup()
    edges = VGroup()
    for i, (x0, x1) in enumerate(zip(xs, xs[1:])):
        for j, (y0, y1) in enumerate(zip(ys, ys[1:])):
            label = winners[i, j]
            corners = [axes.c2p(x, y) for x, y in ((x0, y0), (x1, y0), (x1, y1), (x0, y1))]
            cells.add(Polygon(
                *corners, stroke_width=0, fill_color=CLASS_COLOR[label], fill_opacity=0.22,
            ).set_z_index(-2))
            if i and label != winners[i - 1, j]:
                edges.add(Line(corners[0], corners[3], color=FOREGROUND, stroke_width=3))
            if j and label != winners[i, j - 1]:
                edges.add(Line(corners[0], corners[1], color=FOREGROUND, stroke_width=3))
    edges.set_z_index(2)
    return cells, edges


class S03AdaBoostM1(Scene):
    def construct(self):
        self.camera.background_color = BACKGROUND
        if VOICE.is_file():
            self.add_sound(str(VOICE))
        self.points, self.labels = make_demo_data()
        self.rounds = run_demo(self.points, self.labels)
        self.axes = Axes(
            x_range=(-2, 2, 1), y_range=(-1.5, 1.5, 1), x_length=6.1, y_length=4.2,
            axis_config={"color": MUTED, "stroke_width": 2, "tip_width": 0.16, "tip_height": 0.16},
        ).move_to(LEFT * 3.45 + UP * 0.12)
        self.markers = self.points_at(self.rounds[0].weights)
        self.panel = VGroup()
        title = caption("AdaBoost.M1", size=TITLE_SIZE).to_edge(UP, buff=0.42)
        self.add(source_label("Freund & Schapire (1996), Fig. 1"))
        self.play(FadeIn(title), Create(self.axes))
        self.training_example()
        self.first_error()
        self.reweight_examples()
        self.next_stumps()
        self.combine_votes()
        self.show_boundary()

    def hold_until(self, timestamp):
        """Keep the visual beats aligned to storyboard timecodes."""
        remaining = timestamp - self.time
        if remaining > 0:
            self.wait(remaining, frozen_frame=True)

    def points_at(self, weights):
        return weighted_points(self.axes, self.points, self.labels, weights)

    def show_panel(self, *lines):
        panel = VGroup(*lines).arrange(DOWN, aligned_edge=LEFT, buff=0.34)
        if panel.width > 6:
            panel.scale_to_fit_width(6)
        panel.move_to(RIGHT * 0.38 + UP * 2.02, aligned_edge=LEFT + UP)
        animations = [FadeIn(panel)]
        if len(self.panel):
            animations.append(FadeOut(self.panel))
        self.play(*animations, run_time=0.6)
        self.panel = panel

    def rings(self, mask, color=HIGHLIGHT):
        return VGroup(*[
            Circle(radius=max(point.width, point.height) / 2 + 0.07,
                   color=color, stroke_width=3).move_to(point).set_z_index(4)
            for point, selected in zip(self.markers, mask, strict=True) if selected
        ])

    def training_example(self):
        legend = VGroup(
            VGroup(Circle(radius=0.11, color=POSITIVE, fill_opacity=1),
                   caption("Blue class", size=LABEL_SIZE)).arrange(RIGHT, buff=0.22),
            VGroup(Square(side_length=0.21, color=NEGATIVE, fill_opacity=1),
                   caption("Orange class", size=LABEL_SIZE)).arrange(RIGHT, buff=0.22),
        ).arrange(DOWN, aligned_edge=LEFT, buff=0.24)
        self.play(FadeIn(self.markers))
        self.show_panel(caption("Training examples"), legend,
                        math_label(rf"D_1(i)={fraction_latex(self.rounds[0].weights[0])}"))
        self.hold_until(12)
        self.show_panel(caption("Decision stump"), caption("One split on one feature", color=MUTED))
        first = self.rounds[0].stump
        scan = stump_line(self.axes, DecisionStump(0, -1.65, -1))
        self.play(Create(scan), run_time=0.6)
        self.play(Transform(scan, stump_line(self.axes, DecisionStump(0, 1.65, -1))), run_time=1.5)
        horizontal_scan = stump_line(self.axes, DecisionStump(1, 1.25, -1))
        self.play(ReplacementTransform(scan, horizontal_scan))
        scan = horizontal_scan
        self.play(Transform(scan, stump_line(self.axes, DecisionStump(1, -1.25, -1))), run_time=1.4)
        self.split = stump_line(self.axes, first)
        self.play(ReplacementTransform(scan, self.split), run_time=0.6)
        self.hold_until(20)

    def first_error(self):
        first = self.rounds[0]
        self.shading, _ = ensemble_regions(self.axes, self.rounds[:1])
        self.mistakes = self.rings(first.incorrect)
        self.play(FadeIn(self.shading), run_time=0.8)
        self.show_panel(caption("Round 1"), caption("Blue above the split", color=POSITIVE),
                        caption("Orange below the split", color=NEGATIVE))
        self.hold_until(27)
        self.play(Create(self.mistakes))
        error = math_label(
            rf"\epsilon_1=\frac{{{np.count_nonzero(first.incorrect)}}}"
            rf"{{{len(self.points)}}}={fraction_latex(first.epsilon)}"
        )
        self.hold_until(33)
        self.show_panel(caption("Weighted error"), error)
        self.hold_until(41)
        self.show_panel(caption("Weighted error"), error.copy(),
                        math_label(rf"\beta_1=\frac{{\epsilon_1}}{{1-\epsilon_1}}={fraction_latex(first.beta)}"))
        self.hold_until(46)

    def reweight_examples(self):
        first = self.rounds[0]
        scaled = first.weights * np.where(first.incorrect, 1.0, first.beta)
        self.play(FadeOut(self.shading), FadeOut(self.mistakes), run_time=0.6)
        self.show_panel(caption("1. Multiply correct weights"),
                        math_label(rf"\text{{Correct: }}\times {fraction_latex(first.beta)}"),
                        math_label(r"\text{Wrong: }\times 1"))
        self.play(Transform(self.markers, self.points_at(scaled)), run_time=1.4)
        self.hold_until(56)
        self.show_panel(caption("2. Normalize"),
                        math_label(rf"\text{{Divide all weights by }}{fraction_latex(scaled.sum())}"))
        self.play(Transform(self.markers, self.points_at(first.next_weights)), run_time=1.4)
        self.hold_until(61)
        self.show_panel(caption("New weight per point"),
                        math_label(rf"\text{{Wrong: }}{fraction_latex(first.next_weights[first.incorrect][0])}"),
                        math_label(rf"\text{{Correct: }}{fraction_latex(first.next_weights[~first.incorrect][0])}"),
                        math_label(rf"\text{{Total on mistakes: }}{fraction_latex(first.next_weights[first.incorrect].sum())}"))
        wrong_index = np.flatnonzero(first.incorrect)[-1]
        correct_index = np.argmin(self.points[:, 1])
        wrong_weight = math_label(fraction_latex(first.next_weights[wrong_index])).scale(0.78)
        correct_weight = math_label(fraction_latex(first.next_weights[correct_index])).scale(0.78)
        wrong_weight.next_to(self.markers[wrong_index], UP, buff=0.15)
        correct_weight.next_to(self.markers[correct_index], DOWN, buff=0.12)
        self.mistakes = VGroup(self.rings(first.incorrect), wrong_weight, correct_weight)
        self.play(FadeIn(self.mistakes), run_time=0.6)
        self.hold_until(72)

    def next_stumps(self):
        first, second, third = self.rounds
        split = stump_line(self.axes, second.stump)
        self.play(ReplacementTransform(self.split, split), FadeOut(self.mistakes))
        self.show_panel(caption("Round 2"), caption("Find the best split again", color=MUTED))
        self.hold_until(78)
        corrected = self.rings(first.incorrect & ~second.incorrect, color=POSITIVE)
        self.play(Create(corrected), run_time=0.7)
        self.hold_until(83)
        mistakes = self.rings(second.incorrect)
        self.play(FadeOut(corrected), Create(mistakes), run_time=0.7)
        count = np.count_nonzero(second.incorrect)
        weight = second.weights[second.incorrect][0]
        self.show_panel(caption("Round 2 · Weighted error"),
                        math_label(rf"\epsilon_2={count}\times {weight:.2f}={second.epsilon:.2f}"))
        self.hold_until(91)
        self.play(Transform(self.markers, self.points_at(second.next_weights)), FadeOut(mistakes))
        self.split = stump_line(self.axes, third.stump)
        self.play(ReplacementTransform(split, self.split))
        self.show_panel(caption("Round 3 · Weighted error"),
                        math_label(rf"\epsilon_3\approx {third.epsilon:.3f}"))
        self.hold_until(98)

    def combine_votes(self):
        point = 6  # Column 3, row 2, counting from the lower left.
        probe = self.points[[point]]
        self.play(FadeOut(self.split), Transform(self.markers, self.points_at(self.rounds[0].weights)))
        self.probe = self.rings(np.arange(len(self.points)) == point)
        self.play(Create(self.probe))
        vote_formula = math_label(r"\alpha_t=\log(1/\beta_t)")
        self.show_panel(caption("Weighted vote"), vote_formula)
        self.hold_until(109)
        labels = [int(step.stump.predict(probe)[0]) for step in self.rounds]
        bars = VGroup()
        for i, (label, step) in enumerate(zip(labels, self.rounds, strict=True), start=1):
            row = vote_bar(f"Round {i}", step.vote_weight, CLASS_COLOR[label], unit_width=1.15)
            row.add(caption(f"{step.vote_weight:.2f}", size=LABEL_SIZE).next_to(row[1], RIGHT, buff=0.2))
            bars.add(row)
        bars.arrange(DOWN, aligned_edge=LEFT, buff=0.22)
        bar_origin = max(row[1].get_left()[0] for row in bars)
        for row in bars:
            shift = RIGHT * (bar_origin - row[1].get_left()[0])
            row[1].shift(shift)
            row[2].shift(shift)
        self.show_panel(caption("Weighted vote"), vote_formula.copy(), bars)
        self.hold_until(119)
        totals = {
            label: sum(step.vote_weight for vote, step in zip(labels, self.rounds, strict=True) if vote == label)
            for label in CLASS_COLOR
        }
        self.show_panel(caption("Blue wins the vote", color=POSITIVE),
                        caption(f"Blue   {totals[1]:.2f}", color=POSITIVE),
                        caption(f"Orange   {totals[-1]:.2f}", color=NEGATIVE),
                        math_label(r"h_{\mathrm{fin}}(x)=\arg\max_y\sum_{t:h_t(x)=y}\log(1/\beta_t)"))
        self.hold_until(127)

    def show_boundary(self):
        self.play(FadeOut(self.probe), run_time=0.5)
        displayed = VGroup()
        for count, until in enumerate((134, 140, 146), start=1):
            prefix = self.rounds[:count]
            shade, edges = ensemble_regions(self.axes, prefix)
            incorrect = np.where(ensemble_scores(self.points, prefix) >= 0, 1, -1) != self.labels
            outline = self.rings(incorrect)
            current = VGroup(shade, edges, outline)
            self.play(FadeOut(displayed), FadeIn(current), run_time=0.6)
            displayed = current
            self.show_panel(caption("Ensemble decision boundary"),
                            caption(f"After {count} {'round' if count == 1 else 'rounds'}", color=MUTED),
                            caption(f"Training mistakes   {np.count_nonzero(incorrect)} / {len(self.points)}"))
            self.hold_until(until)
        self.show_panel(caption("Training error"),
                        caption("How small can it get?", color=MUTED))
        self.hold_until(150)
