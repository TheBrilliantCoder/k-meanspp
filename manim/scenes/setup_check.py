"""Check that Manim, fonts and LaTeX work on this machine.

Run from the manim/ folder:

    python -m manim render -ql scenes/setup_check.py TextCheck FormulaCheck SharedComponentsCheck
"""

from manim import DOWN, LEFT, RIGHT, UP, Axes, Create, MathTex, Scene, Square, Text, Transform, VGroup, Write

from common.m1_demo import make_demo_data, run_demo
from common.style import BACKGROUND, FONT, FOREGROUND, LABEL_SIZE, TITLE_SIZE, apply_theme
from common.visuals import source_label, stump_line, subtitle_safe_area, vote_bar, weighted_points

apply_theme()


class TextCheck(Scene):
    """Text and shapes only: needs no LaTeX."""

    def construct(self):
        title = Text("AdaBoost: weak learners, strong vote")
        square = Square().next_to(title, DOWN)
        self.play(Write(title))
        self.play(Create(square))
        self.wait()


class FormulaCheck(Scene):
    """A formula from AdaBoost.M1: needs LaTeX and dvisvgm."""

    def construct(self):
        formula = MathTex(r"\beta_t = \frac{\epsilon_t}{1 - \epsilon_t}")
        vote = MathTex(r"h_{\mathrm{fin}}(x) = \arg\max_{y} \sum_{t:\,h_t(x) = y} \log \frac{1}{\beta_t}")
        vote.next_to(formula, DOWN)
        self.play(Write(formula))
        self.play(Write(vote))
        self.wait()


class SharedComponentsCheck(Scene):
    """Preview the components and show the change in weights after one round."""

    def construct(self):
        self.camera.background_color = BACKGROUND
        points, labels = make_demo_data()
        first_round = run_demo(points, labels, rounds=1)[0]
        title = Text("AdaBoost.M1", font=FONT, font_size=TITLE_SIZE, color=FOREGROUND).to_edge(UP)
        axes = Axes(x_range=(-2, 2, 1), y_range=(-1.5, 1.5, 1), x_length=6, y_length=4.2)
        axes.shift(LEFT * 2.8)
        markers = weighted_points(axes, points, labels, first_round.weights)
        updated = weighted_points(axes, points, labels, first_round.next_weights)
        split = stump_line(axes, first_round.stump)
        bars = VGroup(
            Text("Weighted vote", font=FONT, font_size=LABEL_SIZE, color=FOREGROUND),
            vote_bar("Round 1", first_round.vote_weight),
        ).arrange(DOWN, aligned_edge=LEFT).shift(RIGHT * 3)
        self.add(title, axes, markers, source_label("Freund & Schapire (1996), Fig. 1"), subtitle_safe_area())
        self.play(Create(split), Write(bars))
        self.play(Transform(markers, updated))
        self.wait()
