"""Check that Manim, fonts and LaTeX work on this machine.

Run from the manim/ folder:

    manim render -ql scenes/setup_check.py TextCheck
    manim render -ql scenes/setup_check.py FormulaCheck
"""

from manim import DOWN, Create, MathTex, Scene, Square, Text, Write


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
