"""Scene 4 - Theoretical guarantee (about 0:52).

Owner: Vo Duy Loc (24127441).

The weighted error eps_t = 1/2 - gamma_t gives the edge gamma_t. Freund and
Schapire (1996) bound the training error of h_fin by prod sqrt(1 - 4 gamma_t^2).
We show it on the 12-point example of Scene 3 (running bound 0.745, 0.532,
0.343, ensemble mistakes 2, 3, 0 of 12) and on breast-cancer-w. Every number
is computed from common/m1_demo.py and report/results_summary.json, and
asserted against the narration.

Render from the manim/ folder:

    manim render -ql scenes/s04_bound.py S04Bound     # quick draft
    manim render scenes/s04_bound.py S04Bound         # final 1080p60
"""

import json
import sys
from pathlib import Path

import numpy as np
from manim import (
    DOWN, LEFT, RIGHT, UP,
    Axes, Brace, Create, Dot, FadeIn, FadeOut, Line, MathTex, Rectangle,
    RoundedRectangle, Scene, Text, Transform, VGroup, Write,
)

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from s01_problem import (  # noqa: E402
    FONT_SIZE, GOOD, HIGHLIGHT, MUTED, NORMAL, SUBTITLE_SAFE_Y, Timeline, add_voice, cite,
)
from common.m1_demo import ensemble_scores, make_demo_data, run_demo  # noqa: E402

RESULTS = Path(__file__).resolve().parents[2] / "report" / "results_summary.json"


def demo_numbers():
    """epsilons, factors, running bound and ensemble mistakes of the Scene 3 example."""
    points, labels = make_demo_data()
    trace = run_demo(points, labels, rounds=3)
    eps = [r.epsilon for r in trace]
    factors = [2 * np.sqrt(e * (1 - e)) for e in eps]
    bounds = list(np.cumprod(factors))
    mistakes = [int((np.sign(ensemble_scores(points, trace[:k])) != labels).sum()) for k in (1, 2, 3)]
    assert all(e < 0.5 for e in eps)
    assert [round(f, 3) for f in factors] == [0.745, 0.714, 0.644], factors
    assert [round(b, 3) for b in bounds] == [0.745, 0.532, 0.343], bounds
    assert abs(bounds[2] - 0.34) < 0.005
    assert mistakes == [2, 3, 0], mistakes
    assert len(labels) == 12
    assert all(m / 12 <= b for m, b in zip(mistakes, bounds))
    return eps, factors, bounds, mistakes, len(labels)


def breast_cancer_curves():
    curves = json.loads(RESULTS.read_text())["datasets"]["breast-cancer-w"]["curves"]
    bound = {int(k): v for k, v in curves["fd_m1_bound"].items()}
    train = {int(k): v for k, v in curves["fd_m1_train"].items()}
    assert bound.keys() == train.keys()
    rounds = sorted(bound)
    assert rounds[0] >= 0 and rounds[-1] == 100
    assert all(train[r] <= bound[r] for r in rounds), "training error must stay under the bound"
    return rounds, [bound[r] for r in rounds], [train[r] for r in rounds]


class S04Bound(Scene):
    # Seconds per narration beat; replace with the voice clip's timestamps.
    BEATS = {"edge": 9, "bound": 13, "factors": 12, "exponential": 9, "conditions": 9}

    def construct(self):
        add_voice(self, "s04_bound")
        tl = Timeline(self)
        eps, factors, bounds, mistakes, n_points = demo_numbers()
        rounds, bound_curve, train_curve = breast_cancer_curves()

        # Beat 1: weighted error on a number line, edge gamma_t = 1/2 - eps_t
        x0, x1, y_line = -5.0, 5.0, 0.2

        def at(v, y=y_line):
            return np.array([x0 + (x1 - x0) * v, y, 0.0])

        shade = Rectangle(width=at(0.5)[0] - x0, height=0.5, stroke_width=0, fill_color=GOOD, fill_opacity=0.25)
        shade.move_to((at(0) + at(0.5)) / 2)
        axis = Line(at(0), at(1), stroke_color=MUTED, stroke_width=3)
        ticks = VGroup(*[Line(at(v) + DOWN * 0.1, at(v) + UP * 0.1, stroke_color=MUTED, stroke_width=3) for v in (0, 0.5, 1)])
        tick_labels = VGroup(*[
            MathTex(s, font_size=34, color=MUTED).next_to(at(v), DOWN, buff=0.25)
            for v, s in ((0, "0"), (0.5, r"\tfrac12"), (1, "1"))
        ])
        axis_name = Text("weighted error", font_size=24, color=MUTED).next_to(at(1), UP, buff=0.55).align_to(at(1), RIGHT)
        zone = Text("allowed: error below one half", font_size=24, color=GOOD).next_to(shade, UP, buff=0.85).align_to(at(0), LEFT)
        marker = Dot(at(eps[0]), radius=0.12, color=HIGHLIGHT)
        marker_label = MathTex(r"\varepsilon_t", font_size=40, color=HIGHLIGHT).next_to(marker, UP, buff=0.3)
        brace = Brace(Line(at(eps[0]), at(0.5)), direction=DOWN, color=HIGHLIGHT, buff=0.95)
        brace_label = MathTex(r"\gamma_t", font_size=40, color=HIGHLIGHT).next_to(brace, DOWN, buff=0.1)
        formula = MathTex(r"\gamma_t = \tfrac12 - \varepsilon_t", font_size=48).move_to(UP * 2.6)
        number_line = VGroup(shade, axis, ticks, tick_labels, axis_name, zone, marker, marker_label, brace, brace_label)

        tl.play(FadeIn(shade), Create(axis), FadeIn(ticks), FadeIn(tick_labels), FadeIn(axis_name), FadeIn(zone), run_time=1.5)
        tl.play(FadeIn(marker, scale=0.5), Write(marker_label), run_time=1.2)
        tl.play(Create(brace), Write(brace_label), run_time=1.2)
        tl.play(Write(formula), run_time=1.5)
        tl.end_beat(self.BEATS["edge"])

        # Beat 2: number line moves up and shrinks, theorem builds term by term
        tl.play(FadeOut(number_line), formula.animate.scale(0.8).move_to(UP * 2.3), run_time=1.2)
        parts = [
            MathTex(r"\text{training error}(h_{\mathrm{fin}})", font_size=44),
            MathTex(r"\le", font_size=44),
            MathTex(r"\prod_{t=1}^{T}", font_size=52),
            MathTex(r"\sqrt{1-4\gamma_t^{2}}", font_size=52),
        ]
        theorem = VGroup(*parts).arrange(RIGHT, buff=0.25).move_to(UP * 0.3)
        equal = MathTex(r"=\; \prod_{t=1}^{T} 2\sqrt{\varepsilon_t(1-\varepsilon_t)}", font_size=36, color=MUTED)
        equal.next_to(theorem, DOWN, buff=0.5).align_to(parts[1], LEFT)
        source = cite("Freund & Schapire (1996), Theorem 1")
        tl.play(Write(parts[0]), FadeIn(source), run_time=1.5)
        tl.play(Write(parts[1]), run_time=0.8)
        tl.play(Write(parts[2]), run_time=1.0)
        tl.play(Write(parts[3]), run_time=1.5)
        tl.play(Write(equal), run_time=1.5)
        tl.end_beat(self.BEATS["bound"])

        # Beat 3: bound bars shrink round by round, real training mistakes underneath
        tl.play(*[FadeOut(m) for m in (formula, theorem, equal)], run_time=0.7)
        base_y, height = -1.7, 3.3
        xs = [-3.9, -1.3, 1.3, 3.9]
        names = ["start", "round 1", "round 2", "round 3"]
        title = Text("training-error bound after t rounds", font_size=26, color=MUTED).move_to(UP * 2.3 + LEFT * 2.5)
        baseline = Line(LEFT * 5.2 + UP * base_y, RIGHT * 5.2 + UP * base_y, stroke_color=MUTED, stroke_width=2)

        def bar(x, value, colour, width):
            rect = Rectangle(width=width, height=max(value * height, 0.001), stroke_width=0, fill_color=colour, fill_opacity=0.9)
            rect.move_to(np.array([x, base_y + max(value * height, 0.001) / 2, 0]))
            return rect

        x_names = VGroup(*[Text(n, font_size=24, color=MUTED).move_to(np.array([x, base_y - 0.3, 0])) for n, x in zip(names, xs)])
        key_bound = VGroup(Rectangle(width=0.25, height=0.25, stroke_width=0, fill_color=HIGHLIGHT, fill_opacity=0.9),
                           Text("bound", font_size=22)).arrange(RIGHT, buff=0.15)
        key_real = VGroup(Rectangle(width=0.25, height=0.25, stroke_width=0, fill_color=GOOD, fill_opacity=0.9),
                          Text("real training mistakes", font_size=22)).arrange(RIGHT, buff=0.15)
        legend = VGroup(key_bound, key_real).arrange(DOWN, aligned_edge=LEFT, buff=0.15).move_to(UP * 2.3 + RIGHT * 4.5)
        new_source = cite("Our example from Scene 3 (seed 24127231)")
        tl.play(FadeIn(title), Create(baseline), FadeIn(x_names), FadeIn(legend), FadeOut(source), FadeIn(new_source), run_time=1.2)
        source = new_source

        bw, mw, off = 0.9, 0.5, 0.0
        bound_bar = bar(xs[0], 1.0, HIGHLIGHT, bw)
        bound_val = Text("1", font_size=24, color=HIGHLIGHT).next_to(bound_bar, UP, buff=0.1)
        tl.play(FadeIn(bound_bar), FadeIn(bound_val), run_time=0.8)
        prev = 1.0
        for k in range(3):
            x = xs[k + 1]
            bb = bar(x - 0.5, prev, HIGHLIGHT, bw)
            mb = bar(x + 0.5, mistakes[k] / n_points, GOOD, mw)
            fac = MathTex(rf"\times\, {factors[k]:.3f}", font_size=34, color=MUTED).move_to(np.array([x, base_y - 0.75, 0]))
            bv = Text(f"{bounds[k]:.3f}", font_size=24, color=HIGHLIGHT).next_to(bar(x - 0.5, bounds[k], HIGHLIGHT, bw), UP, buff=0.1)
            mv = Text(f"{mistakes[k]}/{n_points}", font_size=22, color=GOOD).next_to(mb, UP, buff=0.1)
            tl.play(FadeIn(bb), Write(fac), run_time=0.6)
            tl.play(Transform(bb, bar(x - 0.5, bounds[k], HIGHLIGHT, bw)), FadeIn(bv), run_time=1.0)
            tl.play(FadeIn(mb), FadeIn(mv), run_time=0.7)
            prev = bounds[k]
            tl.wait(0.4)
        tl.end_beat(self.BEATS["factors"])

        # Beat 4: exponential bound and the breast-cancer chart
        tl.play(*[FadeOut(m) for m in self.mobjects if m is not new_source], run_time=0.7)
        ineq = MathTex(r"\prod_t \sqrt{1-4\gamma_t^{2}} \;\le\; e^{-2\gamma^{2}T}", font_size=44)
        cond = MathTex(r"\text{if every } \gamma_t \ge \gamma", font_size=34, color=MUTED)
        left = VGroup(ineq, cond).arrange(DOWN, buff=0.4)
        if left.width > 5.8:
            left.scale_to_fit_width(5.8)
        left.move_to(LEFT * 3.8 + UP * 0.2)
        axes = Axes(
            x_range=[0, 100, 25], y_range=[0, 60, 10], x_length=5.6, y_length=3.4,
            axis_config={"color": MUTED, "stroke_width": 2},
            tips=False,
        ).move_to(RIGHT * 3.4 + DOWN * 0.1)
        axis_ticks = VGroup(
            *[Text(str(t), font_size=20, color=MUTED).next_to(axes.c2p(t, 0), DOWN, buff=0.15) for t in (0, 25, 50, 75, 100)],
            *[Text(str(v), font_size=20, color=MUTED).next_to(axes.c2p(0, v), LEFT, buff=0.15) for v in (0, 20, 40, 60)],
        )
        x_label = Text("rounds T", font_size=22, color=MUTED).next_to(axes, DOWN, buff=0.55)
        y_label = Text("training error (%)", font_size=22, color=MUTED).rotate(np.pi / 2).next_to(axes, LEFT, buff=0.75)
        bound_line = axes.plot_line_graph(rounds, bound_curve, line_color=HIGHLIGHT, stroke_width=4,
                                          add_vertex_dots=True, vertex_dot_radius=0.04,
                                          vertex_dot_style={"fill_color": HIGHLIGHT, "stroke_width": 0})
        train_line = axes.plot_line_graph(rounds, train_curve, line_color=GOOD, stroke_width=4,
                                          add_vertex_dots=True, vertex_dot_radius=0.04,
                                          vertex_dot_style={"fill_color": GOOD, "stroke_width": 0})
        key_b = VGroup(Line(LEFT * 0.2, RIGHT * 0.2, stroke_color=HIGHLIGHT, stroke_width=4), Text("bound", font_size=20)).arrange(RIGHT, buff=0.12)
        key_t = VGroup(Line(LEFT * 0.2, RIGHT * 0.2, stroke_color=GOOD, stroke_width=4), Text("training error", font_size=20)).arrange(RIGHT, buff=0.12)
        chart_key = VGroup(key_b, key_t).arrange(DOWN, aligned_edge=LEFT, buff=0.1).move_to(axes.c2p(72, 52))
        new_source = cite("Our experiments, breast-cancer-w, mean of 100 runs")
        tl.play(FadeIn(left), FadeOut(source), FadeIn(new_source), run_time=1.5)
        source = new_source
        tl.play(Create(axes), FadeIn(axis_ticks), FadeIn(x_label), FadeIn(y_label), run_time=1.2)
        tl.play(Create(bound_line), FadeIn(chart_key[0]), run_time=1.8)
        tl.play(Create(train_line), FadeIn(chart_key[1]), run_time=1.8)
        tl.end_beat(self.BEATS["exponential"])

        # Beat 5: the two conditions
        tl.play(*[FadeOut(m) for m in self.mobjects], run_time=0.7)

        def card(tex, text, colour):
            box = RoundedRectangle(corner_radius=0.15, width=5.6, height=2.0, stroke_color=colour, stroke_width=3)
            return VGroup(box, VGroup(tex, text).arrange(DOWN, buff=0.2).move_to(box))

        card1 = card(MathTex(r"\varepsilon_t < \tfrac12", font_size=48), Text("needed in every round", font_size=26, color=MUTED), GOOD)
        card2 = card(Text("training error", font_size=36), Text("not test error", font_size=26, color=MUTED), HIGHLIGHT)
        cards = VGroup(card1, card2).arrange(RIGHT, buff=0.5).move_to(UP * 0.2)
        assert cards.width < 13 and cards.get_bottom()[1] > SUBTITLE_SAFE_Y
        tl.play(FadeIn(card1, shift=UP * 0.2), run_time=1.2)
        tl.play(FadeIn(card2, shift=UP * 0.2), run_time=1.2)
        tl.end_beat(self.BEATS["conditions"])
        self.play(*[FadeOut(m) for m in self.mobjects], run_time=0.8)
