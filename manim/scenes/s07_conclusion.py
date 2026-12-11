"""Scene 7 - Limitations and conclusion (about 0:51).

Owner: Vo Duy Loc (24127441).

AdaBoost trusts the labels. On the fraud data from Scene 1, 27 of 600 labels
(4.5%) are flipped; AdaBoost.M1 keeps raising their weight until they hold
37% of it after 50 rounds. On the noisy cleve data the test error is lowest
near 20 rounds and then creeps up. BrownBoost (Freund, 2001) gives up on
examples that stay wrong for too long. The scene ends with the key message.

Everything shown is computed here (fraud data, weights) or read from
report/results_summary.json (cleve curve), not typed in by hand.

Render from the manim/ folder:

    manim render -ql scenes/s07_conclusion.py S07Conclusion     # quick draft
    manim render scenes/s07_conclusion.py S07Conclusion         # final 1080p60
"""

import json
import sys
from pathlib import Path

import numpy as np
from manim import (
    DOWN, LEFT, RIGHT, UP, WHITE,
    Axes, Circle, Create, Dot, FadeIn, FadeOut, LaggedStart, MarkupText, Scene,
    Text, Transform, VGroup, Write, config,
)

sys.path.insert(0, str(Path(__file__).resolve().parent))
from s01_problem import (  # noqa: E402  (shared helpers live in Scene 1's file)
    FONT_SIZE, FRAUD, GOOD, HIGHLIGHT, MUTED, NORMAL, SEED, N_TRAIN, SUBTITLE_SAFE_Y, Timeline,
    add_voice, cite, fit_stump, fraud_axes, fraud_dots, legend, make_data, stump_predict,
)

RESULTS = Path(__file__).resolve().parents[2] / "report" / "results_summary.json"
CHECKPOINTS = (0, 1, 5, 10, 20, 50)  # rounds shown (0 = uniform start)
BASE_RADIUS, MAX_RADIUS = 0.034, 0.2


def boost_weights(X, y, rounds=50):
    """AdaBoost.M1 with one-threshold rules; returns {round: weights after that round}."""
    w = np.full(len(y), 1 / len(y))
    saved = {0: w.copy()}
    for t in range(1, rounds + 1):
        stump = fit_stump(X, y, w)
        wrong = stump_predict(stump, X) != y
        eps = w[wrong].sum()
        beta = eps / (1 - eps)
        w = np.where(wrong, w, w * beta)
        w /= w.sum()
        saved[t] = w.copy()
    return saved


def sized_dots(axes, X, y, w):
    """Dots whose area follows the weight w_i (relative to uniform), capped."""
    dots = fraud_dots(axes, X, y)
    for d, wi in zip(dots, w):
        r = min(BASE_RADIUS * np.sqrt(wi * len(w)), MAX_RADIUS)
        d.scale(r / BASE_RADIUS)
    return dots


def rings(axes, X, bad, w):
    out = VGroup()
    for (h, a), b, wi in zip(X, bad, w):
        if b:
            r = min(BASE_RADIUS * np.sqrt(wi * len(w)), MAX_RADIUS) + 0.045
            out.add(Circle(radius=r, stroke_color=HIGHLIGHT, stroke_width=2.5).move_to(axes.c2p(h, a)))
    return out


class S07Conclusion(Scene):
    # Seconds per narration beat; replace with the voice clip's timestamps.
    BEATS = {"weakness": 4, "noise": 9, "grow": 14, "cleve": 11, "brownboost": 6, "summary": 8}

    def construct(self):
        add_voice(self, "s07_conclusion")
        tl = Timeline(self)

        # ---------------------------------------------------------- data
        rng = np.random.default_rng(SEED)
        X, y = make_data(N_TRAIN, rng)
        clean = np.where(((X[:, 0] < 5) & (X[:, 1] > 10)) | (X[:, 1] > 40), 1, -1)
        bad = y != clean
        assert bad.sum() == 27 and round(100 * bad.mean(), 1) == 4.5
        weights = boost_weights(X, y)
        share = {t: weights[t][bad].sum() for t in CHECKPOINTS}
        assert round(100 * share[0], 1) == 4.5 and round(100 * share[50]) == 37

        data = json.loads(RESULTS.read_text())["datasets"]["cleve"]
        curve = {int(k): v for k, v in data["curves"]["fd_m1_test"].items()}
        trials = data["trials"]
        t_min = min(curve, key=curve.get)
        assert t_min == 20 and curve[t_min] == 17.56 and curve[100] == 18.91
        assert round(curve[t_min], 1) == 17.6 and round(curve[100], 1) == 18.9

        # Beat 1: "AdaBoost also has a weakness: it trusts the labels."
        title = Text("Limitation: label noise", font_size=48)
        tl.play(Write(title), run_time=1.5)
        tl.end_beat(self.BEATS["weakness"])

        # Beat 2: 27 flipped labels
        axes, labels = fraud_axes()
        key = legend().next_to(axes, RIGHT, buff=0.5).align_to(axes, UP)
        dots = sized_dots(axes, X, y, weights[0])
        ring_group = rings(axes, X, bad, weights[0])
        counter = VGroup(
            MarkupText(f'<span foreground="{HIGHLIGHT}">{bad.sum()} of {len(y)}</span>', font_size=30),
            MarkupText(f"labels flipped ({100 * bad.mean():.1f}%)", font_size=22),
        ).arrange(DOWN, buff=0.1, aligned_edge=LEFT)
        counter.next_to(key, DOWN, buff=0.5, aligned_edge=LEFT)
        source = cite("Our simulation (seed 7)")
        tl.play(title.animate.scale(0.7).to_edge(UP, buff=0.3), run_time=0.8)
        tl.play(Create(axes), FadeIn(labels), FadeIn(key), FadeIn(source), run_time=1.0)
        tl.play(FadeIn(dots), run_time=1.0)
        tl.play(LaggedStart(*[Create(r) for r in ring_group], lag_ratio=0.05), run_time=2.0)
        tl.play(Write(counter), run_time=1.0)
        tl.end_beat(self.BEATS["noise"])

        # Beat 3: weights grow on the mislabeled points
        round_text = MarkupText("round 0", font_size=FONT_SIZE).next_to(counter, DOWN, buff=0.5, aligned_edge=LEFT)
        meter_label = Text("weight on\nmislabeled:", font_size=22, color=MUTED, line_spacing=0.6).next_to(round_text, DOWN, buff=0.3, aligned_edge=LEFT)
        meter = Text(f"{100 * share[0]:.1f}%", font_size=44, color=HIGHLIGHT).next_to(meter_label, DOWN, buff=0.15, aligned_edge=LEFT)
        tl.play(FadeIn(round_text), FadeIn(meter_label), FadeIn(meter), run_time=0.8)
        steps = CHECKPOINTS[1:]
        step_time = (self.BEATS["grow"] - 0.8) / len(steps) - 0.3
        for t in steps:
            new_dots = sized_dots(axes, X, y, weights[t])
            new_rings = rings(axes, X, bad, weights[t])
            value = share[t]
            new_meter = Text(f"{100 * value:.1f}%" if t < 50 else f"{100 * value:.0f}%", font_size=44, color=HIGHLIGHT)
            new_meter.move_to(meter, aligned_edge=LEFT)
            new_round = MarkupText(f"round {t}", font_size=FONT_SIZE).move_to(round_text, aligned_edge=LEFT)
            tl.play(Transform(dots, new_dots), Transform(ring_group, new_rings),
                    Transform(round_text, new_round), Transform(meter, new_meter), run_time=step_time)
            tl.wait(0.3)
        tl.end_beat(self.BEATS["grow"])

        # Beat 4: cleve test error curve
        tl.play(*[FadeOut(m) for m in self.mobjects], run_time=0.8)
        rounds = sorted(curve)
        chart = Axes(
            x_range=[0, 100, 20], y_range=[15, 30, 5], x_length=8.6, y_length=3.9,
            axis_config={"color": MUTED, "include_tip": False, "stroke_width": 2},
        ).shift(UP * 0.1)
        ticks = VGroup()
        for t in (0, 20, 40, 60, 80, 100):
            ticks.add(Text(str(t), font_size=20, color=MUTED).next_to(chart.c2p(t, 15), DOWN, buff=0.15))
        for v in (15, 20, 25, 30):
            ticks.add(Text(f"{v}%", font_size=20, color=MUTED).next_to(chart.c2p(0, v), LEFT, buff=0.15))
        x_label = Text("rounds T", font_size=22, color=MUTED).next_to(chart, DOWN, buff=0.5)
        y_label = Text("test error (%)", font_size=22, color=MUTED).rotate(np.pi / 2).next_to(chart, LEFT, buff=0.7)
        line = chart.plot_line_graph(rounds, [curve[t] for t in rounds], add_vertex_dots=False,
                                     line_color=NORMAL, stroke_width=4)["line_graph"]
        cite_cleve = cite(f"Our experiments, cleve, mean of {trials} runs")
        tl.play(Create(chart), FadeIn(ticks), FadeIn(x_label), FadeIn(y_label), FadeIn(cite_cleve), run_time=1.2)
        tl.play(Create(line), run_time=2.5)
        low = Dot(chart.c2p(t_min, curve[t_min]), radius=0.09, color=GOOD)
        low_label = Text(f"{curve[t_min]:.1f}% at T = {t_min}", font_size=24, color=GOOD).next_to(low, UP, buff=0.5).shift(RIGHT * 0.4)
        end = Dot(chart.c2p(100, curve[100]), radius=0.09, color=FRAUD)
        end_label = Text(f"{curve[100]:.1f}% at T = 100", font_size=24, color=FRAUD).next_to(end, UP, buff=0.35).shift(LEFT * 0.6)
        tl.play(FadeIn(low, scale=0.5), Write(low_label), run_time=1.2)
        tl.play(FadeIn(end, scale=0.5), Write(end_label), run_time=1.2)
        tl.end_beat(self.BEATS["cleve"])

        # Beat 5: BrownBoost schematic
        tl.play(*[FadeOut(m) for m in self.mobjects], run_time=0.8)
        sch = Axes(
            x_range=[-3, 2, 1], y_range=[0, 3, 1], x_length=7.0, y_length=3.4,
            axis_config={"color": MUTED, "include_tip": False, "stroke_width": 2},
        ).shift(UP * 0.4)
        x_label = Text("margin (negative = wrong)", font_size=22, color=MUTED).next_to(sch, DOWN, buff=0.35)
        y_label = Text("example weight", font_size=22, color=MUTED).rotate(np.pi / 2).next_to(sch, LEFT, buff=0.3)
        zero = Text("0", font_size=20, color=MUTED).next_to(sch.c2p(0, 0), DOWN, buff=0.12)
        ada = sch.plot(lambda m: min(np.exp(-m), 3.0), x_range=[-3, 2, 0.02], color=FRAUD, stroke_width=4)
        brown = sch.plot(lambda m: 1.6 * np.exp(-((m - 0.3) ** 2) / 1.0), x_range=[-3, 2, 0.02], color=GOOD, stroke_width=4)
        ada_label = Text("AdaBoost", font_size=26, color=FRAUD).move_to(sch.c2p(-2.1, 2.7))
        brown_label = Text("BrownBoost", font_size=26, color=GOOD).move_to(sch.c2p(1.0, 2.2))
        schematic = Text("schematic", font_size=24, color=MUTED, slant="ITALIC").next_to(sch, UP, buff=0.15).align_to(sch, RIGHT)
        note = Text("BrownBoost gives up on examples that stay wrong", font_size=26, color=GOOD).next_to(x_label, DOWN, buff=0.35)
        tl.play(Create(sch), FadeIn(x_label), FadeIn(y_label), FadeIn(zero), FadeIn(schematic),
                FadeIn(cite("Freund (2001)")), run_time=1.0)
        tl.play(Create(ada), FadeIn(ada_label), run_time=1.2)
        tl.play(Create(brown), FadeIn(brown_label), run_time=1.2)
        tl.play(FadeIn(note), run_time=0.6)
        tl.end_beat(self.BEATS["brownboost"])

        # Beat 6: key message (same look as the end of Scene 1)
        tl.play(*[FadeOut(m) for m in self.mobjects], run_time=0.8)
        message = VGroup(
            MarkupText(f'Many <span foreground="{HIGHLIGHT}">weak</span> classifiers,', font_size=40),
            MarkupText(f'each focusing on the <span foreground="{FRAUD}">mistakes</span> of the ones before,', font_size=40),
            MarkupText(f'<span foreground="{GOOD}">vote with weights</span> to form one strong classifier.', font_size=40),
        ).arrange(DOWN, buff=0.35).shift(UP * 0.4)
        message.scale_to_fit_width(min(message.width, config.frame_width - 2 * 0.6))
        tl.play(LaggedStart(*[FadeIn(m, shift=UP * 0.2) for m in message], lag_ratio=0.6), run_time=4.5)
        tl.end_beat(self.BEATS["summary"] - 0.8)
        self.play(FadeOut(message), run_time=0.8)
