"""Scene 1 - Problem and motivation (about 1:04).

Owner: Tran Nhut Dang Khoa (24127427).

A bank flags fraudulent transfers with simple rules of thumb. The best single
rule still misses every night-time fraud, which leads to the weak-to-strong
learning question and to AdaBoost (Freund & Schapire, 1996).

The fraud data and every number shown are computed here with the same seed as
Figure 1 of the report (fig_adaboost_example.py), not typed in by hand.

Render from the manim/ folder:

    manim render -ql scenes/s01_problem.py S01Problem     # quick draft
    manim render scenes/s01_problem.py S01Problem         # final 1080p60

This file also holds the helpers that Scenes 2 and 8 import (colours, timing,
citation label, fraud data).
"""

import sys
from pathlib import Path

import numpy as np
from manim import (
    DOWN, LEFT, RIGHT, UP, UR, WHITE,
    AnimationGroup, Arrow, Axes, Create, DashedVMobject, Dot, FadeIn, FadeOut,
    Indicate, LaggedStart, Line, MarkupText, Polygon, Scene, Text, VGroup, Write,
)

# ---------------------------------------------------------------- style
# Background, font, text colour, MUTED and HIGHLIGHT come from common/style.py,
# so every scene that imports this file looks the same as Scene 3.
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from common.style import HIGHLIGHT, MUTED, apply_theme  # noqa: E402

apply_theme()

# Same colour meaning as Figure 1 of the report: orange = fraud, blue = normal.
FRAUD = "#eb6834"
NORMAL = "#2a78d6"
GOOD = "#6fcf97"
FONT_SIZE = 30
CITE_SIZE = 20
SUBTITLE_SAFE_Y = -2.9  # keep content above this line; subtitles go below

ASSETS = Path(__file__).resolve().parents[1] / "assets"


def cite(text):
    """Small source label in the top-right corner, shown while a source is used."""
    return Text(text, font_size=CITE_SIZE, color=MUTED).to_corner(UR, buff=0.35)


def add_voice(scene, name):
    """Play assets/voice/<name>.mp3 under the scene if the clip exists (for previews)."""
    clip = ASSETS / "voice" / f"{name}.mp3"
    if clip.exists():
        scene.add_sound(str(clip))


class Timeline:
    """Keeps each narration beat at a fixed length.

    BEATS in each scene lists how many seconds every sentence group lasts.
    Once the AI voice clip exists, set those numbers to the clip's timestamps
    and the animation stays in sync without touching the animation code.
    """

    def __init__(self, scene):
        self.scene = scene
        self.used = 0.0

    def play(self, *animations, run_time=1.0, **kwargs):
        self.scene.play(*animations, run_time=run_time, **kwargs)
        self.used += run_time

    def wait(self, seconds):
        self.scene.wait(seconds)
        self.used += seconds

    def end_beat(self, length):
        rest = length - self.used
        if rest > 0.01:
            self.scene.wait(rest)
        self.used = 0.0


# ---------------------------------------------------------------- fraud data
# Mirrors fig_adaboost_example.py from the report: same rules, noise and seeds.
SEED, N_TRAIN, N_TEST, NOISE, N_BAGGED = 7, 600, 3000, 0.05, 50


def make_data(n, rng):
    hour = rng.uniform(0, 24, n)
    amount = rng.uniform(0, 50, n)
    y = np.where(((hour < 5) & (amount > 10)) | (amount > 40), 1, -1)
    flip = rng.random(n) < NOISE
    y[flip] *= -1
    return np.c_[hour, amount], y


def fit_stump(X, y, w):
    """Best one-threshold rule under weights w: (feature, threshold, sign, error)."""
    best = (0, 0.0, 1, np.inf)
    for f in range(X.shape[1]):
        order = np.argsort(X[:, f])
        xs, ys, ws = X[order, f], y[order], w[order]
        left_pos = np.cumsum(ws * (ys == 1))
        right_neg = (ws * (ys == -1)).sum() - np.cumsum(ws * (ys == -1))
        err_plus = left_pos + right_neg
        err_minus = ws.sum() - err_plus
        for errs, sign in ((err_plus, 1), (err_minus, -1)):
            i = int(np.argmin(errs))
            if errs[i] < best[3]:
                thr = (xs[i] + xs[min(i + 1, len(xs) - 1)]) / 2
                best = (f, thr, sign, errs[i])
    return best


def stump_predict(stump, X):
    f, thr, sign, _ = stump
    return np.where(X[:, f] > thr, sign, -sign)


def fraud_data():
    """Training/test data, the best single rule and its test error."""
    rng = np.random.default_rng(SEED)
    Xtr, ytr = make_data(N_TRAIN, rng)
    Xte, yte = make_data(N_TEST, rng)
    stump = fit_stump(Xtr, ytr, np.full(N_TRAIN, 1 / N_TRAIN))
    test_error = float((stump_predict(stump, Xte) != yte).mean())
    return Xtr, ytr, Xte, yte, stump, test_error


def bagged_stumps(Xtr, ytr, Xte, yte, n_rules=N_BAGGED):
    """Bagging of one-threshold rules; returns the rules and the test error."""
    rng = np.random.default_rng(SEED + 1)
    n = len(ytr)
    rules = []
    for _ in range(n_rules):
        idx = rng.integers(0, n, n)
        rules.append(fit_stump(Xtr[idx], ytr[idx], np.full(n, 1 / n)))
    votes = sum(stump_predict(r, Xte) for r in rules)
    test_error = float((np.sign(votes + 1e-9) != yte).mean())
    return rules, test_error


def pct(x):
    return f"{100 * x:.1f}%"


def fraud_axes():
    """Axes for hour of day (x) and amount in million VND (y), labelled without LaTeX."""
    axes = Axes(
        x_range=[0, 24, 6], y_range=[0, 50, 10], x_length=8.4, y_length=4.6,
        axis_config={"color": MUTED, "include_tip": False, "stroke_width": 2},
    ).shift(LEFT * 1.3 + UP * 0.35)
    ticks = VGroup()
    for h in (0, 6, 12, 18, 24):
        ticks.add(Text(f"{h}h", font_size=20, color=MUTED).next_to(axes.c2p(h, 0), DOWN, buff=0.15))
    for a in (10, 20, 30, 40, 50):
        ticks.add(Text(str(a), font_size=20, color=MUTED).next_to(axes.c2p(0, a), LEFT, buff=0.15))
    x_label = Text("hour of day", font_size=22, color=MUTED).next_to(axes.x_axis, DOWN, buff=0.5)
    y_label = Text("amount (million VND)", font_size=22, color=MUTED).rotate(np.pi / 2)
    y_label.next_to(axes.y_axis, LEFT, buff=0.6)
    return axes, VGroup(ticks, x_label, y_label)


def fraud_dots(axes, X, y):
    return VGroup(*[
        Dot(axes.c2p(h, a), radius=0.034, color=FRAUD if label == 1 else NORMAL, fill_opacity=0.85)
        for (h, a), label in zip(X, y)
    ])


def rule_line(axes, threshold, **kwargs):
    style = {"color": WHITE, "stroke_width": 4}
    style.update(kwargs)
    return Line(axes.c2p(0, threshold), axes.c2p(24, threshold), **style)


def legend():
    items = VGroup()
    for colour, name in ((FRAUD, "fraud"), (NORMAL, "normal")):
        items.add(VGroup(Dot(radius=0.07, color=colour), Text(name, font_size=22, color=MUTED)).arrange(RIGHT, buff=0.15))
    return items.arrange(DOWN, aligned_edge=LEFT, buff=0.15)


# ---------------------------------------------------------------- scene
class S01Problem(Scene):
    # Seconds per narration beat; replace with the voice clip's timestamps.
    BEATS = {"bank": 12, "rules": 8, "error": 12, "question": 13, "paper": 7, "message": 12}

    def construct(self):
        add_voice(self, "s01_problem")
        tl = Timeline(self)
        Xtr, ytr, Xte, yte, stump, test_error = fraud_data()
        feature, threshold, sign, _ = stump
        assert feature == 1 and sign == 1, "best rule is expected to be 'amount > threshold'"

        # Beat 1: "Imagine you work at a bank ..."
        title = Text("AdaBoost", font_size=72)
        tl.play(Write(title), run_time=1.5)
        tl.wait(0.8)
        tl.play(FadeOut(title), run_time=0.7)
        axes, labels = fraud_axes()
        dots = fraud_dots(axes, Xtr, ytr)
        key = legend().next_to(axes, RIGHT, buff=0.5).align_to(axes, UP)
        tl.play(Create(axes), FadeIn(labels), FadeIn(key), run_time=1.5)
        tl.play(LaggedStart(*[FadeIn(d, scale=0.5) for d in dots], lag_ratio=0.004), run_time=4)
        tl.end_beat(self.BEATS["bank"])

        # Beat 2: "simple rules of thumb ... a little better than guessing"
        line = rule_line(axes, threshold)
        region = Polygon(axes.c2p(0, threshold), axes.c2p(24, threshold), axes.c2p(24, 50), axes.c2p(0, 50),
                         stroke_width=0, fill_color=FRAUD, fill_opacity=0.14)
        rule_text = Text(f"rule:\namount > {threshold:.0f}M", font_size=FONT_SIZE).next_to(key, DOWN, buff=0.6, aligned_edge=LEFT)
        tl.play(Create(line), run_time=1.5)
        tl.play(FadeIn(region), Write(rule_text), run_time=1.2)
        tl.end_beat(self.BEATS["rules"])

        # Beat 3: "... sixteen point five percent wrong, because it misses every fraud at night"
        wrong = VGroup(*[d for d, pred, truth in zip(dots, stump_predict(stump, Xtr), ytr) if pred != truth])
        tl.play(AnimationGroup(*[Indicate(d, scale_factor=2.4, color=HIGHLIGHT) for d in wrong]), run_time=1.6)
        night = DashedVMobject(Polygon(axes.c2p(0, 10), axes.c2p(5, 10), axes.c2p(5, threshold), axes.c2p(0, threshold),
                                       color=HIGHLIGHT, stroke_width=3), num_dashes=40)
        night_label = Text("night-time fraud", font_size=22, color=HIGHLIGHT).next_to(night, RIGHT, buff=0.15).shift(DOWN * 0.3)
        error_text = Text(f"test error\n{pct(test_error)}", font_size=FONT_SIZE, color=HIGHLIGHT).next_to(rule_text, DOWN, buff=0.3, aligned_edge=LEFT)
        tl.play(Create(night), FadeIn(night_label), run_time=1.2)
        tl.play(Write(error_text), run_time=1.0)
        source = cite("Our simulation (seed 7)")
        tl.play(FadeIn(source), run_time=0.5)
        tl.end_beat(self.BEATS["error"])

        # Beat 4: "a question from learning theory ..."
        plot = VGroup(axes, labels, dots, key, line, region, rule_text, night, night_label, error_text)
        tl.play(FadeOut(plot), FadeOut(source), run_time=1.0)
        weak = VGroup(Text("weak learner", font_size=36), Text("error < 1/2", font_size=30, color=MUTED)).arrange(DOWN, buff=0.2)
        strong = VGroup(Text("strong learner", font_size=36), Text("error ≈ 0", font_size=30, color=GOOD)).arrange(DOWN, buff=0.2)
        weak.shift(LEFT * 3.5 + UP * 0.4)
        strong.shift(RIGHT * 3.5 + UP * 0.4)
        arrow = Arrow(weak.get_right(), strong.get_left(), buff=0.4, color=WHITE)
        question = Text("?", font_size=72, color=HIGHLIGHT).next_to(arrow, UP, buff=0.1)
        tl.play(FadeIn(weak, shift=RIGHT * 0.3), run_time=1.0)
        tl.play(Create(arrow), FadeIn(strong, shift=LEFT * 0.3), run_time=1.2)
        tl.play(Write(question), FadeIn(cite("Kearns & Valiant (1994); Schapire (1990)")), run_time=1.0)
        tl.end_beat(self.BEATS["question"])

        # Beat 5: "... what Freund and Schapire tested in 1996"
        tl.play(*[FadeOut(m) for m in self.mobjects], run_time=0.8)
        card = VGroup(
            Text("Experiments with a New Boosting Algorithm", font_size=40),
            Text("Yoav Freund, Robert E. Schapire", font_size=28, color=MUTED),
            Text("ICML 1996", font_size=28, color=MUTED),
        ).arrange(DOWN, buff=0.3).shift(UP * 0.5)
        tl.play(Write(card[0]), run_time=1.6)
        tl.play(FadeIn(card[1:]), FadeIn(cite("Freund & Schapire (1996)")), run_time=0.8)
        tl.end_beat(self.BEATS["paper"])

        # Beat 6: key message
        tl.play(*[FadeOut(m) for m in self.mobjects], run_time=0.8)
        message = VGroup(
            MarkupText(f'Many <span foreground="{HIGHLIGHT}">weak</span> rules,', font_size=40),
            MarkupText(f'each focusing on the <span foreground="{FRAUD}">mistakes</span> of the ones before,', font_size=40),
            MarkupText(f'<span foreground="{GOOD}">vote with weights</span> to form one strong classifier.', font_size=40),
        ).arrange(DOWN, buff=0.35).shift(UP * 0.4)
        tl.play(LaggedStart(*[FadeIn(m, shift=UP * 0.2) for m in message], lag_ratio=0.6), run_time=4.5)
        tl.end_beat(self.BEATS["message"])
        self.play(FadeOut(message), run_time=0.8)
