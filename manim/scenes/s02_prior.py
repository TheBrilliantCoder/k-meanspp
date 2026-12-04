"""Scene 2 - Earlier approaches: Boost-by-Majority and Bagging (about 1:06).

Owner: Tran Nhut Dang Khoa (24127427).

Boost-by-Majority (Freund, 1995) needs the weak learner's edge gamma in advance
and gives every rule the same vote. Bagging (Breiman, 1996) votes over
bootstrap resamples, which does not help a rule that is too simple: on the
fraud data from Scene 1, fifty bagged rules keep the same test error.

Render from the manim/ folder:

    manim render -ql scenes/s02_prior.py S02PriorApproaches
    manim render scenes/s02_prior.py S02PriorApproaches
"""

import sys
from pathlib import Path

import numpy as np
from manim import (
    DOWN, LEFT, RIGHT, UP, WHITE,
    Arrow, Circle, Create, Dot, FadeIn, FadeOut, Indicate, LaggedStart, Line,
    MarkupText, RoundedRectangle, Scene, SurroundingRectangle, Text, VGroup, Write,
)

sys.path.insert(0, str(Path(__file__).resolve().parent))
from s01_problem import (  # noqa: E402  (shared helpers live in Scene 1's file)
    FONT_SIZE, FRAUD, GOOD, HIGHLIGHT, MUTED, NORMAL, Timeline, add_voice, bagged_stumps,
    cite, fraud_axes, fraud_data, fraud_dots, pct, rule_line,
)


def rule_box(index, colour=WHITE):
    """A weak rule h_i drawn as a small card with a one-threshold split inside."""
    card = RoundedRectangle(corner_radius=0.08, width=0.9, height=0.9, stroke_color=colour, stroke_width=2.5)
    split = Line(card.get_left() + RIGHT * 0.08, card.get_right() + LEFT * 0.08, stroke_color=MUTED, stroke_width=2)
    name = MarkupText(f"h<sub>{index}</sub>", font_size=26).move_to(card).shift(UP * 0.18)
    return VGroup(card, split, name)


def vote_token(radius=0.16, colour=HIGHLIGHT):
    return Circle(radius=radius, stroke_width=0, fill_color=colour, fill_opacity=0.9)


class S02PriorApproaches(Scene):
    # Seconds per narration beat; replace with the voice clip's timestamps.
    BEATS = {"intro": 4, "bbm": 12, "gamma": 14, "bagging": 12, "fraud": 12, "table": 12}

    def construct(self):
        add_voice(self, "s02_prior")
        tl = Timeline(self)

        # Beat 1: "AdaBoost builds on two earlier ideas."
        divider = Line(UP * 3.1, DOWN * 2.7, stroke_color=MUTED, stroke_width=1.5)
        left_title = VGroup(Text("Boost-by-Majority", font_size=38), Text("Freund, 1995", font_size=24, color=MUTED)).arrange(DOWN, buff=0.12)
        right_title = VGroup(Text("Bagging", font_size=38), Text("Breiman, 1996", font_size=24, color=MUTED)).arrange(DOWN, buff=0.12)
        left_title.move_to(LEFT * 3.5 + UP * 2.6)
        right_title.move_to(RIGHT * 3.5 + UP * 2.6)
        tl.play(Create(divider), FadeIn(left_title), FadeIn(right_title), run_time=1.5)
        tl.end_beat(self.BEATS["intro"])

        # Beat 2: Boost-by-Majority - reweighted runs, simple majority vote
        rules = VGroup(*[rule_box(i) for i in (1, 2, 3, 4)], Text("…", font_size=36), rule_box("T"))
        rules.arrange(RIGHT, buff=0.22).scale(0.8).move_to(LEFT * 3.5 + UP * 1.0)
        tokens = VGroup(*[vote_token().next_to(r, DOWN, buff=0.3) for r in rules if not isinstance(r, Text)])
        one_vote = Text("one rule, one vote", font_size=26, color=MUTED).next_to(tokens, DOWN, buff=0.35).set_x(-3.5)
        source = cite("Freund (1995)")
        tl.play(LaggedStart(*[FadeIn(r, shift=UP * 0.2) for r in rules], lag_ratio=0.15), FadeIn(source), run_time=2.0)
        tl.play(LaggedStart(*[FadeIn(t, scale=0.5) for t in tokens], lag_ratio=0.15), run_time=1.5)
        tl.play(Write(one_vote), run_time=1.0)
        tl.end_beat(self.BEATS["bbm"])

        # Beat 3: "only if we know in advance ... gamma ... no extra benefit"
        gamma = VGroup(
            Text("edge over chance", font_size=24, color=MUTED),
            MarkupText(f'γ = <span foreground="{HIGHLIGHT}">?</span>', font_size=40),
        ).arrange(DOWN, buff=0.15)
        gamma_box = SurroundingRectangle(gamma, buff=0.2, corner_radius=0.1, stroke_color=MUTED)
        gamma_group = VGroup(gamma_box, gamma).next_to(one_vote, DOWN, buff=0.35).set_x(-3.5)
        new_source = cite("Freund & Schapire (1997)")
        tl.play(FadeIn(gamma_group), FadeOut(source), FadeIn(new_source), run_time=1.2)
        source = new_source
        star = rules[2]
        better = Text("better than γ", font_size=22, color=GOOD).next_to(star, UP, buff=0.15)
        tl.play(star[0].animate.set_stroke(GOOD, width=4), FadeIn(better), run_time=1.0)
        tl.play(Indicate(tokens[2], color=HIGHLIGHT, scale_factor=1.0), run_time=1.2)
        same = Text("same vote", font_size=22, color=MUTED).next_to(tokens[2], RIGHT, buff=0.12)
        tl.play(FadeIn(same), run_time=0.6)
        tl.end_beat(self.BEATS["gamma"])

        # Beat 4: Bagging - resample, train, vote
        rng = np.random.default_rng(3)
        palette = [FRAUD, NORMAL, NORMAL, FRAUD, NORMAL, FRAUD, NORMAL, NORMAL]
        data = VGroup(*[Dot(radius=0.09, color=c) for c in palette]).arrange(RIGHT, buff=0.12).move_to(RIGHT * 3.5 + UP * 1.45)
        data_label = Text("data", font_size=22, color=MUTED).next_to(data, LEFT, buff=0.25)
        samples = VGroup()
        for _ in range(3):
            idx = rng.integers(0, len(palette), len(palette))
            samples.add(VGroup(*[Dot(radius=0.07, color=palette[i]) for i in idx]).arrange(RIGHT, buff=0.08))
        samples.arrange(DOWN, buff=0.32).next_to(data, DOWN, buff=0.55).shift(LEFT * 0.9)
        bag_rules = VGroup(*[rule_box(i).scale(0.55).next_to(s, RIGHT, buff=0.7) for i, s in enumerate(samples, start=1)])
        arrows = VGroup(*[Arrow(s.get_right(), r.get_left(), buff=0.1, stroke_width=2.5, max_tip_length_to_length_ratio=0.2) for s, r in zip(samples, bag_rules)])
        bag_tokens = VGroup(*[vote_token(0.12).next_to(r, RIGHT, buff=0.2) for r in bag_rules])
        resample_label = Text("random resamples", font_size=22, color=MUTED).next_to(samples, DOWN, buff=0.25)
        new_source = cite("Breiman (1996)")
        tl.play(FadeIn(data), FadeIn(data_label), FadeOut(source), FadeIn(new_source), run_time=1.0)
        source = new_source
        tl.play(LaggedStart(*[FadeIn(s, shift=DOWN * 0.2) for s in samples], lag_ratio=0.3), FadeIn(resample_label), run_time=1.8)
        tl.play(LaggedStart(*[Create(a) for a in arrows], lag_ratio=0.2), LaggedStart(*[FadeIn(r) for r in bag_rules], lag_ratio=0.2), run_time=1.5)
        tl.play(LaggedStart(*[FadeIn(t, scale=0.5) for t in bag_tokens], lag_ratio=0.2), run_time=1.0)
        tl.end_beat(self.BEATS["bagging"])

        # Beat 5: "fifty bagged rules still make sixteen point five percent errors"
        Xtr, ytr, Xte, yte, _, _ = fraud_data()
        rules_50, bag_error = bagged_stumps(Xtr, ytr, Xte, yte)
        assert all(r[0] == 1 for r in rules_50), "bagged rules are expected to split on amount"
        tl.play(*[FadeOut(m) for m in self.mobjects], run_time=0.8)
        axes, labels = fraud_axes()
        dots = fraud_dots(axes, Xtr, ytr)
        lines = VGroup(*[rule_line(axes, r[1], stroke_width=1.5, stroke_opacity=0.35) for r in rules_50])
        caption = VGroup(
            Text(f"Bagging, {len(rules_50)} rules", font_size=FONT_SIZE),
            Text(f"test error {pct(bag_error)}", font_size=FONT_SIZE, color=HIGHLIGHT),
            Text("every resample picks\nthe same rule", font_size=24, color=MUTED),
        ).arrange(DOWN, aligned_edge=LEFT, buff=0.25).next_to(axes, RIGHT, buff=0.5).align_to(axes, UP)
        new_source = cite("Our simulation (seed 7)")
        tl.play(Create(axes), FadeIn(labels), FadeIn(dots), FadeIn(new_source), run_time=1.5)
        source = new_source
        tl.play(LaggedStart(*[Create(l) for l in lines], lag_ratio=0.05), run_time=2.5)
        tl.play(LaggedStart(*[FadeIn(c) for c in caption], lag_ratio=0.4), run_time=1.5)
        tl.end_beat(self.BEATS["fraud"])

        # Beat 6: "AdaBoost keeps the reweighting, needs no gamma, and weighs each vote ..."
        tl.play(*[FadeOut(m) for m in self.mobjects], run_time=0.8)
        header = ["", "needs γ\nin advance?", "weighted\nvote?", "helps simple\nrules?"]
        rows = [
            ["Boost-by-Majority", "yes", "no", "in theory"],
            ["Bagging", "no", "no", "little"],
            ["AdaBoost", "no", "yes", "yes"],
        ]
        cells = VGroup(*[Text(h, font_size=24, color=MUTED) for h in header])
        for row in rows:
            for j, value in enumerate(row):
                colour = WHITE if j == 0 else (GOOD if (row[0] == "AdaBoost") else MUTED)
                cells.add(Text(value, font_size=28 if j == 0 else 26, color=colour))
        cells.arrange_in_grid(rows=4, cols=4, buff=(0.7, 0.45), col_alignments="lccc")
        cells.move_to(UP * 0.3)
        ada_row = VGroup(*cells[12:16])
        box = SurroundingRectangle(ada_row, buff=0.15, corner_radius=0.08, stroke_color=GOOD)
        new_source = cite("Freund & Schapire (1997)")
        tl.play(FadeIn(cells[:4]), FadeIn(new_source), run_time=0.8)
        tl.play(LaggedStart(*[FadeIn(VGroup(*cells[4 * k:4 * k + 4]), shift=UP * 0.15) for k in (1, 2, 3)], lag_ratio=0.5), run_time=2.4)
        tl.play(Create(box), run_time=0.8)
        tl.end_beat(self.BEATS["table"])
        self.play(*[FadeOut(m) for m in self.mobjects], run_time=0.8)
