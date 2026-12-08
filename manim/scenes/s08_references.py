"""Scene 8 - References (about 0:20).

Owner: Tran Nhut Dang Khoa (24127427).

A scrolling list of every source shown in the video, then a closing line.
Scene owners add the sources their scene shows on screen to REFERENCES.

Render from the manim/ folder:

    manim render -ql scenes/s08_references.py S08References
    manim render scenes/s08_references.py S08References
"""

import sys
from pathlib import Path

from manim import DOWN, LEFT, UP, FadeIn, FadeOut, Line, Rectangle, Scene, Text, VGroup, Write, config

sys.path.insert(0, str(Path(__file__).resolve().parent))
from s01_problem import MUTED, SUBTITLE_SAFE_Y, Timeline, add_voice  # noqa: E402

# (authors and year, title and venue)
REFERENCES = [
    ("Y. Freund, R. E. Schapire (1996)", "Experiments with a new boosting algorithm. ICML, pp. 148–156."),
    ("Y. Freund, R. E. Schapire (1997)", "A decision-theoretic generalization of on-line learning and an application to boosting. JCSS 55(1)."),
    ("Y. Freund (1995)", "Boosting a weak learning algorithm by majority. Information and Computation 121(2)."),
    ("L. Breiman (1996)", "Bagging predictors. Machine Learning 24(2)."),
    ("R. E. Schapire (1990)", "The strength of weak learnability. Machine Learning 5(2)."),
    ("M. Kearns, L. G. Valiant (1994)", "Cryptographic limitations on learning Boolean formulae and finite automata. JACM 41(1)."),
    ("Y. Freund (2001)", "An adaptive version of the boost by majority algorithm. Machine Learning 43(3)."),
    ("UCI Machine Learning Repository", "https://archive.ics.uci.edu"),
    ("The Manim Community Developers", "Manim: Mathematical Animation Framework, v0.22.1. https://www.manim.community"),
    # Add the AI voice tool, background music and any other source shown on screen here.
]


def reference_block(authors, details, width):
    block = VGroup(
        Text(authors, font_size=26, weight="BOLD"),
        Text(details, font_size=22, color=MUTED),
    ).arrange(DOWN, aligned_edge=LEFT, buff=0.08)
    if block.width > width:
        block.scale_to_fit_width(width)
    return block


class S08References(Scene):
    # Seconds per narration beat; replace with the voice clip's timestamps.
    BEATS = {"list": 15, "thanks": 5}

    def construct(self):
        add_voice(self, "s08_references")
        tl = Timeline(self)
        width = config.frame_width - 1.6

        title = Text("References", font_size=44).to_edge(UP, buff=0.45)
        rule = Line(LEFT * width / 2, -LEFT * width / 2, stroke_color=MUTED, stroke_width=1.5).next_to(title, DOWN, buff=0.2)
        blocks = VGroup(*[reference_block(a, d, width) for a, d in REFERENCES]).arrange(DOWN, aligned_edge=LEFT, buff=0.32)
        blocks.next_to(rule, DOWN, buff=0.35).align_to(rule, LEFT)

        # Masks in the background colour hide the list where it scrolls under the
        # title or into the subtitle area at the bottom.
        top_edge = config.frame_height / 2
        cover_top = Rectangle(width=config.frame_width, height=top_edge - rule.get_y() + 0.15,
                              stroke_width=0, fill_color=config.background_color, fill_opacity=1)
        cover_top.move_to([0, (top_edge + rule.get_y() - 0.15) / 2, 0])
        cover_bottom = Rectangle(width=config.frame_width, height=SUBTITLE_SAFE_Y + top_edge,
                                 stroke_width=0, fill_color=config.background_color, fill_opacity=1)
        cover_bottom.move_to([0, (SUBTITLE_SAFE_Y - top_edge) / 2, 0])
        for z, mob in ((1, cover_top), (1, cover_bottom), (2, title), (2, rule)):
            mob.set_z_index(z)
        self.add(cover_top, cover_bottom)

        # Beat 1: "This video is based on the sources on screen ..."
        tl.play(Write(title), FadeIn(rule), run_time=1.0)
        tl.play(FadeIn(blocks, shift=UP * 0.3), run_time=1.0)
        visible_bottom = SUBTITLE_SAFE_Y + 0.2
        overflow = visible_bottom - blocks.get_bottom()[1]
        if overflow > 0:
            hold = 1.5
            scroll = max(self.BEATS["list"] - tl.used - 2 * hold, 1.0)
            tl.wait(hold)
            # Scroll the list up while the title stays fixed; items fade out under the title.
            tl.play(blocks.animate.shift(UP * overflow), run_time=scroll, rate_func=lambda t: t)
        tl.end_beat(self.BEATS["list"])

        # Beat 2: "Thanks for watching."
        tl.play(*[FadeOut(m) for m in self.mobjects], run_time=0.8)
        thanks = VGroup(
            Text("Thanks for watching", font_size=48),
            Text("Group 7 · Introduction to Machine Learning · FIT, HCMUS", font_size=24, color=MUTED),
        ).arrange(DOWN, buff=0.3)
        tl.play(FadeIn(thanks, shift=UP * 0.2), run_time=1.0)
        tl.end_beat(self.BEATS["thanks"])
        self.play(FadeOut(thanks), run_time=0.8)
