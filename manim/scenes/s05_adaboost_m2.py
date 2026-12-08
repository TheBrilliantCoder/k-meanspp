"""Scene 5 - AdaBoost.M2 and pseudo-loss (about 1:21).

Owner: Vo Duy Loc (24127441).

AdaBoost.M1 needs every weak rule to have error below 1/2, which is hopeless with
26 letters (one threshold names at most 3 classes). AdaBoost.M2 lets a weak
hypothesis give every label a plausibility in [0, 1] and puts the weights on
(example, wrong label) pairs. A three-example toy (O, Q, C) with two rules shows
the pseudo-loss, the weight update and the final vote; every number on screen is
computed in code from the plausibility tables. The letter results read
report/results_summary.json.

Render from the manim/ folder:

    manim render -ql scenes/s05_adaboost_m2.py S05AdaBoostM2     # quick draft
    manim render scenes/s05_adaboost_m2.py S05AdaBoostM2         # final 1080p60
"""

import json
import sys
from pathlib import Path

import numpy as np
from manim import (
    DOWN, LEFT, RIGHT, UP, WHITE,
    Create, Dot, FadeIn, FadeOut, GrowFromEdge, Indicate, Line, MarkupText, MathTex, Rectangle,
    ReplacementTransform, RoundedRectangle, Scene, SurroundingRectangle, Text, VGroup, Write,
)

sys.path.insert(0, str(Path(__file__).resolve().parent))
from s01_problem import (  # noqa: E402  (shared helpers live in Scene 1's file)
    FONT_SIZE, FRAUD, GOOD, HIGHLIGHT, MUTED, NORMAL, SUBTITLE_SAFE_Y, Timeline, add_voice, cite,
)

# ---------------------------------------------------------------- data and toy example
SUMMARY = Path(__file__).resolve().parents[2] / "report" / "results_summary.json"
LETTER = json.loads(SUMMARY.read_text())["datasets"]["letter-recognit"]
M1_ERR = LETTER["means"]["fd_m1"]
M2_ERR = LETTER["means"]["fd_m2"]
M1_ROUNDS = LETTER["means"]["fd_m1_rounds"]
PAPER_M1 = LETTER["comparison"]["fd_m1"]["paper"]
PAPER_M2 = LETTER["comparison"]["fd_m2"]["paper"]
N_RUNS = LETTER["trials"]
assert round(M1_ERR) == 93 and M1_ROUNDS == 1 and round(M2_ERR) == 35

LABELS = ["O", "Q", "C"]
M = K = 3
PAIRS = [(i, y) for i in range(M) for y in range(K) if y != i]  # B; example i has label i
# Plausibility tables: RULES[r][i] = (h(x_i, O), h(x_i, Q), h(x_i, C)).
RULE1 = {"title": "Rule 1: closed loop?", "rows": [("closed", (1, 1, 0)), ("open", (0, 0, 1))],
         "h": [(1, 1, 0), (1, 1, 0), (0, 0, 1)]}
RULE2 = {"title": "Rule 2: has a tail?", "rows": [("tail", (0, 1, 0)), ("no tail", (1, 0, 1))],
         "h": [(1, 0, 1), (0, 1, 0), (1, 0, 1)]}


def pseudo_loss(D, h):
    return 0.5 * sum(D[i, y] * (1 - h[i][i] + h[i][y]) for i, y in PAIRS)


def m2_update(D, h, eps):
    beta = eps / (1 - eps)
    new = np.zeros_like(D)
    for i, y in PAIRS:
        new[i, y] = D[i, y] * beta ** (0.5 * (1 + h[i][i] - h[i][y]))
    return new / new.sum(), beta


D1 = np.zeros((M, K))
for i, y in PAIRS:
    D1[i, y] = 1 / (M * (K - 1))
EPS1 = pseudo_loss(D1, RULE1["h"])
D2, BETA1 = m2_update(D1, RULE1["h"], EPS1)
EPS2 = pseudo_loss(D2, RULE2["h"])
BETA2 = EPS2 / (1 - EPS2)
ALPHA = [np.log(1 / BETA1), np.log(1 / BETA2)]
VOTE_O = [ALPHA[0] * RULE1["h"][0][y] + ALPHA[1] * RULE2["h"][0][y] for y in range(K)]
assert abs(EPS1 - 1 / 6) < 1e-9
assert abs(D2[0, 1] - 0.264) < 0.002 and abs(D2[1, 0] - 0.264) < 0.002
assert all(abs(D2[i, y] - 0.118) < 0.002 for i, y in PAIRS if (i, y) not in [(0, 1), (1, 0)])
assert abs(EPS2 - 0.118) < 0.002
assert abs(VOTE_O[0] - 3.62) < 0.02 and abs(VOTE_O[1] - 1.61) < 0.02 and abs(VOTE_O[2] - 2.01) < 0.02
assert int(np.argmax(VOTE_O)) == 0

# ---------------------------------------------------------------- drawing helpers
CELL = 1.15
GRID_CENTER = np.array([-3.7, 0.15, 0])
PANEL_X = 3.0  # centre of the right-hand panel in the pair beats


def cell_centre(i, j):
    return GRID_CENTER + np.array([(j - 1) * CELL, (1 - i) * CELL, 0])


def weight_cell(i, j, d):
    """A square whose area is proportional to D(i, j), with the value inside."""
    side = 0.95 * np.sqrt(d / 0.27)
    sq = Rectangle(width=side, height=side, stroke_color=NORMAL, stroke_width=2,
                   fill_color=NORMAL, fill_opacity=0.75)
    text = "1/6" if abs(d - 1 / 6) < 1e-9 else f"{d:.2f}"
    return VGroup(sq, Text(text, font_size=20)).move_to(cell_centre(i, j))


def rule_card(rule):
    cells = [Text("", font_size=22)] + [Text(l, font_size=24, color=MUTED) for l in LABELS]
    for name, values in rule["rows"]:
        cells.append(Text(name, font_size=24))
        cells += [Text(str(v), font_size=26, color=GOOD if v else MUTED) for v in values]
    grid = VGroup(*cells).arrange_in_grid(rows=3, cols=4, buff=(0.55, 0.22), col_alignments="lccc")
    title = Text(rule["title"], font_size=26, color=HIGHLIGHT)
    body = VGroup(title, grid).arrange(DOWN, buff=0.2)
    frame = SurroundingRectangle(body, buff=0.2, corner_radius=0.1, stroke_color=MUTED)
    return VGroup(frame, body)


def fit(mobject, max_width):
    if mobject.width > max_width:
        mobject.scale_to_fit_width(max_width)
    return mobject


class S05AdaBoostM2(Scene):
    # Seconds per narration beat; replace with the voice clip's timestamps.
    BEATS = {"catch": 11, "letter": 15, "plausibility": 12, "pairs": 12,
             "pseudoloss": 12, "update": 10, "vote": 5, "result": 5}

    def construct(self):
        add_voice(self, "s05_adaboost_m2")
        tl = Timeline(self)

        # ---- Beat 1: M1's catch - weak error must stay below 1/2
        heading = Text("AdaBoost.M1 needs every weak rule to have error ε < 1/2", font_size=30).move_to([0, 2.85, 0])
        x0, x1, ay = -5.0, 5.0, 1.2

        def xpos(e):
            return x0 + (x1 - x0) * e

        axis = Line([x0, ay, 0], [x1, ay, 0], stroke_color=WHITE, stroke_width=3)
        zone = Rectangle(width=xpos(0.5) - x0, height=0.5, stroke_width=0, fill_color=GOOD, fill_opacity=0.35)
        zone.move_to([(x0 + xpos(0.5)) / 2, ay + 0.25, 0])
        zone_label = Text("allowed: ε < 1/2", font_size=24, color=GOOD).move_to([(x0 + xpos(0.5)) / 2, ay - 0.85, 0])
        ticks = VGroup(*[Text(t, font_size=24, color=MUTED).move_to([xpos(e), ay - 0.3, 0])
                         for e, t in [(0, "0"), (0.5, "0.5"), (1, "1")]])

        def guess_marker(k):
            e = 1 - 1 / k
            dot = Dot([xpos(e), ay, 0], radius=0.13, color=HIGHLIGHT)
            label = Text(f"random guess, k = {k}:  1 − 1/{k} = {e:.2f}".replace("0.50", "0.5"), font_size=26, color=HIGHLIGHT)
            label.next_to(dot, UP, buff=0.55)
            label.set_x(min(label.get_x(), 6.6 - label.width / 2))
            link = Line(dot.get_top(), [dot.get_x(), label.get_bottom()[1] - 0.05, 0], stroke_color=HIGHLIGHT, stroke_width=2)
            return VGroup(dot, link, label)

        marker = guess_marker(2)
        source = cite("Freund & Schapire (1996)")
        tl.play(FadeIn(heading), Create(axis), FadeIn(zone), FadeIn(zone_label), FadeIn(ticks), FadeIn(source), run_time=2.0)
        tl.play(FadeIn(marker), run_time=1.2)
        tl.play(Indicate(marker[0], color=HIGHLIGHT, scale_factor=1.6), run_time=1.0)
        tl.end_beat(self.BEATS["catch"])

        # ---- Beat 2: 26 letters, a one-threshold rule names at most 3 classes
        marker26 = guess_marker(26)
        tl.play(ReplacementTransform(marker, marker26), run_time=2.0)
        letters = [chr(ord("A") + n) for n in range(26)]
        lit = {"E", "L", "T"}
        tiles = VGroup()
        for n, ch in enumerate(letters):
            sq = RoundedRectangle(corner_radius=0.08, width=0.7, height=0.7, stroke_color=MUTED, stroke_width=1.5,
                                  fill_color=MUTED, fill_opacity=0.12)
            tiles.add(VGroup(sq, Text(ch, font_size=26, color=MUTED)))
        tiles.arrange_in_grid(rows=2, cols=13, buff=0.12).move_to([0, -0.85, 0])
        new_source = cite(f"Our experiments, letter-recognition, {N_RUNS} runs")
        tl.play(FadeIn(tiles, lag_ratio=0.03), FadeOut(source), FadeIn(new_source), run_time=2.0)
        source = new_source
        rule_text = Text("a one-threshold rule has 3 branches (below, above, missing): at most 3 letters",
                         font_size=24, color=MUTED).move_to([0, -1.95, 0])
        anims = []
        for ch, tile in zip(letters, tiles):
            if ch in lit:
                anims += [tile[0].animate.set_stroke(HIGHLIGHT, width=3).set_fill(HIGHLIGHT, opacity=0.35),
                          tile[1].animate.set_color(HIGHLIGHT)]
        tl.play(*anims, FadeIn(rule_text), run_time=1.5)
        counter = VGroup(
            Text(f"letter: M1 stops at round {M1_ROUNDS:.0f}, test error ", font_size=FONT_SIZE),
            Text(f"{M1_ERR:.1f}%", font_size=FONT_SIZE, color=FRAUD),
        ).arrange(RIGHT, buff=0.12).move_to([0, -2.55, 0])
        tl.play(FadeIn(counter), run_time=1.0)
        tl.end_beat(self.BEATS["letter"])

        # ---- Beat 3: plausibility
        tl.play(*[FadeOut(m) for m in self.mobjects], run_time=0.8)
        new_source = cite("Freund & Schapire (1996), AdaBoost.M2")
        glyph = Text("O", font_size=110)
        card = VGroup(RoundedRectangle(corner_radius=0.15, width=2.2, height=2.6, stroke_color=MUTED), glyph)
        glyph.move_to(card)
        card_label = Text("example x", font_size=24, color=MUTED).next_to(card, UP, buff=0.2)
        VGroup(card_label, card).move_to([-4.2, 0.3, 0])
        plaus = {"O": 1, "Q": 1, "C": 0}
        bars, bar_labels, vals = VGroup(), VGroup(), VGroup()
        base_y, unit = -1.4, 2.0
        for n, (lab, v) in enumerate(plaus.items()):
            x = -0.6 + 1.6 * n
            if v:
                bar = Rectangle(width=0.9, height=v * unit, stroke_width=0, fill_color=NORMAL, fill_opacity=0.85)
                bar.move_to([x, base_y + v * unit / 2, 0])
            else:
                bar = Line([x - 0.45, base_y, 0], [x + 0.45, base_y, 0], stroke_color=NORMAL, stroke_width=4)
            bars.add(bar)
            bar_labels.add(Text(lab, font_size=30).move_to([x, base_y - 0.4, 0]))
            vals.add(Text(str(v), font_size=26, color=HIGHLIGHT).move_to([x, base_y + v * unit + 0.3, 0]))
        baseline = Line([-1.6, base_y, 0], [3.0, base_y, 0], stroke_color=MUTED, stroke_width=2)
        formula = MathTex(r"h_t(x,y)\in[0,1]").scale(1.1).move_to([1.2, 2.5, 0])
        said = Text("an O or a Q, but surely not a C", font_size=24, color=MUTED).move_to([1.2, 1.7, 0])
        arrow_h = Text("weak hypothesis h", font_size=24, color=MUTED).move_to([-2.2, 2.4, 0])
        tl.play(FadeIn(card_label), FadeIn(card), FadeIn(new_source), run_time=1.5)
        tl.play(Write(formula), run_time=1.5)
        tl.play(Create(baseline), FadeIn(bar_labels), *[GrowFromEdge(b, DOWN) if isinstance(b, Rectangle) else Create(b) for b in bars],
                run_time=1.5)
        tl.play(FadeIn(vals), FadeIn(said), run_time=1.0)
        source = new_source
        tl.end_beat(self.BEATS["plausibility"])

        # ---- Beat 4: weights on pairs
        tl.play(*[FadeOut(m) for m in self.mobjects if m is not source], run_time=0.8)
        col_heads = VGroup(*[Text(l, font_size=28).move_to(cell_centre(0, j) + UP * (CELL / 2 + 0.3)) for j, l in enumerate(LABELS)])
        col_title = Text("label y", font_size=22, color=MUTED).next_to(col_heads, LEFT, buff=0.3)
        row_texts = ["x<sub>1</sub> = O", "x<sub>2</sub> = Q", "x<sub>3</sub> = C"]
        row_heads = VGroup(*[MarkupText(t, font_size=24).move_to(cell_centre(i, 0) + LEFT * (CELL / 2 + 0.55)) for i, t in enumerate(row_texts)])
        diag = VGroup()
        for i in range(M):
            c = cell_centre(i, i)
            box = Rectangle(width=CELL - 0.15, height=CELL - 0.15, stroke_color=MUTED, stroke_width=1.5, fill_color=MUTED, fill_opacity=0.15)
            cross = VGroup(Line(box.get_corner(UP + LEFT), box.get_corner(DOWN + RIGHT)),
                           Line(box.get_corner(UP + RIGHT), box.get_corner(DOWN + LEFT))).set_stroke(MUTED, 2)
            diag.add(VGroup(box, cross).move_to(c))
        cells = {(i, y): weight_cell(i, y, D1[i, y]) for i, y in PAIRS}
        grid_caption = MathTex(r"D_t(i,y),\ y\neq y_i").scale(0.8).move_to(GRID_CENTER + DOWN * (1.5 * CELL + 0.45))
        tl.play(FadeIn(col_heads), FadeIn(col_title), FadeIn(row_heads), run_time=1.2)
        tl.play(FadeIn(diag), run_time=1.0)
        tl.play(*[FadeIn(c, scale=0.5) for c in cells.values()], FadeIn(grid_caption), run_time=1.5)
        panel_note = VGroup(
            Text("weights sit on pairs:", font_size=30),
            Text("an example together with\none of its wrong labels", font_size=26, color=MUTED),
            MathTex(r"B=\{(i,y): y\neq y_i\}").scale(0.9),
            Text("six pairs, each starts at 1/6", font_size=26, color=MUTED),
        ).arrange(DOWN, buff=0.3).move_to([PANEL_X, 0.4, 0])
        tl.play(FadeIn(panel_note, shift=UP * 0.2), run_time=1.2)
        tl.end_beat(self.BEATS["pairs"])

        # ---- Beat 5: pseudo-loss with rule 1
        tl.play(FadeOut(panel_note), run_time=0.6)
        eps_formula = VGroup(
            MathTex(r"\varepsilon_t=\tfrac12\sum_{(i,y)\in B}D_t(i,y)"),
            MathTex(r"\bigl(1-h_t(x_i,y_i)+h_t(x_i,y)\bigr)"),
        ).arrange(DOWN, buff=0.15, aligned_edge=LEFT).scale(0.85)
        fit(eps_formula, 7.0).move_to([PANEL_X, 2.15, 0])
        card1 = rule_card(RULE1).move_to([PANEL_X, 0.1, 0])
        confused = [(0, 1), (1, 0)]
        rings = VGroup(*[SurroundingRectangle(cells[p], buff=0.1, stroke_color=HIGHLIGHT, stroke_width=4) for p in confused])
        why = Text("O → Q and Q → O: the rule cannot tell them apart", font_size=24, color=HIGHLIGHT).move_to([PANEL_X, -1.35, 0])
        fit(why, 7.0)
        eps1_text = MathTex(r"\varepsilon_1=\tfrac16<\tfrac12", r"\ \checkmark").scale(1.0).move_to([PANEL_X, -2.2, 0])
        eps1_text[1].set_color(GOOD)
        tl.play(Write(eps_formula), run_time=2.0)
        tl.play(FadeIn(card1), run_time=1.2)
        tl.play(Create(rings), FadeIn(why), run_time=1.2)
        tl.play(Write(eps1_text), run_time=1.2)
        tl.end_beat(self.BEATS["pseudoloss"])

        # ---- Beat 6: update, then rule 2
        upd_formula = MathTex(
            r"D_{t+1}(i,y)=\frac{D_t(i,y)}{Z_t}\,"
            r"\beta_t^{\frac12\left(1+h_t(x_i,y_i)-h_t(x_i,y)\right)}"
        )
        fit(upd_formula, 6.6).move_to([PANEL_X, 2.15, 0])
        new_cells = {(i, y): weight_cell(i, y, D2[i, y]) for i, y in PAIRS}
        tl.play(FadeOut(why), FadeOut(eps1_text), FadeOut(card1), ReplacementTransform(eps_formula, upd_formula), run_time=1.5)
        tl.play(*[ReplacementTransform(cells[p], new_cells[p]) for p in PAIRS], run_time=2.0)
        card2 = rule_card(RULE2).move_to([PANEL_X, 0.1, 0])
        sep = Text("it separates O from Q", font_size=24, color=GOOD).move_to([PANEL_X, -1.35, 0])
        eps2_text = MathTex(r"\varepsilon_2\approx " + f"{EPS2:.2f}").move_to([PANEL_X, -2.2, 0])
        tl.play(FadeOut(rings), FadeIn(card2), run_time=1.2)
        tl.play(FadeIn(sep), Write(eps2_text), run_time=1.2)
        tl.end_beat(self.BEATS["update"])

        # ---- Beat 7: final vote
        tl.play(*[FadeOut(m) for m in self.mobjects if m is not source], run_time=0.6)
        vote_formula = MathTex(r"h_{\mathrm{fin}}(x)=\arg\max_y\sum_t \log\frac{1}{\beta_t}\,h_t(x,y)").scale(0.9).move_to([0, 2.3, 0])
        base_y, unit = -1.4, 0.5
        vbase = Line([-3.6, base_y, 0], [3.6, base_y, 0], stroke_color=MUTED, stroke_width=2)
        stacks, vlabels = VGroup(), VGroup()
        for n, lab in enumerate(LABELS):
            x = -2.4 + 2.4 * n
            parts, y0 = VGroup(), base_y
            for r, rule in enumerate((RULE1, RULE2)):
                h = ALPHA[r] * rule["h"][0][n]
                if h > 0:
                    seg = Rectangle(width=1.2, height=h * unit, stroke_color=WHITE, stroke_width=1,
                                    fill_color=NORMAL if r == 0 else FRAUD, fill_opacity=0.85)
                    seg.move_to([x, y0 + h * unit / 2, 0])
                    y0 += h * unit
                    parts.add(seg)
            total = Text(f"{VOTE_O[n]:.2f}", font_size=26, color=HIGHLIGHT).move_to([x, y0 + 0.3, 0])
            stacks.add(VGroup(parts, total))
            vlabels.add(Text(lab, font_size=30).move_to([x, base_y - 0.4, 0]))
        legend = VGroup(
            VGroup(Rectangle(width=0.3, height=0.3, stroke_width=0, fill_color=NORMAL, fill_opacity=0.85), Text("rule 1", font_size=22)).arrange(RIGHT, buff=0.15),
            VGroup(Rectangle(width=0.3, height=0.3, stroke_width=0, fill_color=FRAUD, fill_opacity=0.85), Text("rule 2", font_size=22)).arrange(RIGHT, buff=0.15),
        ).arrange(DOWN, aligned_edge=LEFT, buff=0.15).move_to([5.2, 0.0, 0])
        win = Text("O wins", font_size=28, color=GOOD).move_to([-2.4, 1.4, 0])
        tl.play(Write(vote_formula), Create(vbase), FadeIn(vlabels), FadeIn(legend), run_time=1.5)
        tl.play(*[FadeIn(s, shift=UP * 0.2) for s in stacks], run_time=1.0)
        tl.play(FadeIn(win), run_time=0.5)
        tl.end_beat(self.BEATS["vote"])

        # ---- Beat 8: result
        tl.play(*[FadeOut(m) for m in self.mobjects], run_time=0.6)
        paper = f"paper: {PAPER_M1:.1f}% → {PAPER_M2:.1f}%"
        new_source = cite(f"Our experiments, letter-recognition, {N_RUNS} runs ({paper})")
        scale = 6.0 / 100
        rows = VGroup()
        for n, (name, v, colour) in enumerate([("AdaBoost.M1", M1_ERR, FRAUD), ("AdaBoost.M2", M2_ERR, GOOD)]):
            label = Text(name, font_size=30)
            label.next_to([-3.2, 0.7 - 1.3 * n, 0], LEFT, buff=0)
            bar = Rectangle(width=v * scale, height=0.7, stroke_width=0, fill_color=colour, fill_opacity=0.85)
            bar.move_to([-3.0 + v * scale / 2, label.get_y(), 0])
            val = Text(f"{v:.1f}%", font_size=30, color=colour).next_to(bar, RIGHT, buff=0.25)
            rows.add(VGroup(label, bar, val))
        head = Text("test error on letter", font_size=26, color=MUTED).move_to([-0.3, 1.8, 0])
        tl.play(FadeIn(new_source), FadeIn(head), FadeIn(rows[0], shift=RIGHT * 0.3), run_time=0.7)
        tl.play(FadeIn(rows[1], shift=RIGHT * 0.3), run_time=0.7)
        tl.wait(1.6)
        tl.play(*[FadeOut(m) for m in self.mobjects], run_time=0.8)
        tl.end_beat(self.BEATS["result"])
