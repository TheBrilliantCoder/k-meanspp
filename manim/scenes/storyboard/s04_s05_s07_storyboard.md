# Scenes 4, 5, 7: script and storyboard

Owner: Võ Duy Lộc (24127441). English narration for the AI voice, about 140 words per minute.
The same text is in `report/AdaBoost Video Script.docx`. Timecodes are estimates; once the voice clips exist, set each scene's `BEATS` to the clip timestamps.

Every number on screen is computed in code from the sources named below, never typed in by hand. Each scene asserts that its computed numbers still match the narration, so a data change fails the render instead of silently disagreeing with the voice.

| Scene | File / class | Target | Narration |
|---|---|---|---|
| 4 Theoretical guarantee | `s04_bound.py` / `S04Bound` | 0:45 | 121 words ≈ 0:52 |
| 5 AdaBoost.M2 and pseudo-loss | `s05_adaboost_m2.py` / `S05AdaBoostM2` | 1:15 | 188 words ≈ 1:21 |
| 7 Limitations and conclusion | `s07_conclusion.py` / `S07Conclusion` | 0:45 | 118 words ≈ 0:51 |

---

## Scene 4: Theoretical guarantee

### Narration

How fast does the training error fall? Write each weighted error as one half minus gamma t. Gamma t is the edge of h t over random guessing. Freund and Schapire proved that the training error of h final is at most the product, over all rounds, of the square root of one minus four gamma t squared. Each factor is below one, so every round lowers the bound. In our twelve-point example, three rounds bring it down to about zero point three four. If every edge is at least gamma, the bound falls exponentially, like e to the minus two gamma squared T. But this needs every epsilon t below one half, and it bounds training error, not test error.

### Storyboard

| Time | Beat | Narration (cue) | On screen | Source on screen |
|---|---|---|---|---|
| 0:00 | `edge` | "How fast does the training error fall? … edge of h t over random guessing." | Number line for the weighted error from 0 to 1. Region ε < 1/2 shaded. A marker at ε_t; a brace from ε_t to 1/2 labelled γ_t. Formula `γ_t = 1/2 − ε_t`. | – |
| 0:09 | `bound` | "Freund and Schapire proved … one minus four gamma t squared." | Number line moves up and shrinks. Theorem builds term by term: `training error(h_fin) ≤ ∏_{t=1}^{T} √(1 − 4γ_t²)`. Small muted line under it: `= ∏ 2√(ε_t(1 − ε_t))`. | Freund & Schapire (1996), Theorem 1 |
| 0:22 | `factors` | "Each factor is below one … about zero point three four." | Bar chart, "bound" bar starts at 1. Three steps, one per round of the Scene 3 example: label `× 0.745`, `× 0.714`, `× 0.644`; the bar shrinks to 0.745, 0.532, 0.343. Next to each step, the ensemble's real training mistakes on the 12 points (2/12, 3/12, 0/12) as a thin second bar, always under the bound. | Our example from Scene 3 (seed 24127231) |
| 0:34 | `exponential` | "If every edge is at least gamma … e to the minus two gamma squared T." | Inequality `∏ √(1 − 4γ_t²) ≤ e^{−2γ²T}` (when every γ_t ≥ γ). Next to it, a line chart: x = rounds T (0–100), y = % training error. Bound curve and actual training-error curve of AdaBoost.M1 + Find-Decile on breast-cancer-w; the training error stays under the bound. | Our experiments, breast-cancer-w, mean of 100 runs |
| 0:43 | `conditions` | "But this needs every epsilon t below one half, and it bounds training error, not test error." | Two cards: `needs ε_t < 1/2 in every round` and `bounds training error, not test error`. | – |

Values: ε_t, the factors and the 0.343 come from `common/m1_demo.py` (`run_demo`, `ensemble_scores`). The chart reads `curves.fd_m1_bound` and `curves.fd_m1_train` of `breast-cancer-w` in `report/results_summary.json`.

---

## Scene 5: AdaBoost.M2 and pseudo-loss

### Narration

AdaBoost.M1 has a catch when there are more than two classes. Every weak hypothesis still needs an error below one half. With two classes, that is just better than a coin flip. With twenty-six letters, a one-threshold rule can name only a few of them, so it is wrong far more than half the time. On the letter dataset, our M1 stops after its first round, at ninety-three percent test error.

AdaBoost.M2 asks for less. Instead of naming one class, the weak hypothesis gives every label a plausibility between zero and one. It may say: this is an O or a Q, but surely not a C.

The weights now sit on pairs: an example together with one of its wrong labels. The pseudo-loss measures how plausible the wrong labels look compared with the right one. A rule only needs pseudo-loss below one half. Pairs that still confuse it gain weight, so the next rule learns to tell exactly those labels apart. The final vote adds up each label's plausibility, weighted by log of one over beta t. On letter, test error drops from ninety-three to thirty-five percent.

### Storyboard

| Time | Beat | Narration (cue) | On screen | Source on screen |
|---|---|---|---|---|
| 0:00 | `catch` | "AdaBoost.M1 has a catch … just better than a coin flip." | Error axis 0 → 1 with the allowed zone ε < 1/2 shaded. Marker "random guess, k = 2" at 1 − 1/2 = 0.5, right on the edge. | Freund & Schapire (1996) |
| 0:11 | `letter` | "With twenty-six letters … ninety-three percent test error." | Marker slides to "random guess, k = 26" at 1 − 1/26 ≈ 0.96. Then 26 letter tiles A–Z; a one-threshold rule has three branches (below, above, missing value), so only 3 tiles light up, the rest stay grey. Counter: `letter: M1 stops at round 1, test error 92.8%`. | Our experiments, letter-recognition, 20 runs |
| 0:26 | `plausibility` | "AdaBoost.M2 asks for less … surely not a C." | Clear. Example x shown as a large glyph "O" in a card. Weak hypothesis outputs three bars for labels O, Q, C with heights 1, 1, 0. Formula `h_t(x, y) ∈ [0, 1]`. | Freund & Schapire (1996), AdaBoost.M2 |
| 0:38 | `pairs` | "The weights now sit on pairs … one of its wrong labels." | 3 × 3 grid: rows are examples "O", "Q", "C"; columns are labels O, Q, C. Diagonal cells (correct label) are greyed and crossed out. The six off-diagonal cells hold squares whose area shows `D_t(i, y)`, all 1/6 at the start. Label `D_t(i, y), y ≠ y_i`. | Freund & Schapire (1996), AdaBoost.M2 |
| 0:50 | `pseudoloss` | "The pseudo-loss measures … below one half." | Formula `ε_t = ½ Σ_{(i,y)∈B} D_t(i,y) (1 − h_t(x_i, y_i) + h_t(x_i, y))`. Rule 1 "closed loop?": closed → (O, Q, C) = (1, 1, 0), open → (0, 0, 1). The pairs O→Q and Q→O light up (the rule cannot tell them apart). `ε_1 = 1/6 < 1/2 ✓`. | Freund & Schapire (1996), AdaBoost.M2 |
| 1:02 | `update` | "Pairs that still confuse it gain weight … tell exactly those labels apart." | Squares resize with `D_{t+1}(i,y) ∝ D_t(i,y) β_t^{½(1 + h_t(x_i,y_i) − h_t(x_i,y))}`: O→Q and Q→O grow to about 0.26, the other four shrink to about 0.12. Rule 2 "has a tail?": tail → (0, 1, 0), no tail → (1, 0, 1). It separates O from Q; `ε_2 ≈ 0.12`. | Freund & Schapire (1996), AdaBoost.M2 |
| 1:12 | `vote` | "The final vote adds up each label's plausibility, weighted by log of one over beta t." | Formula `h_fin(x) = arg max_y Σ_t log(1/β_t) h_t(x, y)`. For the "O" example: stacked bars per label, O gets both votes, Q only rule 1's, C only rule 2's. O wins. | Freund & Schapire (1996), AdaBoost.M2 |
| 1:17 | `result` | "On letter, test error drops from ninety-three to thirty-five percent." | Two horizontal bars: `AdaBoost.M1  92.8%` and `AdaBoost.M2  35.0%`. | Our experiments, letter-recognition, 20 runs (paper: 92.9% → 34.1%) |

Values: the toy example (three examples, two rules) is defined by its plausibility tables; D, ε, β and vote totals are computed from them with the M2 formulas. The letter numbers read `means.fd_m1`, `means.fd_m1_rounds`, `means.fd_m2` and `comparison.*.paper` of `letter-recognit` in `report/results_summary.json`.

---

## Scene 7: Limitations and conclusion

### Narration

AdaBoost also has a weakness: it trusts the labels. Back to our fraud data. Twenty-seven transfers, four and a half percent, carry the wrong label. No rule can fit them, so their weight keeps growing. After fifty rounds they hold thirty-seven percent of all the weight, and later rules bend towards the noise. On the noisy cleve heart data, our test error is lowest near twenty rounds, at seventeen point six percent, then creeps up to eighteen point nine. BrownBoost, by Freund in 2001, gives up on examples that stay wrong for too long. To sum up: many weak classifiers, each focusing on the mistakes of the ones before it, vote with weights to form one strong classifier.

### Storyboard

| Time | Beat | Narration (cue) | On screen | Source on screen |
|---|---|---|---|---|
| 0:00 | `weakness` | "AdaBoost also has a weakness: it trusts the labels." | Title "Limitation: label noise". | – |
| 0:04 | `noise` | "Back to our fraud data … carry the wrong label." | Fraud plot from Scene 1 (same axes and 600 training points). The 27 flipped labels get a yellow ring. Counter `27 of 600 labels flipped (4.5%)`. | Our simulation (seed 7) |
| 0:13 | `grow` | "No rule can fit them … bend towards the noise." | AdaBoost with one-threshold rules on the same data. Dot area follows D_t(i); step through rounds 1, 5, 10, 20, 50 with a round counter. The ringed dots swell. Meter: `weight on mislabeled: 4.5% → 37%`. | Our simulation (seed 7) |
| 0:27 | `cleve` | "On the noisy cleve heart data … eighteen point nine." | Line chart: x = rounds T (1–100), y = test error %. AdaBoost.M1 + Find-Decile on cleve. Mark the minimum (17.6% at T = 20) and the end point (18.9% at T = 100). The y axis starts at 15%, labelled so. | Our experiments, cleve, mean of 100 runs |
| 0:38 | `brownboost` | "BrownBoost … gives up on examples that stay wrong for too long." | Schematic: weight vs margin. AdaBoost curve `e^{−margin}` keeps rising as the margin goes negative; BrownBoost curve rises, then falls back towards 0 for very negative margins. Labelled "schematic". | Freund (2001) |
| 0:44 | `summary` | "To sum up: many weak classifiers … one strong classifier." | Key message, three lines, same look as the end of Scene 1. Fade out into Scene 8. | – |

Values: fraud data, flipped labels and weights come from `s01_problem.py` (`make_data`, `fit_stump`, `stump_predict`, seed 7, 600 training points). The cleve curve reads `curves.fd_m1_test` of `cleve` in `report/results_summary.json`.
