# Scene 6: Experimental results

Owner: Nguyễn Cát Huy (21127300). English narration for the AI voice (`en-US-AndrewNeural`, rate `-5%`, ~1:02).
Every number on screen is computed directly from `report/results_summary.json` and asserted inside `manim/scenes/s06_experiments.py`.

## Narration

Now our own experiments. We re-ran the paper's benchmark on twelve of its twenty-seven datasets, with a decision stump and a pruned decision tree as weak learners. Every ensemble gets one hundred rounds.

With stumps, boosting cuts the error by about half. Forty-nine point seven percent on average, against fifty point three percent in the paper. Bagging cuts it by only twelve percent.

With trees, the two are close: boosting cuts thirty-one percent and bagging twenty-eight percent, since trees are unstable and bagging helps them too.

Each dot is one dataset: our AdaBoost error against the published one. They sit close to the diagonal, on average within zero point six percentage points of the paper.

The biggest gap is bagged stumps on iris: ten point five percent for us, twenty-eight point four percent in the paper. The paper's splits and seeds are unknown, and our learners are close copies, not exact ones.

The paper's main trend holds: boosting helps a simple learner far more than bagging does.

## Storyboard

| Time | Beat | Narration (cue) | On screen | Source on screen |
|---|---|---|---|---|
| 0:00 | `setup` | "Now our own experiments … Every ensemble gets 100 rounds." | 12 UCI dataset tiles (`iris` through `letter`) + `waveform` note; right panel lists Find-Decile stump, pruned DecisionTree (`ccp_alpha = 0.0005`), and `T = 100` rounds. | Our replication (`results_summary.json`) |
| 0:11 | `stumps` | "With stumps, boosting cuts the error by about half … Bagging cuts it by only 12%." | Bar chart of average error reduction over a single stump: AdaBoost `49.7%` (paper `50.3%`) vs Bagging `12.1%` (paper `6.6%`). | Ours vs Freund & Schapire (1996), Table 2 |
| 0:22 | `trees` | "With trees, the two are close … bagging helps them too." | Stump chart shifts left; pruned decision tree chart enters right: AdaBoost `31.0%` (paper `22.5%`) vs Bagging `28.4%` (paper `19.2%`). | Ours vs Freund & Schapire (1996), Table 2 |
| 0:32 | `scatter` | "Each dot is one dataset … within 0.6 percentage points of the paper." | Scatter plot of our AdaBoost error vs paper's published error across all 12 datasets with diagonal `y = x` and `Mean |diff| = 0.6 pp`. | Ours vs Freund & Schapire (1996), Table 2 |
| 0:43 | `gap` | "The biggest gap is bagged stumps on iris … not exact ones." | Horizontal bars for bagged stumps on iris (`Ours 10.5%` vs `Paper 28.4%`) with two causes listed below. | Ours vs Freund & Schapire (1996), Table 2 |
| 0:55 | `takeaway` | "The paper's main trend holds … far more than bagging does." | Summary card: `Simple learner (stump): boosting >> bagging`, `Strong learner (tree): boosting ≈ bagging`. Fade out into Scene 7. | Ours vs Freund & Schapire (1996), Table 2 |
