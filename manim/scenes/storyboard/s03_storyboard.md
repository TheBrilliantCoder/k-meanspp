# Scene 3 — AdaBoost.M1

English voiceover draft for group review. Target runtime is 2:30. Adjust the timecodes when the voice track is ready. Send the script to 24127427 for assembly and to 21127300 for recording.

## 0:00–0:20 · Training example

**Voiceover.** “Let’s watch AdaBoost.M1 train on twelve examples with two features. Blue circles and orange squares show the two classes. Each marker’s area represents its weight. At the start, every example has the same weight, one twelfth. Our weak learner is a decision stump. It can split the plane with one horizontal or vertical line.”

**Animation.** Draw axes, points and the class legend. Sweep through candidate positions on each axis before revealing the first horizontal split. Show the source above the subtitle area.

## 0:20–0:46 · First weighted error

**Voiceover.** “The first stump puts everything below this line in the orange class and everything above it in the blue class. Two orange squares land on the blue side. The weighted error is the sum of the weights of those two mistakes. Since both weigh one twelfth, the first weighted error is one sixth. We use that error to calculate beta, which is one fifth here.”

**Animation.** Shade the predicted regions and outline the two mistakes. Show `ε₁ = 2/12 = 1/6`, then `β₁ = ε₁/(1 − ε₁) = 1/5`.

## 0:46–1:12 · Reweight the examples

**Voiceover.** “Multiply each correct example’s weight by beta. Each wrong example keeps its weight at this step. Then divide all the weights by their new total so they add up to one again. After normalization, each mistake carries a quarter of the total weight. Each correct example carries one twentieth. The next stump has a stronger incentive to get those two squares right.”

**Animation.** Show the multiplier and normalization as two steps. Animate the marker areas and label one of each kind. The two mistakes now total one half of the weight.

## 1:12–1:38 · Train the next stumps

**Voiceover.** “Fit the stump again with the new weights. This time the best split is vertical. It fixes both earlier mistakes, but it puts three orange squares on the wrong side. Each of those carries only one twentieth of the weight, so the new weighted error is fifteen percent. We repeat the update and fit a third stump on the resulting weights.”

**Animation.** Replace the first split. Highlight the two corrected points, then mark the three new mistakes. Show `ε₂ = 3 × 0.05 = 0.15`, animate the second update, and introduce the third split with `ε₃ ≈ 0.118`.

## 1:38–2:07 · Combine the votes

**Voiceover.** “How do we classify a point after training? Each stump predicts a class and gives that class a vote equal to the log of one over beta. A smaller weighted error gives a larger vote. For this point, the first and second stumps vote blue, and the third votes orange. The blue votes add up to about three point three four. Orange gets about two point zero one. Blue wins.”

**Animation.** Pick the blue training point in column 3, row 2, counting from the lower left. Show bars of about 1.61, 1.73 and 2.01, then both class totals and `h_fin(x) = arg max_y Σ_{t : h_t(x)=y} log(1/β_t)`.

## 2:07–2:30 · Reveal the ensemble boundary

**Voiceover.** “Do the same vote everywhere and you get the ensemble’s decision boundary. After one round it makes two training mistakes. After two rounds it makes three. After the third round it gets all twelve training points right in this example. The error need not drop on every round. Next, we’ll look at the theoretical bound on training error.”

**Animation.** Step through the regions from rounds one, two and three. Color each region with its winning class and display the corresponding training mistake count. Keep the subtitle area clear.

## Production notes

- Use [the seeded example](../common/m1_demo.py) for values and geometry. To draw exact ensemble regions, split the plot at the active thresholds and evaluate the vote in each region.
- Show “Freund & Schapire (1996), Fig. 1” during the algorithm and weighted vote. Draw the points, splits and bars in Manim. [Experiments with a New Boosting Algorithm](https://www.schapire.net/papers/FreundSc96.pdf#page=2)
- AI disclosure for the report. OpenAI Codex assisted with the Python code, English voiceover draft, storyboard and local checks.
