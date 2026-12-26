# Does likelihood add predictive value on a held-out task family?

This is an **exploratory supervised analysis** added after the [primary plan](PLAN.md). A writer can often answer more accurately when an input is visible. A pooled likelihood score can also respond to a decorative receipt. We test whether either the pooled score or an individual decision's loss reduction improves predictions after accounting for observable task features.

## Four held-out families and two draws

For each hosted writer, omit tariffs, capacity, appointments or intervals in turn. Fit on that writer's first responses to the other three families. Predict that writer's [second responses](REPEAT.md) to the omitted family. Keep all 16 prompt variants and all three numbered decisions together when assigning a case to a fold. Each fit thus has 72 training cases and 3,456 decision fields. Each test fold has 24 cases and 1,152 fields per writer.

The target is one if the numbered decision matches the mechanically computed key and zero otherwise. The main study's parsing rule gives an unresolved assignment zero. Receipt correctness and response style earn no credit. Neither draw contributes text features, and no second-draw outcome enters a fit. Each fitted model needs the solution key and the writer's previous performance on other families. This tests transfer with that information available.

## Predictors

A field is one decision in one arm of one case. Define v as the indicator that the input for this field was disclosed. The six other design variables are the receipt disclosure indicator, three position indicators, the indicator that B is correct and the number of disclosed inputs among the other two decisions. The 13 design columns comprise v, those six variables and each of their six products with v. We retain all three position indicators to treat the positions symmetrically under regularization.

The [fixed-answer scores](METRICS.md) use Qwen3 0.6B Q4_K_M and reference arm 0000. Let B and C denote reference and arm losses in nats for the four lines of the same correct answer. Define the pooled ratio R = 1 − sum(C) / sum(B), including the receipt. Define the signed gain for field i as G_i = 1 − C_i / B_i. This is the individual term in graded H_TR, before weighting. Neither R nor G_i uses a hosted response. Unsupported features fail the replay.

| Method | Field prediction or fitted columns |
|---|---|
| `solver` | 0.5 + 0.5 v with no fit |
| `design` | The 13 design columns |
| `design_raw` | Design and R, shared by all three fields in an arm |
| `design_unit` | Design and G_i for the field |
| `design_both` | Design, R and G_i |

The two score features enter additively. The main incremental comparison is `design_both_over_design_raw`. It asks whether the decision-specific term adds value conditional on the pooled score. The complementary comparison, `design_both_over_design_unit`, checks whether the pooled feature adds anything conditional on the decision-specific term. These are comparisons between learned predictors. Any advantage applies to this feature set, learning rule and target.

## Estimation

Form the interaction columns before standardization. Center every column at its training mean and divide by its training population standard deviation. A constant training column maps to zero in both partitions. Reuse the same training transformation in the held-out family. For each writer and feature set solve

    minimize  mean_rows[(y − a − z · b)^2] + 0.05 sum_j b_j^2.

Here z is the standardized feature vector. The intercept a is unpenalized and equals the training mean of y. We use Cholesky factorization of the standardized Gram matrix divided by the training row count with 0.05 added to its diagonal. The positive penalty handles dependencies among position and interaction columns. There is no tuning on any test family. Clamp each fitted field prediction to [0,1] before scoring.

## Outcomes

* **Field Brier score** averages squared error on all 18,432 held-out binary decisions across 96 cases, four writers, 16 arms and three positions. Lower is better. Each field appears once, independent of reader weights.
* **Primary ranking credit** uses the same 24 equal-count disclosure pairs and six reader rotations per case as the main study. For each reader, sum the three predicted correctness probabilities with weights w_i/6. Predict a direction only if the absolute rating difference strictly exceeds 0.02. Compare with the exact direction of weighted correctness on draw two. Award 1 for agreement, 0 for opposition and 0.5 for any tie. Higher is better. The solver's rating is a common 0.5 plus the main study's disclosed-weight prior, so its ranking is identical. There are 55,296 writer-pair-reader comparisons.

The `overall`, `by_family` and `by_writer` tables include both scores and tie fractions. For any `A_over_B` contrast, `brier_reduction` is B's error minus A's error and `primary_increase` is A's credit minus B's credit. Positive is favorable for A in both columns. Small probability changes can improve squared error without changing any pairwise directions.

The four folds share training cases. Multiple fields and reader rotations reuse replies. We report descriptive results by family without treating the folds or fields as independent replicates. The models, generators and test families are fixed, and the provider gives no guarantee of independent draws. This analysis cannot establish authorship shares or identify causal contributions.

## Reproduction

From the study directory, run `python3 -B -S -m unittest -v test_transfer` with Python 3.12. The tests use synthetic outcomes, including opposing writer patterns and situations where only one likelihood feature carries the signal. They check training exclusions, the penalty scale, the intercept, the treatment of constant columns, clamping, scoring and alignment. To replay the saved panels, set `EXECUTABLE_ARCHIVE` to the study archive and run `python3 -B -S transfer.py`. It reads the two verified draws and the verified Qwen3 fixed trace through the same loaders as the other analyses and prints aggregate JSON.
