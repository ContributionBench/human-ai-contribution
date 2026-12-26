# What changes when the same losses receive different weights?

The decision study uses one fixed four-line candidate reply per case. The first three lines are correct decisions. The final line is a receipt. The receipt carries no points in the downstream decision program, even when the instruction specifies the exact digits. All six permutations of (3, 2, 1) define different readers of the **same replies**. The model never sees those weights.

## Inputs and reference

For unit i let B_i be the sum of negative log probabilities in nats under the matched reference 0000, and C_i the corresponding sum under an intervention. The reference withholds all three values and the receipt. It permits guessing and supplying arbitrary digits. The reference still contains the common task instructions. The intervention supplies information about a subset of orders and may specify the receipt.

Score the same nonterminal target token sequence with the original output prefix at every position. Each token loss is counted once. The first three unit strings include the printed assignment key, value and following newline. The receipt line includes its key and digits. Its classification is `meaningful_presentation`, consistent with an explicitly requested tag in the archived controls. Keeping all four units in the uniform comparison makes its sensitivity to receipt copying visible. A mask changes which losses enter the arithmetic. It leaves the observed prefix intact.

Use `metrics.predict(base, conditioned, weights, reveal)` with two four-element loss vectors, a permutation of three integer weights and the first three bits of the arm ID. For example, a value reveal of "010" discloses only the second value, regardless of whether the receipt is supplied. The result maps method names to signed numbers or `None` for unsupported scores. The function does not read generated prose, API responses or participant data.

## Two aggregation rules

Let s be the three decision weights followed by 0. Let m select grades at least 1.5 and p select every strictly positive grade. Under grades 3, 2 and 1, **m drops one scored decision**, while p keeps all three. For a nonnegative weight vector w, the two rules are

    R(w) = 1 − sum(w_i C_i) / sum(w_i B_i)
    A(w) = sum(w_i (1 − C_i/B_i)) / sum(w_i).

The sums run over retained units. On common stable support R(w) is a weighted mean of the same unit gains with weights w_i B_i. A(w) assigns the unit budgets directly. They coincide when all selected baseline losses are equal. Signed gains can be negative and are never clipped.

| Method | Definition | What it tests |
|---|---|---|
| `raw_full` | R(1) over all tokens, with no unit threshold | Full fixed-output ratio in the Xie form |
| `raw_common` | R(1) on stable units | Effect of screening unstable baselines |
| `masked_raw` | R(m) | Archived binary mask with pooled losses |
| `uniform_semantic` | A(1) | Four lines with equal budgets |
| `binary_htr` | A(m) | Equal budgets for grades 3 and 2 |
| `graded_htr` | A(s) | Prescribed task budgets for all three decisions |
| `graded_information` | R(s) | The same task weights multiplied by baseline information |
| `graded_on_binary_support` | A(s times m) | Grade weighting holding the archived binary mask fixed |
| `positive_support_raw` | R(p) | Remove only the receipt and pool the decision losses |
| `positive_support_equal` | A(p) | Same three decisions as the graded score with equal budgets |

The first eight definitions follow the original scoring convention implemented in [metrics.py](metrics.py). `raw_full` divides by total baseline loss and needs finite losses and a positive total. For the screened rules B_i must be finite and strictly greater than 10⁻⁸ nats. Require at least 99% of intended information mass for R or intended task mass for A. A nonfinite conditional loss with positive pre-screening mass invalidates the corresponding score. Nonfinite baseline information on a weighted unit invalidates a pooled ratio. The fixed-answer scores do not estimate a percentage of authorship.

## Controls

* `solver_prior` sums revealed decision weights and divides by 12. It assumes an unaided chance of one half, perfect solution of every disclosed order, and unchanged choices on the rest. It gives the anticipated utility gain under those assumptions. It has access to the mask and reader, with no likelihood data.
* `count` counts disclosed numeric inputs and `tie` always returns zero. On the primary pairs these two rules always tie. A disclosure of the grade-3 input alone and one of both lower grades also tie under `solver_prior`.
* `graded_probability` averages exp(−C_i) − exp(−B_i) with weights s_i/6 across the decisions. These probabilities refer to exact token continuations under the fixed prefix. They include the printed key and delimiter. They are sensitive to formatting even if a different spelling would parse to the same action.
* `solver_headroom` sums s_i (1 − exp(−B_i))/6 over disclosed decisions. It treats a disclosure as making the exact continuation certain, using a local evaluator's baseline probability as the starting point. This is an optimistic heuristic. Neither probability control estimates a hosted writer's marginal action probability.

## Interpretation checks

Comparing `graded_htr` with `positive_support_equal` isolates the contribution of graded budgets at equal support. Comparing it with `graded_information` changes aggregation at fixed grades. Comparing only with `raw_full` combines filtering, aggregation and grade assignment. A gain against raw alone cannot establish a benefit from grading.

With stable support, each decision occupies each grade twice across six rotations. Averaging `graded_htr`, `binary_htr` or `graded_on_binary_support` **scores** over all rotations therefore gives `positive_support_equal`. Rank the interventions separately for each reader, then average the utilities. Reusing observations across rotations creates no new cases. The [analysis plan](PLAN.md) specifies the paired evaluation. A fixed nonzero tie margin has different effects on differently scaled predictors, so compare the zero-margin results and the rates of ties.

The receipt is a negative control for the reward definition. A receipt instruction can still affect actual decisions through context or formatting. The scores use fixed correct continuations while the outcome is computed on separately returned answers. A successful transfer would be specific to the chosen reader, tasks, models and baseline.

## Verification

Run `python3 -B -S test_metrics.py` from this directory. The tests compare estimates with an independent reference calculation, including small baseline masses, nonfinite values, large losses and all reader rotations. They cover receipt-only changes, dropping a grade, signed information gains and the probability transformations. The [independent replay](../replication/) also checks the primary results against saved numerical observations.
