# When can a change of reader reverse a ranking?

The three-decision benchmark gives one exact test for the value of grading. If two replies get the same number of decisions right but differ in **which** decisions are correct, changing the reader can reverse the preferred reply. On every such pair, a method that returns the same ranking to all six readers earns exactly half credit. This holds even if it already knows the observed outcomes. A role-aware method can earn up to one.

## Setup

Write x and y for the left and right replies' three correctness indicators in decision order. Each is 1 for a correct action and 0 otherwise, following the [outcome rules](PLAN.md). These are correctness bits, not chosen letters. A reader assigns a permutation w of (3,2,1). Its reward for x is the scalar product w·x divided by six. A decorative receipt earns no points. For each of the six readers define

    t_w = sign(w·(x−y))
    p_w = predicted direction at the specified score margin.

Positive means the left reply wins. Tied targets, tied predictions and unavailable scores receive half credit, including a double tie. With unavailable predictions coded as zero for scoring only, utility averaged across the six readers is

    U = 1/2 + sum_w p_w t_w / 12.

The computation never substitutes a solver label for a missing model prediction. In the main benchmark the same responses and reader weights are used on both sides of every method comparison.

## Exact limits

Let n₊, n₋ and n₀ count the positive, negative and tied target directions. If one common direction must be used for every reader, the best attainable utility for this pair is

    U_shared = 1/2 + |n₊ − n₋| / 12.

Allowing separate directions gives

    U_role = 1/2 + (n₊ + n₋) / 12
    U_role − U_shared = min(n₊, n₋) / 6.

The first maximum follows by choosing a common sign to agree with the majority. The second follows by agreeing with each strict target. Both are hindsight limits computed on realized answers. They do not measure predictive accuracy on a new task.

| Class | Description | Number of ordered bit pairs | Strict directions and ties | Shared limit | Role-specific limit |
|---|---|---:|---|---:|---:|
| `identical` | Same correctness vector | 8 | Six ties | 1/2 | 1/2 |
| `dominance` | One reply strictly gains at least one field and loses none | 38 | Six in one direction | 1 | 1 |
| `swap` | One gained, one lost, one unchanged | 12 | Three each way | 1/2 | 1 |
| `two_vs_one` | Two gains and one loss, or the reverse | 6 | Four in one direction, two ties | 5/6 | 5/6 |

These 64 possibilities are an exhaustive registry. The class sizes do not imply a distribution over actual responses. Dominance is immediate from positive weights. In a swap, exchanging the two affected weights reverses the preferred reply. In a two-versus-one comparison, the two fields together have at least the weight of the single opposing field. Exactly two rotations assign weight 3 to the opposing field and split 2 and 1 between the others. Those rotations tie.

It follows that one transitive ranking by **observed number of correct decisions** attains every shared limit simultaneously. Ties in that ranking occur for swaps and identical vectors. Either common direction or a tie earns half credit in both cases. Weighted accuracy attains the separate limits simultaneously. Hence, with all six roles equally weighted, the attainable panel difference is exactly half the observed swap fraction. The result requires these weights and tie convention. It need not carry over to a reader who assigns one field more weight than the other two combined.

## What a graded score needs to do on a swap

Let the left reply gain field i, lose field j, and match field k. For each substantive unit define a_l as the **left minus right** difference of the fixed-answer unit gains 1 − C_l/B_l. With a common stable reference this equals (C_right,l − C_left,l)/B_l. It concerns the same stipulated target text under two different instructions. The observed correctness vectors are used only for the retrospective evaluation.

With stable support, the [graded H_TR](METRICS.md) score difference is w·a/6. Fix the weight s on unchanged field k. Call the other weights h and l with h greater than l. There are two readers, one giving h to field i, the other giving h to j. Their score differences are M + D and M − D, where

    M = ((6−s)(a_i + a_j) + 2s a_k) / 12
    D = (h−l)(a_i − a_j) / 12.

At score margin τ, a strict correct reversal occurs precisely when D exceeds |M| + τ. A strict wrong reversal occurs when −D exceeds |M| + τ. Exact equality at the margin gives a tied prediction on at least one side. Even a correct ordering of the two affected unit gains may yield no reversal if the third field or the common shift dominates.

For example, take x=(1,0,0), y=(0,1,0) and a=(0.3,−0.3,0). All three reader exchanges give correct strict reversals at τ=0.02, so utility is one. Changing a to (0.3,−0.3,3) keeps the ordering of the affected gains yet makes every reader prefer the left reply. Utility drops to one half.

For a swap, let p₊ and p₋ denote predictions in the paired roles where the left reply wins and loses respectively. Each of the three exchanges adds (p₊−p₋)/12 to the pair's utility above one half. Full correct reversals contribute 2/12, partial correct movements involving a tie contribute 1/12, and incorrect movements subtract the corresponding amount. Constant predictions contribute zero. Because thresholding is monotone, all three movements of the full-support graded score have the sign of a_i−a_j or are zero. A wrong ordering cannot outperform half credit on that swap. This identity is specific to the linear weighted-unit score. It does not establish that the evaluator's unit gains recover the hosted writer's changes.

## Reporting and verification

Run the following from the study directory for the exhaustive checks.

```sh
python3 -B -S test_roles.py
```

`roles.registry()` returns the full set of ordered correctness pairs and their exact directions. For each observed pair call `roles.pair(left, right, signs)` **once** with six predictions in `roles.ROLES` order, which is Python's permutations of (3,2,1). Pass zero for a deliberate tie and `None` for an unavailable score. The latter is counted separately. The optional `graded_exchanges` diagnostic evaluates the midpoint and half-shift identity for a swap. Use the actual score differences to classify predictions when rounding near a threshold matters.

`roles.summarize(records)` reports realized utility, both hindsight limits, their gap, utility above the shared limit, tie counts and conditional results by class. `varying_fraction` includes both swaps and cases where some readers tie while others have a strict preference. `swap_fraction` counts only strict reversals. `swap_utility` is null for a panel without swaps. `swap_exchanges` counts the five possible prediction movements. In that diagnostic an unavailable score behaves like a tie, so inspect availability separately.

The tests examine all 64 target pairs and all 729 vectors of predicted directions per pair. They also check the graded identity against direct score evaluations for each distinct swap pattern. Conditioning on observed swaps is a mechanism check on the existing panel. Always give the total pair count and the swap count. Repeated roles and comparisons sharing a response are dependent. The ceiling constrains a common direction on this particular objective and makes no claim about authorship or ownership.
