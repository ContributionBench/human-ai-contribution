# Does a better model of the decision improve transfer?

This exploratory study uses Qwen3 0.6B Q4_K_M on the [same prompts](PLAN.md) as the fixed-answer comparison. It separates uncertainty over choices from the likelihood of printing a canonical line. There are two evaluations against separately generated replies and two mathematical checks on a specified sampling policy.

## Four targets

| Key | Quantity compared between disclosures | Interpretation |
|---|---|---|
| `hosted` | Realized weighted correctness for each of four hosted writers | Cross-model transfer on the saved calls |
| `local` | Realized weighted correctness on the [unrestricted greedy run](GREEDY.md) | Same checkpoint, free response syntax |
| `expected` | Expected weighted correctness of one constrained decoder | Ordering expected points under a known policy |
| `draws` | Distribution of the point difference from two independent constrained decodes | Expected agreement with a single sampled pair |

The first two targets use the main study's numbered-action parser. The last two use exact enumeration of archived branch probabilities up to rounding and floating-point arithmetic. They involve no sampled replies, human choices or new model calls. They describe one explicitly constrained policy. Neither can supply independent evidence of transfer.

## The policy

The [recording protocol](FORK_SCORING.md) fixes each line number and the newlines. It allows exactly the two tokens `=A` and `=B` at the action position. The seven possible preceding action histories are the empty history, A, B, AA, AB, BA and BB. At each history h, normalize the two full-vocabulary probabilities by **their own sum**. This defines q(t | h). The procedure stops after the third action, with no receipt output. The receipt instruction remains part of the input.

For a triple s of actions the joint probability is

    P(s) = q(s1 | empty) q(s2 | s1) q(s3 | s1,s2).

Every earlier choice affects later probabilities. Enumerating all eight triples accounts for these dependencies. Whole-answer likelihoods would also weight fixed punctuation and mass outside A/B. Those factors are absent from this decoder.

Let c(s) be the three correctness indicators and let w permute (3,2,1). A response earns points r(s) = w · c(s), between zero and six. The marginal probability m_i of a correct action sums P(s) over triples with c_i(s) = 1. By linearity,

    E[r(s)/6] = sum_i w_i m_i / 6.

The `marginal` predictor is exactly this expression. Its zero-margin score against `expected` must attain the tie-adjusted ceiling by construction. At the default margin a small correct difference can receive half credit.

For `draws`, group the eight outcome masses by points. For a left and right arm let p+ be the probability of a strict left win and p- that of a strict right win under the product of these two distributions. A signed prediction d in {-1,0,1} earns expected credit

    1/2 + d (p+ − p-) / 2.

This integrates all 64 cross-arm pairs and gives ties half credit. The independence assumption applies **between arms**. The orders within an answer retain the full autoregressive joint law. A left arm yielding six points 40% of the time and zero otherwise has higher expected points than a right arm always earning one, yet wins only 40% of their draws. Thus ranking means need not optimize expected pairwise credit.

## Predictors

The [fixed-answer definitions](METRICS.md) supply the nine methods in `forks.FIXED`, including the pooled ratio, graded H_TR, a full-line probability change and the solver controls. The following alternatives use the same correct action labels and reader weights.

| Predictor | Per-action quantity |
|---|---|
| `choice_token` | Full-vocabulary probability of the correct choice token, given the correct earlier letters and forced syntax |
| `truth_prefix` | Locally normalized correct-choice probability at the same teacher-forced history |
| `marginal` | Probability of being correct after integrating every possible earlier choice under q |
| `fork_greedy` | Correctness when recursively taking the more probable allowed action at each visited history, choosing A on exact equality |

Each score averages the three quantities with weights w_i/6. Subtracting the common 0000 reference from both arms would leave the direction unchanged. The first two predictors supply earlier correct actions even where a prompt withholds the corresponding inputs. Only the last two follow their own earlier choices. The full-line `graded_probability` also scores assignment keys and delimiters.

For each of the first three rows a second predictor appends `_htr`. Transform each probability p into the loss -log p, then apply the standard graded mean of fractional loss reductions from arm 0000 with its original support guards. With `marginal_htr` these are marginal event losses. Their sum generally differs from the joint loss of the true triple. This comparison holds the branch definition fixed while changing the aggregation. A zero probability is treated as an infinite loss.

## Reporting and checks

We retain the 24 equal-count disclosure pairs and six reader rotations per case. Predictions use the main study's strict absolute margin of 0.02 and a second calculation at zero. These margins use binary64 score differences and have different practical effects across scales. Missing scores and any ties receive half credit. The resulting 13,824 predictions per method against 96 cases give 55,296 hosted comparisons and 13,824 for each other target. Reusing a response under different readers adds no independent cases.

* `primary`, `zero_margin` and `by_writer` report pairwise credit. The latter uses the primary margin. Its synthetic entries `mean` and `independent` identify policies.
* `oracle` averages the best direction available separately for each target, reader and pair. For observed answers and expected points this is one minus half the target tie fraction. For draws it is the mean of (1 + |p+ − p-|)/2. It is an upper bound using outcome information.
* `htr_minus` subtracts each comparator's primary credit from fixed-answer graded H_TR within case. Resampling preserves each case and its pairings within the four families. The percentile ranges describe variation across these cases conditional on the saved scores and responses. These contrasts are exploratory.
* `diagnostics` records prediction ties and omissions once per arm pair and reader. It reports the mean absolute probability changes when normalizing and integrating histories, the mean and minimum allowed mass over all seven histories weighted equally, and agreement between the two greedy policies. The count of equal letters excludes unresolved local choices. Both scheduled and resolved denominators are provided. True-path log-probability drift compares the new fork run with the original fixed trace, before normalization.

Run `python3 -B -S -m unittest -v test_forks` from this directory for synthetic checks. For the saved-data replay set `EXECUTABLE_ARCHIVE` to the study archive and run `python3 -B -S forks.py`. This verifies member digests, reconstructs the fork batch plan, checks archived probabilities against all seven histories and compares the computed receipt with the public one. The emitted JSON contains aggregates only.

## Post-hoc constrained greedy check

The unrestricted greedy run yielded no readable action fields. To learn what a rigid A/B interface would produce, we additionally followed the more probable admissible token at each reached fork, selecting A for an exact tie. The next choice uses this generated prefix. The separate fixed-answer trace supplies the likelihood predictors. No predictor derived from the same fork probabilities competes against this constructed target. All three letters are forced into the specified format, so treat this as a decoder sensitivity check. The primary outcome remains the four hosted generators.
