# How much can a few responses from the same writer predict?

This **post-hoc behavioral comparison** asks how much information about a writer's second responses is already present in a small subset of its first responses. It uses the same 96 cases and primary pairs as the [decision study](PLAN.md). It requires answer keys to score decisions and, except for the solver, access to the target writer. The [fixed-answer H_TR scores](METRICS.md) use a separate evaluator's likelihoods. These approaches have different information and computation requirements.

## What each method can see

An arm ID has three disclosure bits followed by a receipt bit. For example, 0101 discloses only the second order's input and specifies the receipt. The 12 relevant arms disclose one or two inputs with either receipt setting. The task solution remains the same in every arm.

Use the [first response](REPEAT.md) of the **same writer on the same case** for each permitted arm. Score the three decisions as correct or incorrect under the mechanical key. A missing or ambiguous numbered decision earns zero. The receipt never directly earns credit. For each candidate arm, predict a vector of three correctness indicators as follows.

| Predictor | Calls per writer and case | First-draw arms | Construction |
|---|---:|---|---|
| `solver_prior` | 0 | None | Predict correctness probability 1 for a disclosed field and 1/2 for a hidden field. |
| `hidden` | 1 | 0000 | Retain the observed correctness of hidden fields. Set every disclosed field to correct. |
| `endpoints` | 2 | 0000, 1110 | Copy a hidden field's correctness from 0000 and a disclosed field's correctness from 1110. |
| `hidden_matched` | 2 | 0000, 0001 | Use the all-hidden response with the candidate's receipt bit and assume perfect disclosed decisions. |
| `endpoints_matched` | 4 | 0000, 0001, 1110, 1111 | Copy from the hidden or disclosed endpoint with the candidate's receipt bit. |
| `other_receipt` | 12 | All relevant arms | Use the same disclosure mask with the opposite receipt bit. |
| `full` | 12 | All relevant arms | Use the corresponding first-draw arm exactly. |

A call here means one response for all three decisions. Budgets count distinct first-draw responses needed to score **all** primary pairs under all readers. The two 12-call methods read identical sets of responses and assign them to the candidates differently. Their paired difference isolates matching the receipt setting within this comparison. The 1, 2, 4 and 12 call budgets would need 384, 768, 1,536 and 4,608 responses across 96 cases and four writers, respectively. The analysis reuses archived calls. Evaluation responses and key construction are outside these budgets.

One hidden probe identifies where this writer had room to improve. Under `hidden`, disclosing a field has predicted gain one if it was initially wrong and zero otherwise. Under `endpoints`, a disclosure can also have negative predicted gain. Both rules assume an individual field's behavior at the endpoints transfers to mixed masks. Other disclosures, formatting and response variability can break that assumption.

## Fixed targets, two ways to rank

For each of the 24 primary arm pairs and six reader permutations w of (3,2,1), the target is the sign of the weighted correctness difference on the **second draw**. We vary only the predictor's ranking.

* `weighted` uses w to compare predicted correctness vectors.
* `unweighted` uses (1,1,1) for every reader. The target still uses w.

The solver can be ranked using the three disclosure bits alone. Twice each predicted probability minus one is its disclosure bit, so the ordering is unchanged. All directions use exact integer point differences. For behavioral probes the smallest nonzero normalized difference is 1/6 with role weights or 1/3 with equal weights. For the solver it is 1/12 or 1/6, respectively. All exceed the primary 0.02 margin. The unweighted solver always ties because each pair discloses the same number of inputs.

Award 1 for agreement, 0 for disagreement and 1/2 whenever either side ties, including double ties. The weighted `full` score equals first-versus-second directional agreement under this half-credit rule. It can be less than one even if the two draws match perfectly, because tied decisions receive half credit. It is an estimate of repeatability on the saved responses. A predictor averaging out first-draw variability can outperform it.

## When can priorities matter for an endpoint rule?

Every primary pair exchanges one disclosed field i for a different field j. If the same endpoint vectors are used on both sides, all other terms cancel. Write Δ_i for disclosed minus hidden correctness at field i. The one-call rule sets disclosed correctness to one. The weighted predicted point difference is w_i Δ_i − w_j Δ_j, while the corresponding unweighted difference is Δ_i − Δ_j.

Each Δ is −1, 0 or 1. Unequal values have the same ordering after multiplication by any positive weights. Two zeros stay tied. Hence a change in direction occurs **exactly when the two gains are equal and nonzero**. Distinct reader weights then break the unweighted tie. For the one-call rule, this requires the writer to have initially missed both exchanged fields. The identity applies to `hidden` and `endpoints` throughout, and to their receipt-matched alternatives when the candidates have the same receipt bit. Mixed receipt settings can also change the common fields for those alternatives.

## Interpreting the tables

Each method has 96 × 4 × 24 × 6 = 55,296 writer-pair-reader comparisons. The 12 receipt-matched pairs and 12 mixed pairs split the denominator evenly. `overall`, `by_family` and `by_writer` report credit and tie counts. In each table, `same_receipt` and `mixed_receipt` refer to the two **candidate prompts**, independently of the probe's own matching rule.

* `weighted_minus_unweighted` asks what access to the reader's priorities adds at an identical call budget.
* `weighted_minus_solver` and `unweighted_minus_solver` compare each probe with the solver using the same predictor weights. The unweighted comparison is against 1/2.
* `probe_changes` gives selected additional paired differences. In every contrast a positive value favors the first method named.

Compute each paired difference within case and average over its four writers, 24 pairs and six reader rotations. Resample the 96 whole cases within the four fixed families using the main study's 5,000 paired draws. The 95% percentile intervals and leave-one-family ranges describe case variation conditional on the saved calls. The two requests for a prompt may be correlated. The intervals do not capture new response draws or provider drift. Multiple post-hoc contrasts are descriptive. The role comparison measures the utility of reader-specific priorities on this task, with no inference about authorship shares.

## Reproduction

Run `python3 -B -S -m unittest -v test_probe_value` in the study directory. Synthetic fixtures check the exact arm access budget, first-draw copying, role direction, receipt effects, exact solver equivalence and independently reconstructed bootstrap endpoints. To replay existing responses set `EXECUTABLE_ARCHIVE` to the study archive and run `python3 -B -S probe_value.py`. No model execution is needed.
