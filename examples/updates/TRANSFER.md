# A fresh test of behavior prediction

This follow-up was designed **after** the 160-pair estimates, which are now development data. We observed that tightening the upper bound for an unreported token rescued many Terra scores. We also saw that simply predicting zero could beat the original hybrid. Use a new set of cases to test the following fixed rule. Do not select a forecast using outcomes from this set.

## Fixed before new requests

Use six new templates, 12 pairs each. Three change a policy fact (pass exceptions, exchanging cards, stamp priority). Three involve arithmetic (packing, discounts, meeting attendance). Each request sees one record. Each pair has one common incomplete record and two updates with opposite rule outcomes. The writer must choose without seeing the proposed destination. As in [the first study](PLAN.md), obtain K/V probabilities, separate J/R answers and the two strong reviews (Sol guide 0, Astra guide 1). The label orders are reversed within both tasks. Use the same API settings. Check the first completed response per index in this [shuffled schedule](transfer.py).

Schedule SHA-256 over compact JSON is `eca78f6c80f2972c3727e326a9bdcdc1a0544d89d44f16404ce544489ffbcffc`.

The primary forecast is the change in mean clipped probability obtained with **both** the top-list cutoff and the remaining mass bound. When a target is absent, its probability is at most the mass outside the observed alternative, allowing 0.000001 log units for rounding. Use the 1% floor only if one of these two bounds is at most 1%. Other missing forecasts predict no change. This is a numerical refinement of the same decision probe. Its change equals the probability shift decoded from the base surprisal and decision H_TR.

Measure absolute error against the change in mean J/R choices. Score invalid answers as 0.5. Average equally over both updates and both writers, then over records. Compare with the original mean support vote change **and** zero change. Require a positive lower endpoint for both gains to claim a predictive advantage over those two baselines. Use the first study's paired bootstrap with 10,000 draws of 12 whole records within each fixed family, seed 90417. Report the central 95% interval for each gain. These are two comparisons on the same data.

Also report hard choices from the same probe requests, the original cutoff, the evidence review alone shrunk by half, Astra alone and an equal mixture of review and refined probe. For a stronger reviewer-only control, fit ordinary least squares with intercept for each writer on the original 160 pairs using the individual Sol and Astra support changes. Code support as 1, contradiction as 0 and all other verdicts as 0.5. Compare adding the refined probability shift and adding the hard-choice shift separately. Clip fitted predictions to [−1, 1]. No tuning on the new records. Report MAE by writer and family. Report factual complete-pair accuracy separately, without any claim of factual superiority.

These tasks share the two destinations, writing prompts, model family and decision format with the development data. No claims of cross-provider transfer or attribution of free writing follow.
