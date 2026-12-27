# Can a reviewer catch up by learning earlier tasks?

The [primary test](PLAN.md) converts a factual vote directly to a probability. That can overstate model reliability on hard decisions. This secondary analysis gives the reviewers a stronger baseline by learning from held-out choice rates on seven families before predicting the eighth. It uses the same 160 pairs in eight folds. The analysis was added during collection, before computing the primary estimates. This is an exploratory robustness check.

Fit a separate linear regression for each writer with fixed ridge penalty 1 on raw features, an unpenalized intercept and predictions clipped to [−1, 1]. The target is the change in the writer's observed choice rate using the two J/R mappings. Fit both branches together on training families only. Each row at prediction time sees only its reference and its own update. Never fit on either branch of the test family. No threshold search or use of its answer keys.

Start with all eight individual reviewer guides. For each, include the before and after support indicators, contradiction indicators, and indicators for unresolved or invalid votes. Untraced is the remaining category. Compare adding each of the following signals separately.

- Average hard K/V choices before and after.
- Before and after token probabilities averaged over both labels.
- A bounded relative reduction in surprisal, (B − C)/(B + C). This equals H_TR divided by (2 − H_TR) and reverses sign if the records swap.
- The token probabilities and the bounded reduction together.

Use the original token cutoff. Missing probability pairs take a neutral 0.5 before and after, a bounded reduction of zero and an availability flag for each probability-based fit. Report mean absolute error averaged over both writers and branches per case, then over cases. This tests predictive information after calibration. The reduction is a deterministic transformation of the probabilities. Any improvement over using those probabilities alone concerns the form of the regression.

Run `python -B -S -m examples.updates.calibration`. The folds overlap in their training data. The eight family results are descriptive, without an independent fold significance test.
