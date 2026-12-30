# How to read a field attribution

A **field** is an optional part of the prompt. A **unit** is a part of the answer you can score. The first bit of a mask controls the first field. For example, `10` includes the first field and omits the second. Keep the common instructions, answer format and scoring rule fixed across masks.

## Work through two fields

Suppose a model must choose a plan and copy a dispatch code. Only the plan earns points. These invented losses in nats make the arithmetic easy to check.

```python
from contributionbench import analyze, plan

fields = ["quantity", "dispatch"]
units = {"plan": 3, "code": 0}
losses = {"00": [4, 16], "10": [2, 16], "01": [4, 0], "11": [1, 0]}

masks = plan(len(fields), unit_count=len(units), method="exact")
assert masks == ["00", "11", "01", "10"]
result = analyze(fields, units, losses.__getitem__, mode="loss", method="exact")
assert result["weighted"] == 0.75
assert result["pooled"] == 0.95
```

The loss on the plan falls from 4 to 1, giving a weighted gain of 3/4. The whole answer goes from 20 to 1, giving a pooled gain of 19/20. Much of that improvement comes from copying the code.

| Field | Weighted leave-one-out | Weighted exact Shapley | Pooled exact Shapley |
| --- | ---: | ---: | ---: |
| Quantity | 0.750 | 0.625 | 0.125 |
| Dispatch | 0.250 | 0.125 | 0.825 |

Revealing the dispatch code alone leaves the plan loss at 4. Adding it after the quantity reduces that loss from 2 to 1. Relative to the common baseline of 4, these two effects are 0 and 0.25. Their average gives the exact weighted attribution of 0.125. A zero-weight answer unit can still correspond to a field that changes other units.

## Choose a measurement

Supply `analyze` with an ordered list of field IDs, an insertion-ordered dictionary of unit weights and a function `evaluate(mask)` that returns one number per unit in dictionary order. Each distinct mask is evaluated once. The function receives the mask string. To receive a rendered prompt instead, use `audit` with a `Case`.

**Loss mode** scores one fixed answer. For each unit, sum the negative natural log probabilities of its target tokens using the same preceding answer tokens under every mask. Let B be the unit loss with all fields omitted and C the loss with a given subset present.

- The signed unit gain is `1 - C/B`. Negative values mean the unit became harder to predict.
- A unit with `B <= 1e-8` has a null gain. Coverage is the fraction of the original weight on retained units. The weighted score (H_TR) is their weighted mean, renormalized by retained weight. Below 99% coverage it is null.
- The pooled score is `1 - sum(C)/sum(B)` over **all** units, including zero-weight and screened units. It is null when total baseline loss is zero.

**Utility mode** measures observed outcomes. Supply a score from 0 to 1 per unit, including booleans for pass or fail. Each gain equals the observed score minus the all-omitted score. Coverage is 1. The weighted result is the weighted mean of gains. The pooled result is their simple mean, including zero-weight units.

The result records the original `baseline` and `full` vectors. Its `gains`, `weighted` and `pooled` compare full disclosure with the reference. Each row of `attributions` reports the field effect on those same scales. Null means unavailable. A measured tie is zero. Ratios outside the finite float range are returned as null.

## Choose an attribution method

| Method | Question | Distinct mask budget for n fields |
| --- | --- | --- |
| `loo` (default) | How much does the score change when this field is added last? | n + 2, or 2 for one field |
| `exact` | What is the average change from adding this field across every field order? | 2 to the power n |
| `sample` | What is that average over sampled field orders? | At most the smaller of the exact count and 2 + samples × (n − 1) |

The baseline stays fixed when taking differences. Leave-one-out effects can double count shared benefits or miss interchangeable fields. For either Shapley method, the effects sum to the full gain up to rounding wherever all values are available. Each sampled order begins with no fields and ends with all fields. Repeated steps retain their frequency even though the engine reuses evaluations.

### How much does sampling matter?

Sampling defaults to 128 orders and seed 42. When the sampled plan covers **every subset**, the engine uses exact Shapley weights on those same observations. The callback order and number of calls stay unchanged. The result records `method="exact"`, `requested_method="sample"`, `samples` and `seed`. This removes order sampling error. A single observation of a stochastic model can still be noisy.

Starting in v0.4.3, negative seeds use their unsigned 64-bit representation. Positive seeds and zero retain their previous sequences. Earlier releases sampled the same orders for positive and negative seeds of equal magnitude. To reproduce an earlier negative-seed plan, use its absolute value. For the minimum signed seed, −2⁶³, use that same negative value.

With partial coverage, each field has a `permutation_se` object with `weighted` and `pooled` standard errors. For each order, take the score after adding the field minus the score just before it. The standard error is the sample standard deviation of those differences divided by the square root of the number of orders. The engine aggregates units before taking differences so the calculation accounts for their covariance. A missing field score, including one outside the finite float range, or fewer than two orders gives `null`. The report shows these errors for the original priorities and control only.

An observed SE of zero means the sampled differences were identical. Unseen orders can still differ. These errors describe order sampling with the model responses held fixed. They exclude variation across generations, prompts, models and grading rules. For stochastic systems, repeat the entire comparison with independent generations. Report that variation separately and record the evaluator, decoding settings, field order, weights and seed.

### Check whether the field boundaries matter

Suppose a decision succeeds only when **all three** fields A, B and C appear. Each is equally likely to be added last, so each receives 1/3 of the exact gain. Group A and B into a single field and the two remaining players, AB and C, now receive 1/2 each. The prompt text can stay identical while the allocation changes.

Choose the smallest meaningful edits before looking at the rankings. If a conclusion matters, repeat the audit with another plausible grouping and reference prompt. Report any ranking reversals. These effects cannot establish a person's share of authorship.

## Check costs before running

Pass the same options and `unit_count=len(units)` to `plan` to check the budget before calling a model. The default `max_evals=512` allows exact attribution for up to nine fields. The largest permitted budget is 65,536 evaluations. Plans that exceed the budget raise `ValueError` before evaluation.

- Use 1 to 128 unique field IDs and 1 to 4,096 unit IDs. Each ID must match `[A-Za-z0-9_][A-Za-z0-9_.-]{0,63}`. Weights must be finite and nonnegative with a positive total.
- Use finite, nonnegative losses. Invalid inputs are rejected even on a zero-weight unit. A sampled run needs a positive integer sample count and a signed 64-bit integer seed.
- Integer losses and weights must convert exactly to the floating-point values used in reports. An integer such as 9,007,199,254,740,993 would silently round down and is rejected. The CLI also rejects a `select --min-score` threshold whose decimal value would change during conversion, such as `0.50000000000000001`.
- The engine allows up to 1,048,576 mask-unit values, 1,000,000 sampled field additions and 16,777,216 unit comparisons. The last count is the number of field additions times the number of units. Exact attribution uses n × 2ⁿ⁻¹ additions.

See the [local scoring guide](local-models.md) for token boundaries and the [research scoring rules](../research/study/METRICS.md) for the original four-unit benchmark.
