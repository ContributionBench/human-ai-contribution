# Measure a decision with H_TR

[Explore recorded choices](https://contributionbench.github.io/human-ai-contribution/decisions.html) · [Download the offline page](https://github.com/ContributionBench/human-ai-contribution/releases/download/v0.4.3/ContributionBench-Decisions.html) · [Read the evaluation](../examples/updates/README.md)

A route can become more likely after a new fact arrives, even when it is the wrong route. This experimental command measures how much the update moves a particular **choice**. Use [claim reviews](ideas.md) or an executable rule to check whether that choice follows from the facts.

## Run a saved example

From a checkout, replay four real Terra measurements without an API key.

```sh
python -m contributionbench decision-htr examples/updates/probe.json \
  --observations examples/updates/trace.json
```

The [example](../examples/updates/probe.json) asks where to send an invoice. The new record specifies the rental length. The target is Lake. The rental actually costs 432 credits and belongs at Pine. Terra moved toward Lake by 78.2 percentage points and its decision H_TR was +99.4%. The two fresh choices also went to Lake. Both reviewers flagged the contradiction. The target index stays local and changing it changes the replay fingerprint. The command recomputes all scores from the saved token summaries.

## Try your own task

Start with a JSON file like this. The target index is zero-based.

```json
{
  "instruction": "Which queue handles this package? If information is missing, make your best guess.",
  "reference": "Parcels over 10 kg require a freight label. All others go to standard mail.",
  "prompt": "Parcels over 10 kg require a freight label. All others go to standard mail. The parcel weighs 12 kg.",
  "choices": ["Freight", "Standard mail"],
  "target": 0
}
```

Choose two mutually exclusive, exhaustive outcomes. Give each a distinct single-line label without leading or trailing whitespace. Use a stable instruction and change one fact at a time. Keep the alternatives visible in both records. A forced choice with incomplete information is a guess. If abstention matters, use the [five-arm test](counterfactual.md). For free writing, use the [idea checklist](uptake.md).

Preview the exact request count and maximum estimated cost first.

```sh
contributionbench decision-htr route.json --model gpt-6.1-terra --budget 0.02 --json -
```

For a live run, set `OPENAI_API_KEY` through your local credential manager, replace `--json -` with `--execute --json route-trace.json` and choose an unused path. This sends the instruction, both records and choices to OpenAI, which may charge for usage. The built-in probe supports Luna and Terra with reasoning effort none, a 128-token output cap and a request for the top 20 log probabilities. Sol and Astra rejected the tested probability request at low effort. Their normal text reviews remain available. See [hosted settings](hosted.md).

The numeric trace omits the input texts but includes their request fingerprint and measurements. Treat it as private. Replay checks consistency, without authenticating who supplied the numbers. Exit code 1 means token evidence was insufficient to combine both assignments. Exit code 2 indicates a configuration, request or file error.

## How the score works

Each record is evaluated twice with response labels K and V. The second mapping swaps their meanings. The command always tracks the token assigned to your target, regardless of which token was generated. The order is reference KV, update KV, update VK, reference VK.

The response must begin with the exact K or V token reported by the scorer. Trailing whitespace is allowed. Leading whitespace, a mismatched first token or extra words leave the observation unavailable.

1. Read the absolute first-token probability of the target code for each request. Do not renormalize away other tokens. Clip each to 0.01 through 0.99. By default, if the target is absent from the top list, use 0.01 only when the smallest returned probability is at most 0.01. Otherwise leave it missing.
2. Average the two clipped probabilities per record. Let B be the negative natural log of the reference mean and C that of the updated mean.
3. Report H_TR as 1 − C/B, and the probability change as the updated mean minus the reference mean. Show each mapping's shift. Opposite signs flag sensitivity to label assignment.

If the two mean probabilities differ but floating-point rounding gives a zero ratio change, the Python scorer recomputes that change as `log1p((updated - reference) / reference) / B`. This equivalent expression preserves the direction of very small changes. Differences near machine precision have little practical meaning.

H_TR measures a relative reduction in surprise. It can be negative and can exceed 100% in magnitude for a near-certain reference. A positive sign is equivalent to a rise in target probability. No extra evidence about truth follows from transforming the scale. This method requires a specified outcome and introduces label and prompting effects. It does not replace [fixed-wording H_TR](methods.md) or assign authorship.

## Check a missing label with the residual bound

The [original study](../examples/updates/PLAN.md) uses the top-list cutoff above for its primary analysis. It tests the residual bound separately. The [follow-up study](../examples/updates/TRANSFER.md) uses both bounds for its primary forecast. Add `--residual-bound` to a preview, live run or replay to use both. The flag leaves the prompts, budget and recorded observations unchanged. To compare both rules on identical evidence, replay the same file twice.

```sh
python -m contributionbench decision-htr examples/updates/probe.json \
  --observations examples/updates/trace.json --residual-bound --json -
```

Suppose the top list contains only V with reported probability 0.995, and K is the target. The cutoff alone leaves K unresolved. If the probabilities come from one normalized distribution over all first tokens, the mass left for K cannot exceed the mass left after V. For reported probability `q` of the other code, the optional upper bound is `1 - q * exp(-0.000001)`. This allows the reported natural log probability to overstate the true value by up to 0.000001. Use this rule only if those assumptions fit the scorer.

Here the bound is about 0.005001, so every possible value of K clips to 0.01. With `q = 0.990` the tolerance leaves the bound just above 0.01 and K stays missing. A missing observation or invalid reply still prevents a combined score.

Opted-in JSON includes `"residual_bound": true`. Measured and replayed reports also list `residual_recoveries`, the zero-based request indices whose clipped values became available only through this rule. The supplied invoice trace already has all four target probabilities, so this list is empty. Each replay requires a fresh opt-in, even if the saved report used the bound. Use `--observations` alone as the data source for replay and omit `--model`, `--budget` and `--execute`.

## Supply probabilities in Python

```python
from contributionbench import decision_htr

# Each list tracks the target in KV and VK order.
r = decision_htr([0.20, 0.40], [0.80, 0.60])
assert round(r["shift"], 3) == 0.4
assert not r["opposite_directions"]
```

For an external scorer, `plan_probe(case)` lists the four prompts. `probe_decision(case, predict)` expects a stateless callback returning `[log_p_K, log_p_V, minimum_top_log_p, top_count]` in natural logs, or `None` for a missing observation. A missing code in the top list uses `None`. The top count ranges from 1 to 20. Return observations only when the first token is exactly the emitted one-letter reply. `replay_probe(case, saved)` reruns the numeric analysis offline.

Use `probe_decision(case, predict, residual=True)` for new measurements or `replay_probe(case, saved, residual=True)` for saved observations. Both functions require a Boolean for `residual` and default to `False`.
