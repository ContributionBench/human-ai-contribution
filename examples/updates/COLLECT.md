# Collect a fresh slice of the paired update test

From the repository root, preview the first ten requests locally. No key is needed.

```sh
python -B -S -m examples.updates.collect --budget 0.05 --start 0 --stop 10
```

The range includes index 0 and ends before index 10. Omitting both bounds selects all 7,680 requests. The collector checks the fingerprint of the [published schedule](design.py) and estimates the entire selected range against one USD budget before sending anything. The ten-request preview estimates $0.049462375 with the included [planning rates](../../docs/hosted.md). Actual charges can differ.

For the [follow-up study](TRANSFER.md), add `--transfer` to every preview and collection command. This selects a [separate schedule](transfer.py) of 2,160 requests. Check `schedule_sha256` against the follow-up plan. The first ten requests have an estimated ceiling of $0.076361125.

```sh
python -B -S -m examples.updates.collect --transfer --budget 0.08 --stop 10
```

Keep the two studies in separate output files. Both start at index 0. The collector saves the same token evidence for either study. Apply the [residual bound](../../docs/decision-htr.md#check-a-missing-label-with-the-residual-bound) during follow-up scoring.

**Paid run.** Review the [experimental plan](PLAN.md) and provider terms. Set `OPENAI_API_KEY` locally, then append `--execute --out slice.json` to the preview command. The collector sends the fictional requests to OpenAI one at a time, with storage disabled. It uses the plan's model settings and requests the top 20 token probabilities only for K/V probes. The models receive no schedule indices, case IDs or grading keys. New replies may differ from the archived ones.

The output is a new JSON array. Each row contains `[schedule index, prompt SHA-256, answer code, token evidence, input tokens, output tokens, estimated USD]`. A malformed code becomes `INVALID`. Token evidence is `[log p(K), log p(V), minimum top log probability, top-list size]` or `null`. Unobserved labels are `null`. The output excludes prompt text, free-form replies and unrelated tokens.

The collector stops at a provider error without retrying. It closes the array with the completed rows and reports the failed index. A failed request can still incur charges. Check provider usage before another run. To collect a later, disjoint range, preview it separately and choose a new file. Preserve gaps and keep the first completed observation for each index.
