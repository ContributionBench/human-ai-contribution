# Which parts of H_TR coincide with new evidence?

A supplier's note might already establish that a payment happened. A second note might add its amount. Either change could make a fixed answer easier to predict. `evidence_htr` separates the likelihood changes for claims that gained support from those already supported, contradicted or left open. It keeps uncertain reviews visible.

Use the [same fixed-answer losses as H_TR](methods.md) and two complete [claim reviews](ideas.md), one against the reference prompt and one against the new prompt. The decomposition leaves the original H_TR unchanged.

| Starting material | Function | Calls |
| --- | --- | --- |
| Two prompts and one answer | `review_htr` | Two scorer calls total, plus four review requests per batch across both prompts |
| Two completed `ideas` reports | `rescore_htr` | Two scorer calls and no reviewer calls |
| Saved losses and two completed reports | `evidence_htr` | None |

## Score and review a continuous answer

This example uses scripted losses and votes. It makes no network requests. For real inputs, supply a [local scorer](local-models.md) and a text-only callback that returns the requested review codes. By default the same callback receives two separate requests per batch and prompt, with different instructions. Supply another callback as `reviewer=` to use a separate reviewer.

```python
from contributionbench.evidence import review_htr, rescore_htr

baseline = "The retailer paid on Friday."
updated = "The retailer paid $40 on Friday."
answer = "The retailer paid $40. Payment happened on Friday."

def scorer(context, parts):
    assert parts == ["The retailer paid $40. ", "Payment happened on Friday."]
    return [4, 2] if context == baseline else [2, 3]

votes = iter(["1 C -\n2 A 1", "1 P -\n2 R 1", "1 A 1\n2 A 1", "1 R 1\n2 R 1"])
audit = review_htr(baseline, updated, answer, scorer, lambda _: next(votes),
                   weights=[3, 1])
assert audit["weighted"] == 0.25
replayed = rescore_htr(audit["reference_review"], audit["prompt_review"],
                       scorer, weights=[3, 1])
assert replayed == audit
```

Both functions use [automatic answer boundaries](ideas.md#choose-the-unit-of-review) and generate IDs such as `claim_1`. Supply one nonnegative weight per claim in order, with positive total weight. Omitting `weights` gives each claim weight 1. Both prompts must be nonblank. The scorer receives the entire ordered list with each prompt. Each returned loss must include the same earlier answer tokens under both prompts.

`review_htr` checks both request plans, the weights and the two sets of losses before sending any review request. If the scorer supplies `unit_token_counts`, a zero count or a count change stops the run. It never merges claims to fix a token boundary. When a claim boundary falls inside a token, adjust the segmentation and use `evidence_htr` with matching custom reviews and losses.

**Privacy and cost.** The two convenience functions return full `reference_review` and `prompt_review` objects containing both source prompts and the answer. Keep these results private. Remote callbacks send texts to their providers and may incur charges. To inspect every planned review, call [`plan_ideas`](ideas.md#connect-a-model) for each prompt with the original answer and the same `batch_size` (default 8). If a request fails after earlier calls succeeded, those calls may still be billed.

## Reuse two saved CLI reports with a local model

Save the completed `ideas` reports for the same answer as `reference.json` and `prompt.json`. This example requires the optional [GGUF dependencies and a local checkpoint](local-models.md).

```python
from pathlib import Path
from contributionbench.cases import parse_json
from contributionbench.evidence import rescore_htr
from contributionbench.gguf import GGUFScorer

def score_saved(checkpoint):
    before = parse_json(Path("reference.json").read_text(encoding="utf-8"))
    after = parse_json(Path("prompt.json").read_text(encoding="utf-8"))
    with GGUFScorer(checkpoint, template="chatml") as scorer:
        return rescore_htr(before, after, scorer)
```

Call `score_saved` with the path to the checkpoint. The two prompts are reconstructed from their own source passages. Both reviews must contain the same continuous answer split at the automatic boundaries. The function checks both reports before scoring and makes no new requests to reviewers.

## Use existing losses or custom claim boundaries

These invented losses and scripted votes make no model calls. Both reviews see the same two claims in the same order.

```python
from contributionbench.evidence import evidence_htr
from contributionbench.ideas import trace_ideas

units = [
    {"id": "amount", "text": "The retailer paid $40. ", "weight": 3,
     "reference_nats": 4, "prompt_nats": 2},
    {"id": "date", "text": "Payment happened on Friday.", "weight": 1,
     "reference_nats": 2, "prompt_nats": 3},
]
claims = [u["text"] for u in units]

def review(source, first, second):
    replies = iter([first, second])
    return trace_ideas(source, claims, lambda _: next(replies))

reference = review("The retailer paid on Friday.", "1 C -\n2 A 1", "1 P -\n2 R 1")
prompt = review("The retailer paid $40 on Friday.", "1 A 1\n2 A 1", "1 R 1\n2 R 1")
result = evidence_htr(units, reference, prompt)
assert result["parts"]["new_support"] == 0.375
assert result["parts"]["already_supported"] == -0.125
assert sum(result["parts"].values()) == result["weighted"] == 0.25
assert result["masses"]["new_support"] == 0.75
```

The newly supported amount has three quarters of the priority and its loss falls by half. Its contribution is +0.375. The day was already supported but becomes harder to predict, contributing −0.125. The sum is +0.250. The new-support component can exceed the total because other components can be negative.

## How claims are assigned

Each claim belongs to exactly one row. An unresolved review on either side takes precedence. A resolved review requires two votes agreeing on both status and the exact cited passages, with no citations for untraced claims.

| Reference review | Prompt review | Output key |
| --- | --- | --- |
| Untraced | Supported | `new_support` |
| Supported | Supported | `already_supported` |
| Contradicted | Supported | `reversal` |
| Any resolved status | Contradicted | `contradicted` |
| Any resolved status | Untraced | `untraced` |
| Unresolved | Any status | `unresolved` |
| Any resolved status | Unresolved | `unresolved` |

For a stable claim, its signed gain is one minus prompt loss divided by reference loss. Multiply each gain by its priority and divide by the **same retained priority total across all categories**. Sum those contributions within each category. No category gets its own denominator. A positive change on an unsupported claim remains visible, as does a negative change on a supported claim.

- `weighted` is original H_TR. The six signed values in `parts` add up to it within rounding when available. `pooled` is the ratio control over every claim, including zero-weight and screened claims.
- `counts` includes every claim. `masses` divides each category's priority by all intended priority and sums to one. `retained_masses` uses the same denominator but counts only claims with reference loss strictly above 10⁻⁸ nats. These shares sum to `coverage`.
- `coverage` measures baseline stability. An unresolved review does **not** reduce it. If coverage is below 99%, `weighted`, all six parts and all individual contributions are null. The status counts and priority shares remain available. A ratio outside the finite float range is also null.
- `units` gives the original ID, numbered claim ID, weight, statuses, source IDs for each prompt, assigned part, gain and signed contribution. Screened claims have null gain and contribution. Source IDs are local to each prompt. A source numbered 1 in two reports can contain different facts.

## Collect comparable inputs

1. Fix the reference prompt, comparison prompt, answer, claim boundaries and priorities in advance. Keep the task and output instructions fixed when testing one new fact. Use declarative source facts. A request to write a claim does not establish that the claim is true.
2. Assign distinct [valid IDs](methods.md) and nonnegative weights, with positive total weight. Use 1 to 64 ordered, nonblank claims occupying at most 20,000 Unicode code points altogether. Preserve punctuation and whitespace exactly. Repeated claims receive their weight each time.
3. Score each claim in nats under both conditions with the same evaluator, chat template, tokenization and preceding answer. For a continuous answer, retain the same earlier answer tokens with both prompts. A [GGUF scorer](local-models.md) accepts the entire ordered list in one call per prompt. For standalone continuations, keep that convention fixed throughout and describe it when reporting results.
4. Call `trace_ideas` separately for each prompt with the exact claim list. Record the reviewer settings, use fresh sessions and keep the full reports private. Pass the complete reports in reference-then-prompt order. Completed `ideas` CLI JSON reports also work. Their optional `model`, `reviewer_model`, `reviewer_provider` and `usage` fields are ignored for scoring. Only the low-level `evidence_htr` result omits raw text. It still includes your IDs.

As a control, review the identical source twice. Fresh reviews can change their verdict even when no information changes. For example, an untraced vote pair followed by a supported pair still counts as `new_support`. With identical sources this reflects reviewer variation. A deterministic scorer will give the same losses and zero gain on each stable claim. Inspect the two votes and citations before interpreting a transition.

The checks verify order and claim text, numbered source boundaries, citation ranges, status counts, two vote slots, agreement rules and a feasible request count. They cannot verify that the losses were measured on those texts, that reviewers were independent or that cited facts justify a claim. Inspect the underlying passages and both votes for important conclusions.

A status change describes what the supplied material appears to establish. A loss change describes what the evaluator can predict. Their coincidence cannot identify a person's influence, originality or ownership. To test whether changing a fact affects generated decisions, use [a separate behavioral check](counterfactual.md).

## Run on two saved reports

Two independent [claim reviews](ideas.md) use the same answer, once with the decisive debt fact withheld and once with the full source. The sample reports below are actual Luna and Terra votes. With the [local GGUF dependencies](local-models.md) installed, score the exact saved texts without further API calls.

```sh
python -m contributionbench evidence \
  --reference-review examples/ideas/reference-review.json \
  --prompt-review examples/ideas/prompt-review.json \
  --model /path/to/model.gguf --template qwen3 --json -
```

To supply priorities, pass `--weights weights.json` with one number per claim in a JSON array. The CLI drops the raw reports from the result. The local scorer sees the exact source text from each report. For comparison, the [controlled benchmark](../examples/ideas/BRIDGE.md) adds an identical task instruction before both sets of facts when scoring continuations. Different prefixes can change these gains.
