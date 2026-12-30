# Trace an answer's claims to the prompt

[Open Idea Lab](https://contributionbench.github.io/human-ai-contribution/ideas.html) · [Browser guide](idea-lab.md) · [Download for offline use](https://github.com/ContributionBench/human-ai-contribution/releases/download/v0.4.3/ContributionBench-Ideas.html)

## Try your own answer

Choose **Try your own** and **Trace claims**. Enter the source prompt and a reply with up to eight passages. Copy each of the two prepared requests to a separate, fresh model chat. Paste back only the returned codes. Inspect the linked source text, both votes and any disagreements. The page runs locally and needs no key. The chat service receives the text you choose to paste there. Use a trusted model for private material. You can also use **Open report** with a JSON file from a run below.

## Run the CLI

From the repository root, preview a two-model check with no network calls.

```sh
python -m contributionbench ideas --prompt examples/ideas/prompt.txt \
  --answer examples/ideas/answer.txt --model gpt-6-luna \
  --reviewer-model gpt-6.1-terra --budget 1
```

By default, each reviewer gets the full prompt and up to eight answer passages at a time. Without `--reviewer-model`, the same model receives two separate requests per batch. Providing only `--reviewer-model` selects a second model at the first provider.

### Use two providers

To preview a second review with a different provider, supply both `--reviewer-provider` and `--reviewer-model`. This example uses OpenAI and Anthropic. The preview needs no keys.

```sh
python -m contributionbench ideas --prompt examples/ideas/prompt.txt \
  --answer examples/ideas/answer.txt --provider openai --model gpt-6-luna \
  --reviewer-provider anthropic --reviewer-model claude-haiku-5-5 \
  --budget 1 --json -
```

**A live run sends the raw prompt and answer to both providers.** Review the [destinations, global routing for Claude and pricing assumptions](hosted.md). The Claude and Gemini adapters have simulated tests only. Different providers can still make the same mistake.

One `--budget` covers both reviewers across every batch. The preview shows the combined estimate in `upper_usd`. Both reviewers use the same `--max-tokens` limit. When OpenAI is the first provider, `--effort` applies to its models. An OpenAI reviewer paired with a different first provider uses its model's default effort.

For the two-provider example, set `OPENAI_API_KEY` and `ANTHROPIC_API_KEY` locally and replace `--json -` with `--execute --json report.json`. Choose a new path. The CLI checks both provider and model combinations, local key formats, the estimated total and the report destination before sending a request. A provider can still reject a key. An interrupted run may incur charges without producing a complete report.

The private report contains **both original texts** and the individual votes. `usage.by_model` lists provider, model, settings, request counts and estimated costs. Keep the command and batch size with your private records to reproduce the request grouping.

For hypotheses and creative directions, [check your brief against a draft](uptake.md). For direct tests of how changing a fact affects a choice, use a [controlled decision](counterfactual.md).

### Check review completeness

Each claim needs a valid vote from each reviewer. The CLI warns on stderr if any claim has a missing or malformed vote. The warning counts complete pairs across all batches. For example, if the first reviewer covers only claim 1 and the second covers only claim 2, neither claim has a complete pair.

| Result | CLI exit code | Report |
| --- | --- | --- |
| At least one complete pair | 0 | All claims, with a warning if any pair is incomplete |
| No complete pairs | 1 | All claims retained for diagnosis |
| Provider or configuration error | 2 | No partial review report |

A successful preview exits 0 without scoring. In a saved report, count claims with `reason` equal to `invalid_review` to find incomplete pairs. A disagreement about status or citations, or an abstention, can leave a claim unresolved even when both votes are valid. Malformed votes in completed responses can still incur charges. They do not increase `usage.failed`.

## Understand the evidence

Suppose the prompt says "The supplier paid the retailer $400 in the only transfer." A reply about four hundred dollars received by the retailer preserves the meaning. Swapping the payer and recipient reverses it while keeping almost every word. Use `trace_ideas` to find the source passages two model reviews agree on and inspect them yourself.

| Status | What the two reviews indicate |
| --- | --- |
| `supported` | The cited sources establish the whole claim, including a paraphrase, translation or direct calculation. |
| `contradicted` | The cited sources establish an incompatible fact. |
| `untraced` | The supplied facts leave the claim open. It could still be true. |
| `unresolved` | The reviews disagree, abstain or fail validation. Check both votes. |

These judgments concern the supplied text. The prompt itself may be wrong. An answer could independently reproduce a fact from the prompt. An untraced claim could come from an earlier turn, an outside source or a guess. The counts measure neither authorship nor causal influence. The [wording calculator](calculator.md) answers a separate question about predictability.

## Try a scripted replay

This example uses invented votes to show the data format. It makes no network requests.

```python
from contributionbench.ideas import plan_ideas, trace_ideas

prompt = "The supplier paid the retailer $400 in the only transfer. The fee was $5."
answer = [
    "The retailer received four hundred dollars from the supplier.",
    "The retailer paid the supplier $400.",
    "The transfer took place on Tuesday.",
]

requests = plan_ideas(prompt, answer)
assert len(requests) == 2
votes = iter(["1 A 1\n2 B 1\n3 C -", "1 R 1\n2 S 1\n3 P -"])
result = trace_ideas(prompt, answer, lambda request: next(votes))

passages = {s["id"]: s["text"] for s in result["sources"]}
for claim in result["claims"]:
    evidence = [passages[i] for i in claim["sources"]]
    print(claim["status"], claim["text"], evidence)
```

Both of the first two claims link to passage 1. The first is supported and the second contradicted. The date is untraced. Inspecting the cited passage lets you check which party received the money.

## Connect a model

Supply a function `predict(request)` that starts a fresh session and returns just the response text. To use a second model, pass its function as `reviewer`. With the default `reviewer=None`, the same function receives two different requests for each batch. Neither request contains the other reply. The models can still make correlated mistakes, especially when both calls use the same model.

```python
def review(prompt, answer, predict, second_model):
    return trace_ideas(prompt, answer, predict, reviewer=second_model, batch_size=4)
```

**Check privacy and cost first.** The exact request strings from `plan_ideas` contain all prompt passages and the current batch of answer claims. Requests alternate between the first model and reviewer. For estimating separate budgets, use `requests[::2]` and `requests[1::2]`. Use identical inputs and batch size for planning and execution. With 17 claims and the default batch size of 8, each model receives three requests. A callback error stops the run without automatic retries. A malformed answer can still incur a charge.

**Treat the texts as untrusted.** Quoting the data as JSON and instructing the reviewers to ignore embedded commands cannot prevent prompt injection. Use text-only sessions without tools, secrets or access to other conversations. Remote callbacks send both texts to the service. The returned report includes the original passages and claims. Keep the report and request plan private. The library discards raw reviewer replies after parsing.

## Choose the unit of review

- A string answer uses the [calculator's sentence and line boundaries](calculator.md#passage-contributions-and-h_tr). The prompt always uses those boundaries. The splitter preserves whitespace, numbers passages starting at 1 and groups adjacent passages when there are more than 64.
- To fix the boundaries, pass a sequence of 1 to 64 nonblank claim strings as the answer. Pass `[claim]` to review a single claim even if it contains several sentences. The routine takes the list as supplied. It cannot check whether it covers a longer answer.
- Each side accepts up to 20,000 Unicode code points. For a list, the limit applies to the sum of the claim lengths. The batch size can be 1 to 64. Claims retain their original numbers across batches.
- Prefer one independently understandable proposition per claim. A pronoun may lose context across batches. A sentence combining a supported claim with a new claim can be ambiguous. Keep boundaries fixed when comparing results. Repeated facts count repeatedly.

## Inspect the checks

Each reviewer receives the numbered data with different instructions and codes. The first looks for evidence and the second tries to refute each claim. Both are asked to cite the smallest sufficient set of sources, preferring the earliest equivalent passages.

| Meaning | First code | Reviewer code | Evidence field |
| --- | --- | --- | --- |
| Supported | A | R | Source IDs |
| Contradicted | B | S | Source IDs |
| Untraced | C | P | `-` |
| Unresolved | D | Q | `-` |

A line such as `3 A 1,4` indicates claim 3 draws on passages 1 and 4. The parser checks the claim IDs, codes, source ranges and duplicate IDs. A missing, duplicate or invalid vote is recorded as `null`. Stray prose, structurally malformed lines and unexpected claim IDs invalidate the affected review of that batch. Votes are matched by claim ID, regardless of row order.

Each result row contains `id`, `text`, `status`, `sources`, `reason` and the two parsed `reviews`. A resolved row requires `agreement` on both status and the exact set of cited source IDs. Even partial overlap between different citation sets yields `source_disagreement`. The other unresolved reasons are `status_disagreement`, `invalid_review` and `abstention`. Only agreed support or contradiction carries links in the final row. All rows, including unresolved ones, contribute to `counts`.

The local checks establish that each reference points to a real passage. Whether that passage justifies the judgment remains a model prediction. Two reviewers can agree on the wrong source. Test against separate cases with known answers and report unresolved counts alongside errors before relying on a model pair.
