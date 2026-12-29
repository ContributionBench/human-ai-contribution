# Which requested ideas made it into a draft?

[Open Idea Lab](https://contributionbench.github.io/human-ai-contribution/ideas.html) and select **Try your own** then **Check a draft**. List one desired proposition per line, up to eight, and paste the finished draft. Check the two prepared requests in separate fresh model chats. The browser assigns equal weights and computes the share of requested ideas both reviews locate. It does not send your text anywhere. Copying a request to another service shares your text with that service.

### Try a weighted checklist

The [example checklist](../examples/ideas/checklist.json) assigns twice as much importance to the transfer as to the atmosphere. The [draft](../examples/ideas/draft.txt) is a recorded Astra answer. From a checkout, preview the requests locally.

```sh
python -m contributionbench uptake --ideas examples/ideas/checklist.json \
  --draft examples/ideas/draft.txt --model gpt-6-luna \
  --reviewer-model gpt-6.1-terra --budget 1
```

To preview a [second provider](ideas.md#use-two-providers), replace `--reviewer-model gpt-6.1-terra` with `--reviewer-provider gemini --reviewer-model gemini-3.5-flash-lite`. The single budget covers both reviewers. Previews require no credentials.

**A live run sends the raw draft and checklist text to each provider.** Checklist IDs and priorities stay local. [Review the data destinations and prices](hosted.md), set each provider's key locally and add `--execute --json uptake.json`. The Gemini example requires both `OPENAI_API_KEY` and `GEMINI_API_KEY`. The CLI checks key formats, model settings, the combined estimate and the new output path before the first request. The Gemini and Claude adapters have simulated tests only.

Keep the JSON private. It includes the draft, the full checklist, the weights and the individual votes. [Open the report in Idea Lab](idea-lab.md) to inspect the evidence.

After installing, run `contributionbench idea-lab` as often as needed. Each launch opens a fresh temporary HTML file and prints its location. The file contains the offline lab and examples. It stays on disk so the browser can load it after the command exits. To save a permanent copy without opening a browser, use `contributionbench idea-lab --html ideas.html` with a new filename.

For examples of reversed or omitted ideas see the [144-story check](../examples/ideas/WRITING.md).

## What the share measures

A brief asks for a rainy crossing, an island landing and a letter. The story says Mina reached the island without a drop of rain. It leaves the letter unmentioned. Those three results call for different edits. Keep the landing, check the change in weather and decide where to introduce the letter.

Use `trace_uptake` to check a list of requested ideas against a finished draft. For the reverse question, use [claim tracing](ideas.md) to check what the draft says against evidence in the prompt.

## Read a worked example

The following replay uses scripted votes and makes no network requests.

```python
from contributionbench.uptake import plan_uptake, trace_uptake

ideas = [
    {"id": "destination", "text": "Mina reaches the island.", "weight": 4},
    {"id": "weather", "text": "It rains during the crossing.", "weight": 2},
    {"id": "cargo", "text": "Mina carries a letter."},
    {"id": "time", "text": "Mina travels at dawn.", "weight": 3},
]
draft = "Mina landed on the island. No rain fell during the crossing. The sky was pale."

requests = plan_uptake(ideas, draft)
assert len(requests) == 2
votes = iter(["1 A 1\n2 B 2\n3 C -\n4 A 3", "1 R 1\n2 S 2\n3 P -\n4 P -"])
report = trace_uptake(ideas, draft, lambda request: next(votes))
passages = {p["id"]: p["text"] for p in report["passages"]}
for idea in report["ideas"]:
    evidence = [passages[i] for i in idea["passages"]]
    print(idea["id"], idea["status"], evidence)
assert report["supported_share"] == 0.4
assert report["sensitivity"] == [0.4, 0.7]
assert report["review_status"] == "complete"
assert report["valid_pairs"] == 4
assert report["invalid_pairs"] == 0
```

| Requested idea | Weight | Result | What the reviewers saw |
| --- | ---: | --- | --- |
| Island landing | 4 | `kept` | Both cite passage 1 as support. |
| Rain | 2 | `reversed` | Both cite passage 2 as a contradiction. |
| Letter | 1 | `untraced` | Neither finds evidence for or against it. |
| Dawn | 3 | `uncertain` | One takes a pale sky as evidence of dawn. The other leaves the time open. |

**The draft supports 4 of 10 requested priority points.** The supported share divides the weight of kept ideas by the weight of **all** requested ideas. If the uncertain item were also supported, the share would reach 7 of 10. The sensitivity range holds every other judgment fixed. It does not cover errors shared by both reviewers or uncertainty across drafts.

## Prepare the checklist

Choose the ideas and their importance before comparing drafts. Write each as a standalone statement that the draft can establish. Convert "Have Mina find a key" into "Mina finds a key." Split distinct events and give each an appropriate weight. Avoid counting the same idea under several paraphrases. Reuse the same checklist, ordering and weights across drafts.

- Supply a list of 1 to 64 objects containing `id`, `text` and an optional positive finite `weight` that defaults to 1.
- Use unique IDs matching `[A-Za-z0-9_][A-Za-z0-9_.-]{0,63}`. Exact repeats of a statement after trimming whitespace are rejected.
- The draft and the combined idea texts can each contain up to 20,000 Unicode code points. Use nonblank text without NUL bytes. Keep one proposition per idea.
- Check events, character decisions, factual claims and specific outcomes. A request for an unsettling tone, an intentional omission or a beautiful ending needs a separate evaluation. A story may also present an idea through an unreliable narrator, a dream or a quotation. Inspect the surrounding passages before making an edit.

## Run and inspect a review

Pass a stateless text function as `predict` and optionally a second as `reviewer`. The default sends two differently worded requests to the same function. The [review protocol](ideas.md#inspect-the-checks) requires agreement on status and exact passage IDs. The local checks verify that the passages exist. The models judge whether the text supports the requested idea, and they can both be wrong.

Use `plan_uptake(ideas, draft, batch_size=8)` to see the exact requests before execution. The order alternates between first reviewer and second reviewer for each batch of up to eight ideas by default. With 17 ideas this costs six requests. Each contains the entire draft and the current batch of idea texts. Checklist IDs and weights stay local. The draft is split into numbered passages using the [calculator's boundaries](calculator.md#passage-contributions-and-h_tr).

The report preserves exact passages, including whitespace. Each idea has a final status, agreed passage IDs, a reason and the two parsed reviews. The reviews use the original claim-tracing labels and `sources` IDs. Disagreements about either the status or the source set, abstentions and malformed reviews all result in `uncertain`. The report includes simple `counts` and `weighted_shares` for each status. Only kept and reversed ideas carry agreed links.

### Check review completeness before interpreting coverage

Each idea needs one valid row from **each** reviewer. The fields `valid_pairs` and `invalid_pairs` count ideas, regardless of priority or batch size. A disagreement or abstention can still form a valid pair. A missing or malformed vote gives the idea the reason `invalid_review`. Two reviewers who reply about different ideas can leave the checklist with no complete pairs.

| `review_status` | Meaning | CLI exit |
| --- | --- | --- |
| `complete` | All ideas received two valid votes. | 0 |
| `partial` | Some pairs are missing or invalid. Inspect the uncertain items. All weights remain in the denominator. | 0 |
| `no_valid_pairs` | Coverage is unavailable. Review the diagnostic JSON before trying again. | 1 |

With no valid pairs, `supported_share` is JSON `null` (Python `None`). All weight is uncertain and `sensitivity` spans `[0, 1]`. A numeric zero means at least one pair was valid and no idea received agreed support. Check the upper bound for unresolved items. Idea Lab recognizes older reports without the pair fields and reconstructs completeness from their votes.

Malformed review text can arrive in an otherwise successful, billable response. The CLI retains the requested report and counts these cases separately from provider failures in `usage.failed`. A transport or provider error stops the run with exit code 2 and leaves no partial report. Check the usage and unresolved reserve on stderr before repeating a paid request. A successful preview exits 0 without scoring.

Store planned requests and reports as carefully as the draft itself. A remote callback sends the text to its provider. Embedded instructions can influence reviewers. Use fresh text-only sessions without secrets or tools.

The checklist measures coverage of requested content. It leaves additional ideas outside the denominator. The result cannot establish who originated an idea, how much work either party did or whether a different prompt would have changed this draft.
