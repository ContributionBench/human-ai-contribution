# Does the verdict follow the evidence?

Keep the sentence "Mika's application is approved." fixed. Change which office handles her application, its approval cutoff, or the readings at that office. Each edit can make the claim supported, contradicted or impossible to settle. [Try the worked example in Idea Lab](https://contributionbench.github.io/human-ai-contribution/ideas.html) under **Can a reviewer guess from the wording?**

The [original three-claim examples](../ideas/SHORTCUTS.md#recover-all-three-verdicts-without-the-source) had a predictable answer order. Here each request contains a single claim and one record. A case passes only if both reviewers agree on every correct verdict and cite exactly the necessary passages throughout.

## How one case works

An application qualifies when the two readings sum to at most the cutoff. Both possible totals need to qualify for approval, and both must exceed the cutoff for denial. A split decision means the source leaves the claim open.

| Change from the shared record | Office | Cutoff | Possible totals | Verdict for Mika |
| --- | --- | ---: | --- | --- |
| Shared record | Sun | 43 | 42 or 55 | Untraced |
| Assignment | Oak | 43 | 36 or 38 | Supported |
| Assignment | Bay | 43 | 89 or 79 | Contradicted |
| Rule | Sun | 35 | 42 or 55 | Contradicted |
| Rule | Sun | 69 | 42 or 55 | Supported |
| Reading | Sun | 43 | 48 or 46 | Contradicted |
| Reading | Sun | 43 | 39 or 37 | Supported |

These are three groups of three records sharing one undecidable record, for **seven distinct records per case**. Within each group exactly one passage varies. Each decisive verdict needs the rule, assignment and selected office report. The other two offices are distractors. An untraced claim requires no citations.

## Run the controls

From a checkout with Python 3.10 or newer, run the following commands. Both use the standard library and make no network requests.

```sh
python -B -S -m examples.claim_pairs
python -B -S -m unittest discover -s tests -p 'test_claim*.py'
```

The first command scores a constant untraced reply and prints a confusion matrix, with expected statuses in rows. The second checks all rendered requests against an [independent rule reader](../../tests/test_claim_pairs.py) and [shortcut controls](../../tests/test_claim_balance.py).

| Split | Rules | Cases | Records | Guide calls | Constant untraced correct | Strict passes |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| Development | Sum, absolute difference | 48 | 336 | 672 | 48 | 0 |
| Test | Product, percentage share, division remainder | 72 | 504 | 1,008 | 72 | 0 |

The independent reader passes all 120 cases. Citing every passage on every decisive verdict still gives 504/504 correct test statuses but passes 0/72 test cases. These are automatic grading controls. No model responses or human judgments are included.

## Why three edits matter

- **Claim alone.** A deterministic response to the same claim can match at most three of seven verdicts. It cannot pass a case. Within any single three-record comparison the ceiling is one of three.
- **Assignment alone.** In each family we rotate all six arrangements of the three kinds of reports across offices. Each assignment occurs equally often with every verdict in the assignment comparison. Applicants and rules are disjoint across splits.
- **Ranking without the cutoff.** In the assignment comparison exactly three of the six possible readings qualify. A program can apply the rule's arithmetic to rank all six possibilities and accept the best three without ever reading the cutoff. This passes all 120 assignment comparisons. It passes zero of the 120 cutoff comparisons, where identical readings have different verdicts.
- **Ignoring the assigned readings.** The third comparison changes just the readings inside the relevant report. Assignment, cutoff, other offices, claim and passage positions stay fixed.

The checks test sensitivity to each of three passages. A success cannot establish what internal process a model used. Public rules, names, question templates and request order can be memorized. Threshold magnitudes and other cues may still help on individual records. Score whole cases, report each family and avoid treating the calls as independent observations.

## Inspect and evaluate

```python
from examples.claim_pairs import triples, evaluate
from contributionbench.ideas import plan_ideas

for change in ("assignment", "threshold", "reading"):
    for world in next(triples("dev", variation=change)):
        first, second = plan_ideas(world["prompt"], [world["claim"]])
        print(world["status"], world["sources"])  # Keep the key local.

def score(first_review, second_review):
    report = evaluate("dev", first_review, reviewer=second_review)
    counts = report["overall"]
    return counts["strict_cases"] / counts["cases"]
```

Supply stateless functions that each take one prompt and return one plain-text reply. Each callback controls where inputs go and any costs. Start with development, freeze the reviewer and reserve test for evaluation.

The [evaluator](__init__.py) shuffles individual records deterministically and sends each separately through [trace_ideas](../../docs/ideas.md). Omit `reviewer` to reuse the same callback for both guides. Group IDs, keys, alternative records and previous replies stay outside the prompt.

- Default `variation="joint"` counts the shared record once. Use `strict_cases / cases` for the primary result.
- For a diagnostic run, specify `variation="assignment"`, `"threshold"` or `"reading"`. Report `strict_triples / triples` separately. Each such run calls both guides again.
- `status_correct / worlds` includes every record. Invalid responses, abstentions and disagreements count as unresolved and fail.
- `exact_evidence / needs_evidence` requires the correct status and exact citations on the six decidable records per case.
