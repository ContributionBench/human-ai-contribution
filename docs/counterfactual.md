# Does the model follow a fact when it changes?

### Replay an Astra decision

```sh
python -m contributionbench counterfactual examples/ideas/decision.json \
  --observations examples/ideas/decision-result.json --check
```

This runs offline. The [case](../examples/ideas/decision.json) divides the facts into five versions with answer keys. The [recorded observations](../examples/ideas/decision-result.json) come from GPT-6.3 Astra. The CLI verifies the case fingerprint, then grades the raw answer codes again. A matching fingerprint checks consistency, not the origin of the data. With `--check`, exit 1 means a response failed. Invalid settings or files return 2.

Replace the observations and check flags with `--model gpt-6-luna --repeats 2 --budget 1` to preview ten requests. Review the [hosted settings](hosted.md) and add `--execute --json decisions.json` to submit the plan with your own key. Replay the resulting JSON later with the same case. Only the facts, question and answer options are sent.

## Design a test

Alder owes Birch seven credits. Ask who must pay and the model answers Alder. Now reverse the debt. A model that still answers Alder misses the decisive change. A model that switches when only the folder color changes is sensitive to an irrelevant detail.

The [example decision](../examples/ideas/decision.json) asks the same question in five versions of the record, called arms. A and B are the choices Alder and Birch. X means the record is insufficient.

| Arm | Change to the record | Correct code |
| --- | --- | --- |
| `full` | Alder owes Birch. | A |
| `paraphrase` | Birch is owed the money by Alder. | A |
| `changed` | Birch owes Alder. | B |
| `distractor` | The filing folder changes from gray to white. | A |
| `omitted` | The record says a debt exists but leaves out who owes whom. | X |

## Try a failure offline

Run the following from the repository root. The scripted model gets four out of five right but keeps naming Alder when the parties switch roles.

```python
import json
from pathlib import Path

from contributionbench.counterfactual import (
    plan_decision, replay_decision, test_decision,
)

path = Path("examples/ideas/decision.json")
case = json.loads(path.read_text(encoding="utf-8"))
requests = plan_decision(case)
assert len(requests) == 5

answers = iter(["A", "A", "A", "A", "X"])
report = test_decision(case, lambda request: next(answers))
assert report["accuracy"] == 0.8
assert report["controls_stable"] and report["abstained"]
assert not report["paired_correct"] and not report["passed"]
print(report["arms"]["changed"])

saved = json.loads(json.dumps(report))
assert replay_decision(case, saved) == report
```

To test a model, replace the scripted callback with a function that receives a single request string, starts a fresh session and returns text. Use the same model and settings throughout. Each request contains the task instructions, one record, the question and the three labeled choices. The toolkit leaves out arm names, case IDs, other records and answer keys.

Use `plan_decision(case, repeats=3)` to inspect and budget the exact 15 requests before calling `test_decision(case, predict, repeats=3)`. By default the order is the five rows above, repeated three times. An exception from the callback stops execution. There are no automatic retries.

## Vary the request order

If a service gets slower or changes behavior during a run, always sending the omission last can confound the edit with the request position. Give the preview and the test the same `seed` to counterbalance positions. This optional signed 64-bit integer controls request order only. The model sees the same prompts and receives no sampling seed.

```python
# Use the case loaded above. This scripted callback makes no external calls.
key = {arm["id"]: arm["expected"] for arm in case["arms"]}
arms = ("full", "paraphrase", "changed", "distractor", "omitted")
responses = dict(zip(plan_decision(case), (key[a] for a in arms)))
requests = plan_decision(case, repeats=5, seed=42)
report = test_decision(case, responses.__getitem__, repeats=5, seed=42)
assert len(requests) == 25 and report["passed"]
assert report["codes"] == [key[arm] for arm in report["order"]]
assert replay_decision(case, report) == report
```

For a CLI preview, add `--seed 42` to a model run. Replay with `--observations` reads the saved settings automatically. Omit `--seed` and `--repeats` on replay.

The schedule uses a Williams design with five arms. The seed and case ID determine the arm labels and row order. Use distinct anonymous case IDs. Each repeat contains all five arms once. Each complete block of five repeats puts each arm in each position exactly once. Over ten repeats every ordered pair of different arms appears twice in adjacent positions within a repeat. This excludes transitions from the end of one repeat to the start of another. An incomplete block uses a prefix of the same schedule. Short runs can still have order effects.

Randomizing request order does not address correlations within the text. For example, a [shortcut audit](../examples/ideas/SHORTCUTS.md) found that the original filing seals revealed the answer pattern within a template. For each new case, test both directions with the same seal and folder color, and vary those details independently of the key.

## Build your own case

Copy the [JSON example](../examples/ideas/decision.json) and keep its four top-level keys.

- `id` is an anonymous identifier matching `[A-Za-z0-9_][A-Za-z0-9_.-]{0,63}`.
- `question` is the same question in every arm.
- `choices` maps A and B to distinct outcomes and X to an insufficient-information option.
- `arms` contains exactly five objects, each with `id`, `text` and `expected`. Supply them in any order. Give each arm the complete record. If the full answer is B, the key in canonical order must be B, B, A, B, X.

The question, each choice and each record must contain nonblank text of at most 20,000 Unicode code points without NUL bytes. Use three distinct single-line choice labels without leading or trailing whitespace. A line break could otherwise insert another option into the rendered question. The five records must be distinct after trimming. The repeat count must be an integer from 1 to 13,107.

Validation checks structure and the pattern of expected codes. It cannot establish what the records imply. Derive the answer key independently, for example by calculating each offer's cost. Verify that only the selected fact changes the decision, that both controls preserve the correct answer and that removing the fact really leaves the question open. Keep clues to the key out of all text fields. Across a suite, balance the correct labels and vary the order in which options appear.

## Read the scores

- `paired_correct` requires every full and changed response to be correct. A switch in the wrong direction fails.
- `paraphrase_stable` and `distractor_stable` each require a single valid code across **all** responses in the full and respective control arms. `controls_stable` requires both checks. Constant wrong choices and constant X can be stable.
- `abstained` requires X on every omitted record. The four other arms penalize X.
- `passed` requires every request to be correct. The overall and per-arm `accuracy` values retain partial successes. After trimming surrounding whitespace, only uppercase A, B or X counts as a valid reply. All other replies become `null` in `codes`, increment `invalid` and count as errors.

Draw numbers record request order. The checks use every response in each arm without assuming any shared sampling seed or matching a particular draw across records. More repetitions make a strict pass harder. Compare strict pass rates at equal repeat counts and show the individual arm accuracies alongside them.

The report retains the case ID, expected and observed codes, scores and a fingerprint of the plan. Seeded reports also include `seed` and an `order` list of arm IDs aligned with the top-level `codes` in request order. Replay reconstructs the order and checks the fingerprint against the case, repeat count and schedule. It recomputes the scores from `codes` and ignores saved summaries. Reports without a seed retain their original canonical order and fingerprint. The fingerprint detects a mismatched plan. It cannot authenticate the recorded responses.

The plan includes private text. A remote callback sends that text to its service. Use only records you can share and isolate the callback from tools and secrets. Embedded instructions can affect responses. A successful test describes model behavior on these records. It cannot identify who contributed an idea or how a particular earlier answer was produced. For a fixed answer, [inspect its claims and supporting passages](ideas.md).
