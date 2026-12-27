# Does a correction change the final answer?

A draft tells passengers to go to platform 6. A user corrects the platform to 8, the assistant rewrites the notice, and another turn extracts the platform number. Deleting just the user's message from a saved transcript would leave the revised notice in view. To test the correction, generate a fresh revision and final answer without it.

To inspect a recorded example, open [Idea Lab](https://contributionbench.github.io/human-ai-contribution/ideas.html) and expand **Does the edit change the gate?** Switch between **Group count** and **Card color**. The first edit changes which hall can hold the group. The second leaves the required capacity unchanged. The [booking experiment](../examples/updates/HISTORY.md) covers the other cases and reports the results by model.

## Run a controlled example offline

This example uses a scripted function. It makes no network requests and provides no evidence about a live model.

```python
import json

from contributionbench.history import plan_history, replay_history

events = [
    {"id": "notice", "role": "user", "parents": [],
     "text": "Train 19 leaves from platform 6."},
    {"id": "draft", "role": "assistant", "parents": ["notice"],
     "text": "Write a notice."},
    {"id": "correction", "role": "user", "parents": ["draft"],
     "text": "Correction: platform 8."},
    {"id": "revision", "role": "assistant", "parents": ["correction"],
     "text": "Revise the notice using the latest information."},
    {"id": "final", "role": "assistant", "parents": ["revision"],
     "text": "Return only the platform number from the latest notice."},
]

def predict(request):
    data = json.loads(request)
    history = data["history"]
    if data["instruction"].startswith("Return only"):
        return history[-1]["text"].split()[-1]
    latest = next(row for row in reversed(history) if row["role"] == "user")
    number = latest["text"].rstrip(".").split()[-1]
    return "Train 19 departs from platform " + number

plan = plan_history(events, "correction")
assert plan["reused"] == ["draft"]
assert plan["regenerate"] == ["revision", "final"]
assert plan["requests"] == 5

report = replay_history(events, "correction", predict)
assert report["full"][-1]["text"] == "8"
assert report["omitted"][-1]["text"] == "6"
```

The initial draft is identical across conditions. Both later turns run twice, even if the two revisions happen to match. The scripted final step reads only the latest notice. A model that sees the whole permitted history might instead read the correction directly.

## Specify the event log

Supply an ordered list of up to 128 events. Each event needs exactly four fields.

| Field | Meaning |
| --- | --- |
| `id` | Unique, anonymous ID matching `[A-Za-z0-9_][A-Za-z0-9_.-]{0,63}` |
| `role` | `user` or `assistant` |
| `parents` | List of distinct, earlier event IDs. Use `[]` for a new branch with no context. |
| `text` | A fixed user message or an instruction for generating an assistant reply. Keep saved replies out of the instructions. |

Each event text and each generated reply must contain nonblank Unicode text of at most 20,000 code points without NUL bytes. Choose a user event to omit with at least one assistant descendant and **no user descendants**. A prewritten correction can follow an earlier assistant draft. A later user message responding to that correction or to a revised draft might reveal the missing information. Replay rejects such a graph before calling the predictor. A user turn on an independent branch is allowed.

## Read the plan and the transcripts

`plan_history(events, omit)` validates the entire graph and returns the omitted ID in `omit`, a text-free `graph` with IDs, roles and parents, ordered assistant ID lists `reused` and `regenerate`, and the total number of `requests`. Each reused turn costs one call. Each regenerated turn costs two. The actual length and cost of later requests depend on the earlier replies.

`replay_history(events, omit, predict)` returns the same plan fields plus two **private transcripts**. Each row has the four event fields. Assistant `text` now holds the generated reply. Keep the input instructions separately if you need to repeat the experiment.

1. `full` includes all user messages and assistant replies.
2. `omitted` skips the selected user event. Its direct children inherit its parents, removing duplicate links.

By default the full condition runs first. Pass `omitted_first=True` to run the omitted condition first. The first condition runs every assistant instruction in event order. The second regenerates only assistant turns downstream from the correction and reuses unaffected replies from the first. The two output keys always identify the conditions, regardless of order. To balance timing effects over repeated runs, alternate which condition runs first and record that setting separately.

For each call, `predict(request)` receives a compact JSON string. The first request in the example looks like this.

```json
{"history":[{"role":"user","text":"Train 19 leaves from platform 6."}],"instruction":"Write a notice."}
```

The history includes every direct and indirect parent once, in event order. Each row includes only a role and text. Other branches, event IDs, the condition name and prior assistant instructions stay out of the request. A merge sees both parent branches. Compare the same output ID across transcripts when several branches end independently.

## Interpret the comparison

Use a fresh, stateless predictor with the same settings for every call. A callback that remembers earlier requests can leak the correction into the second run. A remote callback shares the allowed history and current instruction with its service and can incur charges. Set your own spending and context limits. An exception or malformed reply stops the run without retries.

Fix all messages, instructions and dependencies before testing. The code cannot detect a correction copied into another input, an undeclared dependency or an instruction chosen after seeing a generated reply. The comparison holds the initial draft fixed and measures behavior under this specific change. Random generation can also change the outcome. Repeat the full experiment and grade a prespecified outcome across runs before drawing a broader conclusion. This test cannot determine an authorship percentage or reconstruct how someone would have responded in a different conversation.

For a single decision with a changed fact, a paraphrase and a distractor, see [controlled decisions](counterfactual.md).
