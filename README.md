# ContributionBench

**Find which parts of a prompt change the answer.** Give ContributionBench a set of input fields and a way to score the output. It removes fields, measures what changes, and shows which fields help or hurt each part of the answer.

Use it to remove distracting context, find redundant form fields, or test whether a formatting instruction changes a decision. Bring a Python function, saved model outputs, token losses, or a local GGUF model.

## Try it in a minute

With Python 3.10 or newer, run these commands from a terminal.

```sh
python -m pip install https://github.com/ContributionBench/human-ai-contribution/archive/refs/heads/main.zip
contributionbench demo --html audit.html
```

Open `audit.html` locally. The demo replays eight measurements from Qwen2.5. It needs no API key or model download. From a source checkout you can also use `python -m contributionbench demo --html audit.html` without installing anything.

![Offline report showing field rankings and a heatmap of their effects on the selected plan and the copied code](docs/audit.png)

The example asks for a cheap plan and a dispatch code. Only the plan counts at first. In **Output priorities**, enable `code` and set its weight to 3. The dispatch field moves into first place. Click **Reset** to restore the original priorities. Reweighting makes no new model calls.

## Use your own data

| You have | Start here |
|---|---|
| A function that returns a score or answer | [Python example](examples/score_function.py) |
| Saved responses from a model or agent | [Input format and replay](docs/inputs.md) |
| Negative log likelihoods from an existing scoring pipeline | [Analyze a matrix](examples/calculate_from_losses.py) |
| A local GGUF checkpoint | [Run inference or generate answers](docs/local-models.md) |

### Find a shorter prompt that still works

Try the saved results of a real train-gate lookup with SmolLM2. From a checkout, run the command below. It makes no model calls.

```sh
python -m contributionbench select examples/lookup.json --observations examples/gates.json
```

The full prompt included another train's gate. Removing that record changed the answer from wrong to correct while reducing optional text from 62 characters to 31.

```text
Keep: timetable   Drop: other_train
Mask 10  ·  Score 1.0000 (full 0.0000)
Optional chars: 31 (full 62)
Compared 4 measured prompts (all masks). Validate on fresh inputs.
```

By default, `select` finds the shortest tested prompt matching the best observed score. Set a threshold with `--min-score` or save the selected text with `--write-prompt`. Selection requires actual answers or task scores. [Selection rules and limitations](docs/inputs.md#5-select-a-prompt)

### Evaluate a function

This small example tests whether a route planner gets the decision and the reference code right. Replace the function with a call to your application.

```python
from contributionbench import Case, audit

case = Case(
    instruction="Choose a route and return the reference code.",
    fields={"deadline": "Arrive by noon.", "reference": "Code R7."},
    units={"route": {"text": "Van", "weight": 2}, "code": {"text": "R7"}},
)

def route_planner(prompt):
    return {
        "route": "Van" if "noon" in prompt else "Bike",
        "code": "R7" if "R7" in prompt else None,
    }

result = audit(case, route_planner, kind="answers", method="exact")
for row in result["attributions"]:
    print(row["field"], round(row["weighted"], 3))
```

The deadline contributes **0.667** and the reference contributes **0.333** to the increase in weighted accuracy. Both affect one correct answer, and the route carries twice the weight. For custom grading, use `kind="scores"` and return one number from 0 to 1 per output unit.

### Replay responses from any model

From the repository root, run the included two-field example.

```sh
python -m contributionbench run examples/route.json --observations examples/answers.json --method exact --html route.html --json result.json
```

To collect your own responses, start with `contributionbench init case.json`, edit the case, then run `contributionbench plan case.json --prompts prompts.jsonl`. The [walkthrough](docs/inputs.md) shows how to turn that file into a scored comparison.

## Choose your measurement

- **Actual outcomes** measure the change in correctness or your own task scores. Use these when you care whether a system makes better decisions.
- **Fixed-answer likelihood** measures how much easier a particular answer becomes to predict. H_TR weights output units by your priorities. Pooling weights them by baseline information, including zero-priority units. Neither measure estimates a person's percentage of authorship.

Start with `--method loo` to remove one field at a time. Use `--method exact` to allocate interactions across fields, or `--method sample` for a reproducible approximation. Use `plan` first to check the number of evaluations. [Scoring rules and limits](docs/methods.md)

## Privacy and development

The standard toolkit runs locally. The HTML report contains IDs and numbers. Prompt export writes the original text, and a callback you supply can send data elsewhere. Choose anonymous IDs if sharing a report. Keep input files and traces private.

Run `python -B -S -m unittest discover -s tests` for the toolkit tests. The [research archive](research/README.md) contains a separate benchmark, its replication code, and the earlier dashboard.

The toolkit code is [MIT licensed](contributionbench/LICENSE). The grant excludes data files, third-party models, and the archived research. [License scope](LICENSING.md)
