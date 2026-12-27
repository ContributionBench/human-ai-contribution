# ContributionBench

**Paste your prompt and the AI's answer to estimate how much the prompt influenced the wording.** See which passages account for the change. You can also compare two prompts against the same answer or give key passages more weight.

[**Download the offline calculator**](https://github.com/ContributionBench/human-ai-contribution/releases/download/v0.2.1/ContributionBench-Calculator.html) · [How the score works](docs/calculator.md) · [Run a local model](docs/local-models.md)

Open the downloaded HTML in your browser, choose **Clear both**, paste the two texts and click **Measure influence**. No installation, API key or uploads. The built-in estimate uses character patterns and can miss ideas expressed in different words.

![Prompt influence calculator with two input boxes and a passage breakdown of a train notice](docs/calculator.png)

**What does +57.8% mean?** In this example, the wording model's surprise at the exact output fell by 57.8% when it could use the prompt. The copied departure details account for almost the whole change. Change only "platform 6" to "platform 8" in the answer and measure again. The notice gives passengers the wrong platform and still scores +54.9%. This score cannot establish a person's share of authorship, effort or ownership.

Choose **Compare** on a built-in example to see actual recorded results from Qwen2.5, Qwen3 and SmolLM2. Editing either text clears the saved results. To evaluate your own texts with a language model, use the local model option below.

**Try a case where the score can mislead.** The calculation example gives the correct answer, 323, to 17 × 19. The wording estimate is 0%. The three saved model scores range from −23.2% to +45.0%. To test whether a prompt improves correctness, [grade actual answers](#evaluate-a-function).

## Install the Python toolkit

Python 3.10 or newer is required. The basic toolkit uses the standard library.

```sh
python -m pip install https://github.com/ContributionBench/human-ai-contribution/archive/refs/heads/main.zip
contributionbench calculator
```

From a source checkout, use `python -m contributionbench calculator` without installing anything. Save a copy with `contributionbench calculator --html influence.html`.

### Score your own text with a language model

Install the [optional GGUF dependencies](docs/local-models.md) and supply a local checkpoint. The same two-box interface now measures the token probabilities of your answer with and without your prompt.

```sh
contributionbench calculator --model /path/to/model.gguf --template chatml
```

For scripts, the [calculator guide](docs/calculator.md) shows file-based scoring, a Python example, and how to compare an original and revised prompt.

## Find which prompt fields change the answer

Break a prompt into fields and supply a way to score the output. ContributionBench removes fields, measures what changes and shows which fields help or hurt each part of the answer. Try it with eight saved Qwen2.5 measurements.

```sh
contributionbench demo --html audit.html
```

Open `audit.html` locally. It needs no model download.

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

Start with `--method loo` to remove one field at a time. Use `--method exact` to allocate interactions across fields, or `--method sample` for a reproducible approximation. Use `plan` first to check the number of evaluations. A sample covering every subset now gives an exact result at the same cost. Partial samples show standard errors for variation across field orders. [Scoring rules and limits](docs/methods.md)

## Privacy and development

The standard toolkit runs locally. The field audit report contains IDs and numbers. The calculator displays your pasted text locally and offers a numeric export without the text. Prompt export writes the original text, and a callback you supply can send data elsewhere. Choose anonymous IDs if sharing a report. Keep input files and traces private.

Run `python -B -S -m unittest discover -s tests` for the toolkit tests. Node.js enables the JavaScript estimator tests. [CI](.github/workflows/tests.yml) also checks the installed package, Chromium interactions and research replay. The [native CPU tests](docs/local-models.md#run-the-optional-cpu-tests) require a local checkpoint. See [changes in 0.2.1](CHANGELOG.md). The [research archive](research/README.md) contains a separate benchmark, its replication code, and the earlier dashboard.

The toolkit code is [MIT licensed](contributionbench/LICENSE). The grant excludes data files, third-party models, and the archived research. [License scope](LICENSING.md)
