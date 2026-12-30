# ContributionBench

**Which ideas from a prompt survived into the answer?** Trace claims back to evidence, test what changes when you replace a fact, and find instructions you can safely shorten on your test cases.

[**Try Idea Lab**](https://contributionbench.github.io/human-ai-contribution/ideas.html) · [Decision H_TR](https://contributionbench.github.io/human-ai-contribution/decisions.html) · [Prompt Lab](https://contributionbench.github.io/human-ai-contribution/) · [Influence calculator](https://contributionbench.github.io/human-ai-contribution/calculator.html) · [Install](#install-the-python-toolkit) · [GitHub Action](docs/action.md)

[![Idea Lab comparing an answer with the original prompt, cited sources and a reversed claim.](docs/ideas.webp)](https://contributionbench.github.io/human-ai-contribution/ideas.html)

Alder owes Birch seven credits. **"Alder must pay Birch"** and **"Birch must pay Alder"** share almost every word. Only one gets the debt right. [Switch to Reversal](https://contributionbench.github.io/human-ai-contribution/ideas.html) to see what a wording score misses. Then change the fact itself and check how the model answers.

**New in [v0.4.3](CHANGELOG.md)** · Try the [matched claim benchmark](examples/claim_pairs/README.md). Keep one claim fixed and change the facts until the right verdict changes.

## Try your own writing

Choose **Try your own** in [Idea Lab](https://contributionbench.github.io/human-ai-contribution/ideas.html) or [download the offline page](https://github.com/ContributionBench/human-ai-contribution/releases/download/v0.4.3/ContributionBench-Ideas.html). No installation or API key is needed. The page prepares two requests for separate chats. Copy them to a model you trust and paste the replies back. That service sees what you paste. The page makes no model calls. [Try a recorded writing example](docs/idea-lab.md).

| Your question | What to use |
| --- | --- |
| Which claims follow from my prompt? | [Trace claims](docs/ideas.md) to numbered passages. Inspect contradictions, missing evidence and disagreement. |
| Did the draft use my requested ideas? | [Check a draft](docs/uptake.md) against a checklist. See which ideas were kept, reversed, untraced or uncertain. |
| Would changing a fact change the model's decision? | [Counterfactual test](docs/counterfactual.md) with a paraphrase, a changed fact, a distractor and an omission. |
| Did a later correction reach the final answer? | [Replay a conversation](docs/history.md) with the correction removed and regenerate the affected replies. |
| How much did the model shift toward one choice? | [Explore decision H_TR](https://contributionbench.github.io/human-ai-contribution/decisions.html) or [measure your own binary task](docs/decision-htr.md) using both label orders. |
| How much easier did the exact words become to predict? | [Original H_TR](docs/methods.md), [contrast with an alternative](docs/contrast.md) or [group gains by evidence](docs/evidence.md). |

The checklist score is the fraction of requested idea weight that two reviews find in the draft. It cannot establish a person's share of authorship. Agreement can still be wrong. [Inspect the experiments and limitations](examples/ideas/README.md).

## Can a reviewer guess without reading the prompt?

A [lookup using only the displayed claims](examples/ideas/SHORTCUTS.md#recover-all-three-verdicts-without-the-source) recovered 144 of 144 verdicts on a post-hoc split of our original examples. The order and wording revealed the answers. We kept those observations available for replay.

The [replacement benchmark](examples/claim_pairs/README.md) tests one claim against seven separate records. Change just the assignment, the rule or the readings. For each change the facts can support the claim, contradict it or leave it open. A case passes only if both reviews get all seven right with exact citations. Development and test use different rules and names.

From a checkout, run `python -B -S -m examples.claim_pairs` for the offline control. A reviewer that always says "untraced" gets 72 of 504 test verdicts right and passes 0 of 72 cases. These are automatic checks. No new model results are claimed.

## Test a correction

A group booking grows from 36 people to 39. The first hall has 37 seats. [Open Idea Lab](https://contributionbench.github.io/human-ai-contribution/ideas.html) and expand the correction example. Check whether the model changes the booking and then gives the correct gate. Switch to the card-color edit to try an irrelevant correction.

In [192 scripted conversations](examples/updates/HISTORY.md), Luna changed gates after 11 of 24 group edits and 11 of 24 color edits. Sol and Astra each changed gates after all 24 group edits and zero color edits. Each comparison reuses one draft and generates both continuations from scratch.

## See a model become more confident in the wrong answer

[Try the invoice example](https://contributionbench.github.io/human-ai-contribution/decisions.html#invoice-01/1/gpt-6.1-terra). A 34-day rental costs 432 credits. Only bills above 450 go to Lake. Adding the rental length raised Terra's estimated probability of choosing Lake from **20.8% to 99.0%**. Terra picked Lake in both fresh replies. Sol and Astra both caught the mistake.

Switch to **Update 2**. One more day puts the bill over the limit. Expand the citations or try your own probabilities. The [decision probe](docs/decision-htr.md) tracks how a choice moves. Use the rule and citations to judge whether it should have moved.

In the [paired update study](examples/updates/README.md), using the probe when the two reviewers deferred increased correct pairs from 93 to 109 out of 160. It also introduced 23 false selections. Astra alone solved all 160. We keep these measurements separate in the tool. The study holds the background fixed to remove a [shortcut in earlier examples](examples/ideas/SHORTCUTS.md).

On [72 fresh pairs](examples/updates/README.md#fresh-test-on-six-more-families), the refined decision probe predicted changes in the writer's choices with **0.342 mean absolute error**, compared with 0.453 from reviewer votes. Counting the writer's choices in the same probe calls reached 0.351. The study could not distinguish those last few points of accuracy reliably.

## Debug a prompt

Lock the instructions you need, test the rest in combinations, then check the shortest passing version on fresh cases.

[**Try Prompt Lab**](https://contributionbench.github.io/human-ai-contribution/) · [Download the offline demo](https://github.com/ContributionBench/human-ai-contribution/releases/download/v0.4.3/ContributionBench-Lab.html) · [Compare your answers](https://contributionbench.github.io/human-ai-contribution/#compare)

[![Prompt Lab shows a billing rule crossed out. Development still scores 64 of 64, but the cut fails on 53 held-out responses.](docs/lab.webp)](https://contributionbench.github.io/human-ai-contribution/)

**Have two sets of answers?** [Compare them locally](https://contributionbench.github.io/human-ai-contribution/#compare). Paste cases or import a CSV with the columns `expected,full,candidate`. The built-in example scores 2/4 before and after a change. Click **New errors** to see the regression that the average hides. [See the CSV format](docs/lab.md).

**Try the prompt debugger in 30 seconds.** Open the lab and look at ticket 05. The customer sees one settled charge and one pending hold. With only the example to guide them, all eight responses send the ticket to the wrong queue. Turn **Billing rule** back on. All eight now get it right. Under **Fact pairs**, see what happens when the second payment actually settles.

The demo replays 1,760 recorded API responses from GPT-6 Luna, GPT-6.1 Terra, GPT-6.2 Sol and GPT-6.3 Astra. It works without a key or installation. The page sends no prompts to a server.

| Task | What the search removed | Held-out result |
| --- | --- | --- |
| [Support tickets](docs/lab.md) | A billing rule worth 43 input tokens per request | **Rejected**. Correct responses fell from 96/96 to 43/96. |
| [Event registration](examples/registration/README.md) | A venue description, 25.8% of the fixed prompt's characters | **Verified**. Both versions passed 192/192 checks. |

Each example uses 8 fictional development cases, 12 verification cases and two runs per model. Registration checks two decisions per response. These are small, reproducible examples. A passing result applies to the checks and cases you supplied.

## Choose a workflow

| What you have | Where to start |
| --- | --- |
| An existing Promptfoo test suite | [Import single-input equality tests](docs/promptfoo.md) |
| A prompt change in a pull request | [Check the exact proposed file on GitHub](docs/action.md) |
| A function that takes a prompt and returns text | [Use `optimize_prompt` with your own model](docs/suites.md#connect-your-own-model) |
| A key for OpenAI, Anthropic or Google Gemini | [Preview a provider run](docs/hosted.md). Claude and Gemini are experimental and tested with simulated replies. |
| A local GGUF checkpoint | [Run a local predictor](examples/local_predictor.py) |
| A prompt and one existing output | [Measure influence on its wording](#measure-influence-on-an-existing-answer) |

## Install the Python toolkit

Use Python 3.10 or newer. The core toolkit and all three hosted adapters use the standard library. From a checkout, you can also run `python -m contributionbench` in place of `contributionbench` without installing.

```sh
python -m pip install https://github.com/ContributionBench/human-ai-contribution/archive/refs/tags/v0.4.3.zip
contributionbench idea-lab
contributionbench lab --init routing
contributionbench optimize routing/blocks.json --tests routing/cases.jsonl \
    --observations routing/gpt-6.3-astra.json --html report.html
```

The first command after installation opens Idea Lab locally. Open `report.html` to inspect the rejected change offline. For Astra, the proposed prompt passed 16/16 development checks, then fell from 24/24 to 10/24 on verification. Use new output paths on subsequent runs. Run `contributionbench lab` to open a local copy of the interactive demo.

## Test your own prompt

1. Work in a private folder outside your checkout. Choose **Use your prompt** in the [lab](https://contributionbench.github.io/human-ai-contribution/#start) to create `blocks.json` and `cases.jsonl`. For Markdown, use `contributionbench split prompt.md --json blocks.json`. Review the [block boundaries and locks](docs/blocks.md).
2. Add [test cases](docs/suites.md). Use exact answers, one line per check. Include realistic exceptions and keep related cases in the same split. For your own grader, use the [Python callback](docs/suites.md#run-an-offline-example-in-python).
3. Preview the request count and estimated cost locally. This command needs no key.

```sh
contributionbench optimize blocks.json --tests cases.jsonl --model gpt-6.3-astra \
    --budget 5 --repeats 2 --html results.html --markdown review.md \
    --trace scores.json --write-prompt shorter.txt --min-score 1
```

This example sets a 100% minimum on both splits. For a paid OpenAI run, [review the data sent and budget assumptions](docs/hosted.md), set `OPENAI_API_KEY` in your environment and add `--execute`. The CLI sends prompt variants and inputs to OpenAI. Expected answers stay local. Keep your files private.

The search evaluates a bounded set of combinations, picks the shortest eligible template by character count, then tests that one choice against the original. By default, losing any previously correct check rejects the cut. A split with zero passing checks always fails. In a replay or an executed run, `--check` exits with code 1 on rejection and `--require-cut` also fails on no change. Only a verified reduction writes `shorter.txt`. Reuse the numeric trace offline with `--observations scores.json` in place of the model, budget and execution flags. Reusing a trace does not create a fresh verification set.

### Check the file in a pull request

The [GitHub Action](docs/action.md) compares the proposed file byte for byte with the template selected by a saved run. It uses the recorded scores and makes no model calls. For an example, see the [registration prompt](examples/registration/shorter.txt) checked by this repository's own workflow. Review the underlying evidence before accepting a change.

## Measure influence on an existing answer

**Paste your prompt and the AI's answer to estimate how much the prompt influenced the wording.** See which passages account for the change. You can also compare two prompts against the same answer or give key passages more weight.

[**Download the offline calculator**](https://github.com/ContributionBench/human-ai-contribution/releases/download/v0.4.3/ContributionBench-Calculator.html) · [How the score works](docs/calculator.md) · [Run a local model](docs/local-models.md)

Open the downloaded HTML in your browser, choose **Clear both**, paste the two texts and click **Measure influence**. No installation, API key or uploads. The built-in estimate uses character patterns and can miss ideas expressed in different words.

![Prompt influence calculator with two input boxes and a passage breakdown of a train notice](docs/calculator.png)

**What does +57.8% mean?** In this example, the wording model's surprise at the exact output fell by 57.8% when it could use the prompt. The copied departure details account for almost the whole change. Change only "platform 6" to "platform 8" in the answer and measure again. The notice gives passengers the wrong platform and still scores +54.9%. This score cannot establish a person's share of authorship, effort or ownership.

Choose **Compare** on a built-in example to see actual recorded results from Qwen2.5, Qwen3 and SmolLM2. Editing either text clears the saved results. To evaluate your own texts with a language model, use the local model option below.

**Try a case where the score can mislead.** The calculation example gives the correct answer, 323, to 17 × 19. The wording estimate is 0%. The three saved model scores range from −23.2% to +45.0%. To test whether a prompt improves correctness, [grade actual answers](#evaluate-a-function).

Run `contributionbench calculator` to open a local copy, or save it with `contributionbench calculator --html influence.html`.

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

The standard toolkit runs locally. The field audit report contains IDs and numbers. The calculator displays your pasted text locally and offers a numeric export without the text. Prompt export writes the original text, and a callback you supply can send data elsewhere. Choose anonymous IDs if sharing a report. Keep input files and traces private. If working inside this checkout, put them in the ignored `private/` directory. Check staged files before pushing. Ignore rules cannot protect a file already tracked by Git.

Run `python -B -S -m unittest discover -s tests` for the toolkit tests. Node.js enables the JavaScript estimator tests. [CI](.github/workflows/tests.yml) also checks the installed package, Chromium interactions and research replay. The [native CPU tests](docs/local-models.md#run-the-optional-cpu-tests) require a local checkpoint. See [changes in 0.4.3](CHANGELOG.md). The [research archive](research/README.md) contains a separate benchmark, its replication code, and the earlier dashboard.

The toolkit code is [MIT licensed](contributionbench/LICENSE). The grant excludes data files, third-party models, and the archived research. [License scope](LICENSING.md)

## Contributors

[@Richardlu-321](https://github.com/Richardlu-321)
