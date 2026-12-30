# Preview and run a prompt test with a hosted model

Previews, [offline replay](suites.md), [pull request checks](action.md) and the [browser lab](lab.md) work without API keys. A live run sends prompts and case inputs to the selected provider. The `ideas` and `uptake` commands can send the same material to a [second provider](ideas.md#use-two-providers) for review. Expected answers stay local. Only add `--execute` after reviewing the text, destination, cost and data policies.

## Choose one provider

| Provider flag | Live credential | Models |
| --- | --- | --- |
| `--provider openai` (default) | `OPENAI_API_KEY` | `gpt-6-luna`, `gpt-6.1-terra`, `gpt-6.2-sol`, `gpt-6.3-astra` |
| `--provider anthropic` | `ANTHROPIC_API_KEY` | `claude-haiku-5-5`, `claude-sonnet-5-6` |
| `--provider gemini` | `GEMINI_API_KEY` | `gemini-3.5-flash-lite`, `gemini-3.6-flash` |

You only need credentials for providers you run live. Each adapter reads its own environment variable and uses a fixed HTTPS endpoint. There is no credential fallback. Keep keys out of arguments, repository files, reports and browser pages. For another model, [bring a Python predictor](suites.md#connect-your-own-model).

## Preview Claude or Gemini

Run either command from the repository root. Both work offline.

```sh
python -m contributionbench optimize examples/registration/blocks.json \
  --tests examples/registration/cases.json --budget 5 \
  --provider anthropic --model claude-haiku-5-5

python -m contributionbench optimize examples/registration/blocks.json \
  --tests examples/registration/cases.json --budget 5 \
  --provider gemini --model gemini-3.5-flash-lite
```

**Experimental.** Claude and Gemini have automated tests with simulated responses. Neither adapter was verified against a live account for this release. Before relying on either one, try a small fictional suite with your own key and confirm billing. Append `--execute --trace scores.json` to the reviewed command to make a paid run. Model availability depends on your account.

- [Claude Messages](https://platform.claude.com/docs/en/api/messages/create) uses API version `2026-10-21` and standard service. **This adapter explicitly requests global inference routing**, which can override workspace defaults. Skip this provider if you require regional processing.
- [Gemini generateContent](https://aistudio.google.com/api-reference/generate-content/generate-content) uses the Gemini Developer API with standard service and `store: false`. The adapter requires a single complete text answer. Treat `store: false` as a logging control. It offers no guarantee of zero retention or exclusion from training. Google may use unpaid service inputs and outputs for product improvement and human review. Paid service terms generally exclude this use, with limited logging for abuse monitoring. Regional exceptions apply. Check the [current Google terms for your account](https://aistudio.google.com/docs/terms#unpaid-services) before sending sensitive text.
- Both adapters check the model, completion status and usage. Unexpected model versions, pricing tiers or incomplete replies can stop a run and leave a reservation outstanding. The provider may still bill the request.

### Claude and Gemini estimates

These are the planning rates in USD per million tokens. Check [Anthropic pricing](https://platform.claude.com/docs/en/about-claude/pricing) or [Google pricing](https://aistudio.google.com/docs/pricing) before spending.

| Model | Input | Output |
| --- | ---: | ---: |
| `claude-haiku-5-5` | $0.10 | $0.50 |
| `claude-sonnet-5-6` | $2 | $10 |
| `gemini-3.5-flash-lite` | $0.30 | $2.50 |
| `gemini-3.6-flash` | $1.50 | $7.50 |

The planner uses the higher published January 2027 Flash rate throughout the introductory discount. For these two providers, it counts one input token per UTF-8 byte plus 256 tokens, rejects estimates above 32,000 input tokens and reserves 125% of estimated input cost plus the full output cap. The default cap is 1,024 tokens, including thinking. Set `--max-tokens` between 16 and 65,536. Only OpenAI accepts `--effort`.

## Check a live connection with one fictional question

From a checkout, preview one request without credentials.

```sh
python -B -S -m examples.provider_smoke --provider openai --model gpt-6-luna --budget 0.01
```

Set the selected provider's environment variable and add `--execute` to send the displayed fictional gate question once. This may incur charges. The check returns only a pass flag, settings and usage. Exit code 1 means the response missed the expected letter and 2 indicates a configuration or provider error. See [the script](../examples/provider_smoke.py) to change the model and provider using the table above. Choose a sufficient budget for the selected cap.

For v0.4.1 the live check passed on all four listed OpenAI models. The six ordered pairs of different providers passed simulated transport tests for idea tracing and uptake. Live Claude and Gemini checks are still pending. The [decision likelihood probe](decision-htr.md) also needs first-token probabilities, a separate capability from returning text.

## OpenAI walkthrough

### Review a plan

Create a sample project and preview a Luna run in it. Use a fresh directory for the example.

```sh
contributionbench lab --init demo
cd demo
contributionbench optimize blocks.json --tests cases.jsonl \
    --model gpt-6-luna --budget 1 --json -
```

For your own prompt, use `contributionbench split prompt.md --json blocks.json` in your project directory. Supply your own [test inputs and expected answers](suites.md) in `cases.jsonl`. Review the [block boundaries and locks](blocks.md) in `blocks.json` before executing. Keep required instructions and safeguards locked.

In this example, the task stays locked while the rule and example can vary. Four variants on eight development tickets give 32 calls. The original and one frozen candidate on twelve verification tickets add up to 24 more. The preview estimates **56 requests and $0.005714** at the rates below. Preview again whenever you change the plan.

### Submit a reviewed plan

Set `OPENAI_API_KEY` in the process environment using a trusted secret manager. Keep it out of files, arguments and reports. Review the [OpenAI API setup and billing guidance](https://developers.openai.com/api/docs/quickstart/) and the [data controls](https://developers.openai.com/api/docs/guides/your-data/) for your project first. Live calls can incur charges.

```sh
contributionbench optimize blocks.json --tests cases.jsonl \
    --model gpt-6-luna --budget 1 --execute \
    --trace scores.json --json results.json
```

Each [Responses API](https://developers.openai.com/api/reference/resources/responses/methods/create) request sends a single string containing the retained prompt, one newline and the case input. Expected answers stay local. Remove private or sensitive information before execution. Requests use HTTPS, the standard service tier, no tools and `store: false`. OpenAI's abuse monitoring and caching policies can still apply.

The adapter returns the answer to the local grader. Its usage summary contains model settings and aggregate counts and costs. The numeric trace includes case and check IDs, so use neutral identifiers. Treat the original files, block manifest and any prompt saved by `--write-prompt` as sensitive.

Replay the same scores offline to avoid paying for another run.

```sh
contributionbench optimize blocks.json --tests cases.jsonl --observations scores.json
```

### Output files and interrupted runs

A cost preview briefly reserves the requested output paths to check that they are writable. It keeps only an explicitly requested JSON preview file. A later run checks the paths again.

Before the first paid optimization request, the CLI exclusively creates every requested output file, including the possible shorter prompt. Choose distinct, unused names in an existing directory. On POSIX systems the files are created with owner-only access (mode `0600`, subject to the process umask). Use a private directory on every platform. Files can appear empty while the run is active. Wait for the process to finish before opening them.

With `--trace scores.json`, a live run also reserves `scores.json.partial.jsonl`. Each graded response adds one line with case ID, mask, repeat and binary check scores. The header identifies the model, project fingerprint and plan limits. The journal excludes raw prompts, responses and expected answers. Python's `optimize_prompt(..., trace_path=...)` uses the same convention.

- A completed run removes the journal. The shorter prompt is kept only when the cut passes verification. A rejected proposal can still have a complete, replayable trace.
- After a handled error or keyboard interruption, the optimizer removes unfinished outputs and keeps the journal if at least one grade was written. The journal is diagnostic only. It cannot be replayed, resumed or used as evidence of a verified cut. Without a trace path, no recovery journal is created.
- A forced process termination, power loss or disk failure can leave empty or incomplete files. Check the provider's usage records before restarting. Review the files privately and choose fresh names for a new run.

### Estimate OpenAI costs

The adapter uses these [standard short-context prices](https://developers.openai.com/api/docs/pricing/) in USD per million tokens. Confirm the rates for your project before spending.

| Model | Input | Output | Default effort | Default output cap |
| --- | ---: | ---: | --- | ---: |
| `gpt-6-luna` | $0.10 | $0.50 | `none` | 80 |
| `gpt-6.1-terra` | $1 | $5 | `none` | 80 |
| `gpt-6.2-sol` | $2 | $10 | `low` | 256 |
| `gpt-6.3-astra` | $8 | $40 | `low` | 384 |

Use `--max-tokens` for a limit of 16 to 128,000 tokens, including reasoning. All four [models](https://developers.openai.com/api/docs/models/) accept `--effort low`, `medium`, `high`, `xhigh` and `max`. Only Luna and Terra accept `none`.

For each request, the planner counts one input token per UTF-8 byte, adds 64 for framing, then reserves 125% of the input cost to cover a possible [30-minute cache write](https://developers.openai.com/api/docs/guides/prompt-caching/). It also reserves the full output cap. Inputs estimated above 272,000 tokens are rejected to avoid long-context pricing. A Luna request with 136 bytes of input reserves `(200 × 1.25 × $0.10 + 80 × $0.50) / 1,000,000 = $0.000065`.

## Budget limits across providers

Development includes every planned variant. Verification allows for the original and the most expensive candidate on each held-out input. `--repeats` multiplies both stages. The CLI rejects a plan above `--budget` before sending any request. Workers share one budget and reserve their request costs before dispatch.

**The budget applies to local estimates for this run.** Provider charges can differ because of actual tokenization, price changes or account-specific fees. Separate processes and restarted runs each have their own budget.

## Read the usage summary after a failure

OpenAI input and output counts must be positive integers. When the provider supplies a total, it must equal input plus output. Cache reads and writes together must fit within the input count. Reasoning tokens must fit within the output count. The adapter accepts responses that omit these optional breakdowns. Missing or inconsistent required counts, or contradictory details, stop the run and leave the full request reservation outstanding.

- `estimated_usd` uses reported input and output counts and adds 25% on reported cache-write tokens. It assumes no cache-read discounts.
- `reserved_usd` covers requests still in flight or lacking trustworthy usage. A timeout may still incur a charge. Check the provider's usage dashboard before starting another run.
- `requests` counts dispatches. `failed` counts provider and request failures, including incomplete responses, even when billing counts are available. A complete response with malformed review text can still be billable and contributes to `requests`. Check [claim review pairs](ideas.md#check-review-completeness) and [checklist review pairs](uptake.md#check-review-completeness-before-interpreting-coverage) separately.

The adapter refuses redirects and never retries automatically. An incomplete answer, refusal, missing usage or transport failure stops new submissions. Requests already in flight can finish. If a response hit its output cap, review the cap and preview the revised budget before trying again.
