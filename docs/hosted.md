# Preview and run a prompt test with OpenAI

`optimize --model` previews a run locally. Only `--execute` sends requests. You can inspect the plan without an API key, third-party packages or network access.

## Review a plan

Create a sample project and preview a Luna run in it. Use a fresh directory for the example.

```sh
contributionbench lab --init demo
cd demo
contributionbench optimize blocks.json --tests cases.jsonl \
    --model gpt-6-luna --budget 1 --json -
```

For your own prompt, use `contributionbench split prompt.md --json blocks.json` in your project directory. Supply your own [test inputs and expected answers](suites.md) in `cases.jsonl`. Review the [block boundaries and locks](blocks.md) in `blocks.json` before executing. Keep required instructions and safeguards locked.

In this example, the task stays locked while the rule and example can vary. Four variants on eight development tickets give 32 calls. The original and one frozen candidate on twelve verification tickets add up to 24 more. The preview estimates **56 requests and $0.005714** at the rates below. Preview again whenever you change the plan.

## Submit a reviewed plan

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

## Estimate costs

The adapter uses these [standard short-context prices](https://developers.openai.com/api/docs/pricing/) in USD per million tokens. Confirm the rates for your project before spending.

| Model | Input | Output | Default effort | Default output cap |
| --- | ---: | ---: | --- | ---: |
| `gpt-6-luna` | $0.10 | $0.50 | `none` | 80 |
| `gpt-6.1-terra` | $1 | $5 | `none` | 80 |
| `gpt-6.2-sol` | $2 | $10 | `low` | 256 |
| `gpt-6.3-astra` | $8 | $40 | `low` | 384 |

Use `--max-tokens` for a limit of 16 to 128,000 tokens, including reasoning. All four [models](https://developers.openai.com/api/docs/models/) accept `--effort low`, `medium`, `high`, `xhigh` and `max`. Only Luna and Terra accept `none`.

For each request, the planner counts one input token per UTF-8 byte, adds 64 for framing, then reserves 125% of the input cost to cover a possible [30-minute cache write](https://developers.openai.com/api/docs/guides/prompt-caching/). It also reserves the full output cap. Inputs estimated above 272,000 tokens are rejected to avoid long-context pricing. A Luna request with 136 bytes of input reserves `(200 × 1.25 × $0.10 + 80 × $0.50) / 1,000,000 = $0.000065`.

Development includes every planned variant. Verification allows for the original and the most expensive candidate on each held-out input. `--repeats` multiplies both stages. The CLI rejects a plan above `--budget` before sending any request. Workers share one budget and reserve their request costs before dispatch.

**The budget applies to local estimates for this run.** Provider charges can differ because of actual tokenization, price changes or account-specific fees. Separate processes and restarted runs each have their own budget.

## Read the usage summary after a failure

- `estimated_usd` uses reported input and output counts and adds 25% on reported cache-write tokens. It assumes no cache-read discounts.
- `reserved_usd` covers requests still in flight or lacking trustworthy usage. A timeout may still incur a charge. Check the provider's usage dashboard before starting another run.
- `requests` counts dispatches. `failed` includes responses that could not be graded, even if the API returned usable billing counts.

The adapter refuses redirects and never retries automatically. An incomplete answer, refusal, missing usage or transport failure stops new submissions. Requests already in flight can finish. If a response hit its output cap, review the cap and preview the revised budget before trying again.
