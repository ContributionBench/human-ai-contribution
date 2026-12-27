# Can we drop the venue description?

**All four models kept the admission and badge rules and dropped the background.** The fixed template shrank from 683 to 507 characters (25.8%). Both versions passed all 192 held-out checks across 96 responses each.

## Replay the recorded scores

From the repository root, run the following command with Python 3.10 or later. It works offline without an API key.

```sh
python -m contributionbench optimize examples/registration/blocks.json \
    --tests examples/registration/cases.json \
    --observations examples/registration/gpt-6-luna.trace.json --check
```

Substitute any model ID in the table below for `gpt-6-luna` in the filename. Expect `verified` and mask `110`. The trace contains binary scores and a fingerprint of the inputs. Replay reproduces the selection and verification results. Usage figures below come from the original API reports.

## What the test measured

[Twenty fictional registrations](cases.json) specify booking status, group size and session type. Each reply needs two lines, an admission code and a badge color. The local grader checks both by exact match after trimming whitespace. A wrong line count fails both checks.

The [instructions](blocks.json) stay locked. In order, the three mask bits retain admission rules, badge rules and background when set to `1`. Each model tried all eight masks twice on eight development cases. Both checks were protected, and the allowed mean score drop was zero. The shortest eligible template was frozen before comparing it with the original twice on twelve differently worded cases.

| Template | Development checks passed | Verification checks passed |
| --- | ---: | ---: |
| `111` Original | 128/128 | 192/192 |
| `110` Remove background | 128/128 | 192/192 |
| `011` Remove admission rule | 97/128 | Untested |
| `101` Remove badge rule | 96/128 | Untested |

The table pools four models and shows the original and each single deletion. The same twelve verification cases recur across models and repetitions. These results support the cut on this small suite. They cannot establish a general error rate or a percentage reduction in billing.

## Recorded API usage

Each model completed 176 OpenAI Responses requests using 16 workers, standard service, `store: false` and no tools. Each input joined the template and case with one newline. The output cap includes reasoning tokens.

| Model | Effort | Output cap | Input tokens | Output tokens | Estimated USD |
| --- | --- | ---: | ---: | ---: | ---: |
| `gpt-6-luna` | none | 80 | 23,236 | 1,294 | 0.0029706 |
| `gpt-6.1-terra` | none | 80 | 23,236 | 1,288 | 0.0296760 |
| `gpt-6.2-sol` | low | 256 | 23,236 | 1,288 | 0.0593520 |
| `gpt-6.3-astra` | low | 384 | 23,236 | 1,288 | 0.2374080 |
| **704 requests** | | | **92,944** | **5,158** | **0.3294066** |

To preview a fresh run locally, use the example below. Check the [rates and data handling](../../docs/hosted.md) before adding `--execute`, which sends the prompts to OpenAI and can incur charges. New responses may vary.

```sh
python -m contributionbench optimize examples/registration/blocks.json \
    --tests examples/registration/cases.json --model gpt-6-luna \
    --repeats 2 --workers 16 --budget 0.15
```
