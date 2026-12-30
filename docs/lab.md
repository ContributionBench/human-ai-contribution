# Use Prompt Lab

## Compare your own recorded answers

Open [Prompt Lab](https://contributionbench.github.io/human-ai-contribution/#compare) or the [offline HTML file](https://github.com/ContributionBench/human-ai-contribution/releases/download/v0.4.3/ContributionBench-Lab.html). From the main screen, choose **Compare answers**. Select **Load example**. Both versions score 2/4, yet one previous success became an error and one previous error was fixed. Select **New errors** to inspect the lost match. Select **Show all** to return to every case.

Choose **Clear all** to start with your own data. Paste the expected text and each version's reply for the same input into one row. Choose **Add case** for more rows. Alternatively, use **Import CSV** with a UTF-8 file of up to 1 MiB and 200 cases. Include this header in this order.

```csv
expected,full,candidate
NORTH,NORTH,WEST
WEST,SOUTH,WEST
EAST,NORTH,WEST
SOUTH,SOUTH,SOUTH
```

Wrap fields containing commas, line breaks or quotes in double quotes. Double any quotes within the field. The comparison normalizes line endings and trims outer whitespace using Python's `str.strip()` rules, then checks exact, case-sensitive equality. Internal spacing and punctuation count. A blank or whitespace-only field excludes the entire case from both scores. On import, blank lines and records with three empty or whitespace-only fields are skipped before numbering cases and applying the 200-case limit.

**Partial scores** means at least one nonempty case is incomplete. If one of two candidate replies is missing and the other matches, the candidate score is 1/1. Only one of the two cases was scored. A missing reply may itself indicate a failure. Choose **Review incomplete cases** to find the excluded rows and their missing fields. Enter a missing value only if you have the original record. With no complete rows, the lab shows no scores and disables export.

| Outcome | Full reply | Candidate reply |
| --- | --- | --- |
| New errors | Correct | Wrong |
| Fixed | Wrong | Correct |
| Still wrong | Wrong | Wrong |
| Both correct | Correct | Correct |

**Export scores CSV** saves the current row numbers, two binary scores and the outcome. The export covers all nonempty rows, including filtered-out cases. Incomplete rows say `excluded` and have blank scores. The browser sends no requests and omits the answer text from the export. Closing the dialog keeps your work in the tab. Choose **Clear all** to remove it.

These comparisons describe the replies you have. They cannot establish why an answer changed or whether the candidate will work on fresh inputs. For a separate development and verification workflow, see [test suites](suites.md).

## Reproduce the routing experiment

Removing the billing rule saved **43 input tokens per request**. With the example still in place, the shorter prompt got all 64 development answers right. On held-out tickets it got only **43 of 96** right. The original got all 96.

## Inspect a failure

From a source checkout, write the standalone lab to a new file and open it in a browser. The replay uses saved model responses and runs without an API key or network connection.

```sh
python -m contributionbench lab --html routing.html
```

1. Select **All four models** and **Replay search**. The shortest prompt that passed development kept the core instructions and the example. Select **Explore the tickets** to close the explanation.
2. In **Held-out**, choose tile 05, ticket A12. A customer reports two entries for one order. One payment is final and the other is pending. All eight example-only responses chose `MAPLE`, the queue for two actual charges. The original correctly returned `PINE` every time.
3. Turn the **Billing rule** back on. It explicitly sends a pending hold or a duplicate invoice alone to `PINE`. The locked core always sends delivery address changes to `RIVER`.
4. Open **Fact pairs** and inspect pair 01. Change "still pending" to "also posted" and the correct route changes from `PINE` to `MAPLE`. The example-only prompt produced `MAPLE` on both tickets in all recorded runs.

## Compare the four candidates

The first bit keeps the billing rule and the second keeps the example. Every answer is scored against the same original routing policy, even if a prompt omits part of that policy. A response passes when its trimmed text exactly matches the expected queue.

| Mask | Optional content | Template characters | Input tokens saved per request | Development answers | Held-out answers |
| --- | --- | ---: | ---: | ---: | ---: |
| `11` | Rule and example | 448 | 0 | 64/64 | 96/96 |
| `10` | Rule only | 394 | 15 | 64/64 | 96/96 |
| `01` | Example only | 240 | 43 | 64/64 | 43/96 |
| `00` | Neither | 186 | 58 | 32/64 | 79/96 |

The selection used eight development tickets and required every answer to pass. The shortest eligible template by Unicode character count was `01` for each model and for the pooled results. The choice was frozen before any model saw the 12 verification tickets. Each ticket received two answers from each of four models per mask.

Of the example-only answers, 32/32 passed on routine tickets, 3/40 on pending authorizations and 8/24 on duplicate invoices. All 53 misses came from seven tickets. The mix favors the fallback queue. Nine of the 12 tickets expect `PINE`, so always returning it would score 72/96. These designed cases illustrate a failure mode. They cannot estimate a production error rate.

**Keep the original after this rejection.** The rule-only result is a retrospective comparison. Choosing it after reading this table would require a new verification set.

## Check whether a factual change affects the route

A separate follow-up used 12 matched pairs and four controls. For each model, a pair passes only when both tickets are correct on both repetitions. The denominator is 12 pairs times four models. The first six pairs change payment status. The other six distinguish extra documentation from an extra payment. All five templates passed all 32 control answers each.

| Template | Pairs passed | Correct answers including controls |
| --- | ---: | ---: |
| Rule and example | 45/48 | 220/224 |
| Rule only | 46/48 | 221/224 |
| Example only | 6/48 | 150/224 |
| Core only | 1/48 | 131/224 |
| Compressed rule | 43/48 | 217/224 |

**How it works** shows the manually written compressed rule, tested only in this follow-up. It used 270 template characters and saved 39 input tokens per request. The rule-only prompt gained two correct answers versus the original and lost one on ticket B20, Luna's second run. Repetition numbers identify separate requests without shared sampling seeds. A single difference can reflect sampling variation.

## Inspect the recorded data

**Export CSV** saves the selected models' recorded answers. Choose **All four models** to export the complete dataset. The [bundled data](../contributionbench/fixtures/routing.json) contains 1,760 completed OpenAI Responses API answers to fictional tickets. The first experiment contributes 640 answers (20 tickets × 4 masks × 4 models × 2 runs). The follow-up contributes 1,120 (28 tickets × 5 templates × 4 models × 2 runs). All requests used a single user input, no tools, the default service tier and `store=false`. The table gives the collection settings and the example-only verification scores.

| Model ID | Reasoning effort | Output token cap | Held-out correct |
| --- | --- | ---: | ---: |
| `gpt-6-luna` | `none` | 80 | 11/24 |
| `gpt-6.1-terra` | `none` | 80 | 10/24 |
| `gpt-6.2-sol` | `low` | 256 | 12/24 |
| `gpt-6.3-astra` | `low` | 384 | 10/24 |

Each ticket's `outcomes` maps a mask to a reported input token count and eight route initials. Read two initials per model in table order. `P`, `M` and `R` stand for `PINE`, `MAPLE` and `RIVER`. The token count was identical across the eight requests for each ticket and template. Savings compare each count to `11` on that same ticket. To reconstruct an input, append `suffix` to the selected template and replace `{ticket}` with the ticket text.

## Replay from the command line

Use a new directory and new output files. This exports only the first experiment and runs the Astra comparison.

```sh
python -m contributionbench lab --init routing
python -m contributionbench optimize routing/blocks.json --tests routing/cases.jsonl --observations routing/gpt-6.3-astra.json --html report.html
```

Each exported model trace has 160 observations. The optimizer uses 64 development observations and 48 held-out observations for the original and the frozen candidate. Expect mask `01`, status `rejected` and 112 evaluations. To check all aggregate counts offline, run `python -B -S -m unittest discover -s tests -p test_lab.py`.

## Prepare a new project

**Use your prompt** prepares local files. Paste plain paragraphs separated by blank lines. The browser uses the CLI's lock cues, including "don't", "mandatory" and "严禁". A standalone label such as "Rules:" can keep several paragraphs together in one locked block. Review the suggested locks, keep 2 to 64 blocks in total and leave 1 to 16 optional. Recheck the locks after editing the prompt. For Markdown headings or code fences, use the [CLI splitter](blocks.md).

Closing the dialog keeps your inputs in the tab. **Load sample** is available only when all five fields are empty. Save your work before using **Clear all**.

The starter accepts up to 24,000 characters of instructions, 4,000 per test input and 1,000 per expected answer. These limits count Unicode code points. Longer pastes stay visible for editing. Both downloads stay disabled until you correct the highlighted fields.

Supply two different inputs. They can span several lines. The browser normalizes line endings to LF and preserves the line breaks in the exported inputs. Each expected answer must fit on one line. Remove any pasted line breaks, including a trailing newline. The lab trims outer whitespace from the answers.

Save both files to the same folder and keep them private. Add more [development and verification cases](suites.md) before relying on the results, then [preview a hosted run](hosted.md). The saved routing observations apply only to the original example.
