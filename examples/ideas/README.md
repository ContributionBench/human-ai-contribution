# What changed when the facts changed?

Run the [interactive examples](https://contributionbench.github.io/human-ai-contribution/ideas.html) or reproduce the results from a repository checkout with Python 3.10 or newer. No credentials, model weights or human annotations are needed to replay the data.

```sh
python -B -S -m examples.ideas.replay
python -B -S -m examples.ideas.check_bridge
python -B -S -m examples.ideas.priority_check
```

Use a decision test to ask whether a model acted on a fact. Use a linked claim review to ask whether the fact supports an answer. Use H_TR to ask how predictable that answer became. The third test alone often rewarded incompatible claims.

## 1. Test the behavior

The [plan](PLAN.md) and [generator](design.py) cover 96 fictional cases with eight rule families. Each task has two possible answers and an explicit insufficient-information option. Each writer receives the original facts, paraphrase, decisive change, irrelevant edit and omission in five separate requests. The strict column requires all five correct. A stable reply can still be wrong.

| Writer | Correct replies / 480 | Original and change correct / 96 | Both controls stable / 96 | Omission correct / 96 | Strict / 96 |
| --- | ---: | ---: | ---: | ---: | ---: |
| Luna | 431 | 77 | 74 | 95 | 66 |
| Terra | 467 | 93 | 85 | 96 | 84 |
| Sol | 478 | 96 | 94 | 96 | 94 |
| Astra | 479 | 96 | 95 | 96 | 95 |

The four models answered 1,855 of 1,920 questions correctly. The strict check passed for 339 of 384 case-model pairs. Paraphrasing was the hardest condition, with 355/384 correct. Even Astra answered X on the paraphrase of `parity-04`, a two-lamp gate problem it solved in the original wording.

## 2. Check the explanation

**Historical result with a known shortcut.** A [source-blind lookup](SHORTCUTS.md#recover-all-three-verdicts-without-the-source) recovered 144/144 verdicts and 96/96 required citations on a post-hoc split using the wording and order of the claims. These figures describe the original templates. For a new evaluation use [matched claims with changed facts](../claim_pairs/README.md).

The claim reviews receive the source text and three propositions, with one supported, one contradicted and one unrelated. The automatic keys come from the underlying relation. A second call uses different instructions and codes. A usable verdict requires agreement on the status and exact citations. The reviewer is the same model in both passes here. There are no independent human labels.

| Reviewer | First pass correct / 288 | Agreed and correct | Agreed and wrong | Unresolved |
| --- | ---: | ---: | ---: | ---: |
| Luna | 255 | 244 | 17 | 27 |
| Terra | 278 | 270 | 0 | 18 |
| Sol | 286 | 286 | 0 | 2 |
| Astra | 288 | 288 | 0 | 0 |

The first pass produced 45 wrong verdicts. The two-pass rule retained 17 wrong verdicts and deferred 47 claims, including 19 initially correct answers. Its accuracy among resolved claims was 1,088/1,105 (98.5%). Counting unresolved as misses gives 1,088/1,152 (94.4%). Of 768 claims requiring citations, 704 received both the correct status and all required passages. Extra sources were permitted for this last check. In the separate single-claim subset, 89/96 were correct, four wrong and three unresolved. Showing opposite claims together may cue a model.

Try **Cheaper supplier** and select Luna in the lab. Two calls can agree on an incorrect cost comparison. Inspect the arithmetic as well as the citations. The higher agreement rate cannot establish general reliability on arbitrary user documents.

## 3. Compare likelihood methods on the same continuations

Each local model scores the same two pairs, once with the decisive fact and once without it. For each case the task is to rank the supported statement above its incompatible counterpart. Each method gets the same four continuations and eight losses. We compare H_TR on the two true strings with H_TR on the two false strings. The pooled comparison applies one loss ratio to each pair of strings. The contrast averages the changes in relative likelihood share. A tie earns half a point.

| Evaluator | Original H_TR | Pooled | Experimental contrast | Opposite signs across wordings |
| --- | ---: | ---: | ---: | ---: |
| Qwen2.5 0.5B | 66.7% | 68.8% | 56.3% | 54.2% |
| Qwen3 0.6B | 61.5% | 60.4% | 61.5% | 55.2% |
| SmolLM2 360M | 52.1% | 47.9% | 46.9% | 52.1% |
| **Overall** | **60.1%** | **59.0%** | **54.9%** | **53.8%** |

**The contrast did worse.** Its difference from the original was −5.21 percentage points, with a central 95% paired bootstrap interval of −10.07 to −0.35 percentage points. The replay makes 5,000 draws of twelve whole cases with replacement within each family, retaining all three evaluators together (seed 40096). The 2.5th and 97.5th percentiles are the 125th and 4,875th sorted draws using the nearest-rank method. This interval describes variation within the templates. The eight rule families and three checkpoints are fixed.

Original H_TR was positive on 82.6% of true claims and 83.0% of false alternatives when averaged over wordings. The sign of a gain is a poor test for truth. A positive preference shift for one alternative implies a negative shift for the other by construction. Only 54.9% of those shifts favored the correct alternative. See the [evidence follow-up](BRIDGE.md) for an explicit separation between gains on new facts and gains on contradictory text.

The full-prompt-only comparison reached 56.9% and the raw change in log odds reached 57.3%. With just the first wording, the contrast and original tied at 53.8% overall. The lab shows that first wording so both sentences are visible. The per-family scores in [results.json](results.json) include clear failures on the two-lamp and competing-price tasks. Simple word changes are consequential.

## 4. Test a draft and a decision policy

- [Writing experiment](WRITING.md). Four writers produced 144 short scenes. Two other models reviewed each one for the requested event, a shared detail and an unrequested landmark.
- [Priority check](PRIORITY.md). A post-hoc replay tests whether one probe can help decide which facts to reveal. It uses separate archived writer replies.

## Data and scope

The full evaluation contains 4,848 API responses. It includes 2,880 primary responses, 432 writing and review responses and 1,536 individual evidence reviews. In the [single-claim follow-up](BRIDGE.md), Sol and Astra together recognized new support for 95 of 96 valid claims and zero of 96 reversals. Requiring a positive H_TR gain as well lost valid claims. The reviews supplied the discrimination.

The [request builder](requests.py) and [five-arm prompts](design.py) reconstruct the 2,880 primary requests. [observations.json](observations.json) stores rows of model, case ID, arm or review ID, reply code text, input tokens, output tokens and estimated USD. Review codes are interpreted by [the two-pass protocol](../../contributionbench/ideas.py). All requests use the OpenAI Responses API with standard service, storage disabled, reasoning effort none for Luna and Terra and low for Sol and Astra. Output caps are 128, 128, 256 and 320 respectively. There were no missing responses or retries in this panel. Neither instructions nor codes include the answer key.

[local-losses.json](local-losses.json) includes SHA-256 checkpoint digests, templates and all 2,304 summed negative log likelihoods in nats. For a fresh local run use the [GGUF setup](../../docs/local-models.md), then `python -m examples.ideas.local /path/to/model.gguf measurements.jsonl --template qwen3`. Use `chatml` for Qwen2.5 and SmolLM2. Different CPU kernels may change the last digits. With Node installed, `python -m examples.ideas.demo` regenerates the fixture and offline page from the measurements.

**Limitations.** Only one reply per condition and writer was observed. Some labels and facts share generation patterns. Folder color correlates with the underlying option within seven families, though the displayed A/B label is balanced and the color control reverses that cue. The second debt rendering assumes the obligation is eventually paid. Excluding the entire debt family gives 57.5% for original H_TR and 53.2% for contrast. These tests cover controlled fictional tasks and cannot establish free-form understanding, authorship, source ownership or causal credit in real collaborations.
