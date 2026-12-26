# Which facts change a model's decisions?

**December 26, 2026.** Consider three orders and a receipt. A model needs a missing number to determine which plan, bin, appointment or route is best for each order. A fourth number supplies the receipt. Giving the model the receipt makes a particular answer much easier to reproduce. Does that tell us which missing fact will improve the decisions most?

**The fixed-answer scores failed to rank useful facts reliably.** In the primary test, graded H_TR earned 49.75 points against 50.60 for pooled information and 58.60 for adding the priorities of disclosed fields. The gap between H_TR and pooling changes sign across evaluators. In a separate comparison, one baseline reply from the model whose behavior we want to predict was informative. The gains came from Luna and Terra.

**A decorative mark changed free choices in opposite directions across models.** Sol and Terra often chose the option opposite the requested mark when the two alphabets overlapped. Mini favored the matching option. The effects were much smaller when an arithmetic rule specified the correct action. We also found an important failure of the requested format in Sol's free choices.

[Internal protocol](PLAN.md) · [What the scores measure](METRICS.md) · [Reader-reversal proof](ROLES.md) · [Acquisition](ACQUISITION.md) · [Offline verification](#reproduce-the-analysis)

## What we varied

The [generator](design.py) makes 24 cases per family, with three independent orders per case. The four tasks minimize a flat-plus-unit tariff, select the smallest feasible bin, find the closest appointment, and test membership in a service interval. Every pair of offers has two possible input values with opposite unique solutions. Each of the eight correct triples occurs three times per family. An independent implementation checks every solution. These task generators were absent from the [earlier writing study](../docs/background.md). There is no claim that the models have never seen similar problems.

| Study | Hosted writers | Saved responses | Unit of analysis |
|---|---|---:|---|
| First disclosure panel | GPT-5.4 mini, GPT-6 Luna, GPT-6.1 Terra, GPT-6.2 Sol | 6,144 | 96 cases |
| [Identical-prompt repeat](REPEAT.md) | Same four | 6,144 | Same 96 |
| [Alphabet crossover](results/label.json) | Same four | 12,288 | First order of those 96 |
| [Writing crossover](BRIDGE.md) | Luna and Terra | 3,456 | 12 earlier dossiers |

Each four-bit mask reveals any subset of the three values and the receipt. A reader earns the sum of weights for correct numbered actions divided by six. The six readers assign all permutations of priorities 3, 2, 1. The receipt receives zero. The models never see these priorities. Missing, ambiguous or repeated assignments receive zero for that field. We scored every scheduled reply. On the first panel all three choices were readable in 6,132 of 6,144 responses.

| Writer | Correct when disclosed | Correct when hidden | All three disclosed | None disclosed |
|---|---:|---:|---:|---:|
| Mini | 74.87% | 53.52% | 76.74% | 53.65% |
| Luna | 78.95% | 49.48% | 79.17% | 51.04% |
| Terra | 97.87% | 51.56% | 98.09% | 54.34% |
| Sol | 99.83% | 50.26% | 100.00% | 50.52% |

These are per-decision accuracies. In particular, hiding an input requires a guess. Balanced correct triples do not force a particular model to achieve exactly 50%.

## Can a likelihood score predict realized usefulness?

For each case, score one fixed correct answer under all 16 prompts with three local Q4_K_M models. Let B_i be the negative log likelihood of unit i under the all-hidden prompt, and C_i its loss with the indicated disclosures. Each unit is one line, including its formatting. Graded H_TR averages the unit gains 1 − C_i/B_i using the reader's priorities. Pooling uses 1 − sum(C_i)/sum(B_i) across all four lines. [Xie et al.](https://aclanthology.org/2026.acl-long.279/) use unconditional output information in their denominator. Our primary comparison retains the task and hides its values. We also scored an empty user message with the chat wrapper intact. Neither experiment reproduces the authors' empirical setting or measures ownership.

Pair different disclosures of the same size, either one fact or two. Cross both receipt settings. Each case has 24 pairs, each evaluated for six readers and four hosted writers. Award one for agreement with the observed weighted-accuracy direction, zero for disagreement, and half if either direction ties. Predictions use an absolute 0.02 margin and outcomes exact ties. Tables scale this to 100 points. The 55,296 reader comparisons contain **96 case clusters**. Paired percentile intervals use 5,000 resamples of whole cases within the four fixed families. They describe variation across cases for the saved responses. The many exploratory contrasts have no multiplicity adjustment.

| Likelihood evaluator | H_TR | Pooled | H_TR minus pooled | Paired 95% interval | H_TR minus priority rule |
|---|---:|---:|---:|---:|---:|
| Qwen3 0.6B, primary | 49.75 | 50.60 | −0.85 | [−2.15, +0.48] | −8.85 |
| Qwen2.5 0.5B | 52.20 | 50.46 | +1.74 | [−0.13, +3.61] | −6.41 |
| SmolLM2 360M | 52.23 | 51.09 | +1.13 | [−0.65, +2.84] | −6.38 |

With Qwen3, pooling only decision lines earned 50.64, binary H_TR 50.03 and priority-weighted pooling 49.95. The H_TR gap versus pooling remained negative under every whole-family omission. The [empty-message pooled score](results/reference.json) earned 50.59. At zero margin both pooled references earn 50.63, as any common positive denominator preserves the ranking of a fixed target. H_TR scored 49.62 on the second responses. Full [first-run results](results/value.json) and [repeat results](results/repeat.json) include ties, coverage, writers, comparator definitions and sensitivity analyses.

**Filtering a receipt helps with one problem.** Disclosing just the receipt increased Qwen3's pooled score by 0.625 on average on its native scale. The average signed change in H_TR was 0.129 despite zero receipt weight. Conditioning can change earlier action probabilities, even when the receipt itself earns no points. In the [exact input attribution analysis](INPUTS.md), Shapley allocations from graded H_TR scored 38.51 versus 28.52 for pooling when ranking an action field against the receipt. The priority rule got 71.48. On pairs of substantive fields the corresponding scores were 46.83, 49.24 and 62.10. Here we rank the Shapley values of realized utility separately on each draw, then average the credits. [Leave-one-out and exact allocation results](results/inputs.json) use the complete four-input game.

## Where the priorities help

Two replies can get two decisions right while missing different orders. Exactly three readers then prefer each reply. A single ranking shared across readers earns half credit on every such pair. For these weights, only this kind of swap permits strict reversals. The [exhaustive proof](ROLES.md) yields a tight bound. With perfect hindsight, the gain from separate rankings over the best common one is half the swap fraction. In the first draw 1,915 of 9,216 pairs were swaps, giving a maximum difference of 10.39 points. Qwen3 H_TR earned 49.06 on the swaps. The capacity to change a ranking does not ensure that it changes in the right direction.

**One baseline response gives a useful alternative.** Ask the target model to guess with all values hidden. Keep these guesses for hidden fields and predict full correctness for revealed fields. An exchange then favors the higher-priority correction to a previously wrong decision. The two-response version substitutes the model's actual all-disclosed decisions for perfect answers. Both rules need a solution key. In this [post-hoc test](PROBE_VALUE.md) every predictor uses only the first draw, and the target is the second draw. The equal-weight column keeps the target fixed and removes priorities only from the prediction.

| First-draw information | Calls per writer and case | Equal weights | Reader priorities | Gain vs priority rule with paired 95% interval |
|---|---:|---:|---:|---:|
| Disclosure mask | 0 | 50.00 | 58.26 | Reference |
| All hidden | 1 | 59.78 | 63.62 | +5.35 [+3.57, +7.00] |
| All hidden and all disclosed | 2 | 60.77 | 64.53 | +6.26 [+4.40, +8.02] |
| Each candidate prompt | 12 | 64.95 | 70.98 | +12.72 [+11.22, +14.13] |

One response improved results on all four family averages. The effects by writer were −0.05 points on mini, +10.76 on Luna, +12.14 on Terra and −1.43 on Sol. With the same one response, adding priorities improved the pooled average by 3.84 points [2.90, 4.87]. These comparisons use information unavailable to the fixed-target evaluators. [All seven predictors](results/probe_value.json) include receipt-matched versions. Repeating each candidate is a reference for repeatability. In 6,804 of 55,296 reader comparisons the two draws had opposite strict directions.

**Held-out family prediction.** We fitted [writer-specific ridge regressions](TRANSFER.md) on first responses from three families and predicted the fourth family's second responses, rotating all four test families. The design alone scored 66.29. Adding pooled likelihood gave 66.34, adding the H_TR unit gain gave 66.28 and including both gave 66.31. The respective Brier losses were 0.14728, 0.14733, 0.14743 and 0.14748. This [exploratory test](results/transfer.json) gives no practical evidence that the likelihood features improve transfer over design information. The four training folds overlap.

## When labels leak into choices

A separate crossover returned the chosen option's name and a decorative mark. We crossed A/B and X/Y as option labels, shared and disjoint marker alphabets, both option orders, both requested mark slots and two goals. Free choice permits either option. Objective choice supplies the unique numerical solution. There was no format example.

Free-choice interaction is the change in probability of choosing the first displayed option when switching the requested mark from second to first, shared minus disjoint. Bounds allow every possible choice for unresolved names. Objective alignment compares accuracy when mark and correct slot coincide versus conflict, then subtracts the same effect with disjoint labels. All effects are in percentage points.

| Writer | Free-choice interaction bounds | Shared accuracy | Disjoint accuracy | Objective alignment and 95% interval |
|---|---:|---:|---:|---:|
| Mini | +23.44 to +28.65 | 71.88% | 75.00% | +9.38 [+4.69, +14.06] |
| Luna | −39.84 to −32.29 | 84.77% | 88.28% | +2.86 [−1.56, +7.03] |
| Terra | −54.43 to −53.91 | 94.27% | 94.66% | +1.30 [−2.08, +4.17] |
| Sol | −72.14 | 98.83% | 99.48% | −0.78 [−2.08, +0.52] |

There were 341 unresolved names in 12,288 replies. Sol produced a number after the separator in 377 of 768 shared-label free replies. In 359 of these, that number belonged to the other option. All 768 corresponding disjoint replies followed the exact requested format. Of 384 four-prompt blocks, 192 survived a strict Sol formatting screen. Their interaction was −50.52 points. Conditioning on successful formatting can select different cases, so the [format audit](FORMAT.md) is a sensitivity check. Mini accounted for 269 unresolved names. Allowing unambiguous letter answers reduces its objective alignment interaction to +8.07. [Primary crossover](results/label.json) · [Parser results](results/format_check.json)

**Writing follow-up.** Across 3,456 newly generated drafts on the earlier 12 dossiers, Luna's opening lexical contrast fell from 0.399 with A/B marks to 0.134 with X/Y. The difference was positive on all 12 dossiers and averaged 0.265 [0.184, 0.351]. Terra's difference was −0.008 [−0.056, 0.047]. The [measure](BRIDGE.md) is half the change in a signed word-reuse score over the first 40 whitespace-separated fields. It is sensitive to the text window. Many drafts lack an explicit marker recognized by the strict parser. The comparison concerns the instruction received, with all drafts retained. The different signs across tasks caution against treating word reuse as a measurement of correct decisions. [Full writing results](results/bridge.json)

## Numerical and decoding limitations

* [Unrestricted Qwen3](GREEDY.md) generated 1,536 answers. Zero numbered actions were readable under the planned parser. The first line began with a separate equals token in place of either combined choice token. The all-ties score of 50 is uninformative. This prevents a same-checkpoint conclusion about ordinary decoding.
* The [finite grammar](FORKS.md) enumerates 10,752 binary decisions, including all earlier action histories. When forced to choose the higher-probability admissible token, Qwen3 yields a separate target for which H_TR scores 51.33 versus 50.46 pooled, a difference of +0.88 [−0.48, +2.23]. This constraint excludes the native greedy continuation on every first action. Marginalizing the grammar scored 49.53 against hosted choices. Results against the grammar's own expected utility are mathematical checks. [Fork analysis](results/forks.json)
* [Repacking](UNIT_LAYOUT.md) Qwen3 from at most 144 to 32 paths per batch changed 1,147 of 13,824 H_TR predictions to the opposite strict direction and moved another 820 to or from ties. The re-evaluated H_TR score was 50.38 versus 50.46 pooled. The history, token and output-row audits found no mismatched positions. This [numerical sensitivity](results/layout.json) limits fine distinctions between methods. The [placement audit](PLACEMENT.md) locates all three choice-token discrepancies on the 1,120 paths whose internal placement changed.

## Reproduce the analysis

From the root of this repository run `python3 -B -S check.py`. This runs the design and scoring tests, checks the published reports and re-estimates the primary comparisons, uncertainty intervals, repeated runs, behavioral predictors and transfer analyses from the [released numerical data](../replication/). The [data guide](../DATA.md) distinguishes independent numerical replay from integrity checks on stored aggregates.

A separate verification path for custodians of the original archive checks prompt and response alignment and reruns every report, including the word-reuse measures and token history diagnostics. It is optional and the archive is excluded from this release.

```sh
python3 -B -S study/verify.py --archive /path/to/evidence.zip
```

The [offline adapter](ACQUISITION.md) reconstructs the 21,888 distinct scheduled payloads offline. The additional 6,144 requests repeated the value panel with a new queue order. Each saved response had its own provider receipt, checked for duplication before removal. The primary worker retried 15 transport failures and the repeat worker retried one. At [standard short-context prices](https://developers.openai.com/api/docs/pricing/) the saved usage totals an estimated $6.498492. Failed attempts and two calls from a separate local website check are excluded. The [CPU protocol](SCORING.md) records checkpoints, target tokenization and the empty-user control. No person contributed a judgment or assessment label. All tasks are fictional.

## Interpretation for attribution research

These experiments separate a statement about one fixed answer's probability from a statement about the decisions an input enables. The strongest supported direction for H_TR is to retain explicit task priorities and test them against controlled behavioral changes. The one-response result is exploratory, uses a known answer key and varies markedly by model. A convincing generalization test would freeze this rule and evaluate it on additional workflows in which revealing one fact changes several decisions. Neither the likelihood estimates nor the behavioral utilities here calibrate a human percentage of authorship.
