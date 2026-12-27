# Which facts would you reveal on a limited budget?

This **post-hoc** check reuses the [archived decision tables](../../research/replication/README.md). A policy chooses one of three equally sized disclosure sets. We then measure the weighted correctness of a separate, previously recorded reply to the chosen prompt. This measures the usefulness of a choice in these cases.

The [controlled contrast](../../docs/contrast.md) asks how a prompt changes the relative likelihood of two supplied continuations. The archive contains losses for one fixed correct answer per case, without matched foil losses. It supports tests of legacy H_TR and pooling only. The results below cannot establish the new contrast's performance.

## Held-out reply accuracy

| Selection rule | Reveal one fact | Reveal two facts |
| --- | ---: | ---: |
| Uniform random choice | 62.59% | 75.32% |
| Highest reader priorities | **68.82%** | **81.58%** |
| Qwen3 pooled | 61.72% | 75.69% |
| Qwen3 original H_TR | 62.75% | 74.31% |
| Qwen2.5 pooled | 64.15% | 73.70% |
| Qwen2.5 original H_TR | 66.08% | 78.27% |
| SmolLM2 pooled | 65.36% | 77.69% |
| SmolLM2 original H_TR | 61.49% | 77.64% |
| Prioritize mistakes on one all-hidden reply | 70.71% | 81.68% |

With one disclosure, targeting the writer's earlier mistakes gained **1.90 percentage points** over the priority rule. The paired 95% range was [+0.33, +3.41]. Gains by writer were −1.22 for Mini, +6.74 for Luna, +5.41 for Terra and −3.36 for Sol. With two disclosures the overall gain was **0.09 points** [−1.24, +1.30]. Differences use unrounded values. The mistake-based policy needs an answer key and one extra reply from the same writer on that case. The priority rule needs neither.

## What each policy can see

Each of 96 synthetic cases has three separately scored decisions. The three disclosure bits correspond to those decisions. The receipt bit stays zero. A budget of one allows `1000`, `0100` and `0010`. A budget of two allows `1100`, `1010` and `0110`. For each writer, apply all six permutations of priorities (3, 2, 1) to the **same** replies. These priorities are hypothetical reader preferences. The hosted writers never saw them.

- **Priority** maximizes the sum of disclosed weights. **Uniform** assigns probability one third to each eligible mask.
- **Hidden probe** maximizes the sum of disclosed weights for decisions the writer missed on draw one of `0000`. This assumes revealing a missed fact corrects its decision and leaves other decisions unchanged.
- **Fixed-target rules** use only the [archived local evaluator losses](../../research/study/METRICS.md). Both compare each eligible mask with `0000`. Pooled (`raw_full`) uses one minus the ratio of total losses, including the receipt line. Original H_TR (`graded_htr`) averages the three decision-level relative loss reductions with the reader weights. All decision baselines pass the archive's support threshold.

Pick the maximum score and split probability equally among exact ties. The fixed-target comparisons use rational arithmetic at the CSV's eight-decimal precision. There is no margin for near ties in this choice experiment. The hidden probe tied on 312 of 2,304 choices with one fact and 1,284 with two. Neither the priority rule nor the likelihood rules tied. Average the **draw-two** weighted accuracy of the tied masks, giving each equal probability. No outcome breaks a tie.

## Reproduce and interpret

Run both commands from a repository checkout. They use the Python standard library and require no models or credentials.

```sh
python -B -S -m examples.ideas.priority_check
python -B -S -m unittest discover -s tests -p test_priority_check.py
```

The replay loader checks both table hashes and schemas. [The test](../../tests/test_priority_check.py) gives the selection code only the all-hidden first replies and permitted local losses. The scoring code receives only second replies to eligible prompts. The replay uses all 96 cases, four writers and six reader policies per budget. The 2,304 choices share 96 case clusters. The paired intervals resample whole cases within each of the four families 5,000 times with seed 960612.

The second replies were held out from selection, but this analysis was designed after earlier results were known. It reuses the same prompts and cases. The intervals are conditional on the recorded calls and fixed families. They exclude future generation noise, provider drift and uncertainty from choosing analyses. No human judgments or authorship shares were measured.
