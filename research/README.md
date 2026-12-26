# Decision benchmark and replication materials

[Back to the toolkit](../README.md)

**Which details in a prompt help a model make better decisions?**

A dispatcher has three orders and a receipt. Revealing the receipt number makes the exact reply easier to predict. Revealing a delivery constraint could change which appointment works. How well can a likelihood score tell those contributions apart?

This project compares two ways to value a prompt detail. One measures how much easier it becomes to produce a fixed answer. The other measures how often a model makes the right decisions after seeing that detail. The benchmark has **96 synthetic cases, four task families and 28,032 recorded model responses** across four panels. All grading uses executable rules. No human annotation was collected.

[Read the study](study/README.md) · [Explore the design](docs/background.md) · [Reproduce the results](replication/README.md) · [See what data are included](DATA.md)

## Main finding

Giving important answer lines more weight did **not** reliably improve predictions. Graded H_TR and a pooled Xie-style score both ranked two equally sized disclosures near the 50-point tie baseline. A simpler rule that adds the priorities of the revealed decisions scored **58.60**. Each comparison earns 100 for a correct ranking, 0 for a reversal and 50 if either side ties.

![Graded H_TR minus pooling in ranking points. Qwen3 scored −0.85, Qwen2.5 +1.74 and SmolLM2 +1.13. Each paired 95% interval includes zero.](assets/ranking.svg)

The comparison uses a task with all values hidden as the baseline. This adapts the information ratio in [Xie et al., Measuring Human Contribution in AI-Assisted Content Generation](https://aclanthology.org/2026.acl-long.279/). It tests whether scores predict useful disclosures. These results cannot determine a person's share of authorship.

**A clue from the model's own mistakes.** In an exploratory test we asked a model to guess with every value hidden. We then used the answer key to predict which disclosures would correct a mistake. On a second draw, this rule scored **63.62**, compared with **58.26** for the priority rule. Luna and Terra accounted for the gain. Mini and Sol scored slightly lower with the extra information. [See the per-model comparisons](study/PROBE_VALUE.md).

## Try it offline

Download the repository, extract it and open [docs/index.html](docs/index.html) in a browser. Change the evaluator, swap priorities between readers or compare shared and separate label alphabets. The page contains its data and makes no network requests.

To verify the results, run this command in the `research/` directory with Python 3.12. It uses only the standard library.

```sh
python3 -B -S check.py
```

The command runs the tests, checks all 11 stored reports, recomputes selected results from numeric tables and compares the dashboard data with their sources. Seven tests require the original response archive and are skipped in the public release. No credentials, model downloads or paid requests are needed.

## Explore the evidence

| Question | Start here |
|---|---|
| Which tasks have unique answers, and what did the models see? | [Design](study/PLAN.md) and [offline request reconstruction](study/ACQUISITION.md) |
| How do H_TR and pooling differ? | [Scoring rules](study/METRICS.md) and [reader priorities](study/ROLES.md) |
| Can unrelated formatting letters steer a choice? | [Label crossover](study/README.md#when-labels-leak-into-choices) and [writing follow-up](study/BRIDGE.md) |
| Do predictions transfer to a new family of tasks? | [Held-out families](study/TRANSFER.md) |
| How much can one conversation establish about the first instruction? | [Exact multi-turn example](conversation/README.md) |

The study uses four specific task generators. Its intervals resample whole cases within these families. Rankings can change across draws and inference settings. See [numerical and decoding limitations](study/README.md#numerical-and-decoding-limitations) before generalizing.
