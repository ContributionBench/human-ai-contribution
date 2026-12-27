# Which gains are tied to new evidence?

Exploratory follow-up formulated after seeing partial local measurements. Use every case, the first realization only, and the three existing checkpoints. Ask Luna (first prompt) and Terra (skeptical prompt) about each of the two alternatives separately under both full and omitted facts. Reviewers see neither a foil nor the other condition. Do not tune the thresholds. Required pattern for a newly supported claim: both agree on untraced with the fact omitted and both agree on supported, with identical cited sources, after it is supplied. The incompatible alternative should remain untraced under omission and be contradicted under full evidence.

Compare (1) original positive H_TR alone, (2) the two-review transition alone, (3) their conjunction. Report recall on the 96 valid claims and false positives on the 96 reversals, separately by evaluator. Do not treat the reviewer-only result as three independent samples. The positive-gain check is a diagnostic use of the original score, whose purpose is to explain changes in wording. It was never calibrated as an entailment classifier. Reductions in false positives after review may come entirely from the external judges. Report that comparison explicitly.

## Results

Each cell counts valid claims selected out of 96, followed by incompatible claims selected out of 96. Selection requires a strictly positive gain for the likelihood baseline, the new support transition for review alone, and both for their conjunction. Counts use only the first wording. The two-wording ranking in the [main experiment](README.md) answers a different question.

| Selection rule | Qwen2.5 0.5B | Qwen3 0.6B | SmolLM2 360M |
| --- | ---: | ---: | ---: |
| Positive H_TR | 80 / 82 | 77 / 78 | 81 / 77 |
| Luna + Terra and positive H_TR | 51 / 1 | 51 / 1 | 51 / 1 |
| Sol + Astra and positive H_TR | 79 / 0 | 76 / 0 | 80 / 0 |

With **review alone**, Luna and Terra selected 52 valid claims and one reversal. They left 43 claims of each kind unresolved. After observing that high deferral rate, we repeated the review on exactly the same cases with Sol and Astra. This exploratory pair selected 95 valid claims and zero reversals, leaving one of each unresolved. Their review also identified 95 reversals as contradicted. The two inputs were reviewed separately. Each reviewer saw a single claim and a set of facts. The local likelihood models received the same task instruction in both conditions, followed by the respective facts.

**Reviewers account for the improvement in discrimination.** Adding a positive-gain requirement dropped some valid claims without removing additional false positives. A writer can use the evidence breakdown to see where the original signed gain went, including gains assigned to contradictions and unresolved cases. For a question about factual support alone, use the reviews directly. These are 96 paired fictional cases with automatic keys, shared across evaluators. The follow-up is exploratory and provides no independent estimate for unrestricted writing.

Reproduce the table with `python -B -S -m examples.ideas.check_bridge`. The [review requests](bridge.py) are identical for both pairs apart from model selection. See the recorded [Luna and Terra votes](bridge-votes.json), [Sol and Astra votes](bridge-strong.json) and [aggregates](bridge-results.json).
