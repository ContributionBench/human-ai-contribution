# Where the Qwen3 scores differ

The first action-tree run differed from the full-answer run even at decision tokens with the same required history. Across 4,608 true-choice positions the mean absolute difference was 0.4300 nats and the maximum 3.6737. This prompted a post hoc routing audit and a second full-answer execution.

## Token and event alignment

The three answer tokens occur at zero-based indices 1, 4 and 7 of the fixed Qwen3 target. Each is a single token containing both the equals sign and the selected letter. For all 1,536 prompts, each fork's full-vocabulary log probability of the true choice is compared with the corresponding fixed-target token loss after negating the loss. These comparisons use the answer-key history at the later positions. They precede the two-way probability normalization.

The audit reconstructs each sequence by reading node memberships in decoder order, independently of the code that selects logits. It checks contiguous positions, agreement on the prior node at every shared position, the complete history preceding each prediction, the expected next token and its location in the stored route. A merge following diverged histories would fail the prior-node check. The action-tree check visits all seven histories of each prompt and confirms both token IDs at the same conditioning position.

The second full-answer pass uses the same weights, sorted prompt and target IDs, eight threads, 3,072-node context, 768-token decoder chunks and 144-sequence engine capacity. Only the path packing limit changes from the engine capacity to 32. The first pass used 24 packed groups, and the second used 48. An additional read-only diagnostic after scoring each chunk compares the memory address returned for each sparse logit index with the contiguous output buffer at the corresponding emitted-row ordinal. It tests the alternate execution's row lookup. The original pass had no such instrumentation.

## Display syntax and choice support

At the initial action fork, the median total full-vocabulary probability on the two canonical tokens is 0.002145. It is below 0.01 on 1,134 of 1,536 prompts. The median rises to 0.3453 and 0.9202 at the next two forks across all possible prior histories, counting each history equally. These later medians describe the examined histories without weighting them by the probability of reaching each one.

Every unrestricted response began with the digit token `1`, followed by a standalone equals-sign token. None of the 1,536 responses selected either canonical combined token at this point. No decoded response opened with `1=A` or `1=B`. A more permissive opening screen using the pattern below also had no matches.

```python
r"1\s*[:=]\s*[AB]\b"
```

This screen tests the start of the text. It does not decide whether a later line or a different answer representation is useful. The restricted decoder renormalizes two alternatives that exclude the observed greedy continuation on every first decision. This distinction remains even if the numerical estimates were exact.

## Reproduce

The public aggregate is `q3_layout.json`. The matching private ZIP supplies `traces/q3.jsonl.gz`, `traces/q3_32.jsonl.gz`, `local/q3_forks.jsonl.gz` and `local/q3_generated.jsonl.gz`. Set `EXECUTABLE_ARCHIVE` to its path for the archive-backed test. Without it only the synthetic routing tests run.

```sh
python3 -B -S -m unittest test_layout_units
```

For a fresh experiment, first reproduce [the full-answer scores](SCORING.md), [greedy decoding](GREEDY.md) and [the action tree](FORK_SCORING.md) with the same private working directory. The following commands create an additional trace and recompute the aggregate.

```sh
python3 -B score_units.py "$ANCHORS" "$WEIGHTS" q3 --threads 8 --path-limit 32 --out "$d/traces/q3_32.jsonl.gz"
python3 -B -S layout_units.py "$ANCHORS" "$d/traces/q3.jsonl.gz" "$d/traces/q3_32.jsonl.gz" "$d/private/q3_forks.jsonl.gz" "$d/private/q3_generated.jsonl.gz"
```
