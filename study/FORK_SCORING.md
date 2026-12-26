# Qwen3 probabilities at the three decision points

This is an exploratory check on the fixed-answer study. It reuses the 1,536 value prompts and the same Qwen3 0.6B Q4_K_M checkpoint. The model sees the original receipt cue, if supplied in the prompt. No receipt is scored. The question is how probabilities over the three choices change if a decoder enforces the numbered response syntax and restricts each choice to its two canonical continuations.

## What the decoder assumes

Use the single user message and closed thinking prefill of the fixed-answer scorer. Verify every prefix against the archived token IDs. In this vocabulary, the equals sign and letter form **one token**, either `=A` (46623) or `=B` (54526). The digit is supplied before this token. For example, the answer prefix for an A, B, A sequence has these pieces.

```python
["1", "=A", "\n", "2", "=B", "\n", "3", "=A"]
```

Each of the eight possible triples must reproduce its canonical tokenization. The true triple must also match the first eight IDs of the full fixed target. Appending a separately tokenized equals sign before the fork would change the history and generally change the score.

At each decision point record the two full-vocabulary natural log probabilities in A, B order. They are stored to eight decimal places. The seven histories are the empty string, A, B, AA, AB, BA and BB. After each of the first two decisions force a newline and the next digit. Stop at the third choice. Fixed digits and newlines condition the model without contributing factors to the action distribution. Mass outside the two allowed continuations is discarded locally at each fork.

Let q(A | h) and q(B | h) be the two probabilities obtained by subtracting the larger log probability, exponentiating and normalizing the pair. Start with probability one on the empty history. For every history of length i - 1, multiply its probability by each conditional branch probability to obtain both successor masses. Their total must remain one. Summing the A successor masses gives the marginal A probability at decision i. This marginalizes all prior actions under the restricted policy. It does not reweight whole completed answers by how likely the model finds the forced syntax.

The second statistic is q(A | h) evaluated only at the actual answer key's earlier decisions. For the first decision the two statistics coincide. At later decisions the second statistic provides the correct previous responses even when the current prompt withholds the corresponding inputs. This is a teacher-forcing diagnostic. It cannot represent the model's ordinary uncertainty about its own earlier choices. Neither statistic identifies the unrestricted greedy answer, compliance with the format or a semantic relevance score.

## Computation and checks

Each prompt requires four distinct length-two histories. The prefix trie shares the earlier histories. Each row queries seven logit vectors and retains two log probabilities from each. A batch of 32 prompts therefore uses 128 sequence IDs. The panel comprises 48 batches, 10,752 forks and 21,504 recorded probabilities.

The public receipt `q3_fork_receipt.json` records source and checkpoint identities, execution metadata, counts, archive digests and same-history numerical differences. For each of 4,608 true-choice positions, compare the original full-vocabulary log probability at the canonical decision token with the one obtained in the new execution at the same history. This comparison precedes branch normalization. A change in batch shape or CPU execution can shift quantized model scores even when the inputs are identical. The observed differences do not bound all possible execution errors.

The private `q3_forks.jsonl.gz` contains an execution header followed by rows keyed by `case.mask`. Each row has `id`, `prompt_sha256`, `truth`, `logp` keyed by history, `marginal_A` and `truth_prior_A`. The compact private JSON array `q3_fork_probs.json` keeps the ID, three-letter truth string and both three-element A-probability arrays. The private ZIP stores the raw log under `local/q3_forks.jsonl.gz`. The compact export is derived from those rows.

## Reproduction

Use the private directory `d` and Qwen3 trace created by [the unit scorer](SCORING.md), with the input path in `ANCHORS` and the local checkpoint directory in `WEIGHTS`. Keep `private/` separate from distributed files. The second command uses the standard library to verify all private rows and recompute the marginals and summary. Synthetic tests check branch support and exact enumeration without private data. Setting `EXECUTABLE_ARCHIVE` enables checks of the full trie histories and the receipt against the private ZIP.

```sh
python3 -B fork_units.py "$ANCHORS" --weights "$WEIGHTS" --threads 4 --fixed "$d/traces/q3.jsonl.gz" --directory "$d"
python3 -B -S fork_units.py "$ANCHORS" --fixed "$d/traces/q3.jsonl.gz" --directory "$d"
python3 -B -S -m unittest discover -s . -p 'test_fork_units.py' -v
```
