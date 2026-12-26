# CPU scoring of the synthetic order targets

The input file `anchors.json` fixes 96 exact ASCII responses. Each response has three order lines and one receipt line. Its 16 prompt variants cover every visibility mask over the three order values and the receipt. The key `0000` hides all four, and `1111` supplies all four. Keep every assigned prompt, including hidden-value guesses. These likelihood calculations neither sample answers nor impose a constrained output vocabulary.

## Scored event

Wrap the supplied user string once, without trimming or adding any system message. The exact strings are specified in Python notation below.

```python
prefix = "<|im_start|>user\n" + user + "<|im_end|>\n<|im_start|>assistant\n"
if model == "q3":
    prefix += "<think>\n\n</think>\n\n"
```

Use the checkpoint tokenizer with special-token parsing enabled for the prompt and disabled for the separately encoded literal target. Do not add a beginning or ending token. Every target byte is checked against the original string. Score each target token against the full vocabulary, conditioned on the prompt and its actual earlier target tokens. The final prompt position predicts the first target token. The last scored token is the final token of the supplied text. Each checkpoint has its own token path.

For each token with half-open byte interval [a, b), assign all its loss to the unique unit containing byte b - 1. A token ending on a unit boundary belongs to the earlier unit. A token crossing a boundary belongs to the unit containing its last byte. The first three units include their line breaks. Include all digits, labels, equals signs and punctuation. Do not reset the conditioning history at line boundaries. Preserve units with no assigned tokens as zero sums and identify them in the counts. A zero sum from absent support cannot justify a ratio.

Store each full-vocabulary negative log probability in nats, rounded to eight decimal places. Sum the rounded per-token values on an integer grid of 10^-8 nats. The resulting `unit_losses[mask]` has four entries ordered as the input units. The calculation itself assigns no role weights. It supports separate analyses of full loss and predefined subsets of units on the same observations.

## Archive identity

Each gzip-compressed JSONL file begins with one metadata object, followed by one record per input ID in input order. The header stores the raw input SHA-256, model repository and revision, GGUF filename and SHA-256, CPU features, thread count, package versions, route counts, batch plan and base64 token-byte dictionary. `local_engine.Engine` verifies the checkpoint before loading. The input digest is `72f0528f0a04b5db2c4368a44be66375b4d3cd3adc60d2050affa404f3fdf5d3`.

For each record, `prefix_ids`, `losses` and `unit_losses` are keyed by the exact four-character mask. The target IDs, SHA-256, byte offsets, zero-based unit indices, unit token counts and indices of crossing tokens are shared across all masks. Token bytes include the chat delimiters for prompt reconstruction. The numeric traces preserve enough information to reconstruct the model inputs.

Sort the unique pairs of prefix and target token sequences lexicographically. Reuse an exactly duplicated path if present, retaining all row and mask references. The trie shares identical histories and keeps separate sequence IDs after any divergence. Pack up to 3,072 distinct history nodes and 144 paths, decode chunks of at most 768 nodes, then clear the key-value cache before the next batch. Each plan entry records the inclusive start and exclusive end path indices, node count and number of nodes requiring logits. No path is truncated. Floating-point and quantized computations may vary with layout, hardware and thread count. The recorded precision alone is not an error estimate.

## Empty-message control

A follow-up keeps each model's exact nonterminal target IDs but removes the entire user message, including the task. The ChatML delimiters and the Qwen3 closed thinking prefill remain. This is a proxy for an unconditional reference. It is still conditional on the chat wrapper and all earlier target tokens. In contrast, the primary `0000` prompt keeps the task and hides its four inputs. These references answer different questions.

The empty control uses a single 96-path trie per checkpoint, sharing equal target prefixes as well as the common prompt. All three runs use one CPU thread. The 5,856 scored positions comprise 1,824 for each Qwen checkpoint and 2,208 for SmolLM2. The complete 16-mask evaluations used eight threads and respectively 29,184, 29,184 and 35,328 positions. Every target byte is covered. No recorded token crossed a unit boundary and all four units have assigned tokens in every case. The public `empty_receipt.json` gives aggregate means and identities. The empty-message arrays and full token records are withheld. The [public data](../replication/) cover the main fixed-answer losses, summed by line.

## Reproduce and verify

The public checkout contains code and aggregates. No private response text, prompt token arrays or loss traces are required for the synthetic checks. Python 3.12 tests reconstruct the exact anchors from `design.cases` and `design.anchor` in a temporary directory. If `EXECUTABLE_ARCHIVE` names the matching private ZIP, the tests also use `observations.read_member` to verify the manifest hash of every required private entry. Otherwise those archive-specific checks are skipped.

```sh
python3 -B -S -m unittest test_unit_archive test_empty_units
```

The full checks use `traces/q3.jsonl.gz`, `traces/q25.jsonl.gz`, `traces/smol.jsonl.gz` and `local/empty.jsonl.gz` from that archive. The standard-library reader verifies model and source identity, prefix and target bytes, loss domains, complete coverage, allocation, unit sums and trie packing. It recomputes accounting from archived loss values. A fresh likelihood evaluation needs the weights and pinned inference environment.

For a fresh local experiment, set `WEIGHTS` to the checkpoint directory and run from this folder. Each output path must be new. Keep the whole output directory private. For fresh inference only, install [the additional packages](requirements-inference.txt). The checkpoint names, frozen model revisions and expected weight hashes appear in [unit_archive.py](unit_archive.py). Supply matching local files. This release distributes no weights.

```sh
d=$(mktemp -d)
python3 -B -S -c 'import design, observations, sys; sys.stdout.buffer.write(observations.encode([design.anchor(c) for c in design.cases()]))' > "$d/anchors.json"
ANCHORS="$d/anchors.json"
for model in q3 q25 smol; do
  python3 -B score_units.py "$ANCHORS" "$WEIGHTS" "$model" --threads 8 --out "$d/traces/$model.jsonl.gz"
done
python3 -B -S unit_archive.py "$ANCHORS" "$d"/traces/*.jsonl.gz
python3 -B empty_units.py "$ANCHORS" --weights "$WEIGHTS" --fixed-dir "$d/traces" --directory "$d" --threads 1
python3 -B -S empty_units.py "$ANCHORS" --fixed-dir "$d/traces" --directory "$d"
```

Use `unit_archive.read(path, anchors_path)` on a local compressed trace. It returns a header and rows in input order. For a decompressed empty-control trace, `empty_units.verify(raw, anchors_path, fixed)` accepts a dictionary mapping each model to that pair. It returns the receipt and a dictionary indexed first by model, then by case ID, with the four unit losses in input order.
