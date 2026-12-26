# Follow-up on the same Qwen3 checkpoint

The first likelihood panel motivated an exploratory test with a local responder. Replay each of the 1,536 value prompts through the same Qwen3 0.6B Q4_K_M checkpoint. The fixed-target calculation and this response run ask different questions. The first evaluates a specified four-line answer. The second lets the model choose its own continuation. The run has no human annotations or grader model.

## Decoding

Read the original 96 anchors and all 16 masks per anchor in file order. Verify every prompt digest against the reconstructed user message and its full token sequence against the corresponding teacher-forced record. Use the same single user message and closed thinking prefill. The model receives only the prompt. The reference answer and downstream weights never enter decoding.

Use `local_engine.FreeEngine` with 128 simultaneous sequences and a limit of 48 generated tokens, including any terminal token. Decode 12 consecutive batches. Clear model memory before each batch. Share only token-identical prompt prefixes. The cache can hold 20,480 history nodes, with at most 512 nodes per decoder chunk. Choose the highest full-vocabulary logit at each position. There is no grammar, template repair, rejection sampling or retry. Stop each sequence at its first end-of-generation token, or at the cap if it never emits one. Keep every response. For a response with incomplete UTF-8, retain the bytes and render the incomplete span with the replacement character in the compact export.

A matched model and prompt do not imply bitwise identical logits across evaluation and generation. Batch shapes, cache use, selected continuations and quantized numerical kernels differ. The result describes one greedy policy on these cases. It does not measure variation under repeated stochastic generation.

## Public and private outputs

The public receipt `q3_greedy_receipt.json` contains only execution metadata, digests and aggregate counts. It identifies the input, likelihood archive, checkpoint, raw response archive and compact export. The SHA-256 of a compressed archive is computed over its uncompressed bytes.

Keep the `private/` directory outside any publication bundle. Its `q3_generated.jsonl.gz` contains response text, full token IDs, conditional log probabilities including any end token, stopping labels and token-byte data. The compact `q3_replies.json` is a JSON array with `id`, `text`, and `completed`. The ID combines the case name, a period and the four visibility bits. The model's terminal token is excluded from returned text. The standard-library verifier checks both private representations, the public digest receipt and the alignment to the fixed prompts.

## Commands

First follow [the scoring instructions](SCORING.md) to create the private directory `d` and Qwen3 likelihood trace. From the scorer directory set `ANCHORS` to the exact input file and `WEIGHTS` to the local checkpoint directory. For this optional step, install the [local inference requirements](requirements-inference.txt). These commands run generation, then verify it without loading a model.

```sh
python3 -B greedy_units.py "$ANCHORS" --weights "$WEIGHTS" --threads 8 --fixed "$d/traces/q3.jsonl.gz" --directory "$d"
python3 -B -S greedy_units.py "$ANCHORS" --fixed "$d/traces/q3.jsonl.gz" --directory "$d"
python3 -B -S -m unittest discover -s . -p 'test_greedy_units.py' -v
```

Public tests use synthetic stopping cases. Setting `EXECUTABLE_ARCHIVE` enables full checks of the prompt IDs, raw response bytes, compact export and receipt against the matching private ZIP entries `traces/q3.jsonl.gz`, `local/q3_generated.jsonl.gz` and `local/q3_replies.json`. A fresh execution can yield a different digest.
