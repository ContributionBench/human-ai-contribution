# Score or generate answers with a local GGUF model

A fixed-answer run asks how much each prompt field changes the probability of one specified answer. For example, a dispatch code might make the last line easy to copy even when the model is uncertain which plan to select. To check whether the model actually selects the right plan, [generate answers](#generate-and-grade-answers) for the same masks.

## Run the example

From the project root, install the optional dependencies in your Python environment. A source build of `llama-cpp-python` may require CMake and a C++ compiler. Supply a trusted local, decoder-only GGUF checkpoint. The package includes no weights and scoring makes no network requests.

```sh
python -m pip install ".[gguf]"
python -m contributionbench init case.json
python -m contributionbench plan case.json --method exact
python -m contributionbench run case.json --method exact \
    --model /path/to/model.gguf --template chatml \
    --trace losses.json --html report.html
```

The example has three optional fields, so exact Shapley attribution uses eight distinct prompts. Choose new output paths for each run. To reuse those losses after changing only the unit weights, run the following command.

```sh
python -m contributionbench run case.json --method exact --observations losses.json
```

## Choose the prompt format

| Template | Prefix before the answer | Tested checkpoint |
| --- | --- | --- |
| `chatml` (default) | One user turn and the assistant opening | Qwen2.5-0.5B-Instruct, SmolLM2-360M-Instruct |
| `qwen3` | ChatML with an empty, closed thinking block | Qwen3-0.6B |
| `plain` | The nonempty prompt exactly as supplied | All three in completion mode |

The explicit templates keep prompt formatting fixed across interventions. The scorer ignores any chat template embedded in the model. There is no automatic system message. The two chat formats construct the prefix as follows.

```python
prefix = "<|im_start|>user\n" + prompt + "<|im_end|>\n<|im_start|>assistant\n"
if template == "qwen3":
    prefix += "<think>\n\n</think>\n\n"
```

The scorer checks that the model recognizes the ChatML delimiters as individual tokens. Choose a template supported by your checkpoint. The user text and joined answer must exclude NUL bytes, `<|`, `<think>` and `</think>`. Include any desired spaces and line breaks yourself, especially at the end of a plain prompt.

## Use the Python API

Set the local path below and use the example case created above. A single scorer can handle all masks sequentially.

```python
from pathlib import Path
from contributionbench import Case, audit
from contributionbench.gguf import GGUFScorer

case = Case.from_json(Path("case.json").read_text(encoding="utf-8"))
model = "/path/to/model.gguf"
with GGUFScorer(model, template="chatml", context=2048, threads=2) as score:
    # Inspect one prompt with all three fields visible.
    losses = score(case.prompt("111"), case.targets)
    print(losses, score.unit_token_counts, score.crossing_tokens)

    def evaluate(prompt):
        return dict(zip(case.units, score(prompt, case.targets), strict=True))

    result = audit(case, evaluate, kind="losses", method="exact")

print(result["attributions"])
```

The direct call returns one sum of negative log probabilities in nats per unit, in input order. For the example, `case.targets` is `["Atlas\n", "QZ8472"]`. The first unit includes the newline. The second unit is scored even with zero weight because the pooled calculation still uses it. Keep a separate scorer for each concurrent worker.

## What the numbers mean

The scorer tokenizes the prompt and literal answer separately, adding no beginning or end token. It concatenates the answer units before tokenizing so a different unit split cannot change the token sequence. It checks that both sequences reconstruct their original UTF-8 bytes. Tokenizers that normalize or insert characters can fail this check.

The final prompt position predicts the first answer token. Each subsequent prediction uses the prompt and every actual preceding answer token, including earlier units. The scorer clears model memory between prompts and evaluates the full vocabulary in batches of at most 128 positions. For target token `t` and logits `z`, the scorer calculates this loss in nats.

```text
max(z) - z[t] + log(sum(exp(z - max(z))))
```

A lower loss means this exact continuation was more probable. It can still differ from the model's preferred answer. Tokenizers can segment identical text differently, so compare interventions within a fixed model and template.

Every token contributes its full loss to the unit containing its last UTF-8 byte. A token ending exactly on a boundary goes to the earlier unit. After a successful call, `score.crossing_tokens` gives the zero-based indices of tokens spanning a boundary and `score.unit_token_counts` gives the count assigned to each unit. Crossings can shift credit between units. If any unit would receive no tokens, scoring stops. Move the boundary or merge neighboring units and reevaluate every mask.

The default budget covers 2,048 tokens including the formatted prompt and the complete answer. Overflow stops the run without truncation. Use `--context` to adjust the budget within your model and memory limits. The CPU thread count defaults to two and can be set with `--threads`.

## Generate and grade answers

Use `--generate` when each target unit is one nonblank line. The same prompt format and field masks now drive free generation.

```sh
python -m contributionbench run case.json --method exact \
    --model /path/to/model.gguf --template chatml \
    --generate --max-tokens 128 --trace scores.json
```

For a completed response, the CLI compares each line with the target unit at the same position. It strips surrounding whitespace and awards 1 for an exact match and 0 otherwise. Missing lines score 0. Extra lines do not earn points or shift the expected positions. An extra leading explanation can therefore cause every expected line to miss. For tasks that accept multiple valid phrasings, supply your own scoring function through `audit`.

**A response that reaches the token cap before an end token scores zero on every unit.** For example, the prefix "Hello" can match a key even though the next token would change the answer. The CLI includes the failed response in the comparison and reports the counts of truncations and line-count mismatches. Increase `--max-tokens` and, if needed, `--context` before rerunning all masks under the same conditions.

New generation traces store a boolean `truncated` on every score row and omit the response text. The JSON result lists `truncated_masks` in evaluation order. Replay uses only the requested masks and preserves their flags. A trace with incomplete flags or nonzero scores on a truncated row is rejected. Older traces with no flags keep their saved scores. Their truncation history cannot be recovered.

The `select` command skips truncated candidates even when the threshold is zero. Its tested count and completeness refer to eligible masks. Selection requires a completed full prompt as the comparison. If the full prompt was truncated, rerun at a higher token cap.

The Python interface gives you the completion before line grading. This example uses `case` and `model` from the [scoring example](#use-the-python-api).

```python
from contributionbench.generate import GGUFGenerator

with GGUFGenerator(model, template="chatml", max_tokens=128) as generate:
    completion = generate(case.prompt("111"))
    print(repr(completion), generate.truncated)
```

Greedy generation chooses the highest logit from the full vocabulary at each step, conditioning on the model's own preceding tokens. The first end-of-generation token stops decoding and is omitted. If the cap is reached first, the call returns the available text and sets `truncated` to `True` for that call. The entire prompt and the requested cap must fit the context. The generator preserves whitespace, including line breaks. It decodes UTF-8 once across all generated bytes and replaces any invalid or incomplete sequence with U+FFFD. Small changes in logits can change an early choice and every subsequent token.

## Reproducibility

The `gguf` extra pins `llama-cpp-python` to 0.3.38 because the scorer accesses model internals and low-level decoding functions that can change between releases. It accepts NumPy 1.26 through 2.x. CPU tests used Python 3.12.16 and NumPy 2.3.5 with all three Q4_K_M checkpoints in the [study registry](../research/study/unit_archive.py).

Record the checkpoint hash, template, runtime versions, hardware, context and thread count separately. A numeric trace identifies the case and stores per-mask losses or scores. Replay it to reproduce the calculation without running the model again.

Fresh inference can vary with hardware, quantized CPU kernels and batch layout. In a CPU rerun of the [eight example prompts](../contributionbench/fixtures/case.json) with two threads and a 512-token context, individual unit losses differed from the saved demos by up to 1.73 nats across the three checkpoints. Small differences can reverse close rankings.

The [original study](../research/study/SCORING.md) also shared prefixes across prompts and rounded token losses to eight decimal places. This scorer evaluates one prompt at a time and sums unrounded losses.

### Run the optional CPU tests

After installing `.[gguf]`, run this command from a source checkout with one trusted checkpoint from the registry. The tests verify its SHA-256 before loading it and select the matching chat template. They download nothing and skip when the variable is unset.

```sh
CONTRIBUTIONBENCH_TEST_GGUF="/path/to/model.gguf" \
    python -B -m unittest discover -s tests -p 'test_native_gguf.py' -v
```

The [integration tests](../tests/test_native_gguf.py) compare each unit's loss with the high-level `Llama.eval` API using the same runtime and checkpoint. The tolerance is 0.01 nats per unit on a 132-token case that crosses a batch boundary. The tests also check UTF-8 token alignment, context overflow, greedy generation and exact replay of the eight live example measurements. They check that including the dispatch code consistently lowers its loss, allowing individual losses to vary across machines.
