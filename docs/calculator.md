# Measuring prompt influence

The calculator asks a narrow question. **How much easier is this exact answer to predict when an evaluator sees the prompt?** The original generator can be unknown. Both evaluations use the same answer, including its earlier words at each step.

## Start with two texts

1. [Download the calculator](https://github.com/ContributionBench/human-ai-contribution/releases/download/v0.4.2/ContributionBench-Calculator.html) and open it locally in a browser with JavaScript enabled. Or run `python -m contributionbench calculator` in a checkout.
2. Choose **Clear both**. Paste the prompt and AI output. If the prompt contains source material, leave it in place to measure its effect.
3. Select **Measure influence**. The bars show how much surprise remains under each condition. Lower loss means the answer was easier to predict.
4. Use **Set priorities** to see how much the result depends on including copied facts, boilerplate or other passages. **Save scores** exports numeric JSON without the pasted text.

For a more specific question, open **Compare with another prompt**. For example, use "Write a two-sentence notice about a schedule change." as the comparison and paste the same instruction with the new date and opening hours in the main prompt box. Leave the AI output fixed. This compares the extra details with the task alone. The comparison is a complete alternative prompt. The calculator never concatenates the two prompts.

## Read a score

Let B be the total loss under the reference and C the total loss with the supplied prompt. Loss is the sum of negative natural log probabilities of the observed output, in nats. The whole-output score is the signed normalized reduction in loss, following the fixed-output approach of [Xie et al.](https://aclanthology.org/2026.acl-long.279/).

```text
H = (B - C) / B
```

A reduction from 100 to 70 nats gives +30%. A change from 100 to 110 gives −10%. Swapping the two prompts changes the denominator as well as the sign. Negative results can fall below −100%. A baseline of at most 1e-8 nats is too small for a stable score. A zero means no net change measured by this evaluator.

This is an association with predictability under a chosen model. It cannot recover who originated an idea, how much work someone did, whether a claim is correct or how much copyright anyone owns. A prompt containing the answer can score highly even if the answer came first. For effects on **correct decisions**, try the [task evaluation workflow](inputs.md) with an independent grading rule.

## Two evaluator choices

### Built-in wording estimate

This is a small, adaptive character model written in JavaScript. It runs directly on the device, with no training corpus or pretrained weights. It works best for shared phrases, names, identifiers and other literal details. It is a proxy for wording reuse. It does not reproduce a neural model's token probabilities.

The evaluator considers Unicode code points without lowercasing or stripping punctuation. Browser text boxes normalize line endings. The prompt and output must each contain 3 to 20,000 characters. A comparison prompt may also be empty.

For each next character, start from a uniform probability over Unicode scalar values. In order from zero to five preceding characters, update the prediction using the available suffix of that length.

```text
p = (count(suffix followed by character) + 4 × previous p)
    / (count(suffix with any following character) + 4)
```

Both conditions learn from the same preceding output at all orders. At orders two through five the reference also uses counts from the comparison prompt, and the other condition uses counts from your prompt. No context spans the boundary between a prompt and the answer. Each output character is scored before its counts are added. The first two characters therefore have identical losses. This makes the method especially uninformative on very short answers.

Common fragments can create positive scores for unrelated text. A paraphrase or translation may have little detectable overlap. Changing a departure time can preserve nearly all of a notice's wording. Avoid ranking authors, tasks or languages by these estimates.

### Local language model

From a checkout, install the [optional dependencies](local-models.md). Select the template suited to the checkpoint. In chat mode an empty user message with the same chat wrapper is the default reference. Plain mode requires a nonempty comparison prompt.

```sh
python -m pip install ".[gguf]"
contributionbench calculator --model model.gguf --template chatml
```

The live page sends inputs only to a server on the same computer. Press Ctrl+C in the terminal to stop it. Editing a field invalidates the displayed result. An in-flight computation may still finish before the server accepts the next request.

For batch workflows, use UTF-8 files. The CLI preserves line endings and trailing newlines. Omit `--baseline-file` to use the empty chat reference.

```sh
contributionbench score --prompt-file prompt.txt --output-file answer.txt \
  --baseline-file original.txt --model model.gguf --template chatml --json
```

The JSON excludes raw text. The Python API also returns local passage text, so handle it with the same care as the original answer.

```python
from contributionbench import influence
from contributionbench.gguf import GGUFScorer

with GGUFScorer("model.gguf", template="chatml") as scorer:
    result = influence(
        "Announce the change. The east gallery reopens March 15.",
        "The east gallery reopens on March 15.",
        scorer,
        baseline="Announce the change.",
    )
print(f"{result['score']:+.1%}")
```

For a custom model, supply a callable `scorer(prompt, units)` returning one summed negative log likelihood per passage in nats. Condition on the same preceding answer tokens in both passes. The supplied GGUF implementation tokenizes the answer separately, aligns tokens to passages and excludes end-of-generation markers. It never asks the model to generate a new answer. The default context limit is 2,048 tokens, adjustable with `--context`. Oversize inputs fail instead of silently losing text.

## Passage contributions and H_TR

A passage with baseline loss b and prompt loss c contributes `(b - c) / B` to the whole score. Multiply by 100 for percentage points. The contributions sum to the whole score before rounding. Sentence and line boundaries are approximate. Long answers are grouped into at most 64 passages. A token crossing a boundary belongs to the passage containing its last byte. If that leaves a passage empty, adjacent passages are merged.

Periods in "Dr. Lee", "U.S. President", "e.g. a sample" and "Jan. 12" usually stay inside a passage. A line break after an abbreviation still starts a new passage. Ambiguous cases such as "She returned to the U.S. Markets closed early." may join two sentences. Check the displayed boundaries before weighting. Use [explicit output units](inputs.md) when you need a specific split.

**Set priorities** computes a separate H_TR score. The calculator averages the individual passage gains `(b - c) / b` with weights 0, 1 or 3. It applies the [same coverage rule](methods.md#choose-a-measurement) as the toolkit. A passage's influence on later text remains in the model context even if its weight is zero. Changing weights changes the question. Choose weights before comparing prompts if you want a consistent evaluation.

Keep the output fixed and edit the prompt, comparison or evaluator to reuse priorities. The calculator checks each passage in order. Editing the output or receiving a different split resets the choices and displays a notice. **Clear both** and reloading the page clear the choices too. **Save scores** includes the weights, coverage and H_TR when priorities are active. Keep your own private copy of the text and evaluator settings for a repeat run.

## Reproduce the built-in examples

The four fictional examples have [saved results](../contributionbench/fixtures/pairs.json) from three local Q4_K_M checkpoints. They illustrate the sensitivity of the score to the evaluator. They are too few to establish accuracy or rank methods.

| Fixed output example | Wording estimate | Qwen2.5 0.5B | Qwen3 0.6B | SmolLM2 360M |
| --- | ---: | ---: | ---: | ---: |
| Train notice | +57.8% | +64.2% | +53.8% | +59.1% |
| Calculation | 0.0% | −23.2% | +45.0% | +40.3% |
| Revised brief | +70.9% | +77.7% | +74.7% | +69.9% |
| Chinese notice | +51.4% | +60.7% | +43.3% | +59.0% |

The revised brief uses its supplied comparison prompt. All other examples use an empty reference. The calculation asks for the product of seventeen and nineteen, with the fixed answer "323". The answer is correct even though the evaluators disagree on the direction of the change.

The recorded runs used the [checkpoint registry](../research/study/unit_archive.py), ChatML for Qwen2.5 and SmolLM2, the qwen3 template for Qwen3, a 2,048-token context and two CPU threads. See the [runtime details](local-models.md#reproducibility). Saved scores apply only to the original inputs. They disappear when you edit the text.
