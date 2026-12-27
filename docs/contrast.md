# Does a prompt favor one answer over a plausible alternative?

### Run with measured losses

From the repository root, try the [two wordings of a debt obligation](../examples/ideas/contrast.json) scored with Qwen3-0.6B. No installation, key or model is required for the replay.

```sh
python -m contributionbench contrast examples/ideas/losses.json
```

The original H_TR for the two true continuations is +28.68%. The target's average share of the two candidate likelihoods rises by 9.18 percentage points. The two wordings move in opposite directions. Inspect the individual shifts with `--json -`. To run the text project on your own [local evaluator](local-models.md), use `python -m contributionbench contrast examples/ideas/contrast.json --model /path/to/checkpoint.gguf --template qwen3` with an appropriate template.

For an independent assessment of which gains have new supporting evidence, see [evidence by claim](evidence.md). The [experimental comparison](../examples/ideas/README.md) reports both favorable and unfavorable findings.

## Interpret a contrast

Suppose an answer says "Use the train." The prompt may make that sentence easier to predict simply because it asks for a travel recommendation. Score "Use the bus." as a foil to check whether the prompt also favors the train **relative to that alternative**. Repeat with a second wording to see how much the result depends on phrasing.

`contrast_htr` is an experimental, retrospective comparison. It requires a choice of reference prompt, alternatives and priorities. It measures relative support for the supplied strings under one evaluator. It cannot identify who first had an idea, estimate an authorship percentage or tell you how often a model will make the correct decision in free generation.

## Try a numerical example

The following invented losses are in nats. Every vector is in **[target, foil]** order. Each row compares the same two continuations under both conditions.

```python
from contributionbench.contrast import contrast_from_losses

rows = [{
    "id": "route",
    "weight": 1,
    "pairs": [
        {"reference": [4, 4], "prompt": [3, 2]},
        {"reference": [4, 4], "prompt": [2, 3]},
    ],
}]
result = contrast_from_losses(rows)
assert result["weighted"] == 0.375
assert result["pooled"] == 0.375
assert result["coverage"] == 1
assert result["contrast"] == 0
assert result["disagreeing_units"] == ["route"]
```

| Wording | Original target gain | Reference share | Prompt share | Shift |
| --- | ---: | ---: | ---: | ---: |
| "Use the train." vs "Use the bus." | 25.0% | 50.0% | 26.9% | −23.1 points |
| "Take the train." vs "Take the bus." | 50.0% | 50.0% | 73.1% | +23.1 points |

Both target sentences became easier to predict. For the first pair the foil gained more. The two shifts cancel, and the disagreement is important to report alongside the zero average.

To use the CLI, save the value of `rows` above as a JSON array in `losses.json`. Run `python -m contributionbench contrast losses.json --json -` to see the full report on standard output. Omit `--json -` for the three-line summary.

## Score your own continuations

This example uses the same artificial losses. Replace the callback with an open [GGUFScorer](local-models.md) or a deterministic scorer returning a one-element sequence with the **sum** of the continuation's negative natural log probabilities.

```python
from contributionbench.contrast import contrast_htr

reference = "Choose the faster option, train or bus. Travel times are unavailable."
prompt = "Choose the faster option, train or bus. The train takes 1 hour and the bus 2."
units = [{
    "id": "route",
    "weight": 1,
    "pairs": [
        ["Use the train.", "Use the bus."],
        ["Take the train.", "Take the bus."],
    ],
}]

def scorer(context, continuations):
    text, = continuations
    table = {"Use the train.": 3, "Use the bus.": 2,
             "Take the train.": 2, "Take the bus.": 3}
    return [4 if context == reference else table[text]]

report = contrast_htr(reference, prompt, units, scorer)
assert report["units"][0]["wording_disagreement"]
assert report["units"][0]["pairs"][0]["contrast"] < 0
```

Every distinct continuation is scored separately, once under each condition. A pair with two new strings costs four scorer calls. The callback receives the prompt and a list containing exactly one string. If earlier answer context is needed, keep it identical in both alternatives and both conditions. The scorer must preserve the same tokenization of each continuation across prompts. If the scorer exposes `unit_token_counts`, a count change raises an error. Equal counts alone cannot establish matching token IDs.

The returned report contains unit IDs, losses and diagnostics. Choose anonymous IDs when sharing results. The scorer has access to your texts. Keep the exact prompts, continuations, model version, tokenization and settings privately for reproducibility.

For local scoring through the CLI, put the values of `reference`, `prompt` and `units` above into a JSON object with those three keys. Save it as `choices.json` and choose an unused path for the report.

```sh
python -m contributionbench contrast choices.json --model /path/to/model.gguf \
    --template chatml --json report.json
```

## Read the scores

For a target loss T and foil loss F, the target's normalized likelihood share is

$$
p(T,F) = \frac{\exp(-T)}{\exp(-T)+\exp(-F)} = \frac{1}{1+\exp(T-F)}.
$$

Use the losses under the reference to obtain $p_0$ and the prompt to obtain $p_1$. The signed `contrast` is $p_1-p_0$, bounded by −1 and 1. Multiply by 100 for a change in percentage points. Adding the same loss reduction to both strings leaves the contrast unchanged. Near saturation the calculation preserves some tiny shifts even when `p_reference` and `p_prompt` both round to 1.

Each unit averages its pair shifts. The overall result averages the unit means with the supplied weights. A unit with three wordings receives the same total weight as a unit with one wording if their weights match. Every supplied row counts, including repeated rows. A zero-weight unit still has its own diagnostics.

| Field | Interpretation |
| --- | --- |
| `target_delta_nats`, `foil_delta_nats` | Reference loss minus prompt loss. Positive values mean the respective string became easier to predict. |
| `target_component`, `foil_component` | How much changing each loss contributes to the signed shift. Their sum equals `contrast` up to rounding. |
| `min_contrast`, `max_contrast` | Smallest and largest shifts among the unit's pairs. |
| `wording_disagreement` | True if at least one shift is positive and another negative. A single pair gives null. `disagreeing_units` includes every flagged ID, even at zero weight. |
| `target_gain`, `foil_gain` | Per-pair relative reductions in each string's loss. Reference loss at or below 10⁻⁸ nats gives null for that string's ratio. |
| `weighted`, `coverage` | [Original H_TR](methods.md) on target strings only. Each rendering gets its unit weight divided by that unit's pair count. Coverage is the supported fraction of this weight. Below 99% the ratio is null. Otherwise retained weights are renormalized. The contrast uses all pairs. |
| `pooled` | One minus the sum of prompt target losses divided by the sum of reference target losses. All target rows count, including screened and zero-weight rows. A zero denominator gives null. Units with more wordings can influence this control more. |

The two components average both possible orders of replacing the reference losses with the prompt losses. For example, the target component is

$$
\frac{p(T_1,F_0)-p(T_0,F_0)+p(T_1,F_1)-p(T_0,F_1)}{2}.
$$

The mixed loss pairs are arithmetic intermediates. They do not represent interventions on people or independent observations. The original ratios refer to the target strings scored independently. A [field audit](methods.md) that instead scores several sequential lines of one long answer may yield different losses because later lines have extra context.

## Design and limits

- Choose the target, foils, weights and reference before reading the scores. Keep task instructions and reply format fixed. Use several plausible wordings that preserve the same decision and change only the relevant fact within each pair.
- Prefer mutually exclusive alternatives with similar lengths, syntax and punctuation. Avoid one string being a prefix of the other. Unequal token counts, extra facts or differences in fluency can change the result. A pair can have a large relative shift even when both continuations are very unlikely.
- Keep each unit's direction consistent. Changing the meaning of the foil across pairs mixes sensitivity to wording with sensitivity to the alternative. The software checks string validity and distinctness. Semantic equivalence and task correctness require a separate check.
- Inspect both components. A positive shift can come entirely from making the foil less likely. Review the range as well as the disagreement flag, which uses strict signs and can respond to very small numerical differences. Multiple wordings are sensitivity checks on one unit.
- To evaluate practical effects, freeze the scoring rule and compare its predictions with [graded outcomes on fresh cases](suites.md). Use independent case groups for uncertainty estimates and keep repeated wordings together. The [archived disclosure experiment](../examples/ideas/PRIORITY.md) illustrates this separate outcome check for older scores. It has no foil losses.

Supply 1 to 4,096 total pairs in nonempty units with distinct [valid IDs](methods.md). Losses and weights must be finite, nonnegative Python integers or floats with at least one positive weight. Ratios outside the finite float range return null. Each text is limited to 20,000 Unicode code points. An empty reference is allowed for chat templates. Plain mode needs a nonempty reference.
