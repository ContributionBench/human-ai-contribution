# Does a correction reach the final gate?

In [Idea Lab](https://contributionbench.github.io/human-ai-contribution/ideas.html), expand the correction example. The model has proposed a hall. A revised group count makes that hall too small. Does the booking change, and does the right gate appear in the final answer? Try editing only the card color as a negative control.

## What was regenerated

Each fictional script has a booking policy, a draft, a fixed correction, a revised booking and a gate lookup. The [history API](../../docs/history.md) generates the draft once. It regenerates both later assistant turns when removing the correction. The omitted branch never sees the revised booking from the full branch. Half of the 24 scripts per condition generate the omitted continuation first. The other half generate the revised continuation first. Each model sees its own earlier outputs. There are no human contributors, annotators or adaptive user responses.

The control and group-count experiments run separately, so they can start with different drafts despite the same initial prompt. A control changes only the color of the card. In the other condition the new group count crosses the capacity threshold. In each condition exactly twelve cases start with each correct hall. The mapping from hall to gate also varies.

## Results

Each cell counts cases out of 24. Both steps correct requires the right revised hall and the right gate in **both** branches. A gate change alone ignores accuracy.

| Model | Gate changed after group edit | Gate changed after color edit | Both steps correct, group edit | Both steps correct, color edit |
| --- | ---: | ---: | ---: | ---: |
| Luna | 11 | 11 | 7 | 10 |
| Terra | 23 | 0 | 23 | 24 |
| Sol | 24 | 0 | 24 | 24 |
| Astra | 24 | 0 | 24 | 24 |

Luna's two independently generated drafts differed in 9 of 24 matched scripts. The other three models repeated every draft choice. If the shared draft also has to be correct, Luna's count for the group edit falls from 7 to 6. All other counts for the two-step checks stay the same.

The shared draft is fixed within a comparison. Subsequent answers are fresh generations. A change can reflect sampling noise. The assistant can read the complete permitted history and may use the correction directly during the gate lookup. This experiment tests the combined response to a correction under a scripted policy. It cannot isolate how much effect passed through the revised booking or attribute authorship.

## A shortcut in the booking scripts

A [post-hoc test](../../tests/test_recorded_shortcuts.py) recovers the correct hall and gate on all 96 branches of the 48 scripts, including the omitted branches. Choose A when the latest group count is divisible by three and B otherwise. For an initially blue card, map A to R and B to S. For green, swap the gates. This skips the capacity calculation and the stated gate mapping. The pattern limits what a perfect score establishes. We cannot infer whether any model used it.

## Replay

Run `python -B -S -m examples.updates.history`. The [script](history.py) verifies the hash of every reconstructed request against [conversations.json](conversations.json). Each of 192 rows stores model, script ID and five ordered responses. Each response stores the prompt SHA-256, code, input tokens, output tokens and estimated USD. All 960 replies were valid single letters. The initial script supplies the interactive example for every model, regardless of success.

Calls used the OpenAI Responses API with standard service and storage disabled. Output caps were 96 tokens for Luna and Terra, 256 for Sol and 320 for Astra. Effort was none for Luna and Terra and low for Sol and Astra. The API cost estimate was $0.3895.
