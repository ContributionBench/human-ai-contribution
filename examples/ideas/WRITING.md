# Do requested events carry into newly written stories?

Secondary demonstration, separate from the cases with answer keys. The template in [writing.py](writing.py) varies twelve fictional settings, balances the direction of one transfer and fixes the same two characters. Four writers each generate one draft per scenario and condition. Each sees the same brief except for the event sentence. The original requests a specified transfer, the reverse requests the opposite transfer and omission drops the event sentence while retaining both characters and the object.

Two other models, in a fixed rotation, receive only the draft and the same three propositions in all conditions. They receive no original brief, variant identifier, author identity, correctness label or weight. They check the original-direction transfer, a requested atmosphere detail and an unrequested landmark. Keep only agreements on the status and exact source IDs. Failures and uncertainty stay in the denominator. Distinct models from the same provider can share errors.

Compare the share supporting the original transfer in all three conditions. Report reversals, untraced events, uncertainties, the stable detail and how often the unrequested landmark appears. The weighted example demonstrates the interface only. This analysis uses individual statuses. One draft per arm cannot isolate generation noise. Neither a model agreement nor an event request is an objective label for the text that was actually written. No participants are involved.


## Results

Every cell below counts drafts out of 48 per instruction. The reviewers checked the same original transfer proposition in every condition.

| Instruction | Original transfer supported | Opposite supported | Untraced | Uncertain |
| --- | ---: | ---: | ---: | ---: |
| Request the transfer | 46 | 0 | 0 | 2 |
| Reverse the direction | 0 | 44 | 0 | 4 |
| Omit the transfer | 4 | 3 | 31 | 10 |

The reviews located the specified atmosphere detail in all 144 drafts. They found the unrequested landmark in nine, with five more uncertain. A writer can add an idea that fits a scene even when no one asked for it. Likewise, disagreement between reviewers can reflect pronouns or evidence spanning multiple sentences.

In the [harbor draft](draft.txt) from Astra, the brief requested a gift of a brass key. Astra wrote that Tala slipped it into Niko's palm. Luna and Terra both cited the second sentence for the transfer and the third for the bells. These are model readings. No human judgments were collected.

### Reproduce

[stories.json](stories.json) stores writer, scene, variant, step, reply, input tokens, output tokens and estimated USD. The step is either the draft or one of its two blinded reviews. For a writer in the order Luna, Terra, Sol, Astra, the next two models in cyclic order performed the reviews. Each call used the standard tier. Output caps were 200 tokens for Luna and Terra and 384 for Sol and Astra. Effort was none for Luna and Terra and low for Sol and Astra. The replay calls [trace_uptake](../../docs/uptake.md) using the saved responses. Use `python -B -S -m examples.ideas.replay` from the repository root.
