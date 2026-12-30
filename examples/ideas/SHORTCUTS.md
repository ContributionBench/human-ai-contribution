# Can the filing seal give away the answer?

**Yes, within the original templates.** A lookup table that never sees the decisive fact ranks all 32 test pairs correctly using the family, a normalized sentence and the seal number modulo four. This post-hoc check identifies a shortcut in the [v0.4.0 generator](design.py). It cannot tell us whether a model used it.

Run the checks from a checkout with Python 3.10 or newer. They use the frozen cases and saved replies without any new model calls.

```sh
python -B -S -m examples.ideas.shortcuts
python -B -S -m unittest discover -s tests -p test_shortcuts.py
python -B -S -m unittest discover -s tests -p test_recorded_shortcuts.py
```

## Predict the answer with the decisive fact hidden

The original generator sets the seal to 31 plus the zero-based case index. That index also determines which option is true within a family. In seven families the folder color alone identifies the relevant branch once the template is known. The two-lamp rule follows a four-case cycle. Balancing the displayed A/B letters still leaves a predictable relationship between the filing note and the correct statement.

| Filing feature added to the template | Wording 1, points / 32 | Wording 2, points / 32 | Ties per wording |
| --- | ---: | ---: | ---: |
| None | 16 | 16 | 32 |
| Folder color | 30 | 30 | 4 |
| Seal number modulo four | 32 | 32 | 0 |

For each wording, fit on cases 01 to 08 of each family. Score cases 09 to 12 of those same families. The table uses the family name, the selected filing feature and one candidate sentence at a time. In the debt, sequence and supplier templates, replace names by the order in which the background introduces them. In other templates, mask capitalized words. Replace digits with a placeholder. Add one for each true training sentence and subtract one for each false one in that table entry. Give one point when the true sentence has a higher score, zero for a lower score and half for a tie.

This lookup uses template knowledge and 64 labeled training examples. The rule and split were chosen after inspecting the generator. The two wordings reuse the same 32 test cases. The table predicts which claim follows from the original complete record, where each candidate pair appears with only one truth assignment. It cannot pass the five-arm decision test using these features alone. Reversing the decisive fact changes the correct choice while leaving all the lookup features unchanged.

The [regression test](../../tests/test_shortcuts.py) checks that appending the opposite truth assignment for every test pair reduces all three lookups to exactly half credit. In a new evaluation, supply the corresponding reversed fact to the model, hold the background and candidates fixed, and score both directions. Assign unrelated details independently of the key. Keep both directions and their paraphrases together when splitting data. A new template family provides a stronger test of transfer.

## Identify an untraced claim without the source

In all 96 original claim triples, exactly one claim contains the word "folder", "seal" or "filing" regardless of case. That claim is always the untraced one. This [post-hoc test](../../tests/test_recorded_shortcuts.py) uses only the displayed claim texts. This vocabulary check alone leaves support versus contradiction undecided. Adding the order of the claims recovers both verdicts in the next test.

## Recover all three verdicts without the source

**The order reveals more than the filing vocabulary alone.** The generator chooses the filing sentence with `i % 6` and the order of the three claims with `(i + f) % 6`, where `f` is fixed within a family. The second six examples therefore repeat the first six order patterns.

We fit a table on cases 01 to 06 of each family and tested cases 07 to 12. The key consists of a family clue such as "must pay" and the filing sentence with digits masked. The table stores the three verdicts in display order. The predictor sees only the displayed claims. For a supported or contradicted verdict, it always cites passage 2 for debt and sequence and passages 1 and 2 otherwise. These citation positions were chosen with knowledge of the templates.

| Evaluation on the same 48 held-out triples | Correct verdicts | Correct with sufficient citations among those requiring evidence |
| --- | ---: | ---: |
| Original order | 144 / 144 | 96 / 96 |
| Every possible display order | 288 / 864 | 192 / 576 |

The [control](shortcuts.py) constructs replies for both guides and runs them through the original [parser and grader](replay.py). The second row evaluates all six permutations per triple. Those permutations reuse the same facts. Changing order breaks this specific lookup, while the unrelated sentence is still recognizable.

We designed the lookup after inspecting the generator. It shows that the original three-claim results alone cannot establish use of the source. It cannot tell us how the recorded models reached their answers. The [new evaluation](../claim_pairs/README.md) presents the same single claim in seven separate records. It requires the correct verdict on all seven and exact citations on all six decidable records.

## Compare one reviewer with two

The [single-claim follow-up](BRIDGE.md) reviewed 96 valid claims and 96 incompatible alternatives under both the omitted and full records. Count a selection only when the verdict changes from untraced to supported. A single reviewer uses its own parsed status from each record. A pair requires the original two-pass agreement on both statuses and exact citations. A claim is unresolved if either record has an invalid or unresolved verdict under the relevant rule.

| Reviewer and guide | Valid selected / 96 | Alternatives selected / 96 | Unresolved valid / 96 | Unresolved alternatives / 96 |
| --- | ---: | ---: | ---: | ---: |
| Luna, first | 54 | 5 | 21 | 22 |
| Terra, second | 89 | 4 | 0 | 0 |
| Luna and Terra | 52 | 1 | 43 | 43 |
| Sol, first | 96 | 0 | 0 | 1 |
| Astra, second | 95 | 0 | 0 | 0 |
| Sol and Astra | 95 | 0 | 1 | 1 |

Sol alone selected all 96 valid claims and no incompatible alternative. It left one incompatible alternative unresolved. A correct binary selection can coexist with missing evidence or an incomplete classification. The stronger pair selected 95 valid claims and zero alternatives. Adding a positive H_TR requirement reduced that 95 to 79, 76 and 80 for Qwen2.5, Qwen3 and SmolLM2 respectively.

One reviewer used 384 saved responses and a pair used 768. The four models each saw a fixed guide, so guide and model effects cannot be separated. The second pair was chosen after observing deferrals in the first pair. Both pairs used the same tasks. These results provide no independent test on new templates or user writing.

## A shared error on the supplier problem

In `winner-07`, Moss charges 27 plus 2 per box. Nettle charges 3 per box. For 28 boxes, Moss costs 83 and Nettle costs 84. Luna and Terra both selected "Nettle is cheaper than Moss for this order." They agreed on the two relevant passages. Each local evaluator also gave the false statement a larger positive gain than the true one.

| Evaluator | True statement H_TR | False statement H_TR | Shift toward the true statement |
| --- | ---: | ---: | ---: |
| Qwen2.5 | +30.10% | +38.98% | −32.20 pp |
| Qwen3 | +20.45% | +22.06% | −18.03 pp |
| SmolLM2 | +18.42% | +19.87% | −5.16 pp |

This example uses the first wording, matching the review experiment. A calculation with the supplied prices resolves the claim directly. In this case neither agreement on citations nor a positive likelihood gain catches the arithmetic mistake.
