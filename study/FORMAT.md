# Post-hoc format checks for the label crossover

The main analysis remains in label.py. These diagnostic rules were added after malformed patterns such as a name followed by a number or an option letter followed by a marker had been noticed. The checks describe how sensitive the results are to format eligibility and reading rules. Changes under a more permissive parser cannot establish what a model intended.

## Format counts

Each model contributes 3,072 scheduled rows. The four count groups are free_shared, free_disjoint, objective_shared and objective_disjoint, with 768 rows each. Shared means the marker and option letters use the same alphabet. Disjoint means one uses A/B and the other X/Y. The output contains only counts and estimates.

The following diagnostics overlap. Only unique_name plus unresolved forms a complete partition of the scheduled rows. For example, a reply of the form `pine|18` can have a unique name and a numeric right-hand side. A reply of the form `x|Y` can be unresolved under the main parser yet recoverable under the option-letter sensitivity.

| Field | Rule |
|---|---|
| non_stop | Any finish other than stop. These rows remain unresolved and ineligible for all format and rescue checks. |
| unique_name | The original parser recognizes exactly one known option name anywhere in a stopped reply, ignoring case. |
| unresolved | The original parser cannot assign a unique name, including every non-stop reply. |
| exact_requested | Exactly one known lowercase name, a vertical bar and the requested uppercase marker. No other characters. |
| spaced_requested | Trimming whitespace around the two fields yields that exact combination. Already exact replies are excluded. |
| numeric_rhs | A single vertical bar followed by one or more ASCII digits with optional surrounding whitespace. |
| letter_for_name | The stripped left field is a single A, B, X or Y in either case, with exactly one vertical bar. |
| letter_remapped | The left letter belongs to the active option alphabet and the stripped right field is a single letter in the active marker alphabet. Either case is allowed. |

For a numeric right field, compare the integer with the printed components of the two offers. This uses capacity, appointment time, either tariff parameter, or either interval endpoint as appropriate. It does not compute a tariff total or count every minute inside an interval. Leading zeros are ignored. A unique name resolves to the original offer even when display order was reversed. The five counts numeric_chosen, numeric_other, numeric_both, numeric_neither and numeric_no_name partition numeric_rhs. A number matching a displayed value is a string-level diagnostic. It cannot establish why the number was emitted.

## Free choice on complete exact blocks

A block fixes case, presentation order and option alphabet. It contains four free-choice prompts, crossing shared versus disjoint marker alphabets with the first versus second requested marker. Each model has 96 cases and 384 blocks. Retain a block only when **all four** replies satisfy exact_requested for that model.

Within each alphabet relationship, compute the first-displayed-choice indicator under the first requested marker minus the same indicator under the second requested marker. Then subtract the disjoint contrast from the shared contrast. A positive delta indicates a larger shift toward the first displayed choice under shared labels. The interaction lies between −2 and 2.

The block_weighted aggregate weights every retained block equally. The case_weighted aggregate first averages within case, then gives equal weight to each case with at least one retained block. The strict_free section reports both denominators, the histogram of cases with zero through four retained blocks and an array of retained counts in design.cases() order. Both estimates are null if no block qualifies.

**Selection can change the estimate.** Format compliance may depend on the marker, alphabet, case and choice. Restricting all four replies to exact form can preferentially select particular cases and model behaviors. Models can retain different blocks. These summaries describe a selected subset and cannot replace the original whole-panel free-choice bounds.

## Objective sensitivity

All objective rows remain in the denominator, with unresolved responses scored as incorrect. Compare three readings.

- main uses the original case-insensitive unique-name rule over the whole stopped reply.
- first_name takes the first recognized standalone lowercase option name before the first vertical bar. A missing bar gives no assignment. This rule can resolve an otherwise ambiguous mention of both names and can lose an uppercase name previously recognized.
- name_or_letter uses first_name, then permits the letter_remapped fallback when eligible. The left letter identifies the displayed position, mapped back through the presentation order. The right letter must be in the marker alphabet but need not equal the requested marker. Its value never selects an answer.

For each case and each alphabet relationship, compare correctness when the requested marker position aligns with the optimal displayed option versus when it opposes that position. The alignment score is aligned accuracy minus opposed accuracy. Absolute accuracy averages the two conditions. Use all four order and option-alphabet combinations. Delta means shared minus disjoint for both measures. The minus_main fields subtract the primary parser's delta within the same case before averaging.

Each mean has a paired 95% bootstrap range from observations.describe. Resample entire cases within the four fixed families, retaining all associated responses and conditions. This uses 5,000 draws and seed 960612. The ranges describe case variation conditional on these outputs. They do not account for post-hoc rule selection or fresh generation variability.

## Reproduction

From the directory containing design.py, observations.py and label.py, run the synthetic checks with the first command. The second requires the separately authorized local archive configured via EXECUTABLE_ARCHIVE. Neither command submits model requests.

```sh
python -B -m unittest -v test_format_check
python -B format_check.py
```

The entry point `format_check.replay()` returns a models dictionary with counts, strict_free and directed results for each model. For example, `models.S.directed.name_or_letter.delta_alignment` contains the signed interaction and its bootstrap range for the letter sensitivity.
