# Reproduce the disclosure rankings

From the `research/` directory, use Python 3.12 and its standard library. These commands run offline.

```sh
python3 -B -S replication/test_replay.py
python3 -B -S replication/replay.py --check
```

The first command runs 11 fast tests. The second recomputes the results before loading the reference JSON. It took about eight seconds in a Python 3.12.16 test run. A mismatch exits with an error. With no flags the program prints a short report and never reads the reference results. Add `--json` for all computed quantities on standard output. Use `--study PATH` if the public study directory has moved.

## What can be checked

| Reference in `study/results/` | Independently computed quantities | Values |
|---|---|---:|
| `value.json` | All 15 primary scores for three evaluators, paired intervals, writer and family summaries, ties, reader swaps and receipt effects | 1,071 |
| `repeat.json` | Draw-specific and two-draw scores, key contrasts, intervals and direction agreement | 735 |
| `probe_value.json` | Seven first-draw rules scored against draw two, reader weighting, receipt splits, writer and family summaries, paired contrasts | 870 |
| `transfer.json` | Four refitted ridge specifications and the disclosure rule, fold sizes, Brier losses, ranking scores and tie fractions | 180 |

These 2,856 values are a specified subset of the reference files. Each integer must match exactly. The absolute tolerance for floating-point values is 1e-12. The replay uses no study scoring functions. It reads the public synthetic generator in [design.py](../study/design.py) to recover the correct-option control used by the regressions.

## Numeric inputs

Both tables use zero-based indices and one row per case, model and disclosure arm. The 96 cases follow the public generator's order, with 24 cases each for tariffs, capacity, appointments and intervals. Write `arm` in four-bit binary. From left to right, a one means that the corresponding decision input or the final receipt was disclosed. Arm 0 hides everything. Arm 14 reveals all decisions and hides the receipt.

| Table | Rows | Columns after the three indices |
|---|---:|---|
| [correctness.csv](correctness.csv) | 6,144 | Three scored correctness bits for the first draw followed by three for the second. Unresolved actions score zero. Writer indices 0 through 3 follow the result keys M, L, T, S. |
| [unit_losses.csv](unit_losses.csv) | 4,608 | Four line-level negative log likelihoods in nats, to eight decimal places, for the fixed correct target. The last line is the receipt. Evaluator indices 0 through 2 follow q3, q25, smol. |

The tables were derived after checking response alignment, file hashes, unit boundaries and the sums of the recorded losses. The replay verifies both table hashes, complete ordered coverage and numeric constraints. Every all-hidden line loss exceeds 1e-8, so all reported scoring formulas have full support.

There are no responses, prompt strings, user records, request identifiers, usage logs, token sequences or logits in these tables. The indices link synthetic cases to their public design. A correct bit and the public solution identify the corresponding option. A zero leaves wrong and unreadable responses combined. These data support analysis of scored decisions. They cannot independently establish how the original responses were parsed, how the models generated them or how token losses were acquired.

## How to read the results

Each case contributes 24 pairs of equally sized disclosures, crossed with six permutations of priorities (3, 2, 1) and four writers. Correct rankings earn one point, reversals zero, and a tie on either side half. The fixed scores and transfer predictions use an inclusive 0.02 tie margin. Observed outcomes and the discrete probe rules use exact ties. Console results use a 100-point scale. JSON uses proportions.

For uncertainty, the replay resamples 24 whole cases with replacement in each of the four families, retaining every paired observation. It uses 5,000 replicates with seed 960612 and the 125th and 4,875th sorted means. The 55,296 comparisons share 96 case clusters. These intervals describe case variation for the recorded draws.

For transfer, each writer's regression uses draw one from 72 training cases and predicts draw two for 24 held-out cases. Each family is held out once. Predictor standardization is fitted on training rows only. The ridge penalty is 0.05 with an unpenalized intercept. Predictions are clipped to the unit interval. The four training sets overlap.

## Label and writing crossovers

Run `python3 -B -S replication/crossover.py` from the `research/` directory. It checks 876 label values and 90 writing contrasts and interval values. The latter use published per-dossier means and cannot validate the original text extraction.

[Label counts](label_counts.csv) has 768 rows. Each row groups 16 prompts by case, writer index (M, L, T, S) and whether the alphabets overlap (`shared` is 1 for overlap and 0 for separate alphabets). Eight prompts allow free choice and eight have an objective answer.

| Columns | Meaning |
|---|---|
| `mark_first`, `mark_second` | First displayed option selected out of four free prompts requesting each respective marker position |
| `lost_first`, `lost_second` | Unresolved choices in those same groups |
| `agree`, `conflict` | Correct decisions out of four objective prompts where correct position and requested marker position agree or conflict |
| `strict_agree`, `strict_conflict` | Correct decisions also satisfying the exact requested format and mark |
| `exact`, `requested`, `missing` | Across all 16 prompts, counts with exact name and permitted marker syntax, with exact requested marker in that syntax, and with unresolved names |

For the label crossover, the resampling unit is a whole case. For the lexical crossover, each of 12 fictional dossiers contributes its mean. See [the data guide](../DATA.md) for the evidence available at each step.
