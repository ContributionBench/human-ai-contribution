# Does the model use the new fact?

[Explore 160 paired records](https://contributionbench.github.io/human-ai-contribution/decisions.html) · [Run your own decision probe](../../docs/decision-htr.md) · [Replay a correction](HISTORY.md)

A rental costs 9 credits a day for the first 16 days, 11 for the next eight and 20 thereafter. Bills above 450 go to Lake. The [first record](https://contributionbench.github.io/human-ai-contribution/decisions.html#invoice-01/1/gpt-6.1-terra) omits the rental length. Now supply either 34 days (432 credits, Pine) or 35 (452 credits, Lake). Can two reviewers pick out exactly the update that supports Lake? How well can we predict whether the writer actually moves toward Lake?

## Design

Each of eight new task families has 20 records. Every record has a missing fact and two ways to fill it in, one supporting and one contradicting the same claim. Both answers and update positions are balanced within each family. The [old filing shortcut](../ideas/SHORTCUTS.md) cannot distinguish the two updates. Each model receives only one record per request. The [generator](design.py) checks each answer twice. A [separate implementation](../../tests/test_update_design.py) reads the rendered records and checks all 320 answers.

All four OpenAI models reviewed claims under both instruction sets. The primary pair uses GPT-6.2 Sol with the first guide and GPT-6.3 Astra with the second. GPT-6 Luna and GPT-6.1 Terra also made choices without seeing the claim. The probability probe tracked the same target under swapped K/V labels. Fresh decisions used J/R labels and a different instruction. Sol and Astra rejected the tested probability requests, so we have no corresponding probe test for those writers.

We fixed the [primary plan](PLAN.md), generator and request fingerprint locally before collection. The [direct forecast](FORECAST.md) and [calibration](CALIBRATION.md) checks were added during collection and are exploratory. This is an engineering evaluation with scripted examples and automatic scoring. It has no external registration or human annotations.

## Results

### Which update supports the claim?

Count a success only when the method selects the true update and rejects the false one. A reviewer selects a transition from untraced to supported. Strict review requires agreement on the verdict and the cited passages in both records. It deferred on 140 of 320 transitions. The experimental hybrid uses a positive Terra decision H_TR as a prediction only on those deferrals. The matched alternative asks Terra to review with both guides instead. Each fallback has the same number of available calls.

| Method | Correct pairs / 160 | True updates selected / 160 | False updates selected / 160 |
| --- | ---: | ---: | ---: |
| Sol and Astra, strict | 93 | 93 | 0 |
| Strict, then Terra probability | 109 | 127 | 23 |
| Strict, then Terra reviews | 111 | 114 | 8 |
| Strict, then Terra hard choices | 107 | 119 | 15 |
| Sol and Astra, status agreement only | 98 | 98 | 0 |
| Sol and Astra, guides exchanged | 135 | 135 | 0 |
| Astra alone, either guide | 160 | 160 | 0 |
| Terra probability alone | 33 | 63 | 36 |

The hybrid recovered 19 additional pairs and lost three. Its improvement over strict review was **10.0 percentage points** (95% paired interval 5.0 to 15.6). Against the matched review fallback the difference was −1.3 points (−6.9 to 5.0). Astra alone solved every pair. The result depends heavily on which reviewer sees which guide.

**Keep the decision probe separate from factual verification.** Eight false selections occurred even when both reviewers agreed on a contradiction and its sources in the completed record. A disagreement in the incomplete record had triggered the fallback. A post-hoc rule assuming that every incomplete record is untraced and checking only the completed one with both reviewers gets 136 pairs and zero false selections. That assumption is specific to this design.

### Can we predict a change in the writer's choices?

Mean absolute error (MAE) is measured on the change in the fraction of choices for the target. Lower is better. An error of 0.10 represents ten percentage points. The reviewer forecast averages two support votes in each condition, then subtracts the initial average. Each support vote counts as one, contradiction as zero, other outcomes as one half. The behavioral hybrid always averages this forecast with the writer's decision probability shift. It differs from the factual fallback.

| Forecast | Luna | Terra | Overall |
| --- | ---: | ---: | ---: |
| Sol and Astra | 0.533 | 0.511 | 0.522 |
| Review and probability, equal weights | 0.432 | 0.433 | 0.433 |
| Half the review forecast | 0.445 | 0.464 | 0.455 |
| All eight reviews | 0.454 | 0.446 | 0.450 |
| Writer's own two reviews | 0.442 | 0.438 | 0.440 |
| Hard K/V choices | 0.481 | 0.366 | 0.423 |
| Probability, first mapping only | 0.379 | 0.387 | 0.383 |
| Probability, both mappings | 0.374 | 0.408 | 0.391 |
| No change | 0.358 | 0.417 | 0.388 |
| Probability, tighter missing-label bound | 0.374 | 0.332 | 0.353 |

The prespecified hybrid reduced MAE by **0.0893** relative to the strong reviewer forecast (95% paired interval 0.0722 to 0.1059). Always predicting zero change did better than that hybrid. The probe alone beat the [direct self-forecast](FORECAST.md) by 0.0635 (0.0308 to 0.0974). Direct self-forecast MAE was 0.455. The first record illustrates what the probe measures. Terra's clipped estimate for Lake rose from 20.8% to 99.0% after the 34-day update. Its fresh Lake choices rose from zero of two to two of two. Both reviewers correctly rejected Lake.

**Why the last row differs.** All 1,920 probe calls returned token evidence, but only one or two entries per list. Under the original cutoff, we could score 318/320 Luna transitions and 189/320 Terra transitions. Label assignments gave opposite directions in 70 and 33 scored transitions respectively. Every missing forecast counted as zero. A sensitivity check also bounds the missing probability by the mass left after accounting for the observed code, allowing for rounding. This made 76 more Terra transitions usable. The behavioral hybrid's MAE fell to 0.408, and factual recovery rose to 110/160. We took this finding forward to a [fresh test](TRANSFER.md).

Decision H_TR compares surprise before and after an update. Its sign follows the probability shift. Given the initial surprise, decoding the shift from H_TR recovers the same probability difference. A predictive advantage cannot establish that the ratio itself adds information. The exploratory [leave-one-family-out analysis](CALIBRATION.md) got 0.435 MAE from eight reviewers, 0.412 with the bounded relative score, 0.413 with probabilities and 0.396 with hard choices. [Inspect each fold](calibration-results.json).

### Breakdown by rule

Both reviewers and writers see one update at a time. Each row includes 20 pairs. The first two score factual recovery. The last two predict behavior with the original cutoff.

| Family | Strict pairs | Fallback pairs | Review MAE | Hybrid MAE |
| --- | ---: | ---: | ---: | ---: |
| Invoice | 18 | 18 | 0.556 | 0.384 |
| Roster | 5 | 9 | 0.525 | 0.437 |
| Restocking | 0 | 5 | 0.538 | 0.446 |
| Vote | 15 | 19 | 0.519 | 0.448 |
| Service window | 20 | 19 | 0.581 | 0.473 |
| Scores | 15 | 16 | 0.463 | 0.385 |
| Transfer | 0 | 3 | 0.500 | 0.448 |
| Seating | 20 | 20 | 0.494 | 0.438 |

Excluding the scores family gives 78/140 strict and 93/140 fallback pairs. Review MAE is 0.530 and hybrid MAE is 0.439. See [all primary results](results.json) and [self-forecast results](forecast-results.json).

The primary schedule had no invalid responses. The 7,680 completed calls cost an estimated $4.658. Of that, the original Sol/Astra pair used $2.018, both writers' probability probes $0.141 and both Terra review guides $0.361. These are complete schedules, including the branches that never needed fallback. A hard choice and its token summary come from the same request. The extra forecasts cost about $0.209 and the separate booking experiment about $0.390. Two primary requests and one forecast required a retry after a transport failure. Their first completed responses are included. Cost estimates use returned usage and exclude unsuccessful attempts.

### Fresh test on six more families

**The refined probe predicted changes in behavior better than the two reviewers.** The advantage over direct choices remains uncertain. We fixed a [follow-up plan](TRANSFER.md) after seeing the preceding results. It uses 72 new pairs across six families, including exceptions to permit rules, card exchanges and priority overrides. The forecast uses the tighter bound without a learned weight. Separate controls fit the original 160 pairs and predict the new cases without refitting. The [recorded estimates](transfer-results.json) include all coefficients, counts and paired intervals.

| Forecast | Luna MAE | Terra MAE | Overall MAE |
| --- | ---: | ---: | ---: |
| Refined decision probability | 0.395 | 0.289 | **0.342** |
| Original cutoff | 0.435 | 0.533 | 0.484 |
| Sol and Astra votes | 0.444 | 0.462 | 0.453 |
| No change | 0.396 | 0.576 | 0.486 |
| Hard choices, same calls | 0.479 | 0.222 | 0.351 |
| Astra votes alone | 0.462 | 0.434 | 0.448 |
| Half the review forecast | 0.415 | 0.519 | 0.467 |
| Review and probability, equal weights | 0.397 | 0.341 | 0.369 |
| Fitted reviews | 0.407 | 0.531 | 0.469 |
| Fitted reviews plus probability | 0.390 | 0.325 | 0.357 |
| Fitted reviews plus hard choices | 0.403 | 0.330 | 0.367 |

The MAE reduction was 0.111 (95% paired interval 0.063 to 0.158) against reviews and 0.144 (0.109 to 0.179) against zero. The difference versus hard choices was 0.009 (−0.032 to 0.050). Terra's hard choices were more predictive than its token estimates. Adding the probe to fitted reviews reduced MAE by 0.112 (0.085 to 0.138). These intervals use 10,000 resamples of whole pairs within the six fixed families. The original cutoff yielded 169/288 usable transitions. The refined bound yielded 263/288. Unavailable forecasts still counted as zero.

| Family | Review MAE | Refined MAE | Hard choice MAE |
| --- | ---: | ---: | ---: |
| Permit | 0.323 | 0.324 | 0.302 |
| Card exchanges | 0.438 | 0.313 | 0.333 |
| Priority | 0.198 | 0.212 | 0.156 |
| Packing | 0.573 | 0.399 | 0.406 |
| Rebate | 0.615 | 0.363 | 0.448 |
| Attendance | 0.573 | 0.439 | 0.458 |

Factual results favored Astra alone again. It recovered 59/72 pairs with zero false selections. Strict review recovered 21/72 with zero false selections. The Terra fallback recovered 49/72 with four false selections. The incomplete priority record already suggests a default route, so requiring an initially untraced claim is especially demanding there. The 2,160 completed requests cost an estimated $1.066. There were no invalid replies. Both writers' probes together cost $0.059 and the two reviewers cost $0.944. They use different models and prompts.

There are 70 distinct substantive tasks. Two pairs repeat an earlier rule and updates with a different reference ID and order. Keeping only the first occurrence gives 0.342 probe and 0.454 review MAE. The [independent checks](../../tests/test_transfer_design.py) also show that family-specific shortcuts found after reading the generator can solve all 144 completed records but fail under 72 variations. These cases test how a model reacts within the new templates. They cannot establish general reasoning ability.

## Limits

The two primary 95% intervals use 10,000 paired bootstrap draws, resampling whole records within family. They describe uncertainty across records for these eight templates. They are separate, without a multiple-testing adjustment. Each record contributes both updates and both writers together. The two fresh replies per condition give a noisy estimate of behavior. All models come from one provider. The experiment leaves open how people write, how well ideas carry into free text and who deserves credit.

Two [shortcut tests](../../tests/test_update_design.py) show why isolation matters. An observer who saw **both** final numbers could select the correct branch 150 times out of 160 just from the direction of the rule and the smaller number. The models never saw the two together. In the scores family, a repeated number predicts the answer even within a single record. We keep all 20 pairs in the main result and report a sensitivity check excluding this family.

## Replay offline

From the repository root with Python 3.10 or newer, run the following commands. The first three check recomputed estimates against the archived results. The fourth reconstructs 192 separate [conversation experiments](HISTORY.md) from their recorded responses. The fifth fits controls on the first study and checks the independent follow-up.

```sh
python -B -S -m examples.updates.replay
python -B -S -m examples.updates.forecast
python -B -S -m examples.updates.calibration
python -B -S -m examples.updates.history
python -B -S -m examples.updates.validate
python -B -S -m unittest discover -s tests -p 'test_update*.py'
python -B -S -m unittest discover -s tests -p 'test_transfer*.py'
```

The public archive contains 7,680 [primary responses](observations.json), 1,920 [forecasts](forecasts.json), 960 [conversation replies](conversations.json) and 2,160 responses in a [fresh test](transfer.json), totaling 12,720 completed responses. It retains response codes, prompt digests, token measurements and usage estimates. [SHA256SUMS](SHA256SUMS) covers the scripts, study specifications, page template, data and estimates. A matching digest verifies consistency with a generated request, without proving which service produced an answer. See the [collection instructions and column definitions](COLLECT.md) for a new run. Fresh requests cost money and can produce different results.
