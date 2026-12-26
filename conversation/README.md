# What changes when the first instruction changes?

A user names an option in a brief. The assistant proposes it, the user endorses it, and the final artifact includes it. A complete transcript shows who first named the option in the recorded interaction. How often the option would survive a different brief depends on how the assistant and the user would respond.

## Exact synthetic experiment

Run from the `conversation/` directory with Python 3.12. The model uses only the standard library.

```sh
python -B -m conversation_xie.policy_replay
python -B -m unittest discover -s tests -p 'test_policy_replay.py' -v
```

All probabilities in this example are stipulated. The six tests passed on Python 3.12.16, including all 128 deterministic reference policies and 72 pairs of success rates on an eighth-step grid. The command prints JSON. The [reference output](reference.json) records each bound and an attaining policy. The seven entries in each witness are the proposal rate, endorsement rates for A=0 and A=1, then terminal inclusion rates for (A,U) equal to (0,0), (0,1), (1,0), (1,1). Fractions are exact. There were no model calls, participant records or human annotations.

Let H be the initial instruction (1 names the option, 0 leaves the brief open). A records an assistant proposal, U records a later human endorsement and Y records the presence of the option in the final artifact. The effect of interest is the difference in Y rates under the two instructions, with later turns responding to the changed history.

| Rule | Named brief (H=1) | Open brief (H=0) |
|---|---|---|
| Proposal rate | 3/4 | q |
| Endorsement rate given proposal A | 1/4 + A/2 | 1/4 + A/2 |
| Final inclusion rate given A,U | 1/8 + A/4 + U/2 | 1/4 + A/4 + U/2 |

All eight possible observed histories under H=1 have the same probabilities across these three worlds. The entire observed distribution therefore leaves the following ambiguity.

| Assistant fallback q | Named brief | Open brief | Named minus open | Holding A,U fixed |
|---|---|---|---|---|
| 0 | 5/8 | 3/8 | +25 pp | -12.5 pp |
| 1/2 | 5/8 | 5/8 | 0 pp | -12.5 pp |
| 1 | 5/8 | 7/8 | -25 pp | -12.5 pp |

Here pp denotes percentage points. Summing over A and U gives the effect 1/4 minus q/2. Its sign changes exactly at q = 1/2. If q lies in [1/8, 3/8] under a defensible assumption, the effect is bounded between +6.25 and +18.75 pp. Relaxing the endorsement policy as well as q widens the range to [-37.5, +37.5] pp. Each bound is attained by a listed policy. The extrema occur at the interval corners because every path probability is affine in each parameter when the others are fixed. This argument applies to the rectangular uncertainty sets here. Shared parameters or cross-condition constraints can change the extrema.

The component breakdown switches the terminal rule first, the response rule next and the proposal rule last. The final component includes subsequent endorsement changes induced by the proposal, even when the response rule itself stays fixed. The component values generally depend on the switch order. Only the total compares the two complete policies.

Even observing both success rates leaves an individual question open. At q = 1/2 both rates are 5/8. Among successes under H=1, what fraction would fail under H=0? The overlap of successful outcomes can range from 1/4 to 5/8. Consequently the fraction can range from 0 to 3/5. These are sharp bounds with unrestricted dependence between potential outcomes given only the two marginals. They condition on success alone. Applying a particular bound to a specific transcript would require more assumptions.

## Interpreting a transcript

For each endpoint, report visible evidence (first provision, selection, correction or exclusion), fixed-output likelihood change, and replay effects under named continuation rules separately. A strong synthetic benchmark would vary fallback proposals, endorsement behavior, reversals, duplicates and forced constraints. Use tasks with executable endpoints, such as whether a budget balances or a specified term survives in a generated contract template. Randomize the first instruction, then use scripted continuation policies. Compare fixed-history estimates against both exact policy totals and the sign-change thresholds. Record when the answer depends on unobserved behavior. This experiment supplies one binary test case for that larger benchmark.


## Literal evidence and probability models

The [literal evidence module](conversation_xie/evidence.py) works on nominated phrases. It tracks who first supplied the phrase in the visible context and whether it appears in the selected final passage. It distinguishes explicit removals, flagged uncertainty and missing evidence. Its scope is limited to simple English constructions and supplied aliases.

The [probability module](conversation_xie/probability.py) represents a fixed artifact as binary features. Its toy models expose the conditions under which a prefix increases or decreases the probability of that artifact. The code uses the Xie-style ratio only as a fixed-output statistic. The [independent decision benchmark](../study/) tests a separate empirical question.

Run all synthetic checks here with `python3 -B -S -m unittest discover -s tests`. No user conversations are supplied or required.
