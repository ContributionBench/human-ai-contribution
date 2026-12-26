# Which fixed paths moved when the packing limit changed?

This supplementary split was chosen after observing numerical differences between the two Qwen3 fixed-target evaluations. Reconstruct the sorted paths with a maximum of 144 and 32 paths per group, respectively. Pair each case and visibility mask across runs. Classify a path as retaining placement if both its group's first sorted path index and its sequence of all 19 target-prediction node indices within that group remain identical. This definition does not require the group to end at the same point.

| Placement | Paths | Identical losses for all three choices | Identical losses for all 19 tokens | Mean absolute change in summed loss |
|---|---:|---:|---:|---:|
| Retained | 416 | 416 | 408 | 0.00181 nats |
| Changed | 1,120 | 0 | 0 | 1.27239 nats |

Equality is measured at the recorded eight decimal places. All nine tokens of the three numbered lines matched on all 416 retained placements. The eight paths that differed at retained placements changed only in the receipt. On all 1,120 shifted paths each of the three choice-token scores changed. Their mean absolute difference on the first choice token was 0.67903 nats.

The pattern links discrepancies to execution layout. It does not identify the responsible kernel or quantify error relative to an exact reference. The two subgroups are determined by sorted order and prompt lengths, so they are unsuitable for causal comparison of task difficulty.

Set `EXECUTABLE_ARCHIVE` to the verified private ZIP, then run `python3 -B -S placement_units.py`. This reads only the two fixed Qwen3 archives, reconstructs the input schedule and prints aggregate counts and loss differences.
