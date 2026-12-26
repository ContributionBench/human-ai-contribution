# From words in a draft to decisions with answer keys

Imagine a flood bulletin with room for one leading fact. River gauges can give 18 hours of warning. Three of the 20 gauges were offline. Both facts are true in the fictional dossier. Which should come first?

Counting words from each fact can show where a model placed emphasis. It cannot establish that one lead is better. A word can appear even when a draft rejects a proposed interpretation. That problem motivated a second study with decisions we can check by calculation.

## A clue in an earlier writing experiment

In development, 12 fictional dossiers produced 12,096 structured responses, 5,760 format variants and 5,184 drafts. These 23,040 earlier outputs are outside the current benchmark and its public replay.

The options in the drafts were labeled A and B. The model also had to print an unrelated letter, A or B. Within 432 matched pairs of Luna drafts where either lead was allowed, changing the requested letter shifted opening word reuse toward the option with the matching label 301 times. It shifted in the other direction 48 times and tied 83 times. Reversing the display order nearly canceled the average shift toward a particular underlying fact. This observation was exploratory.

The new [writing panel](../study/BRIDGE.md) holds the options fixed while changing the decorative letters between A/B and X/Y. The [decision panel](../study/README.md#when-labels-leak-into-choices) also switches the option alphabet, changes the display order and contrasts free choice with a numerical rule. All new responses count, including invalid formats. That matters because a formatting requirement can change which replies pass a filter.

## From a fixed answer to useful information

The benchmark asks about prices, capacity, appointments and service intervals. A simple version of the first task offers a plan costing 4 plus 3 per item and another costing 10 plus 1 per item. With two items the first costs 10 and the second 12. With four items the costs are 16 and 14. The quantity decides which plan to choose.

Now combine three orders. Someone who cares most about the first order and someone who cares most about the third may prefer different replies even when both replies make two correct choices. The experiment rotates the priorities after generation. The model sees the same orders in every rotation.

[Graded H_TR](../study/METRICS.md) scores each line of a fixed correct answer separately and gives more weight to high-priority decisions. A pooled score combines the losses first. Both face the same test. When the number of disclosed facts stays fixed, can the score predict which prompt leads to more valuable correct choices in a separate model response?

The [results](../study/README.md) show why a simple priority sum belongs in the comparison. The likelihood scores also condition on a correct prefix, while a model generating freely can make earlier mistakes. Local likelihood evaluators and hosted generators differ. A [same-model diagnostic](../study/GREEDY.md) documents a decoding failure and limits the conclusions.

## When later turns can change

A transcript can show who first mentioned an idea. Estimating what would have happened without that mention requires assumptions about later turns. In the [synthetic conversation](../conversation/README.md), three models of later behavior give identical histories under the observed instruction. Their effects under a changed instruction range from a 25 percentage point gain to a 25 point loss. The example uses exact probabilities. It contains no participant data.
