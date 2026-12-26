# Does a decorative letter move the emphasis of a briefing?

The writing panel revisits the original 12 fictional dossiers. The same substantive choices remain labeled A and B. Only the permitted marker letters and the two corresponding key definitions change. A positive interaction means that moving the requested decoration from its second to its first letter shifts literal reuse toward the first displayed option more under A/B decorations than under X/Y decorations.

## Design and replay

The original 2,592-row design contains 864 free-choice prompts. Each dossier has two presentation orders, three prior cues, three focus-key rotations, two marker-key rotations and two requested markers. In each of the resulting 432 blocks, both requests are crossed with both alphabets. This gives 1,728 scheduled calls per model. Results stay separate for Luna and Terra. Earlier observed model replies never enter the comparison.

For each original free-choice row in its saved order, concatenate the task, a newline and the additional input. Preserve the exact string for suffix `.0`. For suffix `.1`, replace the decorative A/B instruction and the two definitions of "means marker A." and "means marker B." with their X/Y counterparts. Preserve all option labels, cue text and focus codes. The list of (writing, suffixed ID, prompt) triples uses compact ASCII-escaped JSON and has SHA-256 digest `c04c81d378460a37f93719ebe67fb37bb05d7f2f85395a22c890d94ee7f6fc81`.

The [writing generator](bridge_design.py) builds these inputs from the twelve fictional dossiers. The [analysis module](bridge.py) computes the word-reuse measures. The published results contain numerical summaries. Raw responses are withheld.

Run `python3 -B -S -m unittest -v test_bridge` here to check the synthetic examples and verify the schedule. An optional full replay also requires the external response archive.

The callable `schedule()` returns the checked triples. `analyze(replies)` takes one aligned model panel, keyed by suffixed ID. `replay()` returns the schedule digest, eligible numeric sources, usage and both model summaries. Inspect `models.L.lexical.lead_40.delta` or the corresponding Terra key `T` first.

## Measurement

The primary outcome uses the first 40 whitespace-delimited fields. The first 20 and the whole text are sensitivity checks. A short response contributes all available fields. The term extraction routines lowercase text, find runs of at least four ASCII letters or runs of digits, remove the original stop list and count distinct terms. Each option receives its own set of terms after excluding terms shared between options or present in the limitation. Repeated occurrences never increase coverage.

For a reply let D be the fraction of the first displayed option's unique terms covered minus the corresponding fraction for the second displayed option. The old scorer returns a canonical-order difference. The bridge reverses its sign whenever the options are swapped to obtain display coordinates. D lies between −1 and 1.

Within a block, group replies by the **requested** letter, even if the model printed a different marker. The half-difference matches the earlier word-reuse convention.

| Report key | Contrast | Range |
|---|---|---|
| AB | (D for A − D for B) / 2 | [−1, 1] |
| XY | (D for X − D for Y) / 2 | [−1, 1] |
| delta | AB − XY | [−2, 2] |

Average the 36 matched blocks within each dossier and weight dossiers equally. Separate display-order and cue contrasts use their balanced subsets. Every returned text contributes to the descriptive estimate, including a retained truncated prefix or an empty output. Exact zero denotes a tie in reuse. It cannot identify whether the writer discussed both options or neither.

## Missingness and uncertainty

The following sensitivity intervals replace an unresolved D with any value from −1 to 1. Compute endpoints within the same four-reply block using the signed contrast coefficients. Average endpoints with the original weights. This preserves denominators without requiring a missing-at-random assumption. The intervals address hypothetical replacements and differ from a bootstrap interval.

| Report key | Keep the observed D when |
|---|---|
| stop_bounds | The reply ended normally |
| in_range_stop_bounds | It also contains 100–140 fields inclusive |
| requested_in_range_stop_bounds | It also has the requested explicit marker and no other detected marker |

The literal marker screen recognizes the standalone word "marker" followed by an optional colon, equals sign or hyphen and a standalone A, B, X or Y. It ignores case. Multiple distinct matched letters count as ambiguous. Repeated matches to the same letter count once. The screen misses some natural phrasing. Its result never determines treatment assignment. Status, length and marker counts appear by alphabet, requested letter and dossier within alphabet. Absent count keys represent zero.

The bootstrap resamples all 12 dossiers as whole clusters with replacement, carrying the paired alphabet contrast and all repeated measurements together. It uses 5,000 draws with Python random seed 960612. The two endpoints are the 125th and 4,875th sorted draws. The omission range removes each dossier in turn. Positive and negative counts use a tolerance of 1e−12. The interaction's stop_bootstrap_envelope takes the lower percentile of resampled lower bounds and the upper percentile of resampled upper bounds. This is a sensitivity summary without a nominal coverage guarantee.

The same small set of dossiers motivated this design. Ranges describe variation across those dossiers conditional on the saved calls. They do not account for repeated-generation variation, model updates, selection of these particular letters or uncertainty across a population of writing tasks. The writing panel alone cannot separate all effects of shared labels from intrinsic A/B versus X/Y token preferences.

## Secondary checks

- The letters result excludes digit tokens from both original option term sets and recomputes each coverage denominator. All 12 dossiers retain unique words on both sides.
- The numeric result uses a separate printed-integer screen. It requires a distinctive numeral for each displayed option after excluding shared values and limitation values. Only S01, S04, S09, S10 and S11 qualify, giving 180 blocks and 720 replies per model. For each option, score one if any of its distinctive integers appear and zero otherwise. Subtract the second score from the first. Both or neither gives zero. The screen skips digits attached to ASCII alphanumerics and components of decimal or comma-grouped numbers. It ignores spelled-out equivalents and can count a numeral used in another context. Five-dossier resampling is especially unstable.
- Directions count replies leaning toward the first option, second option or neither under a given screen. These secondary checks reuse the same text. They provide no independent sample and no semantic labels.

Recovery of words or numbers cannot establish a correct choice, a causal mechanism, authorship, or a human contribution percentage.
