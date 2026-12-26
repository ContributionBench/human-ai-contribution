# Data and reproducibility

This release contains fictional task generators, scoring code, numeric observations, aggregate reports, an offline dashboard and a synthetic conversation example. All experiments use automatically defined outcomes. The four hosted panels contain 6,144 first responses, 6,144 second responses to identical prompts, 12,288 label variants and 3,456 writing responses. The [model settings](study/ACQUISITION.md) distinguish 21,888 scheduled payloads from the additional repeat.

## What the public checks establish

| Input | Public verification | Limit |
|---|---|---|
| [Correctness](replication/correctness.csv) and [line losses](replication/unit_losses.csv) | Independently reconstruct 2,856 stored values across the primary, repeat, behavioral and transfer reports | Starts from scored bits and line sums. The parsers and token-level inference are upstream. |
| [Label counts](replication/label_counts.csv) | Rebuild 876 values including shared versus separate alphabet interactions | Grouped counts omit the text and order of individual replies. |
| [Dossier means](study/results/bridge.json) | Recompute 90 lexical differences and interval values from published means | Reuses 12 means per condition. The word extraction itself cannot be checked against original drafts. |
| [Report index](study/aggregate_manifest.json) and [reports](study/results/) | Verify file integrity and cross-check schedules, totals and selected identities | A digest checks consistency with the index. It cannot authenticate the provider or replace observations. |
| [Synthetic policies](conversation/reference.json) | Enumerate the policies and compare the exact saved output | All behavior probabilities are stipulated. |

Run `python3 -B -S check.py` to perform these checks. The public tests include synthetic inputs for parsers, counterexamples and malformed records. The study uses 96 cases as clusters. The six priority rotations and the different masks reuse observations. The lexical analysis uses 12 dossiers as clusters. The reported intervals condition on the saved generations.

## Data boundaries

The three CSV files contain 11,520 numeric rows. They use zero-based indices for fictional cases, model codes and conditions. No index represents an individual. A correct bit and a known synthetic key can reveal a selected option. A zero combines incorrect and unresolved actions. The [table dictionary](replication/README.md) specifies the columns and those limits.

Raw model responses, provider identifiers, individual request logs, full token traces, system fingerprints, model weights and authenticated execution services are excluded. Reports retain aggregate usage and experimental configuration. Published checkpoint identifiers refer to model revisions. The [archive index](study/manifest.json) contains file checksums for optional verification against separately retained evidence. The public verifier never downloads it.

## Rebuilding the presentation

Run `python3 -B -S presentation.py` in the `research/` directory to regenerate the README chart and refresh the data embedded in [the dashboard](docs/index.html). The page works from disk. It uses no third-party libraries or external resources. Its narrative is written for this version of the experiment.

A separate [offline utility](study/ACQUISITION.md) reconstructs the scheduled request bodies with Node 24. Fresh [local inference](study/SCORING.md) is optional and requires additional dependencies and checkpoints. Model versions, numerical layout and decoding conditions can affect fresh results.
