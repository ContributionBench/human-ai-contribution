# ContributionBench changes

## 0.3.0

- Explore [Prompt Lab](https://contributionbench.github.io/human-ai-contribution/) in a browser or download it for offline use. Toggle prompt blocks, compare four models, inspect individual failures and export CSV.
- Turn a template into editable blocks with `split`. The new `optimize` command tests combinations, protects selected checks and verifies one frozen candidate on separate cases. Export a shorter template only after verification passes.
- Preview a bounded OpenAI run, opt in to execution, or replay saved observations locally. Integrate custom scoring with the Python API.
- Inspect paired changes in interactive HTML, Markdown and JSON. Replay two fictional examples covering 2,464 recorded responses, including GPT-6.3 Astra.

The existing calculator, H_TR weighting, field audits and local model support remain available. Suite observations use a separate format from single-case field audits.

## 0.2.1

- Reuse H_TR priorities across prompt and evaluator comparisons when the output and each passage match. The calculator clears stale results on edits and explains priority resets.
- Keep common titles, initials, abbreviations and numeric references together in both passage splitters. Check passage boundaries when comparing weighted results with older releases.
- Use exact Shapley values when a sampled plan measures every subset. Programs reading JSON should use `method` for the calculation performed and `requested_method`, when present, for the original request. No extra evaluations are made.
- Report per-field standard errors for partial samples in JSON, terminal output and offline reports. These describe uncertainty from sampling field orders only.
- Pin the optional GGUF binding to the tested release. Add opt-in CPU integration tests and continuous checks for Python, JavaScript, Chromium, package installation and archived results.

The offline calculator and Python field toolkit are both included. Existing case files and numeric traces remain usable. The [methods guide](docs/methods.md) explains how grouping fields changes an attribution.
