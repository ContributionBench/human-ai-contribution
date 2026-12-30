# ContributionBench changes

## 0.4.3

- [Check one claim against seven records](examples/claim_pairs/README.md). Each comparison changes one passage about an assignment, a cutoff or a reading. A strict pass requires both reviews to get every verdict right with exact citations. Try the example in [Idea Lab](docs/idea-lab.md). The new results are automated controls only.
- [Reproduce the original shortcut](examples/ideas/SHORTCUTS.md#recover-all-three-verdicts-without-the-source). Wording and order alone recover 144 of 144 verdicts in a post-hoc split. The original data and model results remain available unchanged.
- [Local generation](docs/local-models.md#generate-and-grade-answers) scores capped responses as zero and records which masks were truncated. Selection excludes incomplete candidates and requires a complete baseline. Older traces lack this information. Rerun if truncation could affect your comparison.
- [Claim reviews](docs/ideas.md) warn on missing or malformed pairs and exit 1 when none are usable. JSON sent to standard output escapes Unicode for legacy consoles. Named reports remain UTF-8. Invalid provider totals and token breakdowns stop further requests and keep their cost reserved.
- [Prompt Lab](docs/lab.md) protects edits when loading samples, checks mandatory language consistently with Python, uses the same Unicode whitespace rules, skips blank CSV records and separates navigation links on narrow screens.
- [Prompt optimization](docs/suites.md) checks overlap during previews, prints nine decimal places for budgets and detects in-place output edits before accepting a trace. The CLI and [Action](docs/action.md) reject file aliases that change the parser. Save split manifests with a `.json` extension.
- [Scoring](docs/methods.md) rejects integer inputs and decimal thresholds that would silently lose precision. Missing effects have unavailable sampling errors. Negative sample seeds now use a separate sequence. Positive seeds retain their existing behavior.
- [Decision probes](docs/decision-htr.md) check the leading token and preserve tiny changes in direction. [Counterfactual choices](docs/counterfactual.md) must each fit one trimmed line.
- The source distribution includes the inputs needed by the offline tests. Release guides are versioned. The root [license](LICENSE) states the existing toolkit-only scope. More generated files are ignored and the local calculator hides custom scorer error details.

## 0.4.2

- [Prompt Lab](docs/lab.md) keeps long pastes intact and explains what to shorten before export. Test inputs preserve multiple lines. Comparisons flag incomplete cases and show which rows were excluded.
- [Optimization](docs/hosted.md#output-files-and-interrupted-runs) checks destinations before spending. A failed run with a trace can retain a private diagnostic journal of completed grades. Verification still requires complete evidence.
- [Checklist reports](docs/uptake.md#check-review-completeness-before-interpreting-coverage) distinguish missing reviews from zero coverage. When no idea has two valid reviews, `supported_share` is null and the CLI exits 1. Check `valid_pairs` before using the score. Earlier reports still open in Idea Lab.
- Numbered lists keep their markers in Python and the browser. Launch either lab repeatedly without overwriting earlier files. Promptfoo imports and CLI report exports now use owner-only permissions on POSIX.
- Correct the [paired 95% interval](examples/ideas/README.md) for the original contrast comparison to −10.07 through −0.35 percentage points. The estimate remains −5.21 points. Document shortcuts in the frozen [idea](examples/ideas/SHORTCUTS.md) and [conversation](examples/updates/HISTORY.md) examples. No recorded model responses changed.

## 0.4.1

- [Replay a correction](docs/history.md) on a dependency graph of conversation turns. Inspect real regenerated bookings and gates in [Idea Lab](https://contributionbench.github.io/human-ai-contribution/ideas.html).
- [Measure a decision](docs/decision-htr.md) with a four-call token probability probe. Swap label assignments, inspect missing evidence and compare with fresh responses. The original wording score is unchanged.
- [Reproduce paired tests](examples/updates/README.md) and [audit a shortcut](examples/ideas/SHORTCUTS.md) in the frozen v0.4.0 data. Reviewers now see both instruction variants in the new study.
- Use `counterfactual --seed` for counterbalanced request order and verified replay. Existing unseeded traces still work.
- Choose a second provider for `ideas` and `uptake` with `--reviewer-provider` and `--reviewer-model`. Both providers receive the raw inputs. Check [data-use terms and live connection tests](docs/hosted.md).
- Catch missing credentials, combined cost errors and unwritable report paths before review calls. [Fix malformed pasted replies](docs/idea-lab.md) without losing your draft. Explicit partial results retain uncertain items.

## 0.4.0

- Inspect the evidence for a claim in [Idea Lab](https://contributionbench.github.io/human-ai-contribution/ideas.html). Compare recorded models, prepare two independent requests for your own chats or load a local report.
- Trace an answer back to source passages with `ideas`. Check a weighted list of requested ideas against a draft with `uptake`. Both expose the individual votes, disagreements and missing evidence.
- Test binary decisions under a paraphrase, an alternative fact, an irrelevant change and an omitted fact with `counterfactual`. Replay codes offline or use the strict exit check.
- Measure relative preference for a target over a supplied alternative with `contrast`. Break down the original H_TR by evidence status with `evidence_htr`. The original formula and API remain available.
- [Replay the new examples](examples/ideas/README.md) with the standard library. These include fictional decision tasks and a separate writing test. No provider keys are included.

## 0.3.1

- Reject zero passing checks on either split. Set `--min-score` to require a stronger absolute floor. Reports show counts, persistent protected failures, tests with no successes and pair coverage for partial searches.
- Use `--require-cut` for a verified reduction. Cost previews reject both check flags. The [GitHub Action](docs/action.md) verifies a checked-in template against saved evidence offline.
- Preserve the frozen choice, thresholds and known model settings in new traces. Reject discarded repeats, changed search budgets, duplicate inputs and conflicting replay policies. Read legacy traces and fix JSONL round trips.
- [Compare saved answers](docs/lab.md) locally in the browser. Import a CSV, see individual losses and gains and download scores without the answer text.
- [Import Promptfoo cases](docs/promptfoo.md) with a single input and one literal equality assertion. Connect a text predictor with `optimize_prompt`.
- Add opt-in Anthropic and Google Gemini text adapters alongside OpenAI. The new adapters have offline protocol tests. Live provider validation is still pending.

**Upgrade note.** Remove check flags from cost previews. Use `--repeats` for repeated inputs. A version 1 trace cannot supply a missing nondefault policy. Check your saved run settings before replay.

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
