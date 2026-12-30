# Test a shorter prompt on fresh cases

Choose cases and checks before you inspect any scores. Development cases determine which blocks to remove. Verification cases test **one frozen proposal** against the original. If the proposal fails, keep the original. After learning from a failure, reserve new verification cases for the next attempt.

## Replay a saved run

From a checkout, create a new project and replay the routing example. Both commands run offline. Use a new directory and new output paths.

```sh
python -m contributionbench lab --init routing
python -m contributionbench optimize routing/blocks.json --tests routing/cases.jsonl \
    --observations routing/gpt-6.3-astra.json --json results.json \
    --markdown review.md --trace used.json
```

On the eight development tickets, the example alone matches the full prompt on all 16 answers. The optimizer freezes mask `01`, dropping the rule. On 12 held-out tickets the original passes 24 of 24 checks and the candidate passes only 10 of 24. The proposed change is rejected.

The example includes all four masks on both splits. The optimizer uses only the full and frozen masks on verification, so `used.json` contains 112 of the 160 recorded observations. Repeat the second command with `--observations used.json` and fresh output paths to replay exactly that subset. The trace fingerprint binds the block manifest and case definitions. Edits to either require new observations. New traces record the policy. The replay rejects changes to the saved thresholds, repeat count or mask budget.

For your own project, [review the blocks](blocks.md), define the cases below and [preview a hosted run](hosted.md) or use a Python callback.

## Prepare the cases

Use `contributionbench split prompt.md --json blocks.json` to create an editable manifest. The output name must end in `.json` because the optimizer reads other prompt files as plain text. Symlinks for prompts or cases must preserve the input format.

Put fixed instructions in the template and changing inputs in a UTF-8 JSON array. Save the following as `cases.json` to run the Python example below. The CLI also accepts one object per line in a `.jsonl` or `.ndjson` file.

```json
[
  {"id":"d1", "split":"dev", "input":"Deadline 4h. Code R7.",
   "expected":{"route":"Van","code":"R7"}},
  {"id":"d2", "split":"dev", "input":"Deadline 5h. Code S8.",
   "expected":{"route":"Van","code":"S8"}},
  {"id":"v1", "split":"verify", "input":"Deadline 7h. Code T9.",
   "expected":{"route":"Bike","code":"T9"}}
]
```

- Give each case a unique ID. Use the same check IDs in the same order on every case. IDs must match `[A-Za-z0-9_][A-Za-z0-9_.-]{0,63}`. Reports include these IDs.
- Use at least one case per split. Each input must be unique across the whole suite after trimming outer whitespace. To collect several responses to one input, use `--repeats` instead of duplicating that case. Keep related cases, such as paraphrases of the same ticket, on one side of the split. The validator cannot detect those relationships.
- Supply one nonblank line per expected answer. The CLI appends one newline and the input to each template. It keeps the key local. The grader trims the reply, splits it into lines, trims each line and compares in order with case-sensitive equality. A wrong line count fails every check.
- Every check is protected by default. To protect only the route on a particular case, add `"protected":["route"]` to that object. Use `"protected":[]` for a case with no hard checks. All checks still contribute to the score.

## Connect your own model

The shortest path from your own application is a function that accepts the exact prompt string and returns its reply. `optimize_prompt` joins a template, newline and case input. It retains the expected answers for local grading. Use the `cases.json` above to try this deterministic example. Replace the body of `predict` with your model call to test your own application.

```python
from pathlib import Path
from contributionbench import decompose, optimize_prompt
from contributionbench.cases import parse_json

cases = parse_json(Path("cases.json").read_text(encoding="utf-8"))
source = "Return the route and code. Default to Van.\n\nUse Bike for a deadline of at least 6h.\n\nThank you."
blocks = decompose(source)

def predict(text):
    instructions, _, request = text.rpartition("\n")
    hours = int(request.split("h.")[0].split()[-1])
    code = request.rsplit(" ", 1)[1].rstrip(".")
    route = "Bike" if "Use Bike" in instructions and hours >= 6 else "Van"
    return route + "\n" + code

result = optimize_prompt(blocks, cases, predict, min_score=1, trace_path="run.json")
assert result["status"] == "rejected"
print(result["verify"]["protected_failures"])
```

The callback sees neither the answer key nor the split name. It controls where it sends the rendered text. Use a new trace path or omit it to keep scores in memory. This interface uses the CLI's character costs and 20-block limit. It checks for identical rendered prompts across the two splits. Cost previews run the same initial overlap check. For large plans, the exact check for the selected candidate can run after development and before verification. A preview cannot check that choice in advance. Related cases still require careful grouping.

For a real local example, follow [the GGUF predictor](../examples/local_predictor.py). For custom scoring, use the lower-level interface below.

## Run an offline example in Python

This toy planner defaults to the van. It can pick the cheaper bike for a long deadline only if the template includes the travel times. The second optional block is a reminder.

```python
from pathlib import Path
from contributionbench.cases import parse_json
from contributionbench import grade, optimize

cases = parse_json(Path("cases.json").read_text(encoding="utf-8"))

def planner(case, mask, repeat):
    deadline, code = case["input"].split(". Code ")
    hours = int(deadline.split()[1][:-1])
    route = "Bike" if mask[0] == "1" and hours >= 6 else "Van"
    answer = route + "\n" + code.rstrip(".")
    return grade(answer, case["expected"])

result = optimize(["travel_times", "reminder"], cases, planner)
assert result["mask"] == "00"
assert result["dev"]["score"] == 1.0
assert result["status"] == "rejected"
assert result["verify"]["score"] == 0.5
print(result["verify"]["protected_failures"])
```

Both short deadlines make the van correct. Development therefore selects the cheapest tested version, dropping both fields. On `v1`, removing the travel times loses the route check. The optimizer reports that loss and stops. Looking for a second winner on `v1` would turn it into another development case.

For an application, pass `evaluate(case, mask, repeat)` to `optimize`. Call your system with the rendered prompt and input only. Use `expected` locally to grade its reply. A custom grader must return every check ID with a binary score. A callback can send data elsewhere or raise errors containing sensitive text. Review it before use.

## Understand the choice

For each mask the score is the fraction of passed checks across all cases and repeats in the split. Each case has the same number of checks and repeats. The signed change is the candidate score minus the original score.

Set the acceptance rules before inspecting responses. The CLI rejects a threshold if converting it to a floating-point number and back changes its decimal value. This applies to both command-line flags and saved policies. For example, `0.5` is valid and `0.50000000000000001` would lose precision. The optimizer measures every planned mask on development cases and applies three rules.

1. **Minimum score.** The selected version must pass at least one check and score at least `min_score` on each split. The default of `0.0` still rejects zero passes. For example, `--min-score 0.95` requires at least 19 passes out of 20 checks on each split. Set `min_score=1` in Python or `--min-score 1` on the CLI to require every check to pass. A candidate can qualify even when the original falls below the minimum.
2. **Protected checks.** A protected check that passed on the original must still pass for the same case and repeat index. If both versions fail a check, it earns zero on both versions. Protection alone permits those persistent failures.
3. **Allowed loss.** The mean change must be at least `-max_drop`. The default is zero. A value of `0.02` allows a two percentage point decrease. A gain on one case can offset an unprotected loss on another. Inspect individual losses even when the mean rises.

Among eligible masks the optimizer minimizes cost. Ties favor a higher score, then fewer omitted blocks, then the lexicographically smaller mask. The CLI counts Unicode characters in the selected template, including locked text. The Python default counts included optional fields. For a different cost, pass `costs` mapping each planned mask to a nonnegative integer below `2**63`.

The optional Python hook `on_freeze(mask)` runs once before any verification calls. The optimizer then evaluates the original and the frozen mask on verification cases under the same three rules. If the original won, it runs once per case and repeat. If nothing qualified on development, only the original runs on verification for diagnostics and the result stays rejected. No verification outcome changes the proposal.

| Status | Meaning |
| --- | --- |
| `verified` | The frozen change met all three rules on both splits. |
| `rejected` | No mask qualified on development, or the frozen choice failed verification. The mask can identify the original. |
| `unchanged` | Development selected the original and it met the minimum score on both splits. |

The CLI option `--check` returns exit code 1 for a rejected result. Use `--require-cut` to also fail when the original wins. A cost preview cannot satisfy either flag and exits 2 when combined with one. Other invalid inputs also exit 2. `--write-prompt` writes only a verified, shorter template. Keep this file private. The numeric report includes IDs, masks, outcomes and sizes. Inspect them before sharing.

Cost previews show the estimate and budget in USD to nine decimal places. Use fresh output paths in a private directory. The optimizer checks reserved files before writing and verifies their contents before reporting success. If it detects an external edit, it fails and leaves the changed file in place. With a trace requested and at least one completed grade, it keeps a diagnostic `.partial.jsonl` journal. This journal cannot be replayed. Avoid concurrent writes to these paths.

## Check an offline trace

A saved suite trace is one JSON object. A `.jsonl` or `.ndjson` export writes that object on a single line. The reader also accepts older indented trace files with those extensions. The model name records the source, and `custom` identifies external grading. A fingerprint checks for a mismatch with the current project. It cannot authenticate the scores or conceal predictable input text.

| Key | Value |
| --- | --- |
| `schema` | `contributionbench.suite.v2` for new runs or `contributionbench.suite.v1` for older grids |
| `fingerprint` | Fingerprint of the block manifest and ordered cases, including checks and protections |
| `model` | Supported model ID or `custom` |
| `repeats` | Number of repetitions recorded |
| `max_masks` | Budget used to generate the saved plan |
| `rows` | Array of observations, one per case, mask and repeat |

Version 2 adds three required keys. `version` identifies the exporting toolkit, `policy` stores the minimum score, maximum drop and frozen mask, and `settings` stores provider, reasoning effort and token cap when known. It is null for custom predictors and legacy recordings. The report marks a replay as recorded evidence. Raw replies, prompts and credentials are excluded. The reported version identifies the exporter of a trace and can change on re-export.

Version 1 grids, including the packaged examples, lack the original thresholds and mask. The toolkit applies current defaults unless you explicitly supply thresholds that match your historical run. It cannot reconstruct missing settings. Re-export to record the policy used. With version 2, replay checks the frozen choice against development scores and refuses changed thresholds. For both versions, replay uses every recorded repeat and the original search budget. Testing a new policy on old cases does not give an independent result.

For example, a row in a two-check trace can look like this.

```json
{"id":"d1","mask":"01","repeat":1,"scores":{"route":1,"code":0}}
```

Use only integers 0 or 1, or JSON booleans, for the checks. Every development case needs every planned mask and repeat. Every verification case needs the same set of recorded masks, including the original, and all repeats. Replaying requires measurements for the chosen mask. The loader rejects duplicate or missing rows in the saved design. Keep a separate record of generation settings.

## Read the diagnostics

- In `dev` and `verify`, `passed` and `full_passed` count successful checks for the selected and original versions. Both use the same `total` of cases × checks × repeats. `meets_floor` records whether the selected score is positive and at least `min_score`.
- Inspect `zero_checks` for check IDs that the selected version never passed on that split. `persistent_protected` counts protected checks that failed on both versions, counting each case and repeat separately. A low minimum can allow a verified change even when one check always fails.
- Each row in `cases` lists lost and gained checks with repeat numbers. `regressed` lists cases whose mean fell. A check swap can leave a mean unchanged. `protected_failures` records every newly failed protected check, even on a tied or improved case.
- `unstable` lists cases where either version produced different check outcomes across repeats. A single run gives no evidence about repeatability. Matching by repeat number is conservative. For example, a protected check that passes only on repeat 1 before the cut and only on repeat 2 afterward causes rejection at identical pass rates. Independent model calls can differ by chance. Use fresh requests, fixed settings and independent sessions.
- `ci95` is a paired 95% percentile bootstrap interval for the mean change. Resample entire cases with replacement, keeping both versions, all checks and all repeats together. The implementation uses 2,000 draws with seed 42 and reports sorted ranks 50 and 1,950. One case gives `null`. When every case has a tied score, every bootstrap sample also ties, yielding `[0, 0]`. This can happen even when both versions failed every check. It provides no guarantee about future inputs. Small or related samples can give misleading bounds. The interval conditions on the observed replies and excludes fresh model sampling and selection uncertainty. It plays no role in eligibility.
- `candidates` summarizes every development mask. `interactions` flags combinations that failed even though removing each constituent alone was eligible. Accumulated small losses can also trigger this warning. An untested combination has no measured outcome.

A verified result describes the tested inputs and checks. If a mandatory rule is absent from the suite, protect it by locking its block. For another scored example, see the [registration cases](../examples/registration/cases.json) and their [block manifest](../examples/registration/blocks.json).

## Plan the work

`plan_masks(n, max_masks=32)` returns the full prompt first, then single omissions from left to right. If space remains it adds the all-omitted mask, then pairs, triples and larger cuts in field order. A `1` keeps the corresponding optional field. Locked blocks consume no bits. The budget must cover the original and every single omission. When `complete` is false, the result covers only the tested masks.

The CLI accepts 1 to 20 optional blocks. The Python engine accepts 1 to 128. Before calling an evaluator it reserves at most `repeats * (development_cases * planned_masks + 2 * verification_cases)` evaluations. The limits are 65,536 evaluations and 1,048,576 check values. `evaluations` records the actual count. Repeat numbers start at 1. Set `workers` from 1 to 32 and use thread-safe callbacks when running concurrently. Every development worker finishes before verification begins.
